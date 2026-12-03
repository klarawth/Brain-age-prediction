import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold, cross_val_predict

from brain_age.config import N_FOLDS, OUTLIER_MODE, OUTLIER_TRAIN_Z_THRESHOLD, SEED
from brain_age.features import ModelPipeline

OUTLIER_MODES = ("weight", "drop", "none")


def robust_z_scores(y_true, y_pred):
    """Residuals scaled by the median absolute deviation."""
    residuals = np.asarray(y_true) - np.asarray(y_pred)
    mad = np.median(np.abs(residuals - np.median(residuals))) + 1e-9
    return np.abs(residuals) / (1.4826 * mad)


def training_outlier_scores(X, y, n_splits=N_FOLDS, random_state=SEED):
    """Robust z score of every training subject.

    A quick gradient boosting model with the default feature pipeline predicts each subject
    from a model that did not see it. The detector is the same in every setting, so its
    result only depends on the training data.
    """
    detector = ModelPipeline(HistGradientBoostingRegressor(max_iter=100, random_state=random_state))
    cv = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    oof = cross_val_predict(detector, X, np.asarray(y), cv=cv)
    return robust_z_scores(y, oof)


def outlier_weights(z, mode=OUTLIER_MODE, z_threshold=OUTLIER_TRAIN_Z_THRESHOLD):
    """Turns z scores into training weights and a mask of the subjects that are kept.

    weight  every subject gets the weight 1 / (1 + z²). Clear outliers have almost no influence.
    drop    subjects with a z score above the threshold are removed, all others get weight 1.
    none    every subject is used with weight 1.
    """
    z = np.asarray(z)
    if mode == "weight":
        return 1.0 / (1.0 + z**2), np.ones(len(z), dtype=bool)
    if mode == "drop":
        keep = z <= z_threshold
        return np.ones(keep.sum()), keep
    if mode == "none":
        return None, np.ones(len(z), dtype=bool)
    raise ValueError(f"Unknown outlier mode: {mode}")


class LabelOutlierHandler(RegressorMixin, BaseEstimator):
    """Detects label outliers in the training data and weights or removes them before fitting.

    Subjects above the z threshold are flagged in outlier_mask_ in every mode.
    """

    def __init__(self, estimator, mode=OUTLIER_MODE, z_threshold=OUTLIER_TRAIN_Z_THRESHOLD, random_state=SEED):
        self.estimator = estimator
        self.mode = mode
        self.z_threshold = z_threshold
        self.random_state = random_state

    def fit(self, X, y):
        X, y = np.asarray(X), np.asarray(y)
        z = training_outlier_scores(X, y, random_state=self.random_state)
        self.outlier_mask_ = z > self.z_threshold
        weights, keep = outlier_weights(z, self.mode, self.z_threshold)

        self.estimator_ = clone(self.estimator)
        if weights is None:
            self.estimator_.fit(X[keep], y[keep])
        else:
            self.estimator_.fit(X[keep], y[keep], sample_weight=weights)
        return self

    def predict(self, X):
        return self.estimator_.predict(np.asarray(X))
