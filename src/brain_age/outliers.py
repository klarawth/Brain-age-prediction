import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold, cross_val_predict

from brain_age.config import N_FOLDS, OUTLIER_Z_THRESHOLD, SEED


def robust_z_scores(y_true, y_pred):
    """Residuals scaled by the median absolute deviation."""
    residuals = np.asarray(y_true) - np.asarray(y_pred)
    mad = np.median(np.abs(residuals - np.median(residuals))) + 1e-9
    return np.abs(residuals) / (1.4826 * mad)


class OutlierWeightedRegressor(BaseEstimator, RegressorMixin):
    """Detects label outliers and downweights them before fitting the wrapped model.

    A quick gradient boosting model produces out of fold predictions.
    Samples with large robust residuals get a small weight.
    Samples above the z threshold are flagged as outliers.
    """

    def __init__(self, estimator, z_threshold=OUTLIER_Z_THRESHOLD, n_splits=N_FOLDS, random_state=SEED):
        self.estimator = estimator
        self.z_threshold = z_threshold
        self.n_splits = n_splits
        self.random_state = random_state

    def fit(self, X, y):
        y = np.asarray(y)
        detector = HistGradientBoostingRegressor(max_iter=100, random_state=self.random_state)
        cv = KFold(n_splits=self.n_splits, shuffle=True, random_state=self.random_state)
        oof = cross_val_predict(detector, X, y, cv=cv)

        z = robust_z_scores(y, oof)
        self.sample_weight_ = 1.0 / (1.0 + z**2)
        self.outlier_mask_ = z > self.z_threshold

        self.estimator_ = clone(self.estimator)
        self.estimator_.fit(X, y, sample_weight=self.sample_weight_)
        return self

    def predict(self, X):
        return self.estimator_.predict(X)
