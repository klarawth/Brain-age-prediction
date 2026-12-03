import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.ensemble import RandomForestRegressor, StackingRegressor
from sklearn.linear_model import LassoCV, Ridge, RidgeCV
from sklearn.model_selection import KFold
from sklearn.svm import SVR

from brain_age.config import N_FOLDS, SEED
from brain_age.features import ModelPipeline
from brain_age.outliers import LabelOutlierHandler
from brain_age.settings import model_settings, shared_settings

MODEL_NAMES = {
    "ridge": "Ridge",
    "lasso": "Lasso",
    "rf": "Random Forest",
    "lgbm": "LightGBM",
    "svr": "SVR",
    "stack": "Stacking Ensemble",
}

ENSEMBLE_MODELS = ("ridge", "lasso", "rf", "lgbm", "svr")


class GammaScaledSVR(RegressorMixin, BaseEstimator):
    """Support vector regression with an RBF kernel.

    The kernel reach is set relative to the scikit-learn default ("scale"). A gamma_factor of 1 is
    the default, smaller values give smoother functions, larger values more local ones. The inputs
    are standardised by the pipeline, so the default equals 1 / number of features.
    """

    def __init__(self, C=30.0, epsilon=1.0, gamma_factor=1.0):
        self.C = C
        self.epsilon = epsilon
        self.gamma_factor = gamma_factor

    def fit(self, X, y, sample_weight=None):
        X = np.asarray(X)
        gamma = self.gamma_factor / (X.shape[1] * X.var())
        self.svr_ = SVR(kernel="rbf", C=self.C, epsilon=self.epsilon, gamma=gamma)
        self.svr_.fit(X, y, sample_weight=sample_weight)
        return self

    def predict(self, X):
        return self.svr_.predict(np.asarray(X))


def make_model(key, params, seed=SEED):
    """The bare model of one key with the given parameters."""
    if key == "ridge":
        return RidgeCV(alphas=np.logspace(-2, 4, 20))
    if key == "lasso":
        # eps=1e-2 stops the penalty path before it gets so weak that the solver no longer converges
        return LassoCV(alphas=50, eps=1e-2, cv=5, max_iter=20000, random_state=seed, n_jobs=-1)
    if key == "rf":
        return RandomForestRegressor(n_estimators=500, random_state=seed, n_jobs=-1, **params)
    if key == "lgbm":
        from lightgbm import LGBMRegressor

        return LGBMRegressor(max_depth=-1, subsample_freq=1, random_state=seed, n_jobs=-1, verbose=-1, **params)
    if key == "svr":
        return GammaScaledSVR(**params)
    raise ValueError(f"Unknown model: {key}")


def model_pipeline(key, n_features=None, params=None, shared=None, seed=SEED):
    """Feature selection and model of one key. Missing settings come from the tuned or default values."""
    default_n, default_params = model_settings(key)
    shared = shared_settings() if shared is None else shared
    params = dict(default_params if params is None else params)
    clip_z = params.pop("clip_z", None)
    return ModelPipeline(
        model=make_model(key, params, seed),
        n_features=default_n if n_features is None else n_features,
        correlation_threshold=shared["correlation_threshold"],
        n_pca_components=shared["n_pca_components"],
        clip_z=clip_z,
    )


def stacking_ensemble(seed=SEED):
    """Stacks all models. Each keeps its own feature selection.

    A ridge regression with positive weights combines the predictions, so each weight shows how much
    the ensemble relies on that model.
    """
    return StackingRegressor(
        estimators=[(key, model_pipeline(key, seed=seed)) for key in ENSEMBLE_MODELS],
        final_estimator=Ridge(alpha=1.0, positive=True),
        cv=KFold(n_splits=N_FOLDS, shuffle=True, random_state=seed),
    )


def build_pipeline(key, seed=SEED):
    """Outlier handling around the model pipeline or the stacking ensemble."""
    shared = shared_settings()
    estimator = stacking_ensemble(seed) if key == "stack" else model_pipeline(key, shared=shared, seed=seed)
    return LabelOutlierHandler(
        estimator, mode=shared["outlier_mode"], z_threshold=shared["outlier_z_threshold"], random_state=seed
    )


def all_models(seed=SEED):
    return {key: build_pipeline(key, seed) for key in MODEL_NAMES}
