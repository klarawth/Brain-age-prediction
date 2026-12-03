import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
from sklearn.linear_model import BayesianRidge
from sklearn.preprocessing import StandardScaler

from brain_age.config import MICE_MAX_ITER, MICE_N_NEAREST_FEATURES, SEED

IMPUTATION_STRATEGIES = ("mean", "median", "knn", "iterative", "mice")


class ScaledKNNImputer(TransformerMixin, BaseEstimator):
    """KNN imputation on standardized features so that no single scale dominates the distance."""

    def __init__(self, n_neighbors=7):
        self.n_neighbors = n_neighbors

    def fit(self, X, y=None):
        self.scaler_ = StandardScaler().fit(X)
        self.imputer_ = KNNImputer(n_neighbors=self.n_neighbors, weights="distance")
        self.imputer_.fit(self.scaler_.transform(X))
        return self

    def transform(self, X):
        imputed = self.imputer_.transform(self.scaler_.transform(X))
        return self.scaler_.inverse_transform(imputed)


class MICEImputer(TransformerMixin, BaseEstimator):
    """One run of multivariate imputation by chained equations (MICE).

    Each feature is predicted from other features with a linear model (Bayesian ridge),
    round after round. The filled value is drawn from the uncertainty of that prediction
    instead of taking the single best guess. Runs with different seeds therefore give
    slightly different datasets. Several of them together form the multiple imputation.

    The features are standardised first so that the linear models are not dominated by
    features with large units. Filled values are kept inside the observed range of each feature.
    Each feature is predicted from its most correlated features only, which keeps the
    linear models stable with 832 features.
    """

    def __init__(self, n_nearest_features=MICE_N_NEAREST_FEATURES, max_iter=MICE_MAX_ITER, random_state=SEED):
        self.n_nearest_features = n_nearest_features
        self.max_iter = max_iter
        self.random_state = random_state

    def fit(self, X, y=None):
        self.scaler_ = StandardScaler().fit(X)
        Z = self.scaler_.transform(X)
        lower = np.nanmin(Z, axis=0)
        # Constant features need a range above zero width. They are filled with their constant value.
        upper = np.maximum(np.nanmax(Z, axis=0), lower + 1e-9)
        self.imputer_ = IterativeImputer(
            estimator=BayesianRidge(),
            sample_posterior=True,
            max_iter=self.max_iter,
            n_nearest_features=self.n_nearest_features,
            min_value=lower,
            max_value=upper,
            random_state=self.random_state,
        ).fit(Z)
        return self

    def transform(self, X):
        imputed = self.imputer_.transform(self.scaler_.transform(X))
        return self.scaler_.inverse_transform(imputed)


def build_imputer(strategy, random_state=SEED):
    if strategy in ("mean", "median"):
        return SimpleImputer(strategy=strategy, keep_empty_features=True)
    if strategy == "knn":
        return ScaledKNNImputer()
    if strategy == "iterative":
        return IterativeImputer(
            estimator=ExtraTreesRegressor(n_estimators=10, random_state=SEED, n_jobs=-1),
            max_iter=10,
            random_state=SEED,
        )
    if strategy == "mice":
        return MICEImputer(random_state=random_state)
    raise ValueError(f"Unknown imputation strategy: {strategy}")
