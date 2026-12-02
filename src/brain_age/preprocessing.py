from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
from sklearn.preprocessing import StandardScaler

from brain_age.config import SEED

IMPUTATION_STRATEGIES = ("mean", "median", "knn", "iterative")


class ScaledKNNImputer(BaseEstimator, TransformerMixin):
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


def build_imputer(strategy):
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
    raise ValueError(f"Unknown imputation strategy: {strategy}")
