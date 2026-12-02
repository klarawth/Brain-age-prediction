import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_regression
from sklearn.preprocessing import RobustScaler

from brain_age.config import (
    CORRELATION_THRESHOLD,
    N_PCA_COMPONENTS,
    N_SELECTED_FEATURES,
    SEED,
    VARIANCE_THRESHOLD,
)


class CorrelationFilter(BaseEstimator, TransformerMixin):
    """Removes redundant features that are almost perfectly correlated with another feature."""

    def __init__(self, threshold=CORRELATION_THRESHOLD):
        self.threshold = threshold

    def fit(self, X, y=None):
        corr = np.nan_to_num(np.abs(np.corrcoef(X, rowvar=False)))
        upper = np.triu(corr, k=1)
        self.support_ = ~(upper > self.threshold).any(axis=1)
        return self

    def transform(self, X):
        return X[:, self.support_]


class PCAAugmenter(BaseEstimator, TransformerMixin):
    """Appends the leading principal components to the selected features."""

    def __init__(self, n_components=N_PCA_COMPONENTS, random_state=SEED):
        self.n_components = n_components
        self.random_state = random_state

    def fit(self, X, y=None):
        self.pca_ = PCA(n_components=self.n_components, random_state=self.random_state).fit(X)
        return self

    def transform(self, X):
        return np.hstack([X, self.pca_.transform(X)])


def feature_steps():
    return [
        ("scale", RobustScaler()),
        ("variance", VarianceThreshold(threshold=VARIANCE_THRESHOLD)),
        ("correlation", CorrelationFilter()),
        ("select", SelectKBest(f_regression, k=N_SELECTED_FEATURES)),
        ("pca", PCAAugmenter()),
    ]


def feature_funnel(pipeline, n_raw):
    """Counts the features that remain after each step of a fitted pipeline."""
    steps = pipeline.named_steps
    n_variance = int(steps["variance"].get_support().sum())
    n_correlation = int(steps["correlation"].support_.sum())
    n_selected = int(steps["select"].get_support().sum())
    n_final = n_selected + steps["pca"].n_components
    return {
        "Raw features": n_raw,
        "Variance filter": n_variance,
        "Correlation filter": n_correlation,
        "Univariate selection": n_selected,
        "Plus PCA components": n_final,
    }
