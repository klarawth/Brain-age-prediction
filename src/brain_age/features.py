import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin, clone
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_regression
from sklearn.preprocessing import RobustScaler, StandardScaler

from brain_age.config import (
    CORRELATION_THRESHOLD,
    N_PCA_COMPONENTS,
    N_SELECTED_FEATURES,
    SEED,
    VARIANCE_THRESHOLD,
)


class CorrelationFilter(TransformerMixin, BaseEstimator):
    """Removes redundant features that are almost perfectly correlated with another feature.

    A threshold of None keeps every feature.
    """

    def __init__(self, threshold=CORRELATION_THRESHOLD):
        self.threshold = threshold

    def fit(self, X, y=None):
        if self.threshold is None:
            self.support_ = np.ones(X.shape[1], dtype=bool)
            return self
        corr = np.nan_to_num(np.abs(np.corrcoef(X, rowvar=False)))
        upper = np.triu(corr, k=1)
        self.support_ = ~(upper > self.threshold).any(axis=1)
        return self

    def transform(self, X):
        return X[:, self.support_]


class PCAAugmenter(TransformerMixin, BaseEstimator):
    """Appends the leading principal components to the selected features. Zero components adds nothing."""

    def __init__(self, n_components=N_PCA_COMPONENTS, random_state=SEED):
        self.n_components = n_components
        self.random_state = random_state

    def fit(self, X, y=None):
        self.n_components_ = min(self.n_components, X.shape[1], X.shape[0])
        self.pca_ = PCA(n_components=self.n_components_, random_state=self.random_state).fit(X) if self.n_components_ else None
        return self

    def transform(self, X):
        if self.pca_ is None:
            return X
        return np.hstack([X, self.pca_.transform(X)])


class ModelPipeline(RegressorMixin, BaseEstimator):
    """Feature selection followed by one model.

    Every model gets its own number of selected features. The steps are

    1. robust scaling (median and interquartile range)
    2. variance filter
    3. correlation filter
    4. univariate selection of the n_features features with the highest F statistic for age
    5. optional PCA components appended
    6. standard scaling, which the kernel and linear models need and the trees ignore
    7. optional capping at clip_z standard deviations (used for Ridge and Lasso)
    8. the model

    sample_weight is passed on to the model, so the pipeline can be stacked and weighted.
    """

    def __init__(
        self,
        model,
        n_features=N_SELECTED_FEATURES,
        correlation_threshold=CORRELATION_THRESHOLD,
        n_pca_components=N_PCA_COMPONENTS,
        clip_z=None,
    ):
        self.model = model
        self.n_features = n_features
        self.correlation_threshold = correlation_threshold
        self.n_pca_components = n_pca_components
        self.clip_z = clip_z

    def _clip(self, Z):
        """Caps extreme values. A linear model would pass them on to the prediction in full."""
        return Z if self.clip_z is None else np.clip(Z, -self.clip_z, self.clip_z)

    def _fit_features(self, X, y):
        X = np.asarray(X, dtype=float)
        self.scaler_ = RobustScaler().fit(X)
        Z = self.scaler_.transform(X)
        self.variance_ = VarianceThreshold(threshold=VARIANCE_THRESHOLD).fit(Z)
        Z = self.variance_.transform(Z)
        self.correlation_ = CorrelationFilter(threshold=self.correlation_threshold).fit(Z)
        Z = self.correlation_.transform(Z)
        self.select_ = SelectKBest(f_regression, k=min(self.n_features, Z.shape[1])).fit(Z, y)
        Z = self.select_.transform(Z)
        self.pca_ = PCAAugmenter(n_components=self.n_pca_components).fit(Z)
        Z = self.pca_.transform(Z)
        self.standardize_ = StandardScaler().fit(Z)
        return self._clip(self.standardize_.transform(Z))

    def transform(self, X):
        Z = self.scaler_.transform(np.asarray(X, dtype=float))
        for step in (self.variance_, self.correlation_, self.select_, self.pca_, self.standardize_):
            Z = step.transform(Z)
        return self._clip(Z)

    def fit(self, X, y, sample_weight=None):
        y = np.asarray(y, dtype=float)
        Z = self._fit_features(X, y)
        self.model_ = clone(self.model)
        if sample_weight is None:
            self.model_.fit(Z, y)
        else:
            self.model_.fit(Z, y, sample_weight=np.asarray(sample_weight))
        return self

    def predict(self, X):
        return self.model_.predict(self.transform(X))

    def feature_funnel(self, n_raw):
        """Counts the features that remain after each step of the fitted pipeline."""
        n_selected = int(self.select_.get_support().sum())
        return {
            "Raw features": n_raw,
            "Variance filter": int(self.variance_.get_support().sum()),
            "Correlation filter": int(self.correlation_.support_.sum()),
            "Univariate selection": n_selected,
            "Plus PCA components": n_selected + self.pca_.n_components_,
        }
