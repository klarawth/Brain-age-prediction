import numpy as np
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold

from brain_age.config import N_FOLDS, SEED


def cross_validate(pipeline, X, y, n_splits=N_FOLDS, seed=SEED):
    """Returns out of fold predictions and the fold index of each sample."""
    X, y = np.asarray(X), np.asarray(y)
    cv = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof = np.zeros_like(y, dtype=float)
    folds = np.zeros(len(y), dtype=int)

    for fold, (train_idx, val_idx) in enumerate(cv.split(X)):
        fitted = clone(pipeline).fit(X[train_idx], y[train_idx])
        oof[val_idx] = fitted.predict(X[val_idx])
        folds[val_idx] = fold

    return oof, folds


def fold_scores(y_true, y_pred, folds):
    y_true, y_pred, folds = np.asarray(y_true), np.asarray(y_pred), np.asarray(folds)
    return np.array([r2_score(y_true[folds == f], y_pred[folds == f]) for f in np.unique(folds)])


def regression_metrics(y_true, y_pred):
    return {
        "r2": r2_score(y_true, y_pred),
        "mae": mean_absolute_error(y_true, y_pred),
        "rmse": root_mean_squared_error(y_true, y_pred),
    }
