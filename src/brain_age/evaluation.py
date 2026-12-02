import numpy as np
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold

from brain_age.config import N_FOLDS, SEED


def cross_validate(pipeline, X, y, n_splits=N_FOLDS, seed=SEED):
    """Returns out of fold predictions and the R2 of each fold."""
    X, y = np.asarray(X), np.asarray(y)
    cv = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof = np.zeros_like(y, dtype=float)
    fold_scores = []

    for train_idx, val_idx in cv.split(X):
        fitted = clone(pipeline).fit(X[train_idx], y[train_idx])
        oof[val_idx] = fitted.predict(X[val_idx])
        fold_scores.append(r2_score(y[val_idx], oof[val_idx]))

    return oof, np.array(fold_scores)


def regression_metrics(y_true, y_pred):
    return {
        "r2": r2_score(y_true, y_pred),
        "mae": mean_absolute_error(y_true, y_pred),
        "rmse": root_mean_squared_error(y_true, y_pred),
    }
