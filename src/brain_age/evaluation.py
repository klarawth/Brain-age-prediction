import numpy as np
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold

from brain_age.config import N_FOLDS, OUTLIER_Z_THRESHOLD, SEED
from brain_age.outliers import robust_z_scores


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


def cross_validate_datasets(pipeline, datasets, y, n_splits=N_FOLDS, seed=SEED, label=None):
    """Cross validates on every imputed dataset with the same folds and averages the predictions.

    With a single imputation this is plain cross validation. With MICE it combines the datasets.
    """
    runs = []
    for k, X in enumerate(datasets):
        if label and len(datasets) > 1:
            print(f"{label}: imputed dataset {k + 1} of {len(datasets)}", flush=True)
        oof, folds = cross_validate(pipeline, X, y, n_splits=n_splits, seed=seed)
        runs.append(oof)
    return np.mean(runs, axis=0), folds


def fold_scores(y_true, y_pred, folds, keep=None):
    """R2 per held out fold. With a keep mask only the kept subjects are scored."""
    y_true, y_pred, folds = np.asarray(y_true), np.asarray(y_pred), np.asarray(folds)
    keep = np.ones(len(y_true), dtype=bool) if keep is None else np.asarray(keep)
    return np.array(
        [r2_score(y_true[(folds == f) & keep], y_pred[(folds == f) & keep]) for f in np.unique(folds)]
    )


def flag_label_outliers(y_true, reference_pred, threshold=OUTLIER_Z_THRESHOLD):
    """Flags training subjects whose age is far away from the out of fold reference prediction.

    Used for evaluation only. Every model is scored on the same set of subjects.
    """
    z = robust_z_scores(y_true, reference_pred)
    return z > threshold, z


def regression_metrics(y_true, y_pred):
    return {
        "r2": r2_score(y_true, y_pred),
        "mae": mean_absolute_error(y_true, y_pred),
        "rmse": root_mean_squared_error(y_true, y_pred),
    }
