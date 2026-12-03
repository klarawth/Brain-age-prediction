import hashlib

import pandas as pd

from brain_age.config import CV_DIR, INTERIM_DIR, MICE_N_IMPUTATIONS, RAW_DIR, SEED
from brain_age.preprocessing import build_imputer


def load_train():
    X = pd.read_csv(RAW_DIR / "X_train.csv", index_col="id")
    y = pd.read_csv(RAW_DIR / "y_train.csv", index_col="id")["y"]
    return X, y


def load_test():
    return pd.read_csv(RAW_DIR / "X_test.csv", index_col="id")


def load_imputed(strategy, draw=None):
    """Imputes train and test once and caches the result.

    The imputer never sees the target. It is fitted on the training features only.
    For multiple imputation (MICE) each draw is a separate dataset with its own seed.
    """
    suffix = strategy if draw is None else f"{strategy}_{draw + 1}"
    train_path = INTERIM_DIR / f"X_train_{suffix}.csv"
    test_path = INTERIM_DIR / f"X_test_{suffix}.csv"

    if train_path.exists() and test_path.exists():
        X_train = pd.read_csv(train_path, index_col="id")
        X_test = pd.read_csv(test_path, index_col="id")
        return X_train, X_test

    X_train, _ = load_train()
    X_test = load_test()

    imputer = build_imputer(strategy) if draw is None else build_imputer(strategy, random_state=SEED + draw)
    X_train = pd.DataFrame(imputer.fit_transform(X_train), index=X_train.index, columns=X_train.columns)
    X_test = pd.DataFrame(imputer.transform(X_test), index=X_test.index, columns=X_test.columns)

    INTERIM_DIR.mkdir(parents=True, exist_ok=True)
    X_train.to_csv(train_path)
    X_test.to_csv(test_path)
    return X_train, X_test


def load_imputations(strategy, limit=None):
    """All imputed datasets of a strategy. One for single imputation, several for MICE.

    limit caps the number of MICE datasets, for example to tune on the first one only.
    """
    if strategy == "mice":
        n = MICE_N_IMPUTATIONS if limit is None else min(limit, MICE_N_IMPUTATIONS)
        return [load_imputed(strategy, draw=k) for k in range(n)]
    return [load_imputed(strategy)]


def save_submission(ids, predictions, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    submission = pd.DataFrame({"id": ids.astype(int), "y": predictions})
    submission.to_csv(path, index=False)


def fingerprint(*parts):
    """Short hash of the full settings of a run. Changes whenever a setting changes."""
    text = "|".join(p.__repr__(N_CHAR_MAX=10**6) if hasattr(p, "get_params") else str(p) for p in parts)
    return hashlib.sha1(text.encode()).hexdigest()[:12]


def cv_is_current(model_key, run_fingerprint):
    """True if stored out of fold predictions exist and were made with exactly these settings."""
    csv, tag = CV_DIR / f"{model_key}.csv", CV_DIR / f"{model_key}.fingerprint"
    return csv.exists() and tag.exists() and tag.read_text().strip() == run_fingerprint


def save_cv_predictions(model_key, ids, y_true, y_pred, folds, run_fingerprint=None):
    CV_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame({"id": ids, "fold": folds, "y_true": y_true, "y_pred": y_pred})
    df.to_csv(CV_DIR / f"{model_key}.csv", index=False)
    if run_fingerprint:
        (CV_DIR / f"{model_key}.fingerprint").write_text(run_fingerprint)


def load_cv_predictions(keys=None):
    """Out of fold predictions of the models that have been cross validated so far."""
    paths = sorted(CV_DIR.glob("*.csv"))
    return {p.stem: pd.read_csv(p) for p in paths if keys is None or p.stem in keys}
