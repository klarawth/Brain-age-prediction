import pandas as pd

from brain_age.config import CV_DIR, INTERIM_DIR, RAW_DIR
from brain_age.preprocessing import build_imputer


def load_train():
    X = pd.read_csv(RAW_DIR / "X_train.csv", index_col="id")
    y = pd.read_csv(RAW_DIR / "y_train.csv", index_col="id")["y"]
    return X, y


def load_test():
    return pd.read_csv(RAW_DIR / "X_test.csv", index_col="id")


def load_imputed(strategy):
    """Imputes train and test once and caches the result.

    The imputer never sees the target. It is fitted on the training features only.
    """
    train_path = INTERIM_DIR / f"X_train_{strategy}.csv"
    test_path = INTERIM_DIR / f"X_test_{strategy}.csv"

    if train_path.exists() and test_path.exists():
        X_train = pd.read_csv(train_path, index_col="id")
        X_test = pd.read_csv(test_path, index_col="id")
        return X_train, X_test

    X_train, _ = load_train()
    X_test = load_test()

    imputer = build_imputer(strategy)
    X_train = pd.DataFrame(imputer.fit_transform(X_train), index=X_train.index, columns=X_train.columns)
    X_test = pd.DataFrame(imputer.transform(X_test), index=X_test.index, columns=X_test.columns)

    INTERIM_DIR.mkdir(parents=True, exist_ok=True)
    X_train.to_csv(train_path)
    X_test.to_csv(test_path)
    return X_train, X_test


def save_submission(ids, predictions, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    submission = pd.DataFrame({"id": ids.astype(int), "y": predictions})
    submission.to_csv(path, index=False)


def save_cv_predictions(model_key, ids, y_true, y_pred, folds):
    CV_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame({"id": ids, "fold": folds, "y_true": y_true, "y_pred": y_pred})
    df.to_csv(CV_DIR / f"{model_key}.csv", index=False)


def load_cv_predictions():
    """Out of fold predictions of every model that has been cross validated so far."""
    return {path.stem: pd.read_csv(path) for path in sorted(CV_DIR.glob("*.csv"))}
