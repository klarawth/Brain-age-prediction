"""Fits the final stacking pipeline on all training data and writes the test predictions."""

from brain_age.config import IMPUTATION, OUTPUT_DIR
from brain_age.data import load_imputed, load_train, save_submission
from brain_age.models import build_pipeline, stacking_ensemble


def main():
    X_train, X_test = load_imputed(IMPUTATION)
    _, y_train = load_train()

    pipeline = build_pipeline(stacking_ensemble())
    pipeline.fit(X_train.to_numpy(), y_train.to_numpy())

    n_outliers = int(pipeline.named_steps["model"].outlier_mask_.sum())
    print(f"Flagged {n_outliers} of {len(y_train)} training subjects as label outliers")

    predictions = pipeline.predict(X_test.to_numpy())
    path = OUTPUT_DIR / "submission.csv"
    save_submission(X_test.index.to_numpy(), predictions, path)
    print(f"Saved predictions for {len(predictions)} test subjects to {path}")


if __name__ == "__main__":
    main()
