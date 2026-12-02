"""Step 4. Summarises the cross validation results and renders the performance figures."""

import pandas as pd

from brain_age.config import FIGURE_DIR, OUTLIER_Z_THRESHOLD, REPORT_DIR
from brain_age.data import load_cv_predictions
from brain_age.evaluation import fold_scores, regression_metrics
from brain_age.models import MODEL_NAMES
from brain_age.outliers import robust_z_scores
from brain_age.plots import plot_error_by_age, plot_model_comparison, plot_predicted_vs_true, set_style


def summarise(predictions):
    rows = {}
    for key, df in predictions.items():
        scores = fold_scores(df["y_true"], df["y_pred"], df["fold"])
        rows[key] = {
            "label": MODEL_NAMES[key],
            "r2_mean": scores.mean(),
            "r2_std": scores.std(),
            "fold_scores": list(scores),
            **regression_metrics(df["y_true"], df["y_pred"]),
        }
    return pd.DataFrame.from_dict(rows, orient="index")


def main():
    predictions = load_cv_predictions()
    if not predictions:
        raise SystemExit("No cross validation results found. Run step 3 first.")

    results = summarise(predictions)
    set_style()
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    plot_model_comparison(results, FIGURE_DIR / "model_comparison.png")

    # The detail plots use the stacking ensemble or, if it has not run yet, the best model so far.
    key = "stack" if "stack" in predictions else results["r2_mean"].idxmax()
    df = predictions[key]
    y_true, y_pred = df["y_true"].to_numpy(), df["y_pred"].to_numpy()
    outlier_mask = robust_z_scores(y_true, y_pred) > OUTLIER_Z_THRESHOLD
    results.loc[key, "r2_inliers"] = regression_metrics(y_true[~outlier_mask], y_pred[~outlier_mask])["r2"]

    plot_predicted_vs_true(y_true, y_pred, outlier_mask, MODEL_NAMES[key], FIGURE_DIR / "predicted_vs_true.png")
    plot_error_by_age(y_true[~outlier_mask], y_pred[~outlier_mask], FIGURE_DIR / "error_by_age.png")

    table = results.drop(columns="fold_scores").sort_values("r2_mean", ascending=False).round(4)
    table.to_csv(REPORT_DIR / "cv_results.csv")
    print(table.to_string())
    print(f"{MODEL_NAMES[key]}: {outlier_mask.sum()} subjects flagged as outliers")
    print(f"Saved figures to {FIGURE_DIR}")


if __name__ == "__main__":
    main()
