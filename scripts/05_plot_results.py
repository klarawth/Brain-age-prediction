"""Step 5. Summarises the cross validation results and renders the performance figures.

The main score is the R² on all training subjects, label outliers included.

For comparison, every model is also scored without the label outliers. Their recorded ages do
not match their brains, so no model can predict them well. The second score only shows how much
of the error they cause. It is never used to choose a model or a setting.

The label outliers for this comparison are stored in reports/label_outliers.csv. The list was made
once and is kept fixed, so every comparison with and without them refers to the same subjects. It is only rebuilt if the file is missing or --reflag is set. Then the flags come from
the median out of fold prediction of all models except the ensemble.
"""

import argparse

import numpy as np
import pandas as pd

from brain_age.config import FIGURE_DIR, OUTLIER_Z_THRESHOLD, REPORT_DIR
from brain_age.data import load_cv_predictions
from brain_age.evaluation import flag_label_outliers, fold_scores, regression_metrics
from brain_age.models import MODEL_NAMES
from brain_age.plots import (
    plot_ensemble_weights,
    plot_error_by_age,
    plot_model_comparison,
    plot_predicted_vs_true,
    set_style,
)

OUTLIER_PATH = REPORT_DIR / "label_outliers.csv"


def reference_predictions(predictions):
    """Median out of fold prediction of all models except the ensemble."""
    keys = [k for k in predictions if k != "stack"] or list(predictions)
    first = predictions[keys[0]]
    for k in keys[1:]:
        if not np.array_equal(predictions[k]["id"].to_numpy(), first["id"].to_numpy()):
            raise ValueError(f"Out of fold predictions of '{k}' are not in the same order as '{keys[0]}'")
    stacked = np.column_stack([predictions[k]["y_pred"].to_numpy() for k in keys])
    return first["id"].to_numpy(), first["y_true"].to_numpy(), np.median(stacked, axis=1)


def label_outlier_ids(predictions, reflag):
    if OUTLIER_PATH.exists() and not reflag:
        return set(pd.read_csv(OUTLIER_PATH)["id"].astype(int))
    ids, y_true, reference = reference_predictions(predictions)
    mask, z = flag_label_outliers(y_true, reference)
    table = pd.DataFrame(
        {"id": ids.astype(int), "age": y_true, "reference_prediction": reference.round(2), "robust_z": z.round(2)}
    )
    table[mask].sort_values("robust_z", ascending=False).to_csv(OUTLIER_PATH, index=False)
    print(f"Flagged {int(mask.sum())} label outliers (robust z above {OUTLIER_Z_THRESHOLD}) and saved them")
    return set(ids[mask].astype(int))


def summarise(predictions, outlier_ids):
    rows = {}
    for key, df in predictions.items():
        y_true, y_pred, folds = df["y_true"].to_numpy(), df["y_pred"].to_numpy(), df["fold"].to_numpy()
        keep = ~df["id"].astype(int).isin(outlier_ids).to_numpy()
        scores = fold_scores(y_true, y_pred, folds)
        scores_clean = fold_scores(y_true, y_pred, folds, keep=keep)
        all_metrics = regression_metrics(y_true, y_pred)
        clean_metrics = regression_metrics(y_true[keep], y_pred[keep])
        rows[key] = {
            "label": MODEL_NAMES[key],
            "r2_mean": scores.mean(),
            "r2_std": scores.std(),
            "r2_clean_mean": scores_clean.mean(),
            "r2_clean_std": scores_clean.std(),
            "mae": all_metrics["mae"],
            "mae_clean": clean_metrics["mae"],
            "rmse": all_metrics["rmse"],
            "rmse_clean": clean_metrics["rmse"],
            "fold_scores": list(scores),
            "fold_scores_clean": list(scores_clean),
        }
    return pd.DataFrame.from_dict(rows, orient="index")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reflag", action="store_true", help="Rebuild the list of label outliers.")
    args = parser.parse_args()

    predictions = load_cv_predictions(keys=MODEL_NAMES)
    if not predictions:
        raise SystemExit("No cross validation results found. Run step 4 first.")

    outlier_ids = label_outlier_ids(predictions, args.reflag)
    results = summarise(predictions, outlier_ids)
    set_style()
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    n_subjects = len(next(iter(predictions.values())))
    plot_model_comparison(results, len(outlier_ids), n_subjects, FIGURE_DIR / "model_comparison.png")

    # The detail plots use the stacking ensemble or, if it has not run yet, the best model so far.
    key = "stack" if "stack" in predictions else results["r2_mean"].idxmax()
    df = predictions[key]
    y_true, y_pred = df["y_true"].to_numpy(), df["y_pred"].to_numpy()
    outlier_mask = df["id"].astype(int).isin(outlier_ids).to_numpy()
    plot_predicted_vs_true(y_true, y_pred, outlier_mask, MODEL_NAMES[key], FIGURE_DIR / "predicted_vs_true.png")
    plot_error_by_age(y_true, y_pred, FIGURE_DIR / "error_by_age.png")

    # The ensemble weights come from step 7. Redrawing them here needs no new training.
    weights_path = REPORT_DIR / "ensemble_weights.csv"
    if weights_path.exists():
        plot_ensemble_weights(pd.read_csv(weights_path), FIGURE_DIR / "ensemble_weights.png")

    table = (
        results.drop(columns=["fold_scores", "fold_scores_clean"])
        .sort_values("r2_mean", ascending=False)
        .round(4)
    )
    table.to_csv(REPORT_DIR / "cv_results.csv")
    print(table.to_string())
    print(f"{len(outlier_ids)} label outliers left out of the comparison score ({OUTLIER_PATH.name})")
    print(f"Saved figures to {FIGURE_DIR}")


if __name__ == "__main__":
    main()
