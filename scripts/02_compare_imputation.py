"""Step 2. Compares the imputation strategies with the same pipeline and model.

The comparison uses a fixed reference model (Hist Gradient Boosting) with the default settings,
before any tuning, so the result does not change when the later steps are tuned.

Every strategy is scored like the models in step 5: on all training subjects (the main score) and,
for comparison, without the label outliers from reports/label_outliers.csv.

MICE creates several imputed datasets. The model is cross validated on each of them with the
same folds, and the predictions are averaged. This is the usual way to combine multiple
imputations when the goal is a prediction.

Out of fold predictions are cached in outputs/imputation. Strategies that already have stored
predictions are skipped unless --force is set.
"""

import argparse

import numpy as np
import pandas as pd

from sklearn.ensemble import HistGradientBoostingRegressor

from brain_age.config import FIGURE_DIR, IMPUTATION_CV_DIR, REPORT_DIR, SEED
from brain_age.data import load_imputations, load_train
from brain_age.evaluation import cross_validate, fold_scores, regression_metrics
from brain_age.features import ModelPipeline
from brain_age.outliers import LabelOutlierHandler
from brain_age.plots import plot_imputation_comparison, set_style
from brain_age.preprocessing import IMPUTATION_STRATEGIES

REFERENCE_LABEL = "Hist Gradient Boosting"

LABELS = {
    "mean": "Mean",
    "median": "Median",
    "knn": "k nearest neighbours",
    "iterative": "Iterative (Extra Trees)",
    "mice": "MICE (linear, 5 datasets)",
}


def out_of_fold(strategy, pipeline, y, force):
    path = IMPUTATION_CV_DIR / f"{strategy}.csv"
    if path.exists() and not force:
        print(f"{LABELS[strategy]}: already done, loading stored predictions")
        df = pd.read_csv(path)
        return df["y_pred"].to_numpy(), df["fold"].to_numpy()

    runs = []
    for k, (X_train, _) in enumerate(load_imputations(strategy)):
        print(f"{LABELS[strategy]}: cross validating on imputed dataset {k + 1}")
        oof, folds = cross_validate(pipeline, X_train.to_numpy(), y)
        runs.append(oof)
    oof = np.mean(runs, axis=0)

    IMPUTATION_CV_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"id": X_train.index, "fold": folds, "y_true": y, "y_pred": oof}).to_csv(path, index=False)
    return oof, folds


def reference_pipeline():
    """Default feature pipeline, outlier weighting and a fixed gradient boosting model."""
    model = HistGradientBoostingRegressor(
        max_iter=500, max_depth=6, learning_rate=0.05, l2_regularization=1.0, min_samples_leaf=20, random_state=SEED
    )
    return LabelOutlierHandler(ModelPipeline(model), mode="weight")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--strategies", nargs="+", choices=IMPUTATION_STRATEGIES, default=list(IMPUTATION_STRATEGIES),
        help="Imputation strategies to compare.",
    )
    parser.add_argument("--force", action="store_true", help="Recompute strategies that were already run.")
    args = parser.parse_args()

    outlier_path = REPORT_DIR / "label_outliers.csv"
    if not outlier_path.exists():
        raise SystemExit("reports/label_outliers.csv not found. It is part of the repository, restore it with git.")

    _, y_train = load_train()
    y = y_train.to_numpy()
    keep = ~y_train.index.astype(int).isin(pd.read_csv(outlier_path)["id"])

    rows = {}
    for strategy in args.strategies:
        oof, folds = out_of_fold(strategy, reference_pipeline(), y, args.force)
        scores = fold_scores(y, oof, folds)
        scores_clean = fold_scores(y, oof, folds, keep=keep)
        rows[strategy] = {
            "label": LABELS[strategy],
            "r2_mean": scores.mean(),
            "r2_std": scores.std(),
            "r2_clean_mean": scores_clean.mean(),
            "r2_clean_std": scores_clean.std(),
            "mae_clean": regression_metrics(y[keep], oof[keep])["mae"],
        }
        print(
            f"{LABELS[strategy]:<26} R2 = {scores.mean():.4f} (std {scores.std():.4f})   "
            f"without label outliers = {scores_clean.mean():.4f} (std {scores_clean.std():.4f})"
        )

    results = pd.DataFrame.from_dict(rows, orient="index")
    results.round(4).to_csv(REPORT_DIR / "imputation_results.csv")

    set_style()
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    plot_imputation_comparison(results, REFERENCE_LABEL, FIGURE_DIR / "imputation_comparison.png")
    print(f"Saved figure to {FIGURE_DIR / 'imputation_comparison.png'}")


if __name__ == "__main__":
    main()
