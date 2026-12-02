"""Step 5. Compares the imputation strategies with the same pipeline and model."""

import argparse

import pandas as pd

from brain_age.config import FIGURE_DIR, REPORT_DIR
from brain_age.data import load_imputed, load_train
from brain_age.evaluation import cross_validate, fold_scores
from brain_age.models import MODEL_NAMES, base_models, build_pipeline
from brain_age.plots import plot_imputation_comparison, set_style
from brain_age.preprocessing import IMPUTATION_STRATEGIES

LABELS = {
    "mean": "Mean",
    "median": "Median",
    "knn": "k nearest neighbours",
    "iterative": "Iterative (Extra Trees)",
}


def main():
    models = base_models()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=list(models), default="hgb", help="Model used for the comparison.")
    args = parser.parse_args()

    _, y_train = load_train()
    rows = {}
    for strategy in IMPUTATION_STRATEGIES:
        X_train, _ = load_imputed(strategy)
        oof, folds = cross_validate(build_pipeline(models[args.model]), X_train.to_numpy(), y_train.to_numpy())
        scores = fold_scores(y_train.to_numpy(), oof, folds)
        rows[strategy] = {"label": LABELS[strategy], "r2_mean": scores.mean(), "r2_std": scores.std()}
        print(f"{LABELS[strategy]:<24} R2 = {scores.mean():.4f} (std {scores.std():.4f})")

    results = pd.DataFrame.from_dict(rows, orient="index")
    results.round(4).to_csv(REPORT_DIR / "imputation_results.csv")

    set_style()
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    plot_imputation_comparison(results, MODEL_NAMES[args.model], FIGURE_DIR / "imputation_comparison.png")
    print(f"Saved figure to {FIGURE_DIR / 'imputation_comparison.png'}")


if __name__ == "__main__":
    main()
