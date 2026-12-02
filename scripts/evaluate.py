"""Cross validates every model and the imputation strategies and renders the report figures."""

import argparse

import pandas as pd
from sklearn.pipeline import Pipeline

from brain_age.config import FIGURE_DIR, IMPUTATION, OUTLIER_Z_THRESHOLD, REPORT_DIR
from brain_age.data import load_imputed, load_train
from brain_age.evaluation import cross_validate, regression_metrics
from brain_age.features import feature_funnel, feature_steps
from brain_age.models import MODEL_NAMES, all_models, base_models, build_pipeline
from brain_age.outliers import robust_z_scores
from brain_age.plots import (
    plot_error_by_age,
    plot_feature_funnel,
    plot_imputation_comparison,
    plot_model_comparison,
    plot_predicted_vs_true,
    set_style,
)
from brain_age.preprocessing import IMPUTATION_STRATEGIES

IMPUTATION_LABELS = {
    "mean": "Mean",
    "median": "Median",
    "knn": "k nearest neighbours",
    "iterative": "Iterative (Extra Trees)",
}


def evaluate_models(X, y):
    rows, predictions = {}, {}
    for key, model in all_models().items():
        print(f"Cross validating {MODEL_NAMES[key]}")
        oof, fold_scores = cross_validate(build_pipeline(model), X, y)
        predictions[key] = oof
        rows[key] = {
            "label": MODEL_NAMES[key],
            "r2_mean": fold_scores.mean(),
            "r2_std": fold_scores.std(),
            "fold_scores": list(fold_scores),
            **regression_metrics(y, oof),
        }
    return pd.DataFrame.from_dict(rows, orient="index"), predictions


def evaluate_imputation(y, model_key="hgb"):
    rows = {}
    for strategy in IMPUTATION_STRATEGIES:
        print(f"Cross validating imputation strategy {strategy}")
        X, _ = load_imputed(strategy)
        _, fold_scores = cross_validate(build_pipeline(base_models()[model_key]), X.to_numpy(), y)
        rows[strategy] = {
            "label": IMPUTATION_LABELS[strategy],
            "r2_mean": fold_scores.mean(),
            "r2_std": fold_scores.std(),
        }
    return pd.DataFrame.from_dict(rows, orient="index")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-imputation", action="store_true", help="Skip the imputation comparison.")
    args = parser.parse_args()

    set_style()
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    X_train, _ = load_imputed(IMPUTATION)
    _, y_train = load_train()
    X, y = X_train.to_numpy(), y_train.to_numpy()

    results, predictions = evaluate_models(X, y)
    stack_oof = predictions["stack"]
    outlier_mask = robust_z_scores(y, stack_oof) > OUTLIER_Z_THRESHOLD

    inlier_r2 = regression_metrics(y[~outlier_mask], stack_oof[~outlier_mask])["r2"]
    results.loc["stack", "r2_inliers"] = inlier_r2
    results.drop(columns="fold_scores").round(4).to_csv(REPORT_DIR / "cv_results.csv")
    print(results.drop(columns="fold_scores").round(4).to_string())
    print(f"Stacking R2 without the {outlier_mask.sum()} flagged outliers: {inlier_r2:.4f}")

    plot_model_comparison(results, FIGURE_DIR / "model_comparison.png")
    plot_predicted_vs_true(y, stack_oof, outlier_mask, FIGURE_DIR / "predicted_vs_true.png")
    plot_error_by_age(y[~outlier_mask], stack_oof[~outlier_mask], FIGURE_DIR / "error_by_age.png")

    fitted = Pipeline(feature_steps()).fit(X, y)
    plot_feature_funnel(feature_funnel(fitted, X.shape[1]), FIGURE_DIR / "feature_selection.png")

    if not args.skip_imputation:
        imputation = evaluate_imputation(y)
        imputation.round(4).to_csv(REPORT_DIR / "imputation_results.csv")
        plot_imputation_comparison(imputation, FIGURE_DIR / "imputation_comparison.png")


if __name__ == "__main__":
    main()
