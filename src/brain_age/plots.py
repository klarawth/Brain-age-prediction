import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

TEXT = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e6e6e6"
BLUE = "#257de0"
BLUE_LIGHT = "#9dc8f7"
ORANGE = "#f47230"
RED = "#ec4647"
GRAY = "#b3b3b3"


def set_style():
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 200,
            "savefig.bbox": "tight",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.labelcolor": TEXT_SECONDARY,
            "axes.edgecolor": GRAY,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "axes.axisbelow": True,
            "xtick.color": TEXT_SECONDARY,
            "ytick.color": TEXT_SECONDARY,
            "text.color": TEXT,
            "legend.frameon": False,
        }
    )


def _subtitle(ax, text):
    ax.text(0, 1.01, text, transform=ax.transAxes, color=TEXT_SECONDARY, fontsize=9, va="bottom")


def plot_model_comparison(results, path):
    """Mean CV R2 per model with the individual fold scores as dots."""
    results = results.sort_values("r2_mean")
    fig, ax = plt.subplots(figsize=(8, 0.5 * len(results) + 1.4))

    y_pos = np.arange(len(results))
    colors = [BLUE if key == "stack" else GRAY if key == "ridge" else BLUE_LIGHT for key in results.index]
    ax.barh(y_pos, results["r2_mean"], height=0.6, color=colors, edgecolor="white", linewidth=2)

    for i, folds in enumerate(results["fold_scores"]):
        ax.scatter(folds, np.full(len(folds), i), s=12, color=TEXT, alpha=0.55, zorder=3, linewidths=0)

    fold_max = results["fold_scores"].map(max)
    for i, (value, right) in enumerate(zip(results["r2_mean"], fold_max)):
        ax.text(max(value, right) + 0.015, i, f"{value:.3f}", va="center", ha="left", fontsize=9, color=TEXT)

    ax.set_yticks(y_pos, results["label"])
    ax.set_xlim(0, min(1.0, fold_max.max() + 0.12))
    ax.set_xlabel("R² on held out folds")
    ax.grid(axis="y", visible=False)
    ax.set_title("Model comparison", pad=18)
    _subtitle(ax, "Bars show the mean of 5 fold CV. Dots show the single folds.")
    fig.savefig(path)
    plt.close(fig)


def plot_predicted_vs_true(y_true, y_pred, outlier_mask, model_label, path):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    fig, ax = plt.subplots(figsize=(6.2, 6))

    lims = [min(y_true.min(), y_pred.min()) - 2, max(y_true.max(), y_pred.max()) + 2]
    ax.plot(lims, lims, color=GRAY, linewidth=1.2, linestyle="--", zorder=1)

    inlier = ~outlier_mask
    ax.scatter(y_true[inlier], y_pred[inlier], s=14, color=BLUE, alpha=0.45, linewidths=0, label="Inlier")
    ax.scatter(
        y_true[outlier_mask], y_pred[outlier_mask], s=26, color=ORANGE, edgecolor="white", linewidths=0.8,
        label="Detected label outlier",
    )

    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_aspect("equal")
    ax.set_xlabel("True age")
    ax.set_ylabel("Predicted age (out of fold)")
    ax.set_title(f"{model_label} predictions", pad=18)
    _subtitle(ax, "Each point is predicted by a model that never saw it.")
    ax.legend(loc="upper left")
    fig.savefig(path)
    plt.close(fig)


def plot_error_by_age(y_true, y_pred, path, bin_width=5):
    df = pd.DataFrame({"age": np.asarray(y_true), "error": np.asarray(y_pred) - np.asarray(y_true)})
    edges = np.arange(np.floor(df["age"].min() / bin_width) * bin_width, df["age"].max() + bin_width, bin_width)
    df["bin"] = pd.cut(df["age"], edges, right=False)
    grouped = df.groupby("bin", observed=True)["error"]
    stats = pd.DataFrame({"mae": grouped.apply(lambda e: e.abs().mean()), "bias": grouped.mean(), "n": grouped.size()})
    stats = stats[stats["n"] >= 5]
    labels = [f"{int(b.left)}-{int(b.right) - 1}" for b in stats.index]
    x = np.arange(len(stats))

    fig, (ax_mae, ax_bias) = plt.subplots(1, 2, figsize=(11, 4), sharex=True)

    ax_mae.bar(x, stats["mae"], width=0.7, color=BLUE, edgecolor="white", linewidth=2)
    ax_mae.set_ylabel("Mean absolute error (years)")
    ax_mae.set_title("Error by age group", pad=18)
    _subtitle(ax_mae, "Age groups with at least 5 subjects.")

    bias_colors = [RED if b > 0 else BLUE for b in stats["bias"]]
    ax_bias.bar(x, stats["bias"], width=0.7, color=bias_colors, edgecolor="white", linewidth=2)
    ax_bias.axhline(0, color=TEXT_SECONDARY, linewidth=1)
    ax_bias.set_ylabel("Mean signed error (years)")
    ax_bias.set_title("Bias by age group", pad=18)
    _subtitle(ax_bias, "Above zero means the model predicts too old.")

    for ax in (ax_mae, ax_bias):
        ax.set_xticks(x, labels, rotation=45, ha="right")
        ax.set_xlabel("True age")
        ax.grid(axis="x", visible=False)

    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_imputation_comparison(results, model_label, path):
    results = results.sort_values("r2_mean")
    fig, ax = plt.subplots(figsize=(7, 3.2))
    y_pos = np.arange(len(results))
    best = results["r2_mean"].idxmax()
    colors = [BLUE if key == best else BLUE_LIGHT for key in results.index]

    ax.barh(y_pos, results["r2_mean"], xerr=results["r2_std"], height=0.6, color=colors,
            edgecolor="white", linewidth=2, error_kw={"ecolor": TEXT_SECONDARY, "elinewidth": 1, "capsize": 3})
    for i, (value, std) in enumerate(zip(results["r2_mean"], results["r2_std"])):
        ax.text(value + std + 0.01, i, f"{value:.3f}", va="center", fontsize=9)

    ax.set_yticks(y_pos, results["label"])
    ax.set_xlim(0, min(1.0, (results["r2_mean"] + results["r2_std"]).max() + 0.1))
    ax.set_xlabel("R² on held out folds")
    ax.grid(axis="y", visible=False)
    ax.set_title("Imputation strategies", pad=18)
    _subtitle(ax, f"{model_label} with the same pipeline. Only the imputation changes. Whiskers show one fold std.")
    fig.savefig(path)
    plt.close(fig)


def plot_feature_funnel(funnel, path):
    names, counts = list(funnel.keys())[::-1], list(funnel.values())[::-1]
    fig, ax = plt.subplots(figsize=(7, 3))
    y_pos = np.arange(len(names))
    ax.barh(y_pos, counts, height=0.6, color=BLUE, edgecolor="white", linewidth=2)
    for i, count in enumerate(counts):
        ax.text(count + 8, i, str(count), va="center", fontsize=9)
    ax.set_yticks(y_pos, names)
    ax.set_xlim(0, max(counts) * 1.12)
    ax.set_xlabel("Number of features")
    ax.grid(axis="y", visible=False)
    ax.set_title("Feature selection", pad=18)
    _subtitle(ax, "Features left after each step. Fitted on the full training set.")
    fig.savefig(path)
    plt.close(fig)
