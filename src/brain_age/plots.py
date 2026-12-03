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
    """Adds a line to the caption that _save writes below the figure."""
    fig = ax.figure if hasattr(ax, "figure") else ax
    fig._captions = getattr(fig, "_captions", []) + [text]


def _save(fig, path):
    """Saves the figure with its caption below the plot, in italics as in a paper."""
    captions = getattr(fig, "_captions", [])
    if captions:
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        boxes = [ax.get_tightbbox(renderer) for ax in fig.axes if ax.get_visible()]
        boxes += [legend.get_window_extent(renderer) for legend in fig.legends]
        left = min(b.x0 for b in boxes)
        bottom = min(b.y0 for b in boxes) - 10 * fig.dpi / 72
        x, y = fig.transFigure.inverted().transform((left, bottom))
        fig.text(x, y, "\n".join(captions), ha="left", va="top", fontsize=9, style="italic",
                 color=TEXT_SECONDARY, linespacing=1.5)
    fig.savefig(path)


def _legend_below(ax):
    """Legend in one row below the x axis, so it never covers bars or labels."""
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles[::-1], labels[::-1], loc="upper left", bbox_to_anchor=(0, -0.11), ncol=2, fontsize=8.5)


def plot_model_comparison(results, n_outliers, n_subjects, path):
    """Mean CV R2 per model, scored on all subjects and without the label outliers.

    Each model gets two bars. The dots show the single folds.
    """
    results = results.sort_values("r2_mean")
    fig, ax = plt.subplots(figsize=(8.4, 0.75 * len(results) + 1.8))

    y_pos = np.arange(len(results))
    bar_h = 0.34
    series = [
        ("r2_clean_mean", "fold_scores_clean", BLUE_LIGHT, f"Without the {n_outliers} label outliers", -bar_h / 2),
        ("r2_mean", "fold_scores", BLUE, f"All {n_subjects} training subjects", bar_h / 2),
    ]
    right_edge = 0.0
    for mean_col, folds_col, color, label, offset in series:
        ax.barh(y_pos + offset, results[mean_col], height=bar_h, color=color, edgecolor="white", linewidth=2,
                label=label)
        for i, folds in enumerate(results[folds_col]):
            ax.scatter(folds, np.full(len(folds), i + offset), s=10, color=TEXT, alpha=0.5, zorder=3, linewidths=0)
        fold_max = results[folds_col].map(max)
        for i, (value, right) in enumerate(zip(results[mean_col], fold_max)):
            ax.text(max(value, right) + 0.012, i + offset, f"{value:.3f}", va="center", ha="left", fontsize=8.5,
                    color=TEXT)
        right_edge = max(right_edge, fold_max.max())

    ax.set_yticks(y_pos, results["label"])
    for tick, key in zip(ax.get_yticklabels(), results.index):
        if key == "stack":
            tick.set_fontweight("bold")
            tick.set_color(TEXT)
    ax.set_xlim(0, min(1.0, right_edge + 0.12))
    ax.set_xlabel("R² on held out folds")
    ax.grid(axis="y", visible=False)
    ax.set_title("Model comparison", pad=8)
    _subtitle(ax, "Mean of 5 fold CV, dots show the single folds. Dark bars: all subjects, the main score.\n"
                  "Light bars: without the label outliers, to show how much of the error they cause.")
    _legend_below(ax)
    _save(fig, path)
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
    ax.set_title(f"{model_label} predictions", pad=8)
    _subtitle(ax, "Each point is predicted by a model that never saw it.\nOrange points are the flagged label outliers.")
    ax.legend(loc="upper left")
    _save(fig, path)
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
    ax_mae.set_title("Error by age group", pad=8)
    _subtitle(ax_mae, "All subjects, age groups with at least 5 subjects.")

    bias_colors = [RED if b > 0 else BLUE for b in stats["bias"]]
    ax_bias.bar(x, stats["bias"], width=0.7, color=bias_colors, edgecolor="white", linewidth=2)
    ax_bias.axhline(0, color=TEXT_SECONDARY, linewidth=1)
    ax_bias.set_ylabel("Mean signed error (years)")
    ax_bias.set_title("Bias by age group", pad=8)
    _subtitle(ax_bias, "Right: above zero means the model predicts too old.")

    for ax in (ax_mae, ax_bias):
        ax.set_xticks(x, labels, rotation=45, ha="right")
        ax.set_xlabel("True age")
        ax.grid(axis="x", visible=False)

    fig.tight_layout()
    _save(fig, path)
    plt.close(fig)


def plot_imputation_comparison(results, model_label, path):
    """Mean CV R2 per imputation strategy, on all subjects and without the label outliers."""
    results = results.sort_values("r2_mean")
    fig, ax = plt.subplots(figsize=(8, 0.75 * len(results) + 1.9))
    y_pos = np.arange(len(results))
    bar_h = 0.34
    series = [
        ("r2_clean_mean", "r2_clean_std", BLUE_LIGHT, "Without the label outliers", -bar_h / 2),
        ("r2_mean", "r2_std", BLUE, "All training subjects (main score)", bar_h / 2),
    ]
    for mean_col, std_col, color, label, offset in series:
        ax.barh(y_pos + offset, results[mean_col], xerr=results[std_col], height=bar_h, color=color,
                edgecolor="white", linewidth=2, label=label,
                error_kw={"ecolor": TEXT_SECONDARY, "elinewidth": 1, "capsize": 3})
        for i, (value, std) in enumerate(zip(results[mean_col], results[std_col])):
            ax.text(value + std + 0.01, i + offset, f"{value:.3f}", va="center", fontsize=8.5, color=TEXT)

    ax.set_yticks(y_pos, results["label"])
    ax.set_xlim(0, min(1.0, (results["r2_clean_mean"] + results["r2_clean_std"]).max() + 0.12))
    ax.set_xlabel("R² on held out folds")
    ax.grid(axis="y", visible=False)
    ax.set_title("Imputation strategies", pad=8)
    _subtitle(ax, f"{model_label} with the same pipeline. Only the imputation changes.\n"
                  "Mean of 5 fold CV, whiskers show one fold std.")
    _legend_below(ax)
    _save(fig, path)
    plt.close(fig)


def plot_feature_funnel(shared_steps, per_model, path):
    """Features left after the shared filters, then the number each model selects."""
    names = list(shared_steps) + [f"Selected for {name}" for name in per_model]
    counts = list(shared_steps.values()) + list(per_model.values())
    colors = [BLUE] * len(shared_steps) + [BLUE_LIGHT] * len(per_model)
    names, counts, colors = names[::-1], counts[::-1], colors[::-1]

    fig, ax = plt.subplots(figsize=(7.5, 0.42 * len(names) + 1.3))
    y_pos = np.arange(len(names))
    ax.barh(y_pos, counts, height=0.6, color=colors, edgecolor="white", linewidth=2)
    for i, count in enumerate(counts):
        ax.text(count + 8, i, str(count), va="center", fontsize=9)
    ax.set_yticks(y_pos, names)
    ax.set_xlim(0, max(counts) * 1.12)
    ax.set_xlabel("Number of features")
    ax.grid(axis="y", visible=False)
    ax.set_title("Feature selection", pad=8)
    _subtitle(ax, "Dark bars: features left after each shared filter. Light bars: features each model selects.\n"
                  "PCA components come on top. Fitted on the full training set.")
    _save(fig, path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Tuning figures. They read the trial tables in reports/tuning, so they can be redrawn without Optuna.
# ---------------------------------------------------------------------------

STAGE_LABELS = {
    "shared": "Shared settings (with LightGBM)",
    "lgbm": "LightGBM",
    "rf": "Random Forest",
    "svr": "SVR",
    "ridge": "Ridge",
    "lasso": "Lasso",
}


PARAM_LABELS = {
    "n_features": "Selected features",
    "correlation_threshold": "Correlation filter",
    "n_pca_components": "PCA components",
    "outlier_mode": "Outlier handling",
    "outlier_z_threshold": "Outlier threshold",
    "n_estimators": "Number of trees",
    "learning_rate": "Learning rate",
    "num_leaves": "Leaves per tree",
    "min_child_samples": "Min. subjects per leaf",
    "subsample": "Share of subjects per tree",
    "colsample_bytree": "Share of features per tree",
    "reg_alpha": "L1 penalty",
    "reg_lambda": "L2 penalty",
    "min_split_gain": "Min. gain per split",
    "max_features": "Share of features per split",
    "min_samples_leaf": "Min. subjects per leaf",
    "max_depth": "Max. depth",
    "C": "C (strength of fit)",
    "epsilon": "Tolerance band",
    "gamma_factor": "Kernel reach",
}


def _figure_header(fig, title, caption=None):
    """Title at a fixed distance from the top edge. The caption goes below the figure."""
    height = fig.get_figheight()
    fig.text(0.01, 1 - 0.22 / height, title, fontweight="bold", fontsize=12, ha="left", va="top", color=TEXT)
    if caption:
        _subtitle(fig, caption)
    return 1 - 0.5 / height


def _grid(n_panels, ncols=3, width=11.5, height=3.1):
    nrows = int(np.ceil(n_panels / ncols))
    ncols = min(ncols, n_panels)
    fig, axes = plt.subplots(nrows, ncols, figsize=(width * ncols / 3, height * nrows), squeeze=False)
    for ax in axes.ravel()[n_panels:]:
        ax.set_visible(False)
    return fig, axes.ravel()[:n_panels]


def _y_limits(ax, values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return
    top = values.max()
    bottom = max(values.min(), top - 0.15)
    pad = 0.1 * max(top - bottom, 0.01)
    ax.set_ylim(bottom - pad, top + pad)


def plot_tuning_history(trials, path):
    """Score of every trial in order, with the best score so far as a line.

    trials maps a stage key to its trial table. The default settings are marked in orange.
    """
    stages = [k for k in STAGE_LABELS if k in trials]
    fig, axes = _grid(len(stages))
    for ax, key in zip(axes, stages):
        df = trials[key].sort_values("number")
        done = df[df["state"] == "COMPLETE"]
        n_pruned = int((df["state"] == "PRUNED").sum())
        ax.scatter(done["number"], done["value"], s=16, color=GRAY, linewidths=0, zorder=2, label="Trial")
        best = done["value"].cummax()
        ax.step(done["number"], best, where="post", color=BLUE, linewidth=2, zorder=3, label="Best so far")
        default = done[done["is_default"]]
        if len(default):
            ax.scatter(default["number"], default["value"], s=40, color=ORANGE, edgecolor="white", linewidths=0.8,
                       zorder=4, label="Default settings")
        _y_limits(ax, done["value"])
        ax.set_title(f"{STAGE_LABELS[key]}\n{len(done)} finished, {n_pruned} stopped early", fontsize=10, pad=6)
        ax.set_xlabel("Trial")
        ax.set_ylabel("R², all subjects")
    handles, labels = axes[0].get_legend_handles_labels()
    top = _figure_header(fig, "Tuning progress", "Each grey dot is one finished trial. Trials stopped early are not shown.")
    fig.legend(handles, labels, loc="lower left", bbox_to_anchor=(0.01, 0.0), ncol=3, fontsize=9)
    fig.tight_layout(rect=(0, 0.06, 1, top))
    _save(fig, path)
    plt.close(fig)


def plot_tuning_summary(trials, path):
    """R² of the default settings next to the best tuned settings, per stage."""
    rows = []
    for key in STAGE_LABELS:
        if key not in trials:
            continue
        done = trials[key][trials[key]["state"] == "COMPLETE"]
        default = done.loc[done["is_default"], "value"]
        if len(done) and len(default):
            rows.append((STAGE_LABELS[key], float(default.iloc[0]), float(done["value"].max())))
    if not rows:
        return
    labels, defaults, tuned = zip(*rows[::-1])
    fig, ax = plt.subplots(figsize=(8, 0.75 * len(rows) + 1.8))
    y_pos = np.arange(len(rows))
    bar_h = 0.34
    ax.barh(y_pos - bar_h / 2, defaults, height=bar_h, color=BLUE_LIGHT, edgecolor="white", linewidth=2,
            label="Default settings")
    ax.barh(y_pos + bar_h / 2, tuned, height=bar_h, color=BLUE, edgecolor="white", linewidth=2, label="Tuned")
    for i, (d, t) in enumerate(zip(defaults, tuned)):
        ax.text(d + 0.01, i - bar_h / 2, f"{d:.3f}", va="center", fontsize=8.5)
        ax.text(t + 0.01, i + bar_h / 2, f"{t:.3f}  (+{t - d:.3f})", va="center", fontsize=8.5)
    ax.set_yticks(y_pos, labels)
    ax.set_xlim(0, min(1.0, max(tuned) + 0.15))
    ax.set_xlabel("R² on all subjects, mean of 5 tuning folds")
    ax.grid(axis="y", visible=False)
    ax.set_title("Effect of tuning", pad=8)
    _subtitle(ax, "Scored on the tuning folds, so the tuned values are slightly optimistic.\n"
                  "Step 4 scores the final settings on a different fold split.")
    _legend_below(ax)
    _save(fig, path)
    plt.close(fig)


def plot_tuning_n_features(trials, path):
    """R² against the number of selected features, one panel per model."""
    stages = [k for k in ("ridge", "lasso", "rf", "lgbm", "svr") if k in trials]
    if not stages:
        return
    fig, axes = _grid(len(stages))
    for ax, key in zip(axes, stages):
        done = trials[key][trials[key]["state"] == "COMPLETE"]
        x, y = done["param_n_features"], done["value"]
        if key in ("ridge", "lasso"):
            # every number of features is tried with several caps: the line follows the best cap
            best_per_n = done.groupby("param_n_features")["value"].max()
            ax.plot(best_per_n.index, best_per_n.values, color=BLUE, linewidth=2, zorder=2)
        ax.scatter(x, y, s=16, color=BLUE, alpha=0.6, linewidths=0, zorder=3)
        best = done.loc[done["value"].idxmax()]
        ax.scatter([best["param_n_features"]], [best["value"]], s=46, color=ORANGE, edgecolor="white",
                   linewidths=0.8, zorder=4)
        ax.annotate(f"best: {int(best['param_n_features'])}", (best["param_n_features"], best["value"]),
                    textcoords="offset points", xytext=(6, 6), fontsize=8.5)
        _y_limits(ax, y)
        ax.set_title(STAGE_LABELS[key], fontsize=10, pad=6)
        ax.set_xlabel("Selected features")
        ax.set_ylabel("R², all subjects")
    top = _figure_header(fig, "How many features each model needs",
                         "Each point is one tuning trial. Ridge and Lasso try every value, the others a guided sample.")
    fig.tight_layout(rect=(0, 0, 1, top))
    _save(fig, path)
    plt.close(fig)


def plot_tuning_capping(trials, path):
    """Best R² per cap of the features, for Ridge and Lasso."""
    stages = [k for k in ("ridge", "lasso") if k in trials and "param_clip_z" in trials[k]]
    if not stages:
        return
    fig, axes = _grid(len(stages), ncols=2, width=9, height=3.4)
    for ax, key in zip(axes, stages):
        done = trials[key][trials[key]["state"] == "COMPLETE"].copy()
        done["cap"] = done["param_clip_z"].map(lambda v: "none" if pd.isna(v) else f"{v:g}")
        order = ["none"] + [c for c in sorted(done["cap"].unique(), key=lambda c: float(c) if c != "none" else 0)
                            if c != "none"]
        best = done.groupby("cap")["value"].max().reindex(order)
        x = np.arange(len(best))
        colors = [GRAY if c == "none" else BLUE for c in best.index]
        ax.bar(x, best.values, width=0.6, color=colors, edgecolor="white", linewidth=2)
        for i, v in enumerate(best.values):
            ax.text(i, v + 0.005, f"{v:.3f}", ha="center", va="bottom", fontsize=8.5)
        ax.set_xticks(x, best.index)
        ax.set_ylim(0, best.max() + 0.08)
        ax.set_xlabel("Cap (standard deviations)")
        ax.set_ylabel("Best R², all subjects")
        ax.grid(axis="x", visible=False)
        ax.set_title(STAGE_LABELS[key], fontsize=10, pad=6)
    top = _figure_header(fig, "Capping extreme feature values",
                         "Best score per cap over all numbers of features. Grey: no capping.")
    fig.tight_layout(rect=(0, 0, 1, top))
    _save(fig, path)
    plt.close(fig)


def plot_tuning_shared(trials, path):
    """Score of every trial per value of the shared settings."""
    if "shared" not in trials:
        return
    done = trials["shared"][trials["shared"]["state"] == "COMPLETE"].copy()
    panels = [
        ("param_correlation_threshold", "Correlation filter", lambda v: "none" if v >= 1 else f"{v:.2f}"),
        ("param_n_pca_components", "PCA components", lambda v: str(int(v))),
        ("param_outlier_mode", "Outlier handling", str),
        ("param_outlier_z_threshold", "Outlier threshold (drop only)", lambda v: f"{v:.1f}"),
    ]
    panels = [p for p in panels if p[0] in done]
    fig, axes = _grid(len(panels), ncols=4, width=13, height=3.6)
    best_number = done.loc[done["value"].idxmax(), "number"] if len(done) else None
    rng = np.random.default_rng(0)
    for ax, (col, title, fmt) in zip(axes, panels):
        sub = done.dropna(subset=[col])
        cats = sorted(sub[col].unique(), key=lambda v: (isinstance(v, str), v))
        for i, cat in enumerate(cats):
            vals = sub[sub[col] == cat]
            jitter = rng.uniform(-0.15, 0.15, len(vals))
            ax.scatter(i + jitter, vals["value"], s=16, color=BLUE, alpha=0.55, linewidths=0, zorder=2)
            ax.hlines(vals["value"].mean(), i - 0.28, i + 0.28, color=TEXT, linewidth=2, zorder=3)
            hit = vals[vals["number"] == best_number]
            if len(hit):
                ax.scatter([i], hit["value"], s=46, color=ORANGE, edgecolor="white", linewidths=0.8, zorder=4)
        ax.set_xticks(range(len(cats)), [fmt(c) for c in cats])
        ax.set_xlim(-0.6, len(cats) - 0.4)
        _y_limits(ax, done["value"])
        ax.set_title(title, fontsize=10, pad=6)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("R², all subjects")
    top = _figure_header(fig, "Shared settings",
                         "Each dot is one trial with LightGBM. Black lines show the mean, the orange dot the best trial.")
    fig.tight_layout(rect=(0, 0, 1, top))
    _save(fig, path)
    plt.close(fig)


def plot_param_importance(importance, path):
    """How much each setting explains the differences between trials, per stage.

    importance is a table with the columns stage, param and importance.
    """
    stages = [k for k in STAGE_LABELS if k in set(importance["stage"]) and k not in ("ridge", "lasso")]
    if not stages:
        return
    fig, axes = _grid(len(stages), ncols=2, width=11, height=0.32 * importance.groupby("stage").size().max() + 1.4)
    for ax, key in zip(axes, stages):
        sub = importance[importance["stage"] == key].sort_values("importance")
        y_pos = np.arange(len(sub))
        ax.barh(y_pos, sub["importance"], height=0.6, color=BLUE, edgecolor="white", linewidth=2)
        for i, v in enumerate(sub["importance"]):
            ax.text(v + 0.01, i, f"{v:.2f}", va="center", fontsize=8.5)
        ax.set_yticks(y_pos, [PARAM_LABELS.get(p, p) for p in sub["param"]])
        ax.set_xlim(0, min(1.0, sub["importance"].max() + 0.15))
        ax.grid(axis="y", visible=False)
        ax.set_title(STAGE_LABELS[key], fontsize=10, pad=6)
        ax.set_xlabel("Importance")
    top = _figure_header(fig, "Which settings matter",
                         "Share of the differences between trials that each setting explains (Optuna's fANOVA importance).")
    fig.tight_layout(rect=(0, 0, 1, top))
    _save(fig, path)
    plt.close(fig)


def plot_ensemble_weights(weights, path):
    """Weight of each model in the stacking ensemble."""
    weights = weights.sort_values("weight")
    fig, ax = plt.subplots(figsize=(7, 0.45 * len(weights) + 1.4))
    y_pos = np.arange(len(weights))
    ax.barh(y_pos, weights["weight"], height=0.6, color=BLUE, edgecolor="white", linewidth=2)
    for i, v in enumerate(weights["weight"]):
        ax.text(v + 0.01, i, f"{v:.2f}", va="center", fontsize=9)
    ax.set_yticks(y_pos, weights["label"])
    ax.set_xlim(0, max(1.0, weights["weight"].max() + 0.12))
    ax.set_xlabel("Weight in the ensemble")
    ax.grid(axis="y", visible=False)
    ax.set_title("Ensemble weights", pad=8)
    _subtitle(ax, "Weights of the final ridge model that combines the predictions. Only positive weights are allowed.\n"
                  "Mean over the imputed datasets.")
    _save(fig, path)
    plt.close(fig)
