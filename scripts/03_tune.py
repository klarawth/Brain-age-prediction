"""Step 3. Tunes the pipeline and the models with Optuna.

Stage 1, "shared": correlation filter, PCA components and outlier handling, tested with LightGBM.
Stage 2, one per model: "lgbm", "rf", "svr", "ridge" and "lasso", each with its own number of
features and the shared settings from stage 1. Run stage 1 first.

    python scripts/03_tune.py shared          one stage
    python scripts/03_tune.py lgbm rf svr     several stages in a row
    python scripts/03_tune.py all             everything
    python scripts/03_tune.py --report        only redraw the figures

The trials are stored in outputs/tuning/optuna.db. An interrupted stage continues where it stopped
when it is started again. --fresh starts a stage from scratch.

Results:
    reports/tuning/best_params.json       best settings, read by the later steps
    reports/tuning/<stage>_trials.csv     every trial with its settings and score
    reports/tuning/param_importance.csv   how much each setting matters
    reports/figures/tuning_*.png          figures
"""

import argparse
import time

import pandas as pd

from brain_age.config import FIGURE_DIR, SEED, TUNING_DIR, TUNING_STORAGE, TUNING_TRIALS
from brain_age.plots import (
    plot_param_importance,
    plot_tuning_capping,
    plot_tuning_history,
    plot_tuning_n_features,
    plot_tuning_shared,
    plot_tuning_summary,
    set_style,
)
from brain_age.settings import load_best_params, save_best_params, shared_settings
from brain_age.tuning import (
    CLIP_GRID,
    DEFAULT_TRIALS,
    GRID_STAGES,
    N_FEATURES_GRID,
    STAGES,
    TuningData,
    best_entry,
    score_trial,
    trials_table,
)


def storage_url():
    TUNING_STORAGE.parent.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{TUNING_STORAGE}"


def make_study(stage, fresh):
    import optuna

    if fresh:
        try:
            optuna.delete_study(study_name=stage, storage=storage_url())
            print(f"{stage}: removed the earlier trials")
        except KeyError:
            pass

    if stage in GRID_STAGES:
        sampler = optuna.samplers.GridSampler({"n_features": N_FEATURES_GRID, "clip_z": CLIP_GRID}, seed=SEED)
        pruner = optuna.pruners.NopPruner()
    else:
        sampler = optuna.samplers.TPESampler(seed=SEED, n_startup_trials=8)
        pruner = optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=1)

    study = optuna.create_study(
        study_name=stage, storage=storage_url(), direction="maximize",
        sampler=sampler, pruner=pruner, load_if_exists=True,
    )
    if stage not in GRID_STAGES and len(study.trials) == 0:
        study.enqueue_trial(DEFAULT_TRIALS[stage])
    return study


def progress_printer(stage, n_target, started):
    import optuna

    def callback(study, trial):
        done = sum(t.state in (optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED) for t in study.trials)
        minutes = (time.time() - started) / 60
        best = study.best_value if any(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials) else float("nan")
        if trial.state == optuna.trial.TrialState.PRUNED:
            result = "stopped early"
        elif trial.value is not None:
            result = f"R2 {trial.value:.4f}"
        else:
            result = trial.state.name.lower()
        print(f"{stage}: trial {done}/{n_target}  {result:<14}  best {best:.4f}  ({minutes:.1f} min)", flush=True)

    return callback


def run_stage(stage, data, fresh):
    import optuna

    if stage != "shared" and "shared" not in load_best_params():
        print(f"{stage}: stage 'shared' has not been tuned yet. Using the default shared settings.")

    study = make_study(stage, fresh)
    n_target = TUNING_TRIALS[stage]
    finished = sum(t.state in (optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED) for t in study.trials)
    remaining = n_target - finished
    if remaining <= 0:
        print(f"{stage}: all {n_target} trials done already")
    else:
        print(f"{stage}: running {remaining} of {n_target} trials", flush=True)
        study.optimize(
            lambda trial: score_trial(trial, stage, data),
            n_trials=remaining,
            callbacks=[progress_printer(stage, n_target, time.time())],
            gc_after_trial=True,
        )

    TUNING_DIR.mkdir(parents=True, exist_ok=True)
    trials_table(study).to_csv(TUNING_DIR / f"{stage}_trials.csv", index=False)
    entry = best_entry(stage, study)
    save_best_params(stage, entry)
    print(f"{stage}: best R2 {study.best_value:.4f}")
    print(f"{stage}: best settings {entry}")
    save_importance(stage, study)


def save_importance(stage, study):
    import optuna

    if stage in GRID_STAGES:
        return
    path = TUNING_DIR / "param_importance.csv"
    table = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=["stage", "param", "importance"])
    table = table[table["stage"] != stage]
    try:
        importance = optuna.importance.get_param_importances(study)
    except (RuntimeError, ValueError, ImportError) as error:
        print(f"{stage}: parameter importance not available ({error})")
        return
    rows = pd.DataFrame({"stage": stage, "param": list(importance), "importance": list(importance.values())})
    pd.concat([table, rows], ignore_index=True).to_csv(path, index=False)


def warn_if_outdated():
    """Model stages that were tuned with other shared settings than the current ones."""
    best, shared = load_best_params(), shared_settings()
    for stage in STAGES[1:]:
        used = best.get(stage, {}).get("shared_used")
        if used is not None and used != shared:
            print(f"Note: '{stage}' was tuned with other shared settings. Run it again with --fresh.")


def draw_figures():
    trials = {}
    for stage in STAGES:
        path = TUNING_DIR / f"{stage}_trials.csv"
        if path.exists():
            trials[stage] = pd.read_csv(path)
    if not trials:
        print("No tuning results yet.")
        return

    set_style()
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    plot_tuning_history(trials, FIGURE_DIR / "tuning_history.png")
    plot_tuning_summary(trials, FIGURE_DIR / "tuning_summary.png")
    plot_tuning_n_features(trials, FIGURE_DIR / "tuning_n_features.png")
    plot_tuning_capping(trials, FIGURE_DIR / "tuning_capping.png")
    plot_tuning_shared(trials, FIGURE_DIR / "tuning_shared.png")
    importance_path = TUNING_DIR / "param_importance.csv"
    if importance_path.exists():
        plot_param_importance(pd.read_csv(importance_path), FIGURE_DIR / "tuning_importance.png")
    print(f"Saved tuning figures to {FIGURE_DIR}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stages", nargs="*", help=f"Stages to run: {', '.join(STAGES)} or all.")
    parser.add_argument("--fresh", action="store_true", help="Start the given stages from scratch.")
    parser.add_argument("--report", action="store_true", help="Only redraw the figures.")
    args = parser.parse_args()

    unknown = [s for s in args.stages if s not in STAGES and s != "all"]
    if unknown:
        parser.error(f"unknown stage(s): {', '.join(unknown)}. Choose from {', '.join(STAGES)} or all.")
    stages = list(STAGES) if "all" in args.stages else [s for s in STAGES if s in args.stages]
    if not args.report:
        if not stages:
            parser.error("name at least one stage, 'all' or --report")
        import optuna

        optuna.logging.set_verbosity(optuna.logging.WARNING)
        data = TuningData()
        for stage in stages:
            run_stage(stage, data, args.fresh)
        warn_if_outdated()
    draw_figures()


if __name__ == "__main__":
    main()
