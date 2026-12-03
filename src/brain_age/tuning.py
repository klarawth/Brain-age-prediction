"""Search spaces and scoring for the hyperparameter tuning with Optuna.

Stage 1 ("shared") tunes the settings that every model shares, with LightGBM as the test model.
Stage 2 tunes each model on its own, with the shared settings from stage 1.

Each trial is scored by 5 fold cross validation on a fold split of its own (TUNING_SEED). The score
is the R² on all held out subjects, label outliers included. The R² without the label outliers is
recorded for every trial as extra information, but never used to choose settings. A trial that is
clearly worse than the median of the earlier trials after the first folds is stopped early.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold

from brain_age.config import (
    IMPUTATION,
    N_FOLDS,
    OUTPUT_DIR,
    REPORT_DIR,
    SEED,
    TUNING_N_IMPUTATIONS,
    TUNING_SEED,
)
from brain_age.data import load_imputations, load_train
from brain_age.models import make_model
from brain_age.features import ModelPipeline
from brain_age.outliers import outlier_weights, training_outlier_scores
from brain_age.settings import DEFAULT_MODELS, DEFAULT_SHARED, shared_settings

STAGES = ("shared", "lgbm", "rf", "svr", "ridge", "lasso")
GRID_STAGES = ("ridge", "lasso")
N_FEATURES_GRID = list(range(50, 401, 50))
# Ridge and Lasso pass extreme feature values on to the prediction in full, so their features can be
# capped. None is no capping, the other values are standard deviations.
CLIP_GRID = [None, 2.0, 2.5, 3.0, 4.0]

# Values of the default settings, enqueued as trial 0 so every stage shows the gain over the defaults.
DEFAULT_TRIALS = {
    "shared": {
        "correlation_threshold": DEFAULT_SHARED["correlation_threshold"],
        "n_pca_components": DEFAULT_SHARED["n_pca_components"],
        "outlier_mode": DEFAULT_SHARED["outlier_mode"],
        "n_features": DEFAULT_MODELS["lgbm"]["n_features"],
    },
    "lgbm": {"n_features": DEFAULT_MODELS["lgbm"]["n_features"], **DEFAULT_MODELS["lgbm"]["params"]},
    "rf": {"n_features": DEFAULT_MODELS["rf"]["n_features"], **DEFAULT_MODELS["rf"]["params"]},
    "svr": {"n_features": DEFAULT_MODELS["svr"]["n_features"], **DEFAULT_MODELS["svr"]["params"]},
    "ridge": {"n_features": DEFAULT_MODELS["ridge"]["n_features"], **DEFAULT_MODELS["ridge"]["params"]},
    "lasso": {"n_features": DEFAULT_MODELS["lasso"]["n_features"], **DEFAULT_MODELS["lasso"]["params"]},
}


def suggest(trial, stage):
    """Draws the settings of one trial. Returns (shared settings, n_features, model key, model params)."""
    n_features = trial.suggest_int("n_features", 50, 400, step=25)

    if stage == "shared":
        mode = trial.suggest_categorical("outlier_mode", ["weight", "drop", "none"])
        shared = {
            "correlation_threshold": trial.suggest_categorical("correlation_threshold", [0.90, 0.95, 0.98, 1.0]),
            "n_pca_components": trial.suggest_categorical("n_pca_components", [0, 10, 20, 40, 60, 80]),
            "outlier_mode": mode,
            "outlier_z_threshold": (
                trial.suggest_categorical("outlier_z_threshold", [2.5, 3.0, 3.5, 4.0])
                if mode == "drop" else DEFAULT_SHARED["outlier_z_threshold"]
            ),
        }
        return shared, n_features, "lgbm", dict(DEFAULT_MODELS["lgbm"]["params"])

    shared = shared_settings()
    if stage == "lgbm":
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 600, step=50),
            "learning_rate": trial.suggest_float("learning_rate", 0.03, 0.15, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 8, 48),
            "min_child_samples": trial.suggest_int("min_child_samples", 10, 60),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.2, 0.8),
            "reg_alpha": trial.suggest_float("reg_alpha", 0.01, 50.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.01, 50.0, log=True),
            "min_split_gain": trial.suggest_float("min_split_gain", 0.0, 1.0),
        }
    elif stage == "rf":
        params = {
            "max_features": trial.suggest_categorical("max_features", ["sqrt", 0.1, 0.2, 0.33, 0.5]),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
            "max_depth": trial.suggest_categorical("max_depth", [10, 20, None]),
        }
    elif stage == "svr":
        params = {
            "C": trial.suggest_float("C", 1.0, 1000.0, log=True),
            "epsilon": trial.suggest_float("epsilon", 0.1, 5.0, log=True),
            "gamma_factor": trial.suggest_float("gamma_factor", 0.1, 10.0, log=True),
        }
    elif stage in GRID_STAGES:
        params = {"clip_z": trial.suggest_categorical("clip_z", CLIP_GRID)}
    else:
        raise ValueError(f"Unknown stage: {stage}")
    return shared, n_features, stage, params


class TuningData:
    """Data, folds and outlier scores for tuning. The outlier scores are cached on disk."""

    def __init__(self):
        datasets = load_imputations(IMPUTATION, limit=TUNING_N_IMPUTATIONS)
        _, y = load_train()
        self.X = [X_train.to_numpy() for X_train, _ in datasets]
        self.y = y.loc[datasets[0][0].index].to_numpy()
        ids = datasets[0][0].index.astype(int)

        outlier_path = REPORT_DIR / "label_outliers.csv"
        if not outlier_path.exists():
            raise SystemExit("reports/label_outliers.csv not found. It is part of the repository, restore it with git.")
        self.keep_eval = ~ids.isin(pd.read_csv(outlier_path)["id"])

        self.folds = list(KFold(n_splits=N_FOLDS, shuffle=True, random_state=TUNING_SEED).split(self.X[0]))
        self.z = [self._outlier_scores(k, X) for k, X in enumerate(self.X)]

    def _outlier_scores(self, k, X):
        path = OUTPUT_DIR / "tuning" / f"outlier_scores_{IMPUTATION}_{k + 1}_seed{TUNING_SEED}.npz"
        if path.exists():
            stored = np.load(path)
            return [stored[f"fold{i}"] for i in range(len(self.folds))]
        print(f"Detecting training outliers in each tuning fold (dataset {k + 1}). This runs once.", flush=True)
        scores = [training_outlier_scores(X[train], self.y[train], random_state=SEED) for train, _ in self.folds]
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, **{f"fold{i}": z for i, z in enumerate(scores)})
        return scores


def is_default(params, stage):
    """True if the trial uses exactly the default settings of the stage."""
    return dict(params) == DEFAULT_TRIALS[stage]


def score_trial(trial, stage, data):
    """Cross validated R² on all subjects. Reports after each fold so that bad trials can stop early."""
    import optuna

    shared, n_features, model_key, params = suggest(trial, stage)
    clean_scores, all_scores = [], []
    for i, (train, val) in enumerate(data.folds):
        predictions = []
        for X, z in zip(data.X, data.z):
            weights, keep = outlier_weights(z[i], shared["outlier_mode"], shared["outlier_z_threshold"])
            model_params = {k: v for k, v in params.items() if k != "clip_z"}
            pipeline = ModelPipeline(
                make_model(model_key, model_params),
                n_features=n_features,
                correlation_threshold=shared["correlation_threshold"],
                n_pca_components=shared["n_pca_components"],
                clip_z=params.get("clip_z"),
            )
            pipeline.fit(X[train][keep], data.y[train][keep], sample_weight=weights)
            predictions.append(pipeline.predict(X[val]))
        pred = np.mean(predictions, axis=0)
        keep_val = data.keep_eval[val]
        clean_scores.append(r2_score(data.y[val][keep_val], pred[keep_val]))
        all_scores.append(r2_score(data.y[val], pred))

        trial.report(float(np.mean(all_scores)), i)
        if trial.should_prune():
            raise optuna.TrialPruned()

    trial.set_user_attr("is_default", is_default(trial.params, stage))
    trial.set_user_attr("r2_clean", float(np.mean(clean_scores)))
    trial.set_user_attr("r2_std", float(np.std(all_scores)))
    return float(np.mean(all_scores))


def best_entry(stage, study):
    """The best settings of a stage in the format of best_params.json."""
    params = dict(study.best_trial.params)
    entry = {"r2": round(study.best_value, 4)}
    if stage == "shared":
        mode = params["outlier_mode"]
        entry.update({
            "correlation_threshold": params["correlation_threshold"],
            "n_pca_components": params["n_pca_components"],
            "outlier_mode": mode,
            "outlier_z_threshold": params.get("outlier_z_threshold", DEFAULT_SHARED["outlier_z_threshold"]),
        })
        return entry
    n_features = params.pop("n_features")
    entry.update({"n_features": n_features, "params": params, "shared_used": shared_settings()})
    return entry


def trials_table(study):
    rows = []
    for t in study.trials:
        row = {
            "number": t.number,
            "state": t.state.name,
            "value": t.value,
            "r2_clean": t.user_attrs.get("r2_clean"),
            "r2_std": t.user_attrs.get("r2_std"),
            "is_default": bool(t.user_attrs.get("is_default", False)),
            "seconds": t.duration.total_seconds() if t.duration else None,
        }
        row.update({f"param_{k}": v for k, v in t.params.items()})
        rows.append(row)
    return pd.DataFrame(rows)
