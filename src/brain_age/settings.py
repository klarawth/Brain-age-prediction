"""Settings of the pipeline and the models.

The defaults below are used until step 3 (tuning) has written reports/tuning/best_params.json.
After that the tuned values replace the defaults, stage by stage. A stage that has not been
tuned yet keeps its defaults.
"""

import json

from brain_age.config import (
    BEST_PARAMS_PATH,
    CORRELATION_THRESHOLD,
    N_PCA_COMPONENTS,
    N_SELECTED_FEATURES,
    OUTLIER_MODE,
    OUTLIER_TRAIN_Z_THRESHOLD,
)

DEFAULT_SHARED = {
    "correlation_threshold": CORRELATION_THRESHOLD,
    "n_pca_components": N_PCA_COMPONENTS,
    "outlier_mode": OUTLIER_MODE,
    "outlier_z_threshold": OUTLIER_TRAIN_Z_THRESHOLD,
}

DEFAULT_MODELS = {
    # clip_z caps the standardised features for the linear models. None means no capping.
    "ridge": {"n_features": N_SELECTED_FEATURES, "params": {"clip_z": None}},
    "lasso": {"n_features": N_SELECTED_FEATURES, "params": {"clip_z": None}},
    "rf": {
        "n_features": N_SELECTED_FEATURES,
        "params": {"max_features": 0.33, "min_samples_leaf": 2, "max_depth": None},
    },
    "lgbm": {
        "n_features": N_SELECTED_FEATURES,
        "params": {
            "n_estimators": 400,
            "learning_rate": 0.05,
            "num_leaves": 16,
            "min_child_samples": 20,
            "subsample": 0.8,
            "colsample_bytree": 0.5,
            "reg_alpha": 1.0,
            "reg_lambda": 5.0,
            "min_split_gain": 0.0,
        },
    },
    "svr": {"n_features": N_SELECTED_FEATURES, "params": {"C": 30.0, "epsilon": 1.0, "gamma_factor": 1.0}},
}


def load_best_params():
    if BEST_PARAMS_PATH.exists():
        return json.loads(BEST_PARAMS_PATH.read_text())
    return {}


def save_best_params(stage, entry):
    """Stores the best settings of one tuning stage and keeps the other stages."""
    best = load_best_params()
    best[stage] = entry
    BEST_PARAMS_PATH.parent.mkdir(parents=True, exist_ok=True)
    BEST_PARAMS_PATH.write_text(json.dumps(best, indent=2))


def shared_settings():
    settings = dict(DEFAULT_SHARED)
    tuned = load_best_params().get("shared", {})
    settings.update({k: v for k, v in tuned.items() if k in DEFAULT_SHARED})
    return settings


def model_settings(key):
    """Number of selected features and model parameters of one model, tuned if available."""
    default = DEFAULT_MODELS[key]
    tuned = load_best_params().get(key)
    if tuned is None:
        return default["n_features"], dict(default["params"])
    params = dict(default["params"])
    params.update(tuned.get("params", {}))
    return tuned.get("n_features", default["n_features"]), params


def is_tuned(key):
    return key in load_best_params()
