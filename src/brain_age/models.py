import numpy as np
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
    StackingRegressor,
)
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline

from brain_age.config import N_FOLDS, SEED
from brain_age.features import feature_steps
from brain_age.outliers import OutlierWeightedRegressor

MODEL_NAMES = {
    "ridge": "Ridge",
    "rf": "Random Forest",
    "et": "Extra Trees",
    "gb": "Gradient Boosting",
    "hgb": "Hist Gradient Boosting",
    "xgb": "XGBoost",
    "lgbm": "LightGBM",
    "catboost": "CatBoost",
    "stack": "Stacking Ensemble",
}

BASELINE_MODELS = ("ridge",)


def _gradient_boosting_libraries(seed):
    """Optional boosting libraries with hyperparameters tuned by Optuna on 5 fold CV."""
    models = {}
    try:
        from xgboost import XGBRegressor

        models["xgb"] = XGBRegressor(
            n_estimators=1228,
            max_depth=4,
            learning_rate=0.017,
            subsample=0.63,
            colsample_bytree=0.91,
            reg_alpha=18.4,
            reg_lambda=0.1,
            random_state=seed,
            n_jobs=-1,
        )
    except ImportError:
        pass
    try:
        from lightgbm import LGBMRegressor

        models["lgbm"] = LGBMRegressor(
            n_estimators=791,
            max_depth=4,
            learning_rate=0.046,
            num_leaves=136,
            subsample=0.86,
            colsample_bytree=0.74,
            reg_alpha=5.57,
            reg_lambda=9.27,
            random_state=seed,
            n_jobs=-1,
            verbose=-1,
        )
    except ImportError:
        pass
    try:
        from catboost import CatBoostRegressor

        models["catboost"] = CatBoostRegressor(
            iterations=308,
            depth=4,
            learning_rate=0.087,
            l2_leaf_reg=1.94,
            random_seed=seed,
            verbose=0,
            allow_writing_files=False,
        )
    except ImportError:
        pass
    return models


def base_models(seed=SEED):
    models = {
        "ridge": RidgeCV(alphas=np.logspace(-2, 3, 20)),
        "rf": RandomForestRegressor(
            n_estimators=300, max_depth=15, min_samples_split=5, min_samples_leaf=2, random_state=seed, n_jobs=-1
        ),
        "et": ExtraTreesRegressor(
            n_estimators=300, max_depth=15, min_samples_split=5, min_samples_leaf=2, random_state=seed, n_jobs=-1
        ),
        "gb": GradientBoostingRegressor(
            n_estimators=200, max_depth=5, learning_rate=0.1, subsample=0.8, random_state=seed
        ),
        "hgb": HistGradientBoostingRegressor(
            max_iter=500, max_depth=6, learning_rate=0.05, l2_regularization=1.0, min_samples_leaf=20, random_state=seed
        ),
    }
    models.update(_gradient_boosting_libraries(seed))
    return models


def stacking_ensemble(seed=SEED):
    """Stacks every non baseline model with a ridge meta learner."""
    estimators = [(name, model) for name, model in base_models(seed).items() if name not in BASELINE_MODELS]
    return StackingRegressor(
        estimators=estimators,
        final_estimator=RidgeCV(alphas=[0.1, 1.0, 10.0, 100.0]),
        cv=KFold(n_splits=N_FOLDS, shuffle=True, random_state=seed),
    )


def all_models(seed=SEED):
    models = base_models(seed)
    models["stack"] = stacking_ensemble(seed)
    return models


def build_pipeline(model):
    """Feature pipeline followed by the outlier weighted regressor."""
    return Pipeline(feature_steps() + [("model", OutlierWeightedRegressor(model))])
