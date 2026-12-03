from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
INTERIM_DIR = ROOT / "data" / "interim"
OUTPUT_DIR = ROOT / "outputs"
CV_DIR = OUTPUT_DIR / "cv"
IMPUTATION_CV_DIR = OUTPUT_DIR / "imputation"
TUNING_STORAGE = OUTPUT_DIR / "tuning" / "optuna.db"
REPORT_DIR = ROOT / "reports"
FIGURE_DIR = REPORT_DIR / "figures"
TUNING_DIR = REPORT_DIR / "tuning"
BEST_PARAMS_PATH = TUNING_DIR / "best_params.json"

SEED = 42
N_FOLDS = 5

# Imputation used by tuning, cross validation and the final model.
# MICE won the comparison in step 2. Set this to "iterative" to go back to the single imputation.
IMPUTATION = "mice"
MICE_N_IMPUTATIONS = 5
MICE_N_NEAREST_FEATURES = 100
MICE_MAX_ITER = 10

# Default settings. They are used until step 3 has written reports/tuning/best_params.json.
VARIANCE_THRESHOLD = 0.01
CORRELATION_THRESHOLD = 0.95
N_SELECTED_FEATURES = 200
N_PCA_COMPONENTS = 20
OUTLIER_MODE = "weight"
OUTLIER_TRAIN_Z_THRESHOLD = 3.0

# Label outliers for the comparison with and without them. Fixed, never tuned, never used to choose settings.
OUTLIER_Z_THRESHOLD = 3.0

# Tuning. A different fold split than the evaluation in step 4, so the tuned settings are not chosen
# on exactly the same split they are scored on.
TUNING_SEED = 7
TUNING_TRIALS = {"shared": 25, "lgbm": 40, "rf": 20, "svr": 40, "ridge": 40, "lasso": 40}
# MICE gives five datasets. Tuning uses only the first one to save time. Evaluation uses all of them.
TUNING_N_IMPUTATIONS = 1
