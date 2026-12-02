from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
INTERIM_DIR = ROOT / "data" / "interim"
OUTPUT_DIR = ROOT / "outputs"
CV_DIR = OUTPUT_DIR / "cv"
REPORT_DIR = ROOT / "reports"
FIGURE_DIR = REPORT_DIR / "figures"

SEED = 42
N_FOLDS = 5

IMPUTATION = "iterative"
VARIANCE_THRESHOLD = 0.01
CORRELATION_THRESHOLD = 0.95
N_SELECTED_FEATURES = 200
N_PCA_COMPONENTS = 20
OUTLIER_Z_THRESHOLD = 3.0
