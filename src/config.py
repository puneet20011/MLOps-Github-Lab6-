"""All paths, column names and alert thresholds live here (one place to tweak)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_CSV = ROOT / "data" / "california_housing.csv"
BATCH_DIR = ROOT / "data" / "batches"
MODEL_PATH = ROOT / "models" / "model.joblib"
BASELINE_PATH = ROOT / "models" / "baseline.json"
REPORT_DIR = ROOT / "reports"
WORKSPACE_DIR = ROOT / "workspace"

FEATURES = [
    "MedInc", "HouseAge", "AveRooms", "AveBedrms",
    "Population", "AveOccup", "Latitude", "Longitude",
]
TARGET = "MedHouseVal"
PREDICTION = "prediction"

# A column "drifts" when its Wasserstein distance (normed) is >= this value.
DRIFT_METHOD = "wasserstein"
COLUMN_DRIFT_THRESHOLD = 0.1
# Alert when this share of the 8 features (or more) has drifted. 0.25 = 2 of 8.
DRIFT_SHARE_LIMIT = 0.25
# Alert when MAE on the new batch is this much worse than at launch. 0.20 = 20%.
MAE_INCREASE_LIMIT = 0.20

SEED = 42
