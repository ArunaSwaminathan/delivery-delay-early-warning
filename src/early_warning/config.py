"""Configuration for the delivery-delay early warning."""

from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[2]
SOURCE_PATH = PROJECT_DIR / "data" / "line_items.parquet"
ARTIFACT_DIR = PROJECT_DIR / "artifacts"
MODEL_DIR = ARTIFACT_DIR / "models"
WAREHOUSE_PATH = ARTIFACT_DIR / "early_warning.duckdb"

STAGES = ["verify", "fill", "qc", "ship", "deliver"]

# Tolerance per stage in hours: the service promise for that step. A line item is
# flagged when its predicted P90 time for a stage is above this.
TOLERANCE_HOURS = {"verify": 18.0, "fill": 24.0, "qc": 6.0, "ship": 12.0, "deliver": 96.0}

QUANTILE = 0.90

# Known when a line item enters a stage
CATEGORICAL = ["warehouse", "product_type"]
NUMERIC = ["queue_24h", "hour", "dow", "is_weekend", "after_hours", "needs_approval", "cold_chain", "expedited"]

TRAIN_DAYS = 120
TEST_DAYS = 28

LGBM_PARAMS = dict(
    n_estimators=300,
    learning_rate=0.05,
    num_leaves=31,
    min_child_samples=50,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.9,
    random_state=42,
    verbose=-1,
)

# Drift check: if a stage model's P90 covers fewer than this share of recent items, retrain or investigate.
MIN_P90_COVERAGE = 0.85

ALERTS_TABLE = "stage_alerts"
METRICS_TABLE = "stage_model_metrics"
