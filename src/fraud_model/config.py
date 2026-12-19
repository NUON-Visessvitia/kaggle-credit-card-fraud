"""Paths, column names and model settings in one place."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

TARGET = "is_fraud"
ID_COLUMN = "id"

# Text columns that XGBoost should treat as categories
TEXT_COLUMNS = ["merchant_category", "card_type", "auth_method", "channel", "device_type"]

# The 11 columns the first model used (kept for the baseline comparison)
OLD_FEATURES = [
    "cvv_retry_count", "velocity_score", "is_ai_generated_scam_attempt",
    "ip_country_mismatch", "used_vpn", "is_new_merchant", "customer_age",
    "txn_count_last_24h", "billing_shipping_mismatch",
    "is_foreign_transaction", "merchant_risk_score",
]

RANDOM_STATE = 42
VAL_SIZE = 0.2    # 20% held back as the final exam
STOP_SIZE = 0.2   # 20% of the rest used for early stopping

NEW_MODEL_PARAMS = dict(
    learning_rate=0.05,
    max_depth=3,
    subsample=0.8,
    colsample_bytree=0.8,
    enable_categorical=True,
    tree_method="hist",
    random_state=RANDOM_STATE,
    n_jobs=-1,
)
MAX_TREES = 4000
EARLY_STOPPING_ROUNDS = 100
