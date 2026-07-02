from __future__ import annotations

import os
from pathlib import Path
from typing import List

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

APP_TITLE = "Olist Late Delivery Prediction API"
APP_VERSION = "0.1.0"

MLFLOW_TRACKING_URI = os.getenv("MLFLOW_URL", "http://185.50.38.163:33014")
MLFLOW_TRACKING_USERNAME = os.getenv("MLFLOW_USER", "")
MLFLOW_TRACKING_PASSWORD = os.getenv("MLFLOW_PASSWORD", "")
MLFLOW_EXPERIMENT_NAME = os.getenv(
    "EXPERIMENT_NAME", "qbc12_group08_olist_late_delivery_mlops"
)

# Registered model from notebooks/02_00_training_baseline_model_classic_models.ipynb
MLFLOW_MODEL_NAME = os.getenv("MLFLOW_MODEL_NAME", "xgboost_oversample_only_v0")
MLFLOW_MODEL_VERSION = os.getenv("MLFLOW_MODEL_VERSION", "latest").strip()
MLFLOW_PREPROCESSOR_MODEL_NAME = os.getenv(
    "MLFLOW_PREPROCESSOR_MODEL_NAME", "column_transformer_v0"
)
MLFLOW_RUN_ID = os.getenv("MLFLOW_RUN_ID", "").strip()

PREDICTION_THRESHOLD = float(os.getenv("PREDICTION_THRESHOLD", "0.5"))

DATASET_VERSION = "v0"
TARGET_NAME = "is_late"
POSITIVE_LABEL = "late"
NEGATIVE_LABEL = "on_time"

EXPECTED_FEATURE_COLUMNS: List[str] = [
    "purchase_hour",
    "purchase_day_of_week",
    "purchase_month",
    "is_weekend",
    "approval_delay_hours",
    "estimated_delivery_days",
    "customer_state",
    "main_seller_state",
    "same_state",
    "item_count",
    "unique_product_count",
    "seller_count",
    "has_multiple_sellers",
    "total_price",
    "total_freight",
    "freight_ratio",
    "payment_count",
    "max_payment_installments",
    "main_product_category",
    "total_weight_g",
    "total_volume_cm3",
]

FORBIDDEN_FIELDS: List[str] = [
    "order_id",
    "is_late",
    "order_purchase_timestamp",
    "dataset_version",
    "created_at",
]
