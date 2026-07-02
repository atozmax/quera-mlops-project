from __future__ import annotations

import os
from pathlib import Path
from typing import List

from dotenv import load_dotenv

from olist_mlops_config import load_project_config

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env", override=False)

PROJECT_CONFIG = load_project_config(project_root=PROJECT_ROOT)

APP_TITLE = "Olist Late Delivery Prediction API"
APP_VERSION = "0.5.0"

MLFLOW_TRACKING_URI = os.getenv("MLFLOW_URL", "http://185.50.38.163:33014")
MLFLOW_TRACKING_USERNAME = os.getenv("MLFLOW_USER", "")
MLFLOW_TRACKING_PASSWORD = os.getenv("MLFLOW_PASSWORD", "")
MLFLOW_EXPERIMENT_NAME = os.getenv("EXPERIMENT_NAME", "test_experiment").strip()

MLFLOW_MODEL_NAME = os.getenv(
    "MLFLOW_MODEL_NAME", "xgboost_oversample_only_v0"
).strip()
MLFLOW_MODEL_ALIAS = os.getenv("MLFLOW_MODEL_ALIAS", "").strip()
MLFLOW_MODEL_VERSION = os.getenv("MLFLOW_MODEL_VERSION", "latest").strip()
MLFLOW_RUN_ID = os.getenv("MLFLOW_RUN_ID", "").strip()

MLFLOW_PREPROCESSOR_MODEL_NAME = os.getenv(
    "MLFLOW_PREPROCESSOR_MODEL_NAME", "column_transformer_v0"
).strip()
PREDICTION_THRESHOLD_FALLBACK = float(os.getenv("PREDICTION_THRESHOLD", "0.5"))

DATASET_VERSION = PROJECT_CONFIG.dataset_version
TARGET_NAME = PROJECT_CONFIG.target_column
POSITIVE_LABEL = PROJECT_CONFIG.positive_label
NEGATIVE_LABEL = PROJECT_CONFIG.negative_label

EXPECTED_FEATURE_COLUMNS: List[str] = list(PROJECT_CONFIG.feature_columns)
FORBIDDEN_FIELDS: List[str] = [
    PROJECT_CONFIG.target_column,
    PROJECT_CONFIG.split_time_column,
    "dataset_version",
    "created_at",
]
