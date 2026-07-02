from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from olist_mlops_config import ProjectConfig
from scripts.mlflow_pipeline.config import Settings
from scripts.mlflow_pipeline.data import split_dataset
from scripts.mlflow_pipeline.modeling import (
    train_random_forest_model,
    train_selected_model,
)
from scripts.mlflow_pipeline.tracking import (
    log_random_forest_run,
    log_training_run,
    register_logged_run,
    smoke_test_registered_components,
)


def make_project_config(tmp_path: Path) -> ProjectConfig:
    return ProjectConfig.from_mapping(
        {
            "project": {
                "name": "olist-late-delivery-test",
                "task_type": "binary-classification",
            },
            "data": {
                "feature_table": "features.order_late_features_v0",
                "dataset_version": "v0",
                "entity_column": "order_id",
                "target_column": "is_late",
                "split_time_column": "order_purchase_timestamp",
            },
            "features": {
                "categorical": [
                    "customer_state",
                    "main_seller_state",
                    "main_product_category",
                ],
                "numeric": [
                    "purchase_hour",
                    "purchase_day_of_week",
                    "purchase_month",
                    "is_weekend",
                    "approval_delay_hours",
                    "estimated_delivery_days",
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
                    "total_weight_g",
                    "total_volume_cm3",
                ],
            },
            "split": {
                "strategy": "random_stratified",
                "test_size": 0.20,
                "random_state": 42,
            },
            "training": {
                "resampling_strategy": "oversample_only",
            },
            "model": {
                "family": "xgboost",
                "parameters": {
                    "n_estimators": 5,
                    "max_depth": 3,
                    "learning_rate": 0.1,
                    "tree_method": "hist",
                    "random_state": 42,
                    "n_jobs": 1,
                    "eval_metric": "logloss",
                },
            },
            "baseline_model": {
                "family": "random_forest",
                "run_name": "train_random_forest_oversample_v0",
                "resampling_strategy": "oversample_only",
                "parameters": {
                    "n_estimators": 10,
                    "max_depth": None,
                    "min_samples_leaf": 2,
                    "random_state": 42,
                    "n_jobs": 1,
                },
            },
            "mlflow": {
                "registry_alias": "champion",
                "run_metadata_path": "latest_training_run.json",
                "report_dir": "reports",
            },
            "serving": {
                "positive_label": "late",
                "negative_label": "on_time",
            },
        },
        source_path=tmp_path / "modeling.yaml",
    )


def make_settings(tmp_path: Path) -> Settings:
    project_config = make_project_config(tmp_path)
    return Settings(
        project_root=tmp_path,
        config_path=project_config.source_path,
        project_config=project_config,
        db_host="localhost",
        db_port=5432,
        db_name="test",
        db_user="test",
        db_password="test",
        mlflow_tracking_uri=(tmp_path / "mlruns").resolve().as_uri(),
        mlflow_username="",
        mlflow_password="",
        experiment_name="test-experiment",
        model_name="xgboost_test",
        model_version="latest",
        preprocessor_model_name="preprocessor_test",
        baseline_model_name="random_forest_test",
        prediction_threshold=0.50,
    )


def make_frame(rows: int = 300) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    frame = pd.DataFrame(
        {
            "order_id": [f"order-{index}" for index in range(rows)],
            "order_purchase_timestamp": pd.date_range(
                "2018-01-01", periods=rows, freq="h"
            ),
            "purchase_hour": rng.integers(0, 24, rows),
            "purchase_day_of_week": rng.integers(0, 7, rows),
            "purchase_month": rng.integers(1, 13, rows),
            "is_weekend": rng.integers(0, 2, rows),
            "approval_delay_hours": rng.random(rows) * 10,
            "estimated_delivery_days": rng.integers(3, 40, rows),
            "customer_state": rng.choice(["SP", "RJ", "MG"], rows),
            "main_seller_state": rng.choice(["SP", "RJ"], rows),
            "same_state": rng.integers(0, 2, rows),
            "item_count": rng.integers(1, 5, rows),
            "unique_product_count": rng.integers(1, 4, rows),
            "seller_count": rng.integers(1, 3, rows),
            "has_multiple_sellers": rng.integers(0, 2, rows),
            "total_price": rng.random(rows) * 500,
            "total_freight": rng.random(rows) * 50,
            "freight_ratio": rng.random(rows),
            "payment_count": rng.integers(1, 4, rows),
            "max_payment_installments": rng.integers(1, 12, rows),
            "main_product_category": rng.choice(
                ["health_beauty", "toys", "books"], rows
            ),
            "total_weight_g": rng.random(rows) * 5000,
            "total_volume_cm3": rng.random(rows) * 20000,
        }
    )
    frame["is_late"] = (
        (frame["estimated_delivery_days"] < 12) | (rng.random(rows) < 0.08)
    ).astype(int)
    return frame


def test_configuration_drives_feature_contract(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)

    assert settings.feature_columns == list(settings.project_config.feature_columns)
    assert settings.model_name == "xgboost_test"
    assert settings.prediction_threshold == 0.50
    assert settings.baseline_model_family == "random_forest"


def test_training_pipeline_builds_matching_components(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    split = split_dataset(make_frame(), settings)
    bundle = train_selected_model(split, settings)

    assert bundle.X_train_transformed.shape[1] == len(bundle.feature_names)
    assert len(bundle.y_train_resampled) >= len(split.y_train)
    assert 0.0 <= bundle.metrics["test_pr_auc"] <= 1.0
    assert (settings.xgboost_report_dir / "metrics.json").exists()



def test_random_forest_baseline_uses_same_feature_contract(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    split = split_dataset(make_frame(), settings)
    bundle = train_random_forest_model(split, settings)

    assert bundle.model_family == "random_forest"
    assert bundle.candidate_name == "random_forest_test"
    assert bundle.X_train_transformed.shape[1] == len(bundle.feature_names)
    assert 0.0 <= bundle.metrics["test_pr_auc"] <= 1.0
    assert (settings.baseline_report_dir / "error_analysis.csv").exists()


def test_prediction_response_contains_operational_fields(tmp_path: Path) -> None:
    from app.predictor import predict_records
    from app.schemas import OrderFeatures

    class DummyModel:
        def predict_proba(self, frame):
            return np.array([[0.2, 0.8] for _ in range(len(frame))])

    record = OrderFeatures(
        order_id="order-api-001",
        purchase_hour=10,
        purchase_day_of_week=2,
        purchase_month=5,
        is_weekend=0,
        approval_delay_hours=1.0,
        estimated_delivery_days=10.0,
        customer_state="SP",
        main_seller_state="SP",
        same_state=1,
        item_count=1,
        unique_product_count=1,
        seller_count=1,
        has_multiple_sellers=0,
        total_price=100.0,
        total_freight=10.0,
        freight_ratio=0.1,
        payment_count=1,
        max_payment_installments=1,
        main_product_category="health_beauty",
        total_weight_g=500.0,
        total_volume_cm3=1000.0,
    )
    response = predict_records(
        DummyModel(),
        [record],
        threshold=0.5,
        model_name="xgboost_test",
        model_version="7",
    )[0]

    assert response.order_id == "order-api-001"
    assert response.risk_level == "high"
    assert response.model_name == "xgboost_test"
    assert response.model_version == "7"
    assert response.late_delivery_probability == 0.8
    assert response.recommended_action


def test_mlflow_logs_random_forest_complete_pipeline(tmp_path: Path) -> None:
    import mlflow.sklearn

    settings = make_settings(tmp_path)
    settings.config_path.write_text("test: true\n", encoding="utf-8")
    split = split_dataset(make_frame(), settings)
    bundle = train_random_forest_model(split, settings)

    logged = log_random_forest_run(settings, split, bundle)
    loaded = mlflow.sklearn.load_model(logged.model_artifact_uri)
    probabilities = loaded.predict_proba(split.X_test.head(3))[:, 1]

    assert logged.preprocessor_artifact_uri is None
    assert len(probabilities) == 3
    assert np.isfinite(probabilities).all()

def test_mlflow_registers_and_reloads_exact_pair(tmp_path: Path, monkeypatch) -> None:
    settings = make_settings(tmp_path)
    settings.config_path.write_text("test: true\n", encoding="utf-8")
    split = split_dataset(make_frame(), settings)
    bundle = train_selected_model(split, settings)

    logged = log_training_run(settings, split, bundle)
    registered = register_logged_run(settings, logged.run_id)
    smoke = smoke_test_registered_components(
        settings,
        registered,
        split.X_test.head(3),
    )

    assert registered.model_version == "1"
    assert registered.preprocessor_model_version == "1"
    assert smoke["passed"] is True
    assert len(smoke["probabilities"]) == 3

    from app import config as api_config
    from app.model_loader import ModelService

    monkeypatch.setattr(api_config, "MLFLOW_TRACKING_URI", settings.mlflow_tracking_uri)
    monkeypatch.setattr(api_config, "MLFLOW_TRACKING_USERNAME", "local-test")
    monkeypatch.setattr(api_config, "MLFLOW_TRACKING_PASSWORD", "local-test")
    monkeypatch.setattr(api_config, "MLFLOW_MODEL_NAME", settings.model_name)
    monkeypatch.setattr(api_config, "MLFLOW_MODEL_ALIAS", "")
    monkeypatch.setattr(api_config, "MLFLOW_MODEL_VERSION", "latest")
    monkeypatch.setattr(
        api_config,
        "MLFLOW_PREPROCESSOR_MODEL_NAME",
        settings.preprocessor_model_name,
    )
    monkeypatch.setattr(api_config, "MLFLOW_RUN_ID", "")
    monkeypatch.setattr(
        api_config,
        "PREDICTION_THRESHOLD_FALLBACK",
        settings.prediction_threshold,
    )

    service = ModelService()
    service.load()
    assert service.state.loaded is True, service.state.error
    assert service.state.model_version == registered.model_version
    assert (
        service.state.preprocessor_model_version
        == registered.preprocessor_model_version
    )
    assert service.state.prediction_threshold == settings.prediction_threshold
