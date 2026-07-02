from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import mlflow
import mlflow.sklearn
import mlflow.xgboost
import numpy as np
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient

from .config import Settings
from .data import DatasetSplit
from .modeling import TrainingBundle


@dataclass
class LoggedRun:
    run_id: str
    experiment_id: str
    model_artifact_uri: str
    preprocessor_artifact_uri: str | None
    metrics: dict[str, float]
    run_metadata_path: str


@dataclass
class RegisteredComponents:
    run_id: str
    model_name: str
    model_version: str
    model_uri: str
    preprocessor_model_name: str
    preprocessor_model_version: str
    preprocessor_uri: str
    alias: str


def configure_mlflow(settings: Settings) -> MlflowClient:
    if settings.mlflow_username:
        os.environ["MLFLOW_TRACKING_USERNAME"] = settings.mlflow_username
    if settings.mlflow_password:
        os.environ["MLFLOW_TRACKING_PASSWORD"] = settings.mlflow_password

    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment(settings.experiment_name)
    return MlflowClient()


def _log_dataset_inputs(settings: Settings, split: DatasetSplit) -> None:
    train_dataset = mlflow.data.from_pandas(
        split.X_train.assign(**{settings.target_column: split.y_train.to_numpy()}),
        name=f"{settings.project_name}-{settings.dataset_version}-train",
        targets=settings.target_column,
    )
    test_dataset = mlflow.data.from_pandas(
        split.X_test.assign(**{settings.target_column: split.y_test.to_numpy()}),
        name=f"{settings.project_name}-{settings.dataset_version}-test",
        targets=settings.target_column,
    )
    mlflow.log_input(train_dataset, context="training")
    mlflow.log_input(test_dataset, context="testing")


def _common_run_tags(
    settings: Settings,
    bundle: TrainingBundle,
) -> dict[str, str]:
    return {
        "project": settings.project_name,
        "task": settings.task_type,
        "dataset_version": settings.dataset_version,
        "feature_table": settings.feature_table,
        "model_family": bundle.model_family,
        "resampling": bundle.resampling_strategy,
        "split_strategy": settings.split_strategy,
        "candidate_model_name": bundle.candidate_name,
        "config_path": str(settings.config_path.relative_to(settings.project_root)),
    }


def _common_params(
    settings: Settings,
    split: DatasetSplit,
    bundle: TrainingBundle,
) -> dict[str, Any]:
    return {
        "dataset_version": settings.dataset_version,
        "feature_table": settings.feature_table,
        "target_column": settings.target_column,
        "split_strategy": settings.split_strategy,
        "test_size": settings.test_size,
        "random_state": settings.random_state,
        "prediction_threshold": settings.prediction_threshold,
        "resampling_strategy": bundle.resampling_strategy,
        "raw_feature_count": len(settings.feature_columns),
        "encoded_feature_count": len(bundle.feature_names),
        "train_rows_before_resampling": len(split.X_train),
        "train_rows_after_resampling": len(bundle.y_train_resampled),
        "test_rows": len(split.X_test),
    }


def log_training_run(
    settings: Settings,
    split: DatasetSplit,
    bundle: TrainingBundle,
) -> LoggedRun:
    """Log the primary XGBoost candidate and its separate preprocessor."""
    configure_mlflow(settings)
    run_tags = {
        **_common_run_tags(settings, bundle),
        "candidate_preprocessor_name": settings.preprocessor_model_name,
        "deployment_candidate": "true",
    }

    with mlflow.start_run(run_name=f"train_{settings.model_name}", tags=run_tags) as run:
        run_id = run.info.run_id
        experiment_id = run.info.experiment_id

        mlflow.log_params(
            {
                **_common_params(settings, split, bundle),
                **{f"xgb_{key}": value for key, value in bundle.model_params.items()},
            }
        )
        mlflow.log_metrics(bundle.metrics)
        mlflow.log_artifacts(str(bundle.report_dir), artifact_path="evaluation")
        mlflow.log_artifact(str(settings.config_path), artifact_path="configuration")
        _log_dataset_inputs(settings, split)

        mlflow.sklearn.log_model(
            sk_model=bundle.preprocessor_pipeline,
            artifact_path="preprocessor",
            signature=False,
            metadata={
                "component": "preprocessor",
                "raw_feature_columns": settings.feature_columns,
                "encoded_feature_count": len(bundle.feature_names),
            },
        )

        model_input_example = bundle.X_train_transformed[:5]
        model_output_example = bundle.model.predict_proba(model_input_example)[:, 1]
        model_signature = infer_signature(model_input_example, model_output_example)
        mlflow.xgboost.log_model(
            xgb_model=bundle.model,
            artifact_path="model",
            input_example=model_input_example,
            signature=model_signature,
            metadata={
                "component": "classifier",
                "requires_preprocessor": True,
                "preprocessor_model_name": settings.preprocessor_model_name,
                "prediction_threshold": settings.prediction_threshold,
            },
        )

        mlflow.log_dict(
            {
                "raw_feature_columns": settings.feature_columns,
                "categorical_columns": settings.categorical_columns,
                "numeric_columns": settings.numeric_columns,
                "encoded_feature_names": bundle.feature_names,
                "target": settings.target_column,
            },
            "contracts/model_feature_contract.json",
        )

    logged = LoggedRun(
        run_id=run_id,
        experiment_id=experiment_id,
        model_artifact_uri=f"runs:/{run_id}/model",
        preprocessor_artifact_uri=f"runs:/{run_id}/preprocessor",
        metrics=bundle.metrics,
        run_metadata_path=str(settings.run_metadata_path),
    )
    write_run_metadata(settings.run_metadata_path, logged)
    return logged


def log_random_forest_run(
    settings: Settings,
    split: DatasetSplit,
    bundle: TrainingBundle,
) -> LoggedRun:
    """Log the notebook-derived Random Forest baseline as a complete pipeline."""
    configure_mlflow(settings)
    run_tags = {
        **_common_run_tags(settings, bundle),
        "deployment_candidate": "false",
        "notebook_origin": "02_00_training_baseline_model_classic_models",
    }

    with mlflow.start_run(run_name=settings.baseline_run_name, tags=run_tags) as run:
        run_id = run.info.run_id
        experiment_id = run.info.experiment_id

        mlflow.log_params(
            {
                **_common_params(settings, split, bundle),
                **{f"rf_{key}": value for key, value in bundle.model_params.items()},
            }
        )
        mlflow.log_metrics(bundle.metrics)
        mlflow.log_artifacts(str(bundle.report_dir), artifact_path="evaluation")
        mlflow.log_artifact(str(settings.config_path), artifact_path="configuration")
        _log_dataset_inputs(settings, split)

        input_example = split.X_train.head(5)
        output_example = bundle.inference_pipeline.predict_proba(input_example)[:, 1]
        signature = infer_signature(input_example, output_example)
        mlflow.sklearn.log_model(
            sk_model=bundle.inference_pipeline,
            artifact_path="model",
            input_example=input_example,
            signature=signature,
            metadata={
                "component": "complete_inference_pipeline",
                "model_family": bundle.model_family,
                "prediction_threshold": settings.prediction_threshold,
            },
        )

        mlflow.log_dict(
            {
                "raw_feature_columns": settings.feature_columns,
                "categorical_columns": settings.categorical_columns,
                "numeric_columns": settings.numeric_columns,
                "encoded_feature_names": bundle.feature_names,
                "target": settings.target_column,
            },
            "contracts/model_feature_contract.json",
        )

    logged = LoggedRun(
        run_id=run_id,
        experiment_id=experiment_id,
        model_artifact_uri=f"runs:/{run_id}/model",
        preprocessor_artifact_uri=None,
        metrics=bundle.metrics,
        run_metadata_path=str(settings.baseline_run_metadata_path),
    )
    write_run_metadata(settings.baseline_run_metadata_path, logged)
    return logged


def register_logged_run(settings: Settings, run_id: str) -> RegisteredComponents:
    client = configure_mlflow(settings)

    preprocessor_version = mlflow.register_model(
        model_uri=f"runs:/{run_id}/preprocessor",
        name=settings.preprocessor_model_name,
        await_registration_for=300,
    )
    model_version = mlflow.register_model(
        model_uri=f"runs:/{run_id}/model",
        name=settings.model_name,
        await_registration_for=300,
    )

    preprocessor_version_number = str(preprocessor_version.version)
    model_version_number = str(model_version.version)

    shared_tags = {
        "source_run_id": run_id,
        "dataset_version": settings.dataset_version,
        "feature_table": settings.feature_table,
        "split_strategy": settings.split_strategy,
        "resampling_strategy": settings.resampling_strategy,
        "config_path": str(settings.config_path.relative_to(settings.project_root)),
    }
    for key, value in shared_tags.items():
        client.set_model_version_tag(
            settings.preprocessor_model_name,
            preprocessor_version_number,
            key,
            str(value),
        )
        client.set_model_version_tag(
            settings.model_name,
            model_version_number,
            key,
            str(value),
        )

    model_specific_tags = {
        "component": "classifier",
        "preprocessor_model_name": settings.preprocessor_model_name,
        "preprocessor_model_version": preprocessor_version_number,
        "prediction_threshold": str(settings.prediction_threshold),
    }
    for key, value in model_specific_tags.items():
        client.set_model_version_tag(
            settings.model_name,
            model_version_number,
            key,
            str(value),
        )

    client.set_model_version_tag(
        settings.preprocessor_model_name,
        preprocessor_version_number,
        "component",
        "preprocessor",
    )

    if settings.registry_alias:
        client.set_registered_model_alias(
            settings.model_name,
            settings.registry_alias,
            model_version_number,
        )
        client.set_registered_model_alias(
            settings.preprocessor_model_name,
            settings.registry_alias,
            preprocessor_version_number,
        )

    result = RegisteredComponents(
        run_id=run_id,
        model_name=settings.model_name,
        model_version=model_version_number,
        model_uri=f"models:/{settings.model_name}/{model_version_number}",
        preprocessor_model_name=settings.preprocessor_model_name,
        preprocessor_model_version=preprocessor_version_number,
        preprocessor_uri=(
            f"models:/{settings.preprocessor_model_name}/{preprocessor_version_number}"
        ),
        alias=settings.registry_alias,
    )

    registration_path = settings.run_metadata_path.with_name(
        "latest_registration.json"
    )
    registration_path.parent.mkdir(parents=True, exist_ok=True)
    registration_path.write_text(
        json.dumps(asdict(result), indent=2),
        encoding="utf-8",
    )
    return result


def smoke_test_registered_components(
    settings: Settings,
    registered: RegisteredComponents,
    raw_example,
) -> dict[str, Any]:
    configure_mlflow(settings)
    preprocessor_pipeline = mlflow.sklearn.load_model(registered.preprocessor_uri)
    model = mlflow.xgboost.load_model(registered.model_uri)

    if not hasattr(preprocessor_pipeline, "named_steps"):
        raise TypeError("Registered preprocessor is not a sklearn Pipeline.")
    if "preprocess" not in preprocessor_pipeline.named_steps:
        raise ValueError("Registered preprocessor Pipeline has no 'preprocess' step.")

    transformed = preprocessor_pipeline.named_steps["preprocess"].transform(raw_example)
    probabilities = model.predict_proba(transformed)[:, 1]
    if not np.isfinite(probabilities).all():
        raise ValueError("Smoke test returned non-finite probabilities.")

    return {
        "rows": int(len(raw_example)),
        "transformed_shape": list(transformed.shape),
        "probabilities": [float(value) for value in probabilities],
        "passed": True,
    }


def write_run_metadata(path: Path, logged: LoggedRun) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(logged), indent=2), encoding="utf-8")


def read_run_id(path: Path) -> str:
    if not path.exists():
        raise FileNotFoundError(
            f"Run metadata file not found: {path}. Run train_model.py first or pass --run-id."
        )
    payload = json.loads(path.read_text(encoding="utf-8"))
    run_id = str(payload.get("run_id", "")).strip()
    if not run_id:
        raise ValueError(f"Run metadata file does not contain run_id: {path}")
    return run_id
