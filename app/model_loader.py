from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.tracking import MlflowClient
from sklearn.pipeline import Pipeline

from . import config


class ServingPipeline:
    """Apply preprocessing then run the registered classifier."""

    def __init__(self, preprocessor, model) -> None:
        self.preprocessor = preprocessor
        self.model = model

    def predict_proba(self, X: pd.DataFrame):
        X_prep = self.preprocessor.transform(X)
        return self.model.predict_proba(X_prep)

    def predict(self, X: pd.DataFrame):
        X_prep = self.preprocessor.transform(X)
        return self.model.predict(X_prep)


@dataclass
class LoadedModelState:
    model: Any = None
    loaded: bool = False
    error: Optional[str] = None
    model_uri: Optional[str] = None
    model_name: Optional[str] = None
    model_version: Optional[str] = None
    run_id: Optional[str] = None
    run_name: Optional[str] = None
    metrics: Dict[str, Any] = field(default_factory=dict)
    params: Dict[str, Any] = field(default_factory=dict)
    tags: Dict[str, Any] = field(default_factory=dict)


class ModelService:
    """Load the registered XGBoost pipeline from MLflow Model Registry."""

    def __init__(self) -> None:
        self.state = LoadedModelState()

    def load(self) -> None:
        self.state = LoadedModelState()

        try:
            if not config.MLFLOW_TRACKING_USERNAME or not config.MLFLOW_TRACKING_PASSWORD:
                self.state.error = (
                    "MLflow credentials missing. Set MLFLOW_USER and MLFLOW_PASSWORD in .env."
                )
                return

            os.environ["MLFLOW_TRACKING_USERNAME"] = config.MLFLOW_TRACKING_USERNAME
            os.environ["MLFLOW_TRACKING_PASSWORD"] = config.MLFLOW_TRACKING_PASSWORD

            mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
            client = MlflowClient()

            model_uri, run_id = self._resolve_model_uri(client)
            raw_model = mlflow.sklearn.load_model(model_uri)
            model = self._build_serving_model(client, raw_model)
            run = client.get_run(run_id)

            self.state.model = model
            self.state.loaded = True
            self.state.model_uri = model_uri
            self.state.model_name = config.MLFLOW_MODEL_NAME
            self.state.model_version = config.MLFLOW_MODEL_VERSION
            self.state.run_id = run_id
            self.state.run_name = run.data.tags.get("mlflow.runName")
            self.state.metrics = dict(run.data.metrics)
            self.state.params = dict(run.data.params)
            self.state.tags = dict(run.data.tags)
        except Exception as exc:
            self.state.loaded = False
            self.state.error = str(exc)

    def _resolve_model_uri(self, client: MlflowClient) -> tuple[str, str]:
        if config.MLFLOW_RUN_ID:
            return f"runs:/{config.MLFLOW_RUN_ID}/model", config.MLFLOW_RUN_ID

        if not config.MLFLOW_MODEL_NAME:
            raise ValueError(
                "MLFLOW_MODEL_NAME is empty. Set it in .env to a registered model name."
            )

        version = config.MLFLOW_MODEL_VERSION or "latest"

        model_uri = f"models:/{config.MLFLOW_MODEL_NAME}/{version}"

        if version == "latest":
            versions = client.search_model_versions(
                filter_string=f"name='{config.MLFLOW_MODEL_NAME}'",
                order_by=["version_number DESC"],
                max_results=1,
            )
            if not versions:
                raise ValueError(
                    f"No registered versions found for model '{config.MLFLOW_MODEL_NAME}'."
                )
            run_id = versions[0].run_id
        else:
            model_version = client.get_model_version(config.MLFLOW_MODEL_NAME, version)
            run_id = model_version.run_id

        return model_uri, run_id

    def _build_serving_model(self, client: MlflowClient, raw_model: Any) -> Any:
        if isinstance(raw_model, Pipeline):
            return raw_model

        preprocessor = self._load_preprocessor(client)
        return ServingPipeline(preprocessor=preprocessor, model=raw_model)

    def _load_preprocessor(self, client: MlflowClient):
        versions = client.search_model_versions(
            filter_string=f"name='{config.MLFLOW_PREPROCESSOR_MODEL_NAME}'",
            order_by=["version_number DESC"],
            max_results=1,
        )
        if not versions:
            raise ValueError(
                "Bare classifier loaded but no preprocessor model found. "
                f"Register or set MLFLOW_PREPROCESSOR_MODEL_NAME "
                f"(current: {config.MLFLOW_PREPROCESSOR_MODEL_NAME})."
            )

        pipeline = mlflow.sklearn.load_model(
            f"models:/{config.MLFLOW_PREPROCESSOR_MODEL_NAME}/{versions[0].version}"
        )
        if not isinstance(pipeline, Pipeline) or "preprocess" not in pipeline.named_steps:
            raise ValueError(
                f"Preprocessor model '{config.MLFLOW_PREPROCESSOR_MODEL_NAME}' "
                "must be a sklearn Pipeline with a 'preprocess' step."
            )
        return pipeline.named_steps["preprocess"]

    def require_model(self):
        if not self.state.loaded or self.state.model is None:
            raise RuntimeError(self.state.error or "Model is not loaded.")
        return self.state.model

    def model_info(self) -> dict:
        return {
            "model_loaded": self.state.loaded,
            "tracking_uri": config.MLFLOW_TRACKING_URI,
            "experiment_name": config.MLFLOW_EXPERIMENT_NAME,
            "model_name": config.MLFLOW_MODEL_NAME,
            "model_version": config.MLFLOW_MODEL_VERSION,
            "model_uri": self.state.model_uri,
            "run_id": self.state.run_id,
            "run_name": self.state.run_name,
            "dataset_version": config.DATASET_VERSION,
            "target": config.TARGET_NAME,
            "threshold": config.PREDICTION_THRESHOLD,
            "metrics": self.state.metrics,
            "params": self.state.params,
            "tags": self.state.tags,
            "error": self.state.error,
        }
