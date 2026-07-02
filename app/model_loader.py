from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import mlflow
import mlflow.sklearn
import mlflow.xgboost
import pandas as pd
from mlflow.tracking import MlflowClient
from sklearn.pipeline import Pipeline

from . import config


class ServingPipeline:
    """Apply the registered preprocessor before XGBoost classification."""

    def __init__(self, preprocessor, model) -> None:
        self.preprocessor = preprocessor
        self.model = model

    def predict_proba(self, features: pd.DataFrame):
        transformed = self.preprocessor.transform(features)
        return self.model.predict_proba(transformed)

    def predict(self, features: pd.DataFrame):
        transformed = self.preprocessor.transform(features)
        return self.model.predict(transformed)


@dataclass
class ResolvedModel:
    uri: str
    run_id: str
    version: Optional[str] = None
    alias: Optional[str] = None
    tags: Dict[str, str] = field(default_factory=dict)


@dataclass
class LoadedModelState:
    model: Any = None
    loaded: bool = False
    error: Optional[str] = None
    model_uri: Optional[str] = None
    model_name: Optional[str] = None
    model_version: Optional[str] = None
    model_alias: Optional[str] = None
    preprocessor_uri: Optional[str] = None
    preprocessor_model_name: Optional[str] = None
    preprocessor_model_version: Optional[str] = None
    preprocessor_model_alias: Optional[str] = None
    run_id: Optional[str] = None
    run_name: Optional[str] = None
    prediction_threshold: float = config.PREDICTION_THRESHOLD_FALLBACK
    metrics: Dict[str, Any] = field(default_factory=dict)
    params: Dict[str, Any] = field(default_factory=dict)
    tags: Dict[str, Any] = field(default_factory=dict)


class ModelService:
    """Load a registered XGBoost model and its exact matching preprocessor."""

    def __init__(self) -> None:
        self.state = LoadedModelState()

    def load(self) -> None:
        self.state = LoadedModelState()

        try:
            if not config.MLFLOW_TRACKING_USERNAME or not config.MLFLOW_TRACKING_PASSWORD:
                self.state.error = (
                    "MLflow credentials are missing. Set MLFLOW_USER and "
                    "MLFLOW_PASSWORD in .env."
                )
                return

            os.environ["MLFLOW_TRACKING_USERNAME"] = config.MLFLOW_TRACKING_USERNAME
            os.environ["MLFLOW_TRACKING_PASSWORD"] = config.MLFLOW_TRACKING_PASSWORD

            mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
            client = MlflowClient()

            resolved = self._resolve_classifier(client)
            raw_model = self._load_classifier(resolved.uri)
            model, preprocessor_info = self._build_serving_model(
                client=client,
                raw_model=raw_model,
                classifier=resolved,
            )
            run = client.get_run(resolved.run_id)

            self.state.model = model
            self.state.loaded = True
            self.state.model_uri = resolved.uri
            self.state.model_name = config.MLFLOW_MODEL_NAME
            self.state.model_version = resolved.version
            self.state.model_alias = resolved.alias
            self.state.preprocessor_uri = preprocessor_info.get("uri")
            self.state.preprocessor_model_name = preprocessor_info.get("name")
            self.state.preprocessor_model_version = preprocessor_info.get("version")
            self.state.preprocessor_model_alias = preprocessor_info.get("alias")
            self.state.run_id = resolved.run_id
            self.state.run_name = run.data.tags.get("mlflow.runName")
            self.state.metrics = dict(run.data.metrics)
            self.state.params = dict(run.data.params)
            self.state.tags = dict(run.data.tags)
            self.state.prediction_threshold = self._resolve_threshold(
                model_version_tags=resolved.tags,
                run_params=self.state.params,
            )
        except Exception as exc:
            self.state.loaded = False
            self.state.error = str(exc)

    @staticmethod
    def _load_classifier(uri: str):
        try:
            return mlflow.xgboost.load_model(uri)
        except Exception:
            return mlflow.sklearn.load_model(uri)

    def _resolve_classifier(self, client: MlflowClient) -> ResolvedModel:
        if config.MLFLOW_RUN_ID:
            return ResolvedModel(
                uri=f"runs:/{config.MLFLOW_RUN_ID}/model",
                run_id=config.MLFLOW_RUN_ID,
            )

        requested_version = config.MLFLOW_MODEL_VERSION.strip()
        if requested_version and requested_version.lower() != "latest":
            version = client.get_model_version(
                config.MLFLOW_MODEL_NAME,
                requested_version,
            )
            return ResolvedModel(
                uri=f"models:/{config.MLFLOW_MODEL_NAME}/{version.version}",
                run_id=version.run_id,
                version=str(version.version),
                tags=dict(version.tags),
            )

        if config.MLFLOW_MODEL_ALIAS:
            version = client.get_model_version_by_alias(
                config.MLFLOW_MODEL_NAME,
                config.MLFLOW_MODEL_ALIAS,
            )
            return ResolvedModel(
                uri=f"models:/{config.MLFLOW_MODEL_NAME}@{config.MLFLOW_MODEL_ALIAS}",
                run_id=version.run_id,
                version=str(version.version),
                alias=config.MLFLOW_MODEL_ALIAS,
                tags=dict(version.tags),
            )

        versions = client.search_model_versions(
            filter_string=f"name='{config.MLFLOW_MODEL_NAME}'",
            order_by=["version_number DESC"],
            max_results=1,
        )
        if not versions:
            raise ValueError(
                f"No registered versions found for {config.MLFLOW_MODEL_NAME!r}."
            )
        version = versions[0]
        return ResolvedModel(
            uri=f"models:/{config.MLFLOW_MODEL_NAME}/{version.version}",
            run_id=version.run_id,
            version=str(version.version),
            tags=dict(version.tags),
        )

    def _build_serving_model(
        self,
        client: MlflowClient,
        raw_model: Any,
        classifier: ResolvedModel,
    ) -> tuple[Any, dict[str, Optional[str]]]:
        if isinstance(raw_model, Pipeline):
            return raw_model, {
                "uri": None,
                "name": None,
                "version": None,
                "alias": None,
            }

        preprocessor, info = self._load_preprocessor(client, classifier)
        return ServingPipeline(preprocessor=preprocessor, model=raw_model), info

    def _load_preprocessor(
        self,
        client: MlflowClient,
        classifier: ResolvedModel,
    ):
        if config.MLFLOW_RUN_ID:
            uri = f"runs:/{config.MLFLOW_RUN_ID}/preprocessor"
            pipeline = mlflow.sklearn.load_model(uri)
            return self._extract_preprocessor(pipeline), {
                "uri": uri,
                "name": None,
                "version": None,
                "alias": None,
            }

        name = (
            classifier.tags.get("preprocessor_model_name")
            or config.MLFLOW_PREPROCESSOR_MODEL_NAME
        )
        tagged_version = classifier.tags.get("preprocessor_model_version")

        if tagged_version:
            version = tagged_version
            alias = None
            uri = f"models:/{name}/{version}"
        elif classifier.alias:
            alias = classifier.alias
            resolved = client.get_model_version_by_alias(name, alias)
            version = str(resolved.version)
            uri = f"models:/{name}@{alias}"
        else:
            versions = client.search_model_versions(
                filter_string=f"name='{name}'",
                order_by=["version_number DESC"],
                max_results=1,
            )
            if not versions:
                raise ValueError(f"No registered preprocessor found for {name!r}.")
            version = str(versions[0].version)
            alias = None
            uri = f"models:/{name}/{version}"

        pipeline = mlflow.sklearn.load_model(uri)
        return self._extract_preprocessor(pipeline), {
            "uri": uri,
            "name": name,
            "version": version,
            "alias": alias,
        }

    @staticmethod
    def _extract_preprocessor(pipeline):
        if not isinstance(pipeline, Pipeline) or "preprocess" not in pipeline.named_steps:
            raise ValueError(
                "The MLflow preprocessor must be a sklearn Pipeline with a "
                "'preprocess' step."
            )
        return pipeline.named_steps["preprocess"]

    @staticmethod
    def _resolve_threshold(
        model_version_tags: Dict[str, str],
        run_params: Dict[str, Any],
    ) -> float:
        raw_value = model_version_tags.get("prediction_threshold")
        if raw_value in (None, ""):
            raw_value = run_params.get("prediction_threshold")
        if raw_value in (None, ""):
            return config.PREDICTION_THRESHOLD_FALLBACK
        threshold = float(raw_value)
        if not 0.0 < threshold < 1.0:
            raise ValueError(f"Invalid prediction threshold loaded from MLflow: {threshold}")
        return threshold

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
            "model_version": self.state.model_version or config.MLFLOW_MODEL_VERSION,
            "model_alias": self.state.model_alias,
            "model_uri": self.state.model_uri,
            "preprocessor_model_name": self.state.preprocessor_model_name,
            "preprocessor_model_version": self.state.preprocessor_model_version,
            "preprocessor_model_alias": self.state.preprocessor_model_alias,
            "preprocessor_uri": self.state.preprocessor_uri,
            "run_id": self.state.run_id,
            "run_name": self.state.run_name,
            "dataset_version": config.DATASET_VERSION,
            "target": config.TARGET_NAME,
            "threshold": self.state.prediction_threshold,
            "metrics": self.state.metrics,
            "params": self.state.params,
            "tags": self.state.tags,
            "error": self.state.error,
        }
