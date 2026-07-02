from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import yaml

DEFAULT_CONFIG_PATH = "configs/modeling.yaml"


def _require_mapping(value: Any, field: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"Configuration field '{field}' must be a mapping.")
    return value


def _require_string(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Configuration field '{field}' must be a non-empty string.")
    return value.strip()


def _require_string_list(value: Any, field: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not value:
        raise ValueError(f"Configuration field '{field}' must be a non-empty list.")
    items = tuple(_require_string(item, field) for item in value)
    if len(items) != len(set(items)):
        raise ValueError(f"Configuration field '{field}' contains duplicate values.")
    return items


def resolve_config_path(
    config_path: str | Path | None = None,
    project_root: str | Path | None = None,
) -> Path:
    root = Path(project_root).resolve() if project_root else Path.cwd().resolve()
    configured = config_path or os.getenv("MODEL_CONFIG_PATH") or DEFAULT_CONFIG_PATH
    path = Path(configured)
    if not path.is_absolute():
        path = root / path
    return path.resolve()


@dataclass(frozen=True)
class ProjectConfig:
    source_path: Path
    project_name: str
    task_type: str
    feature_table: str
    dataset_version: str
    entity_column: str
    target_column: str
    split_time_column: str
    categorical_columns: tuple[str, ...]
    numeric_columns: tuple[str, ...]
    split_strategy: str
    test_size: float
    random_state: int
    resampling_strategy: str
    model_family: str
    model_params: dict[str, Any]
    baseline_model_family: str
    baseline_resampling_strategy: str
    baseline_model_params: dict[str, Any]
    baseline_run_name: str
    registry_alias: str
    run_metadata_path: Path
    report_dir: Path
    positive_label: str
    negative_label: str

    @property
    def feature_columns(self) -> tuple[str, ...]:
        return self.numeric_columns + self.categorical_columns

    @classmethod
    def from_mapping(
        cls,
        payload: Mapping[str, Any],
        source_path: str | Path,
    ) -> "ProjectConfig":
        project = _require_mapping(payload.get("project"), "project")
        data = _require_mapping(payload.get("data"), "data")
        features = _require_mapping(payload.get("features"), "features")
        split = _require_mapping(payload.get("split"), "split")
        training = _require_mapping(payload.get("training"), "training")
        model = _require_mapping(payload.get("model"), "model")
        baseline_model = _require_mapping(
            payload.get("baseline_model"), "baseline_model"
        )
        mlflow = _require_mapping(payload.get("mlflow"), "mlflow")
        serving = _require_mapping(payload.get("serving"), "serving")

        model_params = _require_mapping(model.get("parameters"), "model.parameters")
        baseline_model_params = _require_mapping(
            baseline_model.get("parameters"), "baseline_model.parameters"
        )

        config = cls(
            source_path=Path(source_path).resolve(),
            project_name=_require_string(project.get("name"), "project.name"),
            task_type=_require_string(project.get("task_type"), "project.task_type"),
            feature_table=_require_string(data.get("feature_table"), "data.feature_table"),
            dataset_version=_require_string(
                data.get("dataset_version"), "data.dataset_version"
            ),
            entity_column=_require_string(data.get("entity_column"), "data.entity_column"),
            target_column=_require_string(data.get("target_column"), "data.target_column"),
            split_time_column=_require_string(
                data.get("split_time_column"), "data.split_time_column"
            ),
            categorical_columns=_require_string_list(
                features.get("categorical"), "features.categorical"
            ),
            numeric_columns=_require_string_list(
                features.get("numeric"), "features.numeric"
            ),
            split_strategy=_require_string(split.get("strategy"), "split.strategy"),
            test_size=float(split.get("test_size")),
            random_state=int(split.get("random_state")),
            resampling_strategy=_require_string(
                training.get("resampling_strategy"),
                "training.resampling_strategy",
            ),
            model_family=_require_string(model.get("family"), "model.family"),
            model_params=dict(model_params),
            baseline_model_family=_require_string(
                baseline_model.get("family"), "baseline_model.family"
            ),
            baseline_resampling_strategy=_require_string(
                baseline_model.get("resampling_strategy"),
                "baseline_model.resampling_strategy",
            ),
            baseline_model_params=dict(baseline_model_params),
            baseline_run_name=_require_string(
                baseline_model.get("run_name"), "baseline_model.run_name"
            ),
            registry_alias=_require_string(
                mlflow.get("registry_alias"), "mlflow.registry_alias"
            ),
            run_metadata_path=Path(
                _require_string(
                    mlflow.get("run_metadata_path"), "mlflow.run_metadata_path"
                )
            ),
            report_dir=Path(
                _require_string(mlflow.get("report_dir"), "mlflow.report_dir")
            ),
            positive_label=_require_string(
                serving.get("positive_label"), "serving.positive_label"
            ),
            negative_label=_require_string(
                serving.get("negative_label"), "serving.negative_label"
            ),
        )
        config.validate()
        return config

    def validate(self) -> None:
        overlap = set(self.numeric_columns) & set(self.categorical_columns)
        if overlap:
            raise ValueError(
                "Numeric and categorical feature lists overlap: "
                f"{sorted(overlap)}"
            )
        if self.split_strategy not in {"random_stratified", "temporal"}:
            raise ValueError(
                "split.strategy must be 'random_stratified' or 'temporal'."
            )
        if not 0.0 < self.test_size < 1.0:
            raise ValueError("split.test_size must be between 0 and 1.")
        supported_resampling = {"none", "oversample_only"}
        if self.resampling_strategy not in supported_resampling:
            raise ValueError(
                "training.resampling_strategy must be one of: "
                f"{sorted(supported_resampling)}."
            )
        if self.baseline_resampling_strategy not in supported_resampling:
            raise ValueError(
                "baseline_model.resampling_strategy must be one of: "
                f"{sorted(supported_resampling)}."
            )
        if self.model_family != "xgboost":
            raise ValueError("model.family currently supports only 'xgboost'.")
        if self.baseline_model_family != "random_forest":
            raise ValueError(
                "baseline_model.family currently supports only 'random_forest'."
            )


def load_project_config(
    config_path: str | Path | None = None,
    project_root: str | Path | None = None,
) -> ProjectConfig:
    path = resolve_config_path(config_path=config_path, project_root=project_root)
    if not path.exists():
        raise FileNotFoundError(f"Model configuration file not found: {path}")
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError("The model configuration root must be a mapping.")
    return ProjectConfig.from_mapping(payload, source_path=path)
