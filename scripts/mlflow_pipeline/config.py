from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from olist_mlops_config import ProjectConfig, load_project_config


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    return default if value in (None, "") else int(value)


def _env_float(name: str, default: float) -> float:
    value = os.getenv(name)
    return default if value in (None, "") else float(value)


@dataclass(frozen=True)
class Settings:
    project_root: Path
    config_path: Path
    project_config: ProjectConfig

    db_host: str
    db_port: int
    db_name: str
    db_user: str
    db_password: str

    mlflow_tracking_uri: str
    mlflow_username: str
    mlflow_password: str
    experiment_name: str
    model_name: str
    model_version: str
    preprocessor_model_name: str
    baseline_model_name: str
    prediction_threshold: float

    @classmethod
    def from_files(
        cls,
        config_path: str | Path | None = None,
        env_path: str | Path | None = None,
    ) -> "Settings":
        root = project_root()
        env_file = Path(env_path).resolve() if env_path else root / ".env"
        load_dotenv(env_file, override=False)

        project_config = load_project_config(
            config_path=config_path,
            project_root=root,
        )
        settings = cls(
            project_root=root,
            config_path=project_config.source_path,
            project_config=project_config,
            db_host=os.getenv("QBC12_DB_HOST", "localhost"),
            db_port=_env_int("QBC12_DB_PORT", 5432),
            db_name=os.getenv("QBC12_DB_NAME", "qbc12_mlops_group08"),
            db_user=os.getenv("QBC12_DB_USER", "qbc12_group08"),
            db_password=os.getenv("QBC12_DB_PASSWORD", ""),
            mlflow_tracking_uri=os.getenv("MLFLOW_URL", "").strip(),
            mlflow_username=os.getenv("MLFLOW_USER", "").strip(),
            mlflow_password=os.getenv("MLFLOW_PASSWORD", ""),
            experiment_name=os.getenv("EXPERIMENT_NAME", "test_experiment").strip(),
            model_name=os.getenv(
                "MLFLOW_MODEL_NAME", "xgboost_oversample_only_v0"
            ).strip(),
            model_version=os.getenv("MLFLOW_MODEL_VERSION", "latest").strip(),
            preprocessor_model_name=os.getenv(
                "MLFLOW_PREPROCESSOR_MODEL_NAME", "column_transformer_v0"
            ).strip(),
            baseline_model_name=os.getenv(
                "MLFLOW_BASELINE_MODEL_NAME", "random_forest_oversample_v0"
            ).strip(),
            prediction_threshold=_env_float("PREDICTION_THRESHOLD", 0.5),
        )
        settings.validate()
        return settings

    @classmethod
    def from_env(
        cls,
        env_path: str | Path | None = None,
        config_path: str | Path | None = None,
    ) -> "Settings":
        """Backward-compatible alias for older notebook calls."""
        return cls.from_files(config_path=config_path, env_path=env_path)

    def validate(self) -> None:
        if not self.mlflow_tracking_uri:
            raise ValueError("MLFLOW_URL is missing in .env.")
        if not self.experiment_name:
            raise ValueError("EXPERIMENT_NAME is missing in .env.")
        if not self.model_name:
            raise ValueError("MLFLOW_MODEL_NAME is missing in .env.")
        if not self.preprocessor_model_name:
            raise ValueError("MLFLOW_PREPROCESSOR_MODEL_NAME is missing in .env.")
        if not self.baseline_model_name:
            raise ValueError("MLFLOW_BASELINE_MODEL_NAME is missing in .env.")
        if not 0.0 < self.prediction_threshold < 1.0:
            raise ValueError("PREDICTION_THRESHOLD must be between 0 and 1.")

    @property
    def project_name(self) -> str:
        return self.project_config.project_name

    @property
    def task_type(self) -> str:
        return self.project_config.task_type

    @property
    def feature_table(self) -> str:
        return self.project_config.feature_table

    @property
    def dataset_version(self) -> str:
        return self.project_config.dataset_version

    @property
    def entity_column(self) -> str:
        return self.project_config.entity_column

    @property
    def target_column(self) -> str:
        return self.project_config.target_column

    @property
    def split_time_column(self) -> str:
        return self.project_config.split_time_column

    @property
    def feature_columns(self) -> list[str]:
        return list(self.project_config.feature_columns)

    @property
    def categorical_columns(self) -> list[str]:
        return list(self.project_config.categorical_columns)

    @property
    def numeric_columns(self) -> list[str]:
        return list(self.project_config.numeric_columns)

    @property
    def split_strategy(self) -> str:
        return self.project_config.split_strategy

    @property
    def test_size(self) -> float:
        return self.project_config.test_size

    @property
    def random_state(self) -> int:
        return self.project_config.random_state

    @property
    def resampling_strategy(self) -> str:
        return self.project_config.resampling_strategy

    @property
    def model_family(self) -> str:
        return self.project_config.model_family

    @property
    def registry_alias(self) -> str:
        return self.project_config.registry_alias

    @property
    def model_params(self) -> dict[str, Any]:
        return dict(self.project_config.model_params)

    @property
    def baseline_model_family(self) -> str:
        return self.project_config.baseline_model_family

    @property
    def baseline_resampling_strategy(self) -> str:
        return self.project_config.baseline_resampling_strategy

    @property
    def baseline_model_params(self) -> dict[str, Any]:
        return dict(self.project_config.baseline_model_params)

    @property
    def baseline_run_name(self) -> str:
        return self.project_config.baseline_run_name

    @property
    def run_metadata_path(self) -> Path:
        return self.project_root / self.project_config.run_metadata_path

    @property
    def report_dir(self) -> Path:
        return self.project_root / self.project_config.report_dir

    @property
    def xgboost_report_dir(self) -> Path:
        return self.report_dir / "xgboost"

    @property
    def baseline_report_dir(self) -> Path:
        return self.report_dir / "random_forest"

    @property
    def baseline_run_metadata_path(self) -> Path:
        return self.run_metadata_path.with_name("latest_random_forest_run.json")

    @property
    def model_comparison_path(self) -> Path:
        return self.run_metadata_path.with_name("model_comparison.json")

    @property
    def database_url(self) -> str:
        return f"postgresql://{self.db_host}:{self.db_port}/{self.db_name}"
