from __future__ import annotations

import json
from dataclasses import asdict
from typing import Any

import pandas as pd

from .config import Settings
from .data import create_db_engine, load_feature_dataset, split_dataset
from .modeling import train_random_forest_model, train_selected_model
from .tracking import (
    LoggedRun,
    RegisteredComponents,
    log_random_forest_run,
    log_training_run,
    register_logged_run,
    smoke_test_registered_components,
)


def _load_split(settings: Settings):
    engine = create_db_engine(settings)
    try:
        frame = load_feature_dataset(settings, engine=engine)
    finally:
        engine.dispose()
    return split_dataset(frame, settings)


def train_and_log(settings: Settings | None = None) -> tuple[LoggedRun, dict[str, Any]]:
    active_settings = settings or Settings.from_env()
    split = _load_split(active_settings)
    bundle = train_selected_model(split, active_settings)
    logged = log_training_run(active_settings, split, bundle)

    summary = {
        "logged_run": asdict(logged),
        "split": split.metadata,
        "metrics": bundle.metrics,
        "encoded_feature_count": len(bundle.feature_names),
    }
    return logged, summary


def train_random_forest_and_log(
    settings: Settings | None = None,
) -> tuple[LoggedRun, dict[str, Any]]:
    active_settings = settings or Settings.from_env()
    split = _load_split(active_settings)
    bundle = train_random_forest_model(split, active_settings)
    logged = log_random_forest_run(active_settings, split, bundle)

    summary = {
        "logged_run": asdict(logged),
        "split": split.metadata,
        "metrics": bundle.metrics,
        "encoded_feature_count": len(bundle.feature_names),
    }
    return logged, summary


def train_candidate_models_and_log(
    settings: Settings | None = None,
) -> dict[str, Any]:
    active_settings = settings or Settings.from_env()
    split = _load_split(active_settings)

    random_forest_bundle = train_random_forest_model(split, active_settings)
    random_forest_run = log_random_forest_run(
        active_settings,
        split,
        random_forest_bundle,
    )

    xgboost_bundle = train_selected_model(split, active_settings)
    xgboost_run = log_training_run(active_settings, split, xgboost_bundle)

    rows = [
        {
            "model": active_settings.baseline_model_name,
            "model_family": active_settings.baseline_model_family,
            "run_id": random_forest_run.run_id,
            **random_forest_bundle.metrics,
        },
        {
            "model": active_settings.model_name,
            "model_family": active_settings.model_family,
            "run_id": xgboost_run.run_id,
            **xgboost_bundle.metrics,
        },
    ]
    comparison = pd.DataFrame(rows).sort_values(
        ["test_pr_auc", "test_roc_auc"],
        ascending=False,
    )

    comparison_path = active_settings.model_comparison_path
    comparison_path.parent.mkdir(parents=True, exist_ok=True)
    comparison.to_json(comparison_path, orient="records", indent=2)
    comparison.to_csv(comparison_path.with_suffix(".csv"), index=False)

    payload = {
        "random_forest": {
            "logged_run": asdict(random_forest_run),
            "metrics": random_forest_bundle.metrics,
        },
        "xgboost": {
            "logged_run": asdict(xgboost_run),
            "metrics": xgboost_bundle.metrics,
        },
        "comparison": rows,
        "comparison_path": str(comparison_path),
    }
    comparison_path.with_name("model_comparison_summary.json").write_text(
        json.dumps(payload, indent=2),
        encoding="utf-8",
    )
    return payload


def register_run(
    run_id: str,
    settings: Settings | None = None,
) -> RegisteredComponents:
    active_settings = settings or Settings.from_env()
    return register_logged_run(active_settings, run_id)


def register_and_smoke_test(
    run_id: str,
    settings: Settings | None = None,
) -> tuple[RegisteredComponents, dict[str, Any]]:
    active_settings = settings or Settings.from_env()
    registered = register_logged_run(active_settings, run_id)
    split = _load_split(active_settings)
    smoke_result = smoke_test_registered_components(
        active_settings,
        registered,
        split.X_test.head(3),
    )
    return registered, smoke_result
