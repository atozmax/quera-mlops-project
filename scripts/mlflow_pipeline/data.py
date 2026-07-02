from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd
from sklearn.model_selection import train_test_split
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL, Engine

from .config import Settings


@dataclass
class DatasetSplit:
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    train_context: pd.DataFrame
    test_context: pd.DataFrame
    metadata: dict[str, Any]


def create_db_engine(settings: Settings) -> Engine:
    if not settings.db_password:
        raise ValueError("QBC12_DB_PASSWORD is missing in .env.")

    db_url = URL.create(
        drivername="postgresql+psycopg2",
        username=settings.db_user,
        password=settings.db_password,
        host=settings.db_host,
        port=settings.db_port,
        database=settings.db_name,
    )
    return create_engine(db_url, pool_pre_ping=True)


def load_feature_dataset(settings: Settings, engine: Engine | None = None) -> pd.DataFrame:
    active_engine = engine or create_db_engine(settings)
    selected_columns = [
        settings.entity_column,
        settings.split_time_column,
        *settings.feature_columns,
        settings.target_column,
    ]
    query = text(
        f"""
        SELECT {', '.join(selected_columns)}
        FROM {settings.feature_table}
        ORDER BY {settings.split_time_column}, {settings.entity_column}
        """
    )

    with active_engine.connect() as connection:
        frame = pd.read_sql_query(query, connection)

    missing_columns = sorted(set(selected_columns) - set(frame.columns))
    if missing_columns:
        raise ValueError(f"Feature table is missing columns: {missing_columns}")
    if frame.empty:
        raise ValueError(f"Feature table {settings.feature_table!r} returned no rows.")
    if frame[settings.entity_column].duplicated().any():
        duplicates = int(frame[settings.entity_column].duplicated().sum())
        raise ValueError(
            f"Found {duplicates} duplicate values in {settings.entity_column!r}."
        )
    if frame[settings.target_column].isna().any():
        raise ValueError("Target column contains missing values.")

    frame[settings.split_time_column] = pd.to_datetime(
        frame[settings.split_time_column], errors="raise", utc=False
    )
    return frame


def clean_modeling_rows(
    frame: pd.DataFrame,
    settings: Settings,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    required = settings.feature_columns + [settings.target_column]
    missing_before = frame[required].isna().sum()
    dropped_rows = int(frame[required].isna().any(axis=1).sum())
    clean = frame.dropna(subset=required).copy()

    metadata = {
        "row_count_before_cleaning": int(len(frame)),
        "row_count_after_cleaning": int(len(clean)),
        "dropped_missing_rows": dropped_rows,
        "missing_values_before_cleaning": {
            key: int(value)
            for key, value in missing_before.items()
            if int(value) > 0
        },
    }
    return clean, metadata


def split_dataset(frame: pd.DataFrame, settings: Settings) -> DatasetSplit:
    clean, cleaning_metadata = clean_modeling_rows(frame, settings)
    X = clean[settings.feature_columns].copy()
    y = clean[settings.target_column].astype(int).copy()
    context = clean[[settings.entity_column, settings.split_time_column]].copy()

    if settings.split_strategy == "random_stratified":
        indices = clean.index.to_numpy()
        train_idx, test_idx = train_test_split(
            indices,
            test_size=settings.test_size,
            random_state=settings.random_state,
            stratify=y.loc[indices],
        )
        train_idx = pd.Index(train_idx)
        test_idx = pd.Index(test_idx)
    else:
        clean = clean.sort_values(
            [settings.split_time_column, settings.entity_column]
        ).copy()
        split_at = int(len(clean) * (1 - settings.test_size))
        if split_at <= 0 or split_at >= len(clean):
            raise ValueError("Temporal split produced an empty train or test partition.")
        train_idx = clean.index[:split_at]
        test_idx = clean.index[split_at:]
        X = clean[settings.feature_columns].copy()
        y = clean[settings.target_column].astype(int).copy()
        context = clean[[settings.entity_column, settings.split_time_column]].copy()

    X_train = X.loc[train_idx].copy()
    X_test = X.loc[test_idx].copy()
    y_train = y.loc[train_idx].copy()
    y_test = y.loc[test_idx].copy()
    train_context = context.loc[train_idx].copy()
    test_context = context.loc[test_idx].copy()

    metadata: dict[str, Any] = {
        **cleaning_metadata,
        "split_strategy": settings.split_strategy,
        "random_state": settings.random_state,
        "test_size": settings.test_size,
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "train_positive_rows": int(y_train.sum()),
        "test_positive_rows": int(y_test.sum()),
        "train_positive_rate": float(y_train.mean()),
        "test_positive_rate": float(y_test.mean()),
        "train_time_min": str(train_context[settings.split_time_column].min()),
        "train_time_max": str(train_context[settings.split_time_column].max()),
        "test_time_min": str(test_context[settings.split_time_column].min()),
        "test_time_max": str(test_context[settings.split_time_column].max()),
    }

    return DatasetSplit(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        train_context=train_context,
        test_context=test_context,
        metadata=metadata,
    )
