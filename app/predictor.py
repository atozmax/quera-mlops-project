from __future__ import annotations

from typing import Iterable, List

import numpy as np
import pandas as pd
from fastapi import HTTPException, status

from . import config
from .schemas import OrderFeatures, PredictionResponse


def records_to_dataframe(records: Iterable[OrderFeatures]) -> pd.DataFrame:
    rows = [record.model_dump() for record in records]
    df = pd.DataFrame(rows)

    forbidden = [column for column in df.columns if column in config.FORBIDDEN_FIELDS]
    if forbidden:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"message": "field not expected", "unknown_fields": forbidden},
        )

    missing_cols = [
        column for column in config.EXPECTED_FEATURE_COLUMNS if column not in df.columns
    ]
    if missing_cols:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"message": "missing feature handling", "missing_fields": missing_cols},
        )

    return df[config.EXPECTED_FEATURE_COLUMNS]


def predict_records(model, records: List[OrderFeatures]) -> List[PredictionResponse]:
    X = records_to_dataframe(records)

    if hasattr(model, "predict_proba"):
        probability = model.predict_proba(X)[:, 1]
    else:
        raw = model.predict(X)
        probability = np.asarray(raw, dtype=float)

    prediction = (probability >= config.PREDICTION_THRESHOLD).astype(int)

    return [
        PredictionResponse(
            prediction=int(prediction[index]),
            prediction_label=(
                config.POSITIVE_LABEL
                if prediction[index] == 1
                else config.NEGATIVE_LABEL
            ),
            probability=float(probability[index]),
            threshold=config.PREDICTION_THRESHOLD,
        )
        for index in range(len(X))
    ]
