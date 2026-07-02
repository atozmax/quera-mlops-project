from __future__ import annotations

from typing import Iterable, List, Optional

import numpy as np
import pandas as pd
from fastapi import HTTPException, status

from . import config
from .schemas import OrderFeatures, PredictionResponse


def records_to_dataframe(records: Iterable[OrderFeatures]) -> pd.DataFrame:
    rows = [record.model_dump(exclude={"order_id"}) for record in records]
    frame = pd.DataFrame(rows)

    forbidden = [
        column for column in frame.columns if column in config.FORBIDDEN_FIELDS
    ]
    if forbidden:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"message": "Unexpected fields", "unknown_fields": forbidden},
        )

    missing_columns = [
        column
        for column in config.EXPECTED_FEATURE_COLUMNS
        if column not in frame.columns
    ]
    if missing_columns:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "message": "Missing model features",
                "missing_fields": missing_columns,
            },
        )

    return frame[config.EXPECTED_FEATURE_COLUMNS]


def classify_risk(probability: float, threshold: float) -> str:
    medium_boundary = threshold / 2.0
    if probability >= threshold:
        return "high"
    if probability >= medium_boundary:
        return "medium"
    return "low"


def recommended_action(risk_level: str) -> str:
    if risk_level == "high":
        return (
            "Prioritize this order for immediate seller follow-up and shipment "
            "intervention."
        )
    if risk_level == "medium":
        return (
            "Review seller and shipment status and consider proactive customer "
            "communication."
        )
    return "Continue standard monitoring; no immediate intervention is required."


def prediction_explanation(
    probability: float,
    threshold: float,
    risk_level: str,
) -> str:
    comparison = "at or above" if probability >= threshold else "below"
    return (
        f"The estimated late-delivery probability is {probability:.3f}, which is "
        f"{comparison} the decision threshold of {threshold:.3f}; the order is "
        f"classified as {risk_level} risk."
    )


def predict_records(
    model,
    records: List[OrderFeatures],
    threshold: float,
    model_name: str,
    model_version: Optional[str],
) -> List[PredictionResponse]:
    features = records_to_dataframe(records)

    if hasattr(model, "predict_proba"):
        probability = model.predict_proba(features)[:, 1]
    else:
        raw = model.predict(features)
        probability = np.asarray(raw, dtype=float)

    prediction = (probability >= threshold).astype(int)
    responses: List[PredictionResponse] = []

    for index, record in enumerate(records):
        probability_value = float(probability[index])
        risk_level = classify_risk(probability_value, threshold)
        responses.append(
            PredictionResponse(
                order_id=record.order_id,
                prediction=int(prediction[index]),
                prediction_label=(
                    config.POSITIVE_LABEL
                    if prediction[index] == 1
                    else config.NEGATIVE_LABEL
                ),
                late_delivery_probability=probability_value,
                probability=probability_value,
                risk_level=risk_level,
                threshold=threshold,
                model_name=model_name,
                model_version=model_version,
                explanation=prediction_explanation(
                    probability=probability_value,
                    threshold=threshold,
                    risk_level=risk_level,
                ),
                recommended_action=recommended_action(risk_level),
            )
        )

    return responses
