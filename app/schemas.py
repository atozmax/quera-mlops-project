from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field


class OrderFeatures(BaseModel):
    """One ML-ready order feature row for late-delivery prediction."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "purchase_hour": 14,
                "purchase_day_of_week": 2,
                "purchase_month": 6,
                "is_weekend": 0,
                "approval_delay_hours": 2.5,
                "estimated_delivery_days": 12.0,
                "customer_state": "SP",
                "main_seller_state": "SP",
                "same_state": 1,
                "item_count": 1,
                "unique_product_count": 1,
                "seller_count": 1,
                "has_multiple_sellers": 0,
                "total_price": 120.50,
                "total_freight": 18.20,
                "freight_ratio": 0.15,
                "payment_count": 1,
                "max_payment_installments": 1,
                "main_product_category": "health_beauty",
                "total_weight_g": 450.0,
                "total_volume_cm3": 1200.0,
            }
        },
    )

    purchase_hour: int = Field(..., ge=0, le=23)
    purchase_day_of_week: int = Field(..., ge=0, le=6)
    purchase_month: int = Field(..., ge=1, le=12)
    is_weekend: int = Field(..., ge=0, le=1)
    approval_delay_hours: float = Field(..., ge=0)
    estimated_delivery_days: float = Field(..., ge=0)
    customer_state: str
    main_seller_state: str
    same_state: int = Field(..., ge=0, le=1)
    item_count: int = Field(..., ge=1)
    unique_product_count: int = Field(..., ge=1)
    seller_count: int = Field(..., ge=1)
    has_multiple_sellers: int = Field(..., ge=0, le=1)
    total_price: float = Field(..., ge=0)
    total_freight: float = Field(..., ge=0)
    freight_ratio: float = Field(..., ge=0)
    payment_count: int = Field(..., ge=1)
    max_payment_installments: int = Field(..., ge=1)
    main_product_category: str
    total_weight_g: float = Field(..., ge=0)
    total_volume_cm3: float = Field(..., ge=0)


class BatchPredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    records: List[OrderFeatures] = Field(..., min_length=1, max_length=100)


class PredictionResponse(BaseModel):
    prediction: int
    prediction_label: str
    probability: Optional[float]
    threshold: float


class BatchPredictionResponse(BaseModel):
    count: int
    predictions: List[PredictionResponse]


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    error: Optional[str] = None


class ModelInfoResponse(BaseModel):
    model_loaded: bool
    tracking_uri: str
    experiment_name: str
    model_name: str
    model_version: str
    model_uri: Optional[str] = None
    run_id: Optional[str] = None
    run_name: Optional[str] = None
    dataset_version: str
    target: str
    threshold: float
    metrics: dict = {}
    params: dict = {}
    tags: dict = {}
    error: Optional[str] = None


class MetricsResponse(BaseModel):
    training_metrics: Dict[str, float] = {}
    runtime: Dict[str, Any] = {}
