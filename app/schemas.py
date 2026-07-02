from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


class OrderFeatures(BaseModel):
    """One order identifier plus the 21 ML-ready feature values."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "order_id": "example-order-001",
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

    order_id: str = Field(..., min_length=1, max_length=128)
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
    order_id: str
    prediction: int
    prediction_label: str
    late_delivery_probability: float
    probability: float = Field(
        ...,
        description="Backward-compatible alias of late_delivery_probability.",
    )
    risk_level: Literal["low", "medium", "high"]
    threshold: float
    model_name: str
    model_version: Optional[str] = None
    explanation: str
    recommended_action: str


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
    model_version: Optional[str] = None
    model_alias: Optional[str] = None
    model_uri: Optional[str] = None
    preprocessor_model_name: Optional[str] = None
    preprocessor_model_version: Optional[str] = None
    preprocessor_model_alias: Optional[str] = None
    preprocessor_uri: Optional[str] = None
    run_id: Optional[str] = None
    run_name: Optional[str] = None
    dataset_version: str
    target: str
    threshold: float
    metrics: dict = Field(default_factory=dict)
    params: dict = Field(default_factory=dict)
    tags: dict = Field(default_factory=dict)
    error: Optional[str] = None


class MetricsResponse(BaseModel):
    training_metrics: Dict[str, float] = Field(default_factory=dict)
    runtime: Dict[str, Any] = Field(default_factory=dict)
