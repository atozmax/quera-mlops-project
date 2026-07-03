from __future__ import annotations

import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request, Response, status

from . import config
from .metrics import PROMETHEUS_CONTENT_TYPE, runtime_metrics
from .model_loader import ModelService
from .predictor import predict_records
from .schemas import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    HealthResponse,
    MetricsResponse,
    ModelInfoResponse,
    OrderFeatures,
    PredictionResponse,
)

model_service = ModelService()


@asynccontextmanager
async def lifespan(app: FastAPI):
    model_service.load()
    yield


app = FastAPI(
    title=config.APP_TITLE,
    version=config.APP_VERSION,
    description="FastAPI service for Olist late-delivery prediction. Swagger UI at /docs.",
    lifespan=lifespan,
)


@app.middleware("http")
async def collect_http_metrics(request: Request, call_next):
    started = time.perf_counter()
    status_code = 500
    try:
        response = await call_next(request)
        status_code = response.status_code
        return response
    finally:
        route = request.scope.get("route")
        route_path = getattr(route, "path", request.url.path)
        runtime_metrics.record_http_request(
            method=request.method,
            path=route_path,
            status_code=status_code,
            duration_seconds=time.perf_counter() - started,
        )


@app.get("/", tags=["service"])
def root() -> dict:
    return {
        "message": config.APP_TITLE,
        "docs": "/docs",
        "health": "/health",
        "model_info": "/model-info",
        "predict": "/predict",
        "metrics": "/metrics",
        "metrics_summary": "/metrics-summary",
    }


@app.get("/health", response_model=HealthResponse, tags=["service"])
def health() -> HealthResponse:
    if model_service.state.loaded:
        return HealthResponse(status="ok", model_loaded=True)
    return HealthResponse(
        status="error",
        model_loaded=False,
        error=model_service.state.error,
    )


@app.get("/model-info", response_model=ModelInfoResponse, tags=["model"])
def model_info() -> ModelInfoResponse:
    return ModelInfoResponse(**model_service.model_info())


@app.get("/metrics", tags=["monitoring"])
def prometheus_metrics() -> Response:
    return Response(
        content=runtime_metrics.prometheus_text(
            training_metrics=model_service.state.metrics,
            model_loaded=model_service.state.loaded,
        ),
        media_type=PROMETHEUS_CONTENT_TYPE,
    )


@app.get("/metrics-summary", response_model=MetricsResponse, tags=["monitoring"])
def metrics_summary() -> MetricsResponse:
    return MetricsResponse(
        training_metrics={
            key: float(value)
            for key, value in model_service.state.metrics.items()
            if isinstance(value, (int, float))
        },
        runtime=runtime_metrics.as_dict(),
    )


@app.post("/predict", response_model=PredictionResponse, tags=["prediction"])
def predict(payload: OrderFeatures) -> PredictionResponse:
    try:
        model = model_service.require_model()
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Model is not loaded: {exc}",
        ) from exc

    started = time.perf_counter()
    try:
        result = predict_records(
            model,
            [payload],
            threshold=model_service.state.prediction_threshold,
            model_name=model_service.state.model_name or config.MLFLOW_MODEL_NAME,
            model_version=model_service.state.model_version,
        )[0]
    except HTTPException:
        runtime_metrics.record_error()
        raise
    except Exception:
        runtime_metrics.record_error()
        raise
    else:
        runtime_metrics.record_prediction(
            latency_ms=(time.perf_counter() - started) * 1000.0,
            count=1,
            risk_levels=[result.risk_level],
        )
        return result


@app.post("/predict-batch", response_model=BatchPredictionResponse, tags=["prediction"])
def predict_batch(payload: BatchPredictionRequest) -> BatchPredictionResponse:
    try:
        model = model_service.require_model()
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Model is not loaded: {exc}",
        ) from exc

    started = time.perf_counter()
    try:
        predictions = predict_records(
            model,
            payload.records,
            threshold=model_service.state.prediction_threshold,
            model_name=model_service.state.model_name or config.MLFLOW_MODEL_NAME,
            model_version=model_service.state.model_version,
        )
    except HTTPException:
        runtime_metrics.record_error()
        raise
    except Exception:
        runtime_metrics.record_error()
        raise
    else:
        runtime_metrics.record_prediction(
            latency_ms=(time.perf_counter() - started) * 1000.0,
            count=len(predictions),
            risk_levels=[prediction.risk_level for prediction in predictions],
        )
        return BatchPredictionResponse(count=len(predictions), predictions=predictions)
