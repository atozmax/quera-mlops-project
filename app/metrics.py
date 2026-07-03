from __future__ import annotations

from dataclasses import dataclass, field
from threading import RLock
from typing import Dict, Iterable, Optional, Tuple


PROMETHEUS_CONTENT_TYPE = "text/plain; version=0.0.4; charset=utf-8"
HTTP_LATENCY_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0)
PREDICTION_LATENCY_BUCKETS = (0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0)


def _empty_buckets(buckets: Iterable[float]) -> Dict[str, int]:
    values = {str(bucket): 0 for bucket in buckets}
    values["+Inf"] = 0
    return values


def _observe_buckets(bucket_counts: Dict[str, int], buckets: Iterable[float], value: float) -> None:
    for bucket in buckets:
        if value <= bucket:
            bucket_counts[str(bucket)] += 1
    bucket_counts["+Inf"] += 1


def _format_number(value: float | int) -> str:
    if isinstance(value, int):
        return str(value)
    return f"{value:.12g}"


def _escape_label(value: str) -> str:
    return value.replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')


def _labels(**labels: str | int) -> str:
    if not labels:
        return ""
    payload = ",".join(
        f'{key}="{_escape_label(str(value))}"' for key, value in labels.items()
    )
    return f"{{{payload}}}"


@dataclass
class HistogramSnapshot:
    buckets: Dict[str, int] = field(default_factory=dict)
    total: float = 0.0
    count: int = 0


@dataclass
class RuntimeMetrics:
    predictions_total: int = 0
    prediction_errors_total: int = 0
    last_prediction_latency_ms: Optional[float] = None
    risk_level_counts: Dict[str, int] = field(
        default_factory=lambda: {"low": 0, "medium": 0, "high": 0}
    )
    http_requests_total: Dict[Tuple[str, str, int], int] = field(default_factory=dict)
    http_errors_total: Dict[Tuple[str, str, int], int] = field(default_factory=dict)
    http_latency_seconds: Dict[Tuple[str, str, int], HistogramSnapshot] = field(
        default_factory=dict
    )
    prediction_latency_seconds: HistogramSnapshot = field(
        default_factory=lambda: HistogramSnapshot(
            buckets=_empty_buckets(PREDICTION_LATENCY_BUCKETS)
        )
    )
    _lock: RLock = field(default_factory=RLock, init=False, repr=False)

    def record_http_request(
        self,
        method: str,
        path: str,
        status_code: int,
        duration_seconds: float,
    ) -> None:
        key = (method, path, status_code)
        with self._lock:
            self.http_requests_total[key] = self.http_requests_total.get(key, 0) + 1
            if status_code >= 400:
                self.http_errors_total[key] = self.http_errors_total.get(key, 0) + 1

            histogram = self.http_latency_seconds.setdefault(
                key,
                HistogramSnapshot(buckets=_empty_buckets(HTTP_LATENCY_BUCKETS)),
            )
            _observe_buckets(histogram.buckets, HTTP_LATENCY_BUCKETS, duration_seconds)
            histogram.total += duration_seconds
            histogram.count += 1

    def record_prediction(
        self,
        latency_ms: float,
        count: int = 1,
        risk_levels: Optional[Iterable[str]] = None,
    ) -> None:
        latency_seconds = latency_ms / 1000.0
        with self._lock:
            self.predictions_total += count
            self.last_prediction_latency_ms = latency_ms
            _observe_buckets(
                self.prediction_latency_seconds.buckets,
                PREDICTION_LATENCY_BUCKETS,
                latency_seconds,
            )
            self.prediction_latency_seconds.total += latency_seconds
            self.prediction_latency_seconds.count += 1

            for risk_level in risk_levels or []:
                self.risk_level_counts[risk_level] = (
                    self.risk_level_counts.get(risk_level, 0) + 1
                )

    def record_error(self) -> None:
        with self._lock:
            self.prediction_errors_total += 1

    def as_dict(self) -> dict:
        with self._lock:
            return {
                "predictions_total": self.predictions_total,
                "prediction_errors_total": self.prediction_errors_total,
                "last_prediction_latency_ms": self.last_prediction_latency_ms,
                "risk_level_counts": dict(self.risk_level_counts),
                "http_requests_total": sum(self.http_requests_total.values()),
                "http_errors_total": sum(self.http_errors_total.values()),
            }

    def prometheus_text(
        self,
        training_metrics: Optional[dict] = None,
        model_loaded: Optional[bool] = None,
    ) -> str:
        with self._lock:
            return _build_prometheus_text(
                predictions_total=self.predictions_total,
                prediction_errors_total=self.prediction_errors_total,
                last_prediction_latency_ms=self.last_prediction_latency_ms,
                risk_level_counts=dict(self.risk_level_counts),
                http_requests_total=dict(self.http_requests_total),
                http_errors_total=dict(self.http_errors_total),
                http_latency_seconds={
                    key: HistogramSnapshot(
                        buckets=dict(snapshot.buckets),
                        total=snapshot.total,
                        count=snapshot.count,
                    )
                    for key, snapshot in self.http_latency_seconds.items()
                },
                prediction_latency_seconds=HistogramSnapshot(
                    buckets=dict(self.prediction_latency_seconds.buckets),
                    total=self.prediction_latency_seconds.total,
                    count=self.prediction_latency_seconds.count,
                ),
                training_metrics=training_metrics or {},
                model_loaded=model_loaded,
            )


def _build_prometheus_text(
    predictions_total: int,
    prediction_errors_total: int,
    last_prediction_latency_ms: Optional[float],
    risk_level_counts: Dict[str, int],
    http_requests_total: Dict[Tuple[str, str, int], int],
    http_errors_total: Dict[Tuple[str, str, int], int],
    http_latency_seconds: Dict[Tuple[str, str, int], HistogramSnapshot],
    prediction_latency_seconds: HistogramSnapshot,
    training_metrics: dict,
    model_loaded: Optional[bool],
) -> str:
    lines: list[str] = []

    lines.extend(
        [
            "# HELP api_http_requests_total Total HTTP requests handled by the FastAPI service.",
            "# TYPE api_http_requests_total counter",
        ]
    )
    for (method, path, status_code), value in sorted(http_requests_total.items()):
        lines.append(
            "api_http_requests_total"
            f"{_labels(method=method, path=path, status_code=status_code)} "
            f"{value}"
        )

    lines.extend(
        [
            "# HELP api_http_errors_total Total HTTP responses with status code 4xx or 5xx.",
            "# TYPE api_http_errors_total counter",
        ]
    )
    for (method, path, status_code), value in sorted(http_errors_total.items()):
        lines.append(
            "api_http_errors_total"
            f"{_labels(method=method, path=path, status_code=status_code)} "
            f"{value}"
        )

    lines.extend(
        [
            "# HELP api_http_request_duration_seconds HTTP request latency in seconds.",
            "# TYPE api_http_request_duration_seconds histogram",
        ]
    )
    for (method, path, status_code), snapshot in sorted(http_latency_seconds.items()):
        for le, value in snapshot.buckets.items():
            lines.append(
                "api_http_request_duration_seconds_bucket"
                f"{_labels(method=method, path=path, status_code=status_code, le=le)} "
                f"{value}"
            )
        base_labels = _labels(method=method, path=path, status_code=status_code)
        lines.append(
            f"api_http_request_duration_seconds_sum{base_labels} "
            f"{_format_number(snapshot.total)}"
        )
        lines.append(
            f"api_http_request_duration_seconds_count{base_labels} {snapshot.count}"
        )

    lines.extend(
        [
            "# HELP model_predictions_total Total number of order predictions returned by the model.",
            "# TYPE model_predictions_total counter",
            f"model_predictions_total {predictions_total}",
            "# HELP model_prediction_errors_total Total prediction requests that failed inside the prediction endpoint.",
            "# TYPE model_prediction_errors_total counter",
            f"model_prediction_errors_total {prediction_errors_total}",
            "# HELP model_prediction_risk_level_total Total predictions by returned risk level.",
            "# TYPE model_prediction_risk_level_total counter",
        ]
    )
    for risk_level in ("low", "medium", "high"):
        lines.append(
            "model_prediction_risk_level_total"
            f"{_labels(risk_level=risk_level)} "
            f"{risk_level_counts.get(risk_level, 0)}"
        )

    last_latency_seconds = (
        0.0
        if last_prediction_latency_ms is None
        else last_prediction_latency_ms / 1000.0
    )
    lines.extend(
        [
            "# HELP model_last_prediction_latency_seconds Last successful prediction endpoint latency in seconds.",
            "# TYPE model_last_prediction_latency_seconds gauge",
            f"model_last_prediction_latency_seconds {_format_number(last_latency_seconds)}",
            "# HELP model_prediction_request_duration_seconds Prediction endpoint latency in seconds.",
            "# TYPE model_prediction_request_duration_seconds histogram",
        ]
    )
    for le, value in prediction_latency_seconds.buckets.items():
        lines.append(
            "model_prediction_request_duration_seconds_bucket"
            f"{_labels(le=le)} {value}"
        )
    lines.append(
        "model_prediction_request_duration_seconds_sum "
        f"{_format_number(prediction_latency_seconds.total)}"
    )
    lines.append(
        "model_prediction_request_duration_seconds_count "
        f"{prediction_latency_seconds.count}"
    )

    if model_loaded is not None:
        lines.extend(
            [
                "# HELP model_loaded Whether the serving model is currently loaded.",
                "# TYPE model_loaded gauge",
                f"model_loaded {1 if model_loaded else 0}",
            ]
        )

    numeric_training_metrics = {
        key: float(value)
        for key, value in training_metrics.items()
        if isinstance(value, (int, float))
    }
    if numeric_training_metrics:
        lines.extend(
            [
                "# HELP model_training_metric Numeric training metric from the active MLflow model run.",
                "# TYPE model_training_metric gauge",
            ]
        )
        for metric_name, metric_value in sorted(numeric_training_metrics.items()):
            lines.append(
                "model_training_metric"
                f"{_labels(metric=metric_name)} "
                f"{_format_number(metric_value)}"
            )

    return "\n".join(lines) + "\n"


runtime_metrics = RuntimeMetrics()
