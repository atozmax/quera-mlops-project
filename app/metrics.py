from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class RuntimeMetrics:
    predictions_total: int = 0
    prediction_errors_total: int = 0
    last_prediction_latency_ms: Optional[float] = None

    def record_prediction(self, latency_ms: float) -> None:
        self.predictions_total += 1
        self.last_prediction_latency_ms = latency_ms

    def record_error(self) -> None:
        self.prediction_errors_total += 1

    def as_dict(self) -> dict:
        return {
            "predictions_total": self.predictions_total,
            "prediction_errors_total": self.prediction_errors_total,
            "last_prediction_latency_ms": self.last_prediction_latency_ms,
        }


runtime_metrics = RuntimeMetrics()
