"""Prometheus metrics of the prediction service, served by the API at GET /metrics.

Every POST /v1/predict is counted, also requests that fail before anything reaches the prediction
log (400, 404, 413, 422, 500), so the error rate is visible here and not in the log:

  voiceguard_api_requests_total{model, status}          requests by requested model and HTTP status
  voiceguard_api_request_duration_seconds{model}        time to answer, histogram
  voiceguard_api_requests_in_progress                   requests being processed now
  voiceguard_api_predictions_total{model_id, decision}  decisions returned, per model
  voiceguard_api_info{default_model}                    always 1; the label names the default model

plus prometheus_client's process metrics (memory, CPU, open files) of the service process.

`model` is the requested model: a known model id, "all", the default model when none was given, or
"unknown", so a client cannot create new label values.
"""
from __future__ import annotations

import time

from prometheus_client import (CONTENT_TYPE_LATEST, CollectorRegistry, Counter, Gauge, Histogram,
                               ProcessCollector, generate_latest)

PREDICT_PATH = "/v1/predict"
# CPU encoder: a 4 s clip takes a few hundred ms; uploads are limited to 30 s of audio
BUCKETS = (0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0)


class ApiMetrics:
    """One registry per app, so several apps (e.g. in tests) do not share counters."""

    def __init__(self, default_model: str, model_ids):
        self.registry = r = CollectorRegistry()
        self.default_model = default_model
        self.known = set(model_ids) | {"all"}
        self.requests = Counter("voiceguard_api_requests", "POST /v1/predict requests by model and HTTP status",
                                ["model", "status"], registry=r)
        self.duration = Histogram("voiceguard_api_request_duration_seconds", "Time to answer POST /v1/predict",
                                  ["model"], buckets=BUCKETS, registry=r)
        self.in_progress = Gauge("voiceguard_api_requests_in_progress", "POST /v1/predict requests being processed",
                                 registry=r)
        self.predictions = Counter("voiceguard_api_predictions", "Decisions returned by POST /v1/predict, per model",
                                   ["model_id", "decision"], registry=r)
        self.info = Gauge("voiceguard_api_info", "Prediction service; the label names the default model",
                          ["default_model"], registry=r)
        self.info.labels(default_model).set(1)
        ProcessCollector(registry=r)

    def update_models(self, default_model: str, model_ids) -> None:
        """Refresh known model ids and voiceguard_api_info after POST /v1/admin/reload."""
        if default_model != self.default_model:
            try:
                self.info.remove(self.default_model)
            except KeyError:
                pass
            self.default_model = default_model
            self.info.labels(default_model).set(1)
        self.known = set(model_ids) | {"all"}

    def model_label(self, requested: str | None) -> str:
        model = requested or self.default_model
        return model if model in self.known else "unknown"

    def observe_predictions(self, response: dict) -> None:
        """Count the decisions of one /v1/predict response (one per model for model=all)."""
        for p in response.get("predictions") or [response]:
            self.predictions.labels(p["model_id"], p["decision"]).inc()

    async def middleware(self, request, call_next):
        """HTTP middleware: requests, status, duration and in-progress count of POST /v1/predict."""
        if request.method != "POST" or request.url.path != PREDICT_PATH:
            return await call_next(request)
        model = self.model_label(request.query_params.get("model"))
        status, t0 = 500, time.perf_counter()   # an unhandled error propagates and counts as 500
        self.in_progress.inc()
        try:
            response = await call_next(request)
            status = response.status_code
            return response
        finally:
            self.in_progress.dec()
            self.requests.labels(model, str(status)).inc()
            self.duration.labels(model).observe(time.perf_counter() - t0)

    def render(self) -> tuple[bytes, str]:
        """Body and content type of GET /metrics."""
        return generate_latest(self.registry), CONTENT_TYPE_LATEST
