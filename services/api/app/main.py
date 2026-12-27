"""VoiceGuard prediction service: REST API + web demo in one FastAPI app.

  GET  /healthz                    liveness + default model
  GET  /v1/models                  every available model version with its threshold
  POST /v1/predict?model=v2        multipart field "file" (wav/flac/mp3/ogg/webm, max 30 s);
                                   model is optional (default: DEFAULT_MODEL, "v1");
                                   model=all scores the clip with every version
  GET  /ui                         Gradio demo (upload or record, pick a model or compare all)
  GET  /docs                       interactive API docs (Swagger)
  GET  /metrics                    Prometheus metrics (voiceguard.monitoring.api_metrics)

Run from the repo root:
  uvicorn app.main:app --app-dir services/api --port 8000
Env: MODELS_ROOT (default <repo>/models), DEFAULT_MODEL (default v1), UNCERTAIN_MARGIN (default 0),
     SHADOW_MODEL (optional TiP shadow model id, e.g. v2),
     CANARY_MODEL (optional TiP canary model id, e.g. v2),
     CANARY_TRAFFIC_PCT (0-100, default 0)
"""
from __future__ import annotations

import os
import random
import tempfile
import time
import uuid
from dataclasses import asdict
from pathlib import Path

from fastapi import FastAPI, File, Header, HTTPException, Query, UploadFile
from fastapi.responses import RedirectResponse, Response
from voiceguard.monitoring import log_prediction
from voiceguard.monitoring.api_metrics import ApiMetrics

from .detector import Analysis, Detector

REPO_ROOT = Path(__file__).resolve().parents[3]
MAX_UPLOAD_BYTES = 20 * 1024 * 1024  # 20 MB is plenty for 30 s of any format


def _pred_json(p) -> dict:
    d = asdict(p)
    d["score"], d["p_spoof"] = round(d["score"], 4), round(d["p_spoof"], 4)
    if d.get("notice") is None:
        d.pop("notice", None)
    return d


def _tip_config(det: Detector) -> dict:
    """Active Test-in-Production (Shadow / Canary) configuration from environment variables."""
    shadow = (os.getenv("SHADOW_MODEL") or "").strip() or None
    if shadow and shadow not in det.heads:
        shadow = None
    canary = (os.getenv("CANARY_MODEL") or "").strip() or None
    if canary and canary not in det.heads:
        canary = None
    try:
        canary_pct = max(0.0, min(100.0, float(os.getenv("CANARY_TRAFFIC_PCT", "0"))))
    except ValueError:
        canary_pct = 0.0
    if not canary:
        canary_pct = 0.0
    return {
        "shadow_model": shadow,
        "canary_model": canary,
        "canary_traffic_pct": canary_pct,
    }


def create_app(detector: Detector | None = None, with_ui: bool = True) -> FastAPI:
    det = detector or Detector(os.getenv("MODELS_ROOT", str(REPO_ROOT / "models")))
    app = FastAPI(title="VoiceGuard", version="0.1.0",
                  description="Predicts whether a short English speech recording is real or AI-generated.")
    app.state.detector = det
    app.state.started = time.time()
    metrics = app.state.metrics = ApiMetrics(det.default_model, det.heads)  # monitoring: GET /metrics
    app.middleware("http")(metrics.middleware)

    @app.get("/metrics", include_in_schema=False)
    def prometheus_metrics():
        body, content_type = metrics.render()
        return Response(body, media_type=content_type)

    @app.get("/", include_in_schema=False)
    def root():
        return RedirectResponse("/ui" if with_ui else "/docs")

    @app.get("/healthz")
    def healthz():
        tip = _tip_config(det)
        return {"status": "ok", "default_model": det.default_model, "models_loaded": len(det.heads),
                "model_source": det.model_source, "uncertain_margin": det.uncertain_margin,
                "tip": tip, "uptime_s": round(time.time() - app.state.started, 1)}

    @app.get("/v1/models")
    def list_models():
        return {
            "default": det.default_model,
            "model_source": det.model_source,
            "uncertain_margin": det.uncertain_margin,
            "tip": _tip_config(det),
            "model_card": "docs/MODEL_CARD.md",
            "encoder": getattr(det.encoder, "name", type(det.encoder).__name__),
            "models": [
                {"model_id": h.model_id, "version": h.version, "threshold": h.threshold,
                 "description": h.description, "trained_on": h.config.get("trained_on"),
                 "data_version": h.config.get("data_version"),
                 "acceptance": h.config.get("acceptance")}
                for h in det.heads.values()
            ],
        }

    @app.post("/v1/admin/reload")
    def reload_models(x_admin_token: str | None = Header(default=None)):
        expected = os.getenv("ADMIN_TOKEN", "")
        if expected and x_admin_token != expected:
            raise HTTPException(403, "invalid or missing admin token")
        res = det.reload()
        metrics.update_models(det.default_model, det.heads)
        return {"status": "reloaded", **res}

    @app.post("/v1/predict")
    async def predict(file: UploadFile = File(...),
                      model: str | None = Query(None, description='model id, e.g. "v2"; "all" = every model')):
        request_id = str(uuid.uuid4())
        t0 = time.perf_counter()
        if model is not None and model != "all" and model not in det.heads:
            raise HTTPException(404, f"unknown model {model!r}; available: {list(det.heads)}")
        data = await file.read()
        if not data:
            raise HTTPException(400, "empty upload")
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, "file too large")
        suffix = Path(file.filename or "").suffix or ".wav"
        # The audio is written to a temp file only to decode it and is deleted immediately:
        # the service does not store uploads (privacy decision in the proposal).
        # delete=False + explicit unlink: on Windows an open NamedTemporaryFile cannot be reopened
        # by name (libsndfile / ffmpeg), so close it before decoding.
        tip = _tip_config(det)
        routing = "explicit"
        shadow_id: str | None = None
        if model == "all":
            requested_ids = ["all"]
        elif model is not None:
            requested_ids = [model]
        else:
            # Test in Production (TiP): optional Canary routing + Shadow scoring (~1 ms extra
            # because the frozen wav2vec2 encoder is shared across all heads).
            if tip["canary_model"] and tip["canary_traffic_pct"] > 0 and random.random() * 100.0 < tip["canary_traffic_pct"]:
                primary_id = tip["canary_model"]
                routing = "canary"
            else:
                primary_id = det.default_model
                routing = "champion"
            requested_ids = [primary_id]
            if tip["shadow_model"] and tip["shadow_model"] != primary_id:
                shadow_id = tip["shadow_model"]
                requested_ids.append(shadow_id)

        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(data)
        try:
            a: Analysis = det.analyze_file(tmp.name, requested_ids)
        except ValueError as e:
            raise HTTPException(422, str(e))
        finally:
            os.unlink(tmp.name)
        meta = {
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
            "model_latency_ms": round(a.latency_ms, 1),
            "duration_s": round(a.duration_s, 2),
            "audio_stats": {k: round(v, 4) for k, v in a.stats.items()},
        }
        out = {"request_id": request_id, "routing": routing}
        if model == "all":
            out["predictions"] = [_pred_json(p) for p in a.predictions]
            out.update(meta)
            log_payload = out
        else:
            primary_json = _pred_json(a.predictions[0])
            out.update(primary_json)
            out.update(meta)
            if shadow_id is not None and len(a.predictions) > 1:
                # Shadow prediction is NEVER shown to the caller; it is logged alongside the
                # champion prediction under the same request_id for offline TiP comparison.
                shadow_json = _pred_json(a.predictions[1])
                log_payload = {
                    "request_id": request_id,
                    "predictions": [primary_json, shadow_json],
                    **meta,
                }
            else:
                log_payload = out
        log_prediction(log_payload, embedding=a.extra.get("embedding"))  # monitoring; never raises
        metrics.observe_predictions(out)   # GET /metrics: the decisions returned to the caller (no shadow)
        return out

    if with_ui:
        import gradio as gr

        from .ui import CSS, THEME, build_ui

        app = gr.mount_gradio_app(app, build_ui(det), path="/ui", theme=THEME, css=CSS, footer_links=[])
    return app


app = create_app() if os.getenv("VOICEGUARD_NO_AUTOLOAD") != "1" else None
