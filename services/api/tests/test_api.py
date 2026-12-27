"""API tests with a stub encoder (no wav2vec2 download needed). Run from the repo root:
    pytest services/api/tests
"""
import io
import os
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

os.environ["VOICEGUARD_NO_AUTOLOAD"] = "1"

from fastapi.testclient import TestClient  # noqa: E402

from app.detector import Detector  # noqa: E402
from app.main import create_app  # noqa: E402

MODELS = Path(__file__).resolve().parents[3] / "models"
EXPECTED = {"v1", "v2", "v3", "ablations/e3_piper_k150", "ablations/e3_piper_k472", "ablations/e3_kokoro_k472"}


class StubEncoder:
    """Returns a fixed 768-d vector, so scores are deterministic."""

    def __init__(self, value: float = 0.0):
        self.value = value

    def __call__(self, x):
        assert x.shape == (64_000,)
        return np.full(768, self.value, dtype=np.float32)


def wav_bytes(seconds=3.0, sr=16_000, silent=False):
    t = np.arange(int(seconds * sr)) / sr
    x = np.zeros_like(t) if silent else 0.3 * np.sin(2 * np.pi * 220 * t) * (1 + 0.5 * np.sin(2 * np.pi * 3 * t))
    buf = io.BytesIO()
    sf.write(buf, x.astype(np.float32), sr, format="WAV")
    return buf.getvalue()


@pytest.fixture(scope="module")
def det():
    return Detector(MODELS, encoder=StubEncoder())


@pytest.fixture(scope="module")
def client(det):
    return TestClient(create_app(det, with_ui=False))


def post(client, data, **params):
    return client.post("/v1/predict", params=params, files={"file": ("a.wav", data, "audio/wav")})


def test_all_models_discovered(det):
    assert set(det.heads) == EXPECTED
    assert det.default_model == "v1"


def test_healthz_and_models(client):
    assert client.get("/healthz").json()["models_loaded"] == len(EXPECTED)
    ids = {m["model_id"] for m in client.get("/v1/models").json()["models"]}
    assert ids == EXPECTED


def test_predict_default_schema(client):
    r = post(client, wav_bytes())
    assert r.status_code == 200, r.text
    j = r.json()
    for k in ["request_id", "model_id", "model_version", "p_spoof", "score", "decision", "threshold", "latency_ms"]:
        assert k in j
    assert j["model_id"] == "v1" and j["decision"] in {"real", "fake", "uncertain"}


def test_predict_each_model_uses_its_own_threshold(client, det):
    for mid in EXPECTED:
        j = post(client, wav_bytes(), model=mid).json()
        assert j["model_id"] == mid
        assert j["threshold"] == pytest.approx(det.heads[mid].threshold)


def test_predict_all(client):
    j = post(client, wav_bytes(), model="all").json()
    assert {p["model_id"] for p in j["predictions"]} == EXPECTED


def test_unknown_model(client):
    assert post(client, wav_bytes(), model="v9").status_code == 404


def test_resampling_any_rate(client):
    assert post(client, wav_bytes(sr=44_100)).status_code == 200


def test_rejects_long_silent_and_garbage(client):
    assert post(client, wav_bytes(seconds=31)).status_code == 422
    assert post(client, wav_bytes(silent=True)).status_code == 422
    assert post(client, b"not audio").status_code == 422


def test_threshold_decisions():
    d = Detector(MODELS, encoder=StubEncoder(), uncertain_margin=1.0)
    h = d.heads["v1"]
    assert d.decide(h, h.threshold) == "fake"
    assert d.decide(h, h.threshold - 0.5) == "uncertain"
    assert d.decide(h, h.threshold - 1.5) == "real"


def test_models_expose_data_version_and_reload(client, monkeypatch):
    models_resp = client.get("/v1/models").json()
    assert models_resp["model_source"] == "local"
    for m in models_resp["models"]:
        assert "dvc_manifest_md5" in m["data_version"]

    r = client.post("/v1/admin/reload")
    assert r.status_code == 200
    assert r.json()["status"] == "reloaded"

    monkeypatch.setenv("ADMIN_TOKEN", "secret-token")
    assert client.post("/v1/admin/reload").status_code == 403
    assert client.post("/v1/admin/reload", headers={"X-Admin-Token": "secret-token"}).status_code == 200


def test_mlflow_fallback_to_local(monkeypatch):
    def _fail(*_args, **_kwargs):
        raise ConnectionError("mlflow unreachable")

    monkeypatch.setattr("app.detector.fetch_registry_models", _fail)
    d = Detector(MODELS, encoder=StubEncoder(), model_source="mlflow", mlflow_tracking_uri="http://127.0.0.1:1")
    assert d.model_source == "local (mlflow fallback)"
    assert d.default_model == "v1"


def test_shadow_deployment_logs_both_hides_shadow_from_caller(client, monkeypatch):
    captured = []
    monkeypatch.setenv("SHADOW_MODEL", "v2")
    monkeypatch.setattr("app.main.log_prediction", lambda payload, embedding=None: captured.append(payload) or 0)

    r = post(client, wav_bytes())
    assert r.status_code == 200
    j = r.json()
    assert j["model_id"] == "v1"
    assert j["routing"] == "champion"
    assert "predictions" not in j

    assert len(captured) == 1
    logged_ids = [p["model_id"] for p in captured[0]["predictions"]]
    assert logged_ids == ["v1", "v2"]
    assert captured[0]["request_id"] == j["request_id"]

    health = client.get("/healthz").json()
    assert health["tip"]["shadow_model"] == "v2"


def test_canary_routing_serves_canary_model(client, monkeypatch):
    monkeypatch.setenv("CANARY_MODEL", "v2")
    monkeypatch.setenv("CANARY_TRAFFIC_PCT", "100")

    r = post(client, wav_bytes())
    assert r.status_code == 200
    j = r.json()
    assert j["model_id"] == "v2"
    assert j["routing"] == "canary"

    models_resp = client.get("/v1/models").json()
    assert models_resp["tip"]["canary_model"] == "v2"
    assert models_resp["tip"]["canary_traffic_pct"] == 100.0
    assert models_resp["model_card"] == "docs/MODEL_CARD.md"


def test_uncertain_band_returns_notice_in_api_and_ui():
    from app.ui import _single

    d = Detector(MODELS, encoder=StubEncoder(), uncertain_margin=100.0)
    # StubEncoder produces a score below v1's threshold (5.90); a large margin puts it in [threshold-100, threshold)
    c = TestClient(create_app(d, with_ui=False))
    r = post(c, wav_bytes())
    assert r.status_code == 200
    j = r.json()
    assert j["decision"] == "uncertain"
    assert "notice" in j and "Borderline score" in j["notice"]

    a = d.analyze_array(np.full(16_000, 0.1, dtype=np.float32), ["v1"])
    html_out = _single(a.predictions[0], a)
    assert "vg-notice" in html_out
    assert "Borderline score" in html_out
