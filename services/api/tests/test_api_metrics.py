"""GET /metrics (voiceguard.monitoring.api_metrics), with the stub encoder of test_api.py."""
import os

import pytest
from prometheus_client.parser import text_string_to_metric_families

os.environ["VOICEGUARD_NO_AUTOLOAD"] = "1"

from fastapi.testclient import TestClient  # noqa: E402

from app.detector import Detector  # noqa: E402
from app.main import create_app  # noqa: E402
from test_api import MODELS, StubEncoder, post, wav_bytes  # noqa: E402


@pytest.fixture
def client():
    """A fresh app per test, so every test starts from zero counts."""
    return TestClient(create_app(Detector(MODELS, encoder=StubEncoder()), with_ui=False))


def value(client, name, **labels):
    r = client.get("/metrics")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/plain")
    for family in text_string_to_metric_families(r.text):
        for s in family.samples:
            if s.name == name and s.labels == labels:
                return s.value
    return 0.0


def test_metrics_endpoint(client):
    assert value(client, "voiceguard_api_info", default_model="v1") == 1.0
    assert value(client, "voiceguard_api_requests_in_progress") == 0.0


def test_requests_are_counted_by_model_and_status(client):
    post(client, wav_bytes())                          # default model
    post(client, wav_bytes(), model="v2")
    post(client, wav_bytes(), model="all")
    post(client, wav_bytes(), model="no-such-model")   # 404
    post(client, wav_bytes(silent=True))               # 422, never reaches the prediction log
    assert value(client, "voiceguard_api_requests_total", model="v1", status="200") == 1
    assert value(client, "voiceguard_api_requests_total", model="v2", status="200") == 1
    assert value(client, "voiceguard_api_requests_total", model="all", status="200") == 1
    assert value(client, "voiceguard_api_requests_total", model="unknown", status="404") == 1
    assert value(client, "voiceguard_api_requests_total", model="v1", status="422") == 1
    assert value(client, "voiceguard_api_request_duration_seconds_count", model="v1") == 2
    assert value(client, "voiceguard_api_requests_in_progress") == 0.0


def test_decisions_are_counted_per_model(client):
    post(client, wav_bytes(), model="all")
    post(client, wav_bytes())
    per_model = {}
    r = client.get("/metrics")
    for family in text_string_to_metric_families(r.text):
        for s in family.samples:
            if s.name == "voiceguard_api_predictions_total":
                per_model[s.labels["model_id"]] = per_model.get(s.labels["model_id"], 0) + s.value
    assert per_model.pop("v1") == 2
    assert len(per_model) == 5 and set(per_model.values()) == {1.0}


def test_other_routes_are_not_counted(client):
    client.get("/healthz")
    client.get("/v1/models")
    r = client.get("/metrics")
    assert "voiceguard_api_requests_total{" not in r.text


def test_admin_reload_refreshes_api_info_metric(monkeypatch):
    det = Detector(MODELS, encoder=StubEncoder())
    c = TestClient(create_app(det, with_ui=False))
    assert value(c, "voiceguard_api_info", default_model="v1") == 1.0
    monkeypatch.setenv("DEFAULT_MODEL", "v2")
    r = c.post("/v1/admin/reload")
    assert r.status_code == 200
    assert value(c, "voiceguard_api_info", default_model="v2") == 1.0
    assert value(c, "voiceguard_api_info", default_model="v1") == 0.0
