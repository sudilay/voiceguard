"""Demo page server against a fake API: no model, no MLflow server, no download."""
import json
import sys
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[2] / "src"))
import server as demo  # noqa: E402
from voiceguard import model_registry  # noqa: E402


@pytest.fixture
def env(monkeypatch):
    """(call, state): call(path, body, headers) -> (status, bytes); state drives the fake API."""
    state = {"live": "v1", "next": "v1", "source": "mlflow (http://mlflow:5000)", "accepted": True, "calls": []}

    class Api(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def answer(self):
            self.rfile.read(int(self.headers.get("Content-Length") or 0))
            state["calls"].append(self.path)
            if self.path == "/v1/admin/reload":
                state["live"] = state["next"]
            out = {"/healthz": {"default_model": state["live"], "model_source": state["source"]},
                   "/v1/models": {"default": state["live"], "models": [
                       {"model_id": "v1"}, {"model_id": "v2", "acceptance": {"accepted": state["accepted"]}}]},
                   }.get(self.path, {"path": self.path})
            body = json.dumps(out).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        do_GET = do_POST = answer

    def promote(uri, target, name, reason):
        state["calls"].append(("promote", target, name))
        state["next"] = "v2"

    def rollback(uri, reason):
        state["calls"].append(("rollback", reason))
        state["next"] = "v1"

    monkeypatch.setattr(model_registry, "promote_model", promote)
    monkeypatch.setattr(model_registry, "rollback_model", rollback)
    monkeypatch.setattr(demo.importlib.util, "find_spec", lambda name: object())
    api = ThreadingHTTPServer(("127.0.0.1", 0), Api)
    page = demo.make_server(f"http://127.0.0.1:{api.server_port}", "http://127.0.0.1:1", 0)
    for s in (api, page):
        threading.Thread(target=s.serve_forever, daemon=True).start()

    def call(path, body=None, headers=None):
        req = urllib.request.Request(f"http://127.0.0.1:{page.server_port}{path}",
                                     json.dumps(body).encode() if body is not None else None, headers or {})
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                return r.status, r.read()
        except urllib.error.HTTPError as e:
            return e.code, e.read()

    yield call, state
    for s in (api, page):
        s.shutdown()
        s.server_close()


OK = {"X-VoiceGuard": "1"}


def changed(state):
    return [c for c in state["calls"] if isinstance(c, tuple)]


def test_page_and_samples_are_served(env):
    call, _ = env
    assert b"VoiceGuard" in call("/")[1]
    samples = json.loads(call("/samples/samples.json")[1])
    clips = samples["singles"] + [c for p in samples["pairs"] for c in p["clip"]]
    assert clips and all(c["source"] for c in clips)
    assert all(call("/samples/" + c["file"])[1][:4] == b"RIFF" for c in clips)
    assert all([c["ai"] for c in p["clip"]].count(True) == 1 for p in samples["pairs"])


@pytest.mark.parametrize("path", ["/server.py", "/static/../server.py", "/..%2f..%2fapi/README.md", "/metrics", "/v1/admin/reload"])
def test_other_files_and_api_paths_are_closed(env, path):
    call, state = env
    assert call(path)[0] == 404
    assert call(path, {})[0] == 404
    assert path not in state["calls"]


def test_predict_goes_to_the_api_with_its_query(env):
    call, state = env
    assert call("/v1/predict?model=all", {})[0] == 200
    assert "/v1/predict?model=all" in state["calls"]


def test_publish_and_roll_back(env):
    call, state = env
    assert call("/model", {"action": "publish", "approved_by": " Ada "}, OK)[0] == 200
    assert state["live"] == "v2" and ("promote", "candidate", "Ada") in state["calls"]
    assert call("/model", {"action": "back", "approved_by": "Ada"}, OK)[0] == 200
    assert state["live"] == "v1" and "Ada" in changed(state)[-1][1]


@pytest.mark.parametrize("body, headers, code", [
    ({"action": "publish", "approved_by": "  "}, OK, 400),
    ({"action": "delete", "approved_by": "Ada"}, OK, 400),
    ({"action": "publish", "approved_by": "Ada"}, {}, 403),
])
def test_live_model_needs_a_name_and_the_page_header(env, body, headers, code):
    call, state = env
    assert call("/model", body, headers)[0] == code
    assert not changed(state)


def test_version_that_failed_the_rules_is_not_published(env):
    call, state = env
    state["accepted"] = False
    assert call("/model", {"action": "publish", "approved_by": "Ada"}, OK)[0] == 409
    assert not changed(state)


def test_live_model_cannot_change_without_the_registry(env):
    call, state = env
    state["source"] = "local"
    assert json.loads(call("/features")[1])["can_manage"] is False
    assert call("/model", {"action": "publish", "approved_by": "Ada"}, OK)[0] == 403
    assert not changed(state)


def test_an_unchanged_api_is_reported(env, monkeypatch):
    call, _ = env
    monkeypatch.setattr(model_registry, "promote_model", lambda *a: None)
    assert call("/model", {"action": "publish", "approved_by": "Ada"}, OK)[0] == 502
