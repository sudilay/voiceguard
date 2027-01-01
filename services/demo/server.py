"""VoiceGuard demo page: http://localhost:8080

A thin page server in front of the VoiceGuard API. It holds no model code: every decision comes from
POST /v1/predict, so demo requests are written to the prediction log like any other request.

    python services/demo/server.py [--api http://127.0.0.1:8000] [--mlflow http://127.0.0.1:5000] [--port 8080]

The live model can be changed from the page only if the API loads its models from MLflow (MODEL_SOURCE=mlflow)
and mlflow is installed here.
"""
from __future__ import annotations

import argparse
import http.client
import importlib.util
import json
import mimetypes
import os
import platform
import subprocess
import tempfile
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

HERE = Path(__file__).resolve().parent
SAMPLES = HERE / "samples"
VOICES = ["Samantha", "Daniel", "Moira"]  # macOS text-to-speech
API_PATHS = ("/healthz", "/v1/models", "/v1/predict")
MAX_BODY = 21 * 1024 * 1024  # the API accepts 20 MB of audio
LOCK = threading.Lock()


def _get(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=20) as r:
        return json.load(r)


def uses_registry(api: str) -> bool:
    """True if the API serves the models of the MLflow registry (not models/, also after a fallback)."""
    try:
        return str(_get(api + "/healthz").get("model_source", "")).startswith("mlflow")
    except (OSError, ValueError):
        return False


def change_live_model(api: str, mlflow_uri: str, action: str, approved_by: str) -> tuple[int, dict]:
    """Publish the candidate or roll back, then reload the API. Needs a name and, to publish, passed rules."""
    from voiceguard import model_registry

    name = approved_by.strip()[:60]
    if not name:
        return 400, {"detail": "A person must approve. Write a name."}
    if action not in ("publish", "back"):
        return 400, {"detail": "Unknown action."}
    with LOCK:
        if not uses_registry(api):
            return 409, {"detail": "The API does not use the model registry (MODEL_SOURCE=mlflow)."}
        before = _get(api + "/v1/models")
        if action == "publish":
            candidate = next((m for m in before["models"] if m["model_id"] == "v2"), {})
            if not (candidate.get("acceptance") or {}).get("accepted"):
                return 409, {"detail": "This version did not pass the four rules."}
            model_registry.promote_model(mlflow_uri, "candidate", name, "Published from the demo page")
        else:
            model_registry.rollback_model(mlflow_uri, reason=f"Rolled back from the demo page by {name}")
        req = urllib.request.Request(api + "/v1/admin/reload", b"", {"X-Admin-Token": os.getenv("ADMIN_TOKEN", "")})
        urllib.request.urlopen(req, timeout=60).read()
        if _get(api + "/healthz")["default_model"] == before["default"]:
            return 502, {"detail": "MLflow was updated, but the API still serves the old model."}
    return 200, {"ok": True}


def speak(text: str, voice: str) -> bytes:
    """Read a sentence with a macOS voice and return it as WAV."""
    text = text.strip()[:200]
    if not text or voice not in VOICES or platform.system() != "Darwin":
        raise ValueError("cannot read this sentence")
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "voice.wav"
        subprocess.run(["say", "-v", voice, "-o", str(out), "--data-format=LEI16@22050"],
                       input=text.encode(), check=True, timeout=30)
        return out.read_bytes()


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    api = "http://127.0.0.1:8000"
    mlflow = "http://127.0.0.1:5000"

    def log_message(self, *_):
        pass

    def reply(self, code: int, body, content_type: str = "application/json") -> None:
        if isinstance(body, dict):
            body = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def can_manage(self) -> bool:
        return importlib.util.find_spec("mlflow") is not None and uses_registry(self.api)

    def proxy(self, method: str, body: bytes | None = None) -> None:
        if urlsplit(self.path).path not in API_PATHS:
            return self.reply(404, {"detail": "not found"})
        url = urlsplit(self.api)
        connection = http.client.HTTPSConnection if url.scheme == "https" else http.client.HTTPConnection
        try:
            c = connection(url.hostname, url.port, timeout=60)
            c.request(method, self.path, body, {"Content-Type": self.headers.get("Content-Type", "")} if body else {})
            r = c.getresponse()
            self.reply(r.status, r.read(), r.getheader("Content-Type", "application/json"))
        except OSError:
            self.reply(502, {"detail": "The VoiceGuard API is not running."})

    def do_GET(self):
        path = unquote(urlsplit(self.path).path)
        if path == "/features":
            return self.reply(200, {"voices": VOICES if platform.system() == "Darwin" else [],
                                    "can_manage": self.can_manage(), "samples": (SAMPLES / "samples.json").is_file(),
                                    "api": self.api, "mlflow": self.mlflow})
        if path in API_PATHS:
            return self.proxy("GET")
        f = (HERE / ("static/index.html" if path == "/" else path.lstrip("/"))).resolve()
        if f.is_file() and f.parent in (HERE / "static", SAMPLES):
            return self.reply(200, f.read_bytes(), mimetypes.guess_type(f.name)[0] or "application/octet-stream")
        self.reply(404, {"detail": "not found"})

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        if n > MAX_BODY:
            self.close_connection = True
            return self.reply(413, {"detail": "file too large"})
        body = self.rfile.read(n)
        if self.path == "/model":
            # The custom header stops other websites from calling this address through the user's browser.
            if self.headers.get("X-VoiceGuard") != "1" or not self.can_manage():
                return self.reply(403, {"detail": "not allowed"})
            try:
                q = json.loads(body)
                return self.reply(*change_live_model(self.api, self.mlflow, q.get("action"), str(q.get("approved_by", ""))))
            except Exception as e:  # MLflow raises its own types; the page shows a short message
                print(f"live model not changed: {type(e).__name__}: {e}", flush=True)
                return self.reply(502, {"detail": "The live model could not be changed. Check MLflow."})
        if self.path == "/speak":
            try:
                q = json.loads(body)
                return self.reply(200, speak(str(q["sentence"]), q["clip"]), "audio/wav")
            except (ValueError, KeyError, TypeError, OSError, subprocess.SubprocessError):
                return self.reply(400, {"detail": "This sentence could not be read."})
        return self.proxy("POST", body)


def make_server(api: str, mlflow: str, port: int) -> ThreadingHTTPServer:
    handler = type("DemoHandler", (Handler,), {"api": api.rstrip("/"), "mlflow": mlflow.rstrip("/")})
    return ThreadingHTTPServer(("127.0.0.1", port), handler)


def main() -> None:
    p = argparse.ArgumentParser(description="VoiceGuard demo page")
    # 127.0.0.1, not localhost: Windows tries IPv6 first, which delays every request
    p.add_argument("--api", default="http://127.0.0.1:8000")
    p.add_argument("--mlflow", default="http://127.0.0.1:5000")
    p.add_argument("--port", type=int, default=8080)
    a = p.parse_args()
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    server = make_server(a.api, a.mlflow, a.port)
    print(f"Demo page: http://localhost:{a.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
