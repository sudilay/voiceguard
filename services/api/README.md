# services/api – prediction service + web demo (S1)

One FastAPI app that serves **every trained model version** (`models/v1`, `v2`, `v3`, `ablations/*`)
through the API, and a Gradio web demo that shows the three main versions (v1, v2, v3; the list is
`UI_MODELS` in `app/ui.py`). All versions share one frozen `facebook/wav2vec2-base` encoder (layer 4) and
differ only in the small classifier head, so a clip is encoded once and any head scores it in ~1 ms.

| Endpoint | What |
|---|---|
| `GET /healthz` | liveness, default model, model source (`local` or `mlflow`), number of models loaded |
| `GET /v1/models` | all versions with threshold, description, training data, `data_version` (DVC hashes), acceptance result |
| `POST /v1/predict?model=v2` | multipart field `file` (wav/flac/mp3/ogg/webm, ≤ 30 s). `model` is optional (default `v1`); `model=all` scores with every version |
| `POST /v1/admin/reload` | hot-reload classifier heads (e.g. after MLflow `@champion` promotion or rollback; optional `X-Admin-Token`) |
| `GET /ui` | web demo: upload or record, pick Classic (v1), Modern (v2) or Accent-aware (v3), or Compare all three |
| `GET /docs` | Swagger UI (try the API in the browser) |

Response of `/v1/predict` (single model):
```json
{"request_id": "…", "model_id": "v1", "model_version": "v1", "score": -3.21, "p_spoof": 0.0388,
 "decision": "real", "threshold": 5.90, "threshold_low": 5.90,
 "latency_ms": 281.0, "model_latency_ms": 276.0, "duration_s": 3.0, "audio_stats": {…}}
```
- `score` = `decision_function`, **higher = fake**; `decision` = `fake` if `score ≥ threshold`, where the
  threshold is **that model's own** policy-A threshold from its `config.json` (as `models/README.md` requires).
- `p_spoof` = sigmoid(score). It is **not** a calibrated probability.
- With `UNCERTAIN_MARGIN=m`, scores in `[threshold − m, threshold)` return `uncertain` (review band). Default 0.
- Uploads are decoded from a temporary file that is deleted immediately; no audio is stored.

## Run locally (no Docker)
From the repo root, Python 3.10–3.12:
```bash
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r services/api/requirements.txt && pip install -e .
uvicorn app.main:app --app-dir services/api --port 8000
```
Open http://localhost:8000 (demo) or http://localhost:8000/docs (API).
The first start downloads wav2vec2-base from Hugging Face (~360 MB, cached afterwards).
`ffmpeg` must be installed for mp3/webm uploads (wav/flac work without it).

## Run with Docker (single or multi-replica scaling)
```bash
docker compose up --build                              # 1 API replica behind Nginx on :8000
docker compose up --build --scale api=2                # 2 API replicas load-balanced by Nginx
docker compose up --build --scale api=4                # 4 API replicas load-balanced by Nginx
MODEL_SOURCE=mlflow docker compose up --build          # load @champion/@candidate from MLflow Registry
# make v2 the default: DEFAULT_MODEL=v2 in .env (copied from .env.example), then
docker compose up -d                                   # set it back to v1 and run this again = rollback
```
The image bakes in the encoder, so the container starts without internet.

## Promotion & Rollback (MLflow Model Registry)
```bash
python -m voiceguard.model_registry status
python -m voiceguard.model_registry promote --target candidate --approved-by oguzhan --reason "passed R1-R4"
python -m voiceguard.model_registry rollback --reason "elevated FPR on live traffic"
curl -X POST http://localhost:8000/v1/admin/reload     # hot-reload promoted/rolled-back @champion
```

## Test
```bash
pytest services/api/tests                                     # stub encoder, no download
curl -F "file=@clip.wav" "localhost:8000/v1/predict?model=all"
python services/api/scripts/load_test.py -n 50 -c 1           # median / p95 latency for the report
python services/api/scripts/load_test.py -n 200 -c 4          # throughput under concurrency
```

## Env variables
| Variable | Default | |
|---|---|---|
| `MODEL_SOURCE` | `local` | `local` (scan `models/`) or `mlflow` (load `@champion`/`@candidate` from MLflow Registry, with automatic fallback to `local` unless `MLFLOW_STRICT=1`) |
| `MLFLOW_TRACKING_URI` | `http://mlflow:5000` | MLflow server URI when `MODEL_SOURCE=mlflow` |
| `MODELS_ROOT` | `<repo>/models` | folder scanned for `*/config.json` + `model.joblib` |
| `DEFAULT_MODEL` | `v1` | model used when the request has no `model` (in `mlflow` mode, `@champion` is used) |
| `ADMIN_TOKEN` | – | if set, `POST /v1/admin/reload` requires header `X-Admin-Token` |
| `UNCERTAIN_MARGIN` | `0` | width of the "uncertain" band below each threshold |
| `TORCH_THREADS` | all cores | CPU threads for the encoder |
| `VOICEGUARD_RANDOM_ENCODER` | – | `1` = random-weight encoder (offline smoke tests only; predictions are meaningless) |

## Not done yet (other work packages)
- Drift worker, `/metrics`, `POST /v1/feedback`, alerts, Grafana dashboard – M1/M2 (Furkan).
