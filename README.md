# VoiceGuard

Detecting AI-generated speech with an end-to-end MLOps pipeline — **YZV 448E (Fall 2026)**, Team **Spoof Busters**.

VoiceGuard predicts whether a short English speech recording (0.1–30 s) is real or AI-generated.
The project focuses on the operational ML lifecycle: DVC-versioned data, tracked training and MLflow Model Registry,
containerized and horizontally scalable serving (FastAPI + Gradio behind Nginx), label-free drift monitoring
(Prometheus + Alertmanager + Grafana), and guarded updates (check-set review, retraining, R1–R4 acceptance gates,
human approval, and rollback). **No raw user audio is ever stored.**

![VoiceGuard Architecture](docs/architecture_final.png)

---

## Prerequisites

- **Docker & Docker Compose v2** (Docker Desktop recommended with at least 8 GB RAM allocated)
- **Python 3.10 – 3.12** *(only needed if running unit tests, DVC, MLflow CLI, or local non-Docker dev)*
- **ffmpeg** *(only needed if running the API outside Docker for MP3/WebM uploads; already baked into the Docker image)*

---

## 1. Quick Start: Run the Full Stack with Docker Compose

Pre-trained classifier heads (`models/v1`, `v2`, `v3`) are included in the repository and the `facebook/wav2vec2-base`
encoder is baked into the API image during `docker compose build`. **You can run the full serving, registry, and
monitoring stack immediately after cloning without downloading any external datasets.**

### Step 1 — Clone and create `.env`
```bash
git clone <repository-url>
cd <repository-folder>
```

Linux / macOS:
```bash
cp .env.example .env
```

Windows (PowerShell):
```powershell
Copy-Item .env.example .env
```

### Step 2 — Build and start all services
```bash
docker compose up --build
```
*(First build downloads CPU PyTorch and caches `wav2vec2-base` into the `voiceguard-api` image; subsequent starts are fast and work offline.)*

### Step 3 — Open the services
| Service | URL | Purpose |
|---|---|---|
| **Gradio Web Demo** | http://localhost:8000 | Upload or record audio, test `v1` / `v2` / `v3`, or compare all three |
| **Demo page** | http://localhost:8080 | Guessing game, ready clips, version comparison, live model change; start it with `python services/demo/server.py` (see `services/demo/README.md`) |
| **Swagger API Docs** | http://localhost:8000/docs | Interactive REST API (`POST /v1/predict`, `GET /v1/models`, `GET /healthz`) |
| **Grafana Dashboard** | http://localhost:3000/d/voiceguard | Live traffic, latency, drift signals, reviews, approvals (no login needed to view; admin: `admin`/`admin`) |
| **Prometheus** | http://localhost:9090 | Scrapes all `api` replicas + `exporter:9105` + `alertmanager:9093` |
| **Alertmanager** | http://localhost:9093 | Active alerts and silences |
| **MLflow UI** | http://localhost:5000 | Experiment tracking & Model Registry (`voiceguard-detector`) |
| **MinIO Console** | http://localhost:9001 | S3 object store (`minioadmin` / `minioadmin123`; buckets `voiceguard-dvc` and `mlflow-artifacts` are auto-created) |

### Step 4 — Verify the API
```bash
curl http://localhost:8000/healthz
curl http://localhost:8000/v1/models
# Predict on any local WAV/FLAC/MP3/OGG/WebM file (<= 30 s):
curl -F "file=@path/to/clip.wav" "http://localhost:8000/v1/predict"
# Compare all loaded model versions at once:
curl -F "file=@path/to/clip.wav" "http://localhost:8000/v1/predict?model=all"
```

---

## 2. Horizontal Scaling & Load Testing

Nginx (`:8000`) load-balances across any number of stateless `api` replicas, and Prometheus automatically discovers all replicas via Docker DNS (`dns_sd_configs`):

```bash
docker compose up --build --scale api=2
docker compose up --build --scale api=4
```

Run the load-test benchmark script (from your Python environment with `httpx` and `soundfile` installed):
```bash
python services/api/scripts/load_test.py --url http://localhost:8000 -n 50 -c 1 --replicas 1
python services/api/scripts/load_test.py --url http://localhost:8000 -n 80 -c 4 --replicas 2
python services/api/scripts/load_test.py --url http://localhost:8000 -n 80 -c 4 --replicas 4
```

Measured on Docker Desktop (CPU, 4 s audio clips, `TORCH_THREADS=2`, Nginx load balancer; raw JSON in [`results/docker_benchmark_summary.json`](results/docker_benchmark_summary.json)):

| Replicas | Requests | Concurrency | End-to-End Median (ms) | End-to-End p95 (ms) | Model Median (ms) | Throughput (req/s) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 50 | 1 | 396.2 | 469.9 | 372.2 | 2.47 |
| 1 | 80 | 4 | 1552.7 | 1755.2 | 356.6 | 2.56 |
| 2 | 80 | 4 | 923.1 | 1641.8 | 431.8 | 4.01 |
| 4 | 80 | 4 | 783.3 | 1713.2 | 591.2 | 4.19 |

---

## 3. MLflow Model Registry: Register, Promote, Rollback & Hot-Reload

By default (`MODEL_SOURCE=local` in `.env`), the API loads models directly from `./models/`.
To serve `@champion` and `@candidate` from the **MLflow Model Registry** (backed by MinIO S3):

### Step 1 — Start MinIO and MLflow
```bash
docker compose up -d minio mlflow
```
*(The MLflow container entrypoint automatically waits for MinIO and creates the `voiceguard-dvc` and `mlflow-artifacts` buckets.)*

### Step 2 — Register models in MLflow
From your Python virtual environment (with `pip install -e . mlflow boto3`):

Linux / macOS:
```bash
export MLFLOW_TRACKING_URI=http://localhost:5000
export MLFLOW_S3_ENDPOINT_URL=http://localhost:9000
export AWS_ACCESS_KEY_ID=minioadmin
export AWS_SECRET_ACCESS_KEY=minioadmin123
python -m voiceguard.register_models
python -m voiceguard.model_registry status
```

Windows (PowerShell):
```powershell
$env:MLFLOW_TRACKING_URI="http://localhost:5000"
$env:MLFLOW_S3_ENDPOINT_URL="http://localhost:9000"
$env:AWS_ACCESS_KEY_ID="minioadmin"
$env:AWS_SECRET_ACCESS_KEY="minioadmin123"
python -m voiceguard.register_models
python -m voiceguard.model_registry status
```

### Step 3 — Switch API to `MODEL_SOURCE=mlflow`
Set `MODEL_SOURCE=mlflow` in `.env`, then recreate the API service:
```bash
docker compose up -d api
```

### Step 4 — Promote, Rollback, and Hot-Reload
```bash
# Human-approved promotion to @champion (automatically preserves old @champion as @previous)
python -m voiceguard.model_registry promote --target candidate --approved-by <name> --reason "R1-R4 passed"

# Hot-reload the running API without restarting containers
curl -X POST http://localhost:8000/v1/admin/reload

# One-command rollback to @previous
python -m voiceguard.model_registry rollback --reason "live FPR regression"
curl -X POST http://localhost:8000/v1/admin/reload
```

> **Optional Test-in-Production (TiP) & Uncertain Band:** In `.env`, you can also enable near-zero-cost shadow scoring
> (`SHADOW_MODEL=v2`), canary routing (`CANARY_MODEL=v2`, `CANARY_TRAFFIC_PCT=10`), or a borderline uncertain band
> (`UNCERTAIN_MARGIN=0.5`), then apply with `docker compose up -d api`.

---

## 4. Data Versioning (DVC + MinIO S3) & Reproducible Data Pipeline

Large datasets and derived embeddings (`166,535` clips across ASVspoof 2019 LA, In-the-Wild, Speech Accent Archive,
LibriSpeech, and Piper/Kokoro TTS) are never committed to Git due to size and dataset licenses. They are tracked via
DVC (`data/*.dvc`, `dvc.yaml`, `dvc.lock`) against the local MinIO S3 remote configured in `.dvc/config`
(`s3://voiceguard-dvc` at `http://localhost:9000`).

### Step 1 — Install DVC with S3 support
```bash
pip install dvc dvc-s3
```

### Step 2 — Configure local MinIO credentials (stored in gitignored `.dvc/config.local`)
```bash
dvc remote modify --local minio access_key_id minioadmin
dvc remote modify --local minio secret_access_key minioadmin123
```

### Step 3 — Pull / Push or Reproduce the Validation Pipeline
Make sure MinIO is running (`docker compose up -d minio mlflow` — creates the `voiceguard-dvc` bucket automatically):

```bash
# If your MinIO remote already contains the DVC cache:
dvc pull

# To push local Kaggle outputs (data/voiceguard_audio_k1, data/voiceguard_embeddings_k2) to MinIO:
dvc push

# Reproduce manifest generation & data validation (schema, speaker-disjoint splits, shortcut AUC):
dvc repro
```

> **Where do `voiceguard_audio_k1` and `voiceguard_embeddings_k2` come from?**  
> They are produced by the Kaggle jobs in `experiments/interim/` (`k1_tts.py`, `k2_embed.py`). See [`data/README.md`](data/README.md)
> for exact dataset sources, licenses, and DVC-to-MLflow hash traceability (`voiceguard.data_version`).

---

## 5. Monitoring, Drift Detection & Guarded Retraining Loop

The `api`, `exporter`, `prometheus`, `alertmanager`, and `grafana` services work out of the box.
To also activate the **drift window job**, **check-set review**, and **retraining loop**, build the drift reference and
review check set once from the K2 embedding cache (`data/voiceguard_embeddings_k2`):

```bash
# 1. Build drift reference & review check set (once, requires K2 embeddings)
python -m voiceguard.monitoring.reference --k2 data/voiceguard_embeddings_k2 \
    --k4-report results/interim/k4/k4_report.json --out data/drift_reference
python -m voiceguard.monitoring.checkset --k2 data/voiceguard_embeddings_k2 \
    --reference data/drift_reference --out data/review_checkset

# 2. Restart drift & exporter so they mount the reference
docker compose restart drift exporter

# 3. Run an on-demand check-set review
docker compose run --rm review --trigger manual --note "initial check"

# 4. Guarded retraining lifecycle (human-in-the-loop)
python -m voiceguard.monitoring.retrain --k2 data/voiceguard_embeddings_k2 --tools piper,kokoro --model-id v4
python -m voiceguard.monitoring.acceptance --k2 data/voiceguard_embeddings_k2 --candidate v4 --champion v1
python -m voiceguard.monitoring.drift_calibrate --k2 data/voiceguard_embeddings_k2 --reference data/drift_reference --model v4
docker compose run --rm review --model v4 --trigger candidate
docker compose run --rm promote --model v4 --approved-by <name> --reason "R1-R4 passed"
# Then set DEFAULT_MODEL=v4 in .env and run:
docker compose up -d
```

See [`monitoring/README.md`](monitoring/README.md) for all 8 Prometheus alert rules (`promtool`-tested), retention pruning, and rollback commands.

---

## 6. Local Development & Running Tests (Without Docker)

### Run the full test suite (matches GitHub Actions CI)
Linux / macOS:
```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pip install scikit-learn==1.6.1 joblib "fastapi>=0.110" httpx "python-multipart>=0.0.9" "gradio>=4.40"
VOICEGUARD_NO_AUTOLOAD=1 pytest -v tests/ services/api/tests/
```

Windows (PowerShell):
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
pip install scikit-learn==1.6.1 joblib "fastapi>=0.110" httpx "python-multipart>=0.0.9" "gradio>=4.40"
$env:VOICEGUARD_NO_AUTOLOAD="1"
pytest -v tests/ services/api/tests/
```

### Run the API locally without Docker
```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r services/api/requirements.txt
pip install -e .
uvicorn app.main:app --app-dir services/api --port 8000
```
Open http://localhost:8000 (Gradio demo) or http://localhost:8000/docs (Swagger API). The first run downloads `facebook/wav2vec2-base` (~360 MB) from Hugging Face.

---

## 7. Documentation & Repository Layout

### Key Documentation
| Document | Description |
|---|---|
| [`docs/SYSTEM_ARCHITECTURE.md`](docs/SYSTEM_ARCHITECTURE.md) | End-to-end architecture, Mermaid diagrams, traceability, promote/rollback flow, CI/CD |
| [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md) | Responsible AI Model Card (`v1`, `v2`, `v3`): intended use, slice metrics, fairness (RQ4), privacy, limitations |
| [`docs/architecture.md`](docs/architecture.md) | Component interfaces and design decisions |
| [`services/api/README.md`](services/api/README.md) | REST API contract, Gradio demo, env variables, scaling & load testing |
| [`monitoring/README.md`](monitoring/README.md) | Prediction log, drift job, Prometheus, Alertmanager, Grafana, review, retrain & R1–R4 acceptance |
| [`models/README.md`](models/README.md) | Model versions (`v1`, `v2`, `v3`, ablations), thresholds, and evaluation results |
| [`data/README.md`](data/README.md) | Datasets, licenses, DVC + MinIO S3 remote, and data-to-model traceability |
| [`results/interim/README.md`](results/interim/README.md) | Experimental results (E1–E4b) |

### Repository Structure
```
src/voiceguard/      shared package: preprocess (pp-1.0), metrics, splits, drift, data_pipeline,
                     data_version (DVC hashes), register_models, model_registry, monitoring/*
services/api/        FastAPI prediction service, Gradio /ui, Dockerfile, load_test.py, API tests
infra/               Docker infrastructure: Nginx load balancer (nginx/), MLflow server (mlflow/)
monitoring/          Drift Dockerfile, Prometheus config & alert rules, Alertmanager, Grafana dashboard
.github/workflows/   GitHub Actions CI (core + API pytest, docker compose config, Docker builds)
models/              Trained classifier heads (v1, v2, v3, ablations) + config.json w/ data_version
tests/               Core unit tests (metrics, drift, prediction log, retention, review, retrain, registry)
experiments/         Kaggle jobs: feasibility/ and interim/
results/             Experiment outputs, data_validation_report.json, docker_benchmark_summary.json
data/                DVC pointers (.dvc) to MinIO S3 remote; see data/README.md
docs/                System architecture, Model Card, component interfaces, architecture diagram
```

---

## Team
| Member | Main responsibility |
|---|---|
| Ayah A M Hussein | Prediction API, multi-version serving, Gradio web demo, latency tests |
| Sude Dilay Tunc | TTS data, embeddings, AASIST baseline, all experiments, models v1–v3, MLflow tracking |
| Oguzhan Celik | DVC and MinIO, MLflow registry with promote/rollback, Nginx scaling, shadow/canary, CI/CD, model card |
| Furkan Şahin | Prediction log, drift monitoring, Prometheus/Grafana, review, retraining, acceptance rules |

See [`CONTRIBUTING.md`](CONTRIBUTING.md) before pushing.
