# VoiceGuard

Detecting AI-generated speech with an end-to-end MLOps pipeline — YZV 448E (Fall 2026), team **Spoof Busters**.

VoiceGuard predicts whether a short English recording is real or AI-generated. The focus is the
operational side: versioned data, tracked training and model registry, containerized and horizontally
scalable serving, label-free monitoring, and guarded updates (review, re-calibration, human approval,
and rollback). No raw user audio is ever stored.

![VoiceGuard Architecture](reports/figures/architecture_final.png)

## Start here
| Document | What it is |
|---|---|
| [`docs/SYSTEM_ARCHITECTURE.md`](docs/SYSTEM_ARCHITECTURE.md) | **Full deployed system architecture**, Mermaid diagrams, traceability, promote/rollback flow, CI/CD |
| [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md) | **Model Card** (`v1`, `v2`, `v3`): intended use, slice metrics, fairness (RQ4), privacy, and limitations |
| [`docs/FINAL_REPORT_NOTES.md`](docs/FINAL_REPORT_NOTES.md) | Final report & Q&A notes (no-compression rationale, TiP/uncertain UX decisions, Furkan monitoring handoff) |
| [`docs/architecture.md`](docs/architecture.md) | Component interfaces and design decisions |
| [`services/api/README.md`](services/api/README.md) | Prediction API, Gradio web demo, Docker scaling, MLflow registry loading & load tests |
| [`monitoring/README.md`](monitoring/README.md) | **Monitoring & retraining loop**: prediction log, drift job, Prometheus, Alertmanager, Grafana, review, retrain, R1–R4 acceptance & promote |
| [`models/README.md`](models/README.md) | All model versions (`v1`, `v2`, `v3`, ablations) with DVC `data_version`, thresholds and results |
| [`data/README.md`](data/README.md) | Datasets, DVC + MinIO S3 remote, and data-to-model traceability |
| [`results/interim/README.md`](results/interim/README.md) | Interim experimental results (E1–E4b) |
| [`reports/`](reports) | Progress report, figure scripts, and final architecture diagram (`architecture_final.pdf`) |
| [`docs/proposal/proposal_submitted.pdf`](docs/proposal/proposal_submitted.pdf) | Submitted project proposal |

## Repository layout
```
src/voiceguard/      shared code: preprocess (pp-1.0), metrics, splits, drift, data_pipeline,
                     data_version (DVC hashes), register_models, model_registry (promote/rollback)
services/api/        prediction service (FastAPI, Gradio /ui, Dockerfile, load_test.py, API tests)
infra/               Docker infrastructure: Nginx load balancer (nginx/), MLflow server (mlflow/)
.github/workflows/   GitHub Actions CI (core + API tests, Compose validation, Docker builds)
models/              trained classifier heads (v1, v2, v3, ablations) + config.json w/ data_version
tests/               core unit tests (metrics, drift, prediction log, data_version, model_registry)
experiments/         Kaggle jobs: feasibility/ and interim/
results/             experiment outputs and data_validation_report.json
monitoring/          monitoring & drift loop (Furkan)
data/                DVC pointers (.dvc) to MinIO S3 remote; see data/README.md
docs/                system architecture, interfaces, proposal, briefs
reports/             reports and figure generation scripts
```

## Quick start (local tests)
```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest tests/ services/api/tests/
```

## Run the full stack with Docker Compose
The stack starts **Nginx** (`:8000`, load balancer), **FastAPI + Gradio UI** (`api`, scalable replicas + `/metrics`),
**Drift job** (`drift`) & **Metric exporter** (`:9105/metrics`), **Prometheus** (`:9090`), **Alertmanager** (`:9093`),
**Grafana** (`:3000/d/voiceguard`), **MLflow** (`:5000`, tracking & Model Registry), and **MinIO** (`:9000` S3 / `:9001` console):

```bash
# Single API replica (loads local models/ by default; set DEFAULT_MODEL in .env)
docker compose up --build

# Horizontal scaling (2 or 4 API replicas load-balanced by Nginx on :8000;
# Prometheus discovers all replicas automatically via dns_sd_configs)
docker compose up --build --scale api=2
docker compose up --build --scale api=4

# Load @champion / @candidate directly from MLflow Model Registry (with automatic local fallback)
MODEL_SOURCE=mlflow docker compose up --build
```

Open http://localhost:8000 (Gradio web demo), http://localhost:8000/docs (Swagger API),
http://localhost:3000/d/voiceguard (Grafana dashboard), http://localhost:9090 (Prometheus),
http://localhost:9093 (Alertmanager), http://localhost:5000 (MLflow UI), or http://localhost:9001 (MinIO console).

> **Note on promotion modes:** In the default integrated monitoring stack (`MODEL_SOURCE=local`), approvals are
> recorded in the prediction log via `docker compose run --rm promote ...` and activated via `DEFAULT_MODEL` in `.env`
> (see [`monitoring/README.md`](monitoring/README.md)). When using `MODEL_SOURCE=mlflow`, aliases (`@champion`,
> `@candidate`, `@previous`) are managed via `voiceguard.model_registry` below.

## Model Registry: Register, Promote & Rollback
```bash
# Register models (with DVC data_version tags) in MLflow
python -m voiceguard.register_models

# Inspect versions and aliases (@champion, @candidate, @previous, @ablation)
python -m voiceguard.model_registry status

# Human-approved promotion to @champion (automatically preserves old @champion as @previous)
python -m voiceguard.model_registry promote --target candidate --approved-by <name> --reason "R1-R4 passed"

# One-command rollback to @previous
python -m voiceguard.model_registry rollback --reason "live FPR regression"

# Hot-reload the running API without restarting containers
curl -X POST http://localhost:8000/v1/admin/reload
```

## Load Testing & Container Benchmarks
```bash
python services/api/scripts/load_test.py --url http://localhost:8000 -n 50 -c 1 --replicas 1 --out results/load_test_r1_c1.json
python services/api/scripts/load_test.py --url http://localhost:8000 -n 80 -c 4 --replicas 2 --out results/load_test_r2_c4.json
python services/api/scripts/load_test.py --url http://localhost:8000 -n 80 -c 4 --replicas 4 --out results/load_test_r4_c4.json
```

Measured on Docker Desktop (CPU, 4 s audio clips, `TORCH_THREADS=2`, `MODEL_SOURCE=mlflow`, Nginx load balancer; raw outputs in [`results/docker_benchmark_summary.json`](results/docker_benchmark_summary.json)):

- **Docker image sizes:** `voiceguard-api` **4.76 GB** (includes CPU PyTorch + baked `wav2vec2-base` weights), `voiceguard-mlflow` **1.37 GB**, `minio` **236 MB**, `nginx:1.27-alpine` **73.6 MB**.

| Replicas | Requests | Concurrency | End-to-End Median (ms) | End-to-End p95 (ms) | Model Median (ms) | Throughput (req/s) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 50 | 1 | 396.2 | 469.9 | 372.2 | 2.47 |
| 1 | 80 | 4 | 1552.7 | 1755.2 | 356.6 | 2.56 |
| 2 | 80 | 4 | 923.1 | 1641.8 | 431.8 | 4.01 |
| 4 | 80 | 4 | 783.3 | 1713.2 | 591.2 | 4.19 |

## CI/CD
GitHub Actions ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)) runs on every push and pull request to `main`:
1. Core + API `pytest` suites (`tests/` and `services/api/tests/`)
2. `docker compose config --quiet` validation
3. Docker Buildx build checks for `infra/mlflow/Dockerfile` and `services/api/Dockerfile`

## Team
| Member | Main responsibility |
|---|---|
| Ayah A M Hussein | Data pipeline (ingestion, validation, splits, DVC, privacy) |
| Sude Dilay Tunc | Modeling & evaluation (baselines, training, MLflow tracking, fairness) |
| Oguzhan Celik | Serving & infrastructure (API, Docker, Gradio demo, Nginx scaling, registry promote/rollback, CI/CD) |
| Furkan Şahin | Monitoring & retraining loop (prediction log, drift signals, alerts, retraining, acceptance rules) |

See [`CONTRIBUTING.md`](CONTRIBUTING.md) before pushing.
