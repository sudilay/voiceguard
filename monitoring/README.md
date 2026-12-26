# monitoring

The prediction log is implemented in `src/voiceguard/monitoring/prediction_log.py` and enabled in
`docker-compose.yml`: every `/v1/predict` request is stored in SQLite with scores, decisions, latency,
audio statistics and one embedding, without audio. The drift signals are in `src/voiceguard/drift.py`.

## Drift job

`src/voiceguard/monitoring/drift_job.py` runs as the Compose service `drift` (image built from
`monitoring/drift/Dockerfile`, without the audio model). Every 30 s it reads the requests logged since its
last window, cuts them into consecutive windows of 200 and of 400 requests, compares each full window with a
fixed reference on five label-free signals, and writes the results to two tables in the log's SQLite file:

| Table | One row per |
|---|---|
| `drift_windows` | window: the five signals and which of them are above their alarm threshold |
| `drift_alarms` | alarm: a signal above its threshold in 2 windows in a row |

It only measures and records; it does not change models or start retraining. Only requests scored by the
served model (`DEFAULT_MODEL`) count, with the score the service logged.

The reference and the alarm thresholds are those of the interim drift experiment
(`experiments/interim/k4_drift.py`): 950 real LibriSpeech recordings (`drift_ref`) and 50 ASVspoof 2019
fakes, and thresholds calibrated for model v1. For another served model the two score-based signals are
recorded but do not raise alarms until thresholds are calibrated for it.

Build the reference once from the K2 embedding cache (`data/voiceguard_embeddings_k2`, via DVC), then start
the job:

```bash
python -m voiceguard.monitoring.reference --k2 data/voiceguard_embeddings_k2 \
    --k4-report results/interim/k4/k4_report.json --out data/drift_reference
docker compose up -d drift
docker compose logs -f drift      # one line whenever new requests, windows or alarms arrive
```

Tests: `tests/test_drift_reference.py`, `tests/test_drift_job.py`.

## Metrics

Two Prometheus endpoints:

| Endpoint | Code | What it tells |
|---|---|---|
| API `:8000/metrics` | `src/voiceguard/monitoring/api_metrics.py` | the running service: `/v1/predict` requests by model and status, latency, requests in progress, decisions per model |
| exporter `:9105/metrics` | `src/voiceguard/monitoring/exporter.py` | the prediction log and the drift job: predictions per model and decision, recent fake share, the newest window's signals and thresholds, windows, alarms, requests waiting for the next window |

The exporter (Compose service `exporter`, same image as `drift`) opens the log read-only at each scrape and
computes no signal itself; a signal that cannot raise an alarm for the served model has no threshold series.

```bash
docker compose up -d exporter
curl localhost:9105/metrics
```

Tests: `services/api/tests/test_api_metrics.py`, `tests/test_exporter.py`.

## Prometheus and Grafana

Prometheus (`monitoring/prometheus/prometheus.yml`) scrapes both endpoints every 15 s and keeps 30 days.
Grafana opens the VoiceGuard dashboard (`monitoring/grafana/dashboards/voiceguard.json`) with the
Prometheus datasource already set up; both are provisioned from `monitoring/grafana/provisioning`, so
changes go into those files, not the UI.

```bash
docker compose up -d api drift exporter prometheus grafana
# http://localhost:3000  dashboard, no login needed to view (admin: admin / GRAFANA_ADMIN_PASSWORD)
# http://localhost:9090  Prometheus (Status > Targets: api and exporter should be up)
```

The dashboard has three parts: the prediction API (status, requests, latency), the predictions of the
served model (log counts, fake share), and drift for one window size (monitored model and reference,
windows, requests waiting, which signals are over their threshold, alarms, and each signal with its
threshold over time). Prometheus, Grafana and the exporter listen on this machine only (127.0.0.1).

Planned: alerts on the drift metrics.
