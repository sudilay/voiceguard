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

The served model is `DEFAULT_MODEL` in `.env` (copy `.env.example`): `api`, `drift`, `exporter` and `review`
all read it. Change it there, not on the command line, so that every later `docker compose` command uses the
same model, then run `docker compose up -d`.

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
| exporter `:9105/metrics` | `src/voiceguard/monitoring/exporter.py` | the prediction log, the drift job and the reviews: predictions per model and decision, recent fake share, the newest window's signals and thresholds, windows, alarms, requests waiting for the next window; reviews by decision and, for the newest review, EER, share caught and false alarms per tool, which TTS tools are a gap, and whether it asks for a retraining |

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

The dashboard has four parts: the prediction API (status, requests, latency), the predictions of the
served model (log counts, fake share), drift for one window size (monitored model and reference,
windows, requests waiting, which signals are over their threshold, alarms, and each signal with its
threshold over time), and the newest review (decision, what started it, EER, gap, share caught and false
alarms per tool). A review without a gap is shown in a neutral color, not green: no gap on the check set
does not show that the model is good. Prometheus, Grafana and the exporter listen on this machine only
(127.0.0.1).

## Review

A drift alarm says that traffic has changed, not that the model got worse, and the true labels of the
traffic are unknown: a realistic fake cannot be told from real speech by ear, which is why the detector
exists. So a review does not label traffic. It checks the served model on a labeled check set that we
make ourselves:

1. Fakes from the TTS tools the team knows of (our own batches, like the Piper and Kokoro audio of the
   interim experiments) and real recordings. Their labels are known because we made or chose them.
2. The served model scores the check set. For each tool, and for the old-type fakes (ASVspoof 2019),
   the review reports the EER, which does not depend on the threshold, and at the model's current
   threshold the share of fakes caught and the share of the real recordings flagged (false alarms).
3. If the EER on a tool is at least 10 points worse than on the old-type fakes, there is a gap: the
   model cannot tell that tool's fakes from real speech, and a retraining may start (on batches from
   other splits; the new model's threshold is chosen when it is trained, and it is served only after the
   acceptance rules R1–R4 and a human approval). Otherwise the review is closed. The shares at the
   current threshold are reported for information and decide nothing. Whether to renew the drift
   reference is a human decision.

Each checked tool needs at least 100 fakes and 100 real recordings; with fewer the review refuses to run,
because the EER of a small batch varies too much for the 10-point rule.

A review starts in two cases:

- **A drift alarm:** the traffic has changed. The team looks for TTS tools that are new since the last
  review, adds fakes from them to the check set, and checks the model.
- **A new TTS tool becomes known**, with or without an alarm: its fakes are added to the check set and
  the model is checked. Small attacks (about 5% of the traffic in the interim drift experiment) raise no
  drift alarm, so following new tools is what finds them.

The result depends only on the model, the check set and the list of known tools: a review rerun while
none of them has changed gives the same result, so reviews do not run on a timer.

Recordings from the traffic are used only when their label is confirmed outside the audio (for example a
fraud case proven later); user feedback is not a verified label. Limit: an attack from a TTS tool we do
not have is not in the check set, so the drift alarm still says that something changed, but the gap
cannot be confirmed.

The check set (`src/voiceguard/monitoring/checkset.py`) comes from the validation splits, which no model
is trained on and no threshold is chosen on:

| Tool | Fakes | Real recordings it is compared with |
|---|---|---|
| `asvspoof2019` (old-type fakes) | ASVspoof 2019 LA `asv_val`, attacks A01–A06 | `asv_val` real |
| `piper`, `kokoro` (our own batches) | `lib_val` fakes | `lib_val` real LibriSpeech (the same sentences) |

Recordings that are also in the drift reference are left out. The TTS voices of `lib_val` were used in
training (v2); voices no model has seen are only in `lib_test`, which no decision may use.

The acceptance rules of a retrained model (R1–R3) use the same validation splits. For a new tool this is
no problem: the served model has seen neither its fakes nor acceptance data with them. The limit applies
to the review after a retraining: a model accepted on these splits tends to show no gap on them, so that
review is not an independent check.

Adding a new TTS tool is not one command yet. Its fakes are made and embedded like the Piper and Kokoro
batches: generate them for the LibriSpeech sentences (`experiments/interim/k1_tts.py`), embed them into
the K2 cache (`experiments/interim/k2_embed.py`, part `other`), add the tool to `TTS_TOOLS` in
`checkset.py`, rebuild the check set and the image (`docker compose build drift`), then run the review
with `--trigger new-tool`.

The review (`src/voiceguard/monitoring/review.py`) runs as the Compose service `review`, only when asked,
and writes one row per review to the table `reviews` in the log's SQLite file; the exporter publishes the
newest one and the Grafana dashboard shows it.

```bash
python -m voiceguard.monitoring.checkset --k2 data/voiceguard_embeddings_k2 \
    --reference data/drift_reference --out data/review_checkset       # once
docker compose run --rm review --trigger drift-alarm --note "alarm on stats_psi, window 12"
docker compose run --rm review --tools piper --trigger new-tool --note "piper added to the check set"
docker compose run --rm review --log ""                               # only print, record nothing
```

`--tools` lists the TTS tools the team knows of (default: every tool in the check set; `--tools ""`:
none); the old-type fakes are always included. The review checks `DEFAULT_MODEL` from `.env` and warns
when most of the last 200 logged predictions come from another model. In Compose every run is recorded
in the prediction log; `--log ""` only prints the result. The service runs the code and models baked
into the `voiceguard-drift` image: rebuild it (`docker compose build drift`) after changing them. The
check set's id is computed from its contents, so the same data has the same id on every machine.

Tests: `tests/test_review.py`, `tests/test_exporter.py`.

Planned: alerts on the drift metrics.
