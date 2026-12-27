# monitoring

The prediction log is implemented in `src/voiceguard/monitoring/prediction_log.py` and enabled in
`docker-compose.yml`: every `/v1/predict` request is stored in SQLite with scores, decisions, latency,
audio statistics and one embedding, without audio. The drift signals are in `src/voiceguard/drift.py`.

The embeddings are deleted after a fixed period (`docs/architecture.md`): the drift job deletes those older
than `EMBEDDING_RETENTION_DAYS` (default 30, set in `.env`) when it starts and then once an hour
(`src/voiceguard/monitoring/retention.py`); the rest of each request's row stays. It keeps an old embedding
it has not yet put in a window of every size for the served model (for example after the job was stopped),
and the newest embedding of the log, because new rows take the highest row number plus one and the job finds
new requests by that number. Embeddings of requests only another model scored (`?model=v2`) are never read by
the job and go like the others. Deleted rows leave free space in the file that new rows reuse; the file only
shrinks after a `VACUUM`. By hand, e.g. to see how many would go:

```bash
docker compose run --rm --entrypoint python drift -m voiceguard.monitoring.retention --dry-run
```

Tests: `tests/test_retention.py`.

> **Not deployed yet (2026-12-27).** The running stack still uses the drift image built from commit 242e845:
> its drift job does not delete embeddings yet and its exporter does not publish the embedding metrics. The
> same goes for e256b74 (the score-based signals of a model with its own drift thresholds compare with the
> reference's real recordings), which only matters once a model other than v1 is served. To deploy:
> `docker compose build drift`, then `docker compose up -d drift exporter`. Remove this note once it is done.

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
fakes, and thresholds calibrated for model v1. Three signals only look at embeddings and audio statistics,
so their thresholds hold for every model. The two score-based signals (`score_ks`, `pred_fake_shift`) of
another model need thresholds of their own, which `voiceguard.monitoring.drift_calibrate` writes into the
model's `config.json` (see "Retraining"); without them the two are recorded but do not raise alarms. With
its own thresholds, a model's two score-based signals compare with the reference's 950 real recordings only:
live traffic has no ASVspoof fakes, and a model that catches them calls far more of the whole reference fake
than of live real speech (v2: 5.3 % against 1.2 %), so against the whole reference `pred_fake_shift` would
alarm without any drift.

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
| exporter `:9105/metrics` | `src/voiceguard/monitoring/exporter.py` | the prediction log, the drift job and the reviews: predictions per model and decision, recent fake share, the newest window's signals and thresholds, windows, alarms and the time of the newest one, requests waiting for the next window; reviews by decision and, for the newest review, EER, share caught and false alarms per tool, which TTS tools are a gap, and whether it asks for a retraining; embeddings kept, the oldest one's time and the retention period |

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
changes go into those files, not the UI. Grafana reads the dashboard file again every 30 s, so a change
shows after a reload of the page, without restarting Grafana.

```bash
docker compose up -d api drift exporter prometheus alertmanager grafana
# http://localhost:3000/d/voiceguard  dashboard, no login needed to view (admin: admin / GRAFANA_ADMIN_PASSWORD)
# http://localhost:9090  Prometheus (Status > Targets: api, exporter and alertmanager should be up)
# http://localhost:9093  Alertmanager (alerts, silences)
```

The dashboard has six parts: the firing alerts, the prediction API (status, requests, latency), the
predictions of the served model (log counts, fake share), drift for one window size (monitored model and reference,
windows, requests waiting, which signals are over their threshold, alarms, and each signal with its
threshold over time), the newest review (decision, what started it, EER, gap, share caught and false
alarms per tool), and the served model with the newest approval (see "Retraining"). A review without a gap is shown in a neutral color, not green: no gap on the check set
does not show that the model is good. Prometheus, Alertmanager, Grafana and the exporter listen on this
machine only (127.0.0.1).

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

Recordings that are also in the drift reference are left out.

The TTS voices of `lib_val` are the voices v2 was trained on (three per tool); voices no model has seen
are only in `lib_test`, which no decision may use. The check set therefore has no fakes of a voice that a
retrained model has not seen:

- For a tool the served model has never been trained on (v1 and Piper or Kokoro), the review is an
  independent check: the model was trained on neither the tool's fakes nor any of its voices.
- After a retraining, the review only measures the voices the model was trained on. It cannot show that
  the same tool with a new voice still gets through. Sude's results (`results/interim/k5/k5_report.json`,
  test split) show how large this is: v2's EER is 5.0 (Piper) and 5.7 (Kokoro) on the voices it was
  trained on, but 25.8 and 16.4 on voices it has not seen, against 1.6 on the old-type fakes. The review
  of v2 finds no gap and `RetrainNeeded` stays silent, although a new voice of these tools would be a gap
  of roughly 15–24 points. The drift alarms still watch the traffic itself.
- The acceptance rules of a retrained model (R1–R3) use the same validation recordings, so after a
  retraining the review repeats their measurement instead of adding a new one.

The fix needs new data and is not done: fakes of voices that are neither in training nor in `lib_test`,
used only by the review. When fakes are made for a new tool, split its voices from the start: some voices
for training and the acceptance rules, the others only for the review; those never go into training.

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
docker compose run --rm review --model v4 --trigger candidate         # a retrained model, not served yet
```

`--tools` lists the TTS tools the team knows of (default: every tool in the check set; `--tools ""`:
none); the old-type fakes are always included. The review checks `DEFAULT_MODEL` from `.env` and warns
when most of the last 200 logged predictions come from another model; not with `--trigger candidate`, the
review of a retrained model that passed the acceptance rules but is not served yet. In Compose every run
is recorded in the prediction log; `--log ""` only prints the result. The service runs the code baked into
the `voiceguard-drift` image (rebuild it with `docker compose build drift` after changing the code) and the
models in `./models`, which Compose mounts read-only into `review`, `drift` and `api`, so a new model
needs no image build. The check set's id is computed from its contents, so the same data has the same id on every machine.

Tests: `tests/test_review.py`, `tests/test_exporter.py`.

## Retraining

A model is retrained only when a review found a gap, and served only after a human approved it. Every step
is a command that runs when asked; none starts the next one.

| Step | Command | What it does |
|---|---|---|
| 1. Train a candidate | `python -m voiceguard.monitoring.retrain --k2 data/voiceguard_embeddings_k2 --tools piper,kokoro --model-id v4` | v2's recipe (`experiments/interim/k5_combined.py`): ASVspoof 2019 train, the `lib_adapt` fakes of the given tools and real LibriSpeech recordings; thresholds from the calibration splits. Writes `models/v4/` in the format of `models/v2`, with the training data, voices and the cache's DVC md5 in `config.json`, and `data_version` like every model (DVC md5s and splits); never over an existing folder |
| 2. Acceptance rules | `python -m voiceguard.monitoring.acceptance --k2 data/voiceguard_embeddings_k2 --candidate v4 --champion v1` | R1–R4 against the served model on the validation splits, each model at its own policy-B threshold; the result goes into the candidate's `config.json` |
| 3. Drift thresholds | `python -m voiceguard.monitoring.drift_calibrate --k2 data/voiceguard_embeddings_k2 --reference data/drift_reference --model v4` | the alarm thresholds of the two score-based drift signals for the candidate: the interim drift experiment's calibration (20 streams without drift, its seeds, 0.99 quantile per window size) with the candidate's scores and decision threshold, but with streams of real speech only (live traffic has no ASVspoof fakes) and against the reference's real recordings. Written into its `config.json` with the reference they hold for. A calibration written before 2026-12-27 (against the whole reference) is not used: run it again |
| 4. Review the candidate | `docker compose run --rm review --model v4 --trigger candidate` | the review on the check set (see "Review"), recorded in the log |
| 5. Approve | `docker compose run --rm promote --model v4 --approved-by <name> --reason "..."` | checks that the acceptance rules passed against the served model and that the newest review of this model version used the current check set (a review with a gap needs `--despite-gap`), then records who approved it and why (table `promotions`) |
| 6. Serve | `DEFAULT_MODEL=v4` in `.env`, then `docker compose up -d` | api, drift, exporter and review read it when they start |

Steps 1 to 3 need the K2 embedding cache and run with the repository's Python environment (or in the
`voiceguard-drift` image with the cache and `models/` mounted); each takes seconds (training about 15 s). A rollback is
`docker compose run --rm promote --model v1 --rollback --approved-by <name> --reason "..."`, then the old
`DEFAULT_MODEL` in `.env` and `docker compose up -d`; it needs no checks, but only goes back to a model that
was served before (or v1). `ServedModelNotApproved` fires when the API serves another model than the newest
approval for 10 minutes, for example after `.env` was changed without one.

Without step 3 the two score-based drift signals have no thresholds for the new model once it is served, so
`DriftBlind` fires for them. The drift job and the exporter read a model's thresholds when they start: after
calibrating the model that is already served, run `docker compose restart drift exporter`. The review after a retraining only measures the
voices the model was trained on (see "Review"). The API serves every model under `models/` on request
(`?model=v4`) once it has restarted, also a candidate that is not approved; `DEFAULT_MODEL` is only the
default.

Tests: `tests/test_retrain.py`, `tests/test_acceptance.py`, `tests/test_drift_calibrate.py`, `tests/test_promote.py`.

## Alerts

Prometheus checks the rules in `monitoring/prometheus/alerts.yml` every 15 s and sends firing alerts to
Alertmanager (`monitoring/alertmanager/alertmanager.yml`), which groups them per alert, reminds every 4 hours
while one keeps firing, and keeps silences. An alert tells the team; it does not start a review or a
retraining, because a review gives the same result until the model, the check set or the list of known
tools changes. No channel is connected yet: the alerts are shown at http://localhost:9093 and at the top of
the Grafana dashboard. A channel (for example a webhook) goes into the receiver `team`, with its URL in `.env`.

Grafana's own alerting is not used. The Alerts box on Grafana's home page (http://localhost:3000) shows
only alerts defined in Grafana, so it says "All clear" even while these alerts fire; Grafana lists our rules
under Alerting > Alert rules > Prometheus.

| Alert | Fires when | Clears when | What to do |
|---|---|---|---|
| `ReviewNeeded` | the drift job raised an alarm after the newest review of the monitored model (or there is no review yet) | a review is recorded | look for TTS tools that are new since that review, add their fakes to the check set, run the review with `--trigger drift-alarm` |
| `RetrainNeeded` | the newest review found a gap; one alert per tool | a newer review finds no gap, or another model is monitored | retrain; the new model is served only after the acceptance rules and a human approval |
| `DriftBlind` | a drift signal has no alarm threshold for the monitored model, one alert per signal (`reason=no-thresholds`), or the API serves another model than the exporter monitors (`reason=other-model`) | thresholds exist for the model; the same `DEFAULT_MODEL` everywhere | calibrate the thresholds for the model (Retraining, step 3), then `docker compose restart drift exporter`; start every service with the `DEFAULT_MODEL` of `.env` |
| `ServedModelNotApproved` | the API serves another model than the newest approval (table `promotions`; before any approval: v1), for 10 minutes | the approved model is served, or an approval for the served one is recorded | after an approval: set `DEFAULT_MODEL` in `.env` and run `docker compose up -d`; otherwise record the approval (`promote`) or set `.env` back |
| `ServiceDown` | Prometheus cannot scrape `api`, `exporter` or `alertmanager` for 2 minutes | it answers again | `docker compose ps`, `docker compose logs <service>` |
| `PredictionLogUnreadable` | the exporter cannot open the prediction log for 2 minutes | the log is readable | `docker compose logs exporter` |
| `DriftJobStuck` | a full window of requests (200 or 400) has waited for 10 minutes | the job writes the window | `docker compose logs drift` |
| `PredictionsNotLogged` | the API returned predictions in the last 10 minutes, but the log has no row from that time | rows arrive again | `docker compose logs api` |

The two score-based drift signals (`score_ks`, `pred_fake_shift`) depend on the model: the reference's
thresholds hold for v1, another model uses those `drift_calibrate` wrote into its `config.json`. While the
served model has none, `DriftBlind` fires for these two, and only the other three signals can raise an alarm.

A harmless but lasting change (new users, new microphones) raises a drift alarm every two windows, so
`ReviewNeeded` comes back after each review. Silence it in Alertmanager for a while (Silence, with a
comment on why), or decide to renew the drift reference.

The rules have unit tests (`monitoring/prometheus/alerts_test.yml`), run with the Prometheus image:

```bash
docker run --rm -v "$PWD/monitoring/prometheus:/rules:ro" -w /rules --entrypoint promtool \
    prom/prometheus:v3.17.0 test rules alerts_test.yml
```

## Known issues and open items

Found in the end-to-end simulation (2026-12-27: v1 served, a drift alarm, a retraining, the retrained model
served, a rollback) and by comparing this branch with `main` at 88d60fa. Each stays open until the team
decides; remove an item once it is settled.

Monitoring and retraining:

- **No step renews the drift reference after a retraining.** The reference holds no TTS, so with the retrained
  model served the drift alarms keep firing on the same traffic (in the simulation `ReviewNeeded` came back
  456 requests after the switch). Until it is decided who renews the reference, when and with which
  recordings, silence the alert (see "Alerts").
- **The retrained model's score-based signals assume that normal traffic has no old-type (ASVspoof) fakes.**
  With 5 % of them in the traffic its `pred_fake_shift` alarmed in every offline stream: a real change of the
  traffic, but no reason to retrain.
- **At its decision threshold (policy A) v2 catches about a quarter of the Piper and Kokoro fakes**
  (simulation: 26.0 % and 24.7 %; `lib_test` voices it has not seen: Piper 1.1 %, Kokoro 38.9 %), while its
  EER on them is about 5. The review decides on the EER, so it finds no gap. On In-the-Wild v2 catches 34.1 %
  against v1's 65.1 % (false alarms 5.1 % against 19.8 %); the acceptance rules R1–R4 do not look at this.
  The threshold is the model owner's choice.
- **v1's `pred_fake_shift` alarm on TTS comes from a drop:** v1 lets the TTS fakes through and flags 10 % of
  real speech, so the flagged share falls. The alarm comes in time, from the other direction.
- **The prediction log file does not shrink** after old embeddings are deleted; nothing runs `VACUUM`.
- After a retraining the review is not independent: see "Review".

After merging `main` (88d60fa):

- **Several API replicas behind Nginx:** `monitoring/prometheus/prometheus.yml` now uses `dns_sd_configs`
  (`names: ["api"]`, `port: 8000`) so Prometheus scrapes every scaled `api` replica as its own target. The
  replicas still share the SQLite prediction log; a write waits up to 5 s for the lock
  (`prediction_log.py`), not tested under heavy multi-replica load.
- **`MODEL_SOURCE=mlflow`:** the API serves the MLflow `@champion`, which wins over `DEFAULT_MODEL`
  (`services/api/app/detector.py`), but the drift job, the exporter, review and promote read `models/` and
  `DEFAULT_MODEL`. They may then monitor and approve a model that is not the one served, and there are two
  records of approvals (MLflow aliases and the `promotions` table).
- **Canary (`CANARY_MODEL`):** part of the traffic is served by a model that promote never approved, and
  `ServedModelNotApproved` only looks at the default model. The drift job skips those requests, as it follows
  the default model only.
- **`POST /v1/admin/reload`** changes the served model without a restart and refreshes
  `voiceguard_api_info` on `/metrics`; the drift job and the exporter still read `DEFAULT_MODEL` when they
  start, so restart them (`docker compose restart drift exporter`) if the default model changed.
- **The API serves every model under `models/`** (`?model=`), approved or not, and port 8000 (now Nginx)
  listens on every interface.
