# Final Report & Q&A Notes (YZV 448E)

This file tracks architectural trade-offs, scope boundaries, and defense points to include in the **final report** and presentation Q&A.

---

## 1. Why We Do NOT Use Model Compression (W08 + W12)

**Decision:** We intentionally keep the frozen `facebook/wav2vec2-base` encoder in full FP32 precision without pruning, quantization, or knowledge distillation.

**Rationale to write in the Final Report (and answer if asked in Q&A):**

1. **Latency & throughput already meet our service target without lossy compression:**
   - Bare-metal CPU median latency is **278 ms** (p95 320 ms); containerized CPU median is **396 ms** (p95 470 ms) for a 4 s clip, and horizontal scaling with Docker Compose + Nginx (`--scale api=4`) raises throughput to **4.19 req/s** on a single laptop CPU.
   - VoiceGuard is a server-side/cloud REST API (W08: Cloud vs. Edge), not an edge/mobile deployment with strict RAM/battery limits. Scaling out stateless replicas is lossless and operationally simpler.
2. **Classifier heads are already minimal (~770 parameters) and share one encoder:**
   - All model versions (`v1`, `v2`, `v3`, ablations) share a single frozen `wav2vec2-base` forward pass; each classifier head is a tiny `StandardScaler + LogisticRegression` (~10 KB, ~1 ms inference). Compressing the classifier head has zero practical benefit.
3. **Compression vs. Fairness risk (directly backed by Course W12, Slide 44):**
   - W12 explicitly warns that model compression (especially pruning and quantization) preserves *overall* accuracy while disproportionately degrading performance on **minority / long-tail groups**.
   - Our RQ4 fairness audit already uncovered a significant false-alarm disparity on non-native English speakers (odds ratio **2.7** on Speech Accent Archive). Applying lossy compression to `wav2vec2-base` risks worsening accent bias without an edge-device requirement justifying that trade-off.
4. **If asked in Q&A ("What if you needed 10× lower latency or edge deployment?"):**
   - We would export `wav2vec2-base` to **ONNX Runtime with dynamic INT8 quantization** (or evaluate a smaller backbone such as DistilHuBERT) **and** require the compressed model to pass the full **R1–R4** acceptance suite — specifically re-verifying **R4 (accent fairness gap)** on Speech Accent Archive before promotion.

---

## 2. Integrated Monitoring & Retraining Loop (Merged in `main`, PR #4)

Furkan Şahin's monitoring and retraining loop (`monitoring/loop`, merged into `main`) is now integrated with the serving and infrastructure stack (see [`monitoring/README.md`](../monitoring/README.md)):

- **Prometheus `/metrics`, Exporter, Alertmanager & Grafana Dashboard (W09):**
  - The API exposes `GET /metrics` (`voiceguard.monitoring.api_metrics`) and refreshes `voiceguard_api_info` on `POST /v1/admin/reload`.
  - Prometheus (`monitoring/prometheus/prometheus.yml`) uses `dns_sd_configs` to scrape every scaled `api` replica (`--scale api=N`), `exporter:9105`, and `alertmanager:9093`, evaluating 8 alert rules (`ReviewNeeded`, `RetrainNeeded`, `DriftBlind`, `ServedModelNotApproved`, `ServiceDown`, `PredictionLogUnreadable`, `DriftJobStuck`, `PredictionsNotLogged`, unit-tested via `promtool`).
  - Grafana serves a provisioned dashboard at `http://localhost:3000/d/voiceguard`.
- **Guarded Retraining & Human Approval Loop (W10):**
  - `drift` (200/400-request windows + hourly embedding retention) → `review` (labeled check set) → `retrain` (records DVC `data_version`) → `acceptance` (R1–R4 gates) → `drift_calibrate` → `promote` (human approval & rollback recorded in SQLite `promotions`).
- **Known Integration Notes to Mention Honestly in the Final Report:**
  - **Two promotion paths:** The default local stack uses `.env` `DEFAULT_MODEL` + SQLite `promotions` (`voiceguard.monitoring.promote`), while `MODEL_SOURCE=mlflow` uses MLflow Registry aliases (`voiceguard.model_registry`). Unifying both under one approval store is noted as future work.
  - **Shadow & Canary TiP logs:** `services/api/app/main.py` logs both champion and shadow predictions under the same `request_id` in SQLite (no schema change). Offline comparison scripts can join on `request_id`; `drift` intentionally monitors only the default served model.
  - **Drift reference renewal:** After retraining, renewing the drift reference remains a human decision; until then, recurring alarms on known shifts are silenced in Alertmanager.

---

## 3. Additional Course-Aligned Design Points to Highlight in the Final Report

- **Near-Zero-Cost Shadow Deployment (W10):** W10 notes that Shadow Deployment's main drawback is *doubling inference cost*. Because all VoiceGuard heads share one frozen `wav2vec2-base` encoder, running a shadow candidate head (`SHADOW_MODEL=v2`) adds only **~1 ms** per request instead of 2× latency, while keeping the user-facing response strictly identical to `@champion`.
- **Uncertain Band as UX Safeguard — Explicitly Without Active Learning (W12):** When `UNCERTAIN_MARGIN > 0`, borderline scores in `[threshold - margin, threshold)` return `decision="uncertain"` with a clear user-facing caution notice in both the REST API (`notice` field) and Gradio UI. We intentionally **do not** feed uncertain live clips into an Active Learning queue because (a) VoiceGuard enforces **zero raw audio retention** for privacy, and (b) RQ3 showed that unverified/poisoned live feedback can corrupt updates unless gated by offline review and R1–R4 rules.
- **Model Card (W12 Step 5):** Full transparency documentation is maintained in [`docs/MODEL_CARD.md`](MODEL_CARD.md) and referenced by `GET /v1/models`.
- **Fairness Evaluation (RQ4 / W06 / W12):** Already implemented via slice-based evaluation on the Speech Accent Archive (2,138 speakers, native vs. non-native odds ratio 2.7) and enforced continuously in the **R4** acceptance gate (`accent gap growth ≤ 5 pp`).
