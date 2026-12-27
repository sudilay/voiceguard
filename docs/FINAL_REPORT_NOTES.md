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

## 2. Scope Boundary — Items Deferred to Furkan Şahin (Monitoring & Retraining)

To avoid overlapping with Furkan Şahin's ownership (`monitoring/`, `src/voiceguard/drift.py`, `src/voiceguard/monitoring/prediction_log.py`, retraining loop), the following course-aligned items were **intentionally skipped** in serving/infra work and noted here for integration:

- **Prometheus `/metrics` endpoint, Grafana dashboard & Alert Policies (W09):**
  - Track operational metrics (latency p50/p95/p99, throughput, error rate) alongside ML-specific metrics (fake/real/uncertain rates, rolling C2ST/KS/PSI drift signals) and alert policies.
- **Evaluating Shadow & Canary TiP logs (W10):**
  - The serving layer (`services/api/app/main.py`) now supports `SHADOW_MODEL` and `CANARY_MODEL` / `CANARY_TRAFFIC_PCT` and automatically writes **both** champion and shadow predictions to Furkan's existing SQLite `predictions` table under the **same `request_id`** (no schema change needed).
  - Furkan's monitoring scripts can directly join/group `predictions` by `request_id` to compare `@champion` vs. `@candidate` disagreement rates, score drift, and uncertain rates on live traffic.
- **Automated / drift-triggered retraining workflow (W10 Stage 2/4 & W11 Orchestration):**
  - Connecting drift alerts → human review sample → retraining → R1–R4 gates → MLflow `@candidate` registration belongs to the retraining loop.

---

## 3. Additional Course-Aligned Design Points to Highlight in the Final Report

- **Near-Zero-Cost Shadow Deployment (W10):** W10 notes that Shadow Deployment's main drawback is *doubling inference cost*. Because all VoiceGuard heads share one frozen `wav2vec2-base` encoder, running a shadow candidate head (`SHADOW_MODEL=v2`) adds only **~1 ms** per request instead of 2× latency, while keeping the user-facing response strictly identical to `@champion`.
- **Uncertain Band as UX Safeguard — Explicitly Without Active Learning (W12):** When `UNCERTAIN_MARGIN > 0`, borderline scores in `[threshold - margin, threshold)` return `decision="uncertain"` with a clear user-facing caution notice in both the REST API (`notice` field) and Gradio UI. We intentionally **do not** feed uncertain live clips into an Active Learning queue because (a) VoiceGuard enforces **zero raw audio retention** for privacy, and (b) RQ3 showed that unverified/poisoned live feedback can corrupt updates unless gated by offline review and R1–R4 rules.
- **Model Card (W12 Step 5):** Full transparency documentation is maintained in [`docs/MODEL_CARD.md`](MODEL_CARD.md) and referenced by `GET /v1/models`.
- **Fairness Evaluation (RQ4 / W06 / W12):** Already implemented via slice-based evaluation on the Speech Accent Archive (2,138 speakers, native vs. non-native odds ratio 2.7) and enforced continuously in the **R4** acceptance gate (`accent gap growth ≤ 5 pp`).
