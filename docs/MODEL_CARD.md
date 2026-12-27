# VoiceGuard — Model Card

This Model Card documents the **VoiceGuard** AI-generated speech detector (`voiceguard-detector`, YZV 448E MLOps, Team Spoof Busters), following the Responsible AI Model Card framework (Mitchell et al., 2019; Course W12).

---

## 1. Model Details

| Field | Value |
|---|---|
| **Model name** | `voiceguard-detector` (`v1`, `v2`, `v3`) |
| **Developers** | Team Spoof Busters (Ayah A M Hussein, Sude Dilay Tunc, Oguzhan Celik, Furkan Şahin) |
| **Model type** | Frozen self-supervised speech encoder (`facebook/wav2vec2-base`, hidden layer 4, mean-pooled over time) + `StandardScaler` + `LogisticRegression(C=0.1, class_weight="balanced")` (~770 trainable parameters) |
| **Preprocessing** | Canonical `pp-1.0` (16 kHz mono, trim leading/trailing silence at 40 dB, RMS normalize to -23 dBFS, first 4 s kept/repeated, per-clip zero-mean unit-variance) |
| **Score convention** | `decision_function` (higher = more likely AI-generated). `p_spoof = sigmoid(score)` is monotonic for display only and **not** a calibrated probability. |
| **Decision policy** | Policy A: calibrated to ≤ 1% FPR on `asv_calib`. Optional `UNCERTAIN_MARGIN > 0` adds a `[threshold - margin, threshold)` **uncertain** band with a user-facing caution notice. |
| **License / status** | Academic research prototype (ITU YZV 448E, Fall 2026) |

### Registered Model Versions & Data Traceability

All versions share the same frozen `wav2vec2-base` encoder and DVC-tracked data snapshots (`dvc_manifest_md5: 629f130872f972e87a3d683ea5806ee9`, `dvc_embeddings_k2_md5: 39664f5bf9331d2db883857512dce649.dir`):

| Version | Registry Alias | Training Data | Policy A Threshold | Notes |
|---|---|---|---|---|
| `v1` | `@champion` | ASVspoof 2019 LA train (25,380 clips) | `5.9012` | Production baseline |
| `v2` | `@candidate` | `v1` + 472 Piper fakes + 472 Kokoro fakes + 472 real LibriSpeech (`lib_adapt`) | `7.9195` | Passed acceptance gates **R1–R4**; ready for TiP (Shadow/Canary) & human-approved promotion |
| `v3` | `@ablation` | `v2` + 80% of Speech Accent Archive speakers (1,710 real accented speakers, fold 0 held out) | `8.5094` | Accent-fairness mitigation ablation |

---

## 2. Intended Use

### Primary Intended Uses
- Screening short English speech recordings (0.1–30 s; WAV, FLAC, MP3, OGG, WebM) as a **decision-support signal** for detecting AI-generated (TTS / voice-spoofing) audio.
- Demonstrating an end-to-end MLOps lifecycle: versioned data, tracked training, registry promote/rollback, Test in Production (Shadow/Canary), label-free drift monitoring, and guarded updates.

### Out-of-Scope Uses
- **Not for fully automated high-stakes decisions** (e.g., legal evidence, law enforcement, banking account lockouts, or identity verification without human review).
- **Not validated for non-English languages**, singing, heavily overlapping multi-speaker audio, or recordings shorter than 0.1 s.
- **Not a biometric speaker verifier** — it only estimates whether speech acoustics resemble synthetic generation vs. human speech.

---

## 3. Factors & Evaluation Slices

Performance is evaluated across explicit slices (W06 Slice-Based Evaluation & W12 Fairness):
- **Domain / recording conditions:** Studio benchmark (ASVspoof 2019 LA) vs. real-world public-figure audio (In-the-Wild).
- **Generator novelty:** Known lab attacks vs. post-deployment open-source TTS tools (Piper, Kokoro-82M).
- **Voice generalization:** Seen TTS voices (present in `lib_adapt`) vs. unseen TTS voices (held out strictly for test).
- **Speaker accent (fairness slice):** Native vs. non-native English speakers in the Speech Accent Archive (2,138 real speakers across 200 native languages), controlling for SNR, bandwidth, duration, and sex.

---

## 4. Metrics & Quantitative Results

Primary metrics: Equal Error Rate (**EER**, lower is better, with 95% speaker-bootstrap CIs), False Positive Rate (**FPR**) and True Positive Rate (**TPR**) at fixed Policy A threshold.

| Evaluation Slice | `v1` EER (%) | `v1` Policy A FPR / TPR (%) | `v2` EER (%) | `v2` Policy A FPR / TPR (%) | `v3` EER (%)* |
|---|---:|---:|---:|---:|---:|
| **ASVspoof 2019 LA eval** (7,355 real / 63,882 fake) | 8.11 | 0.45 / 65.57 | 8.29 | 0.31 / 61.18 | 9.5 |
| **In-the-Wild test** (12,510 real / 5,608 fake) | 25.82 | 19.83 / 65.12 | 21.56 | 5.12 / 34.09 | 20.9 |
| **Piper — seen voices** (476 real / 476 fake) | 46.22 | 4.41 / 0.63 | 5.04 | 0.42 / 28.99 | 2.6 |
| **Piper — unseen voices** (476 real / 476 fake) | 59.24 | 4.41 / 0.00 | 25.84 | 0.42 / 1.05 | 16.4 |
| **Kokoro — seen voices** (476 real / 476 fake) | 57.35 | 4.41 / 0.00 | 5.67 | 0.42 / 22.48 | 2.6 |
| **Kokoro — unseen voices** (476 real / 476 fake) | 47.06 | 4.41 / 6.51 | 16.39 | 0.42 / 38.87 | 9.5 |

*\* `v3` EER values are means over 5 cross-validation folds (see [`models/README.md`](../models/README.md)).*

### Acceptance Gates (R1–R4)
Every candidate model must pass four pre-registered validation gates before human-approved promotion:
- **R1:** ≥ +10 percentage points new-generator fake detection improvement.
- **R2:** ASVspoof EER degradation ≤ 1 percentage point (prevents catastrophic forgetting).
- **R3:** ≤ 2% FPR on real LibriSpeech validation speech.
- **R4:** Accent false-alarm gap growth ≤ 5 percentage points.

`v2` passes all four gates (`R1–R4 = true`). In poisoning stress tests (RQ3), all 30 models trained with 30% or 60% poisoned labels were rejected by these gates.

---

## 5. Evaluation Data

All splits are **speaker-disjoint** and deterministic (hash-based ranks, fixed seed) to prevent speaker leakage:
- **ASVspoof 2019 LA:** 121,461 clips (25,380 train; 12,422 calib; 12,422 val; 71,237 eval).
- **In-the-Wild:** 31,779 real-world clips (54 speakers; 27 drift stream / 27 test).
- **LibriSpeech clean + Piper & Kokoro TTS:** 1,904 real sentences + 4,760 matched synthetic clips (3 seen voices + 2–3 unseen voices per TTS tool).
- **Speech Accent Archive (SAA):** 2,138 real speakers (579 native, 1,559 non-native) reading the same English paragraph; used exclusively for accent fairness measurement (and `v3` ablation).

---

## 6. Ethical Considerations, Fairness & Limitations

### Fairness (RQ4 — Accent Disparity)
- On Speech Accent Archive, **`v1` flags 28.9% of real non-native English speakers as fake vs. 11.4% of native speakers** (adjusted odds ratio **2.7**, 95% CI 2.0–3.6, after controlling for SNR, bandwidth, duration, and sex).
- Adding accented real speech in `v3` eliminated the threshold-free score gap (AUC 0.66 → 0.50), but shifted the Policy A threshold upward (`5.90 → 8.51`), sharply reducing In-the-Wild fake recall (`65.1% → 6.9%`). Therefore `v3` is kept as an ablation rather than promoted to production.

### Privacy
- **Zero raw audio retention:** Uploaded clips are decoded from a temporary file that is immediately deleted (`os.unlink` in a `finally` block). Only non-reversible scalar scores, audio summary statistics, and pooled embeddings are logged for drift monitoring.
- **No voice cloning:** All synthetic TTS data uses stock open-source voices on public LibriSpeech transcripts.

### Known Limitations & Mitigations
- **Unseen TTS generators & unseen voices:** `v1` performs near chance on post-deployment TTS tools; even after adaptation (`v2`), unseen voices remain harder than seen voices (16–26% EER).
- **Threshold shift trade-off:** Adding clean real speech raises the 1% FPR threshold, reducing false alarms on real audio at the cost of lower In-the-Wild fake recall. The **Uncertain Band** (`UNCERTAIN_MARGIN`) flags borderline predictions so users do not over-trust scores near the threshold.
- **Small stealth attacks:** Low-rate attacks (5% fake traffic) are difficult to detect with label-free drift signals alone; periodic small labelled check sets remain necessary.
- **No model compression:** The frozen `wav2vec2-base` encoder is served uncompressed (FP32) to avoid quantization/pruning fairness regressions on underrepresented accent groups (see [`docs/FINAL_REPORT_NOTES.md`](FINAL_REPORT_NOTES.md)).
