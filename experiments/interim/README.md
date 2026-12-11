# experiments/interim

Kaggle jobs for the progress-report experiments. Each script is self-contained and is run as a Kaggle
notebook with the repository code embedded (`build.py`).

| Script | What it does |
|---|---|
| `k1_tts.py` | Generates the Piper and Kokoro TTS data from LibriSpeech transcripts |
| `k2_embed.py` | Preprocesses all audio and computes wav2vec 2.0 embeddings and audio statistics |
| `k3_experiments.py` | Layer choice and RQ1 results, adaptation and poisoning runs, accent fairness, model v1 (MLflow) |
| `k4_drift.py` | Simulated traffic streams and the label-free drift signals |
| `k5_combined.py` | Adaptation with both TTS tools (candidate v2) |
| `k6_accent.py` | Accent mitigation with Speech Accent Archive data (ablation v3) |
| `k7_export.py` | Exports the Piper-only and Kokoro-only adaptation models |

Results are in [`results/interim/`](../../results/interim).
