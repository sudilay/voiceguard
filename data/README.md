# Data

No audio is stored in this repository. All datasets are read on Kaggle:

| Dataset | Kaggle source | License |
|---|---|---|
| ASVspoof 2019 LA | `hahunavth/asvspoof2019-la` | ODC-By |
| In-the-Wild | `abdallamohamed312/in-the-wild-audio-deepfake` | CC BY-SA 4.0 (original Hugging Face card) |
| Speech Accent Archive | `rtatman/speech-accent-archive` | CC BY-NC-SA |
| LibriSpeech dev-clean / test-clean | downloaded inside the job from `openslr.elda.org` (the `us.openslr.org` mirror has a broken certificate) | CC BY 4.0 |
| Our TTS speech (Piper, Kokoro) | output of the `voiceguard-k1-tts` Kaggle job | generated, built-in voices only |

Do not use VCTK for testing: ASVspoof 2019 was built from it.
Datasets are used for coursework only and are not redistributed.

## DVC Pipeline & Data-to-Model Traceability

Large derived artifacts are versioned with DVC against the MinIO S3 remote (`s3://voiceguard-dvc`, configured in `.dvc/config`):

| Stage / Artifact | Origin | DVC tracking |
|---|---|---|
| `voiceguard_audio_k1` | Kaggle job `k1_tts.py` (Piper + Kokoro TTS + LibriSpeech manifest) | `data/voiceguard_audio_k1.dvc` |
| `voiceguard_embeddings_k2` | Kaggle job `k2_embed.py` (wav2vec2-base embeddings & audio stats for 166,535 clips) | `data/voiceguard_embeddings_k2.dvc` |
| `build_and_validate_manifest` | `dvc.yaml` → `python -m voiceguard.data_pipeline` | `dvc.lock` (`data/processed/manifest.csv`, `results/data_validation_report.json`) |

Every model artifact under `models/*/config.json` records a `data_version` block containing the exact DVC MD5 hashes (`dvc_manifest_md5`, `dvc_embeddings_k2_md5`, `dvc_audio_k1_md5`, `validation_report_md5`) and training/calibration splits. `voiceguard.data_version.read_dvc_data_version()` reads these hashes directly from `dvc.lock` and `data/*.dvc`, and `voiceguard.register_models` logs them as MLflow tags (`data.*`) and parameters so every registered model can be traced back to its exact dataset version.

### Privacy
No raw user audio is stored by the prediction service (`services/api` decodes uploads in a temporary file and deletes it immediately).

