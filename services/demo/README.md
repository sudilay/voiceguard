# services/demo – demo page

A web page on top of the VoiceGuard API (plain HTML/JS, no build step, no extra Python packages). The Gradio demo in
`services/api/app/ui.py` stays at http://localhost:8000. This page sends every clip to `POST /v1/predict`, so its requests
are in the prediction log and in the drift windows.

| Tab | What |
|---|---|
| Guess | six pairs of the same sentence, one person and one AI voice; guess first, then ask the models |
| Recordings | ready clips with their source, and the clips recorded in this browser |
| Record / Upload | microphone (7 s) or a file (wav, flac, mp3, ogg, m4a; max 30 s) |
| Type text | reads a sentence with a macOS voice (macOS only) |

Every clip can be trimmed, played from any point, and played at another speed or volume (this changes only the playback).
The microphone can be chosen and a recording can be paused.

A clip can be scored by the live model, by one version, or by all versions. Asking another version does not change the live
model. **Change** publishes the candidate or rolls back: it needs a name and a version that passed R1–R4, writes the approval
to the MLflow registry and reloads the API.

## Run
Start the API first (see `services/api/README.md`), then from the repo root:
```bash
python services/demo/server.py            # http://localhost:8080
```
The **Change** button is shown only if the API uses the registry (`MODEL_SOURCE=mlflow`, models registered) and `mlflow` and
this package are installed where the page runs (`pip install -e . mlflow`). Use it with one API replica: the reload reaches
only one of them. The page listens on this machine only.

## Test
```bash
pytest services/demo/tests
# clicks through the running page in Chrome (pip install playwright); CI also does this on Windows
python services/demo/tests/browser_check.py
```

## Samples
`samples/samples.json` lists every clip with its source. `real*` and the real clip of each pair are from
[LibriSpeech](https://www.openslr.org/12) (Panayotov et al., 2015, CC BY 4.0), converted from FLAC to WAV. `ai*` and the
AI clip of each pair were made by the team with Piper and Kokoro; some Piper voices have their own licences. The font is DM Sans (SIL
Open Font License, `static/dm-sans-OFL.txt`).
