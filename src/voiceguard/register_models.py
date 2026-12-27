"""Register VoiceGuard model artifacts (v1, v2, v3, ablations) in MLflow.

Logs each model folder's config.json (as params), metrics.json (as scalar metrics),
and full artifact folder (model.joblib, config.json, metrics.json) to MLflow, then
registers v1, v2, v3 under the 'voiceguard-detector' Model Registry entry with
aliases: champion (v1), candidate (v2), ablation (v3).
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import mlflow
from mlflow.tracking import MlflowClient

from voiceguard.data_version import read_dvc_data_version

REGISTERED_MODEL_NAME = "voiceguard-detector"
EXPERIMENT_NAME = "voiceguard-models"

MODELS_TO_LOG = [
    ("v1", Path("models/v1"), "champion"),
    ("v2", Path("models/v2"), "candidate"),
    ("v3", Path("models/v3"), "ablation"),
]

ABLATIONS_TO_LOG = [
    ("e3_piper_k150", Path("models/ablations/e3_piper_k150")),
    ("e3_piper_k472", Path("models/ablations/e3_piper_k472")),
    ("e3_kokoro_k472", Path("models/ablations/e3_kokoro_k472")),
]


def _flatten_metrics(data: dict, prefix: str = "") -> dict[str, float]:
    out: dict[str, float] = {}
    for k, v in data.items():
        key = f"{prefix}_{k}" if prefix else str(k)
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            out[key] = float(v)
        elif isinstance(v, dict):
            out.update(_flatten_metrics(v, prefix=key))
    return out


def _flatten_params(data: dict, prefix: str = "") -> dict[str, str]:
    out: dict[str, str] = {}
    for k, v in data.items():
        key = f"{prefix}_{k}" if prefix else str(k)
        if isinstance(v, dict):
            out.update(_flatten_params(v, prefix=key))
        else:
            out[key] = str(v)[:250]
    return out


def _log_model_dir(run_name: str, model_dir: Path, role: str, repo_root: Path | None = None) -> str:
    cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    metrics_file = model_dir / "metrics.json"
    metrics_raw = json.loads(metrics_file.read_text(encoding="utf-8")) if metrics_file.exists() else {}
    data_ver = cfg.get("data_version") or (read_dvc_data_version(repo_root) if repo_root else {})

    with mlflow.start_run(run_name=run_name) as run:
        mlflow.set_tag("role", role)
        mlflow.set_tag("model_dir", str(model_dir).replace("\\", "/"))
        for k, v in data_ver.items():
            if isinstance(v, str):
                mlflow.set_tag(f"data.{k}", v)
        mlflow.log_params(_flatten_params(cfg))
        if metrics_raw:
            mlflow.log_metrics(_flatten_metrics(metrics_raw))
        mlflow.log_artifacts(str(model_dir), artifact_path="model")
        return run.info.run_id


def register_all(tracking_uri: str, models_root: Path) -> None:
    mlflow.set_tracking_uri(tracking_uri)
    experiment = mlflow.set_experiment(EXPERIMENT_NAME)
    client = MlflowClient(tracking_uri=tracking_uri)

    # Ensure registered model exists
    try:
        client.get_registered_model(REGISTERED_MODEL_NAME)
    except Exception:
        client.create_registered_model(
            REGISTERED_MODEL_NAME,
            description="VoiceGuard AI-generated speech detector (frozen wav2vec2-base layer 4 + LogisticRegression).",
        )

    for name, rel_dir, alias in MODELS_TO_LOG:
        model_dir = models_root / rel_dir
        if not model_dir.exists():
            print(f"Skipping {name}: {model_dir} not found")
            continue
        try:
            existing = client.get_model_version_by_alias(REGISTERED_MODEL_NAME, alias)
            print(f"Already registered {REGISTERED_MODEL_NAME} version {existing.version} ({name}) -> alias '@{alias}'")
            continue
        except Exception:
            pass
        run_id = _log_model_dir(run_name=name, model_dir=model_dir, role=alias, repo_root=models_root)
        mv = client.create_model_version(
            name=REGISTERED_MODEL_NAME,
            source=f"runs:/{run_id}/model",
            run_id=run_id,
            description=f"VoiceGuard {name} ({alias})",
        )
        client.set_registered_model_alias(REGISTERED_MODEL_NAME, alias, mv.version)
        print(f"Registered {REGISTERED_MODEL_NAME} version {mv.version} ({name}) -> alias '@{alias}'")

    for name, rel_dir in ABLATIONS_TO_LOG:
        model_dir = models_root / rel_dir
        if not model_dir.exists():
            continue
        existing_runs = client.search_runs(
            [experiment.experiment_id],
            filter_string=f"attributes.run_name = '{name}'",
            max_results=1,
        )
        if existing_runs:
            print(f"Already logged ablation run {name} (run_id={existing_runs[0].info.run_id})")
            continue
        run_id = _log_model_dir(run_name=name, model_dir=model_dir, role="ablation_study", repo_root=models_root)
        print(f"Logged ablation run {name} (run_id={run_id})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Register VoiceGuard models in MLflow")
    parser.add_argument(
        "--tracking-uri",
        default=os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000"),
    )
    parser.add_argument("--root", type=Path, default=Path("."))
    args = parser.parse_args()
    register_all(args.tracking_uri, args.root)


if __name__ == "__main__":
    main()
