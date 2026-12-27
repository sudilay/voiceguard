"""Retraining, step 1: train a candidate model with the fakes of the TTS tools the review found a gap for.

The recipe is v2's (experiments/interim/k5_combined.py, the candidate run with the whole adaptation pool):
- training data: ASVspoof 2019 LA train, every lib_adapt fake of the given tools, and as many lib_adapt
  real recordings as there are fakes (all of them when there are fewer; v2: 944 fakes, 472 real);
- classifier: StandardScaler + LogisticRegression(C=0.1, class_weight=balanced) on the layer-4 embeddings;
- thresholds: policy A = 1 % false alarms on asv_calib, policy B = the stricter of policy A and 1 % false
  alarms on lib_calib.
Only the training and calibration splits are read; validation and test splits are left to the acceptance
rules and the final evaluation.

The candidate is written to <models>/<model id>/ (model.joblib, config.json) in the format of models/v2,
so the API can load it; config.json also records the training data (counts, the TTS voices per tool,
an id of the recordings, the cache's DVC md5, the code commit) and, like every model under models/, its
data_version (voiceguard.data_version: the DVC md5s and the splits it read). It is not served: that needs the acceptance rules and a human who sets
DEFAULT_MODEL. An existing folder is never overwritten.

Run from the repository root:
  python -m voiceguard.monitoring.retrain --k2 data/voiceguard_embeddings_k2 --tools piper,kokoro \\
      --models models --model-id v4
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from voiceguard.data_version import read_dvc_data_version
from voiceguard.metrics import threshold_at_fpr
from voiceguard.preprocess import PREPROCESS_VERSION

from .reference import _ok

LAYER = 4
TARGET_FPR = 0.01
C = 0.1
RECIPE = "experiments/interim/k5_combined.py (E3b candidate: whole adaptation pool)"
THRESHOLD_A = "policy_A_1pct_fpr_on_asv_calib"
THRESHOLD_B = "policy_B_strictest_of_asv_and_lib_calib"
# the splits the recipe reads, as data_version lists them (models/v2/config.json)
SPLITS = ["asv_train", "lib_adapt", "asv_calib", "lib_calib"]
# the parts of config.json that describe the pipeline; the same for every model (models/README.md)
PIPELINE = {
    "model_name": "voiceguard-detector",
    "encoder": "facebook/wav2vec2-base", "layer": LAYER, "pooling": "mean over time",
    "input_normalization": "per-clip zero mean, unit variance (after canonical preprocessing)",
    "preprocess_version": PREPROCESS_VERSION,
    "classifier": f"StandardScaler + LogisticRegression(C={C}, class_weight=balanced)",
    "score_convention": "decision_function; higher = fake (not a calibrated probability)",
}


@dataclass
class TrainingRows:
    """Row numbers in meta_asv ("asv") and meta_other ("other")."""
    asv_train: np.ndarray
    fakes: dict[str, np.ndarray]     # tool -> its lib_adapt fakes
    real: np.ndarray                 # lib_adapt real recordings
    asv_calib: np.ndarray
    lib_calib: np.ndarray


def select_training(meta_asv: pd.DataFrame, meta_other: pd.DataFrame, tools, seed: int = 0) -> TrainingRows:
    """Rows of the recipe for `tools` (duplicates dropped). Raises ValueError for no tool or a tool without
    lib_adapt fakes. If the real pool is larger than the number of fakes, `seed` draws which real ones."""
    tools = list(dict.fromkeys(tools))
    if not tools:
        raise ValueError("no tool given: a retraining adds the fakes of at least one tool")
    adapt = _ok(meta_other) & meta_other.split.eq("lib_adapt").values
    have = sorted(set(meta_other.generator[adapt & meta_other.label.eq(1).values].dropna().astype(str)))
    fakes = {}
    for t in tools:
        rows = np.where(adapt & meta_other.label.eq(1).values & meta_other.generator.eq(t).values)[0]
        if not len(rows):
            raise ValueError(f"{t}: no fakes in lib_adapt (tools there: {', '.join(have) or 'none'})")
        fakes[t] = rows
    pool = np.where(adapt & meta_other.label.eq(0).values)[0]
    n_fake = sum(len(r) for r in fakes.values())
    real = pool if len(pool) <= n_fake else np.sort(np.random.default_rng(seed).choice(pool, n_fake, replace=False))
    return TrainingRows(
        asv_train=np.where(_ok(meta_asv) & meta_asv.split.eq("asv_train").values)[0],
        fakes=fakes, real=real,
        asv_calib=np.where(_ok(meta_asv) & meta_asv.split.eq("asv_calib").values)[0],
        lib_calib=np.where(_ok(meta_other) & meta_other.split.eq("lib_calib").values)[0])


def fit(X: np.ndarray, y: np.ndarray):
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=5000))
    return clf.fit(X, y)


def thresholds(clf, asv_calib: tuple[np.ndarray, np.ndarray], lib_calib: tuple[np.ndarray, np.ndarray]) -> dict:
    """(X, y) of each calibration split -> the two thresholds of config.json."""
    a = threshold_at_fpr(asv_calib[1], clf.decision_function(asv_calib[0]), TARGET_FPR)
    lib = threshold_at_fpr(lib_calib[1], clf.decision_function(lib_calib[0]), TARGET_FPR)
    return {THRESHOLD_A: a, THRESHOLD_B: max(a, lib)}


def rows_id(utt_id: np.ndarray, y: np.ndarray) -> str:
    """First 12 hex digits of a sha256 over the training recordings and their labels, in training order."""
    text = "\x1f".join(f"{u}:{int(v)}" for u, v in zip(np.asarray(utt_id).astype(str), y))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def _dvc_md5(k2: Path) -> str | None:
    dvc = k2.parent / f"{k2.name}.dvc"
    m = re.search(r"md5:\s*(\S+)", dvc.read_text()) if dvc.is_file() else None
    return m.group(1) if m else None


def data_version(k2: Path) -> dict:
    """config.json's data_version: the DVC md5s of the repository (voiceguard.data_version) when the cache is
    that repository's data/voiceguard_embeddings_k2, else none of them; and the splits the recipe reads."""
    k2 = k2.resolve()
    root = k2.parent.parent
    md5 = read_dvc_data_version(root) if k2 == root / "data" / "voiceguard_embeddings_k2" else {}
    return {**md5, "splits": list(SPLITS)}


def _git_commit() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10,
                             cwd=Path(__file__).resolve().parent)
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0:
        return None
    return out.stdout.strip() or None


def read_k2(k2_dir: str | Path) -> tuple[dict, dict]:
    """({part: meta}, {part: layer-4 embeddings, memory-mapped}) for part "asv" and "other"; refuses a
    cache whose rows do not match or that was made with another preprocessing."""
    k2 = Path(k2_dir)
    meta = {part: pd.read_csv(k2 / f"meta_{part}.csv", low_memory=False) for part in ("asv", "other")}
    emb = {part: np.load(k2 / f"emb_{part}_L{LAYER}.npy", mmap_mode="r") for part in meta}
    for part in meta:
        if len(meta[part]) != len(emb[part]):
            raise ValueError(f"{k2}: meta_{part}.csv and emb_{part}_L{LAYER}.npy have different row counts")
        if not (meta[part].preprocess_version == PREPROCESS_VERSION).all():
            raise ValueError(f"{k2}: meta_{part}.csv was made with another preprocessing than {PREPROCESS_VERSION}")
    return meta, emb


def train_candidate(k2_dir: str | Path, tools, model_id: str, seed: int = 0) -> tuple[object, dict]:
    """(fitted model, config.json contents) of a candidate trained with the fakes of `tools`."""
    k2 = Path(k2_dir)
    meta, emb = read_k2(k2)
    rows = select_training(meta["asv"], meta["other"], tools, seed)

    def take(part, r):
        return np.asarray(emb[part][r], dtype=np.float32), meta[part].label.values[r].astype(int), \
            meta[part].utt_id.values[r].astype(str)

    parts = [take("asv", rows.asv_train), *(take("other", r) for r in rows.fakes.values()), take("other", rows.real)]
    X, y, utt = (np.concatenate([p[i] for p in parts]) for i in range(3))
    clf = fit(X, y)
    thr = thresholds(clf, take("asv", rows.asv_calib)[:2], take("other", rows.lib_calib)[:2])
    n_fake = {t: int(len(r)) for t, r in rows.fakes.items()}
    # the voices the candidate is trained on: a review after this retraining only measures these
    # (monitoring/README.md, "Review")
    voices = {t: sorted(meta["other"].voice.iloc[r].dropna().astype(str).unique().tolist())
              for t, r in rows.fakes.items()}
    config = {
        "model_name": PIPELINE["model_name"], "version": f"{model_id}-candidate",
        **{k: v for k, v in PIPELINE.items() if k != "model_name"},
        "thresholds": thr,
        "trained_on": f"ASVspoof 2019 LA train ({len(rows.asv_train)}) + lib_adapt: {sum(n_fake.values())} fakes "
                      f"({' + '.join(t.capitalize() for t in n_fake)}) + {len(rows.real)} real LibriSpeech",
        "data_version": data_version(k2),
        "sklearn_version": sklearn.__version__,
        "training": {
            "recipe": RECIPE, "tools": list(n_fake), "n_fake": n_fake, "voices": voices,
            "n_real": int(len(rows.real)),
            "n_asvspoof_train": int(len(rows.asv_train)), "seed": seed, "rows_id": rows_id(utt, y),
            "k2_dvc_md5": _dvc_md5(k2), "code_commit": _git_commit(),
            "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        },
    }
    return clf, config


def model_dir(models_root: str | Path, model_id: str) -> Path:
    """<models_root>/<model_id>; the id is a relative path such as "v4" (no "..", not absolute)."""
    p = PurePosixPath(model_id)
    if not model_id or p.is_absolute() or ".." in p.parts or "\\" in model_id or ":" in model_id:
        raise ValueError(f"model id {model_id!r}: give a relative folder name under the models folder, e.g. v4")
    return Path(models_root) / p


def set_config_field(models_root: str | Path, model_id: str, key: str, value) -> Path:
    """Replaces one field of the model's config.json (written to a temporary file, then renamed)."""
    path = model_dir(models_root, model_id) / "config.json"
    cfg = json.loads(path.read_text())
    cfg[key] = value
    tmp = path.with_name("config.json.part")
    tmp.write_text(json.dumps(cfg, indent=1))
    tmp.replace(path)
    return path


def save_candidate(clf, config: dict, models_root: str | Path, model_id: str) -> Path:
    """Writes model.joblib, then config.json (the API loads a folder only when both are there).
    Raises FileExistsError if the folder exists."""
    out = model_dir(models_root, model_id)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.mkdir()                                   # fails if it exists: nothing is overwritten
    joblib.dump(clf, out / "model.joblib")
    tmp = out / "config.json.part"
    tmp.write_text(json.dumps(config, indent=1))
    tmp.replace(out / "config.json")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="Train a candidate model with the fakes of the given TTS tools "
                                             "(retraining, step 1). It is not served.")
    ap.add_argument("--k2", required=True, help="folder with meta_*.csv and emb_*_L4.npy")
    ap.add_argument("--tools", required=True, help="comma-separated TTS tools whose lib_adapt fakes are added, "
                                                   "e.g. piper,kokoro")
    ap.add_argument("--models", default="models", help="models folder (default: models)")
    ap.add_argument("--model-id", required=True, help="new folder under the models folder, e.g. v4")
    ap.add_argument("--seed", type=int, default=0, help="draws the real recordings if there are more than fakes")
    args = ap.parse_args(argv)
    tools = [t.strip() for t in args.tools.split(",") if t.strip()]
    if model_dir(args.models, args.model_id).exists():    # before the training, not after it
        raise SystemExit(f"{model_dir(args.models, args.model_id)} exists; choose another --model-id")
    clf, config = train_candidate(args.k2, tools, args.model_id, args.seed)
    out = save_candidate(clf, config, args.models, args.model_id)
    print(json.dumps({"model": args.model_id, "trained_on": config["trained_on"], "thresholds": config["thresholds"],
                      "rows_id": config["training"]["rows_id"]}), f"-> {out}")


if __name__ == "__main__":
    main()
