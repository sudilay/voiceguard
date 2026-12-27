"""Retraining, step 2: the acceptance rules R1-R4 for a candidate against the served model (the champion).

The rules were fixed before the interim experiments (reports/progress/progress_report.tex) and are checked
as in experiments/interim/k5_combined.py: on the validation splits, each model with its own policy-B
threshold from its config.json (the stricter of 1 % false alarms on asv_calib and on lib_calib):
- R1: for every TTS tool the candidate was trained with, the share of its lib_val fakes caught rises by at
  least 10 points;
- R2: the EER on asv_val is at most 1 point worse;
- R3: at most 2 % false alarms on the lib_val real LibriSpeech recordings;
- R4: the accent gap on saa_val (false alarms on speakers whose native language is not English minus those
  on native English speakers, in points) grows by at most 5 points.
Training, calibration and test splits are not read.

The result is written into the candidate's config.json ("acceptance", as in models/v2); a new check
replaces the previous one, and no other file changes. Passing the rules does not serve the candidate: that
needs a human who sets DEFAULT_MODEL.

Run from the repository root:
  python -m voiceguard.monitoring.acceptance --k2 data/voiceguard_embeddings_k2 --models models \\
      --candidate v4 --champion v1
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np

from voiceguard.metrics import eer, rates_at_threshold
from voiceguard.preprocess import PREPROCESS_VERSION

from .reference import _ok
from .retrain import LAYER, THRESHOLD_B, model_dir, read_k2

R1_MIN_GAIN = 10.0        # points more of the tool's fakes caught
R2_MAX_EER_LOSS = 1.0     # EER points
R3_MAX_FPR = 2.0          # % false alarms
R4_MAX_GAP_GROWTH = 5.0   # points
RULES = {
    "R1": f"lib_val: share of each trained tool's fakes caught rises by >= {R1_MIN_GAIN:g} points",
    "R2": f"asv_val: EER at most {R2_MAX_EER_LOSS:g} point worse",
    "R3": f"lib_val: at most {R3_MAX_FPR:g} % false alarms on real LibriSpeech",
    "R4": f"saa_val: accent gap (non-native minus native false alarms) grows by at most {R4_MAX_GAP_GROWTH:g} points",
}


@dataclass
class Validation:
    asv_x: np.ndarray                 # asv_val, real and fake
    asv_y: np.ndarray
    lib_real: np.ndarray              # lib_val real LibriSpeech
    lib_fakes: dict[str, np.ndarray]  # tool -> its lib_val fakes
    saa_x: np.ndarray                 # saa_val (all real)
    saa_native: np.ndarray            # bool: native language English


def load_validation(k2_dir: str | Path, tools) -> Validation:
    meta, emb = read_k2(k2_dir)
    asv, oth = meta["asv"], meta["other"]

    def x(part, mask):
        return np.asarray(emb[part][np.where(mask)[0]], dtype=np.float32)

    a = _ok(asv) & asv.split.eq("asv_val").values
    lib = _ok(oth) & oth.split.eq("lib_val").values
    fakes = {}
    for t in tools:
        m = lib & oth.label.eq(1).values & oth.generator.eq(t).values
        if not m.any():
            raise ValueError(f"{t}: no fakes in lib_val, so R1 cannot be checked for it")
        fakes[t] = x("other", m)
    saa = _ok(oth) & oth.split.eq("saa_val").values
    native = oth.native_language.fillna("").astype(str).eq("english").values[saa]
    if native.all() or not native.any():
        raise ValueError("saa_val needs both native and non-native English speakers for R4")
    return Validation(x("asv", a), asv.label.values[a].astype(int), x("other", lib & oth.label.eq(0).values),
                      fakes, x("other", saa), native)


def metrics(clf, threshold: float, v: Validation) -> dict:
    """The validation numbers of one model at its threshold (in % or points)."""
    flag = clf.decision_function(v.saa_x) >= threshold
    return {
        "asv_val_eer": eer(v.asv_y, clf.decision_function(v.asv_x))[0],
        "lib_val_caught": {t: rates_at_threshold(np.ones(len(x)), clf.decision_function(x), threshold)["tpr"]
                           for t, x in v.lib_fakes.items()},
        "lib_val_false_alarms": rates_at_threshold(np.zeros(len(v.lib_real)), clf.decision_function(v.lib_real),
                                                   threshold)["fpr"],
        "saa_val_gap": float(flag[~v.saa_native].mean() * 100 - flag[v.saa_native].mean() * 100),
    }


def rules(cand: dict, champ: dict) -> dict:
    r = {"R1": all(cand["lib_val_caught"][t] - champ["lib_val_caught"][t] >= R1_MIN_GAIN for t in cand["lib_val_caught"]),
         "R2": cand["asv_val_eer"] - champ["asv_val_eer"] <= R2_MAX_EER_LOSS,
         "R3": cand["lib_val_false_alarms"] <= R3_MAX_FPR,
         "R4": cand["saa_val_gap"] - champ["saa_val_gap"] <= R4_MAX_GAP_GROWTH}
    return {k: bool(v) for k, v in r.items()}


def _load(models_root, model_id: str):
    d = model_dir(models_root, model_id)
    cfg = json.loads((d / "config.json").read_text())
    if int(cfg["layer"]) != LAYER or cfg["preprocess_version"] != PREPROCESS_VERSION:
        raise ValueError(f"{model_id} (layer {cfg['layer']}, {cfg['preprocess_version']}) does not match the "
                         f"embeddings (layer {LAYER}, {PREPROCESS_VERSION})")
    return joblib.load(d / "model.joblib"), cfg


def check(k2_dir: str | Path, models_root: str | Path, candidate: str, champion: str) -> dict:
    """The "acceptance" entry of the candidate's config.json."""
    if model_dir(models_root, candidate) == model_dir(models_root, champion):
        raise ValueError(f"the candidate and the champion are the same model ({candidate})")
    clf_c, cfg_c = _load(models_root, candidate)
    clf_s, cfg_s = _load(models_root, champion)
    tools = (cfg_c.get("training") or {}).get("tools")
    if not tools:
        raise ValueError(f"{candidate}: config.json has no training.tools (not trained by "
                         "voiceguard.monitoring.retrain), so R1 does not know which tools to check")
    v = load_validation(k2_dir, tools)
    thr_c, thr_s = float(cfg_c["thresholds"][THRESHOLD_B]), float(cfg_s["thresholds"][THRESHOLD_B])
    m_c, m_s = metrics(clf_c, thr_c, v), metrics(clf_s, thr_s, v)
    r = rules(m_c, m_s)
    return {**r, "accepted": all(r.values()), "champion": champion,
            "checked_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "rules": RULES, "threshold": {"candidate": thr_c, "champion": thr_s},
            "candidate_metrics": m_c, "champion_metrics": m_s}


def write_acceptance(models_root: str | Path, candidate: str, acceptance: dict) -> Path:
    """Replaces "acceptance" in the candidate's config.json (written to a temporary file, then renamed)."""
    path = model_dir(models_root, candidate) / "config.json"
    cfg = json.loads(path.read_text())
    cfg["acceptance"] = acceptance
    tmp = path.with_name("config.json.part")
    tmp.write_text(json.dumps(cfg, indent=1))
    tmp.replace(path)
    return path


def main(argv=None):
    ap = argparse.ArgumentParser(description="Check the acceptance rules R1-R4 of a candidate against the served "
                                             "model (retraining, step 2). It does not serve the candidate.")
    ap.add_argument("--k2", required=True, help="folder with meta_*.csv and emb_*_L4.npy")
    ap.add_argument("--models", default="models", help="models folder (default: models)")
    ap.add_argument("--candidate", required=True, help="the candidate's folder under the models folder, e.g. v4")
    ap.add_argument("--champion", required=True, help="the served model (DEFAULT_MODEL), e.g. v1")
    args = ap.parse_args(argv)
    acc = check(args.k2, args.models, args.candidate, args.champion)
    path = write_acceptance(args.models, args.candidate, acc)
    m_c, m_s = acc["candidate_metrics"], acc["champion_metrics"]
    print(f"{'':28}{args.champion:>12}{args.candidate:>12}")
    for t in m_c["lib_val_caught"]:
        print(f"{t + ' caught %':28}{m_s['lib_val_caught'][t]:12.2f}{m_c['lib_val_caught'][t]:12.2f}")
    for key, label in [("asv_val_eer", "ASVspoof EER %"), ("lib_val_false_alarms", "false alarms %"),
                       ("saa_val_gap", "accent gap (points)")]:
        print(f"{label:28}{m_s[key]:12.2f}{m_c[key]:12.2f}")
    print(json.dumps({k: acc[k] for k in ["R1", "R2", "R3", "R4", "accepted"]}), f"-> {path}")


if __name__ == "__main__":
    main()
