"""Retraining, step 3: the alarm thresholds of the two score-based drift signals for another model.

The drift reference's alarm thresholds come from the interim drift experiment
(experiments/interim/k4_drift.py), which calibrated them with v1's scores: per window size, the 0.99
quantile of each signal over all windows of 20 streams without drift. Three of the five signals
(c2st_auc, novelty_rate, stats_psi) only look at embeddings and audio statistics, so their thresholds
hold for every model. The other two (score_ks, pred_fake_shift) compare the model's scores with the
reference's, so another model needs its own.

This command calibrates these two signals for one model the way the experiment did, with two changes
for live traffic, which has no ASVspoof fakes:
- the streams are real speech only: 20 streams of 2,000 real LibriSpeech recordings from drift_live,
  drawn with the experiment's seeds 1000-1019 (the experiment's streams also held 5 % ASVspoof 2019
  fakes);
- a window is compared with the reference's 950 real recordings, not with all 1,000 (the 50 ASVspoof
  fakes left out; see voiceguard.monitoring.reference, BASELINE_REAL), each scored by that model at its
  own decision threshold (policy A), as the drift job does.
Why: a model that catches ASVspoof fakes calls far more of the whole reference fake than of live real
speech (v2: 5.3 % against 1.2 %). Against the whole reference, and with thresholds from streams with
ASVspoof fakes, the flagged-share signal of v2 alarmed in 95-100 % of no-drift streams of real speech
(end-to-end simulation, 2026-12-27). no_drift_stream() still draws the experiment's streams with the
experiment's 5 % fakes, which gave its thresholds for v1 exactly.

The result goes into the model's config.json (field drift_calibration), with the reference and the
decision threshold it holds for. The drift job and the exporter read it when they start (restart them
if the model is already served).

Run from the repository root:
  python -m voiceguard.monitoring.drift_calibrate --k2 data/voiceguard_embeddings_k2 \\
      --reference data/drift_reference --model v2
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np

from voiceguard.preprocess import PREPROCESS_VERSION

from .drift_job import CALIBRATION_KEY, DECISION_THRESHOLD, SCORE_SIGNALS
from .reference import BASELINE_REAL, KNOWN_FAKE, Reference, _ok, known_fake_halves
from .retrain import LAYER, _dvc_md5, _git_commit, model_dir, read_k2, set_config_field

STREAM_LEN, CHANGE_AT = 2000, 800   # as in k4_drift.py: a stream's two halves are shuffled apart
N_STREAMS, FIRST_SEED = 20, 1000    # k4_drift.py's calibration streams
QUANTILE = 0.99
TRAFFIC_KNOWN_FAKE = 0.0            # live traffic has no ASVspoof fakes (the experiment's streams had 5 %)


def calibration_pools(meta_asv, meta_other) -> tuple[np.ndarray, np.ndarray]:
    """Rows the streams draw from, in the order k4_drift.py keeps them: real recordings (meta_other,
    drift_live) and known fakes (meta_asv, the second half of the asv_calib + asv_val fakes)."""
    real = np.where(meta_other.split.eq("drift_live").values & _ok(meta_other))[0]
    _, known_live = known_fake_halves(meta_asv)
    return real, known_live


def no_drift_stream(seed: int, n_real: int, n_known: int, known_fake: float = KNOWN_FAKE) -> np.ndarray:
    """Positions of one stream's requests, in order: 0 .. n_real-1 stand for the real pool, n_real ..
    for the known fakes, a share `known_fake` of each half. With the default 5 % the same draws and
    shuffles as k4_drift.py's stream("none", seed)."""
    n_post = STREAM_LEN - CHANGE_AT
    kf_pre, kf_post = int(CHANGE_AT * known_fake), int(n_post * known_fake)
    real_pre = CHANGE_AT - kf_pre
    n_live = STREAM_LEN - kf_pre - kf_post
    if n_real < n_live or n_known < kf_pre + kf_post:
        raise ValueError(f"a stream needs {n_live} real recordings and {kf_pre + kf_post} known fakes, "
                         f"the pools have {n_real} and {n_known}")
    rng = np.random.default_rng(seed)
    live = rng.choice(np.arange(n_real), n_live, replace=False)
    kf = n_real + rng.choice(np.arange(n_known), kf_pre + kf_post, replace=False)
    pre = np.r_[live[:real_pre], kf[:kf_pre]]
    post = np.r_[live[real_pre:], kf[kf_pre:]]
    rng.shuffle(pre)
    rng.shuffle(post)
    return np.r_[pre, post]


def calibrate(k2_dir: str | Path, reference_path: str | Path, models_root: str | Path, model_id: str) -> dict:
    """The drift_calibration entry for the model's config.json."""
    k2 = Path(k2_dir)
    ref = Reference.load(reference_path)
    d = model_dir(models_root, model_id)
    cfg = json.loads((d / "config.json").read_text())
    if (int(cfg["layer"]), cfg["preprocess_version"]) != (LAYER, PREPROCESS_VERSION) \
            or (int(ref.info["layer"]), ref.info["preprocess_version"]) != (LAYER, PREPROCESS_VERSION):
        raise ValueError(f"{model_id} (layer {cfg['layer']}, {cfg['preprocess_version']}) or the reference "
                         f"(layer {ref.info['layer']}, {ref.info['preprocess_version']}) is not layer {LAYER}, "
                         f"{PREPROCESS_VERSION}")
    clf = joblib.load(d / "model.joblib")
    threshold = float(cfg["thresholds"][DECISION_THRESHOLD])

    meta, emb = read_k2(k2)
    real, _ = calibration_pools(meta["asv"], meta["other"])
    if set(meta["other"].utt_id.values[real].astype(str)) & set(ref.utt_id.astype(str)):
        raise ValueError(f"{reference_path}: reference recordings are among the calibration streams' recordings; "
                         "it is not the reference built from this cache")
    scores = clf.decision_function(np.asarray(emb["other"][real], dtype=np.float32))
    reference = ref.model(clf, threshold, seed=0, score_baseline=BASELINE_REAL)   # as the drift job builds it

    windows = sorted(int(w) for w in ref.info["alarm"]["windows"])
    values = {w: {s: [] for s in SCORE_SIGNALS} for w in windows}
    for i in range(N_STREAMS):
        s = scores[no_drift_stream(FIRST_SEED + i, len(real), 0, known_fake=TRAFFIC_KNOWN_FAKE)]
        for w in windows:
            for start in range(0, len(s) - w + 1, w):   # the windows of voiceguard.drift.window_signals
                win = s[start:start + w]
                values[w]["score_ks"].append(reference.score_ks(win))
                values[w]["pred_fake_shift"].append(reference.pred_fake_shift(win))
    return {
        "reference_id": ref.ref_id,
        "decision_threshold": threshold,
        "thresholds": {str(w): {sig: float(np.quantile(v, QUANTILE)) for sig, v in sorted(values[w].items())}
                       for w in windows},
        "score_baseline": BASELINE_REAL,
        "method": (f"{QUANTILE} quantile over the windows of {N_STREAMS} no-drift streams of {STREAM_LEN} real "
                   f"recordings (seeds {FIRST_SEED}-{FIRST_SEED + N_STREAMS - 1}, as experiments/interim/k4_drift.py, "
                   f"without its ASVspoof fakes), against the reference's real recordings"),
        "pools": {"real": int(len(real))},
        "reference_real_pred_fake_rate": reference.pred_fake_rate,
        "k2_dvc_md5": _dvc_md5(k2),
        "code_commit": _git_commit(),
        "calibrated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description="Calibrate the alarm thresholds of the score-based drift signals "
                                             "for a model and write them into its config.json.")
    ap.add_argument("--k2", required=True, help="folder with meta_*.csv and emb_*_L4.npy")
    ap.add_argument("--reference", required=True, help="drift reference folder (reference.npz, reference.json)")
    ap.add_argument("--models", default="models", help="folder with one subfolder per model")
    ap.add_argument("--model", required=True, help="the model to calibrate for, e.g. v2")
    args = ap.parse_args(argv)
    cal = calibrate(args.k2, args.reference, args.models, args.model)
    path = set_config_field(args.models, args.model, CALIBRATION_KEY, cal)
    for w, thr in cal["thresholds"].items():
        print(f"window {w}: " + ", ".join(f"{s} {t:.4f}" for s, t in thr.items()))
    print(f"reference {cal['reference_id']}, decision threshold {cal['decision_threshold']:.4f} -> {path}")


if __name__ == "__main__":
    main()
