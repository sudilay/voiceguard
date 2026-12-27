"""Drift reference: the fixed set of recordings that every window of live traffic is compared with.

It is the reference of the interim drift experiment (experiments/interim/k4_drift.py), so the alarm
thresholds calibrated there apply: 1,000 recordings, 950 real LibriSpeech recordings from the
drift_ref split and 50 ASVspoof 2019 fakes (5 %) from the first half of the asv_calib / asv_val
fakes, drawn with seed 12345. The experiment's live traffic used other recordings only (drift_live
and the second half of those fakes).

The reference is fixed: it is not taken from live traffic and does not slide with it, so a slow
change is caught as well. Renewing it is a deliberate step (after a review, or when another model
is promoted).

What is stored does not depend on the model: utterance ids, layer-4 embeddings (float16, as in the
K2 cache), audio statistics, and the alarm thresholds with the model they were calibrated for.
Reference scores are computed with the served model when the reference is loaded, so they always
match the scores in the prediction log.

The two score-based signals (score_ks, pred_fake_shift) compare a window's scores with the reference's.
For the model the experiment calibrated (v1) they use the whole reference, as the experiment did. For a
model with its own drift thresholds (voiceguard.monitoring.drift_calibrate) they use the reference's real
recordings only: live traffic has no ASVspoof fakes, and a model that catches them calls far more of the
whole reference fake than of live real speech (v2: 5.3 % against 1.2 %), so that difference alone would
raise alarms.

Build it from the K2 cache (run from the repository root):
  python -m voiceguard.monitoring.reference --k2 data/voiceguard_embeddings_k2 \\
      --k4-report results/interim/k4/k4_report.json --out data/drift_reference
"""
from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from voiceguard.drift import STAT_COLUMNS, ReferenceModel
from voiceguard.preprocess import PREPROCESS_VERSION
from voiceguard.splits import _stable_rank

REF_N, KNOWN_FAKE, REF_SEED = 1000, 0.05, 12345   # as in k4_drift.py
LAYER = 4
WINDOWS = [200, 400]
CONSECUTIVE = 2
THRESHOLDS_MODEL = "v1"   # k4_drift.py calibrated the alarm thresholds with model v1's scores
FORMAT = "drift-reference-1"
BASELINE_ALL = "reference"         # score-based signals against the whole reference (the experiment, v1)
BASELINE_REAL = "reference_real"   # against its real recordings only (a model's own drift thresholds)


def _ok(meta: pd.DataFrame) -> np.ndarray:
    return meta["ok"].astype(str).str.lower().eq("true").values


def known_fake_halves(meta_asv: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Rows of the ASVspoof 2019 fakes in asv_calib + asv_val, in two halves by _stable_rank(utt_id) as in
    k4_drift.py: the first half for the reference, the second for the experiment's live traffic."""
    known = np.where(meta_asv.split.isin(["asv_calib", "asv_val"]).values
                     & meta_asv.label.eq(1).values & _ok(meta_asv))[0]
    rank = _stable_rank(meta_asv.utt_id.values[known])
    half = np.median(rank)
    return known[rank <= half], known[rank > half]


def select_reference(meta_asv: pd.DataFrame, meta_other: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Row numbers of the reference recordings: (rows in meta_other, rows in meta_asv), in the
    order k4_drift.py draws them (real recordings first, then the known fakes)."""
    real = np.where(meta_other.split.eq("drift_ref").values & _ok(meta_other))[0]
    known_ref, _ = known_fake_halves(meta_asv)
    n_kf = int(REF_N * KNOWN_FAKE)
    rng = np.random.default_rng(REF_SEED)
    rows_other = rng.choice(real, REF_N - n_kf, replace=False)
    rows_asv = rng.choice(known_ref, n_kf, replace=False)
    return rows_other, rows_asv


@dataclass
class Reference:
    utt_id: np.ndarray        # [n] str
    embedding: np.ndarray     # [n, 768] float16
    stats: np.ndarray         # [n, len(STAT_COLUMNS)] float64
    info: dict
    ref_id: str = ""          # first 12 hex digits of sha256(reference.npz); set by load()

    @property
    def real_rows(self) -> np.ndarray:
        """Rows of the real recordings: build_reference() stores them first, then the known fakes."""
        n_real = self.info.get("n_real")
        if n_real is None or not 0 < int(n_real) <= len(self.utt_id):
            raise ValueError(f"reference.json gives no usable number of real recordings (n_real {n_real!r})")
        return np.arange(int(n_real))

    def model(self, clf, threshold: float, seed: int = 0, score_baseline: str = BASELINE_ALL) -> ReferenceModel:
        """ReferenceModel for the served model: `clf` scores the reference embeddings and
        `threshold` is that model's decision threshold (policy A). With score_baseline BASELINE_REAL the
        score-based signals compare with the scores of the real recordings only; the embedding and audio
        signals always use the whole reference."""
        if score_baseline not in (BASELINE_ALL, BASELINE_REAL):
            raise ValueError(f"unknown score baseline {score_baseline!r}")
        emb = self.embedding.astype(np.float32)
        rm = ReferenceModel(emb, clf.decision_function(emb), self.stats, threshold=threshold, seed=seed)
        if score_baseline == BASELINE_REAL:
            rm.scores = rm.scores[self.real_rows]            # used by score_ks
            rm.pred_fake_rate = float((rm.scores >= threshold).mean())   # used by pred_fake_shift
        return rm

    def alarm_thresholds(self, window: int) -> dict:
        return self.info["alarm"]["thresholds"][str(window)]

    def save(self, out_dir: str | Path) -> None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        np.savez(out / "reference.npz", utt_id=self.utt_id, embedding=self.embedding, stats=self.stats)
        (out / "reference.json").write_text(json.dumps(self.info, indent=1))

    @classmethod
    def load(cls, path: str | Path) -> "Reference":
        p = Path(path)
        info = json.loads((p / "reference.json").read_text())
        if info.get("format") != FORMAT:
            raise ValueError(f"{p}: unknown reference format {info.get('format')!r}")
        ref_id = hashlib.sha256((p / "reference.npz").read_bytes()).hexdigest()[:12]
        with np.load(p / "reference.npz", allow_pickle=False) as z:
            return cls(z["utt_id"], z["embedding"], z["stats"], info, ref_id)


def build_reference(k2_dir: str | Path, k4_report: str | Path) -> Reference:
    k2 = Path(k2_dir)
    meta_asv = pd.read_csv(k2 / "meta_asv.csv", low_memory=False)
    meta_other = pd.read_csv(k2 / "meta_other.csv", low_memory=False)
    rows_other, rows_asv = select_reference(meta_asv, meta_other)
    emb_other = np.load(k2 / f"emb_other_L{LAYER}.npy", mmap_mode="r")
    emb_asv = np.load(k2 / f"emb_asv_L{LAYER}.npy", mmap_mode="r")
    for meta, emb in [(meta_asv, emb_asv), (meta_other, emb_other)]:
        assert len(meta) == len(emb), "meta and embedding rows differ"
        assert (meta.preprocess_version == PREPROCESS_VERSION).all(), "cache was made with another preprocessing"

    utt_id = np.r_[meta_other.utt_id.values[rows_other], meta_asv.utt_id.values[rows_asv]].astype(str)
    embedding = np.vstack([emb_other[rows_other], emb_asv[rows_asv]]).astype(np.float16)
    stats = np.vstack([meta_other[STAT_COLUMNS].to_numpy(float)[rows_other],
                       meta_asv[STAT_COLUMNS].to_numpy(float)[rows_asv]])
    labels = np.r_[meta_other.label.values[rows_other], meta_asv.label.values[rows_asv]]

    report = json.loads(Path(k4_report).read_text())
    if report.get("dry_run") or report.get("stream_len") is None:
        raise ValueError(f"{k4_report}: not the report of a full k4_drift run")
    thresholds = report["alarm_thresholds"]
    assert sorted(thresholds) == sorted(str(w) for w in WINDOWS), f"windows in report: {sorted(thresholds)}"

    info = {
        "format": FORMAT,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "n": int(len(utt_id)), "n_real": int((labels == 0).sum()), "n_fake": int((labels == 1).sum()),
        "selection": {"seed": REF_SEED, "known_fake_share": KNOWN_FAKE,
                      "real": "meta_other split drift_ref",
                      "fake": "meta_asv asv_calib + asv_val fakes, first half by _stable_rank(utt_id)",
                      "same_as": "experiments/interim/k4_drift.py"},
        "layer": LAYER, "preprocess_version": PREPROCESS_VERSION, "stat_columns": STAT_COLUMNS,
        "alarm": {"windows": WINDOWS, "consecutive": CONSECUTIVE, "thresholds": thresholds,
                  "calibrated_for_model": THRESHOLDS_MODEL,
                  "source": "k4_report.json alarm_thresholds (0.99 quantile over 20 no-drift streams)"},
    }
    return Reference(utt_id, embedding, stats, info)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Build the drift reference from the K2 embedding cache.")
    ap.add_argument("--k2", required=True, help="folder with meta_*.csv and emb_*_L4.npy")
    ap.add_argument("--k4-report", required=True, help="results/interim/k4/k4_report.json")
    ap.add_argument("--out", required=True, help="output folder (reference.npz, reference.json)")
    args = ap.parse_args(argv)
    ref = build_reference(args.k2, args.k4_report)
    ref.save(args.out)
    print(f"reference: {ref.info['n']} recordings ({ref.info['n_real']} real, {ref.info['n_fake']} fake) -> {args.out}")


if __name__ == "__main__":
    main()
