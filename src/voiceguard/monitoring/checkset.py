"""Review check set: labeled recordings we made or chose, on which a review checks the served model.

A review never labels traffic: a realistic fake cannot be told from real speech by ear. It scores this
set instead, whose labels are known (see monitoring/README.md, "Review"). Groups, from the K2 cache and
only from validation splits, which no model is trained on and no threshold is chosen on:

- old-type fakes (tool "asvspoof2019"): the ASVspoof 2019 LA fakes of asv_val (attacks A01-A06, the
  attack types of the training data), against the asv_val real recordings;
- one group per TTS tool of our own batches ("piper", "kokoro"): the lib_val fakes, against the lib_val
  real LibriSpeech recordings, whose sentences they read. Their voices were used in training (lib_val
  has only seen voices); the unseen voices are in lib_test, which no decision may use.

For a tool the served model has never been trained on, the review is an independent check. After a
retraining it is not: the model has not seen these recordings, but it has been trained on their voices
(lib_val has only the training voices; unseen voices are only in lib_test). The review then measures only
seen voices (v2's EER in the K5 report: about 5 on seen voices, 16-26 on unseen ones in lib_test) and
repeats the acceptance rules (R1-R3), which use the same validation recordings. The fix needs new data:
fakes of voices in neither training nor lib_test, for the review only (see monitoring/README.md).

Recordings that are also in the drift reference are left out. Only embeddings (layer 4, float16, as in
the K2 cache) and labels are stored; the reviewed model scores them when the review runs.

Build it from the K2 cache (run from the repository root):
  python -m voiceguard.monitoring.checkset --k2 data/voiceguard_embeddings_k2 \\
      --reference data/drift_reference --out data/review_checkset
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

from voiceguard.preprocess import PREPROCESS_VERSION

from .reference import Reference, _ok

LAYER = 4
FORMAT = "review-checkset-1"
OLD_TOOL = "asvspoof2019"
TTS_TOOLS = ["piper", "kokoro"]
# tool -> (where its fakes come from, the group of real recordings it is compared with)
TOOLS = {OLD_TOOL: ("meta_asv split asv_val, label 1 (attacks A01-A06)", "asv_real"),
         **{t: (f"meta_other split lib_val, generator {t} (own batch, voices seen in training)", "lib_real")
            for t in TTS_TOOLS}}
REALS = {"asv_real": "meta_asv split asv_val, label 0", "lib_real": "meta_other split lib_val, LibriSpeech, label 0"}


def select_checkset(meta_asv: pd.DataFrame, meta_other: pd.DataFrame, exclude=()) -> list[tuple[str, str, np.ndarray]]:
    """[(part, group, row numbers)], part = "asv" or "other"; `exclude`: utterance ids left out
    (the drift reference's)."""
    exclude = set(exclude)
    asv_ok = _ok(meta_asv) & meta_asv.split.eq("asv_val").values & ~meta_asv.utt_id.isin(exclude).values
    oth_ok = _ok(meta_other) & meta_other.split.eq("lib_val").values & ~meta_other.utt_id.isin(exclude).values
    out = [("asv", OLD_TOOL, np.where(asv_ok & meta_asv.label.eq(1).values)[0]),
           ("asv", "asv_real", np.where(asv_ok & meta_asv.label.eq(0).values)[0])]
    for t in TTS_TOOLS:
        out.append(("other", t, np.where(oth_ok & meta_other.label.eq(1).values & meta_other.generator.eq(t).values)[0]))
    out.append(("other", "lib_real", np.where(oth_ok & meta_other.label.eq(0).values
                                              & meta_other.source.eq("librispeech_clean").values)[0]))
    return out


@dataclass
class CheckSet:
    utt_id: np.ndarray        # [n] str
    embedding: np.ndarray     # [n, 768] float16
    label: np.ndarray         # [n] int, 1 = fake
    group: np.ndarray         # [n] str: a tool name for fakes, a real group (asv_real, lib_real) for real ones
    info: dict
    set_id: str = ""          # content_id() of the set; set by load()

    @property
    def tools(self) -> list[str]:
        """Tools in the set, the old-type fakes first."""
        return list(self.info["tools"])

    def rows(self, tool: str) -> tuple[np.ndarray, np.ndarray]:
        """(rows of the tool's fakes, rows of the real recordings it is compared with)."""
        if tool not in self.info["tools"]:
            raise KeyError(f"tool {tool!r} is not in the check set (tools: {', '.join(self.tools)})")
        real = self.info["tools"][tool]["real"]
        return np.where(self.group == tool)[0], np.where(self.group == real)[0]

    def save(self, out_dir: str | Path) -> None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        np.savez(out / "checkset.npz", utt_id=self.utt_id, embedding=self.embedding, label=self.label, group=self.group)
        (out / "checkset.json").write_text(json.dumps(self.info, indent=1))

    @classmethod
    def load(cls, path: str | Path) -> "CheckSet":
        p = Path(path)
        info = json.loads((p / "checkset.json").read_text())
        if info.get("format") != FORMAT:
            raise ValueError(f"{p}: unknown check set format {info.get('format')!r}")
        with np.load(p / "checkset.npz", allow_pickle=False) as z:
            cs = cls(z["utt_id"], z["embedding"], z["label"], z["group"], info)
        cs.set_id = content_id(cs)
        return cs


def content_id(cs: CheckSet) -> str:
    """First 12 hex digits of a sha256 over the set's contents and its info (without "created"): the
    same for the same data on any platform, and changed by any change of the data or of the info."""
    h = hashlib.sha256()
    for a in (cs.utt_id, cs.group):
        h.update("\x1f".join(np.asarray(a).astype(str).tolist()).encode("utf-8") + b"\x1e")
    for a in (np.asarray(cs.embedding, dtype="<f2"), np.asarray(cs.label, dtype="<i8")):
        a = np.ascontiguousarray(a)
        h.update(f"{a.dtype.str}{a.shape}".encode() + a.tobytes())
    h.update(json.dumps({k: v for k, v in cs.info.items() if k != "created"}, sort_keys=True).encode("utf-8"))
    return h.hexdigest()[:12]


def build_checkset(k2_dir: str | Path, reference_path: str | Path) -> CheckSet:
    k2 = Path(k2_dir)
    meta = {"asv": pd.read_csv(k2 / "meta_asv.csv", low_memory=False),
            "other": pd.read_csv(k2 / "meta_other.csv", low_memory=False)}
    emb = {part: np.load(k2 / f"emb_{part}_L{LAYER}.npy", mmap_mode="r") for part in meta}
    for part in meta:
        assert len(meta[part]) == len(emb[part]), "meta and embedding rows differ"
        assert (meta[part].preprocess_version == PREPROCESS_VERSION).all(), "cache was made with another preprocessing"
    ref = Reference.load(reference_path)
    selection = select_checkset(meta["asv"], meta["other"], exclude=ref.utt_id)
    utt_id, embedding, label, group, counts = [], [], [], [], {}
    for part, g, rows in selection:
        utt_id.append(meta[part].utt_id.values[rows].astype(str))
        embedding.append(np.asarray(emb[part][rows], dtype=np.float16))
        label.append(meta[part].label.values[rows].astype(int))
        group.append(np.full(len(rows), g))
        counts[g] = int(len(rows))
    everything = select_checkset(meta["asv"], meta["other"])
    n_excluded = sum(len(a) - len(b) for (_, _, a), (_, _, b) in zip(everything, selection))
    info = {
        "format": FORMAT,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "layer": LAYER, "preprocess_version": PREPROCESS_VERSION,
        "old_tool": OLD_TOOL,
        "tools": {t: {"fakes": src, "real": real, "n_fake": counts[t], "n_real": counts[real]}
                  for t, (src, real) in TOOLS.items()},
        "reals": REALS,
        "excluded": {"why": "also in the drift reference", "reference_id": ref.ref_id, "n": n_excluded},
    }
    # str arrays, not object arrays: load() reads the file without pickle
    return CheckSet(np.concatenate(utt_id).astype(str), np.vstack(embedding), np.concatenate(label),
                    np.concatenate(group).astype(str), info)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Build the review check set from the K2 embedding cache.")
    ap.add_argument("--k2", required=True, help="folder with meta_*.csv and emb_*_L4.npy")
    ap.add_argument("--reference", required=True, help="drift reference folder (its recordings are left out)")
    ap.add_argument("--out", required=True, help="output folder (checkset.npz, checkset.json)")
    args = ap.parse_args(argv)
    cs = build_checkset(args.k2, args.reference)
    cs.save(args.out)
    print(json.dumps({t: (v["n_fake"], v["n_real"]) for t, v in cs.info["tools"].items()}),
          f"left out (in the drift reference): {cs.info['excluded']['n']} -> {args.out}")


if __name__ == "__main__":
    main()
