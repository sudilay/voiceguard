"""Review: checks the served model on the labeled check set (voiceguard.monitoring.checkset).

A review starts after a drift alarm, or when the team learns of a new TTS tool and adds fakes from it to
the check set. It does not look at traffic (its labels are unknown) and changes nothing: it scores the
check set with the model and records the result in the `reviews` table of the prediction log's file.

For the old-type fakes and for each TTS tool the team knows of:
- EER (in %): how well the model tells the tool's fakes from real speech, whatever the threshold;
- caught: share of the tool's fakes at or above the model's current threshold (policy A), and
  false_alarms: share of the matching real recordings at or above it. For information only.
Each checked tool needs at least MIN_SAMPLES fakes and as many real recordings: on a smaller batch the
EER is too noisy for the GAP_POINTS rule, and the review refuses to run.

Decision: a tool whose EER is at least GAP_POINTS worse than the old-type fakes' EER is a gap ->
"retrain"; no such tool -> "none". The threshold of a retrained model is chosen when it is trained,
and acceptance rules decide whether it is served; neither is part of the review.

`tools` is the TTS tools the team knows of at the time (default: every tool in the check set; an empty
list: none); the old-type fakes are always included. The result depends only on the model, the check
set and the list of known tools, so a review is rerun only when one of them has changed.

The served model is the API's DEFAULT_MODEL (set in .env). With a prediction log, the review warns when
most of the log's last MODEL_CHECK_N predictions come from another model than the one it reviews; not with
--trigger candidate, the review of a retrained model that is not served yet (it passed the acceptance rules,
voiceguard.monitoring.acceptance).

Run from the repository root:
  python -m voiceguard.monitoring.review --checkset data/review_checkset --models models \\
      [--model v1] [--tools piper,kokoro] [--trigger manual|drift-alarm|new-tool|candidate] [--note ...] [--log <db>]
Env (used when the option is not given): REVIEW_CHECKSET_PATH, MODELS_ROOT, DEFAULT_MODEL (else v1),
PREDICTION_LOG_PATH. No log (or --log ""): the result is printed, not recorded.
"""
from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np

from voiceguard.metrics import eer

from .checkset import CheckSet
from .prediction_log import PredictionLog

GAP_POINTS = 10.0
MIN_SAMPLES = 100     # fakes, and real recordings, per checked tool
MODEL_CHECK_N = 200   # logged predictions the served-model warning looks at
TRIGGERS = ("manual", "drift-alarm", "new-tool", "candidate")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS reviews (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    reviewed_at   TEXT NOT NULL,   -- UTC
    model_id      TEXT NOT NULL,
    model_version TEXT NOT NULL,
    checkset_id   TEXT NOT NULL,   -- CheckSet.set_id
    trigger       TEXT NOT NULL,   -- manual | drift-alarm | new-tool | candidate
    note          TEXT,            -- e.g. which alarm, or which tool was added
    tools         TEXT NOT NULL,   -- tools checked, old-type fakes first (comma-separated)
    decision      TEXT NOT NULL,   -- retrain | none
    gap_tools     TEXT NOT NULL,   -- tools with an EER gap (comma-separated)
    result        TEXT NOT NULL    -- JSON: per tool n_fake, n_real, eer, caught, false_alarms; gap_points
);
"""


def load_model(models_root: str | Path, model_id: str, checkset: CheckSet):
    """(classifier, config) of a model; refuses a model whose encoder layer or preprocessing differs
    from the check set's embeddings."""
    d = Path(models_root) / model_id
    cfg = json.loads((d / "config.json").read_text())
    if int(cfg["layer"]) != checkset.info["layer"] or cfg["preprocess_version"] != checkset.info["preprocess_version"]:
        raise ValueError(f"{model_id} (layer {cfg['layer']}, {cfg['preprocess_version']}) does not match the check set "
                         f"(layer {checkset.info['layer']}, {checkset.info['preprocess_version']})")
    return joblib.load(d / "model.joblib"), cfg


def review(checkset: CheckSet, clf, threshold: float, tools=None) -> dict:
    """Scores the check set with `clf`; per tool EER, caught and false_alarms (in %), and the decision."""
    old = checkset.info["old_tool"]
    known = [t for t in checkset.tools if t != old] if tools is None else list(dict.fromkeys(tools))
    for t in known:
        checkset.rows(t)                      # unknown tool -> KeyError
    if old in known:
        known.remove(old)
    for t in [old, *known]:
        fake, real = checkset.rows(t)
        if min(len(fake), len(real)) < MIN_SAMPLES:
            raise ValueError(f"{t}: {len(fake)} fakes and {len(real)} real recordings in the check set; "
                             f"a review needs at least {MIN_SAMPLES} of each")
    scores = clf.decision_function(checkset.embedding.astype(np.float32))
    per_tool = {}
    for t in [old, *known]:
        fake, real = checkset.rows(t)
        s = np.r_[scores[real], scores[fake]]
        y = np.r_[np.zeros(len(real), int), np.ones(len(fake), int)]
        per_tool[t] = {"n_fake": int(len(fake)), "n_real": int(len(real)), "eer": eer(y, s)[0],
                       "caught": float((scores[fake] >= threshold).mean() * 100),
                       "false_alarms": float((scores[real] >= threshold).mean() * 100)}
    gap = [t for t in known if per_tool[t]["eer"] - per_tool[old]["eer"] >= GAP_POINTS]
    return {"tools": per_tool, "old_tool": old, "gap_points": GAP_POINTS, "threshold": float(threshold),
            "gap_tools": gap, "decision": "retrain" if gap else "none"}


def record(log_path: str | Path, model_id: str, model_version: str, checkset_id: str, trigger: str,
           result: dict, note: str | None = None) -> int:
    """Writes one review to the `reviews` table; returns its id."""
    if trigger not in TRIGGERS:
        raise ValueError(f"trigger must be one of {TRIGGERS}, not {trigger!r}")
    PredictionLog(log_path)   # creates the log tables if the service has not written yet
    con = sqlite3.connect(log_path, timeout=30)
    try:
        con.executescript(_SCHEMA)
        with con:
            cur = con.execute(
                "INSERT INTO reviews (reviewed_at, model_id, model_version, checkset_id, trigger, note, tools, "
                "decision, gap_tools, result) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (datetime.now(timezone.utc).isoformat(timespec="seconds"), model_id, model_version, checkset_id,
                 trigger, note, ",".join(result["tools"]), result["decision"], ",".join(result["gap_tools"]),
                 json.dumps({k: result[k] for k in ("tools", "gap_points", "threshold")})))
        return int(cur.lastrowid)
    finally:
        con.close()


def served_model_warning(log_path: str | Path, model_id: str) -> str | None:
    """A warning if most of the log's last MODEL_CHECK_N predictions come from another model; None if
    `model_id` is (one of) the most frequent, or the log has no predictions. Reads the file read-only."""
    p = Path(log_path)
    if not p.is_file():
        return None
    con = sqlite3.connect(p.resolve().as_uri() + "?mode=ro", uri=True, timeout=5)
    try:
        if con.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'predictions'").fetchone() is None:
            return None
        counts = dict(con.execute("SELECT model_id, COUNT(*) FROM (SELECT model_id FROM predictions "
                                  "ORDER BY id DESC LIMIT ?) GROUP BY model_id", (MODEL_CHECK_N,)).fetchall())
    finally:
        con.close()
    if not counts or counts.get(model_id, 0) == max(counts.values()):
        return None
    top = max(counts, key=counts.get)
    return (f"warning: reviewing {model_id}, but {counts[top]} of the last {sum(counts.values())} logged predictions "
            f"come from {top} ({counts.get(model_id, 0)} from {model_id}). The served model is DEFAULT_MODEL in .env "
            f"(see monitoring/README.md, \"Review\").")


def _table(result: dict) -> str:
    lines = [f"{'tool':14s} {'EER %':>7s} {'caught %':>9s} {'false alarms %':>15s} {'n fake':>7s} {'n real':>7s}"]
    for t, r in result["tools"].items():
        mark = "  <- gap" if t in result["gap_tools"] else ""
        lines.append(f"{t:14s} {r['eer']:7.1f} {r['caught']:9.1f} {r['false_alarms']:15.1f} "
                     f"{r['n_fake']:7d} {r['n_real']:7d}{mark}")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Check the served model on the review check set.")
    ap.add_argument("--checkset", default=os.getenv("REVIEW_CHECKSET_PATH"))
    ap.add_argument("--models", default=os.getenv("MODELS_ROOT", "models"))
    ap.add_argument("--model", default=os.getenv("DEFAULT_MODEL", "v1"))
    ap.add_argument("--tools", help="TTS tools the team knows of, comma-separated (default: all in the check set; "
                                    "'' : none)")
    ap.add_argument("--trigger", default="manual", choices=TRIGGERS)
    ap.add_argument("--note", help="e.g. which drift alarm, or which tool was added")
    ap.add_argument("--log", default=os.getenv("PREDICTION_LOG_PATH"),
                    help="prediction log to record the review in; '' to only print")
    args = ap.parse_args(argv)
    if not args.checkset:
        ap.error("--checkset (or REVIEW_CHECKSET_PATH) is required")
    # scikit-learn 1.6.1 passes an option newer scipy no longer knows (verbosity only)
    warnings.filterwarnings("ignore", message="Unknown solver options: iprint")
    cs = CheckSet.load(args.checkset)
    clf, cfg = load_model(args.models, args.model, cs)
    tools = None if args.tools is None else [t.strip() for t in args.tools.split(",") if t.strip()]
    # a candidate is not served yet, so the log's predictions always come from another model
    if args.log and args.trigger != "candidate" and (warning := served_model_warning(args.log, args.model)):
        print(warning, file=sys.stderr)
    result = review(cs, clf, float(cfg["thresholds"]["policy_A_1pct_fpr_on_asv_calib"]), tools)
    print(f"model {args.model} ({cfg.get('version', '?')}), threshold {result['threshold']:.2f}, "
          f"check set {cs.set_id}\n{_table(result)}")
    print(f"decision: {result['decision']}" + (f" (gap: {', '.join(result['gap_tools'])}; EER at least "
                                              f"{GAP_POINTS:g} points worse than {result['old_tool']})"
                                              if result["gap_tools"] else ""))
    if args.log:
        rid = record(args.log, args.model, cfg.get("version", "?"), cs.set_id, args.trigger, result, args.note)
        print(f"recorded as review {rid} in {args.log}")
    else:
        print("not recorded (no --log / PREDICTION_LOG_PATH)")


if __name__ == "__main__":
    main()
