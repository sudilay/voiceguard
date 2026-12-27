"""Retraining, step 5: a human approves the model the team serves next, or a rollback.

Running this command is the approval. It checks the model, records who approved it and why in the
prediction log (table promotions) and prints what to do next. It does not change .env and serves nothing:
the served model is DEFAULT_MODEL in .env, which a service reads when it starts, so after an approval
  1. set DEFAULT_MODEL=<model> in .env
  2. docker compose up -d
The exporter publishes the newest approval; the alert ServedModelNotApproved fires while the API serves
another model than the newest approved one (before the first approval: the first model, v1).

A promotion needs, for the model:
- its folder under the models folder, with the encoder layer and preprocessing of the embeddings;
- acceptance rules (voiceguard.monitoring.acceptance) passed against the model served now;
- a review (voiceguard.monitoring.review, --trigger candidate) of this model version on the current check
  set; if that review found a gap, --despite-gap is needed.
A rollback goes back to a model that was served before (or the first model) without these checks, so that
it is always possible.

Run from the repository root:
  python -m voiceguard.monitoring.promote --model v4 --approved-by <name> --reason "..." \\
      --log <predictions.db> --checkset data/review_checkset --models models [--served v1] [--despite-gap]
  python -m voiceguard.monitoring.promote --model v1 --rollback --approved-by <name> --reason "..." --log ...
Env (used when the option is not given): PREDICTION_LOG_PATH, REVIEW_CHECKSET_PATH, MODELS_ROOT,
DEFAULT_MODEL (the served model; else v1).
"""
from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path

from voiceguard.preprocess import PREPROCESS_VERSION

from .checkset import CheckSet
from .prediction_log import PredictionLog
from .retrain import LAYER, model_dir

FIRST_MODEL = "v1"          # served before any approval was recorded
KINDS = ("promote", "rollback")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS promotions (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    approved_at   TEXT NOT NULL,   -- UTC
    kind          TEXT NOT NULL,   -- promote | rollback
    from_model    TEXT NOT NULL,   -- served when the approval was given (DEFAULT_MODEL)
    to_model      TEXT NOT NULL,
    to_version    TEXT NOT NULL,   -- "version" in the model's config.json
    approved_by   TEXT NOT NULL,
    reason        TEXT NOT NULL,
    acceptance    TEXT,            -- promote: JSON R1-R4, accepted, champion, checked_at
    review_id     INTEGER,         -- promote: the review of the model this approval relies on
    despite_gap   INTEGER NOT NULL DEFAULT 0   -- 1: approved although that review found a gap
);
"""


def model_config(models_root: str | Path, model_id: str) -> dict:
    """config.json of a model the services can load; ValueError otherwise."""
    d = model_dir(models_root, model_id)
    if not (d / "config.json").is_file() or not (d / "model.joblib").is_file():
        raise ValueError(f"{model_id}: no model in {d} (config.json and model.joblib)")
    cfg = json.loads((d / "config.json").read_text())
    if int(cfg.get("layer", -1)) != LAYER or cfg.get("preprocess_version") != PREPROCESS_VERSION:
        raise ValueError(f"{model_id} (layer {cfg.get('layer')}, {cfg.get('preprocess_version')}) does not match the "
                         f"services (layer {LAYER}, {PREPROCESS_VERSION})")
    return cfg


def _read(log_path: str | Path, sql: str, args=()) -> list:
    """Rows of a query on the log, read-only; [] if the log or the table does not exist yet."""
    p = Path(log_path)
    if not p.is_file():
        return []
    con = sqlite3.connect(p.resolve().as_uri() + "?mode=ro", uri=True, timeout=5)
    try:
        return con.execute(sql, args).fetchall()
    except sqlite3.OperationalError as e:
        if "no such table" in str(e):
            return []
        raise
    finally:
        con.close()


def served_before(log_path: str | Path) -> set[str]:
    """Models that were served at some time: the first model and every model of a recorded approval."""
    rows = _read(log_path, "SELECT from_model, to_model FROM promotions")
    return {FIRST_MODEL, *(m for r in rows for m in r)}


def check_promotion(models_root, model_id: str, served: str, log_path, checkset_id: str,
                    despite_gap: bool = False) -> dict:
    """{"acceptance": ..., "review_id": ...} if `model_id` may replace `served`; ValueError with the reason if not."""
    if model_id == served:
        raise ValueError(f"{model_id} is already the served model")
    cfg = model_config(models_root, model_id)
    acc = cfg.get("acceptance")
    if not isinstance(acc, dict) or "champion" not in acc:
        raise ValueError(f"{model_id}: no acceptance check in its config.json; run voiceguard.monitoring.acceptance "
                         f"--candidate {model_id} --champion {served}")
    if not acc.get("accepted"):
        failed = [r for r in ("R1", "R2", "R3", "R4") if not acc.get(r)]
        raise ValueError(f"{model_id} failed the acceptance rules ({', '.join(failed)}) against {acc['champion']}")
    if acc["champion"] != served:
        raise ValueError(f"{model_id} was accepted against {acc['champion']}, but {served} is served now; run "
                         f"voiceguard.monitoring.acceptance --candidate {model_id} --champion {served} again")
    rows = _read(log_path, "SELECT id, checkset_id, decision, gap_tools FROM reviews WHERE model_id = ? "
                           "AND model_version = ? ORDER BY id DESC LIMIT 1", (model_id, cfg["version"]))
    if not rows:
        raise ValueError(f"{model_id} ({cfg['version']}) has no review; run voiceguard.monitoring.review --model "
                         f"{model_id} --trigger candidate")
    review_id, review_set, decision, gap_tools = rows[0]
    if review_set != checkset_id:
        raise ValueError(f"the newest review of {model_id} (review {review_id}) used check set {review_set}, not the "
                         f"current one ({checkset_id}); review it again")
    if decision == "retrain" and not despite_gap:
        raise ValueError(f"review {review_id} of {model_id} found a gap ({gap_tools}); approve it anyway only with "
                         "--despite-gap")
    return {"acceptance": {k: acc.get(k) for k in ("R1", "R2", "R3", "R4", "accepted", "champion", "checked_at")},
            "review_id": int(review_id), "review_decision": decision}


def check_rollback(models_root, model_id: str, served: str, log_path) -> None:
    if model_id == served:
        raise ValueError(f"{model_id} is already the served model")
    before = served_before(log_path)
    if model_id not in before:
        raise ValueError(f"{model_id} was never served (served before: {', '.join(sorted(before))}); a model that was "
                         "not served is promoted, not rolled back to")
    model_config(models_root, model_id)      # the services must be able to load it


def record(log_path, kind: str, from_model: str, to_model: str, to_version: str, approved_by: str, reason: str,
           checked: dict | None = None, despite_gap: bool = False) -> int:
    """Writes one approval to the `promotions` table; returns its id."""
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}, not {kind!r}")
    if not approved_by.strip() or not reason.strip():
        raise ValueError("an approval needs who approved it and why (--approved-by, --reason)")
    PredictionLog(log_path)   # creates the log tables if the service has not written yet
    con = sqlite3.connect(log_path, timeout=30)
    try:
        con.executescript(_SCHEMA)
        with con:
            cur = con.execute(
                "INSERT INTO promotions (approved_at, kind, from_model, to_model, to_version, approved_by, reason, "
                "acceptance, review_id, despite_gap) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (datetime.now(timezone.utc).isoformat(timespec="seconds"), kind, from_model, to_model, to_version,
                 approved_by.strip(), reason.strip(), json.dumps(checked["acceptance"]) if checked else None,
                 checked["review_id"] if checked else None, int(despite_gap)))
        return int(cur.lastrowid)
    finally:
        con.close()


def main(argv=None):
    ap = argparse.ArgumentParser(description="Approve the model to serve next (retraining, step 5), or a rollback. "
                                             "It records the approval; serving it is DEFAULT_MODEL in .env.")
    ap.add_argument("--model", required=True, help="the model to serve, e.g. v4")
    ap.add_argument("--approved-by", required=True, help="who approves it")
    ap.add_argument("--reason", required=True, help="why, e.g. which review found the gap")
    ap.add_argument("--rollback", action="store_true", help="go back to a model that was served before")
    ap.add_argument("--despite-gap", action="store_true", help="approve although its review found a gap")
    ap.add_argument("--served", default=os.getenv("DEFAULT_MODEL", FIRST_MODEL),
                    help="the model served now (default: DEFAULT_MODEL)")
    ap.add_argument("--models", default=os.getenv("MODELS_ROOT", "models"))
    ap.add_argument("--checkset", default=os.getenv("REVIEW_CHECKSET_PATH"))
    ap.add_argument("--log", default=os.getenv("PREDICTION_LOG_PATH"))
    args = ap.parse_args(argv)
    if not args.log:
        ap.error("--log (or PREDICTION_LOG_PATH) is required: the approval is recorded there")
    try:
        if args.rollback:
            check_rollback(args.models, args.model, args.served, args.log)
            checked = None
        else:
            if not args.checkset:
                ap.error("--checkset (or REVIEW_CHECKSET_PATH) is required for a promotion")
            checked = check_promotion(args.models, args.model, args.served, args.log,
                                      CheckSet.load(args.checkset).set_id, args.despite_gap)
    except ValueError as e:
        print(f"not approved: {e}", file=sys.stderr)
        raise SystemExit(1)
    kind = "rollback" if args.rollback else "promote"
    version = model_config(args.models, args.model)["version"]
    rid = record(args.log, kind, args.served, args.model, version, args.approved_by, args.reason, checked,
                 args.despite_gap)
    print(f"approved ({kind} {args.served} -> {args.model}, {version}) by {args.approved_by.strip()}: "
          f"recorded as promotion {rid} in {args.log}")
    if checked:
        print(f"acceptance against {checked['acceptance']['champion']}: passed; review {checked['review_id']}: "
              f"{checked['review_decision']}" + (" (approved despite the gap)" if args.despite_gap else ""))
    print(f"to serve it: set DEFAULT_MODEL={args.model} in .env, then run: docker compose up -d")


if __name__ == "__main__":
    main()
