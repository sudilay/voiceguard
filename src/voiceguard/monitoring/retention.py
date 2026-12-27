"""Deleting old embeddings from the prediction log.

The architecture (docs/architecture.md, "Prediction log") keeps a request's embedding only for a fixed
period. Here that period is EMBEDDING_RETENTION_DAYS (default 30 days): an older row of the `embeddings`
table is deleted; the request's rows in `predictions` (scores, decisions, audio statistics) stay. The
drift job deletes them when it starts and then once an hour; this command does it by hand.

Two kinds of old embeddings are kept, so that deleting never changes a drift window:
- one the drift job has not yet put in a window of every size for the monitored model (for example
  after the job was stopped for a while): it is deleted once it has been;
- the newest embedding in the log: SQLite gives a new row the highest row number plus one, and the
  drift job finds new requests by their row number, so the newest row stays until a newer one arrives.
Embeddings of requests the monitored model did not score (only another model, e.g. ?model=v2) are
never read by the drift job and go after the period like the others. Deleted rows leave free pages
in the file that new rows reuse; the file does not shrink unless someone runs VACUUM.

Run from the repository root:
  python -m voiceguard.monitoring.retention --log <predictions.db> --reference data/drift_reference \\
      [--model v1] [--days 30] [--dry-run]
Env (used when the option is not given): PREDICTION_LOG_PATH, DRIFT_REFERENCE_PATH,
DRIFT_MODEL (default: DEFAULT_MODEL, else v1), EMBEDDING_RETENTION_DAYS (default 30).
"""
from __future__ import annotations

import argparse
import os
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

from .prediction_log import PredictionLog
from .reference import Reference

DEFAULT_DAYS = 30.0
ENV_DAYS = "EMBEDDING_RETENTION_DAYS"
BATCH = 1000   # rows per delete transaction, so the service's writes do not wait long

# old, not the newest row, and either already in every window of the monitored model or not scored by it
_WHERE = ("ts < ? AND rowid < (SELECT MAX(rowid) FROM embeddings) "
          "AND (rowid <= ? OR request_id NOT IN (SELECT request_id FROM predictions WHERE model_id = ?))")


def retention_days(value: str | float | None = None) -> float:
    """The retention period in days: `value`, else EMBEDDING_RETENTION_DAYS, else 30; never negative."""
    days = float(os.getenv(ENV_DAYS, DEFAULT_DAYS) if value is None else value)
    if not days >= 0:
        raise ValueError(f"the embedding retention must be 0 days or more, not {days}")
    return days


def windowed_rowid(con: sqlite3.Connection, model_id: str, reference_id: str, windows) -> int:
    """Highest embedding row number up to which the drift job has put every request of `model_id`
    in a window of every size (0 while some size has no window yet)."""
    if not con.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'drift_windows'").fetchone():
        return 0
    marks = [con.execute("SELECT MAX(last_rowid) FROM drift_windows WHERE model_id = ? AND reference_id = ? "
                         "AND window_size = ?", (model_id, reference_id, int(w))).fetchone()[0] or 0
             for w in windows]
    return min(marks) if marks else 0


def delete_old_embeddings(log_path: str | Path, model_id: str, reference_id: str, windows,
                          days: float = DEFAULT_DAYS, now: datetime | None = None, dry_run: bool = False,
                          batch: int = BATCH) -> int:
    """Deletes the embeddings older than `days` that the drift job no longer needs (see the module
    docstring); returns how many (with `dry_run`: how many it would delete, deleting nothing)."""
    days = retention_days(days)
    now = now or datetime.now(timezone.utc)
    if now.tzinfo is None:
        raise ValueError("now must carry a time zone (the log's times are UTC)")
    cutoff = (now - timedelta(days=days)).astimezone(timezone.utc).isoformat(timespec="milliseconds")
    PredictionLog(log_path)   # creates the tables if the service has not written yet
    con = sqlite3.connect(log_path, timeout=30)
    try:
        args = (cutoff, windowed_rowid(con, model_id, reference_id, windows), model_id)
        if dry_run:
            return con.execute(f"SELECT COUNT(*) FROM embeddings WHERE {_WHERE}", args).fetchone()[0]
        total = 0
        while True:
            with con:
                n = con.execute(f"DELETE FROM embeddings WHERE rowid IN "
                                f"(SELECT rowid FROM embeddings WHERE {_WHERE} ORDER BY rowid LIMIT ?)",
                                (*args, batch)).rowcount
            total += n
            if n < batch:
                return total
    finally:
        con.close()


def main(argv=None):
    ap = argparse.ArgumentParser(description="Delete the embeddings older than the retention period from the "
                                             "prediction log (the drift job does this once an hour).")
    ap.add_argument("--log", default=os.getenv("PREDICTION_LOG_PATH"))
    ap.add_argument("--reference", default=os.getenv("DRIFT_REFERENCE_PATH"))
    ap.add_argument("--model", default=os.getenv("DRIFT_MODEL", os.getenv("DEFAULT_MODEL", "v1")),
                    help="the model the drift job monitors")
    ap.add_argument("--days", type=float, default=None, help=f"retention in days (default: {ENV_DAYS}, else 30)")
    ap.add_argument("--dry-run", action="store_true", help="only count")
    args = ap.parse_args(argv)
    if not args.log or not args.reference:
        ap.error("--log and --reference (or PREDICTION_LOG_PATH and DRIFT_REFERENCE_PATH) are required")
    ref = Reference.load(args.reference)
    days = retention_days(args.days)
    n = delete_old_embeddings(args.log, args.model, ref.ref_id, ref.info["alarm"]["windows"], days,
                              dry_run=args.dry_run)
    print(f"{'would delete' if args.dry_run else 'deleted'} {n} embeddings older than {days:g} days")


if __name__ == "__main__":
    main()
