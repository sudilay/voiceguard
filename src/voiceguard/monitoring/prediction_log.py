"""Prediction log: what the prediction service answered, in two SQLite tables.

- `predictions`: one row per (request, model). A `model=all` response gives one row per model, all
  with the same request_id.
- `embeddings`: one row per request (request_id is the key): the encoder output, which all models
  share. Kept apart so each clip counts once in the drift signals, however many models scored it.

The service calls `log_prediction(response, embedding)` with the JSON it returns from /v1/predict.
Monitoring (/metrics, drift signals, retraining) reads the rows back with `PredictionLog.read` and
`PredictionLog.read_embeddings`, and joins the two tables on request_id when it needs both.

No audio is stored. Logging is on only when PREDICTION_LOG_PATH is set, and a logging error never
fails the request: it is reported as a log message and the prediction is returned as usual.
"""
from __future__ import annotations

import logging
import os
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ENV_PATH = "PREDICTION_LOG_PATH"
STAT_COLUMNS = ["duration_s", "silence_ratio", "rms_dbfs", "peak", "rolloff99_hz", "est_snr_db"]
COLUMNS = ["request_id", "ts", "model_id", "model_version", "score", "p_spoof", "decision",
           "threshold", "threshold_low", "latency_ms", "model_latency_ms", *STAT_COLUMNS]

_SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    request_id       TEXT NOT NULL,
    ts               TEXT NOT NULL,  -- UTC, ISO 8601 with milliseconds
    model_id         TEXT NOT NULL,
    model_version    TEXT NOT NULL,
    score            REAL NOT NULL,  -- higher = fake
    p_spoof          REAL NOT NULL,  -- sigmoid(score), not calibrated
    decision         TEXT NOT NULL,  -- real | fake | uncertain
    threshold        REAL NOT NULL,
    threshold_low    REAL,
    latency_ms       REAL,           -- whole request
    model_latency_ms REAL,           -- preprocessing + encoder + heads
    duration_s       REAL,
    silence_ratio    REAL,
    rms_dbfs         REAL,
    peak             REAL,
    rolloff99_hz     REAL,
    est_snr_db       REAL
);
CREATE INDEX IF NOT EXISTS predictions_ts ON predictions (ts);
CREATE INDEX IF NOT EXISTS predictions_request_id ON predictions (request_id);

-- No foreign key: a prediction may have no embedding (the hook was called without one).
CREATE TABLE IF NOT EXISTS embeddings (
    request_id TEXT PRIMARY KEY,     -- same value as predictions.request_id
    ts         TEXT NOT NULL,        -- same value as the request's prediction rows
    embedding  BLOB NOT NULL         -- float32 encoder output
);
CREATE INDEX IF NOT EXISTS embeddings_ts ON embeddings (ts);
"""

_logger = logging.getLogger(__name__)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


class PredictionLog:
    """SQLite file with the `predictions` and `embeddings` tables. A new connection per call, so it
    is safe to use from several threads or processes (WAL mode lets readers work while the service
    writes)."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as con:
            con.execute("PRAGMA journal_mode=WAL")
            con.executescript(_SCHEMA)

    @contextmanager
    def _connect(self):
        con = sqlite3.connect(self.path, timeout=5)
        try:
            with con:  # commit on success, roll back on error
                yield con
        finally:
            con.close()

    def write(self, response: dict, embedding=None) -> int:
        """Store one /v1/predict response (and its embedding, if given) in one transaction;
        returns the number of prediction rows written."""
        predictions = response.get("predictions") or [response]
        stats = response.get("audio_stats") or {}
        stats = {"duration_s": response.get("duration_s"), **stats}
        request_id, ts = response["request_id"], _now()
        rows = [
            (request_id, ts, p["model_id"], p["model_version"], p["score"], p["p_spoof"],
             p["decision"], p["threshold"], p.get("threshold_low"),
             response.get("latency_ms"), response.get("model_latency_ms"),
             *(stats.get(c) for c in STAT_COLUMNS))
            for p in predictions
        ]
        sql = f"INSERT INTO predictions ({', '.join(COLUMNS)}) VALUES ({', '.join('?' * len(COLUMNS))})"
        with self._connect() as con:
            con.executemany(sql, rows)
            if embedding is not None:
                con.execute("INSERT INTO embeddings (request_id, ts, embedding) VALUES (?, ?, ?)",
                            (request_id, ts, np.asarray(embedding, dtype=np.float32).tobytes()))
        return len(rows)

    def read(self, since: str | None = None, model_id: str | None = None,
             last: int | None = None) -> list[dict]:
        """Prediction rows, oldest first. `since`: only rows with ts after it (ISO string);
        `model_id`: one model; `last`: only the most recent n rows."""
        where, args = [], []
        if model_id is not None:
            where.append("model_id = ?")
            args.append(model_id)
        return self._select("predictions", "id", where, args, since, last)

    def read_embeddings(self, since: str | None = None, last: int | None = None) -> list[dict]:
        """Embedding rows (request_id, ts, embedding as a float32 array), one per request, oldest
        first. `since` and `last` work as in `read`."""
        rows = self._select("embeddings", "rowid", [], [], since, last)
        for r in rows:
            r["embedding"] = np.frombuffer(r["embedding"], dtype=np.float32)
        return rows

    def _select(self, table: str, order: str, where: list, args: list,
                since: str | None, last: int | None) -> list[dict]:
        if since is not None:
            where.append("ts > ?")
            args.append(since)
        sql = f"SELECT * FROM {table}" + (" WHERE " + " AND ".join(where) if where else "")
        sql += f" ORDER BY {order} DESC" + (" LIMIT ?" if last is not None else "")
        if last is not None:
            args.append(last)
        with self._connect() as con:
            con.row_factory = sqlite3.Row
            rows = [dict(r) for r in con.execute(sql, args)]
        return rows[::-1]


_log: PredictionLog | None = None
_lock = threading.Lock()


def get_log() -> PredictionLog | None:
    """The service-wide log, opened on first use from PREDICTION_LOG_PATH (None = logging is off)."""
    global _log
    path = os.getenv(ENV_PATH)
    if not path:
        return None
    with _lock:
        if _log is None or _log.path != Path(path):
            _log = PredictionLog(path)
        return _log


def log_prediction(response: dict, embedding=None) -> int:
    """Hook for the prediction service; returns rows written. Never raises: a failed log write must
    not turn a good prediction into an error."""
    try:
        log = get_log()
        return log.write(response, embedding) if log is not None else 0
    except Exception:
        _logger.exception("prediction log write failed (request_id=%s)", response.get("request_id"))
        return 0
