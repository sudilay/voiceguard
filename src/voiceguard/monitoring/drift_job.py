"""Drift job: label-free drift signals on windows of the prediction log, and alarms.

Every `interval` seconds the job reads the requests logged since its last window, cuts them into
consecutive, non-overlapping windows of 200 and of 400 requests, compares each full window with the
fixed drift reference (voiceguard.monitoring.reference) on the five signals of voiceguard.drift,
and writes one row per window to `drift_windows`. A signal that exceeds its alarm threshold in 2
windows in a row raises an alarm, written to `drift_alarms`; the counter then starts again, as in
the interim drift experiment (experiments/interim/k4_drift.py). Both tables are in the prediction
log's SQLite file. An incomplete window waits for the next run.

The job only measures and records: it never changes a model or starts retraining. It also deletes
the embeddings older than EMBEDDING_RETENTION_DAYS (default 30) when it starts and then once an hour,
keeping those it has not put in a window yet (voiceguard.monitoring.retention).

Which requests count: those scored by the monitored model (the served one, DEFAULT_MODEL), in the
order they were logged. The logged score is used; nothing is scored again. A request scored only by
another model (e.g. ?model=v2) is skipped. Windows are counted per (monitored model, reference): a
new model or a new reference starts again at window 0.

The reference's alarm thresholds were calibrated for one model (v1, in the interim drift experiment).
Three signals only look at embeddings and audio statistics, so their thresholds hold for every model.
The two score-based signals (score_ks, pred_fake_shift) of another model use the thresholds in that
model's config.json (field drift_calibration, written by voiceguard.monitoring.drift_calibrate) when
they were calibrated for this reference; without them the two are still recorded but cannot raise an
alarm. With its own thresholds a model's score-based signals compare with the reference's real
recordings only, as they were calibrated (see voiceguard.monitoring.reference, BASELINE_REAL).

Window i uses seed i for the c2st signal, like the experiment's seed-0 streams, so replaying such a
stream through the log gives the experiment's numbers.

Run from the repository root:
  python -m voiceguard.monitoring.drift_job --log <predictions.db> --reference data/drift_reference \\
      --models models [--model v1] [--interval 30 | --once] [--embedding-retention-days 30]
Env (used when the option is not given): PREDICTION_LOG_PATH, DRIFT_REFERENCE_PATH, MODELS_ROOT,
DRIFT_MODEL (default: DEFAULT_MODEL, else v1), DRIFT_INTERVAL_S (default 30), EMBEDDING_RETENTION_DAYS.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sqlite3
import time
import warnings
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np

from voiceguard.drift import SIGNALS, STAT_COLUMNS, ReferenceModel, alarm_events

from .prediction_log import PredictionLog
from .reference import BASELINE_REAL, Reference
from .retention import delete_old_embeddings, retention_days

SCORE_SIGNALS = {"score_ks", "pred_fake_shift"}
CALIBRATION_KEY = "drift_calibration"   # config.json field written by voiceguard.monitoring.drift_calibrate
DECISION_THRESHOLD = "policy_A_1pct_fpr_on_asv_calib"
RETENTION_INTERVAL_S = 3600   # how often old embeddings are deleted

_SCHEMA = f"""
CREATE TABLE IF NOT EXISTS drift_windows (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    computed_at  TEXT NOT NULL,     -- UTC, when the job wrote the row
    model_id     TEXT NOT NULL,     -- monitored model
    reference_id TEXT NOT NULL,     -- Reference.ref_id
    window_size  INTEGER NOT NULL,  -- requests per window (200, 400)
    window_index INTEGER NOT NULL,  -- 0, 1, 2 ... per (model_id, reference_id, window_size)
    n_requests   INTEGER NOT NULL,  -- requests counted up to the end of this window
    first_ts     TEXT NOT NULL,     -- log time of the first and the last request of the window
    last_ts      TEXT NOT NULL,
    last_rowid   INTEGER NOT NULL,  -- embeddings.rowid of the last request of the window
    {", ".join(f"{s} REAL NOT NULL" for s in SIGNALS)},
    over         TEXT NOT NULL,     -- signals above their alarm threshold, comma-separated
    UNIQUE (model_id, reference_id, window_size, window_index)
);
CREATE TABLE IF NOT EXISTS drift_alarms (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    raised_at    TEXT NOT NULL,     -- UTC, when the job wrote the alarm
    model_id     TEXT NOT NULL,
    reference_id TEXT NOT NULL,
    window_size  INTEGER NOT NULL,
    signal       TEXT NOT NULL,
    window_index INTEGER NOT NULL,  -- window that completed the run of consecutive exceedances
    n_requests   INTEGER NOT NULL,
    last_ts      TEXT NOT NULL,     -- log time of the last request of that window
    value        REAL NOT NULL,
    threshold    REAL NOT NULL,
    UNIQUE (model_id, reference_id, window_size, signal, window_index)
);
"""

_logger = logging.getLogger(__name__)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def requests_sql(select: str) -> str:
    """SELECT over the requests the job counts for a model (parameter 1) after an embeddings.rowid
    (parameter 2): scored by that model, with an embedding and every statistic."""
    return (f"SELECT {select} FROM embeddings e JOIN predictions p ON p.request_id = e.request_id "
            f"WHERE p.model_id = ? AND e.rowid > ? AND {' AND '.join(f'p.{c} IS NOT NULL' for c in STAT_COLUMNS)}")


@dataclass
class Monitor:
    """Everything that stays fixed while the job runs: monitored model, reference, thresholds."""
    model_id: str
    reference_id: str
    reference: ReferenceModel
    thresholds: dict      # window size -> signal -> alarm threshold, None = this signal cannot alarm
    consecutive: int

    @property
    def windows(self) -> list[int]:
        return sorted(self.thresholds)


def score_calibration(cfg: dict, model_id: str, ref: Reference) -> dict | None:
    """window size -> score-based signal -> alarm threshold, from the model's config.json (`cfg`), or None
    if it has none for this reference at the model's decision threshold (a calibration for another
    reference, threshold or set of windows, or one against the whole reference, is logged and not used)."""
    cal = cfg.get(CALIBRATION_KEY)
    if cal is None:
        return None
    windows = sorted(int(w) for w in ref.info["alarm"]["windows"])
    thr = cal.get("thresholds") or {}
    if cal.get("reference_id") != ref.ref_id:
        why = f"for reference {cal.get('reference_id')}, not {ref.ref_id}"
    elif cal.get("score_baseline") != BASELINE_REAL:
        why = ("against the whole reference, by an older voiceguard.monitoring.drift_calibrate (run it again)"
               if cal.get("score_baseline") is None else f"against score baseline {cal.get('score_baseline')!r}")
    elif cal.get("decision_threshold") != float(cfg["thresholds"][DECISION_THRESHOLD]):
        why = f"at decision threshold {cal.get('decision_threshold')}, not {cfg['thresholds'][DECISION_THRESHOLD]}"
    elif sorted(thr) != sorted(str(w) for w in windows) or any(set(thr[str(w)]) != SCORE_SIGNALS for w in windows):
        why = f"for other windows or signals than {windows} and {sorted(SCORE_SIGNALS)}"
    else:
        return {w: {s: float(thr[str(w)][s]) for s in SCORE_SIGNALS} for w in windows}
    _logger.warning("%s: the drift thresholds in its config.json were calibrated %s: not used", model_id, why)
    return None


def own_calibration(models_root: str | Path, model_id: str, ref: Reference) -> dict | None:
    """score_calibration() of <models_root>/<model_id>/config.json."""
    cfg = json.loads((Path(models_root) / model_id / "config.json").read_text())
    return score_calibration(cfg, model_id, ref)


def alarm_thresholds(info: dict, model_id: str, own: dict | None = None) -> dict:
    """window size -> signal -> alarm threshold for `model_id`, from a reference's info. The score-based
    signals take `own` (the model's own calibration, see score_calibration) when it is given; without it
    they keep the reference's thresholds only for the model those were calibrated for, else None (the
    signal cannot alarm)."""
    alarm = info["alarm"]
    calibrated = alarm["calibrated_for_model"] == model_id
    out = {}
    for w in alarm["windows"]:
        row = {}
        for s in SIGNALS:
            if s in SCORE_SIGNALS and own is not None:
                row[s] = float(own[int(w)][s])
            elif s in SCORE_SIGNALS and not calibrated:
                row[s] = None
            else:
                row[s] = float(alarm["thresholds"][str(w)][s])
        out[int(w)] = row
    return out


def load_monitor(reference_path: str | Path, models_root: str | Path, model_id: str) -> Monitor:
    ref = Reference.load(reference_path)
    d = Path(models_root) / model_id
    cfg = json.loads((d / "config.json").read_text())
    if int(cfg["layer"]) != ref.info["layer"] or cfg["preprocess_version"] != ref.info["preprocess_version"]:
        raise ValueError(f"{model_id} (layer {cfg['layer']}, {cfg['preprocess_version']}) does not match the "
                         f"reference (layer {ref.info['layer']}, {ref.info['preprocess_version']})")
    clf = joblib.load(d / "model.joblib")
    threshold = float(cfg["thresholds"][DECISION_THRESHOLD])
    alarm = ref.info["alarm"]
    own = score_calibration(cfg, model_id, ref)
    if own is not None:
        _logger.info("%s: %s use the alarm thresholds in its config.json, against the reference's real recordings",
                     model_id, ", ".join(sorted(SCORE_SIGNALS)))
    elif alarm["calibrated_for_model"] != model_id:
        _logger.warning("alarm thresholds were calibrated for %s, not %s: %s cannot raise alarms until they are "
                        "calibrated for it (voiceguard.monitoring.drift_calibrate)",
                        alarm["calibrated_for_model"], model_id, ", ".join(sorted(SCORE_SIGNALS)))
    rm = ref.model(clf, threshold, seed=0, score_baseline=BASELINE_REAL) if own is not None \
        else ref.model(clf, threshold, seed=0)
    return Monitor(model_id, ref.ref_id, rm, alarm_thresholds(ref.info, model_id, own), int(alarm["consecutive"]))


def run_once(log_path: str | Path, mon: Monitor) -> dict:
    """Process every full window that is not in drift_windows yet; returns a summary."""
    PredictionLog(log_path)  # creates the log tables if the service has not written yet
    con = sqlite3.connect(log_path, timeout=30)
    try:
        con.executescript(_SCHEMA)
        summary = {"model_id": mon.model_id, "reference_id": mon.reference_id, "windows": {}, "new_alarms": []}
        for w in mon.windows:
            summary["windows"][w] = _new_windows(con, mon, w)
            summary["new_alarms"] += _new_alarms(con, mon, w)
        return summary
    finally:
        con.close()


def _new_windows(con: sqlite3.Connection, mon: Monitor, size: int) -> dict:
    key = (mon.model_id, mon.reference_id, size)
    last_index, last_rowid = con.execute(
        "SELECT MAX(window_index), MAX(last_rowid) FROM drift_windows "
        "WHERE model_id = ? AND reference_id = ? AND window_size = ?", key).fetchone()
    start = 0 if last_index is None else last_index + 1
    stats_sql = ", ".join(f"p.{c}" for c in STAT_COLUMNS)
    rows = con.execute(requests_sql(f"e.rowid, e.ts, e.embedding, p.score, {stats_sql}") + " ORDER BY e.rowid",
                       (mon.model_id, last_rowid or 0)).fetchall()
    n_full = len(rows) // size
    out = []
    for k in range(n_full):
        chunk = rows[k * size:(k + 1) * size]
        emb = np.stack([np.frombuffer(r[2], dtype=np.float32) for r in chunk])
        scores = np.array([r[3] for r in chunk], dtype=float)
        stats = np.array([r[4:] for r in chunk], dtype=float)
        i = start + k
        sig = mon.reference.all_signals(emb, scores, stats, seed=i)
        thr = mon.thresholds[size]
        over = [s for s in SIGNALS if thr[s] is not None and sig[s] > thr[s]]
        out.append((_now(), *key, i, (i + 1) * size, chunk[0][1], chunk[-1][1], chunk[-1][0],
                    *(sig[s] for s in SIGNALS), ",".join(over)))
    if out:
        cols = ["computed_at", "model_id", "reference_id", "window_size", "window_index", "n_requests",
                "first_ts", "last_ts", "last_rowid", *SIGNALS, "over"]
        with con:
            con.executemany(f"INSERT INTO drift_windows ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})", out)
    return {"new": n_full, "total": start + n_full, "pending_requests": len(rows) - n_full * size}


def _new_alarms(con: sqlite3.Connection, mon: Monitor, size: int) -> list[dict]:
    """Alarm events over the whole window sequence (so the counter behaves as in alarm_events);
    events already in drift_alarms are not written again."""
    key = (mon.model_id, mon.reference_id, size)
    windows = [dict(zip(["window_index", "end", "last_ts", *SIGNALS], r)) for r in con.execute(
        f"SELECT window_index, n_requests, last_ts, {', '.join(SIGNALS)} FROM drift_windows "
        "WHERE model_id = ? AND reference_id = ? AND window_size = ? ORDER BY window_index", key)]
    by_end = {w["end"]: w for w in windows}
    new = []
    with con:
        for s in SIGNALS:
            t = mon.thresholds[size][s]
            if t is None:
                continue
            for end in alarm_events(windows, s, t, consecutive=mon.consecutive):
                w = by_end[end]
                cur = con.execute(
                    "INSERT OR IGNORE INTO drift_alarms (raised_at, model_id, reference_id, window_size, signal, "
                    "window_index, n_requests, last_ts, value, threshold) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (_now(), *key, s, w["window_index"], end, w["last_ts"], w[s], t))
                if cur.rowcount:
                    new.append({"window_size": size, "signal": s, "window_index": w["window_index"],
                                "n_requests": end, "value": w[s], "threshold": t})
    return new


def main(argv=None):
    ap = argparse.ArgumentParser(description="Drift signals and alarms on the prediction log.")
    ap.add_argument("--log", default=os.getenv("PREDICTION_LOG_PATH"))
    ap.add_argument("--reference", default=os.getenv("DRIFT_REFERENCE_PATH"))
    ap.add_argument("--models", default=os.getenv("MODELS_ROOT", "models"))
    ap.add_argument("--model", default=os.getenv("DRIFT_MODEL", os.getenv("DEFAULT_MODEL", "v1")))
    ap.add_argument("--interval", type=float, default=float(os.getenv("DRIFT_INTERVAL_S", "30")))
    ap.add_argument("--once", action="store_true", help="process what is there and exit")
    ap.add_argument("--embedding-retention-days", type=float, default=None,
                    help="delete embeddings older than this (default: EMBEDDING_RETENTION_DAYS, else 30)")
    args = ap.parse_args(argv)
    days = retention_days(args.embedding_retention_days)
    if not args.log or not args.reference:
        ap.error("--log and --reference (or PREDICTION_LOG_PATH and DRIFT_REFERENCE_PATH) are required")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    # scikit-learn 1.6.1 passes an option newer scipy no longer knows (verbosity only): one warning per
    # c2st fit would fill the container log
    warnings.filterwarnings("ignore", message="Unknown solver options: iprint")
    mon = load_monitor(args.reference, args.models, args.model)
    _logger.info("monitoring %s with reference %s, windows %s", mon.model_id, mon.reference_id, mon.windows)
    last, last_deletion = None, None
    while True:
        try:
            summary = run_once(args.log, mon)
            # one line when something changed (new requests, windows or alarms), not every interval
            state = {w: (v["total"], v["pending_requests"]) for w, v in summary["windows"].items()}
            if state != last or summary["new_alarms"]:
                _logger.info("%s", json.dumps(summary))
            last = state
            for a in summary["new_alarms"]:
                _logger.warning("ALARM %s", json.dumps(a))
            # after the windows, so that the embeddings just put in one can go
            if last_deletion is None or time.monotonic() - last_deletion >= RETENTION_INTERVAL_S:
                n = delete_old_embeddings(args.log, mon.model_id, mon.reference_id, mon.windows, days)
                if n:
                    _logger.info("deleted %d embeddings older than %g days", n, days)
                last_deletion = time.monotonic()
        except Exception:
            if args.once:
                raise
            _logger.exception("drift run failed; retrying in %.0f s", args.interval)
        if args.once:
            return
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
