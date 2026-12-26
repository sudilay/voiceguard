"""Metric exporter: what the prediction log and the drift job know, for Prometheus.

The prediction service's own GET /metrics (voiceguard.monitoring.api_metrics) counts the running
process's requests, latency and errors. This exporter reads the prediction log's SQLite file at
every scrape and publishes what only the log and the drift job (voiceguard.monitoring.drift_job)
hold:

- the log: predictions per model and decision, the time of the last one, and the share of "fake"
  among each model's most recent predictions;
- the drift job, for the monitored model and reference: the newest window's five signals, their
  alarm thresholds and whether each was over its threshold, windows and alarms so far, when the job
  last wrote a window, and how many requests wait for the next window.

It only reads (the file is opened read-only) and computes no signal itself: the values are the
job's rows. A signal that cannot raise an alarm for the monitored model has no threshold series.

Run from the repository root:
  python -m voiceguard.monitoring.exporter --log <predictions.db> --reference data/drift_reference \\
      [--model v1] [--port 9105]
Env (used when the option is not given): PREDICTION_LOG_PATH, DRIFT_REFERENCE_PATH,
DRIFT_MODEL (default: DEFAULT_MODEL, else v1), EXPORTER_PORT (default 9105).
"""
from __future__ import annotations

import argparse
import logging
import os
import sqlite3
import threading
from datetime import datetime
from pathlib import Path

from prometheus_client import CollectorRegistry, start_http_server
from prometheus_client.core import CounterMetricFamily, GaugeMetricFamily

from voiceguard.drift import SIGNALS

from .drift_job import alarm_thresholds, requests_sql
from .reference import Reference

RECENT_N = 200   # predictions per model in the recent fake share (the smaller drift window)

_logger = logging.getLogger(__name__)


def _seconds(ts: str | None) -> float | None:
    return None if ts is None else datetime.fromisoformat(ts).timestamp()


class LogCollector:
    """Prometheus collector over one prediction log, for one monitored model and reference."""

    def __init__(self, log_path: str | Path, model_id: str, reference_id: str, reference_info: dict,
                 recent: int = RECENT_N):
        self.log_path = Path(log_path)
        self.model_id = model_id
        self.reference_id = reference_id
        self.calibrated_for = reference_info["alarm"]["calibrated_for_model"]
        self.thresholds = alarm_thresholds(reference_info, model_id)
        self.recent = recent
        self._error = None

    @classmethod
    def from_reference(cls, log_path, reference_path, model_id: str, **kw) -> "LogCollector":
        ref = Reference.load(reference_path)
        return cls(log_path, model_id, ref.ref_id, ref.info, **kw)

    def collect(self):
        up = GaugeMetricFamily("voiceguard_log_up", "1 if the prediction log could be read at this scrape")
        info = GaugeMetricFamily("voiceguard_drift_monitor_info", "Model and reference the drift job monitors",
                                 labels=["model_id", "reference_id", "calibrated_for_model"])
        info.add_metric([self.model_id, self.reference_id, self.calibrated_for], 1)
        try:
            families = self._read()
        except (sqlite3.Error, OSError) as e:
            if str(e) != self._error:
                _logger.warning("cannot read the prediction log %s: %s", self.log_path, e)
            self._error = str(e)
            up.add_metric([], 0)
            return [up, info]
        if self._error is not None:
            _logger.info("prediction log %s readable again", self.log_path)
        self._error = None
        up.add_metric([], 1)
        return [up, info, *families]

    def _read(self) -> list:
        if not self.log_path.is_file():   # mode=ro would not create it, but say so plainly
            raise OSError("file does not exist")
        con = sqlite3.connect(self.log_path.resolve().as_uri() + "?mode=ro", uri=True, timeout=5)
        try:
            tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
            return (self._log_metrics(con if "predictions" in tables else None)
                    + self._drift_metrics(con, "drift_windows" in tables, "drift_alarms" in tables,
                                          {"embeddings", "predictions"} <= tables))
        finally:
            con.close()

    def _log_metrics(self, con: sqlite3.Connection | None) -> list:
        total = CounterMetricFamily("voiceguard_log_predictions", "Prediction rows in the log, per model and decision",
                                    labels=["model_id", "decision"])
        last = GaugeMetricFamily("voiceguard_log_last_prediction_timestamp_seconds",
                                 "Log time of the newest prediction (Unix seconds)")
        share = GaugeMetricFamily("voiceguard_recent_fake_share",
                                  f"Share of 'fake' among the model's last {self.recent} logged predictions",
                                  labels=["model_id"])
        n = GaugeMetricFamily("voiceguard_recent_predictions",
                              f"Predictions behind voiceguard_recent_fake_share (at most {self.recent})",
                              labels=["model_id"])
        if con is None:
            return [total, last, share, n]
        for model_id, decision, count in con.execute(
                "SELECT model_id, decision, COUNT(*) FROM predictions GROUP BY model_id, decision"):
            total.add_metric([model_id, decision], count)
        ts = _seconds(con.execute("SELECT MAX(ts) FROM predictions").fetchone()[0])
        if ts is not None:
            last.add_metric([], ts)
        for model_id, count, fakes in con.execute(
                "SELECT model_id, COUNT(*), SUM(decision = 'fake') FROM ("
                "  SELECT model_id, decision, ROW_NUMBER() OVER (PARTITION BY model_id ORDER BY id DESC) AS k"
                "  FROM predictions) WHERE k <= ? GROUP BY model_id", (self.recent,)):
            share.add_metric([model_id], fakes / count)
            n.add_metric([model_id], count)
        return [total, last, share, n]

    def _drift_metrics(self, con: sqlite3.Connection, have_windows: bool, have_alarms: bool,
                       have_requests: bool) -> list:
        signal = GaugeMetricFamily("voiceguard_drift_signal", "Signal value in the newest window",
                                   labels=["window_size", "signal"])
        threshold = GaugeMetricFamily("voiceguard_drift_threshold",
                                      "Alarm threshold (absent: the signal cannot raise an alarm for this model)",
                                      labels=["window_size", "signal"])
        over = GaugeMetricFamily("voiceguard_drift_over_threshold",
                                 "1 if the signal was over its threshold in the newest window",
                                 labels=["window_size", "signal"])
        windows = CounterMetricFamily("voiceguard_drift_windows", "Windows the drift job has written",
                                      labels=["window_size"])
        alarms = CounterMetricFamily("voiceguard_drift_alarms", "Alarms the drift job has raised",
                                     labels=["window_size", "signal"])
        last = GaugeMetricFamily("voiceguard_drift_last_window_timestamp_seconds",
                                 "When the drift job wrote the newest window (Unix seconds)", labels=["window_size"])
        pending = GaugeMetricFamily("voiceguard_drift_pending_requests",
                                    "Logged requests the drift job has not put in a window yet", labels=["window_size"])
        key = (self.model_id, self.reference_id)
        alarm_counts = {}
        if have_alarms:
            alarm_counts = {(w, s): c for w, s, c in con.execute(
                "SELECT window_size, signal, COUNT(*) FROM drift_alarms WHERE model_id = ? AND reference_id = ? "
                "GROUP BY window_size, signal", key)}
        for w in sorted(self.thresholds):
            size = str(w)
            newest = None
            if have_windows:
                newest = con.execute(
                    f"SELECT window_index, last_rowid, computed_at, over, {', '.join(SIGNALS)} FROM drift_windows "
                    "WHERE model_id = ? AND reference_id = ? AND window_size = ? "
                    "ORDER BY window_index DESC LIMIT 1", (*key, w)).fetchone()
            windows.add_metric([size], 0 if newest is None else newest[0] + 1)
            for s in SIGNALS:
                if self.thresholds[w][s] is not None:
                    threshold.add_metric([size, s], self.thresholds[w][s])
                alarms.add_metric([size, s], alarm_counts.get((w, s), 0))
            if newest is not None:
                over_set = set(filter(None, newest[3].split(",")))
                for s, v in zip(SIGNALS, newest[4:]):
                    signal.add_metric([size, s], v)
                    over.add_metric([size, s], int(s in over_set))
                last.add_metric([size], _seconds(newest[2]))
            if have_requests:
                after = 0 if newest is None else newest[1]
                pending.add_metric([size], con.execute(requests_sql("COUNT(*)"), (self.model_id, after)).fetchone()[0])
        return [signal, threshold, over, windows, alarms, last, pending]


def main(argv=None):
    ap = argparse.ArgumentParser(description="Prometheus exporter for the prediction log and the drift job.")
    ap.add_argument("--log", default=os.getenv("PREDICTION_LOG_PATH"))
    ap.add_argument("--reference", default=os.getenv("DRIFT_REFERENCE_PATH"))
    ap.add_argument("--model", default=os.getenv("DRIFT_MODEL", os.getenv("DEFAULT_MODEL", "v1")))
    ap.add_argument("--port", type=int, default=int(os.getenv("EXPORTER_PORT", "9105")))
    args = ap.parse_args(argv)
    if not args.log or not args.reference:
        ap.error("--log and --reference (or PREDICTION_LOG_PATH and DRIFT_REFERENCE_PATH) are required")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    collector = LogCollector.from_reference(args.log, args.reference, args.model)
    registry = CollectorRegistry()
    registry.register(collector)
    start_http_server(args.port, registry=registry)
    _logger.info("serving metrics of %s (model %s, reference %s) on :%d",
                 args.log, collector.model_id, collector.reference_id, args.port)
    threading.Event().wait()


if __name__ == "__main__":
    main()
