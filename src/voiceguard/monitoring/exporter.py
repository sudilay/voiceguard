"""Metric exporter: what the prediction log and the drift job know, for Prometheus.

The prediction service's own GET /metrics (voiceguard.monitoring.api_metrics) counts the running
process's requests, latency and errors. This exporter reads the prediction log's SQLite file at
every scrape and publishes what only the log and the drift job (voiceguard.monitoring.drift_job)
hold:

- the log: predictions per model and decision, the time of the last one, and the share of "fake"
  among each model's most recent predictions; how many embeddings it keeps, the oldest one's time and
  the retention period (voiceguard.monitoring.retention);
- the drift job, for the monitored model and reference: the newest window's five signals, their
  alarm thresholds and whether each was over its threshold, windows and alarms so far, when the job
  last wrote a window and raised an alarm, and how many requests wait for the next window;
- the reviews (voiceguard.monitoring.review) of the monitored model: how many, and for the newest one
  its EER, share caught and false alarms per tool, which TTS tools are a gap, and whether it asks for a
  retraining. A review row that cannot be read is logged and left out; the other metrics stay;
- the approvals (voiceguard.monitoring.promote): how many, by kind, the model to serve (the newest
  approval's, or the first model before any approval) and the newest approval: when, who, from and to.

It only reads (the file is opened read-only) and computes no signal itself: the values are the
job's rows. The alarm thresholds are the drift job's: the reference's, and for the score-based signals
those in the model's config.json when it has them (voiceguard.monitoring.drift_calibrate). A signal
that cannot raise an alarm for the monitored model has no threshold series.

Run from the repository root:
  python -m voiceguard.monitoring.exporter --log <predictions.db> --reference data/drift_reference \\
      [--models models] [--model v1] [--port 9105]
Env (used when the option is not given): PREDICTION_LOG_PATH, DRIFT_REFERENCE_PATH, MODELS_ROOT,
DRIFT_MODEL (default: DEFAULT_MODEL, else v1), EXPORTER_PORT (default 9105).
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sqlite3
import threading
from datetime import datetime
from pathlib import Path

from prometheus_client import CollectorRegistry, start_http_server
from prometheus_client.core import CounterMetricFamily, GaugeMetricFamily

from voiceguard.drift import SIGNALS

from .drift_job import alarm_thresholds, own_calibration, requests_sql
from .promote import FIRST_MODEL, KINDS
from .reference import Reference
from .retention import retention_days

RECENT_N = 200   # predictions per model in the recent fake share (the smaller drift window)

_logger = logging.getLogger(__name__)


def _seconds(ts: str | None) -> float | None:
    return None if ts is None else datetime.fromisoformat(ts).timestamp()


class LogCollector:
    """Prometheus collector over one prediction log, for one monitored model and reference."""

    def __init__(self, log_path: str | Path, model_id: str, reference_id: str, reference_info: dict,
                 recent: int = RECENT_N, own: dict | None = None):
        self.log_path = Path(log_path)
        self.model_id = model_id
        self.reference_id = reference_id
        # the model the score-based thresholds were calibrated for; `own`: the model's own calibration
        self.calibrated_for = model_id if own is not None else reference_info["alarm"]["calibrated_for_model"]
        self.thresholds = alarm_thresholds(reference_info, model_id, own)
        self.retention_days = retention_days()
        self.recent = recent
        self._error = None
        self._review_error = None

    @classmethod
    def from_reference(cls, log_path, reference_path, model_id: str, models_root=None, **kw) -> "LogCollector":
        """With `models_root`, the model's config.json is read for its own score-based thresholds."""
        ref = Reference.load(reference_path)
        own = None if models_root is None else own_calibration(models_root, model_id, ref)
        return cls(log_path, model_id, ref.ref_id, ref.info, own=own, **kw)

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
                    + self._embedding_metrics(con if "embeddings" in tables else None)
                    + self._drift_metrics(con, "drift_windows" in tables, "drift_alarms" in tables,
                                          {"embeddings", "predictions"} <= tables)
                    + self._review_metrics(con if "reviews" in tables else None)
                    + self._promotion_metrics(con if "promotions" in tables else None))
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
        last_alarm = GaugeMetricFamily("voiceguard_drift_last_alarm_timestamp_seconds",
                                       "When the drift job raised its newest alarm (Unix seconds; absent: no alarm yet)",
                                       labels=["window_size"])
        key = (self.model_id, self.reference_id)
        alarm_counts, newest_alarm = {}, {}
        if have_alarms:
            alarm_counts = {(w, s): c for w, s, c in con.execute(
                "SELECT window_size, signal, COUNT(*) FROM drift_alarms WHERE model_id = ? AND reference_id = ? "
                "GROUP BY window_size, signal", key)}
            newest_alarm = dict(con.execute(
                "SELECT window_size, MAX(raised_at) FROM drift_alarms WHERE model_id = ? AND reference_id = ? "
                "GROUP BY window_size", key).fetchall())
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
            if w in newest_alarm:
                last_alarm.add_metric([size], _seconds(newest_alarm[w]))
            if have_requests:
                after = 0 if newest is None else newest[1]
                pending.add_metric([size], con.execute(requests_sql("COUNT(*)"), (self.model_id, after)).fetchone()[0])
        return [signal, threshold, over, windows, alarms, last, pending, last_alarm]

    def _embedding_metrics(self, con: sqlite3.Connection | None) -> list:
        n = GaugeMetricFamily("voiceguard_log_embeddings", "Embeddings in the log (deleted after the retention period)")
        oldest = GaugeMetricFamily("voiceguard_log_oldest_embedding_timestamp_seconds",
                                   "Log time of the oldest embedding still kept (Unix seconds)")
        days = GaugeMetricFamily("voiceguard_embedding_retention_days",
                                 "Embeddings older than this are deleted by the drift job (EMBEDDING_RETENTION_DAYS)")
        days.add_metric([], self.retention_days)
        if con is None:
            n.add_metric([], 0)
            return [n, oldest, days]
        count, first = con.execute("SELECT COUNT(*), MIN(ts) FROM embeddings").fetchone()
        n.add_metric([], count)
        if first is not None:
            oldest.add_metric([], _seconds(first))
        return [n, oldest, days]

    def _review_metrics(self, con: sqlite3.Connection | None) -> list:
        m = self.model_id
        total = CounterMetricFamily("voiceguard_reviews", "Reviews of the monitored model, by decision",
                                    labels=["model_id", "decision"])
        info = GaugeMetricFamily("voiceguard_review_info", "Newest review of the monitored model",
                                 labels=["model_id", "checkset_id", "trigger", "tools"])
        when = GaugeMetricFamily("voiceguard_review_last_timestamp_seconds", "When the newest review ran (Unix seconds)",
                                 labels=["model_id"])
        retrain = GaugeMetricFamily("voiceguard_review_retrain_needed",
                                    "1 if the newest review found a gap (it asks for a retraining)", labels=["model_id"])
        eer = GaugeMetricFamily("voiceguard_review_eer_percent", "EER per tool in the newest review",
                                labels=["model_id", "tool"])
        caught = GaugeMetricFamily("voiceguard_review_caught_percent",
                                   "Share of the tool's fakes caught at the model's current threshold (information)",
                                   labels=["model_id", "tool"])
        false_alarms = GaugeMetricFamily("voiceguard_review_false_alarms_percent",
                                         "Share of the tool's real recordings flagged at the model's current threshold "
                                         "(information)", labels=["model_id", "tool"])
        gap = GaugeMetricFamily("voiceguard_review_gap",
                                "1 if the tool is a gap in the newest review (TTS tools; the old-type fakes are the "
                                "baseline, never a gap)", labels=["model_id", "tool"])
        counts = {"retrain": 0, "none": 0}
        newest = None
        if con is not None:
            counts |= dict(con.execute("SELECT decision, COUNT(*) FROM reviews WHERE model_id = ? GROUP BY decision",
                                       (m,)).fetchall())
            newest = con.execute("SELECT id, reviewed_at, checkset_id, trigger, tools, decision, gap_tools, result "
                                 "FROM reviews WHERE model_id = ? ORDER BY id DESC LIMIT 1", (m,)).fetchone()
        for d, c in counts.items():
            total.add_metric([m, d], c)
        if newest is None:
            return [total]
        rid, reviewed_at, checkset_id, trigger, tools, decision, gap_tools, result = newest
        try:   # a row this code cannot read must not take the log and drift metrics down with it
            reviewed = _seconds(reviewed_at)
            per_tool = {t: (float(r["eer"]), float(r["caught"]), float(r["false_alarms"]))
                        for t, r in json.loads(result)["tools"].items()}
            old = tools.split(",")[0]           # tools: the old-type fakes first
            gaps = set(filter(None, gap_tools.split(",")))
        except (ValueError, KeyError, TypeError, AttributeError) as e:
            if (rid, str(e)) != self._review_error:
                _logger.warning("cannot read review %s: %r; its metrics are left out", rid, e)
            self._review_error = (rid, str(e))
            return [total]
        self._review_error = None
        info.add_metric([m, checkset_id, trigger, tools], 1)
        when.add_metric([m], reviewed)
        retrain.add_metric([m], int(decision == "retrain"))
        for tool, (e, c, f) in per_tool.items():
            eer.add_metric([m, tool], e)
            caught.add_metric([m, tool], c)
            false_alarms.add_metric([m, tool], f)
            if tool != old:
                gap.add_metric([m, tool], int(tool in gaps))
        return [total, info, when, retrain, eer, caught, false_alarms, gap]

    def _promotion_metrics(self, con: sqlite3.Connection | None) -> list:
        total = CounterMetricFamily("voiceguard_promotions", "Recorded approvals (voiceguard.monitoring.promote), by kind",
                                    labels=["kind"])
        approved = GaugeMetricFamily("voiceguard_approved_model_info",
                                     "The model to serve: the newest approval's (source = its kind), or the first "
                                     "model before any approval (source = first-model)", labels=["model_id", "source"])
        counts = dict.fromkeys(KINDS, 0)
        newest = None
        if con is not None:
            counts |= dict(con.execute("SELECT kind, COUNT(*) FROM promotions GROUP BY kind").fetchall())
            newest = con.execute("SELECT approved_at, kind, from_model, to_model, approved_by FROM promotions "
                                 "ORDER BY id DESC LIMIT 1").fetchone()
        for kind, c in counts.items():
            total.add_metric([kind], c)
        if newest is None:
            approved.add_metric([FIRST_MODEL, "first-model"], 1)
            return [total, approved]
        approved_at, kind, from_model, to_model, approved_by = newest
        approved.add_metric([to_model, kind], 1)
        info = GaugeMetricFamily("voiceguard_promotion_info", "Newest approval",
                                 labels=["kind", "from_model", "to_model", "approved_by"])
        info.add_metric([kind, from_model, to_model, approved_by], 1)
        families = [total, approved, info]
        try:
            when = GaugeMetricFamily("voiceguard_promotion_last_timestamp_seconds",
                                     "When the newest approval was recorded (Unix seconds)")
            when.add_metric([], _seconds(approved_at))
            families.append(when)
        except (ValueError, TypeError) as e:
            _logger.warning("cannot read the time of the newest approval: %r", e)
        return families


def main(argv=None):
    ap = argparse.ArgumentParser(description="Prometheus exporter for the prediction log and the drift job.")
    ap.add_argument("--log", default=os.getenv("PREDICTION_LOG_PATH"))
    ap.add_argument("--reference", default=os.getenv("DRIFT_REFERENCE_PATH"))
    ap.add_argument("--models", default=os.getenv("MODELS_ROOT", "models"))
    ap.add_argument("--model", default=os.getenv("DRIFT_MODEL", os.getenv("DEFAULT_MODEL", "v1")))
    ap.add_argument("--port", type=int, default=int(os.getenv("EXPORTER_PORT", "9105")))
    args = ap.parse_args(argv)
    if not args.log or not args.reference:
        ap.error("--log and --reference (or PREDICTION_LOG_PATH and DRIFT_REFERENCE_PATH) are required")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    collector = LogCollector.from_reference(args.log, args.reference, args.model, models_root=args.models)
    registry = CollectorRegistry()
    registry.register(collector)
    start_http_server(args.port, registry=registry)
    _logger.info("serving metrics of %s (model %s, reference %s) on :%d",
                 args.log, collector.model_id, collector.reference_id, args.port)
    threading.Event().wait()


if __name__ == "__main__":
    main()
