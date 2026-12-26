from datetime import datetime

from prometheus_client import CollectorRegistry, generate_latest

from voiceguard.drift import SIGNALS
from voiceguard.monitoring.drift_job import SCORE_SIGNALS, load_monitor, run_once
from voiceguard.monitoring.exporter import LogCollector
from voiceguard.monitoring.reference import Reference

from test_drift_job import NEVER, Traffic, make_reference, models, rows  # noqa: F401  (models: fixture)


def scrape(db, ref, model_id="v1", **kw):
    registry = CollectorRegistry()
    registry.register(LogCollector.from_reference(db, ref, model_id, **kw))
    return registry


def value(registry, name, **labels):
    return registry.get_sample_value(name, labels)


def test_before_the_drift_job_runs(tmp_path):
    ref, db = make_reference(tmp_path / "ref"), tmp_path / "log.db"
    t = Traffic(db)
    t.write(25)
    t.write(5, models=("v1", "v2"))
    r = scrape(db, ref)
    assert value(r, "voiceguard_log_up") == 1
    n_fake = sum(row["decision"] == "fake" for row in rows(db, "predictions") if row["model_id"] == "v1")
    assert value(r, "voiceguard_log_predictions_total", model_id="v1", decision="fake") == n_fake
    assert value(r, "voiceguard_log_predictions_total", model_id="v1", decision="real") == 30 - n_fake
    assert value(r, "voiceguard_log_predictions_total", model_id="v2", decision="fake") \
        + value(r, "voiceguard_log_predictions_total", model_id="v2", decision="real") == 5
    for w in ("20", "40"):
        assert value(r, "voiceguard_drift_pending_requests", window_size=w) == 30
        assert value(r, "voiceguard_drift_windows_total", window_size=w) == 0
        for s in SIGNALS:
            assert value(r, "voiceguard_drift_alarms_total", window_size=w, signal=s) == 0
            assert value(r, "voiceguard_drift_signal", window_size=w, signal=s) is None
    assert value(r, "voiceguard_drift_monitor_info", model_id="v1", reference_id=Reference.load(ref).ref_id,
                 calibrated_for_model="v1") == 1


def test_matches_what_the_drift_job_wrote(tmp_path, models):
    thr = {s: NEVER for s in SIGNALS} | {"novelty_rate": 0.5}
    ref, db = make_reference(tmp_path / "ref", thresholds=thr), tmp_path / "log.db"
    mon = load_monitor(ref, models, "v1")
    t = Traffic(db)
    for shift in [0, 0, 6, 6]:
        t.write(20, shift=shift)
    t.write(13)
    t.write(9, models=("v2",))           # not counted for v1
    summary = run_once(db, mon)
    r = scrape(db, ref)
    for w, s in summary["windows"].items():
        assert value(r, "voiceguard_drift_pending_requests", window_size=str(w)) == s["pending_requests"]
        assert value(r, "voiceguard_drift_windows_total", window_size=str(w)) == s["total"]
    newest = {w: max((x for x in rows(db, "drift_windows") if x["window_size"] == w), key=lambda x: x["window_index"])
              for w in (20, 40)}
    for w, x in newest.items():
        for s in SIGNALS:
            assert value(r, "voiceguard_drift_signal", window_size=str(w), signal=s) == x[s]
            assert value(r, "voiceguard_drift_over_threshold", window_size=str(w), signal=s) == (s in x["over"].split(","))
    alarms = rows(db, "drift_alarms")
    assert alarms
    for w in ("20", "40"):
        for s in SIGNALS:
            n = sum(a["window_size"] == int(w) and a["signal"] == s for a in alarms)
            assert value(r, "voiceguard_drift_alarms_total", window_size=w, signal=s) == n
    t.write(30)                          # new requests show up as pending before the job's next run
    assert value(scrape(db, ref), "voiceguard_drift_pending_requests", window_size="20") == \
        summary["windows"][20]["pending_requests"] + 30


def test_no_threshold_for_signals_that_cannot_alarm(tmp_path, models):
    zero = {s: 0.0 for s in SIGNALS}
    ref, db = make_reference(tmp_path / "ref", thresholds=zero, calibrated_for="v1"), tmp_path / "log.db"
    Traffic(db).write(40, models=("v1", "v2"))
    run_once(db, load_monitor(ref, models, "v2"))
    r = scrape(db, ref, "v2")
    for s in SIGNALS:
        thr = value(r, "voiceguard_drift_threshold", window_size="20", signal=s)
        assert (thr is None) == (s in SCORE_SIGNALS)
        if s in SCORE_SIGNALS:           # value still published, never over
            assert value(r, "voiceguard_drift_signal", window_size="20", signal=s) is not None
            assert value(r, "voiceguard_drift_over_threshold", window_size="20", signal=s) == 0
    assert value(scrape(db, ref, "v1"), "voiceguard_drift_windows_total", window_size="20") == 0


def test_recent_fake_share_uses_the_last_predictions_of_each_model(tmp_path):
    ref, db = make_reference(tmp_path / "ref"), tmp_path / "log.db"
    Traffic(db).write(30, models=("v1", "v2"))
    r = scrape(db, ref, recent=10)
    for m in ("v1", "v2"):
        last = [x["decision"] for x in rows(db, "predictions") if x["model_id"] == m][-10:]
        assert value(r, "voiceguard_recent_predictions", model_id=m) == 10
        assert value(r, "voiceguard_recent_fake_share", model_id=m) == last.count("fake") / 10
    newest = max(x["ts"] for x in rows(db, "predictions"))
    assert value(r, "voiceguard_log_last_prediction_timestamp_seconds") == datetime.fromisoformat(newest).timestamp()


def test_missing_log_is_reported_and_not_created(tmp_path):
    ref, db = make_reference(tmp_path / "ref"), tmp_path / "missing.db"
    r = scrape(db, ref)
    assert value(r, "voiceguard_log_up") == 0
    assert value(r, "voiceguard_drift_windows_total", window_size="20") is None
    assert not db.exists()
    Traffic(db).write(3)                 # the service starts writing: readable from the next scrape
    assert value(r, "voiceguard_log_up") == 1


def test_reads_without_writing(tmp_path):
    ref, db = make_reference(tmp_path / "ref"), tmp_path / "log.db"
    Traffic(db).write(5)
    before = db.read_bytes()
    text = generate_latest(scrape(db, ref)).decode()
    assert "voiceguard_log_predictions_total" in text and "voiceguard_drift_pending_requests" in text
    assert db.read_bytes() == before
