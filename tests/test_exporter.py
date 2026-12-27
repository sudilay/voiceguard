from datetime import datetime

from prometheus_client import CollectorRegistry, generate_latest

from voiceguard.drift import SIGNALS
from voiceguard.monitoring.drift_job import SCORE_SIGNALS, load_monitor, run_once
from voiceguard.monitoring.exporter import LogCollector
from voiceguard.monitoring.reference import Reference

from test_drift_job import NEVER, Traffic, calibrate_by_hand, make_reference, models, rows  # noqa: F401  (models: fixture)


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
        assert value(r, "voiceguard_drift_last_alarm_timestamp_seconds", window_size=w) is None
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
        times = [a["raised_at"] for a in alarms if a["window_size"] == int(w)]
        newest_alarm = datetime.fromisoformat(max(times)).timestamp() if times else None
        assert value(r, "voiceguard_drift_last_alarm_timestamp_seconds", window_size=w) == newest_alarm
    t.write(30)                          # new requests show up as pending before the job's next run
    assert value(scrape(db, ref), "voiceguard_drift_pending_requests", window_size="20") == \
        summary["windows"][20]["pending_requests"] + 30


def test_newest_alarm_time_of_the_monitored_model_and_reference(tmp_path, models):
    import sqlite3

    ref, db = make_reference(tmp_path / "ref"), tmp_path / "log.db"
    Traffic(db).write(5)
    run_once(db, load_monitor(ref, models, "v1"))        # creates the drift tables
    ref_id = Reference.load(ref).ref_id
    con = sqlite3.connect(db)
    with con:
        for raised_at, model_id, reference_id, size, index in [
                ("2030-01-01T00:00:00+00:00", "v1", ref_id, 20, 1),
                ("2030-01-03T00:00:00+00:00", "v1", ref_id, 20, 3),      # the newest of v1 and this reference
                ("2030-01-02T00:00:00+00:00", "v1", ref_id, 20, 2),      # written last, raised earlier
                ("2031-01-01T00:00:00+00:00", "v2", ref_id, 20, 1),      # another model
                ("2031-01-01T00:00:00+00:00", "v1", "other", 40, 1)]:    # another reference
            con.execute("INSERT INTO drift_alarms (raised_at, model_id, reference_id, window_size, signal, window_index, "
                        "n_requests, last_ts, value, threshold) VALUES (?, ?, ?, ?, 'stats_psi', ?, 0, ?, 1.0, 0.5)",
                        (raised_at, model_id, reference_id, size, index, raised_at))
    con.close()
    r = scrape(db, ref)
    assert value(r, "voiceguard_drift_last_alarm_timestamp_seconds", window_size="20") == \
        datetime.fromisoformat("2030-01-03T00:00:00+00:00").timestamp()
    assert value(r, "voiceguard_drift_last_alarm_timestamp_seconds", window_size="40") is None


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


def _review_result(gap_tools, eers):
    return {"tools": {t: {"n_fake": 10, "n_real": 10, "eer": e, "caught": 100 - e, "false_alarms": 1.0}
                      for t, e in eers.items()},
            "gap_points": 10.0, "threshold": 0.0, "gap_tools": gap_tools,
            "decision": "retrain" if gap_tools else "none"}


def test_newest_review_of_the_monitored_model(tmp_path):
    from voiceguard.monitoring.review import record

    ref, db = make_reference(tmp_path / "ref"), tmp_path / "log.db"
    Traffic(db).write(3)
    r = scrape(db, ref)
    assert value(r, "voiceguard_reviews_total", model_id="v1", decision="retrain") == 0
    assert value(r, "voiceguard_review_retrain_needed", model_id="v1") is None          # no review yet
    record(db, "v1", "v1", "cs1", "drift-alarm", _review_result(["piper"], {"asvspoof2019": 1.5, "piper": 40.0}))
    record(db, "v2", "v2", "cs1", "manual", _review_result([], {"asvspoof2019": 1.6, "piper": 4.0}))   # other model
    record(db, "v1", "v1", "cs1", "new-tool",
           _review_result(["kokoro"], {"asvspoof2019": 1.5, "piper": 3.0, "kokoro": 50.0}))
    r = scrape(db, ref)
    v1 = {"model_id": "v1"}
    assert value(r, "voiceguard_reviews_total", **v1, decision="retrain") == 2
    assert value(r, "voiceguard_reviews_total", **v1, decision="none") == 0
    assert value(r, "voiceguard_review_retrain_needed", **v1) == 1
    assert value(r, "voiceguard_review_info", model_id="v1", checkset_id="cs1", trigger="new-tool",
                 tools="asvspoof2019,piper,kokoro") == 1
    assert value(r, "voiceguard_review_eer_percent", **v1, tool="kokoro") == 50.0
    assert value(r, "voiceguard_review_eer_percent", **v1, tool="piper") == 3.0          # newest review, not the first
    assert value(r, "voiceguard_review_caught_percent", **v1, tool="piper") == 97.0
    assert value(r, "voiceguard_review_false_alarms_percent", **v1, tool="piper") == 1.0
    # the old-type fakes are the baseline: never a gap, so no gap series
    assert [value(r, "voiceguard_review_gap", **v1, tool=t) for t in ("asvspoof2019", "piper", "kokoro")] == [None, 0, 1]
    assert value(r, "voiceguard_review_last_timestamp_seconds", **v1) > 0
    r2 = scrape(db, ref, "v2")
    assert value(r2, "voiceguard_review_retrain_needed", model_id="v2") == 0
    assert value(r2, "voiceguard_reviews_total", model_id="v2", decision="none") == 1
    assert value(r2, "voiceguard_reviews_total", model_id="v1", decision="retrain") is None


def test_a_review_row_that_cannot_be_read_leaves_the_other_metrics(tmp_path):
    import sqlite3

    from voiceguard.monitoring.review import record

    ref, db = make_reference(tmp_path / "ref"), tmp_path / "log.db"
    Traffic(db).write(3)
    record(db, "v1", "v1", "cs1", "manual", _review_result(["piper"], {"asvspoof2019": 1.5, "piper": 40.0}))
    con = sqlite3.connect(db)
    with con:
        con.execute("UPDATE reviews SET result = '{broken'")
    con.close()
    r = scrape(db, ref)
    assert value(r, "voiceguard_log_up") == 1
    assert sum(value(r, "voiceguard_log_predictions_total", model_id="v1", decision=d) or 0 for d in ("fake", "real")) == 3
    assert value(r, "voiceguard_drift_pending_requests", window_size="20") == 3
    assert value(r, "voiceguard_reviews_total", model_id="v1", decision="retrain") == 1
    assert value(r, "voiceguard_review_retrain_needed", model_id="v1") is None


def test_the_approved_model_and_the_newest_approval(tmp_path):
    from voiceguard.monitoring.promote import record

    ref, db = make_reference(tmp_path / "ref"), tmp_path / "log.db"
    Traffic(db).write(3)
    r = scrape(db, ref)
    # no approval yet: the first model is the one to serve
    assert value(r, "voiceguard_approved_model_info", model_id="v1", source="first-model") == 1
    assert value(r, "voiceguard_promotions_total", kind="promote") == 0
    assert value(r, "voiceguard_promotion_last_timestamp_seconds") is None
    record(db, "promote", "v1", "v4", "v4-candidate", "Furkan", "gap")
    record(db, "rollback", "v4", "v1", "v1", "Ayah", "false alarms")
    for model in ("v1", "v4"):                     # the same whichever model the exporter monitors
        r = scrape(db, ref, model)
        assert value(r, "voiceguard_approved_model_info", model_id="v1", source="rollback") == 1
        assert value(r, "voiceguard_approved_model_info", model_id="v1", source="first-model") is None
        assert value(r, "voiceguard_approved_model_info", model_id="v4", source="promote") is None
        assert value(r, "voiceguard_promotions_total", kind="promote") == 1
        assert value(r, "voiceguard_promotions_total", kind="rollback") == 1
        assert value(r, "voiceguard_promotion_info", kind="rollback", from_model="v4", to_model="v1",
                     approved_by="Ayah") == 1
        assert value(r, "voiceguard_promotion_last_timestamp_seconds") > 0


def test_a_models_own_score_thresholds_are_published(tmp_path, models):
    zero = {s: 0.0 for s in SIGNALS}
    ref, db = make_reference(tmp_path / "ref", thresholds=zero, calibrated_for="v1"), tmp_path / "log.db"
    own = {"score_ks": 0.3, "pred_fake_shift": 0.2}
    calibrate_by_hand(models, "v2", ref, {"20": own, "40": own})
    Traffic(db).write(40, models=("v2",))
    run_once(db, load_monitor(ref, models, "v2"))
    r = scrape(db, ref, "v2", models_root=models)
    for s in SIGNALS:
        assert value(r, "voiceguard_drift_threshold", window_size="20", signal=s) == own.get(s, 0.0)
    assert value(r, "voiceguard_drift_monitor_info", model_id="v2", reference_id=Reference.load(ref).ref_id,
                 calibrated_for_model="v2") == 1
    without = scrape(db, ref, "v2")      # without the models folder, as before: no score thresholds
    assert value(without, "voiceguard_drift_threshold", window_size="20", signal="score_ks") is None
    assert value(without, "voiceguard_drift_monitor_info", model_id="v2", reference_id=Reference.load(ref).ref_id,
                 calibrated_for_model="v1") == 1


def test_embeddings_kept_and_the_retention_period(tmp_path, monkeypatch):
    from voiceguard.monitoring import prediction_log as pl
    monkeypatch.setenv("EMBEDDING_RETENTION_DAYS", "7")
    ref, db = make_reference(tmp_path / "ref"), tmp_path / "log.db"
    monkeypatch.setattr(pl, "_now", lambda: "2030-01-02T03:04:05.678+00:00")
    t = Traffic(db)
    t.write(3)
    monkeypatch.setattr(pl, "_now", lambda: "2030-01-05T00:00:00.000+00:00")
    t.write(2, models=("v1", "v2"))      # one embedding per request, however many models
    r = scrape(db, ref)
    assert value(r, "voiceguard_log_embeddings") == 5
    assert value(r, "voiceguard_embedding_retention_days") == 7
    assert value(r, "voiceguard_log_oldest_embedding_timestamp_seconds") == \
        datetime.fromisoformat("2030-01-02T03:04:05.678+00:00").timestamp()
