import sqlite3
from datetime import datetime, timedelta, timezone

import pytest

from voiceguard.drift import SIGNALS
from voiceguard.monitoring import drift_job
from voiceguard.monitoring import prediction_log as pl
from voiceguard.monitoring.drift_job import load_monitor, run_once
from voiceguard.monitoring.reference import Reference
from voiceguard.monitoring.retention import delete_old_embeddings, main, retention_days

from test_drift_job import Traffic, make_reference, models, rows  # noqa: F401  (models: fixture)

DAY0 = datetime(2020, 1, 1, tzinfo=timezone.utc)   # in the past: the command line and the drift job use the clock


def at(day):
    return lambda: (DAY0 + timedelta(days=day)).isoformat(timespec="milliseconds")


def write(monkeypatch, t, n, day, models=("v1",)):
    monkeypatch.setattr(pl, "_now", at(day))
    t.write(n, models=models)


def delete(db, mon, day, days=30, **kw):
    return delete_old_embeddings(db, mon.model_id, mon.reference_id, mon.windows, days, now=DAY0 + timedelta(days=day), **kw)


def embedding_ids(db):
    return [r["request_id"] for r in rows_by_rowid(db)]


def rows_by_rowid(db):
    con = sqlite3.connect(db)
    con.row_factory = sqlite3.Row
    out = [dict(r) for r in con.execute("SELECT rowid, request_id, ts FROM embeddings ORDER BY rowid")]
    con.close()
    return out


def test_old_embeddings_go_and_the_prediction_rows_stay(tmp_path, models, monkeypatch):
    db, mon = tmp_path / "log.db", load_monitor(make_reference(tmp_path / "ref", windows=(20,)), models, "v1")
    t = Traffic(db)
    write(monkeypatch, t, 40, day=0)
    run_once(db, mon)                                   # both windows of 20 hold all 40
    write(monkeypatch, t, 5, day=40)
    assert delete(db, mon, day=41) == 40
    assert embedding_ids(db) == [f"r{i}" for i in range(40, 45)]
    assert len(rows(db, "predictions")) == 45           # scores, decisions and statistics stay
    assert delete(db, mon, day=41) == 0


def test_embeddings_not_yet_in_a_window_of_every_size_are_kept(tmp_path, models, monkeypatch):
    db, mon = tmp_path / "log.db", load_monitor(make_reference(tmp_path / "ref", windows=(20, 40)), models, "v1")
    t = Traffic(db)
    write(monkeypatch, t, 60, day=0)
    run_once(db, mon)                                   # windows of 20: 60 requests; of 40: only the first 40
    assert delete(db, mon, day=100) == 40
    assert embedding_ids(db) == [f"r{i}" for i in range(40, 60)]
    write(monkeypatch, t, 20, day=100)
    run_once(db, mon)                                   # the second window of 40 now holds r40-r79
    assert delete(db, mon, day=100) == 20
    assert embedding_ids(db) == [f"r{i}" for i in range(60, 80)]


def test_deleting_never_changes_a_drift_window(tmp_path, models, monkeypatch):
    ref = make_reference(tmp_path / "ref", windows=(20, 40))
    key = ["window_size", "window_index", "n_requests", "last_rowid", *SIGNALS]
    out = {}
    for name, deleting in [("kept", False), ("deleted", True)]:
        db, mon = tmp_path / f"{name}.db", load_monitor(ref, models, "v1")
        t = Traffic(db, seed=3)
        for day, n in [(0, 50), (10, 30), (45, 55), (90, 25)]:
            write(monkeypatch, t, n, day=day)
            run_once(db, mon)
            if deleting:
                delete(db, mon, day=day, days=30)
        out[name] = [[w[k] for k in key] for w in rows(db, "drift_windows")]
    assert out["deleted"] == out["kept"] and len(out["kept"]) == 8 + 4


def test_nothing_of_the_monitored_model_goes_before_it_has_windows(tmp_path, models, monkeypatch):
    db, mon = tmp_path / "log.db", load_monitor(make_reference(tmp_path / "ref", windows=(20, 40)), models, "v1")
    t = Traffic(db)
    write(monkeypatch, t, 30, day=0)                    # windows of 40: none yet
    write(monkeypatch, t, 6, day=0, models=("v2",))     # only scored by another model: never in a window
    write(monkeypatch, t, 1, day=50)
    run_once(db, mon)
    assert delete(db, mon, day=50) == 6
    assert embedding_ids(db) == [f"r{i}" for i in range(30)] + ["r36"]


def test_the_newest_embedding_stays_so_new_rows_get_higher_numbers(tmp_path, models, monkeypatch):
    db, mon = tmp_path / "log.db", load_monitor(make_reference(tmp_path / "ref", windows=(20,)), models, "v1")
    t = Traffic(db)
    write(monkeypatch, t, 20, day=0)
    run_once(db, mon)
    assert delete(db, mon, day=365) == 19
    kept = rows_by_rowid(db)
    assert [r["request_id"] for r in kept] == ["r19"]
    write(monkeypatch, t, 20, day=365)
    assert min(r["rowid"] for r in rows_by_rowid(db)[1:]) > kept[0]["rowid"]
    s = run_once(db, mon)                               # the drift job still sees the new requests
    assert s["windows"][20] == {"new": 1, "total": 2, "pending_requests": 0}


def test_dry_run_counts_and_deletes_nothing(tmp_path, models, monkeypatch):
    db, mon = tmp_path / "log.db", load_monitor(make_reference(tmp_path / "ref", windows=(20,)), models, "v1")
    t = Traffic(db)
    write(monkeypatch, t, 40, day=0)
    run_once(db, mon)
    write(monkeypatch, t, 1, day=31)
    assert delete(db, mon, day=31, dry_run=True) == 40
    assert len(embedding_ids(db)) == 41
    assert delete(db, mon, day=29.9) == 0               # not old enough yet
    assert delete(db, mon, day=31, batch=7) == 40       # in several transactions


def test_retention_period(monkeypatch):
    monkeypatch.delenv("EMBEDDING_RETENTION_DAYS", raising=False)
    assert retention_days() == 30
    monkeypatch.setenv("EMBEDDING_RETENTION_DAYS", "7")
    assert retention_days() == 7 and retention_days(0) == 0
    for bad in (-1, float("nan")):
        with pytest.raises(ValueError):
            retention_days(bad)
    with pytest.raises(ValueError, match="time zone"):
        delete_old_embeddings("unused.db", "v1", "ref", [20], 30, now=datetime(2030, 1, 1))


def test_command_line(tmp_path, models, monkeypatch, capsys):
    ref = make_reference(tmp_path / "ref", windows=(20,))
    db = tmp_path / "log.db"
    t = Traffic(db)
    write(monkeypatch, t, 20, day=0)
    run_once(db, load_monitor(ref, models, "v1"))
    write(monkeypatch, t, 1, day=0)
    args = ["--log", str(db), "--reference", str(ref), "--model", "v1", "--days", "0"]
    main(args + ["--dry-run"])
    assert capsys.readouterr().out.strip() == "would delete 20 embeddings older than 0 days"
    main(args)
    assert capsys.readouterr().out.strip() == "deleted 20 embeddings older than 0 days"
    assert embedding_ids(db) == ["r20"]


def test_the_drift_job_deletes_after_its_windows(tmp_path, models, monkeypatch):
    ref = make_reference(tmp_path / "ref", windows=(20,))
    yesterday = (datetime.now(timezone.utc) - timedelta(days=1)).isoformat(timespec="milliseconds")
    monkeypatch.delenv("EMBEDDING_RETENTION_DAYS", raising=False)
    for days, kept in [(["--embedding-retention-days", "0"], [f"r{i}" for i in range(40, 45)]),
                       ([], [f"r{i}" for i in range(45)])]:    # default: 30 days, a day-old embedding stays
        db = tmp_path / f"log{len(days)}.db"
        monkeypatch.setattr(pl, "_now", lambda: yesterday)
        Traffic(db).write(45)
        drift_job.main(["--log", str(db), "--reference", str(ref), "--models", str(models), "--model", "v1",
                        "--once", *days])
        assert len(rows(db, "drift_windows")) == 2
        assert embedding_ids(db) == kept    # with 0 days: only the 5 waiting for the next window stay
        assert Reference.load(ref).ref_id == rows(db, "drift_windows")[0]["reference_id"]
