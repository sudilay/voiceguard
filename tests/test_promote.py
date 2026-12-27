import json
import sqlite3

import joblib
import pytest

from voiceguard.monitoring.promote import check_promotion, check_rollback, main, record, served_before
from voiceguard.monitoring.review import record as record_review
from voiceguard.preprocess import PREPROCESS_VERSION

from test_review import make_checkset

ACCEPTED = {"R1": True, "R2": True, "R3": True, "R4": True, "accepted": True, "champion": "v1",
            "checked_at": "2026-12-27T07:13:02+00:00"}


def write_model(models, model_id, version=None, layer=4, **cfg):
    d = models / model_id
    d.mkdir(parents=True)
    joblib.dump({"a": "model"}, d / "model.joblib")
    (d / "config.json").write_text(json.dumps({"version": version or model_id, "layer": layer,
                                               "preprocess_version": PREPROCESS_VERSION, **cfg}))


def review_result(gap_tools=()):
    return {"tools": {"asvspoof2019": {"n_fake": 100, "n_real": 100, "eer": 1.5, "caught": 90.0, "false_alarms": 0.5}},
            "gap_points": 10.0, "threshold": 7.9, "gap_tools": list(gap_tools),
            "decision": "retrain" if gap_tools else "none"}


@pytest.fixture
def setup(tmp_path):
    """v1 served (no approval yet), v4 accepted against v1; the check set; an empty log."""
    models = tmp_path / "models"
    write_model(models, "v1")
    write_model(models, "v3")                     # exists, never served
    write_model(models, "v4", "v4-candidate", acceptance=ACCEPTED)
    cs = make_checkset(tmp_path / "cs")
    return models, cs, tmp_path / "log.db"


def promotions(db):
    con = sqlite3.connect(db)
    con.row_factory = sqlite3.Row
    try:
        return [dict(r) for r in con.execute("SELECT * FROM promotions ORDER BY id")]
    finally:
        con.close()


def args(models, cs_dir, db, *extra, model="v4"):
    return ["--model", model, "--approved-by", "Furkan", "--reason", "piper and kokoro gap in review 1",
            "--models", str(models), "--checkset", str(cs_dir), "--log", str(db), "--served", "v1", *extra]


def test_a_checked_model_is_approved_and_recorded(setup, tmp_path, capsys):
    models, cs, db = setup
    rid = record_review(db, "v4", "v4-candidate", cs.set_id, "candidate", review_result())
    main(args(models, tmp_path / "cs", db))
    out = capsys.readouterr().out
    assert "DEFAULT_MODEL=v4" in out and "docker compose up -d" in out
    [row] = promotions(db)
    assert {k: row[k] for k in ["kind", "from_model", "to_model", "to_version", "approved_by", "review_id",
                                "despite_gap"]} == \
        {"kind": "promote", "from_model": "v1", "to_model": "v4", "to_version": "v4-candidate",
         "approved_by": "Furkan", "review_id": rid, "despite_gap": 0}
    assert row["reason"] == "piper and kokoro gap in review 1"
    assert json.loads(row["acceptance"]) == ACCEPTED


@pytest.mark.parametrize("change, message", [
    (dict(acceptance=None), "no acceptance check"),
    (dict(acceptance={**ACCEPTED, "R2": False, "accepted": False}), r"failed the acceptance rules \(R2\)"),
    (dict(acceptance={**ACCEPTED, "champion": "v2"}), "accepted against v2, but v1 is served"),
    (dict(layer=12), "does not match"),
])
def test_a_model_without_passed_acceptance_is_refused(tmp_path, change, message):
    models = tmp_path / "models"
    cfg = {"acceptance": ACCEPTED, **change}
    if cfg["acceptance"] is None:
        del cfg["acceptance"]
    write_model(models, "v4", "v4-candidate", **cfg)
    cs = make_checkset(tmp_path / "cs")
    record_review(tmp_path / "log.db", "v4", "v4-candidate", cs.set_id, "candidate", review_result())
    with pytest.raises(ValueError, match=message):
        check_promotion(models, "v4", "v1", tmp_path / "log.db", cs.set_id)


def test_the_review_must_be_of_this_version_on_the_current_check_set(setup):
    models, cs, db = setup
    with pytest.raises(ValueError, match="has no review"):
        check_promotion(models, "v4", "v1", db, cs.set_id)
    record_review(db, "v4", "v4-older", cs.set_id, "candidate", review_result())       # another model file
    with pytest.raises(ValueError, match="has no review"):
        check_promotion(models, "v4", "v1", db, cs.set_id)
    record_review(db, "v4", "v4-candidate", "othercheckset", "candidate", review_result())
    with pytest.raises(ValueError, match="used check set othercheckset"):
        check_promotion(models, "v4", "v1", db, cs.set_id)
    rid = record_review(db, "v4", "v4-candidate", cs.set_id, "candidate", review_result())
    assert check_promotion(models, "v4", "v1", db, cs.set_id)["review_id"] == rid


def test_a_gap_in_the_newest_review_needs_despite_gap(setup, tmp_path):
    models, cs, db = setup
    record_review(db, "v4", "v4-candidate", cs.set_id, "candidate", review_result())
    rid = record_review(db, "v4", "v4-candidate", cs.set_id, "candidate", review_result(["kokoro"]))
    with pytest.raises(ValueError, match=r"review \d+ of v4 found a gap \(kokoro\)"):
        check_promotion(models, "v4", "v1", db, cs.set_id)
    assert check_promotion(models, "v4", "v1", db, cs.set_id, despite_gap=True)["review_id"] == rid
    main(args(models, tmp_path / "cs", db, "--despite-gap"))
    assert promotions(db)[0]["despite_gap"] == 1


def test_the_served_model_or_a_missing_one_is_refused(setup):
    models, cs, db = setup
    with pytest.raises(ValueError, match="already the served model"):
        check_promotion(models, "v1", "v1", db, cs.set_id)
    with pytest.raises(ValueError, match="no model in"):
        check_promotion(models, "v9", "v1", db, cs.set_id)


def test_a_refused_approval_exits_and_records_nothing(setup, tmp_path, capsys):
    models, cs, db = setup
    with pytest.raises(SystemExit) as e:
        main(args(models, tmp_path / "cs", db))                   # no review yet
    assert e.value.code == 1
    assert "not approved: v4 (v4-candidate) has no review" in capsys.readouterr().err
    assert not db.exists() or "promotions" not in {r[0] for r in sqlite3.connect(db).execute(
        "SELECT name FROM sqlite_master WHERE type = 'table'")}


def test_the_served_model_defaults_to_default_model(setup, tmp_path, monkeypatch, capsys):
    models, cs, db = setup
    record_review(db, "v4", "v4-candidate", cs.set_id, "candidate", review_result())
    monkeypatch.setenv("DEFAULT_MODEL", "v2")
    a = args(models, tmp_path / "cs", db)
    with pytest.raises(SystemExit):
        main(a[:a.index("--served")])                          # served = DEFAULT_MODEL = v2, accepted against v1
    assert "accepted against v1, but v2 is served" in capsys.readouterr().err


def test_a_rollback_goes_back_to_a_model_served_before_without_checks(setup, tmp_path):
    models, cs, db = setup
    assert served_before(db) == {"v1"}                         # no log yet: the first model
    check_rollback(models, "v1", "v4", db)                     # v4 served without a record: v1 is still allowed
    record_review(db, "v4", "v4-candidate", cs.set_id, "candidate", review_result())
    main(args(models, tmp_path / "cs", db))
    with pytest.raises(ValueError, match="v3 was never served"):
        check_rollback(models, "v3", "v4", db)
    with pytest.raises(ValueError, match="already the served model"):
        check_rollback(models, "v4", "v4", db)
    main(["--model", "v1", "--rollback", "--approved-by", "Furkan", "--reason", "false alarms", "--models",
          str(models), "--log", str(db), "--served", "v4"])    # no check set needed
    rows = promotions(db)
    assert [(r["kind"], r["from_model"], r["to_model"]) for r in rows] == [("promote", "v1", "v4"), ("rollback", "v4", "v1")]
    assert rows[1]["acceptance"] is None and rows[1]["review_id"] is None
    assert served_before(db) == {"v1", "v4"}


def test_a_rollback_to_a_model_whose_folder_is_gone_is_refused(setup):
    models, cs, db = setup
    record(db, "rollback", "v1", "v0", "v0", "Furkan", "old")   # v0 was served once, its folder is gone
    with pytest.raises(ValueError, match="no model in"):
        check_rollback(models, "v0", "v1", db)


def test_an_approval_needs_a_name_a_reason_and_a_kind(tmp_path):
    db = tmp_path / "log.db"
    with pytest.raises(ValueError, match="who approved it and why"):
        record(db, "promote", "v1", "v4", "v4", "  ", "reason")
    with pytest.raises(ValueError, match="who approved it and why"):
        record(db, "promote", "v1", "v4", "v4", "Furkan", "")
    with pytest.raises(ValueError, match="kind must be one of"):
        record(db, "deploy", "v1", "v4", "v4", "Furkan", "reason")
