import json
import sqlite3

import joblib
import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from voiceguard.drift import SIGNALS, STAT_COLUMNS
from voiceguard.monitoring import PredictionLog
from voiceguard.monitoring import prediction_log as pl
from voiceguard.monitoring.drift_job import CALIBRATION_KEY, SCORE_SIGNALS, load_monitor, run_once
from voiceguard.monitoring.reference import BASELINE_REAL, FORMAT, Reference
from voiceguard.preprocess import PREPROCESS_VERSION

DIM = 8
NEVER = 1e9   # a threshold no signal reaches
DROP = object()   # calibrate_by_hand: leave this field out


def make_reference(path, windows=(20, 40), thresholds=None, calibrated_for="v1", seed=0, n_real=300, fake_shift=0.0):
    """300 recordings, the first `n_real` real; the others are fakes, shifted by `fake_shift` along dimension 0
    (the one the test models score)."""
    rng = np.random.default_rng(seed)
    n = 300
    thr = {s: NEVER for s in SIGNALS} if thresholds is None else thresholds
    info = {"format": FORMAT, "n": n, "n_real": n_real, "n_fake": n - n_real, "layer": 4,
            "preprocess_version": PREPROCESS_VERSION,
            "alarm": {"windows": list(windows), "consecutive": 2, "calibrated_for_model": calibrated_for,
                      "thresholds": {str(w): dict(thr) for w in windows}}}
    emb = rng.normal(size=(n, DIM))
    emb[n_real:, 0] += fake_shift
    Reference(np.array([f"ref{i}" for i in range(n)]), emb.astype(np.float16),
              rng.normal(size=(n, len(STAT_COLUMNS))), info).save(path)
    return path


@pytest.fixture
def models(tmp_path):
    rng = np.random.default_rng(0)
    x = rng.normal(size=(200, DIM))
    clf = LogisticRegression().fit(x, (x[:, 0] > 0).astype(int))
    root = tmp_path / "models"
    for mid in ["v1", "v2"]:
        (root / mid).mkdir(parents=True)
        joblib.dump(clf, root / mid / "model.joblib")
        (root / mid / "config.json").write_text(json.dumps({
            "layer": 4, "preprocess_version": PREPROCESS_VERSION,
            "thresholds": {"policy_A_1pct_fpr_on_asv_calib": 0.0}}))
    return root


class Traffic:
    """Writes requests to a prediction log the way the service does (one embedding per request)."""

    def __init__(self, path, seed=1):
        self.log = PredictionLog(path)
        self.rng = np.random.default_rng(seed)
        self.n = 0

    def write(self, n, shift=0.0, models=("v1",)):
        for _ in range(n):
            emb = self.rng.normal(size=DIM)
            emb[:4] += shift
            preds = [{"model_id": m, "model_version": m, "score": float(emb[0]), "p_spoof": 0.5,
                      "decision": "fake" if emb[0] >= 0 else "real", "threshold": 0.0, "threshold_low": 0.0}
                     for m in models]
            stats = dict(zip(pl.STAT_COLUMNS, self.rng.normal(size=len(pl.STAT_COLUMNS)) + shift))
            self.log.write({"request_id": f"r{self.n}", "predictions": preds, "duration_s": stats["duration_s"],
                            "audio_stats": stats}, embedding=emb)
            self.n += 1


def rows(db, table):
    con = sqlite3.connect(db)
    con.row_factory = sqlite3.Row
    out = [dict(r) for r in con.execute(f"SELECT * FROM {table} ORDER BY id")]
    con.close()
    return out


def test_full_windows_only_and_the_rest_waits(tmp_path, models):
    mon = load_monitor(make_reference(tmp_path / "ref"), models, "v1")
    db = tmp_path / "log.db"
    t = Traffic(db)
    t.write(50)
    s = run_once(db, mon)
    assert s["windows"][20] == {"new": 2, "total": 2, "pending_requests": 10}
    assert s["windows"][40] == {"new": 1, "total": 1, "pending_requests": 10}
    t.write(30)
    s = run_once(db, mon)
    assert s["windows"][20] == {"new": 2, "total": 4, "pending_requests": 0}
    assert s["windows"][40] == {"new": 1, "total": 2, "pending_requests": 0}
    w20 = [w for w in rows(db, "drift_windows") if w["window_size"] == 20]
    assert [w["window_index"] for w in w20] == [0, 1, 2, 3]
    assert [w["n_requests"] for w in w20] == [20, 40, 60, 80]
    assert all(a["last_rowid"] < b["last_rowid"] for a, b in zip(w20, w20[1:]))


def test_a_run_with_nothing_new_adds_nothing(tmp_path, models):
    mon = load_monitor(make_reference(tmp_path / "ref"), models, "v1")
    db = tmp_path / "log.db"
    Traffic(db).write(45)
    run_once(db, mon)
    s = run_once(db, mon)
    assert all(v["new"] == 0 for v in s["windows"].values()) and s["new_alarms"] == []
    assert len(rows(db, "drift_windows")) == 2 + 1


def test_two_runs_give_the_same_windows_as_one(tmp_path, models):
    mon = load_monitor(make_reference(tmp_path / "ref"), models, "v1")
    once, twice = tmp_path / "once.db", tmp_path / "twice.db"
    Traffic(once, seed=5).write(120)
    run_once(once, mon)
    t = Traffic(twice, seed=5)
    t.write(70)
    run_once(twice, mon)
    t.write(50)
    run_once(twice, mon)
    key = ["window_size", "window_index", "n_requests", *SIGNALS]
    assert [[w[k] for k in key] for w in rows(once, "drift_windows")] == \
        sorted([[w[k] for k in key] for w in rows(twice, "drift_windows")])


def test_requests_scored_only_by_another_model_are_skipped(tmp_path, models):
    mon = load_monitor(make_reference(tmp_path / "ref", windows=(20,)), models, "v1")
    db = tmp_path / "log.db"
    t = Traffic(db)
    t.write(10)
    t.write(15, models=("v2",))          # e.g. /v1/predict?model=v2
    t.write(10, models=("v1", "v2"))     # model=all: two prediction rows, one request
    s = run_once(db, mon)
    assert s["windows"][20] == {"new": 1, "total": 1, "pending_requests": 0}


def test_alarm_needs_two_windows_in_a_row_and_then_starts_again(tmp_path, models):
    thr = {s: NEVER for s in SIGNALS} | {"novelty_rate": 0.5}
    mon = load_monitor(make_reference(tmp_path / "ref", windows=(20,), thresholds=thr), models, "v1")
    db = tmp_path / "log.db"
    t = Traffic(db)
    for shift in [0, 0, 6, 0, 6, 6]:     # windows 0..5: one shifted window alone, then two in a row
        t.write(20, shift=shift)
    s = run_once(db, mon)
    assert [(a["signal"], a["window_index"]) for a in s["new_alarms"]] == [("novelty_rate", 5)]
    over = [w["over"] for w in rows(db, "drift_windows")]
    assert over == ["", "", "novelty_rate", "", "novelty_rate", "novelty_rate"]
    t.write(40, shift=6)                 # windows 6, 7: the counter started again after window 5
    s = run_once(db, mon)
    assert [(a["signal"], a["window_index"]) for a in s["new_alarms"]] == [("novelty_rate", 7)]
    alarms = rows(db, "drift_alarms")
    assert [(a["window_index"], a["n_requests"], a["threshold"]) for a in alarms] == [(5, 120, 0.5), (7, 160, 0.5)]


def test_score_signals_cannot_alarm_for_a_model_without_thresholds(tmp_path, models):
    zero = {s: 0.0 for s in SIGNALS}     # every signal above 0 counts as over the threshold
    ref = make_reference(tmp_path / "ref", windows=(20,), thresholds=zero, calibrated_for="v1")
    db = tmp_path / "log.db"
    Traffic(db).write(60, models=("v1", "v2"))
    v1 = run_once(db, load_monitor(ref, models, "v1"))
    v2 = run_once(db, load_monitor(ref, models, "v2"))
    assert any(a["signal"] in SCORE_SIGNALS for a in v1["new_alarms"])
    assert v2["new_alarms"] and not any(a["signal"] in SCORE_SIGNALS for a in v2["new_alarms"])
    for w in rows(db, "drift_windows"):
        if w["model_id"] == "v2":
            assert not set(w["over"].split(",")) & SCORE_SIGNALS
            assert all(w[s] is not None for s in SIGNALS)   # still recorded


def test_another_model_or_reference_starts_at_window_zero(tmp_path, models):
    db = tmp_path / "log.db"
    Traffic(db).write(40, models=("v1", "v2"))
    ref_a = make_reference(tmp_path / "ref_a", windows=(20,), seed=0)
    ref_b = make_reference(tmp_path / "ref_b", windows=(20,), seed=1)
    for ref, model in [(ref_a, "v1"), (ref_a, "v2"), (ref_b, "v1")]:
        s = run_once(db, load_monitor(ref, models, model))
        assert s["windows"][20] == {"new": 2, "total": 2, "pending_requests": 0}
    assert len({(w["model_id"], w["reference_id"]) for w in rows(db, "drift_windows")}) == 3


def test_model_with_another_encoder_layer_is_refused(tmp_path, models):
    cfg = json.loads((models / "v1" / "config.json").read_text())
    (models / "v1" / "config.json").write_text(json.dumps(cfg | {"layer": 6}))
    with pytest.raises(ValueError):
        load_monitor(make_reference(tmp_path / "ref"), models, "v1")


def test_empty_log_is_fine(tmp_path, models):
    mon = load_monitor(make_reference(tmp_path / "ref"), models, "v1")
    s = run_once(tmp_path / "new.db", mon)
    assert s["windows"][20] == {"new": 0, "total": 0, "pending_requests": 0} and s["new_alarms"] == []


def calibrate_by_hand(models, model_id, ref_path, thresholds, **fields):
    """Writes a drift_calibration into the model's config.json, as voiceguard.monitoring.drift_calibrate does
    (a field given as DROP is left out)."""
    path = models / model_id / "config.json"
    cfg = json.loads(path.read_text())
    cal = {"reference_id": Reference.load(ref_path).ref_id,
           "decision_threshold": cfg["thresholds"]["policy_A_1pct_fpr_on_asv_calib"],
           "score_baseline": BASELINE_REAL, "thresholds": thresholds} | fields
    cfg[CALIBRATION_KEY] = {k: v for k, v in cal.items() if v is not DROP}
    path.write_text(json.dumps(cfg))


def test_a_models_own_score_thresholds_let_it_alarm(tmp_path, models):
    zero = {s: 0.0 for s in SIGNALS}
    ref = make_reference(tmp_path / "ref", windows=(20,), thresholds=zero, calibrated_for="v1")
    calibrate_by_hand(models, "v2", ref, {"20": {"score_ks": -1.0, "pred_fake_shift": -2.0}})
    mon = load_monitor(ref, models, "v2")
    assert mon.thresholds[20] == zero | {"score_ks": -1.0, "pred_fake_shift": -2.0}
    db = tmp_path / "log.db"
    Traffic(db).write(40, models=("v2",))
    s = run_once(db, mon)
    assert {a["signal"] for a in s["new_alarms"]} >= SCORE_SIGNALS
    alarms = {a["signal"]: a["threshold"] for a in rows(db, "drift_alarms")}
    assert alarms["score_ks"] == -1.0 and alarms["pred_fake_shift"] == -2.0


def test_own_thresholds_compare_with_the_references_real_recordings(tmp_path, models):
    """As drift_calibrate calibrated them: the reference's 50 fakes (scoring high) are left out of the score-based
    signals of a model with its own thresholds; a model without them keeps the whole reference."""
    ref = make_reference(tmp_path / "ref", windows=(20,), n_real=250, fake_shift=6.0)
    calibrate_by_hand(models, "v2", ref, {"20": {"score_ks": NEVER, "pred_fake_shift": NEVER}})
    clf = joblib.load(models / "v2" / "model.joblib")
    scores = clf.decision_function(Reference.load(ref).embedding.astype(np.float32))
    own, whole = load_monitor(ref, models, "v2").reference, load_monitor(ref, models, "v1").reference
    assert np.allclose(own.scores, scores[:250]) and np.allclose(whole.scores, scores)
    assert own.pred_fake_rate == pytest.approx((scores[:250] >= 0).mean())
    assert whole.pred_fake_rate == pytest.approx((scores >= 0).mean()) and whole.pred_fake_rate > own.pred_fake_rate + 0.05
    db = tmp_path / "log.db"
    Traffic(db).write(20, models=("v2",))
    run_once(db, load_monitor(ref, models, "v2"))
    logged = np.array([r["score"] for r in rows(db, "predictions")])
    (w,) = rows(db, "drift_windows")
    assert w["pred_fake_shift"] == pytest.approx(abs((logged >= 0).mean() - own.pred_fake_rate))


def test_own_thresholds_take_the_place_of_the_references_for_its_model(tmp_path, models):
    thr = {s: NEVER for s in SIGNALS}
    ref = make_reference(tmp_path / "ref", windows=(20,), thresholds=thr, calibrated_for="v1")
    calibrate_by_hand(models, "v1", ref, {"20": {"score_ks": 0.3, "pred_fake_shift": 0.2}})
    assert load_monitor(ref, models, "v1").thresholds[20] == thr | {"score_ks": 0.3, "pred_fake_shift": 0.2}


@pytest.mark.parametrize("change", [
    {"reference_id": "000000000000"},
    {"score_baseline": DROP},           # written by drift_calibrate before 2026-12-27: whole reference
    {"score_baseline": None},
    {"score_baseline": "reference"},
    {"decision_threshold": 0.5},
    {"thresholds": {"40": {"score_ks": 0.3, "pred_fake_shift": 0.2}}},
    {"thresholds": {"20": {"score_ks": 0.3}}},
])
def test_own_thresholds_for_another_reference_threshold_or_window_are_not_used(tmp_path, models, caplog, change):
    ref = make_reference(tmp_path / "ref", windows=(20,), calibrated_for="v1")
    calibrate_by_hand(models, "v2", ref, **({"thresholds": {"20": {"score_ks": 0.3, "pred_fake_shift": 0.2}}} | change))
    mon = load_monitor(ref, models, "v2")
    assert all(mon.thresholds[20][s] is None for s in SCORE_SIGNALS)
    assert all(mon.thresholds[20][s] == NEVER for s in set(SIGNALS) - SCORE_SIGNALS)
    assert "not used" in caplog.text
