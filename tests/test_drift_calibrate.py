import hashlib
import json

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from voiceguard.drift import STAT_COLUMNS
from voiceguard.monitoring.drift_calibrate import calibrate, calibration_pools, main, no_drift_stream
from voiceguard.monitoring.drift_job import CALIBRATION_KEY, SCORE_SIGNALS
from voiceguard.monitoring.reference import BASELINE_REAL, Reference, build_reference, known_fake_halves
from voiceguard.preprocess import PREPROCESS_VERSION

DIM = 8


def _meta(rng, parts, prefix):
    rows = [(split, label) for split, label, n in parts for _ in range(n)]
    m = pd.DataFrame(rows, columns=["split", "label"])
    m.insert(0, "utt_id", [f"{prefix}{i:05d}" for i in range(len(m))])
    m["ok"] = True
    m["preprocess_version"] = PREPROCESS_VERSION
    for c in STAT_COLUMNS:
        m[c] = rng.normal(size=len(m))
    return m


@pytest.fixture
def k2(tmp_path):
    """A small K2 cache with the splits the reference and the calibration streams draw from. Fakes
    differ from real speech along dimension 0; drift_live is a little shifted, so its scores differ
    from the reference's."""
    rng = np.random.default_rng(0)
    other = _meta(rng, [("drift_ref", 0, 960), ("drift_live", 0, 2010), ("lib_ref", 1, 30)], "ls")
    other.loc[[5, 1000], "ok"] = False            # one drift_ref and one drift_live row K2 could not read
    asv = _meta(rng, [("asv_train", 1, 40), ("asv_calib", 1, 110), ("asv_calib", 0, 30), ("asv_val", 1, 110)], "LA_")
    path = tmp_path / "k2"
    path.mkdir()
    for part, m in [("asv", asv), ("other", other)]:
        x = rng.normal(size=(len(m), DIM))
        x[:, 0] += 3 * m.label.values + 0.3 * m.split.eq("drift_live").values
        m.to_csv(path / f"meta_{part}.csv", index=False)
        np.save(path / f"emb_{part}_L4.npy", x.astype(np.float16))
    return path


@pytest.fixture
def reference(tmp_path, k2):
    thr = {"c2st_auc": 0.7, "novelty_rate": 0.04, "score_ks": 0.12, "pred_fake_shift": 0.06, "stats_psi": 0.3}
    report = tmp_path / "k4_report.json"
    report.write_text(json.dumps({"dry_run": False, "stream_len": 2000, "alarm_thresholds": {"200": thr, "400": thr}}))
    build_reference(k2, report).save(tmp_path / "ref")
    return tmp_path / "ref"


def _clf(direction):
    rng = np.random.default_rng(0)
    clf = LogisticRegression().fit(rng.normal(size=(20, DIM)), np.r_[np.zeros(10), np.ones(10)])
    clf.coef_ = np.asarray(direction, dtype=float)[None, :]
    clf.intercept_ = np.zeros(1)
    return clf


@pytest.fixture
def models(tmp_path):
    root = tmp_path / "models"
    for mid, direction, thr in [("v1", np.eye(DIM)[0], 1.5), ("v4", np.eye(DIM)[0] + np.eye(DIM)[1], 2.0)]:
        (root / mid).mkdir(parents=True)
        joblib.dump(_clf(direction), root / mid / "model.joblib")
        (root / mid / "config.json").write_text(json.dumps({
            "layer": 4, "preprocess_version": PREPROCESS_VERSION, "version": mid,
            "thresholds": {"policy_A_1pct_fpr_on_asv_calib": thr, "policy_B_strictest_of_asv_and_lib_calib": 2.5}}))
    return root


def by_hand(k2, ref_path, models_root, model_id):
    """The calibration written out step by step: 20 streams (k4_drift.py's seeds 1000-1019) of 2,000 real
    drift_live recordings, windows of 200 and 400, against the reference's 950 real recordings (its first
    rows), the 0.99 quantile."""
    other = pd.read_csv(k2 / "meta_other.csv")
    emb = np.load(k2 / "emb_other_L4.npy").astype(np.float32)
    real = np.where(other.split.eq("drift_live") & other.ok)[0]
    clf = joblib.load(models_root / model_id / "model.joblib")
    thr = json.loads((models_root / model_id / "config.json").read_text())["thresholds"]["policy_A_1pct_fpr_on_asv_calib"]
    scores = clf.decision_function(emb[real])
    ref = Reference.load(ref_path)
    assert ref.info["n_real"] == 950
    ref_scores = clf.decision_function(ref.embedding[:950].astype(np.float32))
    out = {}
    for w in (200, 400):
        ks, shift = [], []
        for seed in range(1000, 1020):
            s = scores[no_drift_stream(seed, len(real), 0, known_fake=0.0)]
            for start in range(0, 2000, w):
                win = s[start:start + w]
                cdf = lambda a, x: np.searchsorted(np.sort(a), x, side="right") / len(a)  # noqa: E731
                grid = np.r_[ref_scores, win]
                ks.append(np.max(np.abs(cdf(ref_scores, grid) - cdf(win, grid))))
                shift.append(abs((win >= thr).mean() - (ref_scores >= thr).mean()))
        out[str(w)] = {"pred_fake_shift": np.quantile(shift, 0.99), "score_ks": np.quantile(ks, 0.99)}
    return out


def assert_close(got, expected):
    assert set(got) == set(expected)
    for w in expected:
        assert set(got[w]) == SCORE_SIGNALS == set(expected[w])
        for s in SCORE_SIGNALS:
            assert got[w][s] == pytest.approx(expected[w][s], abs=1e-12)


def test_a_stream_has_the_experiments_mix_without_repeats():
    n_real, n_known = 1950, 120
    idx = no_drift_stream(1000, n_real, n_known)
    assert len(idx) == 2000 and len(set(idx)) == 2000
    fake = idx >= n_real
    assert fake[:800].sum() == 40 and fake[800:].sum() == 60      # 5 % before and after the change at 800
    assert idx.min() >= 0 and idx.max() < n_real + n_known
    assert (no_drift_stream(1000, n_real, n_known) == idx).all()
    assert not (no_drift_stream(1001, n_real, n_known) == idx).all()


def test_the_streams_are_the_experiments():
    """With the real pool sizes (2,204 drift_live recordings, 11,148 known fakes) these streams gave
    k4_report.json's thresholds for v1 exactly (2026-12-27). Another value means other streams, for
    example after a numpy that draws differently."""
    for seed, first, digest in [(1000, [381, 8534, 2050, 340, 1284, 1977], "8af87efd0f21d1b1"),
                                (1019, [808, 1051, 1136, 379, 2149, 288], "a3f9eee7111a093c")]:
        idx = no_drift_stream(seed, 2204, 11148)
        assert idx[:6].tolist() == first
        assert hashlib.sha256(idx.astype(np.int64).tobytes()).hexdigest()[:16] == digest


def test_a_stream_without_known_fakes_is_real_speech_only():
    idx = no_drift_stream(1000, 2204, 0, known_fake=0.0)
    assert len(idx) == 2000 and len(set(idx)) == 2000 and idx.min() >= 0 and idx.max() < 2204
    assert (no_drift_stream(1000, 2204, 11148, known_fake=0.0) == idx).all()     # the fakes pool is not drawn


def test_too_small_pools_are_refused():
    with pytest.raises(ValueError, match="1900 real"):
        no_drift_stream(1000, 1899, 500)
    with pytest.raises(ValueError, match="100 known fakes"):
        no_drift_stream(1000, 5000, 99)
    with pytest.raises(ValueError, match="2000 real"):
        no_drift_stream(1000, 1999, 0, known_fake=0.0)


def test_pools_are_drift_live_and_the_second_half_of_the_known_fakes(k2, reference):
    asv, other = (pd.read_csv(k2 / f"meta_{p}.csv") for p in ("asv", "other"))
    real, known = calibration_pools(asv, other)
    assert (other.split.values[real] == "drift_live").all() and len(real) == 2009 and 1000 not in real
    first, second = known_fake_halves(asv)
    assert (known == second).all() and not set(first) & set(second)
    assert len(first) + len(second) == 220 and (asv.label.values[known] == 1).all()
    ids = set(Reference.load(reference).utt_id)
    assert not ids & set(other.utt_id.values[real]) and not ids & set(asv.utt_id.values[known])


def test_thresholds_are_the_quantile_over_the_no_drift_windows(k2, reference, models):
    cal = calibrate(k2, reference, models, "v4")
    expected = by_hand(k2, reference, models, "v4")
    assert set(cal["thresholds"]) == {"200", "400"}
    assert_close(cal["thresholds"], expected)
    assert cal["reference_id"] == Reference.load(reference).ref_id
    assert cal["decision_threshold"] == 2.0
    assert cal["pools"] == {"real": 2009}
    assert cal["score_baseline"] == BASELINE_REAL


def test_the_references_fakes_are_left_out(k2, reference, models):
    """The fixture's 50 ASVspoof fakes in the reference score high: the whole reference's flagged share is
    far above its real recordings', and only the latter is the baseline."""
    clf = joblib.load(models / "v4" / "model.joblib")
    ref = Reference.load(reference)
    s = clf.decision_function(ref.embedding.astype(np.float32))
    cal = calibrate(k2, reference, models, "v4")
    assert cal["reference_real_pred_fake_rate"] == pytest.approx((s[:950] >= 2.0).mean())
    assert (s >= 2.0).mean() > cal["reference_real_pred_fake_rate"] + 0.02


def test_each_model_gets_its_own_thresholds(k2, reference, models):
    v1, v4 = (calibrate(k2, reference, models, m) for m in ("v1", "v4"))
    assert v1["thresholds"] != v4["thresholds"]
    assert_close(v1["thresholds"], by_hand(k2, reference, models, "v1"))
    assert v1["decision_threshold"] == 1.5


def test_the_decision_threshold_is_policy_a(k2, reference, models):
    cfg = json.loads((models / "v4" / "config.json").read_text())
    cfg["thresholds"]["policy_A_1pct_fpr_on_asv_calib"] = 1e9      # nothing is flagged: no shift at all (at
    # policy B, 2.5, some are)
    (models / "v4" / "config.json").write_text(json.dumps(cfg))
    cal = calibrate(k2, reference, models, "v4")
    assert all(t["pred_fake_shift"] == 0 for t in cal["thresholds"].values())
    assert all(t["score_ks"] > 0 for t in cal["thresholds"].values())


def test_a_reference_that_overlaps_the_streams_is_refused(tmp_path, k2, reference, models):
    ref = Reference.load(reference)
    other = pd.read_csv(k2 / "meta_other.csv")
    utt = ref.utt_id.copy()
    utt[0] = other.utt_id[other.split.eq("drift_live")].iloc[0]
    Reference(utt, ref.embedding, ref.stats, ref.info).save(tmp_path / "bad_ref")
    with pytest.raises(ValueError, match="not the reference built from this cache"):
        calibrate(k2, tmp_path / "bad_ref", models, "v4")


def test_another_layer_is_refused(k2, reference, models):
    cfg = json.loads((models / "v4" / "config.json").read_text())
    (models / "v4" / "config.json").write_text(json.dumps(cfg | {"layer": 6}))
    with pytest.raises(ValueError, match="layer"):
        calibrate(k2, reference, models, "v4")


def test_main_writes_the_calibration_and_keeps_the_rest(k2, reference, models, capsys):
    before = json.loads((models / "v4" / "config.json").read_text())
    main(["--k2", str(k2), "--reference", str(reference), "--models", str(models), "--model", "v4"])
    after = json.loads((models / "v4" / "config.json").read_text())
    assert {k: v for k, v in after.items() if k != CALIBRATION_KEY} == before
    assert_close(after[CALIBRATION_KEY]["thresholds"], by_hand(k2, reference, models, "v4"))
    assert not (models / "v4" / "config.json.part").exists()
    assert "window 200" in capsys.readouterr().out
    with pytest.raises(FileNotFoundError):
        main(["--k2", str(k2), "--reference", str(reference), "--models", str(models), "--model", "v9"])
