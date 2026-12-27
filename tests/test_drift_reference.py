import json

import numpy as np
import pandas as pd
import pytest

from voiceguard.drift import STAT_COLUMNS
from voiceguard.monitoring.reference import BASELINE_REAL, Reference, build_reference, select_reference
from voiceguard.preprocess import PREPROCESS_VERSION
from voiceguard.splits import _stable_rank

DIM = 8


def _meta(rng, parts: list[tuple[str, int, int]], prefix: str) -> pd.DataFrame:
    """Rows of a K2 metadata file: (split, label, count) per part."""
    rows = [(split, label) for split, label, n in parts for _ in range(n)]
    m = pd.DataFrame(rows, columns=["split", "label"])
    m.insert(0, "utt_id", [f"{prefix}{i:05d}" for i in range(len(m))])
    m["ok"] = True
    m["preprocess_version"] = PREPROCESS_VERSION
    for c in STAT_COLUMNS:
        m[c] = rng.normal(size=len(m))
    return m


@pytest.fixture
def metas():
    rng = np.random.default_rng(0)
    other = _meta(rng, [("drift_ref", 0, 1001), ("drift_live", 0, 100), ("lib_ref", 1, 50)], "ls")
    other.loc[3, "ok"] = False      # a file K2 could not read is never drawn
    asv = _meta(rng, [("asv_train", 1, 50), ("asv_calib", 1, 60), ("asv_calib", 0, 20), ("asv_val", 1, 60)], "LA_")
    return asv, other


@pytest.fixture
def k2_dir(tmp_path, metas):
    asv, other = metas
    rng = np.random.default_rng(1)
    for part, m in [("asv", asv), ("other", other)]:
        m.to_csv(tmp_path / f"meta_{part}.csv", index=False)
        np.save(tmp_path / f"emb_{part}_L4.npy", rng.normal(size=(len(m), DIM)).astype(np.float16))
    return tmp_path


@pytest.fixture
def k4_report(tmp_path):
    thr = {"c2st_auc": 0.72, "novelty_rate": 0.04, "score_ks": 0.12, "pred_fake_shift": 0.06, "stats_psi": 0.3}
    p = tmp_path / "k4_report.json"
    p.write_text(json.dumps({"dry_run": False, "stream_len": 2000, "alarm_thresholds": {"200": thr, "400": thr}}))
    return p


def test_selection_counts_and_pools(metas):
    asv, other = metas
    rows_other, rows_asv = select_reference(asv, other)
    assert len(rows_other) == 950 and len(set(rows_other)) == 950
    assert (other.split.values[rows_other] == "drift_ref").all() and 3 not in rows_other
    assert len(rows_asv) == 50 and len(set(rows_asv)) == 50
    assert set(asv.split.values[rows_asv]) <= {"asv_calib", "asv_val"} and (asv.label.values[rows_asv] == 1).all()
    # only the first half of the known fakes (by stable rank) may be in the reference
    known = asv[asv.split.isin(["asv_calib", "asv_val"]) & (asv.label == 1)]
    rank = dict(zip(known.utt_id, _stable_rank(known.utt_id.values)))
    median = np.median(list(rank.values()))
    assert all(rank[u] <= median for u in asv.utt_id.values[rows_asv])


def test_selection_is_deterministic(metas):
    a = select_reference(*metas)
    b = select_reference(*metas)
    assert all(np.array_equal(x, y) for x, y in zip(a, b))


def test_selection_matches_the_interim_experiment_draw(metas):
    """k4_drift.py draws positions in the concatenation of meta_asv and meta_other."""
    asv, other = metas
    M = pd.concat([asv, other], ignore_index=True)
    keep = M.ok.values
    M = M[keep].reset_index(drop=True)
    known = np.where(M.split.isin(["asv_calib", "asv_val"]).values & (M.label.values == 1))[0]
    rank = _stable_rank(M.utt_id.values[known])
    rng = np.random.default_rng(12345)
    k4 = np.r_[rng.choice(np.where(M.split.eq("drift_ref").values)[0], 950, replace=False),
               rng.choice(known[rank <= np.median(rank)], 50, replace=False)]
    rows_other, rows_asv = select_reference(asv, other)
    assert list(M.utt_id.values[k4]) == list(other.utt_id.values[rows_other]) + list(asv.utt_id.values[rows_asv])


def test_build_save_load(tmp_path, k2_dir, k4_report, metas):
    ref = build_reference(k2_dir, k4_report)
    assert ref.embedding.shape == (1000, DIM) and ref.embedding.dtype == np.float16
    assert ref.stats.shape == (1000, len(STAT_COLUMNS))
    assert (ref.info["n_real"], ref.info["n_fake"]) == (950, 50)
    asv, other = metas
    first = other.set_index("utt_id").loc[ref.utt_id[0], STAT_COLUMNS].to_numpy(float)
    assert np.allclose(ref.stats[0], first)   # the stats went through a CSV file

    ref.save(tmp_path / "ref")
    back = Reference.load(tmp_path / "ref")
    assert list(back.utt_id) == list(ref.utt_id)
    assert np.array_equal(back.embedding, ref.embedding) and np.array_equal(back.stats, ref.stats)
    assert back.alarm_thresholds(200) == json.loads(k4_report.read_text())["alarm_thresholds"]["200"]
    assert len(back.ref_id) == 12 and back.ref_id == Reference.load(tmp_path / "ref").ref_id


def test_reference_scores_come_from_the_given_model(tmp_path, k2_dir, k4_report):
    class FirstDim:
        def decision_function(self, x):
            return x[:, 0]

    ref = build_reference(k2_dir, k4_report)
    rm = ref.model(FirstDim(), threshold=0.0)
    assert np.allclose(rm.scores, ref.embedding[:, 0].astype(np.float32))
    assert rm.pred_fake_rate == pytest.approx((ref.embedding[:, 0] >= 0).mean())


def test_the_real_recordings_come_first(k2_dir, k4_report, metas):
    """Reference.real_rows relies on build_reference storing the real recordings before the known fakes."""
    asv, other = metas
    ref = build_reference(k2_dir, k4_report)
    real = set(other.utt_id[other.label.eq(0)])
    assert ref.real_rows.tolist() == list(range(950))
    assert all(u in real for u in ref.utt_id[ref.real_rows])
    assert set(ref.utt_id[950:]) <= set(asv.utt_id[asv.label.eq(1)])


def test_score_signals_can_compare_with_the_real_recordings_only(k2_dir, k4_report):
    class FirstDim:
        def decision_function(self, x):
            return x[:, 0]

    ref = build_reference(k2_dir, k4_report)
    ref.embedding[950:, 0] = 5          # the known fakes score high
    whole, real = ref.model(FirstDim(), threshold=1.0), ref.model(FirstDim(), threshold=1.0, score_baseline=BASELINE_REAL)
    first = ref.embedding[:950, 0].astype(np.float32)
    assert np.allclose(real.scores, first) and len(whole.scores) == 1000
    assert real.pred_fake_rate == pytest.approx((first >= 1.0).mean())
    assert whole.pred_fake_rate == pytest.approx(((first >= 1.0).sum() + 50) / 1000)
    # the embedding and audio signals still use the whole reference
    assert real.z_ref.shape == whole.z_ref.shape == (1000, real.z_ref.shape[1])
    assert np.array_equal(real.stats, whole.stats) and real.novelty_cut == whole.novelty_cut
    with pytest.raises(ValueError, match="score baseline"):
        ref.model(FirstDim(), threshold=1.0, score_baseline="live")


@pytest.mark.parametrize("n_real", [None, 0, 1001])
def test_a_reference_without_a_usable_real_count_is_refused(k2_dir, k4_report, n_real):
    ref = build_reference(k2_dir, k4_report)
    ref.info.pop("n_real") if n_real is None else ref.info.update(n_real=n_real)
    with pytest.raises(ValueError, match="n_real"):
        ref.real_rows


def test_dry_run_report_is_refused(k2_dir, tmp_path):
    p = tmp_path / "dry.json"
    p.write_text(json.dumps({"dry_run": True, "stream_len": 2000, "alarm_thresholds": {}}))
    with pytest.raises(ValueError):
        build_reference(k2_dir, p)


def test_unknown_format_is_refused(tmp_path, k2_dir, k4_report):
    ref = build_reference(k2_dir, k4_report)
    ref.info["format"] = "something-else"
    ref.save(tmp_path / "ref")
    with pytest.raises(ValueError):
        Reference.load(tmp_path / "ref")
