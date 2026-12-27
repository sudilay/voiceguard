import json
import sqlite3

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from voiceguard.monitoring.checkset import FORMAT, OLD_TOOL, CheckSet, content_id, select_checkset
from voiceguard.monitoring.review import GAP_POINTS, MIN_SAMPLES, load_model, main, record, review, served_model_warning
from voiceguard.preprocess import PREPROCESS_VERSION

DIM = 8
N = 200


def make_checkset(path=None, seed=0):
    """Old-type fakes and "kokoro" differ from real speech along dimension 0, which the model has
    learned; "piper" fakes differ only along dimension 1, which it has not."""
    rng = np.random.default_rng(seed)
    parts = []
    for group, label, shift in [("asv_real", 0, (0, 0)), (OLD_TOOL, 1, (4, 0)),
                                ("lib_real", 0, (0, 0)), ("kokoro", 1, (4, 0)), ("piper", 1, (0, 4))]:
        x = rng.normal(size=(N, DIM))
        x[:, 0] += shift[0]
        x[:, 1] += shift[1]
        parts.append((group, label, x))
    info = {"format": FORMAT, "layer": 4, "preprocess_version": PREPROCESS_VERSION, "old_tool": OLD_TOOL,
            "tools": {OLD_TOOL: {"real": "asv_real"}, "piper": {"real": "lib_real"}, "kokoro": {"real": "lib_real"}}}
    cs = CheckSet(np.array([f"u{i}" for i in range(N * len(parts))]),
                  np.vstack([x for _, _, x in parts]).astype(np.float16),
                  np.concatenate([np.full(N, lab) for _, lab, _ in parts]),
                  np.concatenate([np.full(N, g) for g, _, _ in parts]), info)
    if path is None:
        return cs
    cs.save(path)
    return CheckSet.load(path)


@pytest.fixture
def clf():
    rng = np.random.default_rng(1)
    real, fake = rng.normal(size=(300, DIM)), rng.normal(size=(300, DIM))
    fake[:, 0] += 4
    return LogisticRegression().fit(np.vstack([real, fake]), np.r_[np.zeros(300), np.ones(300)])


def test_a_tool_the_model_cannot_separate_is_a_gap(clf):
    r = review(make_checkset(), clf, threshold=0.0)
    assert list(r["tools"]) == [OLD_TOOL, "piper", "kokoro"]       # old-type fakes first
    assert r["tools"][OLD_TOOL]["eer"] < 5 and r["tools"]["kokoro"]["eer"] < 5
    assert r["tools"]["piper"]["eer"] > 30
    assert r["gap_tools"] == ["piper"] and r["decision"] == "retrain"


def test_only_the_tools_the_team_knows_of_are_checked(clf):
    cs = make_checkset()
    r = review(cs, clf, threshold=0.0, tools=["kokoro"])
    assert list(r["tools"]) == [OLD_TOOL, "kokoro"]
    assert r["decision"] == "none" and r["gap_tools"] == []
    assert list(review(cs, clf, 0.0, tools=[])["tools"]) == [OLD_TOOL]
    twice = review(cs, clf, 0.0, tools=["piper", "piper", OLD_TOOL])
    assert list(twice["tools"]) == [OLD_TOOL, "piper"] and twice["gap_tools"] == ["piper"]
    with pytest.raises(KeyError):
        review(cs, clf, 0.0, tools=["elevenlabs"])


def test_a_tool_with_a_small_batch_is_refused(clf):
    cs = make_checkset()
    piper = np.where(cs.group == "piper")[0]
    cs.group[piper[: len(piper) - MIN_SAMPLES + 1]] = "spare"       # MIN_SAMPLES - 1 piper fakes left
    with pytest.raises(ValueError, match="piper"):
        review(cs, clf, 0.0)
    assert list(review(cs, clf, 0.0, tools=["kokoro"])["tools"]) == [OLD_TOOL, "kokoro"]   # piper not checked
    cs = make_checkset()
    real = np.where(cs.group == "lib_real")[0]
    cs.group[real[: len(real) - MIN_SAMPLES + 1]] = "spare"         # too few real recordings for the TTS tools
    with pytest.raises(ValueError, match="real recordings"):
        review(cs, clf, 0.0, tools=["kokoro"])


def test_caught_and_false_alarms_use_the_models_threshold(clf):
    cs = make_checkset()
    scores = clf.decision_function(cs.embedding.astype(np.float32))
    on_a_fake = float(scores[cs.rows("kokoro")[0][0]])                # a fake exactly at the threshold is caught
    for thr in (-2.0, 0.0, 3.0, on_a_fake):
        r = review(cs, clf, threshold=thr)
        for t in r["tools"]:
            fake, real = cs.rows(t)
            assert r["tools"][t]["caught"] == pytest.approx(100 * np.mean(scores[fake] >= thr))
            assert r["tools"][t]["false_alarms"] == pytest.approx(100 * np.mean(scores[real] >= thr))
    # the threshold moves caught and false alarms, never the EER or the decision
    a, b = review(cs, clf, -2.0), review(cs, clf, 3.0)
    assert {t: v["eer"] for t, v in a["tools"].items()} == {t: v["eer"] for t, v in b["tools"].items()}
    assert a["decision"] == b["decision"]


def test_gap_is_measured_against_the_old_type_fakes(clf):
    cs = make_checkset()
    r = review(cs, clf, 0.0)
    for t in ("piper", "kokoro"):
        assert (t in r["gap_tools"]) == (r["tools"][t]["eer"] - r["tools"][OLD_TOOL]["eer"] >= GAP_POINTS)


def test_a_tool_as_hard_as_the_old_type_fakes_is_not_a_gap():
    """A model that looks at the wrong dimension: old-type and kokoro fakes are both near 50% EER.
    Kokoro is no worse than the old-type fakes, so it is not a gap, although its EER is high."""
    rng = np.random.default_rng(2)
    real, fake = rng.normal(size=(300, DIM)), rng.normal(size=(300, DIM))
    fake[:, 1] += 4
    wrong = LogisticRegression().fit(np.vstack([real, fake]), np.r_[np.zeros(300), np.ones(300)])
    r = review(make_checkset(), wrong, threshold=0.0)
    assert r["tools"][OLD_TOOL]["eer"] > 35 and r["tools"]["kokoro"]["eer"] > 35
    assert r["gap_tools"] == [] and r["decision"] == "none"


def test_save_load_and_set_id(tmp_path, clf):
    a = make_checkset(tmp_path / "a", seed=0)
    b = make_checkset(tmp_path / "b", seed=0)
    c = make_checkset(tmp_path / "c", seed=1)
    assert a.set_id == b.set_id != c.set_id and len(a.set_id) == 12
    assert review(a, clf, 0.0) == review(make_checkset(seed=0), clf, 0.0)
    # the id comes from the contents, not from the file's bytes, and covers the info except "created"
    assert a.set_id == content_id(make_checkset(seed=0))
    d = make_checkset(seed=0)
    d.info["created"] = "2027-01-01T00:00:00+00:00"
    assert content_id(d) == a.set_id
    d.info["tools"]["piper"]["real"] = "asv_real"
    assert content_id(d) != a.set_id


def test_record_writes_one_row_per_review(tmp_path, clf):
    db = tmp_path / "log.db"
    r = review(make_checkset(), clf, 0.0)
    i = record(db, "v1", "v1-champion", "abc123", "drift-alarm", r, note="alarm 3")
    j = record(db, "v1", "v1-champion", "abc123", "new-tool", review(make_checkset(), clf, 0.0, ["kokoro"]))
    con = sqlite3.connect(db)
    con.row_factory = sqlite3.Row
    rows = [dict(x) for x in con.execute("SELECT * FROM reviews ORDER BY id")]
    con.close()
    assert [x["id"] for x in rows] == [i, j]
    assert rows[0]["decision"] == "retrain" and rows[0]["gap_tools"] == "piper" and rows[0]["note"] == "alarm 3"
    assert rows[0]["tools"] == f"{OLD_TOOL},piper,kokoro" and rows[1]["tools"] == f"{OLD_TOOL},kokoro"
    assert json.loads(rows[0]["result"])["tools"]["piper"]["eer"] == r["tools"]["piper"]["eer"]
    with pytest.raises(ValueError):
        record(db, "v1", "v1", "abc", "every-hour", r)


def make_model(models_root, clf, model_id="v9", **cfg):
    d = models_root / model_id
    d.mkdir(parents=True, exist_ok=True)
    joblib.dump(clf, d / "model.joblib")
    (d / "config.json").write_text(json.dumps({"layer": 4, "preprocess_version": PREPROCESS_VERSION, "version": model_id,
                                               "thresholds": {"policy_A_1pct_fpr_on_asv_calib": 0.0}} | cfg))


def test_model_with_another_encoder_layer_or_preprocessing_is_refused(tmp_path, clf):
    cs = make_checkset()
    make_model(tmp_path / "models", clf)
    load_model(tmp_path / "models", "v9", cs)
    for other in ({"layer": 6}, {"preprocess_version": "other-preprocessing"}):
        make_model(tmp_path / "models", clf, **other)
        with pytest.raises(ValueError):
            load_model(tmp_path / "models", "v9", cs)


def test_command_line_empty_tools_means_none_known(tmp_path, clf, capsys):
    make_checkset(tmp_path / "cs")
    make_model(tmp_path / "models", clf)
    args = ["--checkset", str(tmp_path / "cs"), "--models", str(tmp_path / "models"), "--model", "v9", "--log", ""]
    main(args + ["--tools", ""])
    out = capsys.readouterr().out
    assert OLD_TOOL in out and "piper" not in out and "kokoro" not in out and "not recorded" in out
    main(args)                                                      # no --tools: every tool in the check set
    out = capsys.readouterr().out
    assert "piper" in out and "kokoro" in out


def test_warns_when_the_log_shows_another_served_model(tmp_path, clf, capsys):
    from test_drift_job import Traffic

    db = tmp_path / "log.db"
    assert served_model_warning(db, "v9") is None                   # no log yet
    traffic = Traffic(db)
    traffic.write(5, models=("v2",))
    assert "come from v2" in served_model_warning(db, "v9")
    make_checkset(tmp_path / "cs")
    make_model(tmp_path / "models", clf)
    main(["--checkset", str(tmp_path / "cs"), "--models", str(tmp_path / "models"), "--model", "v9", "--log", str(db)])
    captured = capsys.readouterr()
    assert "warning: reviewing v9" in captured.err and "recorded as review 1" in captured.out
    traffic.write(6, models=("v9",))                    # now most of the recent predictions are v9's
    assert served_model_warning(db, "v9") is None
    traffic.write(4, models=("v1", "v2", "v9"))         # ?model=all: a tie with v9 among the top
    assert served_model_warning(db, "v9") is None


def test_a_candidate_review_gives_no_served_model_warning(tmp_path, clf, capsys):
    from test_drift_job import Traffic

    db = tmp_path / "log.db"
    Traffic(db).write(5, models=("v1",))                 # v1 is served; v9 is a candidate
    make_checkset(tmp_path / "cs")
    make_model(tmp_path / "models", clf)
    main(["--checkset", str(tmp_path / "cs"), "--models", str(tmp_path / "models"), "--model", "v9",
          "--trigger", "candidate", "--log", str(db)])
    captured = capsys.readouterr()
    assert "warning" not in captured.err and "recorded as review 1" in captured.out
    con = sqlite3.connect(db)
    assert con.execute("SELECT model_id, trigger FROM reviews").fetchall() == [("v9", "candidate")]
    con.close()


def test_build_from_a_k2_folder_and_load_it_back(tmp_path):
    """The whole path a real build takes: CSV meta files, .npy embeddings, a saved drift reference."""
    from voiceguard.drift import STAT_COLUMNS
    from voiceguard.monitoring.checkset import build_checkset
    from voiceguard.monitoring.reference import FORMAT as REF_FORMAT, Reference

    rng = np.random.default_rng(0)
    k2 = tmp_path / "k2"
    k2.mkdir()
    asv = pd.DataFrame({"utt_id": [f"LA_D_{i}" for i in range(7)], "split": ["asv_val"] * 5 + ["asv_train", "asv_val"],
                        "label": [1, 1, 1, 0, 0, 1, 1], "ok": [True] * 6 + [False],
                        "preprocess_version": PREPROCESS_VERSION})
    other = pd.DataFrame({"utt_id": ["piper_x_1-2-3", "kokoro_y_1-2-3", "1-2-3", "4-5-6"],
                          "split": ["lib_val"] * 3 + ["lib_adapt"], "label": [1, 1, 0, 0],
                          "generator": ["piper", "kokoro", None, None],
                          "source": ["piper", "kokoro", "librispeech_clean", "librispeech_clean"],
                          "ok": [True] * 4, "preprocess_version": PREPROCESS_VERSION})
    asv.to_csv(k2 / "meta_asv.csv", index=False)
    other.to_csv(k2 / "meta_other.csv", index=False)
    np.save(k2 / "emb_asv_L4.npy", rng.normal(size=(len(asv), DIM)).astype(np.float16))
    np.save(k2 / "emb_other_L4.npy", rng.normal(size=(len(other), DIM)).astype(np.float16))
    ref_info = {"format": REF_FORMAT, "layer": 4, "preprocess_version": PREPROCESS_VERSION}
    # LA_D_6 is in the reference too, but would not be selected anyway (not ok): it is not counted as left out
    Reference(np.array(["LA_D_0", "LA_D_6", "zzz"]), np.zeros((3, DIM), np.float16), np.zeros((3, len(STAT_COLUMNS))),
              ref_info).save(tmp_path / "ref")

    build_checkset(k2, tmp_path / "ref").save(tmp_path / "cs")
    cs = CheckSet.load(tmp_path / "cs")
    assert cs.utt_id.tolist() == ["LA_D_1", "LA_D_2", "LA_D_3", "LA_D_4", "piper_x_1-2-3", "kokoro_y_1-2-3", "1-2-3"]
    assert cs.group.tolist() == [OLD_TOOL, OLD_TOOL, "asv_real", "asv_real", "piper", "kokoro", "lib_real"]
    assert cs.info["excluded"]["n"] == 1
    assert {t: (v["n_fake"], v["n_real"]) for t, v in cs.info["tools"].items()} == \
        {OLD_TOOL: (2, 2), "piper": (1, 1), "kokoro": (1, 1)}
    emb = np.load(k2 / "emb_asv_L4.npy")
    assert np.array_equal(cs.embedding[0], emb[1])


def test_selection_uses_only_validation_splits_and_leaves_out_the_reference():
    asv = pd.DataFrame({"utt_id": [f"a{i}" for i in range(8)],
                        "split": ["asv_val", "asv_val", "asv_val", "asv_train", "asv_calib", "asv_eval", "asv_val", "asv_val"],
                        "label": [1, 1, 0, 1, 0, 1, 1, 0], "ok": [True] * 7 + [False]})
    other = pd.DataFrame({"utt_id": [f"o{i}" for i in range(9)],
                          "split": ["lib_val", "lib_val", "lib_val", "lib_adapt", "lib_test", "lib_ref", "lib_calib",
                                    "lib_val", "drift_ref"],
                          "label": [1, 1, 0, 1, 1, 1, 0, 0, 0],
                          "generator": ["piper", "kokoro", None, "piper", "piper", "kokoro", None, None, None],
                          "source": ["piper", "kokoro", "librispeech_clean", "piper", "piper", "kokoro",
                                     "librispeech_clean", "librispeech_clean", "librispeech_other"],
                          "ok": [True] * 9})
    got = {g: (part, rows.tolist()) for part, g, rows in select_checkset(asv, other, exclude=["a6"])}
    assert got == {OLD_TOOL: ("asv", [0, 1]), "asv_real": ("asv", [2]),      # a6: in the reference, a7: not ok
                   "piper": ("other", [0]), "kokoro": ("other", [1]), "lib_real": ("other", [2, 7])}
