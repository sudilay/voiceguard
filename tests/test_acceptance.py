import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from voiceguard.monitoring.acceptance import check, main
from voiceguard.monitoring.retrain import THRESHOLD_A, THRESHOLD_B
from voiceguard.preprocess import PREPROCESS_VERSION

DIM = 4
N = 100
# limits of the rules, reached exactly: R1 +10 points per tool, R2 EER +1 point, R3 2 % false alarms,
# R4 accent gap +5 points
AT_LIMITS = dict(piper=10, kokoro=10, asv_false=2, lib_false=2, saa_extra=5)


def make_k2(path, piper=10, kokoro=10, asv_false=2, lib_false=2, saa_extra=5, others=True):
    """The champion scores dimension 0, the candidate dimension 1 (see linear_model); a recording is
    flagged at the threshold 0.5 when its value is 1. Each number says how many of N recordings the
    candidate flags (piper, kokoro: lib_val fakes caught, the champion catches none; asv_false: asv_val
    real recordings it flags, which costs half a point of EER each, both models catch every fake; lib_false: lib_val real recordings
    flagged; saa_extra: non-native saa_val speakers it flags beyond the champion's 10).
    others: rows the rules must not read (other splits, a tool the candidate was not trained with),
    all flagged by both models."""
    def group(split, label, champ, cand, generator=None, native=None, n=N):
        x = np.zeros((n, DIM))
        x[:champ, 0] = 1
        x[:cand, 1] = 1
        return dict(split=split, label=label, generator=generator, native=native, x=x)

    asv = [group("asv_val", 1, N, N), group("asv_val", 0, 0, asv_false)]
    other = [group("lib_val", 1, 0, piper, "piper"), group("lib_val", 1, 0, kokoro, "kokoro"),
             group("lib_val", 0, 0, lib_false),
             group("saa_val", 0, 0, 0, native="english"), group("saa_val", 0, 10, 10 + saa_extra, native="spanish")]
    if others:
        asv += [group(s, lab, N, N) for s in ["asv_train", "asv_calib", "asv_eval"] for lab in (0, 1)]
        other += [group("lib_val", 1, N, 0, "xtts"), group("lib_test", 0, N, N), group("lib_test", 1, 0, 0, "piper"),
                  group("lib_calib", 0, N, N), group("lib_adapt", 1, 0, 0, "piper"),
                  group("saa_test", 0, 0, N, native="english")]
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    for part, groups in [("asv", asv), ("other", other)]:
        meta = pd.concat([pd.DataFrame({"split": g["split"], "label": g["label"], "generator": g["generator"],
                                        "native_language": g["native"]}, index=range(len(g["x"]))) for g in groups],
                         ignore_index=True)
        meta.insert(0, "utt_id", [f"{part}{i}" for i in range(len(meta))])
        meta.assign(ok=True, preprocess_version=PREPROCESS_VERSION).to_csv(path / f"meta_{part}.csv", index=False)
        np.save(path / f"emb_{part}_L4.npy", np.vstack([g["x"] for g in groups]).astype(np.float16))
    return path


def linear_model(dim):
    """decision_function(x) = x[dim]."""
    clf = LogisticRegression()
    clf.classes_ = np.array([0, 1])
    clf.coef_ = np.eye(DIM)[[dim]]
    clf.intercept_ = np.zeros(1)
    clf.n_features_in_ = DIM
    return clf


def make_models(root, thr_candidate=0.5, thr_champion=0.5, tools=("piper", "kokoro"), layer=4):
    root = Path(root)
    for mid, dim, thr, training in [("v1", 0, thr_champion, None), ("v4", 1, thr_candidate, {"tools": list(tools)})]:
        d = root / mid
        d.mkdir(parents=True)
        joblib.dump(linear_model(dim), d / "model.joblib")
        cfg = {"version": mid, "layer": layer if mid == "v4" else 4, "preprocess_version": PREPROCESS_VERSION,
               # policy A would flag every recording: the rules must use policy B
               "thresholds": {THRESHOLD_A: -10.0, THRESHOLD_B: thr}}
        if training:
            cfg["training"] = training
        (d / "config.json").write_text(json.dumps(cfg, indent=1))
    return root


def test_every_rule_holds_at_its_limit(tmp_path):
    acc = check(make_k2(tmp_path / "k2", **AT_LIMITS), make_models(tmp_path / "models"), "v4", "v1")
    assert {k: acc[k] for k in ["R1", "R2", "R3", "R4", "accepted"]} == \
        {"R1": True, "R2": True, "R3": True, "R4": True, "accepted": True}
    c, s = acc["candidate_metrics"], acc["champion_metrics"]
    assert c["lib_val_caught"] == {"piper": 10.0, "kokoro": 10.0} and s["lib_val_caught"] == {"piper": 0.0, "kokoro": 0.0}
    assert (s["asv_val_eer"], c["asv_val_eer"]) == (0.0, 1.0)
    assert c["lib_val_false_alarms"] == 2.0
    assert (s["saa_val_gap"], c["saa_val_gap"]) == (10.0, 15.0)
    assert acc["champion"] == "v1" and acc["threshold"] == {"candidate": 0.5, "champion": 0.5}


@pytest.mark.parametrize("change, broken", [
    (dict(piper=9), "R1"), (dict(kokoro=9), "R1"),       # one tool is enough to fail R1
    (dict(asv_false=3), "R2"), (dict(lib_false=3), "R3"), (dict(saa_extra=6), "R4")])
def test_a_rule_fails_just_past_its_limit(tmp_path, change, broken):
    acc = check(make_k2(tmp_path / "k2", **{**AT_LIMITS, **change}), make_models(tmp_path / "models"), "v4", "v1")
    assert [r for r in ["R1", "R2", "R3", "R4"] if not acc[r]] == [broken]
    assert acc["accepted"] is False


def test_only_validation_recordings_are_read(tmp_path):
    with_others = check(make_k2(tmp_path / "a", **AT_LIMITS), make_models(tmp_path / "ma"), "v4", "v1")
    without = check(make_k2(tmp_path / "b", **AT_LIMITS, others=False), make_models(tmp_path / "mb"), "v4", "v1")
    for key in ["candidate_metrics", "champion_metrics"]:
        assert with_others[key] == without[key]


def test_each_model_uses_its_own_policy_b_threshold(tmp_path):
    k2 = make_k2(tmp_path / "k2", **AT_LIMITS)
    strict_candidate = check(k2, make_models(tmp_path / "m1", thr_candidate=1.5), "v4", "v1")
    assert strict_candidate["candidate_metrics"]["lib_val_caught"] == {"piper": 0.0, "kokoro": 0.0}
    assert strict_candidate["champion_metrics"]["saa_val_gap"] == 10.0
    strict_champion = check(k2, make_models(tmp_path / "m2", thr_champion=1.5), "v4", "v1")
    assert strict_champion["champion_metrics"]["saa_val_gap"] == 0.0
    assert strict_champion["candidate_metrics"]["lib_val_caught"] == {"piper": 10.0, "kokoro": 10.0}


def test_r1_checks_the_tools_the_candidate_was_trained_with(tmp_path):
    # kokoro gains nothing, but the candidate was trained only with piper; xtts (in lib_val) is not checked
    acc = check(make_k2(tmp_path / "k2", **{**AT_LIMITS, "kokoro": 0}), make_models(tmp_path / "m", tools=["piper"]),
                "v4", "v1")
    assert acc["R1"] is True and list(acc["candidate_metrics"]["lib_val_caught"]) == ["piper"]


def test_what_cannot_be_checked_is_refused(tmp_path):
    k2 = make_k2(tmp_path / "k2", **AT_LIMITS)
    models = make_models(tmp_path / "m")
    with pytest.raises(ValueError, match="same model"):
        check(k2, models, "v1", "v1")
    with pytest.raises(ValueError, match="no training.tools"):
        check(k2, models, "v1", "v4")                       # v1 was not trained by the retrain command
    with pytest.raises(ValueError, match="elevenlabs: no fakes in lib_val"):
        check(k2, make_models(tmp_path / "m2", tools=["piper", "elevenlabs"]), "v4", "v1")
    with pytest.raises(ValueError, match="does not match the embeddings"):
        check(k2, make_models(tmp_path / "m3", layer=12), "v4", "v1")
    meta = pd.read_csv(k2 / "meta_other.csv")
    meta.assign(native_language=meta.native_language.where(meta.split != "saa_val", "english")) \
        .to_csv(k2 / "meta_other.csv", index=False)
    with pytest.raises(ValueError, match="native and non-native"):
        check(k2, models, "v4", "v1")


def test_the_command_writes_only_the_candidates_acceptance(tmp_path, capsys):
    k2 = make_k2(tmp_path / "k2", **AT_LIMITS)
    models = make_models(tmp_path / "models")
    before = {p: p.read_bytes() for p in models.rglob("*") if p.is_file()}
    cfg_before = json.loads((models / "v4" / "config.json").read_text())
    main(["--k2", str(k2), "--models", str(models), "--candidate", "v4", "--champion", "v1"])
    after = {p: p.read_bytes() for p in models.rglob("*") if p.is_file()}
    assert [p.relative_to(models).as_posix() for p in after if before.get(p) != after[p]] == ["v4/config.json"]
    cfg = json.loads((models / "v4" / "config.json").read_text())
    assert {k: v for k, v in cfg.items() if k != "acceptance"} == cfg_before
    assert cfg["acceptance"]["accepted"] is True and set(cfg["acceptance"]["rules"]) == {"R1", "R2", "R3", "R4"}
    assert '"accepted": true' in capsys.readouterr().out
    # a new check replaces the previous result
    main(["--k2", str(make_k2(tmp_path / "k2b", **{**AT_LIMITS, "lib_false": 3})), "--models", str(models),
          "--candidate", "v4", "--champion", "v1"])
    assert json.loads((models / "v4" / "config.json").read_text())["acceptance"]["R3"] is False
