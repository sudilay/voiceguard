import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from voiceguard.metrics import threshold_at_fpr
from voiceguard.data_version import read_dvc_data_version
from voiceguard.monitoring.retrain import (SPLITS, THRESHOLD_A, THRESHOLD_B, main, model_dir, rows_id,
                                           save_candidate, select_training, train_candidate)
from voiceguard.preprocess import PREPROCESS_VERSION

DIM = 8
V2_CONFIG = Path(__file__).resolve().parents[1] / "models" / "v2" / "config.json"


def make_k2(path, seed=0, poison_unused=False, lib_calib_real_shift=0.0):
    """A small K2 cache. ASVspoof fakes differ from real speech along dimension 0, TTS fakes along
    dimension 1. poison_unused: NaN embeddings in every row the recipe must not read."""
    rng = np.random.default_rng(seed)
    asv_rows = [("asv_train", 0, 60), ("asv_train", 1, 140), ("asv_calib", 0, 150), ("asv_calib", 1, 150),
                ("asv_val", 0, 30), ("asv_val", 1, 30), ("asv_eval", 0, 30), ("asv_eval", 1, 30)]
    other_rows = [("lib_adapt", 1, "piper", 40), ("lib_adapt", 1, "kokoro", 30), ("lib_adapt", 1, "xtts", 20),
                  ("lib_adapt", 0, None, 50), ("lib_calib", 1, "piper", 20), ("lib_calib", 0, None, 150),
                  ("lib_val", 1, "piper", 20), ("lib_val", 0, None, 20), ("lib_test", 1, "kokoro", 20),
                  ("lib_test", 0, None, 20), ("lib_ref", 1, "piper", 20), ("drift_ref", 0, None, 20)]
    read = {"asv_train", "asv_calib", "lib_calib"}
    asv, e_asv = [], []
    for split, label, n in asv_rows:
        x = rng.normal(size=(n, DIM))
        x[:, 0] += 3 * label
        if poison_unused and split not in read:
            x[:] = np.nan
        asv.append(pd.DataFrame({"utt_id": [f"{split}_{label}_{i}" for i in range(n)], "split": split, "label": label}))
        e_asv.append(x)
    other, e_other = [], []
    for split, label, gen, n in other_rows:
        x = rng.normal(size=(n, DIM))
        x[:, 1] += 3 * label
        if split == "lib_calib" and label == 0:
            x[:, 0] += lib_calib_real_shift
        used = split in read or (split == "lib_adapt" and gen != "xtts")
        if poison_unused and not used:
            x[:] = np.nan
        # voices: two per tool in the training split, one the training never sees elsewhere
        voice = [None] * n if gen is None else \
            [f"{gen}_{'ab'[i % 2]}" if split == "lib_adapt" else f"{gen}_unseen" for i in range(n)]
        other.append(pd.DataFrame({"utt_id": [f"{split}_{gen}_{label}_{i}" for i in range(n)], "split": split,
                                   "label": label, "generator": gen, "voice": voice,
                                   "source": gen or ("librispeech_other" if split == "drift_ref" else "librispeech_clean")}))
        e_other.append(x)
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    for part, frames, embs in [("asv", asv, e_asv), ("other", other, e_other)]:
        meta = pd.concat(frames, ignore_index=True).assign(ok=True, preprocess_version=PREPROCESS_VERSION)
        meta.to_csv(path / f"meta_{part}.csv", index=False)
        np.save(path / f"emb_{part}_L4.npy", np.vstack(embs).astype(np.float16))
    return path


def test_selection_follows_the_recipe():
    asv = pd.DataFrame({"utt_id": [f"a{i}" for i in range(6)],
                        "split": ["asv_train", "asv_train", "asv_calib", "asv_val", "asv_eval", "asv_train"],
                        "label": [0, 1, 1, 1, 0, 1], "ok": [True] * 5 + [False]})
    other = pd.DataFrame({"utt_id": [f"o{i}" for i in range(10)],
                          "split": ["lib_adapt", "lib_adapt", "lib_adapt", "lib_adapt", "lib_adapt", "lib_calib",
                                    "lib_val", "lib_test", "lib_ref", "lib_adapt"],
                          "label": [1, 1, 1, 0, 0, 0, 1, 1, 1, 1],
                          "generator": ["piper", "kokoro", "xtts", None, None, None, "piper", "piper", "piper", "piper"],
                          "ok": [True] * 9 + [False]})
    r = select_training(asv, other, ["piper", "kokoro", "piper"])
    assert r.asv_train.tolist() == [0, 1]                 # a5 is not ok
    assert {t: v.tolist() for t, v in r.fakes.items()} == {"piper": [0], "kokoro": [1]}   # o9 not ok, xtts not asked
    assert r.real.tolist() == [3, 4]                      # pool (2) <= fakes (2): all real recordings
    assert r.asv_calib.tolist() == [2] and r.lib_calib.tolist() == [5]


def test_real_recordings_are_drawn_when_the_pool_is_larger():
    other = pd.DataFrame({"utt_id": [f"o{i}" for i in range(8)], "split": "lib_adapt",
                          "label": [1, 1, 0, 0, 0, 0, 0, 0], "generator": ["piper", "piper"] + [None] * 6, "ok": True})
    asv = pd.DataFrame({"utt_id": ["a0"], "split": ["asv_train"], "label": [0], "ok": [True]})
    a, b = (select_training(asv, other, ["piper"], seed=3).real for _ in range(2))
    assert len(a) == 2 and set(a) <= {2, 3, 4, 5, 6, 7} and a.tolist() == sorted(a.tolist())
    assert a.tolist() == b.tolist()                       # the same seed draws the same recordings


def test_a_tool_without_fakes_or_no_tool_is_refused():
    other = pd.DataFrame({"utt_id": ["o0", "o1", "o2"], "split": ["lib_adapt", "lib_val", "lib_adapt"],
                          "label": [1, 1, 0], "generator": ["piper", "elevenlabs", None], "ok": True})
    asv = pd.DataFrame({"utt_id": ["a0"], "split": ["asv_train"], "label": [0], "ok": [True]})
    with pytest.raises(ValueError, match="elevenlabs: no fakes in lib_adapt \\(tools there: piper\\)"):
        select_training(asv, other, ["piper", "elevenlabs"])
    with pytest.raises(ValueError, match="no tool given"):
        select_training(asv, other, [])


def test_validation_and_test_rows_are_not_read(tmp_path):
    clean = make_k2(tmp_path / "clean")
    poisoned = make_k2(tmp_path / "poisoned", poison_unused=True)
    clf_a, cfg_a = train_candidate(clean, ["piper", "kokoro"], "v4")
    clf_b, cfg_b = train_candidate(poisoned, ["piper", "kokoro"], "v4")
    x = np.random.default_rng(1).normal(size=(5, DIM))
    assert np.array_equal(clf_a.decision_function(x), clf_b.decision_function(x))
    assert cfg_a["thresholds"] == cfg_b["thresholds"]
    assert all(np.isfinite(v) for v in cfg_a["thresholds"].values())


def test_training_rows_and_counts(tmp_path):
    k2 = make_k2(tmp_path / "k2")
    _, cfg = train_candidate(k2, ["piper", "kokoro"], "v4")
    t = cfg["training"]
    assert t["tools"] == ["piper", "kokoro"] and t["n_fake"] == {"piper": 40, "kokoro": 30}
    assert t["n_real"] == 50 and t["n_asvspoof_train"] == 200        # pool of 50 < 70 fakes: all of it
    assert cfg["trained_on"] == "ASVspoof 2019 LA train (200) + lib_adapt: 70 fakes (Piper + Kokoro) + 50 real LibriSpeech"
    asv = pd.read_csv(k2 / "meta_asv.csv")
    oth = pd.read_csv(k2 / "meta_other.csv")
    a = asv[asv.split == "asv_train"]
    parts = [a] + [oth[(oth.split == "lib_adapt") & (oth.generator == g)] for g in ["piper", "kokoro"]] \
        + [oth[(oth.split == "lib_adapt") & (oth.label == 0)]]
    expected = pd.concat(parts)
    assert t["rows_id"] == rows_id(expected.utt_id.values, expected.label.values)


def test_the_training_voices_are_recorded(tmp_path):
    _, cfg = train_candidate(make_k2(tmp_path / "k2"), ["piper", "kokoro"], "v4")
    # only the voices of the training fakes: not those of other splits ("*_unseen") or of other tools (xtts)
    assert cfg["training"]["voices"] == {"piper": ["piper_a", "piper_b"], "kokoro": ["kokoro_a", "kokoro_b"]}


def test_policy_b_is_the_stricter_of_the_two_calibration_thresholds(tmp_path):
    # lib_calib real recordings look a little like ASVspoof fakes, so 1 % false alarms on them needs a higher threshold
    k2 = make_k2(tmp_path / "k2", lib_calib_real_shift=2.0)
    clf, cfg = train_candidate(k2, ["piper"], "v4")
    asv = pd.read_csv(k2 / "meta_asv.csv")
    oth = pd.read_csv(k2 / "meta_other.csv")
    e_asv, e_oth = np.load(k2 / "emb_asv_L4.npy").astype(np.float32), np.load(k2 / "emb_other_L4.npy").astype(np.float32)
    a, lc = (asv.split == "asv_calib").values, (oth.split == "lib_calib").values
    thr_a = threshold_at_fpr(asv.label.values[a], clf.decision_function(e_asv[a]), 0.01)
    thr_lib = threshold_at_fpr(oth.label.values[lc], clf.decision_function(e_oth[lc]), 0.01)
    assert thr_lib > thr_a
    assert cfg["thresholds"] == {THRESHOLD_A: thr_a, THRESHOLD_B: thr_lib}


def test_the_candidate_has_the_format_of_v2(tmp_path):
    clf, cfg = train_candidate(make_k2(tmp_path / "k2"), ["piper", "kokoro"], "v4")
    out = save_candidate(clf, cfg, tmp_path / "models", "v4")
    saved = json.loads((out / "config.json").read_text())
    v2 = json.loads(V2_CONFIG.read_text())
    assert set(v2) - {"acceptance"} <= set(saved)        # acceptance is added once the rules are checked
    for key in ["model_name", "encoder", "layer", "pooling", "input_normalization", "preprocess_version",
                "classifier", "score_convention", "sklearn_version"]:
        assert saved[key] == v2[key], key
    assert set(saved["thresholds"]) == set(v2["thresholds"]) and saved["version"] == "v4-candidate"
    # what the API's loader reads (services/api/app/detector.py): both files, the model and the policy-A threshold
    model = joblib.load(out / "model.joblib")
    assert model.decision_function(np.zeros((1, DIM))).shape == (1,)
    assert float(saved["thresholds"][THRESHOLD_A]) == cfg["thresholds"][THRESHOLD_A]
    assert sorted(p.name for p in out.iterdir()) == ["config.json", "model.joblib"]


def test_the_candidate_records_the_data_version_of_its_repository(tmp_path):
    repo = tmp_path / "repo"
    k2 = make_k2(repo / "data" / "voiceguard_embeddings_k2")
    (repo / "data" / "voiceguard_embeddings_k2.dvc").write_text("outs:\n- md5: 0123abcd.dir\n  path: voiceguard_embeddings_k2\n")
    (repo / "data" / "voiceguard_audio_k1.dvc").write_text("outs:\n- md5: 4567cdef.dir\n  path: voiceguard_audio_k1\n")
    (repo / "dvc.lock").write_text("stages:\n  s:\n    outs:\n    - path: data/processed/manifest.csv\n      md5: 89ab\n"
                                   "    - path: results/data_validation_report.json\n      md5: cdef\n")
    _, cfg = train_candidate(k2, ["piper", "kokoro"], "v4")
    assert cfg["data_version"] == {"dvc_manifest_md5": "89ab", "validation_report_md5": "cdef",
                                   "dvc_embeddings_k2_md5": "0123abcd.dir", "dvc_audio_k1_md5": "4567cdef.dir",
                                   "splits": SPLITS}
    assert cfg["data_version"] == {**read_dvc_data_version(repo), "splits": SPLITS}
    # the recipe is v2's: the same splits
    assert SPLITS == json.loads(V2_CONFIG.read_text())["data_version"]["splits"]


def test_a_cache_outside_a_repository_records_only_the_splits(tmp_path):
    k2 = make_k2(tmp_path / "data" / "k2_copy")      # not data/voiceguard_embeddings_k2: its md5s are not the repo's
    (tmp_path / "data" / "voiceguard_embeddings_k2.dvc").write_text("outs:\n- md5: 0123abcd.dir\n")
    _, cfg = train_candidate(k2, ["piper"], "v4")
    assert cfg["data_version"] == {"splits": SPLITS}


def test_an_existing_folder_is_never_overwritten(tmp_path):
    clf, cfg = train_candidate(make_k2(tmp_path / "k2"), ["piper"], "v4")
    out = save_candidate(clf, cfg, tmp_path / "models", "v4")
    before = {p.name: p.read_bytes() for p in out.iterdir()}
    with pytest.raises(FileExistsError):
        save_candidate(clf, {**cfg, "version": "other"}, tmp_path / "models", "v4")
    assert {p.name: p.read_bytes() for p in out.iterdir()} == before
    # the command stops before it trains (the cache path does not even exist)
    with pytest.raises(SystemExit, match="exists; choose another --model-id"):
        main(["--k2", str(tmp_path / "missing"), "--tools", "piper", "--models", str(tmp_path / "models"),
              "--model-id", "v4"])


@pytest.mark.parametrize("bad", ["", "../v4", "/v4", "a/../../v4", "C:\\v4", "a\\..\\v4"])
def test_the_model_id_stays_inside_the_models_folder(tmp_path, bad):
    with pytest.raises(ValueError, match="relative folder name"):
        model_dir(tmp_path, bad)


def test_a_cache_with_another_preprocessing_is_refused(tmp_path):
    k2 = make_k2(tmp_path / "k2")
    meta = pd.read_csv(k2 / "meta_other.csv")
    meta.assign(preprocess_version="pp-0.9").to_csv(k2 / "meta_other.csv", index=False)
    with pytest.raises(ValueError, match="another preprocessing"):
        train_candidate(k2, ["piper"], "v4")


def test_the_command_writes_the_candidate(tmp_path, capsys):
    k2 = make_k2(tmp_path / "voiceguard_embeddings_k2")
    (tmp_path / "voiceguard_embeddings_k2.dvc").write_text("outs:\n- md5: 0123abcd.dir\n  path: voiceguard_embeddings_k2\n")
    main(["--k2", str(k2), "--tools", "piper, kokoro", "--models", str(tmp_path / "models"), "--model-id", "v4"])
    saved = json.loads((tmp_path / "models" / "v4" / "config.json").read_text())
    assert saved["training"]["tools"] == ["piper", "kokoro"]
    assert saved["training"]["k2_dvc_md5"] == "0123abcd.dir"
    assert "-> " in capsys.readouterr().out
