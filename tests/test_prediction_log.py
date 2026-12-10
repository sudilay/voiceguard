import numpy as np
import pytest

from voiceguard.monitoring import PredictionLog, log_prediction
from voiceguard.monitoring import prediction_log as pl

STATS = {"duration_s": 3.0, "silence_ratio": 0.12, "rms_dbfs": -21.5, "peak": 0.8,
         "rolloff99_hz": 7031.0, "est_snr_db": 35.2}


def _pred(model_id: str, score: float, decision: str, threshold: float = 5.9) -> dict:
    return {"model_id": model_id, "model_version": model_id, "score": score,
            "p_spoof": float(1 / (1 + np.exp(-score))), "decision": decision,
            "threshold": threshold, "threshold_low": threshold}


def single_response(request_id: str = "r1") -> dict:
    """Shape of /v1/predict?model=v1 (see services/api/app/main.py)."""
    return {"request_id": request_id, **_pred("v1", -3.21, "real"), "latency_ms": 281.0,
            "model_latency_ms": 276.0, "duration_s": 3.0, "audio_stats": STATS}


def all_response(request_id: str = "r2") -> dict:
    """Shape of /v1/predict?model=all."""
    return {"request_id": request_id,
            "predictions": [_pred("v1", -3.21, "real"), _pred("v2", 8.4, "fake", 7.92)],
            "latency_ms": 300.0, "model_latency_ms": 290.0, "duration_s": 3.0, "audio_stats": STATS}


@pytest.fixture(autouse=True)
def fresh_service_log(monkeypatch):
    """Each test starts with logging off and no cached service-wide log."""
    monkeypatch.delenv(pl.ENV_PATH, raising=False)
    monkeypatch.setattr(pl, "_log", None)


def test_single_model_response_is_one_row(tmp_path):
    log = PredictionLog(tmp_path / "log.db")
    assert log.write(single_response()) == 1
    [row] = log.read()
    assert row["request_id"] == "r1" and row["model_id"] == "v1" and row["decision"] == "real"
    assert row["score"] == -3.21 and row["threshold"] == 5.9 and row["latency_ms"] == 281.0
    assert {k: row[k] for k in STATS} == STATS
    assert row["ts"].endswith("+00:00") and "embedding" not in row
    assert log.read_embeddings() == []  # no embedding given -> no embedding row


def test_model_all_gives_one_row_per_model_with_same_request_id(tmp_path):
    log = PredictionLog(tmp_path / "log.db")
    assert log.write(all_response()) == 2
    rows = log.read()
    assert [r["model_id"] for r in rows] == ["v1", "v2"]
    assert {r["request_id"] for r in rows} == {"r2"}
    assert [r["decision"] for r in rows] == ["real", "fake"]


def test_read_filters_by_model_time_and_last_n(tmp_path):
    log = PredictionLog(tmp_path / "log.db")
    for i in range(5):
        log.write(single_response(f"r{i}"))
    log.write(all_response("both"))
    rows = log.read()
    assert len(rows) == 7
    assert [r["request_id"] for r in log.read(last=2)] == ["both", "both"]
    assert [r["request_id"] for r in log.read(model_id="v2")] == ["both"]
    assert [r["request_id"] for r in log.read(model_id="v1", last=2)] == ["r4", "both"]
    assert all(r["ts"] > rows[0]["ts"] for r in log.read(since=rows[0]["ts"]))


def test_embedding_is_stored_once_per_request(tmp_path):
    log = PredictionLog(tmp_path / "log.db")
    emb = np.random.default_rng(0).normal(size=768)
    assert log.write(all_response(), embedding=emb) == 2  # two models scored the clip...
    [e] = log.read_embeddings()                           # ...but it has one embedding
    assert e["request_id"] == "r2" and e["ts"] == log.read()[0]["ts"]
    assert e["embedding"].dtype == np.float32 and e["embedding"].shape == (768,)
    np.testing.assert_allclose(e["embedding"], emb.astype(np.float32))


def test_read_embeddings_filters_by_time_and_last_n(tmp_path):
    log = PredictionLog(tmp_path / "log.db")
    for i in range(4):
        log.write(single_response(f"r{i}"), embedding=np.full(768, i))
    log.write(single_response("no_emb"))
    rows = log.read_embeddings()
    assert [r["request_id"] for r in rows] == ["r0", "r1", "r2", "r3"]
    assert [r["request_id"] for r in log.read_embeddings(last=2)] == ["r2", "r3"]
    assert all(r["ts"] > rows[0]["ts"] for r in log.read_embeddings(since=rows[0]["ts"]))
    assert [r["embedding"][0] for r in rows] == [0, 1, 2, 3]


def test_rows_survive_reopening(tmp_path):
    PredictionLog(tmp_path / "log.db").write(single_response())
    assert len(PredictionLog(tmp_path / "log.db").read()) == 1


def test_hook_is_off_without_env(tmp_path):
    assert log_prediction(single_response()) == 0
    assert list(tmp_path.iterdir()) == []


def test_hook_writes_when_env_is_set(tmp_path, monkeypatch):
    monkeypatch.setenv(pl.ENV_PATH, str(tmp_path / "sub" / "log.db"))
    assert log_prediction(all_response()) == 2
    assert len(PredictionLog(tmp_path / "sub" / "log.db").read()) == 2


def test_hook_never_raises(tmp_path, monkeypatch, caplog):
    monkeypatch.setenv(pl.ENV_PATH, str(tmp_path))  # a directory: sqlite cannot open it
    assert log_prediction(single_response()) == 0
    monkeypatch.setenv(pl.ENV_PATH, str(tmp_path / "log.db"))
    assert log_prediction({"request_id": "broken"}) == 0  # no model fields
    assert "prediction log write failed" in caplog.text
