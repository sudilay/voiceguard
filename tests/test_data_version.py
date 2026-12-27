"""Tests for DVC data-version traceability across all model configs."""
import json
from pathlib import Path

from voiceguard.data_version import read_dvc_data_version

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_read_dvc_data_version_returns_expected_keys():
    ver = read_dvc_data_version(REPO_ROOT)
    for key in (
        "dvc_manifest_md5",
        "dvc_embeddings_k2_md5",
        "dvc_audio_k1_md5",
        "validation_report_md5",
    ):
        assert key in ver and len(ver[key]) >= 32


def test_all_models_record_matching_dvc_data_version():
    expected = read_dvc_data_version(REPO_ROOT)
    configs = list((REPO_ROOT / "models").rglob("config.json"))
    assert len(configs) >= 6
    for cfg_path in configs:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        dv = cfg.get("data_version")
        assert isinstance(dv, dict), f"{cfg_path} missing data_version"
        for key, val in expected.items():
            assert dv.get(key) == val, f"{cfg_path} mismatch on {key}"
        assert isinstance(dv.get("splits"), list) and len(dv["splits"]) >= 2
