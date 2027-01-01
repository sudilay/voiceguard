"""Unit tests for MLflow Model Registry promote/rollback/fetch helpers (using an in-memory stub client)."""
from __future__ import annotations

import shutil
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from voiceguard.model_registry import (
    REGISTERED_MODEL_NAME,
    fetch_registry_models,
    get_status,
    promote_model,
    rollback_model,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


@dataclass
class FakeModelVersion:
    version: str
    run_id: str
    description: str = ""
    tags: dict[str, str] = field(default_factory=dict)


@dataclass
class FakeRegisteredModel:
    name: str
    aliases: dict[str, str] = field(default_factory=dict)


class FakeMlflowClient:
    """Minimal in-memory stand-in for MlflowClient."""

    def __init__(self, run_dirs: dict[str, Path]):
        self.run_dirs = run_dirs
        self.versions: dict[str, FakeModelVersion] = {
            "1": FakeModelVersion(version="1", run_id="run_v1", description="v1"),
            "2": FakeModelVersion(version="2", run_id="run_v2", description="v2"),
            "3": FakeModelVersion(version="3", run_id="run_v3", description="v3"),
        }
        self.aliases: dict[str, str] = {"champion": "1", "candidate": "2", "ablation": "3"}

    def get_registered_model(self, name: str):
        assert name == REGISTERED_MODEL_NAME
        return FakeRegisteredModel(name=name, aliases=dict(self.aliases))

    def search_model_versions(self, _filter: str):
        return list(self.versions.values())

    def get_model_version(self, _name: str, version: str):
        if version not in self.versions:
            raise KeyError(version)
        return self.versions[version]

    def get_model_version_by_alias(self, _name: str, alias: str):
        if alias not in self.aliases:
            raise KeyError(alias)
        return self.versions[self.aliases[alias]]

    def set_registered_model_alias(self, _name: str, alias: str, version: str):
        self.aliases[alias] = str(version)

    def set_model_version_tag(self, _name: str, version: str, key: str, value: str):
        self.versions[str(version)].tags[key] = value

    def download_artifacts(self, run_id: str, _artifact_path: str, dst_path: str):
        src = self.run_dirs[run_id]
        dst = Path(dst_path)
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src, dst)
        return str(dst)


@pytest.fixture
def fake_client():
    return FakeMlflowClient(
        {
            "run_v1": REPO_ROOT / "models" / "v1",
            "run_v2": REPO_ROOT / "models" / "v2",
            "run_v3": REPO_ROOT / "models" / "v3",
        }
    )


def test_promote_requires_human_approval(fake_client):
    with pytest.raises(ValueError, match="human approval"):
        promote_model("http://unused", target="candidate", approved_by="   ", client=fake_client)


def test_promote_and_rollback_cycle(fake_client):
    res = promote_model(
        "http://unused",
        target="candidate",
        approved_by="oguzhan",
        reason="passed R1-R4",
        client=fake_client,
    )
    assert res["champion_version"] == "2"
    assert res["previous_version"] == "1"
    assert fake_client.aliases["champion"] == "2"
    assert fake_client.aliases["previous"] == "1"
    assert fake_client.versions["2"].tags["approved_by"] == "oguzhan"

    rb = rollback_model("http://unused", reason="live FPR spike", client=fake_client)
    assert rb["champion_version"] == "1"
    assert rb["rolled_back_from"] == "2"
    assert fake_client.aliases["champion"] == "1"
    assert fake_client.aliases["previous"] == "2"
    assert fake_client.versions["1"].tags["rollback_reason"] == "live FPR spike"

    st = get_status("http://unused", client=fake_client)
    assert st["aliases"]["champion"] == "1"
    assert len(st["versions"]) == 3


def test_fetch_registry_models_downloads_and_picks_champion(fake_client, tmp_path):
    promote_model("http://unused", target="candidate", approved_by="oguzhan", client=fake_client)
    dest, champ = fetch_registry_models("http://unused", tmp_path / "cache", client=fake_client)
    assert champ == "v2"
    assert (dest / "v2" / "model.joblib").exists()
    assert (dest / "v3" / "config.json").exists()
    assert (dest / "v1" / "model.joblib").exists()  # the replaced champion stays loaded for comparison
