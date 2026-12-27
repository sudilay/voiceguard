"""Read DVC data version hashes from dvc.lock and data/*.dvc.

Used to stamp every trained model's config.json and MLflow run with the exact
DVC-tracked dataset hashes so any model can be traced back to its training data.
"""
from __future__ import annotations

import re
from pathlib import Path


def _extract_dvc_md5(path: Path) -> str | None:
    if not path.exists():
        return None
    m = re.search(r"^\s*-?\s*md5:\s*([a-f0-9]+(?:\.dir)?)\s*$", path.read_text(encoding="utf-8"), re.M)
    return m.group(1) if m else None


def _extract_lock_out_md5(lock_path: Path, target_path: str) -> str | None:
    if not lock_path.exists():
        return None
    lines = lock_path.read_text(encoding="utf-8").splitlines()
    for i, line in enumerate(lines):
        if f"path: {target_path}" in line:
            for follow in lines[i + 1 : i + 6]:
                m = re.search(r"md5:\s*([a-f0-9]+(?:\.dir)?)", follow)
                if m:
                    return m.group(1)
    return None


def read_dvc_data_version(repo_root: str | Path = ".") -> dict[str, str]:
    """Return a dict of DVC md5 hashes for the tracked datasets and manifest."""
    root = Path(repo_root)
    lock = root / "dvc.lock"
    version: dict[str, str] = {}
    mapping = {
        "dvc_manifest_md5": _extract_lock_out_md5(lock, "data/processed/manifest.csv"),
        "validation_report_md5": _extract_lock_out_md5(lock, "results/data_validation_report.json"),
        "dvc_embeddings_k2_md5": _extract_dvc_md5(root / "data/voiceguard_embeddings_k2.dvc"),
        "dvc_audio_k1_md5": _extract_dvc_md5(root / "data/voiceguard_audio_k1.dvc"),
    }
    for k, v in mapping.items():
        if v is not None:
            version[k] = v
    return version
