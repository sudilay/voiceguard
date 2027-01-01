"""MLflow Model Registry lifecycle helpers: status, human-approved promotion, rollback, and model fetch.

CLI usage:
    python -m voiceguard.model_registry status
    python -m voiceguard.model_registry promote --target candidate --approved-by oguzhan --reason "passed R1-R4"
    python -m voiceguard.model_registry rollback --reason "elevated FPR on live traffic"
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REGISTERED_MODEL_NAME = "voiceguard-detector"
DEFAULT_ALIASES = ("champion", "candidate", "previous", "ablation")


def _get_client(tracking_uri: str, client: Any = None):
    if client is not None:
        return client
    import mlflow
    from mlflow.tracking import MlflowClient

    mlflow.set_tracking_uri(tracking_uri)
    return MlflowClient(tracking_uri=tracking_uri)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _resolve_version(client: Any, model_name: str, target: str) -> Any:
    """Resolve either an integer version string ('2') or an alias ('candidate')."""
    if target.isdigit():
        return client.get_model_version(model_name, target)
    return client.get_model_version_by_alias(model_name, target.lstrip("@"))


def get_status(
    tracking_uri: str,
    model_name: str = REGISTERED_MODEL_NAME,
    client: Any = None,
) -> dict[str, Any]:
    """Return registered versions and alias mappings for the model."""
    c = _get_client(tracking_uri, client)
    rm = c.get_registered_model(model_name)
    aliases = dict(getattr(rm, "aliases", {}) or {})
    versions = [
        {
            "version": str(mv.version),
            "run_id": mv.run_id,
            "description": mv.description,
            "tags": dict(getattr(mv, "tags", {}) or {}),
        }
        for mv in c.search_model_versions(f"name='{model_name}'")
    ]
    versions.sort(key=lambda v: int(v["version"]))
    return {"model_name": model_name, "aliases": aliases, "versions": versions}


def promote_model(
    tracking_uri: str,
    target: str,
    approved_by: str,
    reason: str = "",
    model_name: str = REGISTERED_MODEL_NAME,
    client: Any = None,
) -> dict[str, Any]:
    """Promote a model version or alias to @champion, preserving current @champion as @previous."""
    if not approved_by.strip():
        raise ValueError("human approval is required: --approved-by must be non-empty")

    c = _get_client(tracking_uri, client)
    target_mv = _resolve_version(c, model_name, target)
    target_ver = str(target_mv.version)

    prev_ver: str | None = None
    try:
        current_champ = c.get_model_version_by_alias(model_name, "champion")
        prev_ver = str(current_champ.version)
    except Exception:
        prev_ver = None

    if prev_ver is not None and prev_ver != target_ver:
        c.set_registered_model_alias(model_name, "previous", prev_ver)

    c.set_registered_model_alias(model_name, "champion", target_ver)
    ts = _now_iso()
    c.set_model_version_tag(model_name, target_ver, "approved_by", approved_by.strip())
    c.set_model_version_tag(model_name, target_ver, "approved_at", ts)
    if reason:
        c.set_model_version_tag(model_name, target_ver, "promotion_reason", reason)

    return {
        "action": "promote",
        "model_name": model_name,
        "champion_version": target_ver,
        "previous_version": prev_ver if prev_ver != target_ver else None,
        "approved_by": approved_by.strip(),
        "approved_at": ts,
        "reason": reason,
    }


def rollback_model(
    tracking_uri: str,
    to_version: str | None = None,
    reason: str = "",
    model_name: str = REGISTERED_MODEL_NAME,
    client: Any = None,
) -> dict[str, Any]:
    """Roll @champion back to @previous (or an explicit version)."""
    c = _get_client(tracking_uri, client)
    current_champ = c.get_model_version_by_alias(model_name, "champion")
    current_ver = str(current_champ.version)

    if to_version:
        target_mv = _resolve_version(c, model_name, to_version)
    else:
        target_mv = c.get_model_version_by_alias(model_name, "previous")
    target_ver = str(target_mv.version)

    if target_ver == current_ver:
        raise ValueError(f"target version {target_ver} is already @champion")

    c.set_registered_model_alias(model_name, "champion", target_ver)
    c.set_registered_model_alias(model_name, "previous", current_ver)
    ts = _now_iso()
    c.set_model_version_tag(model_name, target_ver, "rollback_at", ts)
    if reason:
        c.set_model_version_tag(model_name, target_ver, "rollback_reason", reason)

    return {
        "action": "rollback",
        "model_name": model_name,
        "champion_version": target_ver,
        "rolled_back_from": current_ver,
        "rollback_at": ts,
        "reason": reason,
    }


def _model_id_from_config(cfg: dict[str, Any], fallback: str) -> str:
    ver = str(cfg.get("version", "")).strip()
    if ver == "v1":
        return "v1"
    if ver.startswith("v2"):
        return "v2"
    if ver.startswith("v3"):
        return "v3"
    return fallback


def fetch_registry_models(
    tracking_uri: str,
    dest_dir: str | Path,
    model_name: str = REGISTERED_MODEL_NAME,
    aliases: tuple[str, ...] = DEFAULT_ALIASES,
    client: Any = None,
) -> tuple[Path, str]:
    """Download registered alias artifacts into dest_dir/<model_id>/ and return (dest_dir, champion_id)."""
    c = _get_client(tracking_uri, client)
    dest = Path(dest_dir)
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True, exist_ok=True)

    champion_id: str | None = None
    seen_versions: dict[str, str] = {}

    for alias in aliases:
        try:
            mv = c.get_model_version_by_alias(model_name, alias)
        except Exception:
            continue
        ver = str(mv.version)
        if ver in seen_versions:
            if alias == "champion":
                champion_id = seen_versions[ver]
            continue

        raw_dir = Path(c.download_artifacts(mv.run_id, "model", str(dest / f"_dl_{alias}")))
        cfg_path = raw_dir / "config.json"
        if not cfg_path.exists():
            continue
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        model_id = _model_id_from_config(cfg, fallback=f"v{ver}")
        target = dest / model_id
        if target.exists():
            shutil.rmtree(target)
        shutil.copytree(raw_dir, target)
        shutil.rmtree(dest / f"_dl_{alias}", ignore_errors=True)
        seen_versions[ver] = model_id
        if alias == "champion":
            champion_id = model_id

    if not seen_versions:
        raise RuntimeError(f"no registered aliases {aliases} found for {model_name!r} at {tracking_uri}")
    return dest, champion_id or next(iter(seen_versions.values()))


def main() -> None:
    parser = argparse.ArgumentParser(description="Manage VoiceGuard models in MLflow Model Registry")
    parser.add_argument(
        "--tracking-uri",
        default=os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000"),
    )
    parser.add_argument("--model-name", default=REGISTERED_MODEL_NAME)
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("status", help="Show registered versions and aliases")

    p_prom = sub.add_parser("promote", help="Promote a version or alias to @champion (with human approval)")
    p_prom.add_argument("--target", required=True, help="Version number (e.g. 2) or alias (e.g. candidate)")
    p_prom.add_argument("--approved-by", required=True, help="Name/handle of approving human reviewer")
    p_prom.add_argument("--reason", default="", help="Approval rationale")

    p_rb = sub.add_parser("rollback", help="Roll @champion back to @previous (or --to-version)")
    p_rb.add_argument("--to-version", default=None, help="Optional explicit target version")
    p_rb.add_argument("--reason", default="", help="Rollback reason")

    args = parser.parse_args()
    if args.cmd == "status":
        res = get_status(args.tracking_uri, args.model_name)
    elif args.cmd == "promote":
        res = promote_model(
            args.tracking_uri,
            target=args.target,
            approved_by=args.approved_by,
            reason=args.reason,
            model_name=args.model_name,
        )
    else:
        res = rollback_model(
            args.tracking_uri,
            to_version=args.to_version,
            reason=args.reason,
            model_name=args.model_name,
        )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
