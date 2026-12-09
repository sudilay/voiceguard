"""VoiceGuard data pipeline: unified manifest builder and data validation report.

Reads the DVC-tracked K1/K2 metadata files, builds a unified manifest matching
docs/architecture.md, verifies schema and speaker-disjoint splits, and computes
shortcut AUCs on non-test splits.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

MANIFEST_COLUMNS = [
    "utt_id",
    "source",
    "split",
    "label",
    "generator",
    "voice",
    "speaker",
    "gender",
    "native_language",
    "duration_s",
    "silence_ratio",
    "rms_dbfs",
    "rolloff99_hz",
    "est_snr_db",
    "duration_trimmed_s",
    "preprocess_version",
]

SHORTCUT_FEATURES = [
    "silence_ratio",
    "rms_dbfs",
    "duration_s",
    "duration_trimmed_s",
    "rolloff99_hz",
    "est_snr_db",
]

# Groups of splits that must be strictly speaker-disjoint within each dataset.
DISJOINT_GROUPS = {
    "asvspoof2019": ["asv_train", "asv_calib", "asv_val", "asv_eval"],
    "itw": ["itw_stream", "itw_test"],
    "saa": ["saa_val", "saa_test"],
    "librispeech_clean_tts": ["lib_ref", "lib_adapt", "lib_calib", "lib_val", "lib_test"],
    "librispeech_drift": ["drift_ref", "drift_live"],
}


def build_manifest(k2_dir: Path, out_path: Path) -> pd.DataFrame:
    """Combine meta_asv.csv and meta_other.csv into the canonical manifest schema."""
    asv = pd.read_csv(k2_dir / "meta_asv.csv", low_memory=False)
    other = pd.read_csv(k2_dir / "meta_other.csv", low_memory=False)

    # Align columns across both metadata tables
    if "attack" in asv.columns and "generator" not in asv.columns:
        asv["generator"] = asv["attack"]

    for col in MANIFEST_COLUMNS:
        if col not in asv.columns:
            asv[col] = np.nan
        if col not in other.columns:
            other[col] = np.nan

    combined = pd.concat([asv, other], ignore_index=True)
    ok_mask = combined["ok"].astype(str).str.lower() == "true"
    valid = combined.loc[ok_mask, MANIFEST_COLUMNS].copy()
    valid["label"] = valid["label"].astype(int)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    valid.to_csv(out_path, index=False)
    return combined, valid


def check_speaker_disjoint(df: pd.DataFrame) -> dict:
    """Verify zero speaker overlap between splits within each dataset group."""
    report = {}
    all_passed = True
    for group_name, splits in DISJOINT_GROUPS.items():
        present = [s for s in splits if (df["split"] == s).any()]
        overlaps = {}
        for i in range(len(present)):
            s1 = present[i]
            spk1 = set(df.loc[df["split"] == s1, "speaker"].dropna().astype(str))
            for j in range(i + 1, len(present)):
                s2 = present[j]
                spk2 = set(df.loc[df["split"] == s2, "speaker"].dropna().astype(str))
                shared = spk1 & spk2
                if shared:
                    overlaps[f"{s1}_vs_{s2}"] = len(shared)
                    all_passed = False
        report[group_name] = {
            "splits_checked": present,
            "passed": len(overlaps) == 0,
            "overlaps": overlaps,
        }
    return {"all_passed": all_passed, "groups": report}


def compute_shortcut_auc(df: pd.DataFrame) -> dict:
    """Compute single-feature shortcut AUCs on non-test splits with both classes.

    Test splits (asv_eval, itw_test, lib_test, saa_test) are intentionally excluded.
    """
    eval_slices = {
        "asv_train": df[df["split"] == "asv_train"],
        "asv_calib": df[df["split"] == "asv_calib"],
        "itw_stream": df[df["split"] == "itw_stream"],
        "lib_adapt": df[df["split"] == "lib_adapt"],
    }
    results = {}
    for name, sub in eval_slices.items():
        y = sub["label"].to_numpy()
        if len(sub) == 0 or len(np.unique(y)) < 2:
            continue
        feats = {}
        for feat in SHORTCUT_FEATURES:
            vals = pd.to_numeric(sub[feat], errors="coerce")
            mask = vals.notna()
            if mask.sum() < 10 or len(np.unique(y[mask])) < 2:
                continue
            auc = float(roc_auc_score(y[mask], vals[mask]))
            # Report direction-invariant separability (max(auc, 1-auc)) and raw auc
            feats[feat] = {
                "auc": round(auc, 4),
                "separability": round(max(auc, 1.0 - auc), 4),
            }
        results[name] = {
            "n_rows": int(len(sub)),
            "n_real": int((y == 0).sum()),
            "n_fake": int((y == 1).sum()),
            "features": feats,
        }
    return results


def validate(k1_dir: Path, k2_dir: Path, manifest_path: Path, report_path: Path) -> dict:
    """Run full manifest build and validation checks."""
    raw_combined, valid = build_manifest(k2_dir, manifest_path)
    k1_manifest = pd.read_csv(k1_dir / "lib_manifest.csv", low_memory=False)

    n_total = int(len(raw_combined))
    n_valid = int(len(valid))
    n_failed = n_total - n_valid

    labels_ok = bool(set(valid["label"].unique()).issubset({0, 1}))
    pp_versions = sorted(valid["preprocess_version"].dropna().astype(str).unique().tolist())
    schema_ok = bool(all(c in valid.columns for c in MANIFEST_COLUMNS) and labels_ok)

    split_summary = {}
    for split_name, grp in valid.groupby("split", sort=True):
        split_summary[str(split_name)] = {
            "rows": int(len(grp)),
            "speakers": int(grp["speaker"].nunique(dropna=True)),
            "real": int((grp["label"] == 0).sum()),
            "fake": int((grp["label"] == 1).sum()),
        }

    disjoint_report = check_speaker_disjoint(valid)
    shortcut_report = compute_shortcut_auc(valid)

    report = {
        "schema": {
            "passed": schema_ok,
            "columns": MANIFEST_COLUMNS,
            "preprocess_versions": pp_versions,
            "labels_valid": labels_ok,
        },
        "counts": {
            "k1_manifest_rows": int(len(k1_manifest)),
            "k2_total_rows": n_total,
            "k2_valid_rows": n_valid,
            "k2_failed_rows": n_failed,
        },
        "speaker_disjoint": disjoint_report,
        "splits": split_summary,
        "shortcut_auc_non_test": shortcut_report,
    }

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="VoiceGuard DVC data pipeline")
    parser.add_argument("--k1-dir", type=Path, default=Path("data/voiceguard_audio_k1"))
    parser.add_argument("--k2-dir", type=Path, default=Path("data/voiceguard_embeddings_k2"))
    parser.add_argument("--manifest-out", type=Path, default=Path("data/processed/manifest.csv"))
    parser.add_argument("--report-out", type=Path, default=Path("results/data_validation_report.json"))
    args = parser.parse_args()

    report = validate(args.k1_dir, args.k2_dir, args.manifest_out, args.report_out)
    print(f"Manifest built: {report['counts']['k2_valid_rows']} valid rows ({report['counts']['k2_failed_rows']} dropped)")
    print(f"Schema passed: {report['schema']['passed']}")
    print(f"Speaker-disjoint passed: {report['speaker_disjoint']['all_passed']}")


if __name__ == "__main__":
    main()
