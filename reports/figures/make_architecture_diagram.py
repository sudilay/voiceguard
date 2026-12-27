"""Generate the VoiceGuard deployed system architecture figure (PDF + PNG) for the final report.

Usage:
    python reports/figures/make_architecture_diagram.py
Outputs:
    reports/figures/architecture_final.pdf
    reports/figures/architecture_final.png
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt

OUT_DIR = Path(__file__).resolve().parent


def _box(ax, x, y, w, h, title, body="", fc="#ffffff", ec="#334155", title_color="#0f172a", lw=1.3):
    patch = mpatches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        zorder=3,
    )
    ax.add_patch(patch)
    if body:
        ax.text(
            x + w / 2,
            y + h * 0.67,
            title,
            ha="center",
            va="center",
            fontsize=8.6,
            fontweight="bold",
            color=title_color,
            zorder=4,
        )
        ax.text(
            x + w / 2,
            y + h * 0.29,
            body,
            ha="center",
            va="center",
            fontsize=7.1,
            color="#334155",
            linespacing=1.25,
            zorder=4,
        )
    else:
        ax.text(
            x + w / 2,
            y + h / 2,
            title,
            ha="center",
            va="center",
            fontsize=8.6,
            fontweight="bold",
            color=title_color,
            zorder=4,
        )


def _group(ax, x, y, w, h, label, fc="#f8fafc", ec="#94a3b8", label_color="#1e293b"):
    patch = mpatches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.01,rounding_size=0.022",
        facecolor=fc,
        edgecolor=ec,
        linewidth=1.1,
        linestyle="--",
        zorder=1,
    )
    ax.add_patch(patch)
    ax.text(
        x + 0.015,
        y + h - 0.022,
        label,
        ha="left",
        va="top",
        fontsize=8.5,
        fontweight="bold",
        color=label_color,
        zorder=2,
    )


def _arrow(ax, x1, y1, x2, y2, label="", color="#475569", rad=0.0, ls="-", lx=0.0, ly=0.0):
    ax.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops=dict(
            arrowstyle="-|>,head_length=0.55,head_width=0.32",
            color=color,
            lw=1.35,
            linestyle=ls,
            connectionstyle=f"arc3,rad={rad}",
            shrinkA=2,
            shrinkB=2,
        ),
        zorder=5,
    )
    if label:
        mx = (x1 + x2) / 2 + lx
        my = (y1 + y2) / 2 + ly
        ax.text(
            mx,
            my,
            label,
            ha="center",
            va="center",
            fontsize=6.8,
            color="#334155",
            bbox=dict(boxstyle="round,pad=0.16", fc="#ffffff", ec="none", alpha=0.9),
            zorder=6,
        )


def build():
    fig, ax = plt.subplots(figsize=(12.2, 6.4), dpi=220)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Title
    ax.text(
        0.5,
        0.965,
        "VoiceGuard: End-to-End MLOps System Architecture",
        ha="center",
        va="center",
        fontsize=13,
        fontweight="bold",
        color="#0f172a",
    )
    ax.text(
        0.5,
        0.93,
        "Versioned Data (DVC + MinIO)  •  Tracked Training & Registry (MLflow)  •  Scaled Serving (Nginx + FastAPI)  •  Monitoring & Guarded Updates",
        ha="center",
        va="center",
        fontsize=8.2,
        color="#475569",
    )

    # 1. Data Pipeline group (top-left)
    _group(ax, 0.02, 0.50, 0.30, 0.39, "1. Data Pipeline (DVC + MinIO S3)", fc="#eff6ff", ec="#60a5fa", label_color="#1d4ed8")
    _box(ax, 0.04, 0.74, 0.26, 0.095, "Datasets (166,535 clips)", "ASVspoof 2019, In-the-Wild, LibriSpeech,\nPiper & Kokoro TTS, Speech Accent Archive", fc="#ffffff", ec="#3b82f6")
    _box(ax, 0.04, 0.625, 0.26, 0.09, "Preprocess (pp-1.0) & Validation", "16 kHz mono, trim 40 dB, -23 dBFS, 4 s\nSpeaker-disjoint splits & shortcut checks", fc="#ffffff", ec="#3b82f6")
    _box(ax, 0.04, 0.515, 0.26, 0.085, "DVC + MinIO S3 (:9000)", "dvc.yaml / dvc.lock (MD5 hashes)\nBuckets: voiceguard-dvc, mlflow-artifacts", fc="#dbeafe", ec="#2563eb")
    _arrow(ax, 0.17, 0.74, 0.17, 0.715, color="#2563eb")
    _arrow(ax, 0.17, 0.625, 0.17, 0.60, color="#2563eb")

    # 2. Training & Registry group (top-middle)
    _group(ax, 0.35, 0.50, 0.30, 0.39, "2. Training & Model Registry", fc="#f5f3ff", ec="#a78bfa", label_color="#6d28d9")
    _box(ax, 0.37, 0.74, 0.26, 0.095, "Frozen wav2vec2-base (L4)", "+ LogisticRegression (~770 params)\nCPU retraining in seconds; Policy A/B", fc="#ffffff", ec="#7c3aed")
    _box(ax, 0.37, 0.625, 0.26, 0.09, "MLflow Tracking & Registry (:5000)", "voiceguard-detector: @champion, @candidate,\n@previous, @ablation + data_version tags", fc="#ede9fe", ec="#6d28d9")
    _box(ax, 0.37, 0.515, 0.26, 0.085, "Human-Approved Promote / Rollback", "voiceguard.model_registry CLI\nR1–R4 gates + explicit reviewer sign-off", fc="#ffffff", ec="#7c3aed")
    _arrow(ax, 0.50, 0.74, 0.50, 0.715, color="#6d28d9")
    _arrow(ax, 0.50, 0.60, 0.50, 0.625, color="#6d28d9")

    # 3. Serving & Scaling group (top-right)
    _group(ax, 0.68, 0.50, 0.30, 0.39, "3. Serving & Scaling (Docker Compose)", fc="#ecfdf5", ec="#34d399", label_color="#047857")
    _box(ax, 0.70, 0.74, 0.26, 0.095, "Clients & Web Demo", "REST API callers, Gradio /ui (upload/mic),\nload_test.py benchmark client", fc="#ffffff", ec="#10b981")
    _box(ax, 0.70, 0.625, 0.26, 0.09, "Nginx Load Balancer (:8000)", "Round-robin across --scale api=N replicas\nWebSockets for Gradio, 25 MB upload limit", fc="#d1fae5", ec="#059669")
    _box(ax, 0.70, 0.515, 0.26, 0.085, "FastAPI Replicas (1..N) + Gradio", "/v1/predict, /v1/models, /v1/admin/reload\nZero raw audio stored (immediate unlink)", fc="#ffffff", ec="#059669")
    _arrow(ax, 0.83, 0.74, 0.83, 0.715, color="#059669")
    _arrow(ax, 0.83, 0.625, 0.83, 0.60, color="#059669")

    # Cross-group arrows (top row)
    _arrow(ax, 0.30, 0.67, 0.37, 0.78, label="DVC hashes", color="#334155", ly=0.03)
    _arrow(ax, 0.30, 0.555, 0.37, 0.655, label="S3 artifacts", color="#334155", ls="--", ly=-0.025)
    _arrow(ax, 0.63, 0.665, 0.70, 0.565, label="@champion\n/reload", color="#0f766e", ls="--", ly=0.025)

    # 4. Monitoring & Retraining Loop (bottom-right/center)
    _group(ax, 0.35, 0.14, 0.63, 0.28, "4. Monitoring & Guarded Update Loop (SQLite Log -> Drift -> Review -> Retrain)", fc="#fff7ed", ec="#fb923c", label_color="#c2410c")
    _box(ax, 0.74, 0.20, 0.215, 0.13, "SQLite Prediction Log", "request_id, score, decision,\nlatency, audio stats, embedding\n(no raw audio)", fc="#ffedd5", ec="#ea580c")
    _box(ax, 0.505, 0.20, 0.205, 0.13, "Label-Free Drift Signals", "C2ST AUC, Novelty rate,\nScore KS, Fake share, Audio PSI\n(2-window alert rule)", fc="#ffffff", ec="#ea580c")
    _box(ax, 0.37, 0.20, 0.105, 0.13, "Review &\nRetrain", "Label sample\n-> fit v(n+1)\n-> R1–R4", fc="#ffffff", ec="#ea580c")
    _arrow(ax, 0.83, 0.515, 0.84, 0.34, label="log_prediction()", color="#ea580c", lx=0.055, ly=0.025)
    _arrow(ax, 0.735, 0.265, 0.715, 0.265, color="#ea580c")
    _arrow(ax, 0.50, 0.265, 0.48, 0.265, color="#ea580c")
    _arrow(ax, 0.425, 0.34, 0.445, 0.505, label="candidate\nmodel", color="#c2410c", lx=-0.045, ly=0.02)

    # 5. CI/CD group (bottom-left)
    _group(ax, 0.02, 0.14, 0.30, 0.28, "5. CI/CD (GitHub Actions)", fc="#f1f5f9", ec="#64748b", label_color="#334155")
    _box(ax, 0.04, 0.255, 0.26, 0.09, "Automated Test Suite", "pytest: metrics, drift, data_version,\nmodel_registry, prediction_log, API", fc="#ffffff", ec="#475569")
    _box(ax, 0.04, 0.16, 0.26, 0.075, "Compose & Docker Build Check", "docker compose config + Buildx (api, mlflow)", fc="#e2e8f0", ec="#475569")
    _arrow(ax, 0.17, 0.255, 0.17, 0.235, color="#475569")

    # Footer note
    ax.text(
        0.5,
        0.06,
        "Shared code contract (src/voiceguard): canonical pp-1.0 preprocessing, speaker-disjoint splits, metrics, data_version, and model_registry are imported identically by training and serving.",
        ha="center",
        va="center",
        fontsize=7.6,
        style="italic",
        color="#475569",
    )

    plt.tight_layout(pad=0.3)
    for ext in ("pdf", "png"):
        out = OUT_DIR / f"architecture_final.{ext}"
        fig.savefig(out, bbox_inches="tight", dpi=220)
        print(f"Wrote {out}")
    plt.close(fig)


if __name__ == "__main__":
    build()
