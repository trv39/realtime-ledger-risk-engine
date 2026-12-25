"""Generate recruiter-ready benchmark and drift charts from verified JSON metric artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _apply_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "#fafafa",
        "axes.edgecolor": "#cccccc",
        "axes.grid": True,
        "grid.color": "#e2e2e2",
        "grid.linestyle": "--",
        "grid.alpha": 0.8,
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
    })


def plot_batch_vs_streaming(batch: dict, streaming: dict, out_path: Path) -> None:
    models = [
        ("Logistic Regression\n(Offline Batch)", batch["logistic_regression"]),
        ("XGBoost Hist\n(Offline Batch)", batch["xgboost_hist"]),
        ("River HoeffdingTree\n(Online, 72k ev/s)", streaming["hoeffding_tree"]),
        ("River HAT + ADWIN\n(Online, 6.9k ev/s)", streaming["hoeffding_adaptive_tree"]),
    ]

    labels = [m[0] for m in models]
    roc_vals = [m[1]["roc_auc"] for m in models]
    pr_vals = [m[1]["pr_auc"] for m in models]
    rec_vals = [m[1]["recall_at_1pct_fpr"] for m in models]

    x = np.arange(len(labels))
    width = 0.25

    fig, ax = plt.subplots(figsize=(10.5, 5.4))
    b1 = ax.bar(x - width, roc_vals, width, label="ROC-AUC", color="#1f4e79")
    b2 = ax.bar(x, pr_vals, width, label="PR-AUC", color="#2e8b57")
    b3 = ax.bar(x + width, rec_vals, width, label="Recall @ 1% FPR", color="#d97706")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.3f}",
                xy=(bar.get_x() + bar.get_width() / 2.0, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.5,
            )

    ax.set_ylabel("Score")
    ax.set_ylim(0.0, 1.12)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_title("Offline Batch vs. Online Streaming Benchmark (831,925 Chronological Test Events)")
    ax.legend(loc="upper right", frameon=True)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_concept_drift_recovery(drift_data: dict, delayed_data: dict, out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2))

    phases = [
        ("Phase 1\nPre-Drift\n(40k rows)", "phase1_pre_drift"),
        ("Phase 2\nPost-Drift Early\n(20k rows)", "phase2_post_drift_early"),
        ("Phase 2\nPost-Drift Late\n(60k rows)", "phase2_post_drift_late"),
    ]
    segs = drift_data["segments"]
    xgb_rec = [segs[k]["frozen_xgboost"]["recall_at_1pct_fpr"] for _, k in phases]
    hat_rec = [segs[k]["online_hoeffding_adaptive_tree"]["recall_at_1pct_fpr"] for _, k in phases]

    x = np.arange(len(phases))
    w = 0.34
    bars_xgb = ax1.bar(x - w / 2, xgb_rec, w, label="Frozen XGBoost", color="#c0392b")
    bars_hat = ax1.bar(x + w / 2, hat_rec, w, label="Online HAT (ADWIN)", color="#1b7f79")

    for bars in (bars_xgb, bars_hat):
        for bar in bars:
            h = bar.get_height()
            ax1.annotate(
                f"{h:.2f}",
                xy=(bar.get_x() + bar.get_width() / 2.0, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.5,
            )

    ax1.set_xticks(x)
    ax1.set_xticklabels([p[0] for p in phases])
    ax1.set_ylim(0.0, 1.14)
    ax1.set_ylabel("Recall @ 1% FPR")
    ax1.set_title("Abrupt Partial-Drain Drift: Recall @ 1% FPR")
    ax1.legend(loc="upper right", frameon=True)
    ax1.set_axisbelow(True)

    windows = delayed_data["concept_drift_by_delay"]["rolling_10k_windows"]
    x_k = [w_item["end_idx"] / 1000.0 for w_item in windows]
    drift_k = delayed_data["concept_drift_by_delay"]["drift_index"] / 1000.0

    series = [
        ("frozen_xgboost", "Frozen XGBoost", "#c0392b", "-", "o"),
        ("hat_delay_0h", "Online HAT (0h delay)", "#1b7f79", "-", "s"),
        ("hat_delay_24h", "Online HAT (24h delay)", "#2563eb", "--", "^"),
        ("hat_delay_72h", "Online HAT (72h delay)", "#7c3aed", ":", "d"),
    ]

    for key, label, color, ls, marker in series:
        y_vals = [w_item[key]["roc_auc"] for w_item in windows]
        ax2.plot(x_k, y_vals, label=label, color=color, linestyle=ls, marker=marker, markersize=4.5, linewidth=1.8)

    ax2.axvline(drift_k, color="#333333", linestyle="--", linewidth=1.2, alpha=0.8)
    ax2.text(drift_k + 2.0, 0.43, "Drift injected\n(40k events)", fontsize=8.5, color="#333333")
    ax2.set_xlabel("Cumulative Stream Events (thousands)")
    ax2.set_ylabel("Rolling 10k-Window ROC-AUC")
    ax2.set_ylim(0.35, 1.04)
    ax2.set_title("Multi-Day Drift Trajectory by Label Delay (160k Events, 337h)")
    ax2.legend(loc="lower right", frameon=True, fontsize=8.5)
    ax2.set_axisbelow(True)

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_label_delay_sensitivity(delayed_data: dict, out_path: Path) -> None:
    stat = delayed_data["stationary_hoeffding_tree_by_delay"]
    delays = [("0h (Immediate)", "delay_0h"), ("24h Delay", "delay_24h"), ("72h Delay", "delay_72h")]

    labels = [d[0] for d in delays]
    roc_vals = [stat[k]["roc_auc"] for _, k in delays]
    pr_vals = [stat[k]["pr_auc"] for _, k in delays]
    rec_vals = [stat[k]["recall_at_1pct_fpr"] for _, k in delays]

    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(8.8, 4.8))
    ax.plot(x, roc_vals, marker="o", linewidth=2.2, color="#1f4e79", label="ROC-AUC")
    ax.plot(x, rec_vals, marker="s", linewidth=2.2, color="#d97706", label="Recall @ 1% FPR")
    ax.plot(x, pr_vals, marker="^", linewidth=2.2, color="#2e8b57", label="PR-AUC")

    for xi, (rv, rec, pv) in enumerate(zip(roc_vals, rec_vals, pr_vals)):
        ax.annotate(f"{rv:.3f}", (xi, rv), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.5, color="#1f4e79")
        ax.annotate(f"{rec:.3f}", (xi, rec), textcoords="offset points", xytext=(0, -14), ha="center", fontsize=8.5, color="#d97706")
        ax.annotate(f"{pv:.3f}", (xi, pv), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.5, color="#2e8b57")

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0.25, 1.08)
    ax.set_ylabel("Score")
    ax.set_title("Stationary Stream Sensitivity to Chargeback / Label Delay (831,925 Events)")
    ax.legend(loc="lower left", frameon=True)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def generate_all_charts(models_dir: Path, out_dir: Path) -> list[Path]:
    _apply_style()
    out_dir.mkdir(parents=True, exist_ok=True)

    batch = json.loads((models_dir / "batch_metrics.json").read_text())
    streaming = json.loads((models_dir / "streaming_metrics.json").read_text())
    drift_data = json.loads((models_dir / "drift_stress_test.json").read_text())
    delayed_data = json.loads((models_dir / "delayed_label_metrics.json").read_text())

    p1 = out_dir / "01_batch_vs_streaming.png"
    p2 = out_dir / "02_concept_drift_recovery.png"
    p3 = out_dir / "03_label_delay_sensitivity.png"

    plot_batch_vs_streaming(batch, streaming, p1)
    plot_concept_drift_recovery(drift_data, delayed_data, p2)
    plot_label_delay_sensitivity(delayed_data, p3)
    return [p1, p2, p3]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate benchmark charts from JSON artifacts.")
    parser.add_argument("--models-dir", default="models")
    parser.add_argument("--out-dir", default="docs/charts")
    args = parser.parse_args()
    generated = generate_all_charts(Path(args.models_dir), Path(args.out_dir))
    for path in generated:
        print(f"GENERATED {path} ({round(path.stat().st_size / 1024.0, 2)} KB)")
