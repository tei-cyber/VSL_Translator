#!/usr/bin/env python3
"""
Generate a 300-DPI thesis chart comparing CPU-only (no-dGPU laptop) vs
GPU-accelerated (RTX 3070) VSL Translator performance.

Reads:
  experiments/mediapipe_gpu/results.json
  experiments/mediapipe_gpu/model_conformer_gpu_ls01/report/summary.json
  models/vsl400_conformer/report/summary.json
Writes:
  experiments/mediapipe_gpu/cpu_vs_gpu_benchmark.png
"""
import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_vsl")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpu-conformer-ms", type=float, default=1.40, help="TFLite CPU Conformer ms/call")
    ap.add_argument("--gpu-conformer-ms", type=float, default=2.57, help="Keras RTX 3070 Conformer ms/call")
    args = ap.parse_args()

    res = json.loads((REPORTS_DIR / "mp_gpu_fps_benchmark.json").read_text(encoding="utf-8"))
    cpu_sum = json.loads((ROOT / "archive/models/cpu_holistic/models/vsl400_conformer/report/summary.json").read_text(encoding="utf-8"))
    mv_sum = json.loads((ROOT / "models/vsl400_conformer_mv_s3/report/summary.json").read_text(encoding="utf-8"))
    mv_ens = json.loads((REPORTS_DIR / "vsl400_conformer_mv_ens3.json").read_text(encoding="utf-8"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.6), gridspec_kw={"width_ratios": [1.1, 1.05]})

    # --- Panel A: Per-component & full landmark extraction latency (ms/frame) ---
    cats = ["Pose\nLandmarker", "Face\nLandmarker", "Hand\nLandmarker", "Full Pipeline\n(Pose+Face+Hand)"]
    cpu_ms = [
        res["pose_cpu"]["result"]["ms_per_frame"],
        res["face_cpu"]["result"]["ms_per_frame"],
        res["hand_cpu"]["result"]["ms_per_frame"],
        res["legacy_holistic_cpu"]["result"]["ms_per_frame"],
    ]
    gpu_ms = [
        res["pose_gpu"]["result"]["ms_per_frame"],
        res["face_gpu"]["result"]["ms_per_frame"],
        res["hand_gpu"]["result"]["ms_per_frame"],
        res["combo"]["result"]["ms_per_frame"],
    ]

    x = np.arange(len(cats))
    w = 0.34
    b_cpu = ax1.bar(x - w / 2, cpu_ms, w, label="CPU-Only (Ryzen 7 5800H / XNNPACK)", color="#64748b")
    b_gpu = ax1.bar(x + w / 2, gpu_ms, w, label="GPU (RTX 3070 / OpenGL ES)", color="#1f3a5f")

    for bars in (b_cpu, b_gpu):
        for bar in bars:
            h = bar.get_height()
            ax1.annotate(f"{h:.1f} ms", (bar.get_x() + bar.get_width() / 2, h),
                         xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8.5)

    for i, (c, g) in enumerate(zip(cpu_ms, gpu_ms)):
        spd = c / g
        ax1.annotate(f"{spd:.1f}x faster", (x[i], max(c, g) + 4.8),
                     ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#059669")

    ax1.axhline(33.3, color="#dc2626", linestyle="--", linewidth=1.2, alpha=0.75, label="30 FPS budget (33.3 ms)")
    ax1.set_ylabel("Latency per Frame (ms) — lower is better")
    ax1.set_ylim(0, max(cpu_ms) + 14)
    ax1.set_xticks(x)
    ax1.set_xticklabels(cats, fontsize=9)
    ax1.set_title("A. Landmark Extraction Latency (480p Video Mode)", fontweight="bold", pad=10)
    ax1.legend(loc="upper left", fontsize=8.5, frameon=True)

    # --- Panel B: End-to-End Live System Throughput across 3 Hardware Tiers ---
    # Conformer runs asynchronously on mobile (0 ms camera block) and pred_every=2 on laptop.
    hol_cpu = res["legacy_holistic_cpu"]["result"]["ms_per_frame"]
    tasks_gpu = res["combo"]["result"]["ms_per_frame"]
    cf_cpu_amort = args.cpu_conformer_ms / 2.0
    mobile_lm_ms = 71.4  # Galaxy A71 (SD 730): ~14 FPS (Pose Lite CPU || Hand GPU/CPU, faceEveryN=10)
    mobile_cls_amort = 0.0  # Async background thread (INT8 2.30 MB) does not block camera FPS

    modes = [
        "Laptop GPU\n(RTX 3070)\nTasks GPU + TFLite",
        "Laptop CPU-Only\n(No dGPU)\nHolistic + TFLite",
        "Android Mobile\n(Galaxy A71, SD730)\nPose Lite + INT8",
    ]
    lm_part = np.array([tasks_gpu, hol_cpu, mobile_lm_ms])
    cf_part = np.array([cf_cpu_amort, cf_cpu_amort, mobile_cls_amort])
    totals = lm_part + cf_part
    fps_vals = 1000.0 / totals

    x2 = np.arange(len(modes))
    ax2.bar(x2, lm_part, 0.50, label="Landmark Extraction (Pose+Face+Hand)", color="#2563eb")
    ax2.bar(x2, cf_part, 0.50, bottom=lm_part, label="Conformer TFLite (amortized)", color="#f59e0b")

    for i in range(len(modes)):
        extra = "\n(async INT8)" if i == 2 else ""
        ax2.annotate(
            f"{totals[i]:.1f} ms\n({fps_vals[i]:.1f} FPS){extra}",
            (x2[i], totals[i]),
            xytext=(0, 4), textcoords="offset points",
            ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#111827",
        )

    ax2.axhline(33.3, color="#dc2626", linestyle="--", linewidth=1.2, alpha=0.75, label="30 FPS real-time (33.3 ms)")
    ax2.axhline(16.7, color="#059669", linestyle=":", linewidth=1.2, alpha=0.8, label="60 FPS smooth (16.7 ms)")
    ax2.set_ylabel("End-to-End Frame Time (ms) — lower is better")
    ax2.set_ylim(0, max(totals) + 28)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(modes, fontsize=8.8)
    ax2.set_title("B. Live Pipeline Latency & FPS Across 3 Hardware Tiers", fontweight="bold", pad=10)
    ax2.legend(loc="upper left", fontsize=8.0, frameon=True)

    # Accuracy footnote (updated to final Multi-View Conformer models)
    acc_note = (
        f"VSL400 Held-Out Test (5,255 clips, 400 words):  "
        f"Legacy CPU Conformer = {cpu_sum['top1']*100:.2f}% Top-1   |   "
        f"Multi-View Single (mv_s3, 2.30 MB INT8 / 4.13 MB FP16) = {mv_sum['top1']*100:.2f}% Top-1 / {mv_sum['top5']*100:.2f}% Top-5\n"
        f"3x Multi-View Conformer Ensemble (mv_s1+s2+s3) = {mv_ens['top1']*100:.2f}% Top-1 / {mv_ens['top5']*100:.2f}% Top-5 / "
        f"{mv_ens['macro_f1']*100:.2f}% Macro F1 (100.0% TFLite FP16/INT8 parity)"
    )

    fig.suptitle("VSL Translator: Multi-Hardware Deployment Benchmark (GPU Laptop vs. CPU Laptop vs. Mobile)",
                 fontsize=12.8, fontweight="bold", y=0.99)
    fig.text(0.5, 0.01, acc_note, ha="center", va="bottom", fontsize=8.4, color="#374151")
    plt.tight_layout(rect=[0, 0.065, 1, 0.94])

    out = FIGURES_DIR / "06_cpu_vs_gpu_benchmark.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"Saved: {out} (CPU Conformer={args.cpu_conformer_ms:.2f} ms, GPU Conformer={args.gpu_conformer_ms:.2f} ms)")


if __name__ == "__main__":
    main()
