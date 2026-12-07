#!/usr/bin/env python3
"""
make_thesis_charts.py -- generate 300-DPI thesis figures from saved VSL Translator reports.

    source .venv-train/bin/activate && python make_thesis_charts.py

Writes PNGs to reports/figures/:
  01_model_progression.png   Top-1 / Top-5 / Macro F1 across pipeline milestones
  02_training_curves.png     Validation Macro F1 & Loss: BiLSTM vs Conformer vs Conformer+no_sign
  03_per_word_f1_dist.png    Per-word F1 distribution across all 400 VSL400 words
  04_top_confusions.png      Top 15 confused VSL400 word pairs (Conformer)
"""
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_vsl")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path("reports/figures")
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
})


def load_json(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def fig1_progression():
    v3_bi = load_json("models/v3_bilstm/report/summary.json")
    v4_bi = load_json("models/vsl400_bilstm/report/summary.json")
    v4_cf = load_json("models/vsl400_conformer/report/summary.json")
    ns_path = Path("models/vsl400_conformer_nosign/report/summary.json")
    if not ns_path.exists():
        ns_path = Path("archive/models/cpu_holistic/models/vsl400_conformer_nosign/report/summary.json")
    v4_ns = load_json(ns_path)
    v4_dom = load_json("models/vsl400_conformer_dom_s1/report/summary.json")
    v4_e3 = load_json("reports/vsl400_conformer_ens3.json")
    mv_s3 = load_json("models/vsl400_conformer_mv_s3/report/summary.json")
    mv_e3 = load_json("reports/vsl400_conformer_mv_ens3.json")

    labels = [
        "ViSign BiLSTM\n(100w)",
        "VSL400 BiLSTM\n(400w, 2L)",
        "Conformer\n(front, 16.9k)",
        "Conformer\n(+no_sign)",
        "Conformer\n(+domain-aug)",
        "3x Ensemble\n(front, 16.9k)",
        "MV Conformer\n(single, 51.4k)",
        "3x MV Ensemble\n(51.4k, Final)",
    ]
    top1 = [
        v3_bi["word_only_acc"] * 100,
        v4_bi["top1"] * 100,
        v4_cf["top1"] * 100,
        v4_ns["word_only_acc"] * 100,
        v4_dom["top1"] * 100,
        v4_e3["top1"] * 100,
        mv_s3["top1"] * 100,
        mv_e3["top1"] * 100,
    ]
    mf1 = [
        v3_bi["word_macro_f1"] * 100,
        v4_bi["macro_f1"] * 100,
        v4_cf["macro_f1"] * 100,
        v4_ns["word_macro_f1"] * 100,
        v4_dom["macro_f1"] * 100,
        v4_e3["macro_f1"] * 100,
        mv_s3["macro_f1"] * 100,
        mv_e3["macro_f1"] * 100,
    ]
    top5 = [
        v3_bi["top5"] * 100,
        v4_bi["top5"] * 100,
        v4_cf["top5"] * 100,
        v4_ns["top5"] * 100,
        v4_dom["top5"] * 100,
        v4_e3["top5"] * 100,
        mv_s3["top5"] * 100,
        mv_e3["top5"] * 100,
    ]

    x = np.arange(len(labels))
    w = 0.26
    fig, ax = plt.subplots(figsize=(13.5, 5.6))
    ax.axvspan(5.5, 7.5, color="#eff6ff", alpha=0.85, zorder=0)
    b1 = ax.bar(x - w, top1, w, label="Word Top-1 Acc (%)", color="#2563eb", zorder=3)
    b2 = ax.bar(x, mf1, w, label="Word Macro F1 (%)", color="#059669", zorder=3)
    b3 = ax.bar(x + w, top5, w, label="Top-5 Acc (%)", color="#f59e0b", zorder=3)

    for idx_b, bars in enumerate((b1, b2, b3)):
        for i, bar in enumerate(bars):
            h = bar.get_height()
            fw = "bold" if i == len(labels) - 1 else "normal"
            ax.annotate(f"{h:.1f}", (bar.get_x() + bar.get_width() / 2, h),
                        xytext=(0, 3), textcoords="offset points",
                        ha="center", va="bottom", fontsize=7.8, fontweight=fw)

    ax.text(6.5, 111.5, "Multi-View + Online + Domain-Aug (51.4k train)",
            ha="center", va="top", fontsize=8.4, fontweight="bold", color="#1e40af")
    ax.set_ylabel("Score (%)")
    ax.set_ylim(0, 114)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.8)
    ax.set_title("VSL Translator: Signer-Held-Out Accuracy Progression (100 -> 400 Words, 5 Unseen Signers)",
                 pad=12, fontweight="bold")
    ax.legend(loc="lower right", frameon=True)
    fig.tight_layout()
    fig.savefig(OUT / "01_model_progression.png", dpi=300)
    plt.close(fig)


def fig2_curves():
    ns_hist = Path("models/vsl400_conformer_nosign/report/history.csv")
    if not ns_hist.exists():
        ns_hist = Path("archive/models/cpu_holistic/models/vsl400_conformer_nosign/report/history.csv")
    runs = [
        ("VSL400 BiLSTM (2L)", "models/vsl400_bilstm/report/history.csv", "#64748b", "--"),
        ("Front Conformer (16.9k)", "models/vsl400_conformer/report/history.csv", "#2563eb", "-"),
        ("Conformer (+no_sign)", str(ns_hist), "#059669", "-."),
        ("MV Conformer s3 (51.4k, Final)", "models/vsl400_conformer_mv_s3/report/history.csv", "#dc2626", "-"),
    ]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8))
    for name, path, col, ls in runs:
        df = pd.read_csv(path)
        ep = np.arange(1, len(df) + 1)
        lw = 2.4 if "Final" in name else 1.8
        ax1.plot(ep, df["val_macro_f1"] * 100, label=f"{name} (best {df['val_macro_f1'].max()*100:.1f}%)", color=col, ls=ls, lw=lw)
        ax2.plot(ep, df["val_loss"], label=f"{name} (min {df['val_loss'].min():.3f})", color=col, ls=ls, lw=lw)
    ax1.set_title("Validation Macro F1 vs Epoch (400 Words, 3 Unseen Signers)", fontweight="bold")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Val Macro F1 (%)")
    ax1.legend(loc="lower right", fontsize=8.5, frameon=True)
    ax2.set_title("Validation Loss vs Epoch (Label Smoothing 0.1)", fontweight="bold")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Val Loss")
    ax2.legend(loc="upper right", fontsize=8.5, frameon=True)
    fig.tight_layout()
    fig.savefig(OUT / "02_training_curves.png", dpi=300)
    plt.close(fig)


def fig3_f1_dist():
    bi = pd.read_csv("models/vsl400_bilstm/report/per_class_test.csv", index_col=0)["f1-score"] * 100
    cf = pd.read_csv("models/vsl400_conformer/report/per_class_test.csv", index_col=0)["f1-score"] * 100
    mv = pd.read_csv("models/vsl400_conformer_mv_s3/report/per_class_test.csv", index_col=0)["f1-score"] * 100
    fig, ax = plt.subplots(figsize=(9.8, 4.8))
    bins = np.linspace(0, 100, 21)
    ax.hist(bi, bins=bins, alpha=0.35, color="#64748b",
            label=f"BiLSTM 2L (median {bi.median():.1f}%, >=80%: {(bi>=80).sum()}/400)")
    ax.hist(cf, bins=bins, alpha=0.45, color="#2563eb",
            label=f"Front Conformer (median {cf.median():.1f}%, >=80%: {(cf>=80).sum()}/400)")
    ax.hist(mv, bins=bins, alpha=0.65, color="#059669",
            label=f"MV Conformer s3 (median {mv.median():.1f}%, >=80%: {(mv>=80).sum()}/400, 100%: {(mv>=99.95).sum()})")
    ax.axvline(bi.median(), color="#475569", ls="--", lw=1.4)
    ax.axvline(cf.median(), color="#1d4ed8", ls="--", lw=1.4)
    ax.axvline(mv.median(), color="#047857", ls="-", lw=1.8)
    ax.set_xlabel("Per-Word F1 Score (%)")
    ax.set_ylabel("Number of Words (out of 400)")
    ax.set_title("Per-Word F1 Distribution Across All 400 VSL400 Words (5 Unseen Signers)", fontweight="bold")
    ax.legend(loc="upper left", fontsize=8.5, frameon=True)
    fig.tight_layout()
    fig.savefig(OUT / "03_per_word_f1_dist.png", dpi=300)
    plt.close(fig)


def fig4_confusions():
    df = pd.read_csv("models/vsl400_conformer_mv_s3/report/confusions.csv").head(15).iloc[::-1]
    labels = [f"{r.true_word}  ->  {r.predicted_word}" for r in df.itertuples()]
    fig, ax = plt.subplots(figsize=(9.8, 5.5))
    bars = ax.barh(labels, df["videos"], color="#dc2626", alpha=0.85)
    for bar, share in zip(bars, df["share_of_true"]):
        ax.annotate(f"{int(bar.get_width())} ({share*100:.0f}%)", (bar.get_width(), bar.get_y() + bar.get_height() / 2),
                    xytext=(4, 0), textcoords="offset points", va="center", fontsize=8.5)
    ax.set_xlabel("Misclassified Test Clips (out of 5,255 total)")
    ax.set_xlim(0, df["videos"].max() + 2.2)
    ax.set_title("Top 15 Confused Word Pairs — Multi-View Conformer s3 (True -> Predicted)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "04_top_confusions.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    import sys
    if "--only-fig1" in sys.argv:
        fig1_progression()
        p = OUT / "01_model_progression.png"
        print(f"Wrote {p} ({p.stat().st_size // 1024} KB)")
    else:
        fig1_progression()
        fig2_curves()
        fig3_f1_dist()
        fig4_confusions()
        for p in sorted(OUT.glob("*.png")):
            print(f"Wrote {p} ({p.stat().st_size // 1024} KB)")
