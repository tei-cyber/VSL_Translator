#!/usr/bin/env python3
"""
Instant (~2s) Zero-Shot QIPEDC Evaluation using cached reports/qipedc_cross_dataset/qipedc_feats.npz.
Usage:
  .venv-train/bin/python benchmarks/eval_qipedc_fast.py models/vsl400_conformer/vsl_model_fp16.tflite ...
"""
from __future__ import annotations

import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
from sklearn.metrics import f1_score

import vsl_features as vf
from translate_video import EnsembleModel

CACHE_PATH = ROOT / "reports/qipedc_cross_dataset/qipedc_feats.npz"
LABELS_PATH = ROOT / "models/vsl400_conformer/labels.json"


def norm_label(s: str) -> str:
    return re.sub(r"\s*\([^)]*\)", "", str(s)).strip().lower()


def classify_region(video_name: str) -> str:
    stem = Path(video_name).stem
    if stem.endswith("B"):
        return "North (*B)"
    if stem.endswith("T"):
        return "Central (*T)"
    if stem.endswith("N"):
        return "South (*N)"
    return "Standard (no B/T/N)"


def active_span(feats: np.ndarray, raised: np.ndarray) -> np.ndarray:
    idx = np.where(raised)[0]
    if len(idx) >= 10:
        lo = max(0, int(idx[0]) - 2)
        hi = min(len(feats) - 1, int(idx[-1]) + 2)
        if hi - lo + 1 >= 10:
            return feats[lo : hi + 1]
    return feats


def tta_predict(model: EnsembleModel, feats: np.ndarray, tta: int = 5) -> np.ndarray:
    n = len(feats)
    fracs = [(0.0, 1.0)]
    if tta >= 3 and n >= 12:
        fracs += [(0.06, 1.0), (0.0, 0.94)]
    if tta >= 5 and n >= 16:
        fracs += [(0.05, 0.95), (0.10, 0.90)]
    probs_sum = np.zeros(len(model.labels), dtype=np.float64)
    for lo_f, hi_f in fracs[:tta]:
        lo = max(0, min(n - 1, round(lo_f * (n - 1))))
        hi = max(lo + 1, min(n - 1, round(hi_f * (n - 1))))
        sub = feats[lo : hi + 1]
        idx = np.linspace(0, len(sub) - 1, vf.SEQ_LEN).round().astype(int)
        seq = vf.fill_hand_gaps(sub[idx], 8)
        probs_sum += model.probs(seq)
    return (probs_sum / len(fracs[:tta])).astype(np.float32)


def main():
    save_report = "--save-report" in sys.argv
    model_args = [a for a in sys.argv[1:] if a != "--save-report"]
    if not model_args:
        sys.exit("Usage: eval_qipedc_fast.py [--save-report] <model1.tflite> [model2.tflite ...]")
    t0 = time.time()
    d = np.load(CACHE_PATH, allow_pickle=True)
    feats_arr = d["feats"]
    raised_arr = d["raised"]
    meta = json.loads(str(d["meta"]))
    labels = json.loads(LABELS_PATH.read_text(encoding="utf-8"))
    norm_to_idx = defaultdict(list)
    norm_to_word = {}
    for i, w in enumerate(labels):
        if w != "no_sign":
            nw = norm_label(w)
            norm_to_idx[nw].append(i)
            norm_to_word.setdefault(nw, w)

    model = EnsembleModel(model_args, str(LABELS_PATH))
    rows = []
    for f, r, m in zip(feats_arr, raised_arr, meta):
        seq = active_span(f, r)
        probs = tta_predict(model, seq, tta=5)
        order = np.argsort(probs)[::-1]
        valid = set(norm_to_idx[m["nlabel"]])
        top1_ok = int(int(order[0]) in valid)
        top5_ok = int(any(int(k) in valid for k in order[:5]))
        top10_ok = int(any(int(k) in valid for k in order[:10]))
        rows.append((
            classify_region(m["video"]),
            norm_to_word[m["nlabel"]],
            labels[int(order[0])],
            top1_ok, top5_ok, top10_ok,
            m["video"], float(probs[int(order[0])]),
        ))

    n = len(rows)
    t1 = 100.0 * sum(r[3] for r in rows) / n
    t5 = 100.0 * sum(r[4] for r in rows) / n
    t10 = 100.0 * sum(r[5] for r in rows) / n
    yt = [r[1] for r in rows]
    yp = [r[1] if r[3] else r[2] for r in rows]
    mf1 = f1_score(yt, yp, labels=sorted(set(yt)), average="macro", zero_division=0)
    print(f"QIPEDC Fast Eval ({len(model_args)} model(s), {n} clips, {time.time()-t0:.1f}s):")
    print(f"  OVERALL : Top-1={t1:5.2f}% | Top-5={t5:5.2f}% | Top-10={t10:5.2f}% | MacroF1={mf1:.4f}")
    reg_stats = {}
    for reg in ["Standard (no B/T/N)", "South (*N)", "Central (*T)", "North (*B)"]:
        sub = [r for r in rows if r[0] == reg]
        if sub:
            rt1 = 100.0 * sum(r[3] for r in sub) / len(sub)
            rt5 = 100.0 * sum(r[4] for r in sub) / len(sub)
            reg_stats[reg] = {"clips": len(sub), "top1": round(rt1 / 100.0, 4), "top5": round(rt5 / 100.0, 4)}
            print(f"  {reg:20s} (n={len(sub):2d}): Top-1={rt1:5.1f}% | Top-5={rt5:5.1f}%")

    if save_report:
        import csv
        import os
        os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_vsl")
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from sklearn.metrics import precision_recall_fscore_support

        out_dir = ROOT / "reports/qipedc_cross_dataset"
        # Save per_clip_results.csv
        with open(out_dir / "per_clip_results.csv", "w", newline="", encoding="utf-8") as fp:
            w = csv.writer(fp)
            w.writerow(["video", "region", "true_word", "pred_word", "conf", "top1_ok", "top5_ok", "top10_ok"])
            for reg, tw, pw, ok1, ok5, ok10, vid, c in rows:
                w.writerow([vid, reg, tw, pw, round(c, 4), ok1, ok5, ok10])

        # Save per_class_test.csv (compatible with app.py Evaluation tab)
        uniq = sorted(set(yt))
        prec, rec, f1v, sup = precision_recall_fscore_support(yt, yp, labels=uniq, zero_division=0)
        with open(out_dir / "per_class_test.csv", "w", newline="", encoding="utf-8") as fp:
            w = csv.writer(fp)
            w.writerow(["word", "precision", "recall", "f1-score", "test_videos", "train_videos"])
            for uw, pr, rc, fv, sp in zip(uniq, prec, rec, f1v, sup):
                w.writerow([uw, round(float(pr), 4), round(float(rc), 4), round(float(fv), 4), int(sp), 0])

        # Also evaluate single mv_s3 for Panel A progression bar
        s3_model = EnsembleModel([model_args[-1]], str(LABELS_PATH))
        s3_ok1 = s3_ok5 = 0
        for f, r, m in zip(feats_arr, raised_arr, meta):
            p = tta_predict(s3_model, active_span(f, r), tta=5)
            o = np.argsort(p)[::-1]
            v = set(norm_to_idx[m["nlabel"]])
            s3_ok1 += int(int(o[0]) in v)
            s3_ok5 += int(any(int(k) in v for k in o[:5]))
        s3_t1, s3_t5 = 100.0 * s3_ok1 / n, 100.0 * s3_ok5 / n

        # Update summary.json preserving old ablation baselines
        sum_path = out_dir / "summary.json"
        old = json.loads(sum_path.read_text(encoding="utf-8")) if sum_path.exists() else {}
        old["model"] = "3x Multi-View Conformer Ensemble (mv_s1/s2/s3, 51.4k train, 5-window TTA)"
        old["best_mode"] = "mv_ens3_crop1_1_active"
        old["best_mode_label"] = "3x MV Ensemble (1:1 Crop + Active Span)"
        old["mv_ens3"] = {
            "clips": n, "unique_words": len(uniq),
            "top1": round(t1 / 100.0, 4), "top5": round(t5 / 100.0, 4),
            "top10": round(t10 / 100.0, 4), "macro_f1": round(float(mf1), 4),
            "by_region": reg_stats,
        }
        old["mv_single_s3"] = {"top1": round(s3_t1 / 100.0, 4), "top5": round(s3_t5 / 100.0, 4)}
        sum_path.write_text(json.dumps(old, indent=2, ensure_ascii=False), encoding="utf-8")

        # Render updated 300-DPI 07_qipedc_cross_dataset.png
        plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.grid": True, "grid.alpha": 0.25})
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.2))

        p_labels = [
            "Front Ens3\n(16:9 Full)",
            "Front Ens3\n(1:1 Active)",
            "MV Single (s3)\n(1:1 Active)",
            "3x MV Ensemble\n(1:1 Active)",
        ]
        ab = old.get("ablations", {})
        p_t1 = [
            ab.get("full16_9_clip", {}).get("top1", 0.4561) * 100,
            ab.get("crop1_1_active", {}).get("top1", 0.5272) * 100,
            s3_t1,
            t1,
        ]
        p_t5 = [
            ab.get("full16_9_clip", {}).get("top5", 0.6025) * 100,
            ab.get("crop1_1_active", {}).get("top5", 0.6736) * 100,
            s3_t5,
            t5,
        ]
        x1 = np.arange(len(p_labels))
        w = 0.35
        b1 = ax1.bar(x1 - w / 2, p_t1, w, label="Top-1 Accuracy", color="#1f3a5f")
        b2 = ax1.bar(x1 + w / 2, p_t5, w, label="Top-5 Accuracy", color="#5c85b8")
        for bars in (b1, b2):
            for idx_b, bar in enumerate(bars):
                h = bar.get_height()
                fw = "bold" if idx_b == len(p_labels) - 1 else "normal"
                ax1.annotate(f"{h:.1f}%", (bar.get_x() + bar.get_width() / 2, h),
                             xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8.8, fontweight=fw)
        ax1.set_ylim(0, 88)
        ax1.set_ylabel("Accuracy (%)")
        ax1.set_xticks(x1)
        ax1.set_xticklabels(p_labels, fontsize=9)
        ax1.set_title("QIPEDC Zero-Shot: Framing & Multi-View Progression\n(239 clips, 135 overlapping words)", fontweight="bold")
        ax1.legend(loc="upper left", frameon=True)

        regs = ["Standard (no B/T/N)", "South (*N)", "Central (*T)", "North (*B)"]
        r_labels = [f"{r}\n(n={reg_stats[r]['clips']})" for r in regs]
        r_t1 = [reg_stats[r]["top1"] * 100 for r in regs]
        r_t5 = [reg_stats[r]["top5"] * 100 for r in regs]
        x2 = np.arange(len(regs))
        rb1 = ax2.bar(x2 - w / 2, r_t1, w, label="Top-1 Accuracy", color="#1f3a5f")
        rb2 = ax2.bar(x2 + w / 2, r_t5, w, label="Top-5 Accuracy", color="#5c85b8")
        for bars in (rb1, rb2):
            for bar in bars:
                h = bar.get_height()
                ax2.annotate(f"{h:.1f}%", (bar.get_x() + bar.get_width() / 2, h),
                             xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8.8)
        ax2.set_ylim(0, 96)
        ax2.set_ylabel("Accuracy (%)")
        ax2.set_xticks(x2)
        ax2.set_xticklabels(r_labels, fontsize=9)
        ax2.set_title("Zero-Shot Accuracy by QIPEDC Regional Dialect\n(3x Multi-View Ensemble · 1:1 Center-Crop Active Span)", fontweight="bold")
        ax2.legend(loc="upper right", frameon=True)

        fig.tight_layout()
        fig_path = ROOT / "reports/figures/07_qipedc_cross_dataset.png"
        fig.savefig(fig_path, dpi=300)
        plt.close(fig)
        print(f"Saved updated QIPEDC reports + {fig_path}")


if __name__ == "__main__":
    main()
