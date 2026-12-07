#!/usr/bin/env python3
"""
benchmark_gloss_llm.py -- benchmark local Ollama LLMs on VSL400 Gloss-to-Vietnamese sentence translation.

    source .venv-train/bin/activate && python benchmark_gloss_llm.py

Tests:
  - 10 clean VSL400 gloss sequences (grammar, fluency, concept preservation, tag cleanup)
  - 10 noisy Top-3 candidate sequences using real VSL400 Conformer confusions (context disambiguation)

Outputs:
  reports/llm_gloss_benchmark.json             full per-case outputs and summary metrics
  reports/figures/05_llm_gloss_benchmark.png   300-DPI comparison chart for thesis
"""
import argparse
import json
import os
import re
import time
import urllib.request
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_vsl")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OLLAMA_URL = "http://127.0.0.1:11434/api/chat"

SYSTEM_PROMPT = (
    "Bạn là bộ dịch Ngôn ngữ Ký hiệu Việt Nam (VSL) sang tiếng Việt tự nhiên.\n"
    "Quy tắc bắt buộc:\n"
    "1. Chỉ trả về DUY NHẤT 1 câu tiếng Việt tự nhiên, hoàn chỉnh, có dấu câu.\n"
    "2. KHÔNG giải thích, KHÔNG ghi chú, KHÔNG dùng dấu ngoặc đơn như (vật)/(người).\n"
    "3. Nếu một vị trí có nhiều từ ứng viên dạng [A | B], hãy chọn ĐÚNG 1 từ hợp ngữ cảnh nhất.\n"
    "4. Giữ đầy đủ ý nghĩa của các ký hiệu, chỉ thêm từ nối tối thiểu (và, ở, trên, vào, bị, nên...) cho tự nhiên."
)

# 10 clean VSL400 gloss sequences (every word is in models/vsl400_conformer/labels.json)
CLEAN_CASES = [
    {"glosses": ["Buổi sáng", "Em", "Thức dậy", "Sớm", "Đi", "Trường học"],
     "must": ["sáng", "em", "dậy", "sớm", "trường"]},
    {"glosses": ["Chủ nhật", "Bố", "Mẹ", "Đi", "Siêu thị", "Mua bán"],
     "must": ["chủ nhật", "bố", "mẹ", "siêu thị"]},
    {"glosses": ["Bây giờ", "Thời tiết", "Mùa hè", "Nóng", "Nắng"],
     "must": ["thời tiết", "mùa hè", "nóng", "nắng"]},
    {"glosses": ["Em", "Thích", "Ăn", "Phở", "Uống", "Cà phê"],
     "must": ["em", "thích", "phở", "cà phê"]},
    {"glosses": ["Anh", "Không nên", "Uống", "Bia", "Rượu"],
     "must": ["anh", "không nên", "uống", "bia", "rượu"]},
    {"glosses": ["Mẹ", "Nấu", "Bánh chưng", "Tết Âm lịch"],
     "must": ["mẹ", "nấu", "bánh chưng", "tết"]},
    {"glosses": ["Bác sĩ", "Khám bệnh", "Bệnh viện"],
     "must": ["bác sĩ", "khám bệnh", "bệnh viện"]},
    {"glosses": ["Cái áo", "Màu trắng", "Đẹp (vật)", "Rẻ"],
     "must": ["áo", "trắng", "đẹp", "rẻ"]},
    {"glosses": ["Sinh viên", "Chăm chỉ", "Làm bài tập", "Laptop"],
     "must": ["sinh viên", "chăm chỉ", "bài tập", "laptop"]},
    {"glosses": ["Buổi tối", "Chị", "Rửa chén", "Giặt đồ", "Mệt"],
     "must": ["tối", "chị", "rửa chén", "giặt đồ", "mệt"]},
]

# 10 noisy Top-3 disambiguation cases (Top-1 is a wrong look-alike, right word is candidate #2)
NOISY_CASES = [
    {"slots": [["Em"], ["Khóc", "Ăn"], ["Phở"]], "want": "ăn", "avoid": "khóc"},
    {"slots": [["Cái áo"], ["Con heo", "Dơ"], ["Giặt đồ"]], "want": "dơ", "avoid": "con heo"},
    {"slots": [["Em"], ["Rửa tay"], ["Thú vị", "Sạch sẽ"]], "want": "sạch", "avoid": "thú vị"},
    {"slots": [["Bác sĩ"], ["Không nên", "Nên"], ["Giúp đỡ"], ["Ốm"]], "want": "nên", "avoid": "không nên"},
    {"slots": [["Anh"], ["Nên", "Không nên"], ["Lười biếng"]], "want": "không nên", "avoid": None},
    {"slots": [["Mùa hè"], ["Thời tiết"], ["Mùa đông", "Nắng"], ["Nóng"]], "want": "nắng", "avoid": "mùa đông"},
    {"slots": [["Máy bay"], ["Đi"], ["Chậm chạp", "Nhanh"]], "want": "nhanh", "avoid": "chậm"},
    {"slots": [["Mẹ"], ["Mua bán"], ["Quả địa cầu", "Quả xoài"], ["Ngọt"]], "want": "xoài", "avoid": "địa cầu"},
    {"slots": [["Chị"], ["Uống"], ["Rửa chén", "Trà"], ["Quán cà phê"]], "want": "trà", "avoid": "rửa chén"},
    {"slots": [["Em"], ["Đọc"], ["Cái chảo", "Sách"], ["Nhà sách"]], "want": "sách", "avoid": "chảo"},
]


def format_prompt_clean(glosses):
    return "Chuỗi ký hiệu: " + " | ".join(glosses)


def format_prompt_noisy(slots):
    parts = []
    for s in slots:
        parts.append(s[0] if len(s) == 1 else "[" + " / ".join(s) + "]")
    return "Chuỗi ký hiệu (chọn 1 từ trong [...] hợp ngữ cảnh): " + " | ".join(parts)


FEW_SHOT = [
    ("Chuỗi ký hiệu: Hôm nay | Bố | Đi | Công ty | Làm việc",
     "Hôm nay bố đi làm việc ở công ty."),
    ("Chuỗi ký hiệu (chọn 1 từ trong [...] hợp ngữ cảnh): Em | [Cái ghế / Uống] | Sữa | Buổi sáng",
     "Buổi sáng em uống sữa."),
    ("Chuỗi ký hiệu (chọn 1 từ trong [...] hợp ngữ cảnh): Con mèo | [Ngủ / Xe tải] | Giường",
     "Con mèo ngủ trên giường."),
]


def call_ollama(model: str, user_msg: str, few_shot: bool = True):
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
    if few_shot:
        for u, a in FEW_SHOT:
            msgs.append({"role": "user", "content": u})
            msgs.append({"role": "assistant", "content": a})
    msgs.append({"role": "user", "content": user_msg})
    payload = json.dumps({
        "model": model,
        "messages": msgs,
        "stream": False,
        "options": {"temperature": 0.1, "num_predict": 80},
    }).encode("utf-8")
    req = urllib.request.Request(OLLAMA_URL, data=payload, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    dt_ms = (time.perf_counter() - t0) * 1000.0
    text = (data.get("message", {}).get("content") or "").strip()
    eval_n = data.get("eval_count") or 0
    eval_dur = (data.get("eval_duration") or 1) / 1e9
    tps = eval_n / max(eval_dur, 1e-6)
    return text, dt_ms, tps


def is_clean_output(text: str) -> bool:
    if not text or "\n" in text:
        return False
    if "(" in text or ")" in text or "[" in text or "]" in text or "**" in text:
        return False
    if len(text.split()) > 26:
        return False
    return True


def make_chart(summary: dict, out_path: Path):
    models = list(summary.keys())
    clean_rec = [summary[m]["clean_concept_recall"] * 100 for m in models]
    disamb = [summary[m]["noisy_disamb_acc"] * 100 for m in models]
    clean_fmt = [summary[m]["clean_format_rate"] * 100 for m in models]
    lat_ms = [summary[m]["median_latency_ms"] for m in models]

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.alpha": 0.25,
    })
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6), gridspec_kw={"width_ratios": [1.45, 1.0]})

    x = np.arange(len(models))
    w = 0.25
    b1 = ax1.bar(x - w, clean_rec, w, label="Concept Recall (%)", color="#1f3a5f")
    b2 = ax1.bar(x, disamb, w, label="Top-3 Disambiguation (%)", color="#059669")
    b3 = ax1.bar(x + w, clean_fmt, w, label="Clean Output Format (%)", color="#d97706")
    for bars in (b1, b2, b3):
        for b in bars:
            h = b.get_height()
            ax1.annotate(f"{h:.0f}%", (b.get_x() + b.get_width() / 2, h),
                         xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels(models, fontsize=9.5)
    ax1.set_ylim(0, 112)
    ax1.set_ylabel("Score (%)")
    ax1.set_title("Gloss-to-Vietnamese Quality — 3-Shot Prompt (20 VSL400 Cases)", fontweight="bold")
    ax1.legend(loc="lower right", frameon=True, fontsize=8.5)

    bars2 = ax2.bar(models, lat_ms, width=0.45, color="#475569")
    for b in bars2:
        h = b.get_height()
        ax2.annotate(f"{h:.0f} ms", (b.get_x() + b.get_width() / 2, h),
                     xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=9)
    ax2.set_ylabel("Median Latency (ms / sentence)")
    ax2.set_ylim(0, max(lat_ms) * 1.25)
    ax2.set_title("Inference Speed on RTX 3070 (Warm)", fontweight="bold")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["qwen2.5:1.5b", "qwen2.5:3b", "gemma3:4b"])
    a = ap.parse_args()

    all_results = {}
    summary = {}
    for m in a.models:
        print(f"\n=== Benchmarking {m} ===")
        # 1 warm-up call so model is loaded into VRAM
        call_ollama(m, format_prompt_clean(["Em", "Đi", "Trường học"]))

        clean_out, noisy_out = [], []
        lats, tpss = [], []
        rec_scores, fmt_ok = [], 0
        for c in CLEAN_CASES:
            txt, ms, tps = call_ollama(m, format_prompt_clean(c["glosses"]))
            low = txt.lower()
            hit = sum(1 for k in c["must"] if k in low) / len(c["must"])
            ok_f = is_clean_output(txt)
            rec_scores.append(hit)
            fmt_ok += int(ok_f)
            lats.append(ms)
            tpss.append(tps)
            clean_out.append({"glosses": c["glosses"], "output": txt, "recall": round(hit, 3), "clean_fmt": ok_f, "ms": round(ms, 1)})
            print(f"  [CLEAN {hit*100:3.0f}% | {ms:4.0f}ms] {txt}")

        disamb_hits = 0
        for c in NOISY_CASES:
            txt, ms, tps = call_ollama(m, format_prompt_noisy(c["slots"]))
            low = txt.lower()
            has_want = c["want"] in low
            has_avoid = (c["avoid"] in low) if c["avoid"] else False
            ok = has_want and not has_avoid
            ok_f = is_clean_output(txt)
            disamb_hits += int(ok)
            fmt_ok += int(ok_f)
            lats.append(ms)
            tpss.append(tps)
            noisy_out.append({"slots": c["slots"], "want": c["want"], "avoid": c["avoid"],
                              "output": txt, "correct": ok, "clean_fmt": ok_f, "ms": round(ms, 1)})
            print(f"  [NOISY {'OK  ' if ok else 'FAIL'} | {ms:4.0f}ms] {txt}")

        summary[m] = {
            "clean_concept_recall": round(float(np.mean(rec_scores)), 4),
            "noisy_disamb_acc": round(disamb_hits / len(NOISY_CASES), 4),
            "clean_format_rate": round(fmt_ok / (len(CLEAN_CASES) + len(NOISY_CASES)), 4),
            "median_latency_ms": round(float(np.median(lats)), 1),
            "median_tps": round(float(np.median(tpss)), 1),
        }
        all_results[m] = {"summary": summary[m], "clean": clean_out, "noisy": noisy_out}

    Path("reports").mkdir(exist_ok=True)
    Path("reports/llm_gloss_benchmark.json").write_text(
        json.dumps(all_results, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    chart_p = Path("reports/figures/05_llm_gloss_benchmark.png")
    make_chart(summary, chart_p)

    print("\n=== SUMMARY ===")
    for m, s in summary.items():
        print(f"{m:14s}  recall={s['clean_concept_recall']*100:5.1f}%  disamb={s['noisy_disamb_acc']*100:5.1f}%  "
              f"clean_fmt={s['clean_format_rate']*100:5.1f}%  lat={s['median_latency_ms']:5.0f}ms  ({s['median_tps']:.0f} tok/s)")
    print(f"Saved reports/llm_gloss_benchmark.json and {chart_p}")


if __name__ == "__main__":
    main()
