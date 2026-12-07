#!/usr/bin/env python3
"""
translate_video.py -- offline VSL video-to-text translator (single-sign clips and multi-sign videos).

    # Single-sign clip (whole clip resampled to 64 frames + TTA):
    VSL_FEATURES=v2 python translate_video.py --source clip.mp4 --mode clip \
        --word-model vsl400_conformer/vsl_model_fp32.tflite --labels vsl400_conformer/labels.json

    # Multi-sign continuous video (auto-segments raised-hand signs -> SRT + annotated MP4 + JSON):
    VSL_FEATURES=v2 python translate_video.py --source signing.mp4 --mode auto \
        --word-model vsl400_bilstm/vsl_model_fp32.tflite vsl400_conformer/vsl_model_fp32.tflite \
        --labels vsl400_bilstm/labels.json --save out.mp4 --srt out.srt --json out.json

Features:
  - Multi-model ensemble: pass 2+ TFLite models to --word-model; their softmax probabilities are averaged.
  - Test-Time Augmentation (--tta 5): averages predictions over slight temporal crops (full clip, trim start,
    trim end, trim both, centre focus) for higher accuracy on offline videos.
  - Auto sign segmentation (--mode auto/multi): detects active signing segments where hands are raised into
    signing space (any_raised), bridges brief drops, drops too-short blips, and classifies each segment cleanly
    at its true boundaries (avoiding the sliding-window cut-off of live streaming).
  - Exports Vietnamese burned-in subtitles (.mp4), .srt subtitle file, and .json transcript with top-5 guesses.
"""
import argparse
import glob
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from tqdm.auto import tqdm

import vsl_features as vf
import gloss_to_vi as g2v

HAND_EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11),
              (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]
FONT_PATTERNS = ["/usr/share/fonts/**/DejaVuSans.ttf", "/usr/share/fonts/**/NotoSans-Regular.ttf",
                 "/usr/share/fonts/**/LiberationSans-Regular.ttf"]
_font_cache, _font_path = {}, None


def load_font(size):
    global _font_path
    if _font_path is None:
        for pat in FONT_PATTERNS:
            found = glob.glob(pat, recursive=True)
            if found:
                _font_path = found[0]
                break
        if _font_path is None:
            sys.exit("No Vietnamese-capable TrueType font found. Install ttf-dejavu.")
    if size not in _font_cache:
        _font_cache[size] = ImageFont.truetype(_font_path, size)
    return _font_cache[size]


def load_interpreter(tflite_path):
    try:
        from ai_edge_litert.interpreter import Interpreter
    except ImportError:
        try:
            from tflite_runtime.interpreter import Interpreter
        except ImportError:
            import tensorflow as tf
            Interpreter = tf.lite.Interpreter
    it = Interpreter(model_path=str(tflite_path), num_threads=min(4, os.cpu_count() or 1))
    it.allocate_tensors()
    return it


class EnsembleModel:
    """Loads 1 or more TFLite models sharing the same labels and averages their softmax probabilities."""

    def __init__(self, model_paths, labels_path):
        self.labels = json.loads(Path(labels_path).read_text(encoding="utf-8"))
        self.models = []
        self.fill_gaps = 0
        thrs = []
        for mp_path in model_paths:
            it = load_interpreter(mp_path)
            inp = it.get_input_details()[0]
            out = it.get_output_details()[0]
            shape = tuple(inp["shape"][1:])
            if shape != (vf.SEQ_LEN, vf.FEAT):
                sys.exit(f"Model {mp_path} input {shape} != vsl_features {(vf.SEQ_LEN, vf.FEAT)}")
            cfg_p = Path(mp_path).with_name("inference_config.json")
            cfg = json.loads(cfg_p.read_text(encoding="utf-8")) if cfg_p.exists() else {}
            fg = int(cfg.get("fill_gaps", 0))
            self.fill_gaps = max(self.fill_gaps, fg)
            if cfg.get("conf_threshold"):
                thrs.append(float(cfg["conf_threshold"]))
            self.models.append((it, inp, out, fg))
        self.conf_threshold = float(np.mean(thrs)) if thrs else 0.3
        self.ns = self.labels.index("no_sign") if "no_sign" in self.labels else None

    def probs(self, seq):
        ps = []
        for it, inp, out, fg in self.models:
            s = vf.fill_hand_gaps(seq, fg)
            it.set_tensor(inp["index"], s[None].astype(np.float32))
            it.invoke()
            ps.append(it.get_tensor(out["index"])[0].copy())
        return np.mean(ps, axis=0)

    def predict_segment(self, feats, start, end, tta=5):
        """feats: (T_video, FEAT). Resample [start, end] to SEQ_LEN with optional temporal TTA."""
        seg = feats[start:end + 1]
        n = len(seg)
        if n < 2:
            return None
        # Temporal TTA crops: (lo_frac, hi_frac)
        crops = [(0.0, 1.0)]
        if tta >= 3 and n >= 12:
            crops += [(0.06, 1.0), (0.0, 0.94)]
        if tta >= 5 and n >= 16:
            crops += [(0.05, 0.95), (0.10, 0.90)]
        ps = []
        for lo_f, hi_f in crops[:tta]:
            lo = int(round(lo_f * (n - 1)))
            hi = max(lo + 1, int(round(hi_f * (n - 1))))
            idx = np.linspace(lo, hi, vf.SEQ_LEN).round().astype(int)
            ps.append(self.probs(seg[idx]))
        p = np.mean(ps, axis=0)
        order = np.argsort(-p)
        top5 = [(self.labels[i], round(float(p[i]), 4)) for i in order[:5]]
        return dict(probs=p, top5=top5, top1=top5[0][0], conf=top5[0][1])


def wrist_speed(feats):
    """Per-frame combined wrist speed (in shoulder-widths/frame) for continuous sign valley splitting."""
    if len(feats) < 2:
        return np.zeros(len(feats), np.float32)
    # Wrist xy are at indices [63:65] (left) and [129:131] (right) in v2 features
    w0 = feats[:, vf.PER_HAND - 3:vf.PER_HAND - 1]
    w1 = feats[:, 2 * vf.PER_HAND - 3:2 * vf.PER_HAND - 1]
    d0 = np.linalg.norm(np.diff(w0, axis=0, prepend=w0[:1]), axis=1)
    d1 = np.linalg.norm(np.diff(w1, axis=0, prepend=w1[:1]), axis=1)
    sp = d0 + d1
    # 5-frame moving average to smooth single-frame jitter
    k = min(5, len(sp))
    return np.convolve(sp, np.ones(k, np.float32) / k, mode="same")


def segment_video(raised, fps, min_sec=0.5, gap_sec=0.4, max_sec=4.5, feats=None):
    """Find active signing segments [start_frame, end_frame] from boolean raised-hand mask.
    Bridges gaps <= gap_sec, drops segments < min_sec. If a continuous run exceeds max_sec,
    splits at local wrist-velocity valleys (brief slows/holds between signs) when feats is given."""
    n = len(raised)
    if n == 0:
        return []
    r = np.array(raised, dtype=bool).copy()
    gap = max(1, int(round(gap_sec * fps)))
    i = 0
    while i < n:
        if r[i]:
            j = i
            while j < n and r[j]:
                j += 1
            k = j
            while k < n and not r[k] and (k - j) <= gap:
                k += 1
            if k < n and r[k] and (k - j) <= gap:
                r[j:k] = True
            i = j
        else:
            i += 1
    min_f = max(6, int(round(min_sec * fps)))
    max_f = max(min_f + 1, int(round(max_sec * fps)))
    speed = wrist_speed(feats) if feats is not None else None
    segs = []
    i = 0
    while i < n:
        if r[i]:
            j = i
            while j < n and r[j]:
                j += 1
            if j - i >= min_f:
                if j - i <= max_f:
                    segs.append((i, j - 1))
                else:
                    # Walk forward, splitting at lowest wrist-speed valley inside [s + min_f, s + max_f]
                    s = i
                    while s + min_f <= j:
                        if j - s <= max_f:
                            segs.append((s, j - 1))
                            break
                        lo = s + max(min_f, int(round(1.0 * fps)))
                        hi = min(j - min_f, s + max_f)
                        if speed is not None and hi > lo:
                            cut = int(lo + np.argmin(speed[lo:hi]))
                        else:
                            cut = min(s + max_f // 2, hi)
                        segs.append((s, cut))
                        s = cut + 1
            i = j
        else:
            i += 1
    return segs


def fmt_srt_time(sec):
    h = int(sec // 3600)
    m = int((sec % 3600) // 60)
    s = int(sec % 60)
    ms = int(round((sec - int(sec)) * 1000))
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def write_srt(segments, path):
    lines = []
    for k, seg in enumerate(segments, 1):
        lines.append(str(k))
        lines.append(f"{fmt_srt_time(seg['start_sec'])} --> {fmt_srt_time(seg['end_sec'])}")
        lines.append(f"{seg['word']} ({seg['conf'] * 100:.0f}%)")
        lines.append("")
    Path(path).write_text("\n".join(lines), encoding="utf-8")


def draw_subtitle(bgr, text, subtext=""):
    """Draw a clean semi-transparent bottom subtitle bar with Vietnamese TrueType font."""
    H, W = bgr.shape[:2]
    bar_h = max(64, int(H * 0.13))
    overlay = bgr.copy()
    cv2.rectangle(overlay, (0, H - bar_h), (W, H), (15, 15, 15), -1)
    cv2.addWeighted(overlay, 0.72, bgr, 0.28, 0, bgr)
    pil = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil)
    f_main = load_font(max(20, int(bar_h * 0.44)))
    f_sub = load_font(max(14, int(bar_h * 0.24)))
    draw.text((16, H - bar_h + 6), text, font=f_main, fill=(100, 255, 120), stroke_width=2, stroke_fill=(0, 0, 0))
    if subtext:
        draw.text((16, H - int(bar_h * 0.36)), subtext, font=f_sub, fill=(220, 220, 220), stroke_width=1, stroke_fill=(0, 0, 0))
    bgr[:] = cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)


def draw_skeleton_frame(bgr, info):
    H, W = bgr.shape[:2]
    pose = info.get("pose")
    if pose:
        for a, b in (("sh_l", "sh_r"), ("sh_l", "el_l"), ("el_l", "wr_l"), ("sh_r", "el_r"), ("el_r", "wr_r")):
            pa, pb = pose[a], pose[b]
            if pa[2] > 0.3 and pb[2] > 0.3:
                cv2.line(bgr, (int(pa[0] * W), int(pa[1] * H)), (int(pb[0] * W), int(pb[1] * H)), (0, 220, 255), 2)
    for key, pts in (info.get("hands") or {}).items():
        if pts is None:
            continue
        col = (0, 255, 0) if info["source"].get(key) == "holistic" else (0, 165, 255)
        p = (pts * [W, H]).astype(int)
        for a, b in HAND_EDGES:
            cv2.line(bgr, tuple(p[a]), tuple(p[b]), col, 2)
        for q in p:
            cv2.circle(bgr, tuple(q), 2, (255, 255, 255), -1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True, help="input video file (.mp4/.avi/.mov)")
    ap.add_argument("--word-model", nargs="+", required=True, help="one or more .tflite models (ensembled if >1)")
    ap.add_argument("--labels", required=True, help="labels.json matching the model(s)")
    ap.add_argument("--mode", choices=["auto", "clip", "multi"], default="auto",
                    help="clip: classify whole video as 1 sign; multi: segment by raised hands; auto: clip if <=4.5s else multi")
    ap.add_argument("--tta", type=int, default=5, help="temporal test-time augmentation crops (1, 3, or 5)")
    ap.add_argument("--conf", type=float, default=None, help="min confidence to accept a segment (default: from config or 0.3)")
    ap.add_argument("--min-sec", type=float, default=0.5, help="min duration (s) of a detected sign segment")
    ap.add_argument("--gap-sec", type=float, default=0.4, help="max pause (s) bridged inside one sign")
    ap.add_argument("--max-sec", type=float, default=4.5, help="max duration (s) before splitting continuous signing")
    ap.add_argument("--preset", default="v3", help="v2 extractor preset (default: v3)")
    ap.add_argument("--llm", default="qwen2.5:3b",
                    help="Ollama model for Gloss->Sentence translation (default: qwen2.5:3b; 'offline' for rule-based)")
    ap.add_argument("--lang", choices=["vi", "en"], default="vi",
                    help="Output translation language: vi (Vietnamese) or en (English)")
    ap.add_argument("--tracking", action="store_true", help="use Holistic tracking mode across frames")
    ap.add_argument("--save", default=None, help="write annotated output video (.mp4)")
    ap.add_argument("--srt", default=None, help="write .srt subtitle file")
    ap.add_argument("--json", default=None, help="write .json transcript with timestamps and top-5 guesses")
    a = ap.parse_args()

    if not vf.IS_V2:
        sys.exit("Set VSL_FEATURES=v2 before running translate_video.py")

    model = EnsembleModel(a.word_model, a.labels)
    conf_thr = a.conf if a.conf is not None else model.conf_threshold
    ext = vf.make_extractor(0.5, tracking=a.tracking, preset=a.preset)

    cap = cv2.VideoCapture(a.source)
    if not cap.isOpened():
        sys.exit(f"Could not open video: {a.source}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_raw = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Video: {a.source} ({W}x{H}, {fps:.1f} fps, {total_raw} frames, {total_raw / fps:.1f}s)")
    print(f"Models: {len(model.models)} | TTA: {a.tta} | threshold: {conf_thr:.2f}")

    feats, raised, infos = [], [], []
    pbar = tqdm(total=total_raw or None, desc="extracting")
    ok, f = cap.read()
    while ok:
        full = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
        vec, seen = ext(vf.to_rgb_small(f), full_rgb=full)
        last = getattr(ext, "last", {}) or {}
        feats.append(vec)
        raised.append(bool(last.get("any_raised", seen)))
        if a.save:
            infos.append(last)
        pbar.update(1)
        ok, f = cap.read()
    pbar.close()
    cap.release()

    if len(feats) < 6:
        sys.exit("Video too short to translate.")
    feats = np.stack(feats)
    dur = len(feats) / fps
    mode = ("clip" if dur <= a.max_sec else "multi") if a.mode == "auto" else a.mode
    raw_segs = [(0, len(feats) - 1)] if mode == "clip" else segment_video(
        raised, fps, a.min_sec, a.gap_sec, a.max_sec, feats=feats
    )
    print(f"Mode: {mode} | segments found: {len(raw_segs)}")

    results = []
    for s, e in raw_segs:
        hand_share = float(vf.hand_present_share(feats[s:e + 1][None])[0])
        if hand_share < 0.2:
            results.append(dict(
                start_frame=int(s), end_frame=int(e),
                start_sec=round(s / fps, 2), end_sec=round(e / fps, 2),
                word="(no_sign)", accepted=False, conf=0.0, top5=[],
            ))
            continue
        pred = model.predict_segment(feats, s, e, tta=a.tta)
        if pred is None:
            continue
        is_word = pred["top1"] != "no_sign" and (mode == "clip" or pred["conf"] >= conf_thr)
        entry = dict(
            start_frame=int(s), end_frame=int(e),
            start_sec=round(s / fps, 2), end_sec=round(e / fps, 2),
            word=pred["top1"] if is_word else "(no_sign)",
            accepted=bool(is_word),
            conf=pred["conf"],
            top5=pred["top5"],
        )
        results.append(entry)

    # Deduplicate adjacent identical accepted words (keep the higher-confidence one or merge span)
    accepted = []
    for r in results:
        if not r["accepted"]:
            continue
        if accepted and accepted[-1]["word"] == r["word"]:
            accepted[-1]["end_frame"] = r["end_frame"]
            accepted[-1]["end_sec"] = r["end_sec"]
            if r["conf"] > accepted[-1]["conf"]:
                accepted[-1]["conf"] = r["conf"]
                accepted[-1]["top5"] = r["top5"]
        else:
            accepted.append(dict(r))

    gloss_seq = [r["word"] for r in accepted]
    vi_res = g2v.translate_sequence(accepted, model=a.llm, lang=a.lang) if accepted else {"sentence": "", "backend": "none", "latency_ms": 0.0, "lang": a.lang}
    print("\n=== TRANSLATION ===")
    for r in results:
        tag = "OK" if r["accepted"] else "SKIP"
        alts = ", ".join(f"{w} {p * 100:.0f}%" for w, p in r["top5"][:3])
        print(f"  [{r['start_sec']:5.2f}s - {r['end_sec']:5.2f}s] ({tag}) {r['word']:16s} {r['conf'] * 100:5.1f}%  | top3: {alts}")
    print("\nGloss sequence:     ", " | ".join(gloss_seq) if gloss_seq else "(no sign detected)")
    if vi_res["sentence"]:
        print(f"Vietnamese ({vi_res['backend']}): {vi_res['sentence']}")

    if a.srt:
        write_srt(accepted, a.srt)
        print(f"Wrote SRT: {a.srt}")
    if a.json:
        out_obj = dict(source=a.source, fps=fps, duration_sec=round(dur, 2), mode=mode,
                       models=a.word_model, tta=a.tta, threshold=conf_thr,
                       gloss_sequence=gloss_seq,
                       vietnamese_sentence=vi_res["sentence"],
                       llm_backend=vi_res["backend"],
                       llm_latency_ms=vi_res["latency_ms"],
                       segments=results)
        Path(a.json).write_text(json.dumps(out_obj, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Wrote JSON: {a.json}")
    if a.save:
        cap = cv2.VideoCapture(a.source)
        writer = cv2.VideoWriter(a.save, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
        sent_banner = vi_res.get("sentence") or ""
        i = 0
        ok, f = cap.read()
        while ok and i < len(infos):
            draw_skeleton_frame(f, infos[i])
            active = [r for r in accepted if r["start_frame"] <= i <= r["end_frame"]]
            if active:
                r = active[-1]
                alts = "  |  ".join(f"{w} {p * 100:.0f}%" for w, p in r["top5"][1:4] if w != "no_sign")
                sub = sent_banner if sent_banner else (f"alt: {alts}" if alts else "")
                draw_subtitle(f, f"{r['word']}  ({r['conf'] * 100:.0f}%)", sub)
            elif sent_banner:
                draw_subtitle(f, sent_banner, " | ".join(gloss_seq))
            writer.write(f)
            i += 1
            ok, f = cap.read()
        cap.release()
        writer.release()
        print(f"Wrote video: {a.save}")


if __name__ == "__main__":
    main()
