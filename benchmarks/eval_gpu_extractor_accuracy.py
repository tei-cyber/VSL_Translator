"""
Accuracy + speed comparison on 200 unseen VSL400 test clips:
  Baseline:  vsl_features_v2.Extractor (legacy mp.solutions.holistic on CPU)
  Candidate: GpuTasksExtractor (Pose + Face + Hand MediaPipe Tasks on GPU)

Evaluated with the trained 400-word Conformer (models/vsl400_conformer).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from train_and_prep import prepare_vsl400 as P
import vsl_features as vf
import vsl_features as vf2
from vsl_main import WordModel
from vsl_features import GpuTasksExtractor


def sample_test_clips(n_clips=200, seed=42):
    vsl400_root = ROOT / "datasets" / "data" / "vsl_v2" / "raw" / "raw" / "VSL400"
    records = P.load_vsl400_records(vsl400_root, views=["front"])
    split_of = P.assign_signer_splits(records, n_val=3, n_test=5, seed=42)
    test_recs = [r for r in records if split_of[r["signer"]] == "test"]
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(test_recs), size=min(n_clips, len(test_recs)), replace=False)
    return [test_recs[i] for i in sorted(idx)]


def extract_clip(ext, path, max_side=480):
    frames = vf2.clip_frames(path)
    if not frames:
        return np.zeros((vf2.SEQ_LEN, vf2.FEAT), np.float32), 0.0
    idxs = vf2.sample_indices(len(frames), vf2.SEQ_LEN)
    seq = np.zeros((vf2.SEQ_LEN, vf2.FEAT), np.float32)
    hands = 0
    for k, fi in enumerate(idxs):
        bgr = frames[fi]
        full_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        rgb = vf2.to_rgb_small(bgr, max_side=max_side)
        vec, any_h = ext(rgb, full_rgb=full_rgb)
        seq[k] = vec
        hands += int(any_h)
    return seq, hands / vf2.SEQ_LEN


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", type=int, default=200)
    ap.add_argument("--max-side", type=int, default=480)
    ap.add_argument("--model-dir", type=Path, default=ROOT / "models" / "vsl400_conformer")
    args = ap.parse_args()

    clips = sample_test_clips(args.clips)
    print(f"Sampled {len(clips)} unseen VSL400 test clips (max_side={args.max_side})")

    wm = WordModel(args.model_dir / "vsl_model_fp32.tflite", args.model_dir / "labels.json", use_gpu=True)
    label_to_idx = {w: i for i, w in enumerate(wm.labels)}

    # 1. Baseline CPU Holistic
    ext_cpu = vf2.Extractor(conf=0.5, model_complexity=1, refine_face=False, tracking=False, crop_hands=True)
    cpu_top1 = cpu_top5 = 0
    cpu_preds = []
    cpu_hands = []
    t0 = time.perf_counter()
    for i, r in enumerate(clips):
        seq, hs = extract_clip(ext_cpu, r["path"], max_side=args.max_side)
        p = wm.probs(seq)
        top5 = np.argsort(-p)[:5]
        gt = label_to_idx[r["word"]]
        cpu_top1 += int(top5[0] == gt)
        cpu_top5 += int(gt in top5)
        cpu_preds.append(int(top5[0]))
        cpu_hands.append(hs)
        if (i + 1) % 50 == 0:
            print(f"  [CPU] {i+1}/{len(clips)} | Top-1 {100*cpu_top1/(i+1):.1f}% | Top-5 {100*cpu_top5/(i+1):.1f}%")
    cpu_dt = time.perf_counter() - t0
    ext_cpu.model.close()
    if ext_cpu.hands is not None:
        ext_cpu.hands.close()

    # 2. Candidate GPU Tasks
    ext_gpu = GpuTasksExtractor(conf=0.5, tracking=False, crop_hands=True)
    gpu_top1 = gpu_top5 = 0
    gpu_preds = []
    gpu_hands = []
    t0 = time.perf_counter()
    for i, r in enumerate(clips):
        seq, hs = extract_clip(ext_gpu, r["path"], max_side=args.max_side)
        p = wm.probs(seq)
        top5 = np.argsort(-p)[:5]
        gt = label_to_idx[r["word"]]
        gpu_top1 += int(top5[0] == gt)
        gpu_top5 += int(gt in top5)
        gpu_preds.append(int(top5[0]))
        gpu_hands.append(hs)
        if (i + 1) % 50 == 0:
            print(f"  [GPU] {i+1}/{len(clips)} | Top-1 {100*gpu_top1/(i+1):.1f}% | Top-5 {100*gpu_top5/(i+1):.1f}%")
    gpu_dt = time.perf_counter() - t0
    ext_gpu.close()

    agree = sum(a == b for a, b in zip(cpu_preds, gpu_preds))
    n = len(clips)
    n_frames = n * vf2.SEQ_LEN
    res = {
        "clips": n,
        "max_side": args.max_side,
        "cpu_holistic": {
            "top1_pct": round(100 * cpu_top1 / n, 2),
            "top5_pct": round(100 * cpu_top5 / n, 2),
            "hand_share_pct": round(100 * float(np.mean(cpu_hands)), 2),
            "total_sec": round(cpu_dt, 1),
            "fps": round(n_frames / cpu_dt, 1),
        },
        "gpu_tasks": {
            "top1_pct": round(100 * gpu_top1 / n, 2),
            "top5_pct": round(100 * gpu_top5 / n, 2),
            "hand_share_pct": round(100 * float(np.mean(gpu_hands)), 2),
            "total_sec": round(gpu_dt, 1),
            "fps": round(n_frames / gpu_dt, 1),
        },
        "top1_agreement_pct": round(100 * agree / n, 2),
        "top1_delta_pct": round(100 * (gpu_top1 - cpu_top1) / n, 2),
    }
    print("\n=== SUMMARY ===")
    print(json.dumps(res, indent=2))
    out = ROOT / "reports" / "mp_gpu_cross_accuracy.json"
    out.write_text(json.dumps(res, indent=2))
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
