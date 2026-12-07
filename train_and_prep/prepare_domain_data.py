#!/usr/bin/env python3
"""
Fast domain-data preparation (resumable, multi-worker CPU inside sandbox or GPU outside):
  1) Extracts & caches all 239 QIPEDC overlapping clips (1:1 center-crop + 16:9 full) into
     reports/qipedc_cross_dataset/qipedc_feats.npz so future QIPEDC evaluations take ~2 seconds!
  2) Extracts all 814 unambiguous overlapping online_sourced/train real-world clips (27 words)
     into vsl400_gpu_front/online_sourced_train.npz (1:1 center-crop, matching VSL400 aspect).
"""
from __future__ import annotations

import concurrent.futures
import json
import multiprocessing
import os
import re
import sys
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("GLOG_minloglevel", "3")
os.environ.setdefault("OMP_NUM_THREADS", "1")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cv2
cv2.setNumThreads(1)
import numpy as np
import pandas as pd

import vsl_features as vf

LABELS_PATH = ROOT / "models/vsl400_conformer/labels.json"
QIPEDC_BASE = ROOT / "datasets/data/vsl-vietnamese-sign-languages/versions/5/Dataset"
ONLINE_TRAIN = ROOT / "datasets/data/vsl_v2/raw/raw/online_sourced/train"
QIPEDC_OUT = ROOT / "reports/qipedc_cross_dataset/qipedc_feats.npz"
ONLINE_OUT = ROOT / "vsl400_gpu_front/online_sourced_train.npz"


def norm_label(s: str) -> str:
    return re.sub(r"\s*\([^)]*\)", "", str(s)).strip().lower()


def center_crop_square(frame: np.ndarray) -> np.ndarray:
    h, w = frame.shape[:2]
    side = min(h, w)
    x0 = (w - side) // 2
    y0 = (h - side) // 2
    return frame[y0 : y0 + side, x0 : x0 + side]


def sample_clip(path: Path, max_frames: int = 64, square_crop: bool = True, max_side: int = 480):
    cap = cv2.VideoCapture(str(path))
    frames = []
    ok, f = cap.read()
    while ok:
        if float(cv2.cvtColor(f[::4, ::4], cv2.COLOR_BGR2GRAY).std()) >= vf.BLANK_STD:
            frames.append(f)
        ok, f = cap.read()
    cap.release()
    n = len(frames)
    if n < 6:
        return None
    idx = np.linspace(0, n - 1, min(n, max_frames)).round().astype(int)
    out = []
    for i in idx:
        fr = center_crop_square(frames[int(i)]) if square_crop else frames[int(i)]
        h, w = fr.shape[:2]
        if max(h, w) > max_side:
            s = max_side / max(h, w)
            fr = cv2.resize(fr, (int(round(w * s)), int(round(h * s))), interpolation=cv2.INTER_AREA)
        out.append(fr)
    return out


_EXT = None


def _init_worker(use_gpu: bool):
    global _EXT
    cv2.setNumThreads(1)
    devnull = os.open(os.devnull, os.O_WRONLY)
    os.dup2(devnull, 2)
    os.close(devnull)
    if use_gpu:
        try:
            _EXT = vf.GpuTasksExtractor(conf=0.5, tracking=False, crop_hands=True, raise_level=1.45)
            return
        except Exception:
            pass
    _EXT = vf.GpuTasksExtractor(
        conf=0.5, tracking=False, crop_hands=True, raise_level=1.45,
        pose_delegate="CPU", face_delegate="CPU", hand_delegate="CPU",
    )


def _extract_qipedc_job(args):
    idx, path_str = args
    frames = sample_clip(Path(path_str), max_frames=64, square_crop=True, max_side=480)
    if not frames:
        return idx, None, None
    feats = np.zeros((len(frames), vf.FEAT), np.float32)
    raised = np.zeros((len(frames),), np.bool_)
    for t, fr in enumerate(frames):
        rgb = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
        vec, _ = _EXT(rgb)
        feats[t] = vec
        raised[t] = bool(_EXT.last.get("any_raised", False))
    return idx, feats, raised


def _extract_online_job(args):
    idx, path_str, label_idx = args
    frames = sample_clip(Path(path_str), max_frames=vf.SEQ_LEN, square_crop=True, max_side=480)
    if not frames or len(frames) < 8:
        return idx, None, label_idx, 0.0
    # Sample exactly SEQ_LEN = 64 frames matching VSL400 dataset.npz format
    sample_idx = vf.sample_indices(len(frames), vf.SEQ_LEN)
    done = {}
    seq = np.zeros((vf.SEQ_LEN, vf.FEAT), np.float32)
    hits = 0
    for t, k in enumerate(sample_idx):
        k = int(k)
        if k not in done:
            rgb = cv2.cvtColor(frames[k], cv2.COLOR_BGR2RGB)
            done[k] = _EXT(rgb)
        vec, seen = done[k]
        seq[t] = vec
        hits += int(seen)
    return idx, seq, label_idx, hits / vf.SEQ_LEN


def main():
    t0 = time.time()
    labels = json.loads(LABELS_PATH.read_text(encoding="utf-8"))
    norm_to_vsl = {}
    for idx, w in enumerate(labels):
        if w == "no_sign":
            continue
        norm_to_vsl.setdefault(norm_label(w), []).append((idx, w))

    use_gpu = os.environ.get("VSL_PREP_GPU", "0") == "1"
    n_workers = 2 if use_gpu else 3
    mp_ctx = multiprocessing.get_context("spawn")
    print(f"Backend: {'NVIDIA GPU' if use_gpu else 'CPU'} | workers={n_workers}", flush=True)

    # 1) Cache QIPEDC 1:1 crop features
    if not QIPEDC_OUT.exists():
        df = pd.read_csv(QIPEDC_BASE / "Labels/label.csv")
        df["nlabel"] = df["LABEL"].map(norm_label)
        df["vpath"] = df["VIDEO"].map(lambda v: QIPEDC_BASE / "Videos" / str(v))
        hit = df[df["nlabel"].isin(norm_to_vsl) & df["vpath"].map(lambda p: p.exists())].reset_index(drop=True)
        jobs = [(i, str(r["vpath"])) for i, r in hit.iterrows()]
        print(f"Extracting {len(jobs)} QIPEDC clips (1:1 center-crop)...", flush=True)
        feats_list, raised_list, meta_rows = [], [], []
        done = 0
        with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers, mp_context=mp_ctx, initializer=_init_worker, initargs=(use_gpu,)) as pool:
            for i, f, r in pool.map(_extract_qipedc_job, jobs):
                done += 1
                if f is not None:
                    row = hit.iloc[i]
                    feats_list.append(f)
                    raised_list.append(r)
                    meta_rows.append({
                        "video": str(row["VIDEO"]),
                        "qipedc_label": str(row["LABEL"]),
                        "nlabel": str(row["nlabel"]),
                    })
                if done % 40 == 0 or done == len(jobs):
                    print(f"  QIPEDC [{done}/{len(jobs)}] {time.time()-t0:.1f}s", flush=True)
        QIPEDC_OUT.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            QIPEDC_OUT,
            feats=np.array(feats_list, dtype=object),
            raised=np.array(raised_list, dtype=object),
            meta=json.dumps(meta_rows, ensure_ascii=False),
        )
        print(f"Saved {QIPEDC_OUT} ({len(feats_list)} clips)", flush=True)
    else:
        print(f"Already cached: {QIPEDC_OUT}", flush=True)

    # 2) Extract unambiguous online_sourced/train clips
    if not ONLINE_OUT.exists():
        jobs = []
        vids = []
        for d in sorted(ONLINE_TRAIN.iterdir()):
            if not d.is_dir():
                continue
            matches = norm_to_vsl.get(norm_label(d.name), [])
            if len(matches) != 1:
                continue  # skip ambiguous homonyms like "Đẹp" -> Đẹp (người)/(vật)
            lbl_idx, lbl_name = matches[0]
            for mp4 in sorted(d.glob("*.mp4")):
                jobs.append((len(jobs), str(mp4), lbl_idx))
                vids.append(f"online__{lbl_name}__{mp4.stem}")
        print(f"Extracting {len(jobs)} online_sourced/train clips...", flush=True)
        X_list, y_list, vid_list = [], [], []
        done = 0
        t1 = time.time()
        with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers, mp_context=mp_ctx, initializer=_init_worker, initargs=(use_gpu,)) as pool:
            for idx, seq, lbl_idx, hit_rate in pool.map(_extract_online_job, jobs):
                done += 1
                if seq is not None and hit_rate >= 0.30:
                    X_list.append(seq)
                    y_list.append(lbl_idx)
                    vid_list.append(vids[idx])
                if done % 80 == 0 or done == len(jobs):
                    print(f"  online_sourced [{done}/{len(jobs)}] kept={len(X_list)} {time.time()-t1:.1f}s", flush=True)
        np.savez_compressed(
            ONLINE_OUT,
            X=np.array(X_list, dtype=np.float32),
            y=np.array(y_list, dtype=np.int32),
            vid=np.array(vid_list, dtype=str),
        )
        print(f"Saved {ONLINE_OUT} ({len(X_list)} valid clips)", flush=True)
    else:
        print(f"Already cached: {ONLINE_OUT}", flush=True)

    print(f"ALL DONE in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
