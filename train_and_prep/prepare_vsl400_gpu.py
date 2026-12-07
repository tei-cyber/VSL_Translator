#!/usr/bin/env python3
"""
Isolated experiment: extract VSL400 (400 words, 26 signers, 18/3/5 split) using
GpuTasksExtractor (MediaPipe Tasks Pose + Face + Hand on RTX 3070 GPU).

Outputs strictly inside experiments/mediapipe_gpu/vsl400_gpu_front/ so main project
files and datasets remain untouched.
Resumable: per-clip atomic .npz cache.
"""
import argparse
import csv
import hashlib
import json
import multiprocessing as mp
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "1")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
os.environ.setdefault("GLOG_minloglevel", "3")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
if Path("/usr/share/glvnd/egl_vendor.d/10_nvidia.json").exists():
    os.environ.setdefault("__EGL_VENDOR_LIBRARY_FILENAMES", "/usr/share/glvnd/egl_vendor.d/10_nvidia.json")
    os.environ.setdefault("__NV_PRIME_RENDER_OFFLOAD", "1")

import cv2
cv2.setNumThreads(1)
import numpy as np
from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from train_and_prep import prepare_vsl400 as P
import vsl_features as vf2
from vsl_features import GpuTasksExtractor

EXT = None
CACHE = None
MAX_SIDE = 480


def extract_vsl400_clip(path, extractor, max_side=480):
    cap = cv2.VideoCapture(str(path))
    frames = []
    ok, f = cap.read()
    while ok:
        if float(cv2.cvtColor(f[::4, ::4], cv2.COLOR_BGR2GRAY).std()) >= vf2.BLANK_STD:
            frames.append(f)
        ok, f = cap.read()
    cap.release()
    n = len(frames)
    if n < 8:
        return None, 0.0
    idx = vf2.sample_indices(n)
    seq = np.zeros((vf2.SEQ_LEN, vf2.FEAT), np.float32)
    done = {}
    hits = 0
    for t, i in enumerate(idx):
        i = int(i)
        if i not in done:
            bgr = frames[i]
            full = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            done[i] = extractor(vf2.to_rgb_small(bgr, max_side=max_side), full_rgb=full)
        vec, seen = done[i]
        hits += int(seen)
        seq[t] = vec
    return seq, hits / len(idx)


def init_worker(det_conf, cache_dir, preset, max_side, quiet_stderr):
    global EXT, CACHE, MAX_SIDE
    cv2.setNumThreads(1)
    if quiet_stderr:
        devnull = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull, 2)
        os.close(devnull)
    CACHE = Path(cache_dir)
    MAX_SIDE = max_side
    EXT = GpuTasksExtractor(conf=det_conf, tracking=False, crop_hands=True, preset=preset)


def run_task(task):
    target = CACHE / f"{task['vid']}.npz"
    if target.exists() and not task.get("force"):
        return task["vid"]
    seq, hit = extract_vsl400_clip(task["path"], EXT, max_side=MAX_SIDE)
    status = "ok" if seq is not None else "unreadable"
    if seq is None:
        seq = np.zeros((vf2.SEQ_LEN, vf2.FEAT), np.float32)
    tmp = CACHE / f"{task['vid']}.tmp.npz"
    np.savez_compressed(tmp, seq=seq, hit=hit, status=status)
    os.replace(tmp, target)
    return task["vid"]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--vsl400-root", default=str(ROOT / "datasets/data/vsl_v2/raw/raw/VSL400"))
    ap.add_argument("--out", default=str(ROOT / "vsl400_gpu_front"))
    ap.add_argument("--views", nargs="+", choices=["front", "left", "right"], default=["front"])
    ap.add_argument("--val-test-views", nargs="+", choices=["front", "left", "right"], default=["front"])
    ap.add_argument("--num-words", type=int, default=400)
    ap.add_argument("--n-val-signers", type=int, default=3)
    ap.add_argument("--n-test-signers", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--det-conf", type=float, default=0.5)
    ap.add_argument("--preset", default="v3")
    ap.add_argument("--max-side", type=int, default=480)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--train-only", action="store_true", help="extract ONLY train split clips (skips val/test)")
    ap.add_argument("--limit", type=int, default=0, help="optional limit for quick speed test")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()

    all_views = sorted(set(a.views) | set(a.val_test_views) | {"front"})
    records = P.load_vsl400_records(a.vsl400_root, all_views)
    if not records:
        sys.exit(f"No VSL400 videos found under {a.vsl400_root}")

    word_counts = Counter(r["word"] for r in records if r["view"] == "front")
    top_words = sorted(word_counts, key=lambda w: (-word_counts[w], w))[: a.num_words]
    classes = sorted(top_words)
    label_of = {w: i for i, w in enumerate(classes)}
    vocab_set = set(classes)

    split_of = P.assign_signer_splits(records, n_val=a.n_val_signers, n_test=a.n_test_signers, seed=a.seed)
    train_views, vt_views = set(a.views), set(a.val_test_views)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cache = out / f"cache_gpu_tasks_feat{vf2.FEAT}_ms{a.max_side}_{a.preset}"
    cache.mkdir(parents=True, exist_ok=True)
    (out / "labels.json").write_text(json.dumps(classes, ensure_ascii=False, indent=2), encoding="utf-8")

    tasks = []
    for r in records:
        if r["word"] not in vocab_set:
            continue
        sp = split_of[r["signer"]]
        if a.train_only and sp != "train":
            continue
        allowed = train_views if sp == "train" else vt_views
        if r["view"] not in allowed:
            continue
        tasks.append(dict(
            vid=P.md5(r["rel"]),
            path=r["path"],
            rel=r["rel"],
            word=r["word"],
            signer=r["signer"],
            view=r["view"],
            final=sp,
            label=label_of[r["word"]],
            force=a.force,
        ))

    by_sp_signers = defaultdict(set)
    by_sp_words = defaultdict(set)
    for t in tasks:
        by_sp_signers[t["final"]].add(t["signer"])
        by_sp_words[t["final"]].add(t["word"])
    assert not (by_sp_signers["train"] & by_sp_signers["val"])
    assert not (by_sp_signers["train"] & by_sp_signers["test"])
    assert not (by_sp_signers["val"] & by_sp_signers["test"])

    todo = [t for t in tasks if a.force or not (cache / f"{t['vid']}.npz").exists()]
    if a.limit > 0:
        todo = todo[: a.limit]

    print(f"VSL400 GPU Tasks | words: {len(classes)} | max_side={a.max_side} | workers={a.workers}")
    print(f"signers: train={len(by_sp_signers['train'])} val={len(by_sp_signers['val'])} test={len(by_sp_signers['test'])}")
    print(f"videos: {len(tasks)} | cached: {len(tasks) - len(todo)} | to run: {len(todo)}")
    print(f"cache: {cache}", flush=True)

    if todo:
        if a.workers <= 1:
            init_worker(a.det_conf, str(cache), a.preset, a.max_side, quiet_stderr=True)
            for t in tqdm(todo, desc="vsl400_gpu", mininterval=5.0):
                run_task(t)
        else:
            ctx = mp.get_context("spawn")
            with ctx.Pool(
                a.workers,
                initializer=init_worker,
                initargs=(a.det_conf, str(cache), a.preset, a.max_side, True),
                maxtasksperchild=200,
            ) as pool:
                for _ in tqdm(pool.imap_unordered(run_task, todo, chunksize=2), total=len(todo), desc="vsl400_gpu", mininterval=5.0):
                    pass

    if a.limit > 0:
        print(f"Limit test finished ({a.limit} clips). Skipping dataset.npz assembly.")
        return

    # Assemble dataset.npz (exact format expected by train_vsl_lstm.py)
    data = {s: dict(X=[], y=[], vid=[]) for s in ["train", "val", "test"]}
    rows = []
    for t in tasks:
        p = cache / f"{t['vid']}.npz"
        if not p.exists():
            continue
        d = np.load(p, allow_pickle=False)
        seq, hit, status = d["seq"], float(d["hit"]), str(d["status"])
        rows.append(dict(
            split=t["final"], word=t["word"], signer=t["signer"], view=t["view"],
            video_id=t["vid"], video=Path(t["path"]).name,
            hand_visible=round(hit, 3), status=status,
        ))
        if status == "ok":
            data[t["final"]]["X"].append(seq)
            data[t["final"]]["y"].append(t["label"])
            data[t["final"]]["vid"].append(t["vid"])

    def arr(s, k, dtype):
        if data[s][k]:
            return np.array(data[s][k], dtype=dtype)
        shape = (0, vf2.SEQ_LEN, vf2.FEAT) if k == "X" else (0,)
        return np.zeros(shape, dtype)

    np.savez_compressed(
        out / "dataset.npz",
        X_train=arr("train", "X", np.float32), y_train=arr("train", "y", np.int32),
        vid_train=arr("train", "vid", str),
        X_val=arr("val", "X", np.float32), y_val=arr("val", "y", np.int32),
        vid_val=arr("val", "vid", str),
        X_test=arr("test", "X", np.float32), y_test=arr("test", "y", np.int32),
        vid_test=arr("test", "vid", str),
    )
    with open(out / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["split", "word", "signer", "view", "video_id", "video", "hand_visible", "status"])
        w.writeheader()
        w.writerows(rows)

    summary = dict(
        extractor="mediapipe_tasks_gpu",
        max_side=a.max_side,
        n_words=len(classes),
        signers={s: sorted(by_sp_signers[s]) for s in ("train", "val", "test")},
        clips={s: len(data[s]["y"]) for s in ("train", "val", "test")},
        low_hand_clips=sum(1 for r in rows if r["status"] == "ok" and r["hand_visible"] < 0.5),
        mean_hand_visible=round(float(np.mean([r["hand_visible"] for r in rows if r["status"] == "ok"])), 4),
        preset=a.preset,
        cache=str(cache),
    )
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\nSummary:", json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Wrote {out / 'dataset.npz'}")


if __name__ == "__main__":
    main()
