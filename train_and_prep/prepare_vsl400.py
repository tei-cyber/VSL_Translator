#!/usr/bin/env python3
"""
prepare_vsl400.py -- build signer-held-out landmark sequences from the full VSL400 dataset (400 words, 26 signers).

    VSL_FEATURES=v2 python prepare_vsl400.py --out vsl400_front --views front --workers 4
    VSL_FEATURES=v2 python prepare_vsl400.py --out vsl400_3view --views front left right --val-test-views front --workers 4

Why VSL400:
  - 400 Vietnamese words across Part_1..Part_7 (24,753 clips per view; 74,259 total)
  - 1080x1080 @ 25 FPS studio clips (~96% hand detection vs ~78% on 224x224 ViSign)
  - 26 ground-truth signer IDs (001..026) -> exact signer-held-out split with zero leakage
  - Every signer covers 398-400 words -> every word has train, val, and test clips

Split rule (deterministic, sorted by signer clip count, stratified round-robin):
  - Default: 18 signers train (~70%), 3 signers val (~12%), 5 signers test (~18%).
  - --views controls training views (e.g. front, or front left right for multi-view robustness).
  - --val-test-views controls val/test views (default: front, matching single-camera video/webcam).

Parallel and resumable:
  - Each video is cached to <out>/cache_feat<FEAT>_<tag>/<vid>.npz atomically.
  - Safe to stop and re-run; already-cached clips are skipped.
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
import cv2
cv2.setNumThreads(1)
import numpy as np
from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import vsl_features as vf

EXT = None
CACHE = None
VIEW_DIR = {"front": "front_view", "left": "left_view", "right": "right_view"}


def md5(s):
    return hashlib.md5(s.encode("utf-8")).hexdigest()[:16]


def load_vsl400_records(vsl400_root, views):
    """Scan Part_*/split_*/<view>_view.json and return list of dicts."""
    root = Path(vsl400_root)
    records = []
    for part_dir in sorted(root.glob("Part_*")):
        for split_dir in sorted(part_dir.glob("split_*")):
            for v in views:
                vname = VIEW_DIR[v]
                jf = split_dir / f"{vname}.json"
                vdir = split_dir / vname
                if not jf.exists() or not vdir.exists():
                    continue
                for it in json.loads(jf.read_text(encoding="utf-8")):
                    vid = str(it["video_id"])
                    mp4 = vdir / f"{vid}.mp4"
                    if not mp4.exists():
                        continue
                    rel = f"{part_dir.name}/{split_dir.name}/{vname}/{vid}.mp4"
                    records.append(dict(
                        rel=rel,
                        path=str(mp4),
                        view=v,
                        word=str(it["gloss"]).strip(),
                        signer=str(it["signer_id"]).strip(),
                        video_id=vid,
                    ))
    return records


def assign_signer_splits(records, n_val=3, n_test=5, seed=42):
    """Assign each of the 26 signers to train / val / test, balanced by clip count.
    Deterministic so re-runs always produce the exact same split."""
    counts = Counter(r["signer"] for r in records if r["view"] == "front")
    if not counts:
        counts = Counter(r["signer"] for r in records)
    # Sort signers by descending clip count, then spread val/test evenly across the ranking
    # so neither val nor test gets only the largest or smallest signers.
    ordered = [s for s, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))]
    n = len(ordered)
    if n_val + n_test >= n:
        sys.exit(f"Not enough signers ({n}) for n_val={n_val} + n_test={n_test}")
    rng = np.random.default_rng(seed)
    # Stratified buckets of size ~n/(n_val+n_test), picking val & test evenly
    total_hold = n_val + n_test
    hold_idx = np.linspace(1, n - 2, total_hold).round().astype(int).tolist()
    # Ensure uniqueness
    used = set()
    clean_hold = []
    for idx in hold_idx:
        while idx in used and idx + 1 < n:
            idx += 1
        used.add(idx)
        clean_hold.append(idx)
    rng.shuffle(clean_hold)
    val_signers = {ordered[i] for i in clean_hold[:n_val]}
    test_signers = {ordered[i] for i in clean_hold[n_val:]}
    split_of = {}
    for s in ordered:
        if s in val_signers:
            split_of[s] = "val"
        elif s in test_signers:
            split_of[s] = "test"
        else:
            split_of[s] = "train"
    return split_of


def extract_vsl400_clip(path, extractor):
    """Read video, sample SEQ_LEN frames, run extractor once per unique frame.
    Checks blank frames on 4x4 subsampled grayscale (16x faster on 1080p, exact for solid overlays)."""
    cap = cv2.VideoCapture(str(path))
    frames = []
    ok, f = cap.read()
    while ok:
        if float(cv2.cvtColor(f[::4, ::4], cv2.COLOR_BGR2GRAY).std()) >= vf.BLANK_STD:
            frames.append(f)
        ok, f = cap.read()
    cap.release()
    n = len(frames)
    if n < 8:
        return None, 0.0
    idx = vf.sample_indices(n)
    seq = np.zeros((vf.SEQ_LEN, vf.FEAT), np.float32)
    done = {}
    hits = 0
    for t, i in enumerate(idx):
        i = int(i)
        if i not in done:
            bgr = frames[i]
            full = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            done[i] = extractor(vf.to_rgb_small(bgr), full_rgb=full)
        vec, seen = done[i]
        hits += int(seen)
        seq[t] = vec
    return seq, hits / len(idx)


def init_worker(det_conf, cache_dir, preset):
    global EXT, CACHE
    cv2.setNumThreads(1)
    CACHE = Path(cache_dir)
    EXT = vf.make_extractor(det_conf, preset=preset)


def run_task(task):
    target = CACHE / f"{task['vid']}.npz"
    if target.exists() and not task.get("force"):
        return task["vid"]
    seq, hit = extract_vsl400_clip(task["path"], EXT)
    status = "ok" if seq is not None else "unreadable"
    if seq is None:
        seq = np.zeros((vf.SEQ_LEN, vf.FEAT), np.float32)
    tmp = CACHE / f"{task['vid']}.tmp.npz"
    np.savez_compressed(tmp, seq=seq, hit=hit, status=status)
    os.replace(tmp, target)
    return task["vid"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--vsl400-root", default="datasets/data/vsl_v2/raw/raw/VSL400")
    ap.add_argument("--out", default="vsl400_front")
    ap.add_argument("--views", nargs="+", choices=["front", "left", "right"], default=["front"],
                    help="camera views included in TRAIN (default: front)")
    ap.add_argument("--val-test-views", nargs="+", choices=["front", "left", "right"], default=["front"],
                    help="camera views included in VAL and TEST (default: front)")
    ap.add_argument("--num-words", type=int, default=400, help="number of words to include (default 400 = all)")
    ap.add_argument("--n-val-signers", type=int, default=3)
    ap.add_argument("--n-test-signers", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--det-conf", type=float, default=0.5)
    ap.add_argument("--preset", default="v3", help="v2 extractor preset: v3 (default) or legacy")
    ap.add_argument("--workers", type=int, default=3, help="parallel workers (3 keeps laptop CPU cool)")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()

    if not vf.IS_V2:
        sys.exit("Set VSL_FEATURES=v2 before running prepare_vsl400.py")

    all_views = sorted(set(a.views) | set(a.val_test_views))
    records = load_vsl400_records(a.vsl400_root, all_views)
    if not records:
        sys.exit(f"No VSL400 videos found under {a.vsl400_root}")

    # Pick top N words (all 400 by default)
    word_counts = Counter(r["word"] for r in records if r["view"] == "front")
    if not word_counts:
        word_counts = Counter(r["word"] for r in records)
    top_words = sorted(word_counts, key=lambda w: (-word_counts[w], w))[: a.num_words]
    classes = sorted(top_words)
    label_of = {w: i for i, w in enumerate(classes)}
    vocab_set = set(classes)

    split_of = assign_signer_splits(records, n_val=a.n_val_signers, n_test=a.n_test_signers, seed=a.seed)
    train_views, vt_views = set(a.views), set(a.val_test_views)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = vf.extractor_tag(a.det_conf, preset=a.preset)
    cache = out / f"cache_feat{vf.FEAT}_{tag}"
    cache.mkdir(parents=True, exist_ok=True)
    (cache / "settings.json").write_text(json.dumps(vf.extractor_settings(a.det_conf, preset=a.preset), indent=2))
    (out / "labels.json").write_text(json.dumps(classes, ensure_ascii=False, indent=2), encoding="utf-8")

    # Build task list
    tasks = []
    for r in records:
        if r["word"] not in vocab_set:
            continue
        sp = split_of[r["signer"]]
        allowed = train_views if sp == "train" else vt_views
        if r["view"] not in allowed:
            continue
        tasks.append(dict(
            vid=md5(r["rel"]),
            path=r["path"],
            rel=r["rel"],
            word=r["word"],
            signer=r["signer"],
            view=r["view"],
            final=sp,
            label=label_of[r["word"]],
            force=a.force,
        ))

    # Save split.csv before running (useful for build_no_sign.py or auditing)
    with open(out / "split.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["rel_path", "split", "word", "signer", "view"])
        w.writeheader()
        for t in tasks:
            w.writerow(dict(rel_path=t["rel"], split=t["final"], word=t["word"], signer=t["signer"], view=t["view"]))

    # Sanity-check signer disjointness and word coverage
    by_sp_signers = defaultdict(set)
    by_sp_words = defaultdict(set)
    for t in tasks:
        by_sp_signers[t["final"]].add(t["signer"])
        by_sp_words[t["final"]].add(t["word"])
    assert not (by_sp_signers["train"] & by_sp_signers["val"]), "Signer overlap train/val!"
    assert not (by_sp_signers["train"] & by_sp_signers["test"]), "Signer overlap train/test!"
    assert not (by_sp_signers["val"] & by_sp_signers["test"]), "Signer overlap val/test!"

    todo = [t for t in tasks if a.force or not (cache / f"{t['vid']}.npz").exists()]
    print(f"VSL400 | words: {len(classes)} | views train={sorted(train_views)} val/test={sorted(vt_views)}")
    print(f"signers: train={len(by_sp_signers['train'])} val={len(by_sp_signers['val'])} test={len(by_sp_signers['test'])}")
    print(f"words covered: train={len(by_sp_words['train'])} val={len(by_sp_words['val'])} test={len(by_sp_words['test'])}")
    print(f"videos: {len(tasks)} | cached: {len(tasks) - len(todo)} | to run: {len(todo)} | workers: {a.workers}")
    print(f"cache: {cache}")

    if a.workers <= 1:
        init_worker(a.det_conf, str(cache), a.preset)
        for t in tqdm(todo, desc="vsl400"):
            run_task(t)
    else:
        ctx = mp.get_context("spawn")
        with ctx.Pool(a.workers, initializer=init_worker, initargs=(a.det_conf, str(cache), a.preset),
                      maxtasksperchild=40) as pool:
            for _ in tqdm(pool.imap_unordered(run_task, todo, chunksize=1), total=len(todo), desc="vsl400"):
                pass

    # Assemble in task order
    data = {s: dict(X=[], y=[], vid=[]) for s in ["train", "val", "test"]}
    rows = []
    for t in tasks:
        p = cache / f"{t['vid']}.npz"
        if not p.exists():
            continue
        d = np.load(p, allow_pickle=False)
        seq, hit, status = d["seq"], float(d["hit"]), str(d["status"])
        rows.append(dict(split=t["final"], word=t["word"], signer=t["signer"], view=t["view"],
                         video_id=t["vid"], video=Path(t["path"]).name,
                         hand_visible=round(hit, 3), status=status))
        if status == "ok":
            data[t["final"]]["X"].append(seq)
            data[t["final"]]["y"].append(t["label"])
            data[t["final"]]["vid"].append(t["vid"])

    def arr(s, k, dtype):
        if data[s][k]:
            return np.array(data[s][k], dtype=dtype)
        shape = (0, vf.SEQ_LEN, vf.FEAT) if k == "X" else (0,)
        return np.zeros(shape, dtype)

    np.savez_compressed(out / "dataset.npz",
                        X_train=arr("train", "X", np.float32), y_train=arr("train", "y", np.int32),
                        vid_train=arr("train", "vid", str),
                        X_val=arr("val", "X", np.float32), y_val=arr("val", "y", np.int32),
                        vid_val=arr("val", "vid", str),
                        X_test=arr("test", "X", np.float32), y_test=arr("test", "y", np.int32),
                        vid_test=arr("test", "vid", str))
    with open(out / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["split", "word", "signer", "view", "video_id", "video", "hand_visible", "status"])
        w.writeheader()
        w.writerows(rows)

    summary = dict(
        n_words=len(classes),
        views_train=sorted(train_views),
        views_val_test=sorted(vt_views),
        signers={s: sorted(by_sp_signers[s]) for s in ("train", "val", "test")},
        clips={s: len(data[s]["y"]) for s in ("train", "val", "test")},
        low_hand_clips=sum(1 for r in rows if r["status"] == "ok" and r["hand_visible"] < 0.5),
        mean_hand_visible=round(float(np.mean([r["hand_visible"] for r in rows if r["status"] == "ok"])), 4),
        preset=a.preset,
        cache=str(cache),
    )
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\nSummary:", json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Wrote {out / 'dataset.npz'}, {out / 'labels.json'}, {out / 'manifest.csv'}, {out / 'summary.json'}")


if __name__ == "__main__":
    main()
