#!/usr/bin/env python3
"""
build_no_sign.py -- build the 'no_sign' class (resting or moving without signing a word). Parallel and resumable.

    VSL_FEATURES=v2 python build_no_sign.py --vsl-root merged_full --split-csv merged_full/split.csv \\
        --jester-root datasets/negatives/jester --own-root datasets/negatives/own \\
        --vocab v3_full/labels.json --out v3_full/nosign.npz --workers 4

Sources:
  1. VSL REST: the first and last --rest-frac (default 10 %) of the non-blank frames of each word video.
     A rest segment is KEPT only if a hand is in signing space (wrist above the chest line) in at most
     --rest-max-raised (default 25 %) of its frames. Rest segments that actually hold the start or end of
     the sign are dropped: they used to teach the model that real sign frames are "no_sign", and that is
     why some real words were rejected as no_sign.
  2. JESTER NO GESTURE: clips labelled "No gesture" in Jester's CSVs.
  3. OWN RECORDINGS (--own-root, recorded with record_nosign.py): your own webcam, your own room, doing
     everything except signing. Each video is cut into windows of --own-window-sec seconds (stride half a
     window), so the windows look like the live demo's rolling window. This is the strongest fix for words
     appearing while you rest, because it is the exact camera and person the demo sees.
     Split by file: about 70 % train, 15 % val, 15 % test.

How it runs:
  - Each video (or Jester clip) is one task, run in --workers processes, each with its own extractor.
  - A finished task is saved to the cache right away; a rerun skips finished tasks.
  - The cache folder name holds a hash of every extractor setting and the rest fraction, so a changed
    setting never reuses old features (flaw F8).
"""
import argparse
import hashlib
import json
import multiprocessing as mp
import os
import pickle
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import cv2
import numpy as np
import pandas as pd
from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import vsl_features as vf

MIN_FRAMES = 8
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
VID_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


def word_units(word_dir):
    units = []
    loose = sorted(p for p in word_dir.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS)
    if loose:
        units.append(("frames", word_dir, loose))
    for entry in sorted(word_dir.iterdir()):
        if entry.is_dir():
            imgs = sorted(p for p in entry.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS)
            if imgs:
                units.append(("frames", entry, imgs))
        elif entry.is_file() and entry.suffix.lower() in VID_EXTS:
            units.append(("video", entry, None))
    return units

EXT = None          # feature extractor, one per worker process
CACHE = None        # cache folder
REST_FRAC = 0.10
OWN_WIN_SEC = 3.0


def md5(s):
    return hashlib.md5(s.encode("utf-8")).hexdigest()[:16]


def rest_indices(n, which):
    k = max(2, int(REST_FRAC * n))
    lo, hi = (0, k - 1) if which == "start" else (n - k, n - 1)
    return np.linspace(lo, hi, vf.SEQ_LEN).round().astype(int)


def extract(bgr):
    """Features of one BGR frame, plus whether a hand is raised into signing space."""
    vec, _ = EXT(vf.to_rgb_small(bgr), full_rgb=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    return vec, bool(EXT.last.get("any_raised", False))


def seq_from_frames(frames, idx):
    """Run the extractor once per UNIQUE frame, then place the results at every requested position.
    Returns (seq, share of positions with a raised hand)."""
    seq = np.zeros((vf.SEQ_LEN, vf.FEAT), np.float32)
    done = {}
    raised = 0
    for t, i in enumerate(idx):
        i = int(i)
        if i not in done:
            done[i] = extract(frames[i])
        seq[t], r = done[i]
        raised += int(r)
    return seq, raised / len(idx)


def own_windows(path):
    """Cut one own recording into windows of OWN_WIN_SEC seconds, stride half a window.
    Frames are read as a stream and only the frames a window needs are processed, so long videos fit in memory."""
    cap = cv2.VideoCapture(str(path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    win = max(MIN_FRAMES, int(round(OWN_WIN_SEC * fps)))
    if n < win:
        cap.release()
        return []
    starts = list(range(0, n - win + 1, max(1, win // 2)))
    windows = [np.linspace(s, s + win - 1, vf.SEQ_LEN).round().astype(int) for s in starts]
    need = set(int(i) for w in windows for i in w)
    feats = {}
    i = 0
    ok, f = cap.read()
    while ok and i <= max(need):
        if i in need:
            feats[i] = extract(f)
        i += 1
        ok, f = cap.read()
    cap.release()
    items = []
    for k, w in enumerate(windows):
        if all(int(j) in feats for j in w):
            seq = np.stack([feats[int(j)][0] for j in w])
            raised = float(np.mean([feats[int(j)][1] for j in w]))
            items.append((f"w{k}", seq, raised))
    return items


def read_jester_csv(path):
    with open(path, "r", encoding="utf-8") as f:
        first = f.readline()
    sep = ";" if ";" in first else ","
    df = pd.read_csv(path, sep=sep, header=None, dtype=str)
    if df.shape[1] < 2:
        return None
    df = df.iloc[:, :2]
    df.columns = ["video_id", "label"]
    if not str(df.iloc[0, 0]).strip().isdigit():
        df = df.iloc[1:]
    df["video_id"] = df["video_id"].str.strip()
    df["label"] = df["label"].str.strip()
    return df


# ----------------------------------------------------------------------------- tasks
def cache_path(key):
    return CACHE / f"{key}.pkl"


def run_task(task):
    """Compute one task and save it to the cache. Items are (tag, seq, raised_share)."""
    path = cache_path(task["key"])
    if path.exists():
        return task["key"]
    items = []
    if task["kind"] == "vsl":
        good = vf.clip_frames(task["path"])
        n = len(good)
        if n >= MIN_FRAMES:
            for which in ["start", "end"]:
                seq, raised = seq_from_frames(good, rest_indices(n, which))
                items.append((which, seq, raised))
    elif task["kind"] == "jester":
        good = vf.clip_frames(task["path"])
        if len(good) >= MIN_FRAMES:
            seq, raised = seq_from_frames(good, vf.sample_indices(len(good)))
            items.append((None, seq, raised))
    else:  # own recording
        items = own_windows(task["path"])
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        pickle.dump(dict(items=items), f)
    os.replace(tmp, path)          # atomic: a half-written file never looks finished
    return task["key"]


def init_worker(det_conf, cache_dir, preset, rest_frac, own_win):
    global EXT, CACHE, REST_FRAC, OWN_WIN_SEC
    CACHE = Path(cache_dir)
    REST_FRAC, OWN_WIN_SEC = rest_frac, own_win
    EXT = vf.make_extractor(det_conf, preset=preset)


def file_split(name):
    h = int(hashlib.md5(name.encode()).hexdigest(), 16) % 20
    return "train" if h < 14 else ("val" if h < 17 else "test")


def build_tasks(a):
    """List every task, in a fixed order, with the split it belongs to."""
    vocab = set(json.loads(Path(a.vocab).read_text(encoding="utf-8")))
    root = Path(a.vsl_root)
    split_map = {}
    if a.split_csv:
        split_map = dict(pd.read_csv(a.split_csv)[["rel_path", "split"]].values)
    tasks = []
    for split in ["train", "test"]:
        base = root / split
        if not base.exists():
            continue
        words = [w for w in sorted(base.iterdir()) if w.is_dir() and w.name in vocab]
        for wd in words:
            units = word_units(wd)
            if a.max_per_word:
                units = units[: a.max_per_word]
            for unit in units:
                rel = f"{split}/{wd.name}/{unit[1].name}"
                if split_map:
                    final = split_map.get(rel)
                    if final is None:
                        continue
                else:
                    final = split
                tasks.append(dict(kind="vsl", key=md5("vsl/" + rel), path=str(unit[1]), final=final, rel=rel))
    if a.jester_root:
        jroot = Path(a.jester_root)
        for csv_name, split_dir in [("Train", "Train"), ("Validation", "Validation")]:
            csv = jroot / f"{csv_name}.csv"
            if not csv.exists():
                continue
            lab = read_jester_csv(csv)
            if lab is None:
                print(f"{csv.name} has no labels -> skipped")
                continue
            keep = lab[lab["label"].str.lower() == "no gesture"]
            clips = []
            for vid in keep["video_id"]:
                d = jroot / split_dir / str(vid)
                if d.is_dir():
                    imgs = [p for p in d.iterdir() if p.suffix.lower() in IMG_EXTS]
                    if len(imgs) >= MIN_FRAMES:
                        clips.append(str(vid))
            if a.max_jester:
                clips = clips[: a.max_jester]
            for vid in clips:
                if csv_name == "Train":
                    final = "train"
                else:
                    final = "val" if int(hashlib.md5(vid.encode()).hexdigest(), 16) % 2 == 0 else "test"
                tasks.append(dict(kind="jester", key=md5(f"jester/{split_dir}/{vid}"),
                                  path=str(jroot / split_dir / vid), final=final, rel=f"jester_{vid}"))
    if a.own_root:
        own = sorted(p for p in Path(a.own_root).rglob("*") if p.suffix.lower() in VID_EXTS)
        print(f"own recordings: {len(own)} videos in {a.own_root}")
        for p in own:
            tasks.append(dict(kind="own", key=md5(f"own/{p.name}/{p.stat().st_size}"), path=str(p),
                              final=file_split(p.name), rel=f"own_{p.stem}"))
    return tasks


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--vsl-root", required=True, help="merged folder (train/ and test/ word folders)")
    ap.add_argument("--jester-root", default=None)
    ap.add_argument("--own-root", default=None, help="folder of your own no-sign webcam videos (record_nosign.py)")
    ap.add_argument("--vocab", required=True, help="labels.json of the word model")
    ap.add_argument("--split-csv", default=None, help="split.csv from merge_sources.py")
    ap.add_argument("--max-per-word", type=int, default=0)
    ap.add_argument("--max-jester", type=int, default=0)
    ap.add_argument("--det-conf", type=float, default=0.5)
    ap.add_argument("--preset", default=None, help="v2 extractor preset: v3 (default) or legacy")
    ap.add_argument("--rest-frac", type=float, default=0.10, help="share of each word video used as rest, per end")
    ap.add_argument("--rest-max-raised", type=float, default=0.25,
                    help="drop a VSL rest segment if a hand is raised in more than this share of its frames "
                         "(1.0 = keep all, the old behaviour). Applied when assembling, so no rebuild is needed")
    ap.add_argument("--own-window-sec", type=float, default=3.0, help="window length for own recordings")
    ap.add_argument("--workers", type=int, default=4, help="parallel processes (default 4)")
    ap.add_argument("--out", default="vsl_seq/nosign.npz")
    a = ap.parse_args()

    out = Path(a.out)
    tag = vf.extractor_tag(a.det_conf, preset=a.preset)
    rest_tag = hashlib.md5(f"{a.rest_frac}/{a.own_window_sec}".encode()).hexdigest()[:4]
    cache = out.parent / f"nosign_cache_feat{vf.FEAT}_seq{vf.SEQ_LEN}_{tag}_{rest_tag}"
    cache.mkdir(parents=True, exist_ok=True)
    global CACHE
    CACHE = cache
    print(f"cache: {cache}")

    tasks = build_tasks(a)
    todo = [t for t in tasks if not cache_path(t["key"]).exists()]
    print(f"tasks: {len(tasks)} | already cached: {len(tasks) - len(todo)} | to run: {len(todo)} | workers: {a.workers}")

    init_args = (a.det_conf, str(cache), a.preset, a.rest_frac, a.own_window_sec)
    if a.workers <= 1:
        init_worker(*init_args)
        for t in tqdm(todo, desc="no_sign"):
            run_task(t)
    else:
        ctx = mp.get_context("spawn")       # spawn: safe with MediaPipe, which does not fork cleanly
        with ctx.Pool(a.workers, initializer=init_worker, initargs=init_args, maxtasksperchild=40) as pool:
            for _ in tqdm(pool.imap_unordered(run_task, todo, chunksize=1), total=len(todo), desc="no_sign"):
                pass

    # ---- assemble, in task order (same output format as before)
    out_x = {s: dict(X=[], vid=[]) for s in ["train", "val", "test"]}
    missing = dropped = 0
    counts = {"vsl": 0, "jester": 0, "own": 0}
    for t in tasks:
        p = cache_path(t["key"])
        if not p.exists():
            missing += 1
            continue
        for it in pickle.load(open(p, "rb"))["items"]:
            which, seq, raised = it if len(it) == 3 else (it[0], it[1], 0.0)
            if t["kind"] == "vsl" and raised > a.rest_max_raised:
                dropped += 1
                continue
            out_x[t["final"]]["X"].append(seq)
            out_x[t["final"]]["vid"].append(md5(f"{t['rel']}/{which}") if t["kind"] == "vsl" else f"{t['rel']}_{which}")
            counts[t["kind"]] += 1
    if missing:
        print(f"WARNING: {missing} tasks have no cache file (run was interrupted). Rerun the same command.")
    print(f"VSL rest segments dropped (hand raised in > {a.rest_max_raised:.0%} of frames): {dropped}")
    print(f"kept by source: {counts}")

    def arr(s):
        X = np.array(out_x[s]["X"], np.float32) if out_x[s]["X"] else np.zeros((0, vf.SEQ_LEN, vf.FEAT), np.float32)
        return X, np.array(out_x[s]["vid"], dtype=str)

    Xtr, vtr = arr("train")
    Xva, vva = arr("val")
    Xte, vte = arr("test")
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, X_train=Xtr, vid_train=vtr, X_val=Xva, vid_val=vva, X_test=Xte, vid_test=vte)
    print(f"\nno_sign sequences: train {len(Xtr)} | val {len(Xva)} | test {len(Xte)}")
    print(f"Wrote {out}")
    if len(Xtr) == 0:
        sys.exit("No training sequences were built. Check --vsl-root and --vocab.")


if __name__ == "__main__":
    main()
