#!/usr/bin/env python3
"""
prepare_vsl_sequences.py -- build landmark sequences for the VSL word model.

    python prepare_vsl_sequences.py --dataset datasets --num-words 50

Reads:  datasets/positives/vsl_v2/processed/processed/frame_splited/{train,test}/<word>/<video>/
        A <video> is a folder of frames or a video file; both are handled.
Writes: vsl_seq/dataset.npz   X_train (N,32,126), y_train, vid_train, X_test, y_test, vid_test
        vsl_seq/labels.json   word list (index = label)
        vsl_seq/manifest.csv  one row per video: split, word, hand-visible ratio, status
        vsl_seq/cache/        per-video .npz, so a rerun skips finished videos

How a video becomes input: the features are computed only on the 32 evenly spaced frames the
model takes (same result as resampling, but MediaPipe runs 32 times per video, not every frame).
Words are the N most frequent in the TRAIN folder; the same words are taken from the TEST folder.
"""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from tqdm.auto import tqdm

import vsl_features as vf

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
VID_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
FRAME_REL = Path("positives/vsl_v2/processed/processed/frame_splited")


def md5(s):
    return hashlib.md5(s.encode("utf-8")).hexdigest()[:16]


def word_units(word_dir):
    """Each unit is one video: a folder of frames, a video file, or loose frames directly in the word folder."""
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


def video_sequence(unit, detector):
    """Returns (seq (32,126) float32, hand_visible_ratio) or (None, 0.0) if nothing could be read."""
    kind, path, imgs = unit
    if kind == "frames":
        n = len(imgs)
        if n == 0:
            return None, 0.0
        idx = vf.sample_indices(n)
        frames = {int(i): cv2.imread(str(imgs[i])) for i in np.unique(idx)}
    else:
        cap = cv2.VideoCapture(str(path))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        frames = {}
        if n > 0:
            idx = vf.sample_indices(n)
            want = set(int(i) for i in np.unique(idx))
            i = 0
            while i <= max(want):
                ok, f = cap.read()
                if not ok:
                    break
                if i in want:
                    frames[i] = f
                i += 1
        else:                                  # unknown length: decode everything once
            allf = []
            ok, f = cap.read()
            while ok:
                allf.append(f)
                ok, f = cap.read()
            n = len(allf)
            if n:
                idx = vf.sample_indices(n)
                frames = {int(i): allf[i] for i in np.unique(idx)}
        cap.release()
    if n == 0 or not frames:
        return None, 0.0

    idx = vf.sample_indices(n)
    seq = np.zeros((vf.SEQ_LEN, vf.FEAT), np.float32)
    got = hits = 0
    for t, i in enumerate(idx):
        bgr = frames.get(int(i))
        if bgr is None:                        # decode failure: this step stays all-zero
            continue
        got += 1
        hands = detector(vf.to_rgb_small(bgr))
        if hands:
            hits += 1
        seq[t] = vf.frame_vector(hands)
    return seq, hits / max(got, 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="datasets")
    ap.add_argument("--root", default=None,
                    help="folder that contains train/ and test/ (default: frame_splited under --dataset). "
                         "Use .../raw/raw/online_sourced for the signer-clustered set.")
    ap.add_argument("--split-csv", default=None,
                    help="rel_path,split file from cluster_signers.py: overrides the folder split, "
                         "adds a val split, and keeps only the listed videos")
    ap.add_argument("--out", default="vsl_seq")
    ap.add_argument("--num-words", type=int, default=50)
    ap.add_argument("--det-conf", type=float, default=0.5)
    ap.add_argument("--max-per-word", type=int, default=0, help="videos per word per split (0 = all; for a quick try)")
    ap.add_argument("--force", action="store_true", help="ignore the per-video cache")
    a = ap.parse_args()

    root = Path(a.root) if a.root else Path(a.dataset) / FRAME_REL
    if not (root / "train").exists():
        sys.exit(f"Not found: {root / 'train'}. Check --dataset / --root.")
    split_map = {}
    if a.split_csv:
        import csv as _csv
        with open(a.split_csv, encoding="utf-8") as f:
            for r in _csv.DictReader(f):
                split_map[r["rel_path"]] = r["split"]
        print(f"split file: {len(split_map)} videos "
              f"({sum(1 for v in split_map.values() if v == 'train')} train, "
              f"{sum(1 for v in split_map.values() if v == 'val')} val, "
              f"{sum(1 for v in split_map.values() if v == 'test')} test)")
    out = Path(a.out)
    cache = out / f"cache_feat{vf.FEAT}"     # tied to the feature size: old caches are never reused
    cache.mkdir(parents=True, exist_ok=True)

    # 1) pick the words: most frequent in TRAIN
    train_words = {w.name: w for w in (root / "train").iterdir() if w.is_dir()}
    counts = {name: len(word_units(w)) for name, w in tqdm(train_words.items(), desc="counting videos")}
    top = sorted(counts, key=lambda w: (-counts[w], w))[: a.num_words]
    classes = sorted(top)                       # label index = position in this sorted list
    label_of = {w: i for i, w in enumerate(classes)}
    (out / "labels.json").write_text(json.dumps(classes, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Words: {len(classes)} (train videos per word: {min(counts[w] for w in top)}..{max(counts[w] for w in top)})")

    det = vf.LandmarkDetector(a.det_conf)
    print(f"Hand detector: {'legacy mp.solutions' if det.legacy else 'Tasks API'}")

    data = {s: dict(X=[], y=[], vid=[]) for s in ["train", "val", "test"]}
    rows = []
    for split in ["train", "test"]:               # folder names; the final split may differ (split_map)
        base = root / split
        for w in tqdm(classes, desc=f"{split} words"):
            wd = base / w
            if not wd.exists():
                continue
            units = word_units(wd)
            if a.max_per_word:
                units = units[: a.max_per_word]
            for unit in units:
                rel = f"{split}/{w}/{unit[1].name}"
                if split_map and rel not in split_map:
                    continue
                final = split_map.get(rel, split)
                vid = md5(rel)
                cfile = cache / f"{vid}.npz"
                if cfile.exists() and not a.force:
                    d = np.load(cfile, allow_pickle=False)
                    seq, hit, status = d["seq"], float(d["hit"]), str(d["status"])
                else:
                    seq, hit = video_sequence(unit, det)
                    status = "ok" if seq is not None else "unreadable"
                    if seq is None:
                        seq = np.zeros((vf.SEQ_LEN, vf.FEAT), np.float32)
                    np.savez_compressed(cfile, seq=seq, hit=hit, status=status)
                rows.append(dict(split=final, word=w, video_id=vid, video=unit[1].name,
                                 hand_visible=round(hit, 3), status=status))
                if status == "ok":
                    data[final]["X"].append(seq)
                    data[final]["y"].append(label_of[w])
                    data[final]["vid"].append(vid)

    def arr(s, k, dtype):
        return np.array(data[s][k], dtype=dtype) if data[s][k] else np.zeros((0,) + ((vf.SEQ_LEN, vf.FEAT) if k == "X" else ()), dtype)

    np.savez_compressed(out / "dataset.npz",
                        X_train=arr("train", "X", np.float32), y_train=arr("train", "y", np.int32),
                        vid_train=arr("train", "vid", str),
                        X_val=arr("val", "X", np.float32), y_val=arr("val", "y", np.int32),
                        vid_val=arr("val", "vid", str),
                        X_test=arr("test", "X", np.float32), y_test=arr("test", "y", np.int32),
                        vid_test=arr("test", "vid", str))
    with open(out / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["split"])
        w.writeheader()
        w.writerows(rows)

    print("\nVideos per split (usable / total):")
    for s in ["train", "val", "test"]:
        total = sum(1 for r in rows if r["split"] == s)
        ok = len(data[s]["y"])
        print(f"  {s:5s}  {ok:5d} / {total:5d}")
    low = [r for r in rows if r["status"] == "ok" and r["hand_visible"] < 0.5]
    print(f"Videos where a hand is visible in under half of the sampled frames: {len(low)}")
    if low:
        print("  -> check these in manifest.csv; the sign may be out of frame or the lighting too dark.")
    print(f"\nWrote {out / 'dataset.npz'} and {out / 'labels.json'}")


if __name__ == "__main__":
    main()
