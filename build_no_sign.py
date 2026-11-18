#!/usr/bin/env python3
"""
build_no_sign.py -- build the 'no_sign' class: the signer is resting or moving without signing a word.

    python build_no_sign.py --vsl-root datasets/data/vsl_v2/processed/processed/frame_splited \
        --jester-root datasets/negatives/jester --vocab vsl_seq/labels.json --out vsl_seq/nosign.npz

Two sources, both as 32 x FEAT landmark sequences (the same format as the word data):

  1. VSL REST: the first and last 15% of each word video. The signer is usually resting there, with the
     hands down or raised but not signing. These come from the same signers and camera as the words,
     so they teach the model what the signer looks like between signs.
     The start and end segments are kept apart from the word's own frames.
  2. JESTER NO GESTURE: clips labelled "No gesture" in Jester's CSVs. These show hands moving in ways that
     are not signs, from different people.

Splits: VSL uses the folder split (train -> train, test -> test), or --split-csv if you have one from the
signer clustering (so the no_sign data follows the same signer split). Jester Train -> train; Jester
Validation is halved into val and test by clip id, because Jester's Test.csv has no labels.

Output: nosign.npz with X_train, vid_train, X_val, vid_val, X_test, vid_test.
Train the word model with: train_vsl_lstm.py --nosign nosign.npz
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm.auto import tqdm

import vsl_features as vf
import prepare_vsl_sequences as P

REST_FRAC = 0.15
MIN_FRAMES = 8


def md5(s):
    return hashlib.md5(s.encode("utf-8")).hexdigest()[:16]


def frame_count(unit):
    kind, path, imgs = unit
    if kind == "frames":
        return len(imgs)
    cap = cv2.VideoCapture(str(path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return n


def frames_at(unit, idx):
    """Read only the frames at these indices (sorted, unique). Returns {index: BGR}."""
    kind, path, imgs = unit
    need = sorted(set(int(i) for i in idx))
    if kind == "frames":
        return {i: cv2.imread(str(imgs[i])) for i in need}
    cap = cv2.VideoCapture(str(path))
    want, out, last, i = set(need), {}, need[-1], 0
    while i <= last:
        ok, f = cap.read()
        if not ok:
            break
        if i in want:
            out[i] = f
        i += 1
    cap.release()
    return out


def seq_from_frames(frames, idx, det):
    seq = np.zeros((vf.SEQ_LEN, vf.FEAT), np.float32)
    for t, i in enumerate(idx):
        seq[t], _ = det(vf.to_rgb_small(frames[int(i)]))
    return seq


def seq_from(unit, idx, det):
    frames = frames_at(unit, idx)
    seq = np.zeros((vf.SEQ_LEN, vf.FEAT), np.float32)
    got = 0
    for t, i in enumerate(idx):
        bgr = frames.get(int(i))
        if bgr is None:
            continue
        got += 1
        seq[t], _ = det(vf.to_rgb_small(bgr))
    return seq if got else None


def rest_indices(n, which):
    k = max(2, int(REST_FRAC * n))
    lo, hi = (0, k - 1) if which == "start" else (n - k, n - 1)
    return np.linspace(lo, hi, vf.SEQ_LEN).round().astype(int)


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


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--vsl-root", required=True, help="frame_splited folder (train/ and test/ word folders)")
    ap.add_argument("--jester-root", default=None, help="Jester folder with Train.csv, Validation.csv and the clip folders")
    ap.add_argument("--vocab", required=True, help="labels.json of the word model (only these words are used)")
    ap.add_argument("--split-csv", default=None, help="optional rel_path,split file from cluster_signers.py")
    ap.add_argument("--max-per-word", type=int, default=0, help="videos per word per split (0 = all)")
    ap.add_argument("--max-jester", type=int, default=0, help="Jester clips per split (0 = all)")
    ap.add_argument("--det-conf", type=float, default=0.5)
    ap.add_argument("--out", default="vsl_seq/nosign.npz")
    a = ap.parse_args()

    vocab = set(json.loads(Path(a.vocab).read_text(encoding="utf-8")))
    root = Path(a.vsl_root)
    split_map = {}
    if a.split_csv:
        split_map = dict(pd.read_csv(a.split_csv)[["rel_path", "split"]].values)
    det = vf.make_extractor(a.det_conf)
    out = {s: dict(X=[], vid=[]) for s in ["train", "val", "test"]}

    # ---- 1) VSL rest segments (start and end of each word video)
    for split in ["train", "test"]:
        base = root / split
        if not base.exists():
            continue
        words = [w for w in sorted(base.iterdir()) if w.is_dir() and w.name in vocab]
        for wd in tqdm(words, desc=f"VSL rest {split}"):
            units = P.word_units(wd)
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
                good = vf.clip_frames(unit[1])          # non-blank frames only
                n = len(good)
                if n < MIN_FRAMES:
                    continue
                for which in ["start", "end"]:
                    seq = seq_from_frames(good, rest_indices(n, which), det)
                    if seq is not None:
                        out[final]["X"].append(seq)
                        out[final]["vid"].append(md5(f"{rel}/{which}"))

    # ---- 2) Jester 'No gesture' clips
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
                    imgs = sorted(p for p in d.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
                    if len(imgs) >= MIN_FRAMES:
                        clips.append((str(vid), ("frames", d, imgs)))
            if a.max_jester:
                clips = clips[: a.max_jester]
            for vid, unit in tqdm(clips, desc=f"Jester {csv_name}"):
                if csv_name == "Train":
                    final = "train"
                else:
                    final = "val" if int(hashlib.md5(vid.encode()).hexdigest(), 16) % 2 == 0 else "test"
                good = vf.clip_frames(unit[1])
                seq = seq_from_frames(good, vf.sample_indices(len(good)), det) if len(good) >= MIN_FRAMES else None
                if seq is not None:
                    out[final]["X"].append(seq)
                    out[final]["vid"].append(f"jester_{vid}")

    def arr(s):
        X = np.array(out[s]["X"], np.float32) if out[s]["X"] else np.zeros((0, vf.SEQ_LEN, vf.FEAT), np.float32)
        return X, np.array(out[s]["vid"], dtype=str)

    Xtr, vtr = arr("train")
    Xva, vva = arr("val")
    Xte, vte = arr("test")
    np.savez_compressed(a.out, X_train=Xtr, vid_train=vtr, X_val=Xva, vid_val=vva, X_test=Xte, vid_test=vte)
    print(f"\nno_sign sequences: train {len(Xtr)} | val {len(Xva)} | test {len(Xte)}")
    print(f"Wrote {a.out}")
    if len(Xtr) == 0:
        sys.exit("No training sequences were built. Check --vsl-root and --vocab.")


if __name__ == "__main__":
    main()
