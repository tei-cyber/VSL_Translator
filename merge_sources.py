#!/usr/bin/env python3
"""
merge_sources.py -- merge ViSign and VSL400 (front view) into one signer-held-out dataset.

    python merge_sources.py \
        --visign datasets/data/visign/dataset/train \
        --vsl400 datasets/data/vsl_v2/raw/raw/VSL400 --parts Part_1 \
        --out merged

Steps
  1. Collect clips. ViSign: every video in its word folders (100 words). VSL400: front-view clips whose
     gloss is one of the ViSign words, read from <part>/split_1/front_view.json (video_id, gloss, signer_id).
  2. Remove exact duplicate clips across the two sources (file hash). ViSign is kept over VSL400.
  3. Identify signers.
       VSL400  -> signer_id from its JSON (5 signers in Part_1).
       ViSign  -> face clustering (same method as cluster_signers.py), then each ViSign cluster is matched
                  to the nearest VSL400 signer by face. A match means the same person, so they share one identity.
  4. Split by identity (never by clip): test = whole identities until ~--test-frac of clips, extended until
     every word has at least --min-test-per-word test clips; validation = whole identities, ~--val-frac,
     never taking the last training identity of a word; the rest is train.
  5. Write merged/train/<word>/ and merged/test/<word>/ folders of symlinks (validation clips sit in train/
     and are marked val in split.csv), plus split.csv, dedupe.csv, noface.csv, summary.json.

Outputs are read by prepare_vsl_sequences.py --root merged --split-csv merged/split.csv
and build_no_sign.py --vsl-root merged --split-csv merged/split.csv.
"""
import argparse
import csv
import hashlib
import json
import os
import random
import re
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path

import numpy as np
from tqdm.auto import tqdm

import cluster_signers as C

VID_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


def norm(s):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", str(s)).strip().lower())


def md5_file(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ----------------------------------------------------------------------------- 1) collect
def collect(args):
    vis_root = Path(args.visign)
    vocab = {}                                      # normalised name -> ViSign folder name (the 100 words)
    clips = []
    for wd in sorted(p for p in vis_root.iterdir() if p.is_dir()):
        vocab[norm(wd.name)] = wd.name
        for f in sorted(wd.iterdir()):
            if f.is_file() and f.suffix.lower() in VID_EXTS:
                clips.append(dict(source="visign", gloss=wd.name, path=f, identity=None, key=f.stem))
    n_vis = len(clips)

    skipped_word, missing_file, signer_conflicts = 0, 0, 0
    vsl_root = Path(args.vsl400)
    seen_signer = {}                                # (part, video_id) -> signer, to check the views agree
    for part in args.parts:
        base = vsl_root / part / "split_1"
        for view in args.views:                     # front_view, left_view, right_view
            meta = json.loads((base / f"{view}.json").read_text(encoding="utf-8"))
            for e in meta:
                g = norm(e["gloss"])
                if g not in vocab:
                    skipped_word += 1
                    continue
                vid = str(e["video_id"])
                p = base / view / f"{vid}.mp4"
                if not p.exists():
                    missing_file += 1
                    continue
                sig = str(e["signer_id"])
                k = (part, vid)
                if k in seen_signer and seen_signer[k] != sig:
                    signer_conflicts += 1           # same video id, different signer in another view
                seen_signer.setdefault(k, sig)
                clips.append(dict(source="vsl400", gloss=vocab[g], path=p,
                                  identity=f"vsl400_s{sig}", key=f"{part}_{view}_{vid}"))
    if signer_conflicts:
        print(f"WARNING: {signer_conflicts} video ids have a different signer in another view. "
              "Check the JSON files before trusting the split.")
    print(f"collected: ViSign {n_vis} | VSL400 {len(clips) - n_vis} "
          f"(skipped, word not in ViSign: {skipped_word}; missing file: {missing_file})")
    return clips


# ----------------------------------------------------------------------------- 2) de-duplicate
def dedupe(clips):
    seen, kept, dropped = {}, [], []
    for c in tqdm(clips, desc="hashing"):
        c["md5"] = md5_file(c["path"])
        if c["md5"] in seen:
            dropped.append(dict(dropped=c["source"], dropped_path=str(c["path"]), kept_source=seen[c["md5"]]["source"],
                                kept_path=str(seen[c["md5"]]["path"]), gloss=c["gloss"]))
        else:
            seen[c["md5"]] = c
            kept.append(c)
    print(f"duplicates removed: {len(dropped)} | kept {len(kept)}")
    return kept, dropped


# ----------------------------------------------------------------------------- 3) identities
def identify(clips, args):
    embedder = C.FaceEmbedder(root_dir=args.model_home)
    vis = [c for c in clips if c["source"] == "visign"]
    vsl = [c for c in clips if c["source"] == "vsl400"]

    # ViSign: one face embedding per clip, then cluster
    vis_emb, vis_ok, noface = [], [], []
    for c in tqdm(vis, desc="faces visign"):
        info = C.video_face(("video", c["path"], None), embedder, args.frames_per_video,
                            args.min_det, args.min_px, args.upscale)
        if info is None:
            noface.append(c)
        else:
            c["emb"] = info["emb"]
            vis_ok.append(c)
            vis_emb.append(info["emb"])
    print(f"ViSign clips with a face: {len(vis_ok)} | without: {len(noface)}")
    labels = C.cluster(vis_emb, args.cluster_thresh) if vis_emb else []
    for c, l in zip(vis_ok, labels):
        c["identity"] = f"visign_c{int(l):03d}"

    # VSL400 signers: centroid from a sample of their clips
    by_vsl = defaultdict(list)
    for c in vsl:
        by_vsl[c["identity"]].append(c)
    rng = random.Random(args.seed)
    centroid = {}
    for ident, items in by_vsl.items():
        sample = rng.sample(items, min(args.vsl400_per_identity, len(items)))
        embs = []
        for c in sample:
            info = C.video_face(("video", c["path"], None), embedder, args.frames_per_video,
                                args.min_det, args.min_px, args.upscale)
            if info is not None:
                embs.append(info["emb"])
        if embs:
            m = np.mean(np.stack(embs), axis=0)
            centroid[ident] = m / (np.linalg.norm(m) + 1e-9)
        print(f"  {ident}: {len(items)} clips, centroid from {len(embs)} faces")

    # match each ViSign cluster to the nearest VSL400 signer (same face -> same identity)
    cluster_ids = sorted({c["identity"] for c in vis_ok})
    matches = {}
    for cid in cluster_ids:
        embs = [c["emb"] for c in vis_ok if c["identity"] == cid]
        m = np.mean(np.stack(embs), axis=0)
        m /= np.linalg.norm(m) + 1e-9
        best, best_d = None, 9.0
        for ident, cen in centroid.items():
            d = 1.0 - float(np.dot(m, cen))
            if d < best_d:
                best, best_d = ident, d
        if best is not None and best_d <= args.match_thresh:
            matches[cid] = (best, best_d)
            for c in vis_ok:
                if c["identity"] == cid:
                    c["identity"] = best
    print(f"ViSign clusters: {len(cluster_ids)} | matched to a VSL400 signer: {len(matches)}")
    for cid, (ident, d) in matches.items():
        print(f"  {cid} = {ident} (distance {d:.3f})")
    for c in noface:
        c["identity"] = None
    return vis_ok + vsl, noface, matches


# ----------------------------------------------------------------------------- 4) split by identity
def choose_split(clips, args):
    ids = defaultdict(list)
    for i, c in enumerate(clips):
        ids[c["identity"]].append(i)
    order = list(ids)
    random.Random(args.seed).shuffle(order)
    total = len(clips)

    test = set()
    got = 0
    for ident in order:
        if got >= args.test_frac * total:
            break
        test.add(ident)
        got += len(ids[ident])

    words = sorted({c["gloss"] for c in clips})

    def test_count(word):
        return sum(1 for ident in test for i in ids[ident] if clips[i]["gloss"] == word)

    def test_size():
        return sum(len(ids[i]) for i in test)

    def word_keeps_training(word, extra):
        """True if, after adding `extra` to test, the word still has at least one identity in training."""
        trial = test | {extra}
        return any(ident not in trial and any(clips[i]["gloss"] == word for i in ids[ident]) for ident in order)

    for word in words:                                # try to give every word test clips, within limits
        while test_count(word) < args.min_test_per_word:
            cands = [ident for ident in order if ident not in test
                     and any(clips[i]["gloss"] == word for i in ids[ident])
                     and word_keeps_training(word, ident)
                     and test_size() + len(ids[ident]) <= args.max_test_frac * total]
            if not cands:
                break
            best = max(cands, key=lambda ident: sum(clips[i]["gloss"] == word for i in ids[ident]))
            test.add(best)

    val, got = set(), 0
    def train_has_every_word(exclude):
        left = defaultdict(int)
        for ident in order:
            if ident in test or ident in exclude:
                continue
            for i in ids[ident]:
                left[clips[i]["gloss"]] += 1
        return all(left[w] > 0 for w in words)

    for ident in order:
        if ident in test:
            continue
        if got >= args.val_frac * total:
            break
        if not train_has_every_word(val | {ident}):
            continue                                  # would leave a word with no training clip
        val.add(ident)
        got += len(ids[ident])

    split_of = {}
    for ident, idxs in ids.items():
        s = "test" if ident in test else ("val" if ident in val else "train")
        for i in idxs:
            split_of[i] = s
    return split_of


# ----------------------------------------------------------------------------- 5) write
def write(clips, split_of, dropped, noface, args):
    out = Path(args.out)
    if out.exists():
        import shutil
        shutil.rmtree(out)
    rows = []
    used = defaultdict(int)
    for i, c in enumerate(clips):
        s = split_of[i]
        folder = "test" if s == "test" else "train"
        name = f"{c['source']}_{c['key']}"
        used[(folder, c["gloss"], name)] += 1
        if used[(folder, c["gloss"], name)] > 1:      # keep names unique inside a word folder
            name = f"{name}_{used[(folder, c['gloss'], name)]}"
        d = out / folder / c["gloss"]
        d.mkdir(parents=True, exist_ok=True)
        link = d / f"{name}.mp4"
        os.symlink(os.path.abspath(c["path"]), link)
        rows.append(dict(rel_path=f"{folder}/{c['gloss']}/{name}.mp4", split=s, identity=c["identity"],
                         source=c["source"], gloss=c["gloss"], md5=c["md5"]))

    with open(out / "split.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    with open(out / "dedupe.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["dropped", "dropped_path", "kept_source", "kept_path", "gloss"])
        w.writeheader(); w.writerows(dropped)
    with open(out / "noface.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["path", "gloss"])
        w.writerows([[str(c["path"]), c["gloss"]] for c in noface])
    return rows


def report(rows, clips, args, matches):
    summ = {}
    for s in ["train", "val", "test"]:
        r = [x for x in rows if x["split"] == s]
        summ[s] = dict(clips=len(r), identities=len({x["identity"] for x in r}))
    words = sorted({r["gloss"] for r in rows})
    tr = defaultdict(int); te = defaultdict(int)
    for r in rows:
        if r["split"] in ("train", "val"):
            tr[r["gloss"]] += 1
        else:
            te[r["gloss"]] += 1
    summ["words"] = len(words)
    summ["words_without_train"] = [w for w in words if tr[w] == 0]
    summ["words_without_test"] = [w for w in words if te[w] == 0]
    summ["train_per_word_min_median"] = [min(tr.values()) if tr else 0, int(np.median(list(tr.values())))]
    summ["test_per_word_min_median"] = [min(te.values()) if te else 0, int(np.median(list(te.values())))]
    summ["cross_source_matches"] = {k: [v[0], round(v[1], 3)] for k, v in matches.items()}
    summ["by_source"] = {s: sum(1 for c in clips if c["source"] == s) for s in ["visign", "vsl400"]}
    Path(args.out, "summary.json").write_text(json.dumps(summ, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in summ.items() if k != "cross_source_matches"}, indent=2, ensure_ascii=False))
    if summ["words_without_train"]:
        print("WARNING: words with no training clip:", summ["words_without_train"])
    if summ["words_without_test"]:
        print("WARNING: words with no test clip:", summ["words_without_test"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--visign", required=True, help="ViSign train folder (100 word folders)")
    ap.add_argument("--vsl400", required=True, help="VSL400 folder that contains Part_N/split_1/")
    ap.add_argument("--parts", nargs="+", default=["Part_1"], help="VSL400 parts, e.g. Part_1 Part_2")
    ap.add_argument("--views", nargs="+", default=["front_view"],
                    help="camera views to use: front_view left_view right_view (default front only)")
    ap.add_argument("--out", default="merged")
    ap.add_argument("--frames-per-video", type=int, default=4)
    ap.add_argument("--min-det", type=float, default=0.6)
    ap.add_argument("--min-px", type=int, default=60)
    ap.add_argument("--upscale", type=int, default=4)
    ap.add_argument("--cluster-thresh", type=float, default=0.6, help="ViSign clustering: cosine distance for same person")
    ap.add_argument("--match-thresh", type=float, default=0.5, help="ViSign cluster <-> VSL400 signer: max distance to match")
    ap.add_argument("--vsl400-per-identity", type=int, default=20, help="clips per VSL400 signer used for its face centroid")
    ap.add_argument("--test-frac", type=float, default=0.20)
    ap.add_argument("--val-frac", type=float, default=0.10)
    ap.add_argument("--min-test-per-word", type=int, default=3)
    ap.add_argument("--max-test-frac", type=float, default=0.30,
                    help="the test set may not grow past this share of clips when giving words test clips")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--model-home", default=None)
    a = ap.parse_args()

    clips = collect(a)
    clips, dropped = dedupe(clips)
    clips, noface, matches = identify(clips, a)
    split_of = choose_split(clips, a)
    rows = write(clips, split_of, dropped, noface, a)
    report(rows, clips, a, matches)
    print(f"\nWrote {a.out}/train, {a.out}/test, split.csv, dedupe.csv, noface.csv, summary.json")
    print("Check summary.json: every word should have train and test clips, and the cross-source matches should look right.")


if __name__ == "__main__":
    main()
