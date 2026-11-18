#!/usr/bin/env python3
"""
cluster_signers.py -- recover signer identity from faces, then split by signer.

    python cluster_signers.py --root datasets/data/vsl_v2/raw/raw/online_sourced --out signers

Input layout (online_sourced):
    <root>/train/<gloss>/<video or frame folder>
    <root>/test/<gloss>/<video or frame folder>

What it does
  1. For each video, samples frames and finds the largest reliable face (InsightFace buffalo_l: detector + ArcFace).
  2. Averages the normalised face embeddings of that video -> one 512-number "who is this" vector.
  3. Clusters all videos by face similarity (agglomerative, cosine distance). Each cluster ~ one signer.
  4. Writes montages (one row of faces per cluster) so you can CHECK the clusters before trusting the split.
  5. Proposes a split with NO signer in two splits: whole clusters go to test, then to val, rest to train.

Outputs (in --out):
  video_signers.csv     one row per video: rel_path, folder split, gloss, cluster, face quality, status
  split.csv             rel_path -> train / val / test  (feed this to prepare_vsl_sequences.py --split-csv)
  clusters_summary.json cluster sizes, cross-split leakage in the ORIGINAL folder split
  check/cluster_XXX.jpg montage of faces per cluster  <- look at these

Thresholds to watch
  --cluster-thresh   cosine distance for "same person" (smaller = stricter, more clusters)
  --min-cluster      clusters smaller than this are flagged as suspicious
"""
import argparse
import csv
import hashlib
import json
import os
import random
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import cv2
import numpy as np
from tqdm.auto import tqdm

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
VID_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


# ----------------------------------------------------------------------------- face model
class FaceEmbedder:
    def __init__(self, model_name="buffalo_l", det_size=640, root_dir=None):
        if root_dir:
            os.environ.setdefault("INSIGHTFACE_HOME", root_dir)
        from insightface.app import FaceAnalysis
        import onnxruntime as ort
        # use the NVIDIA GPU when onnxruntime-gpu can see it, otherwise the CPU
        avail = ort.get_available_providers()
        use_gpu = "CUDAExecutionProvider" in avail
        providers = (["CUDAExecutionProvider"] if use_gpu else []) + ["CPUExecutionProvider"]
        self.app = FaceAnalysis(name=model_name, providers=providers)
        self.app.prepare(ctx_id=0 if use_gpu else -1, det_size=(det_size, det_size))
        print(f"face model on: {'GPU (CUDA)' if use_gpu else 'CPU'}  (providers: {avail})")

    def best_face(self, bgr, min_det=0.6, min_px=60):
        """Largest confident face in the frame -> (embedding 512 normalised, det_score, face_px, crop) or None."""
        faces = [f for f in self.app.get(bgr) if f.det_score >= min_det]
        if not faces:
            return None
        f = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
        x0, y0, x1, y1 = [int(round(v)) for v in f.bbox]
        px = min(x1 - x0, y1 - y0)
        if px < min_px:
            return None
        emb = f.normed_embedding.astype(np.float32)
        pad = int(0.25 * px)
        h, w = bgr.shape[:2]
        crop = bgr[max(0, y0 - pad):min(h, y1 + pad), max(0, x0 - pad):min(w, x1 + pad)]
        return emb, float(f.det_score), px, crop


# ----------------------------------------------------------------------------- video sampling
def word_entries(word_dir):
    """Each entry = one video: a video file or a folder of frames."""
    out = []
    for e in sorted(word_dir.iterdir()):
        if e.is_file() and e.suffix.lower() in VID_EXTS:
            out.append(("video", e, None))
        elif e.is_dir():
            imgs = sorted(p for p in e.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS)
            if imgs:
                out.append(("frames", e, imgs))
    return out


def sample_frames(entry, k):
    """Up to k evenly spaced non-blank BGR frames from a video file or a frame folder (overlays skipped)."""
    import vsl_features as vf
    frames = vf.clip_frames(entry[1])
    if not frames:
        return []
    idx = np.linspace(0, len(frames) - 1, min(k, len(frames))).round().astype(int)
    return [frames[i] for i in np.unique(idx)]


def _old_sample_frames(entry, k):
    kind, path, imgs = entry
    if kind == "frames":
        idx = np.linspace(0, len(imgs) - 1, min(k, len(imgs))).round().astype(int)
        return [cv2.imread(str(imgs[i])) for i in np.unique(idx)]
    cap = cv2.VideoCapture(str(path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []
    if n > 0:
        want = set(np.linspace(0, n - 1, min(k, n)).round().astype(int).tolist())
        i = 0
        while i <= max(want):
            ok, f = cap.read()
            if not ok:
                break
            if i in want:
                frames.append(f)
            i += 1
    else:
        allf = []
        ok, f = cap.read()
        while ok:
            allf.append(f)
            ok, f = cap.read()
        if allf:
            idx = np.linspace(0, len(allf) - 1, min(k, len(allf))).round().astype(int)
            frames = [allf[i] for i in np.unique(idx)]
    cap.release()
    return [f for f in frames if f is not None]


def video_face(entry, embedder, k, min_det, min_px, upscale=1):
    """-> dict with the video's mean embedding and quality, or None if no usable face.
    upscale > 1 enlarges small frames (e.g. 224 px clips) before face detection."""
    embs, dets, pxs, crops = [], [], [], []
    for frame in sample_frames(entry, k):
        if upscale > 1:
            h, w = frame.shape[:2]
            frame = cv2.resize(frame, (w * upscale, h * upscale), interpolation=cv2.INTER_CUBIC)
        r = embedder.best_face(frame, min_det, min_px)
        if r is None:
            continue
        e, d, px, c = r
        embs.append(e); dets.append(d); pxs.append(px); crops.append(c)
    if not embs:
        return None
    mean = np.mean(np.stack(embs), axis=0)
    mean /= np.linalg.norm(mean) + 1e-9
    best = int(np.argmax(dets))
    return dict(emb=mean, n_faces=len(embs), det=float(np.mean(dets)), px=int(np.median(pxs)), crop=crops[best])


# ----------------------------------------------------------------------------- clustering
def cluster(embs, thresh):
    from sklearn.cluster import AgglomerativeClustering
    if len(embs) == 1:
        return np.zeros(1, int)
    model = AgglomerativeClustering(n_clusters=None, distance_threshold=thresh,
                                    metric="cosine", linkage="average")
    return model.fit_predict(np.stack(embs))


def propose_split(cluster_of, cluster_sizes, test_frac, val_frac, seed):
    """Whole clusters go to test first, then val, the rest to train. Nobody is in two splits.
    Always leaves at least one cluster for train; val is skipped if there are too few signers."""
    rng = random.Random(seed)
    ids = list(cluster_sizes)
    rng.shuffle(ids)
    total = sum(cluster_sizes.values())
    held_limit = len(ids) - 1                          # never hold out every signer
    assign, got = {}, 0
    for c in ids:                                      # test
        if got >= test_frac * total or len(assign) >= held_limit:
            break
        assign[c] = "test"; got += cluster_sizes[c]
    got_val = 0
    for c in ids:                                      # val
        if c in assign:
            continue
        if got_val >= val_frac * total or len(assign) >= held_limit:
            break
        assign[c] = "val"; got_val += cluster_sizes[c]
    for c in ids:
        assign.setdefault(c, "train")
    return {v: assign[c] for v, c in cluster_of.items()}


def montage(crops, out_path, cell=96):
    if not crops:
        return
    tiles = [cv2.resize(c, (cell, cell), interpolation=cv2.INTER_AREA) for c in crops[:8]]
    while len(tiles) < 8:
        tiles.append(np.zeros((cell, cell, 3), np.uint8))
    cv2.imwrite(str(out_path), np.hstack(tiles))


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="online_sourced folder (contains train/ and test/)")
    ap.add_argument("--out", default="signers")
    ap.add_argument("--frames-per-video", type=int, default=6)
    ap.add_argument("--min-det", type=float, default=0.6, help="face detector confidence")
    ap.add_argument("--min-px", type=int, default=60, help="smallest face side in pixels (after upscaling)")
    ap.add_argument("--upscale", type=int, default=4,
                    help="enlarge frames before face detection (224 px clips have ~36 px faces; 4 gives ~150 px)")
    ap.add_argument("--cluster-thresh", type=float, default=0.6, help="cosine distance for 'same person'")
    ap.add_argument("--min-cluster", type=int, default=5, help="clusters smaller than this are flagged")
    ap.add_argument("--test-frac", type=float, default=0.20)
    ap.add_argument("--val-frac", type=float, default=0.10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--model-home", default=None, help="where insightface stores its model (default: ~/.insightface)")
    ap.add_argument("--embedder", default=None, help=argparse.SUPPRESS)
    a = ap.parse_args()

    root = Path(a.root)
    if not (root / "train").exists():
        sys.exit(f"Not found: {root / 'train'}")
    out = Path(a.out)
    (out / "check").mkdir(parents=True, exist_ok=True)

    embedder = a.embedder or FaceEmbedder(root_dir=a.model_home)

    # 1) one face embedding per video
    records = []
    for split in ["train", "test"]:
        for wd in tqdm(sorted((root / split).iterdir()), desc=f"faces {split}"):
            if not wd.is_dir():
                continue
            for entry in word_entries(wd):
                rel = f"{split}/{wd.name}/{entry[1].name}"
                info = video_face(entry, embedder, a.frames_per_video, a.min_det, a.min_px, a.upscale)
                records.append(dict(rel_path=rel, folder_split=split, gloss=wd.name, info=info))
    usable = [r for r in records if r["info"] is not None]
    print(f"videos {len(records)} | with a usable face {len(usable)} | no face {len(records) - len(usable)}")
    if not usable:
        sys.exit("No usable faces found. Check --min-det / --min-px, or the video crops.")

    # 2) cluster
    embs = [r["info"]["emb"] for r in usable]
    labels = cluster(embs, a.cluster_thresh)
    sizes = {}
    for l in labels:
        sizes[int(l)] = sizes.get(int(l), 0) + 1
    small = [c for c, s in sizes.items() if s < a.min_cluster]
    print(f"clusters: {len(sizes)} | sizes (largest first): {sorted(sizes.values(), reverse=True)[:12]} ...")
    print(f"clusters smaller than {a.min_cluster} videos (check these): {len(small)}")

    # 3) montages for manual check (each cluster: 8 faces from different videos)
    by_cluster = {}
    for r, l in zip(usable, labels):
        by_cluster.setdefault(int(l), []).append(r)
    for c, items in by_cluster.items():
        step = max(1, len(items) // 8)
        montage([it["info"]["crop"] for it in items[::step]], out / "check" / f"cluster_{c:03d}.jpg")

    # 4) proposed split by whole cluster
    cluster_of = {r["rel_path"]: int(l) for r, l in zip(usable, labels)}
    if len(sizes) < 3:
        print(f"WARNING: only {len(sizes)} signer cluster(s). A signer-independent test needs at least 3 "
              "(train / val / test). Check --cluster-thresh before using the split.")
    split_of = propose_split(cluster_of, sizes, a.test_frac, a.val_frac, a.seed)
    held = {c for rel, c in cluster_of.items() if split_of[rel] != "train"}
    if len(held) == 0:
        print("WARNING: no signers held out; the split is not signer-independent.")
    elif len(sizes) - len(held) < 1:
        print("WARNING: all signers ended up held out; lower --test-frac.")

    # 5) leakage in the ORIGINAL folder split: how many test-folder signers also appear in train folder
    fold_train = {int(l) for r, l in zip(usable, labels) if r["folder_split"] == "train"}
    fold_test = {int(l) for r, l in zip(usable, labels) if r["folder_split"] == "test"}
    shared = fold_train & fold_test
    print(f"\nORIGINAL folder split: {len(fold_test)} signer clusters in test, "
          f"{len(shared)} of them ALSO appear in train  -> leakage")

    # 6) words that would lose all training videos under the proposed split
    tr_words = {r["gloss"] for r in usable if split_of[r["rel_path"]] == "train"}
    all_words = {r["gloss"] for r in usable}
    lost = sorted(all_words - tr_words)
    print(f"proposed split: words with no training video left: {len(lost)} {lost[:8]}")

    # 7) write files
    with open(out / "video_signers.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["rel_path", "folder_split", "gloss", "cluster", "n_faces", "det", "face_px", "status"])
        for r in records:
            if r["info"] is None:
                w.writerow([r["rel_path"], r["folder_split"], r["gloss"], "", 0, "", "", "no_face"])
            else:
                c = cluster_of[r["rel_path"]]
                st = "small_cluster" if sizes[c] < a.min_cluster else "ok"
                w.writerow([r["rel_path"], r["folder_split"], r["gloss"], c, r["info"]["n_faces"],
                            round(r["info"]["det"], 3), r["info"]["px"], st])
    with open(out / "split.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["rel_path", "split", "cluster"])
        for rel, s in sorted(split_of.items()):
            w.writerow([rel, s, cluster_of[rel]])
    summary = dict(videos=len(records), usable=len(usable), clusters=len(sizes),
                   cluster_sizes=sorted(sizes.values(), reverse=True), small_clusters=len(small),
                   original_test_clusters=len(fold_test), original_test_clusters_also_in_train=len(shared),
                   words_without_train_after_split=lost,
                   split_counts={s: sum(1 for v in split_of.values() if v == s) for s in ["train", "val", "test"]},
                   cluster_thresh=a.cluster_thresh)
    (out / "clusters_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nsplit counts: {summary['split_counts']}")
    print(f"Wrote {out / 'video_signers.csv'}, {out / 'split.csv'}, {out / 'clusters_summary.json'}")
    print(f"\nNEXT: open {out / 'check'} and confirm each cluster is one person.")
    print("If one person is split across several clusters, raise --cluster-thresh.")
    print("If different people share a cluster, lower --cluster-thresh.")


if __name__ == "__main__":
    main()
