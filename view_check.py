#!/usr/bin/env python3
"""
view_check.py -- how often is the signer turned to the side?

    python view_check.py --root datasets/data/vsl_v2/raw/raw/online_sourced --out view_report

For each video, samples frames and runs MediaPipe Pose. A front-facing signer has wide shoulders
relative to the torso; a side-on signer has narrow shoulders. The ratio below measures that:

    ratio = |left_shoulder.x - right_shoulder.x| (in pixels) / torso height (in pixels)

A frame is labelled SIDE when ratio < --side-thr. Frames with no reliable pose are counted separately.
Calibrate --side-thr with the histogram in the output: front and side should show two separate humps.

Outputs (in --out):
  video_view.csv      per video: side share, frames used, mostly_side flag
  word_view.csv       per word (and split): share of videos mostly side, mean side share
  ratio_hist.png      distribution of the shoulder/torso ratio (use it to set --side-thr)
  summary.json
"""
import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import cv2
import numpy as np
import pandas as pd
from tqdm.auto import tqdm

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
VID_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
L_SH, R_SH, L_HIP, R_HIP = 11, 12, 23, 24


def shoulder_torso_ratio(lm, W, H, vis_thr=0.5):
    """lm: list of landmarks (normalised x, y, visibility). Returns ratio or None."""
    pts = {i: lm[i] for i in (L_SH, R_SH, L_HIP, R_HIP)}
    if any(p.visibility < vis_thr for p in pts.values()):
        return None
    sh_w = abs(pts[L_SH].x - pts[R_SH].x) * W
    sh_y = (pts[L_SH].y + pts[R_SH].y) / 2 * H
    hip_y = (pts[L_HIP].y + pts[R_HIP].y) / 2 * H
    torso = abs(hip_y - sh_y)
    if torso < 1e-6:
        return None
    return float(sh_w / torso)


class PoseRatio:
    def __init__(self):
        import mediapipe as mp
        self.pose = mp.solutions.pose.Pose(static_image_mode=True, model_complexity=1,
                                           min_detection_confidence=0.5)

    def __call__(self, bgr):
        H, W = bgr.shape[:2]
        res = self.pose.process(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        if not res.pose_landmarks:
            return None
        return shoulder_torso_ratio(res.pose_landmarks.landmark, W, H)


def sample_frames(entry, k):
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
    cap.release()
    return frames


def entries_of(word_dir):
    out = []
    for e in sorted(word_dir.iterdir()):
        if e.is_file() and e.suffix.lower() in VID_EXTS:
            out.append(("video", e, None))
        elif e.is_dir():
            imgs = sorted(p for p in e.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS)
            if imgs:
                out.append(("frames", e, imgs))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="folder with train/ and test/ (word folders inside)")
    ap.add_argument("--out", default="view_report")
    ap.add_argument("--frames-per-video", type=int, default=16)
    ap.add_argument("--side-thr", type=float, default=0.45,
                    help="ratio below this = side-on. Check the histogram and adjust.")
    ap.add_argument("--mostly-side", type=float, default=0.5, help="video is 'mostly side' above this side share")
    ap.add_argument("--limit-words", type=int, default=0, help="only the first N words per split (quick try)")
    a = ap.parse_args()

    root = Path(a.root)
    if not (root / "train").exists() and not (root / "test").exists():
        sys.exit(f"Not found: {root} (expected train/ and/or test/ inside)")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pose = PoseRatio()

    rows, ratios_all = [], []
    for split in ["train", "test"]:
        base = root / split
        if not base.exists():
            continue
        words = sorted(p for p in base.iterdir() if p.is_dir())
        if a.limit_words:
            words = words[: a.limit_words]
        for wd in tqdm(words, desc=f"{split} words"):
            for entry in entries_of(wd):
                frames = sample_frames(entry, a.frames_per_video)
                rs = [r for r in (pose(f) for f in frames if f is not None) if r is not None]
                n_frames = len(frames)
                if not rs:
                    rows.append(dict(split=split, word=wd.name, video=entry[1].name, frames=n_frames,
                                     pose_ok=0, side_share=None, mostly_side=None, median_ratio=None))
                    continue
                ratios_all += rs
                side = float(np.mean([r < a.side_thr for r in rs]))
                rows.append(dict(split=split, word=wd.name, video=entry[1].name, frames=n_frames,
                                 pose_ok=len(rs), side_share=round(side, 3),
                                 mostly_side=bool(side > a.mostly_side), median_ratio=round(float(np.median(rs)), 3)))

    vid = pd.DataFrame(rows)
    vid.to_csv(out / "video_view.csv", index=False)
    ok = vid[vid.pose_ok > 0]
    wv = (ok.groupby(["split", "word"])
            .agg(videos=("video", "count"), mean_side_share=("side_share", "mean"),
                 mostly_side_videos=("mostly_side", "sum")).reset_index())
    wv.to_csv(out / "word_view.csv", index=False)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if ratios_all:
        plt.figure(figsize=(7, 4))
        plt.hist(ratios_all, bins=60, color="#4a7bb7")
        plt.axvline(a.side_thr, color="red", ls="--", label=f"side threshold {a.side_thr}")
        plt.xlabel("shoulder width / torso height"); plt.ylabel("frames")
        plt.title("front vs side: two humps = good threshold"); plt.legend()
        plt.tight_layout(); plt.savefig(out / "ratio_hist.png", dpi=110); plt.close()

    total = len(vid)
    no_pose = int((vid.pose_ok == 0).sum())
    summary = dict(videos=total, videos_without_pose=no_pose,
                   share_videos_without_pose=round(no_pose / max(total, 1), 3),
                   side_thr=a.side_thr,
                   mean_side_share=round(float(ok.side_share.mean()), 3) if len(ok) else None,
                   videos_mostly_side=int(ok.mostly_side.sum()) if len(ok) else 0,
                   share_videos_mostly_side=round(float(ok.mostly_side.mean()), 3) if len(ok) else None,
                   words_with_any_side_video=int((wv.mostly_side_videos > 0).sum()) if len(wv) else 0)
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== view check ===")
    print(f"videos: {total} | no reliable pose: {no_pose} ({summary['share_videos_without_pose'] * 100:.1f}%)")
    if len(ok):
        print(f"mean side-on share of frames: {summary['mean_side_share'] * 100:.1f}%")
        print(f"videos mostly side-on (> {a.mostly_side * 100:.0f}% of frames): {summary['videos_mostly_side']} "
              f"({summary['share_videos_mostly_side'] * 100:.1f}%)")
    print(f"words with at least one mostly side-on video: {summary['words_with_any_side_video']}")
    print(f"\nFiles: {out / 'video_view.csv'}, {out / 'word_view.csv'}, {out / 'ratio_hist.png'}")
    print("Open ratio_hist.png. If there is no clear gap, adjust --side-thr before trusting the shares.")


if __name__ == "__main__":
    main()
