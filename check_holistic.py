#!/usr/bin/env python3
"""
check_holistic.py -- check the v2 body and face points on real clips before the full build.

    python check_holistic.py --root merged_full --n 20

Reports (in .venv-train):
  pose / face / left hand / right hand found, as a share of sampled frames
  order check: forehead above nose, nose above chin, upper lip above lower lip
  per-word and per-clip face-miss counts, so you can see whether misses cluster in certain clips or words

Outputs in --out:
  summary.json          the rates above
  per_clip.csv          one row per clip: word, frames checked, face found, order ok
  montage_all.jpg       eight sample frames
  montage_face_missing.jpg   frames where no face was found (up to 16)
  montage_order_failed.jpg   frames where the face was found but the order check failed (up to 16)

Labels: only the points that matter for touch signs are labelled (forehead, nose, chin, lips, eye
corners, mouth corners). Every face point is drawn as a dot, so the labels no longer overlap.
"""
import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import mediapipe as mp

import vsl_features_v2 as v2

LABELLED = ["forehead", "nose", "chin", "lip_up", "lip_lo", "eye_out_l", "eye_out_r", "mouth_l", "mouth_r"]


def sharpness(bgr):
    """Variance of the Laplacian: low values mean a blurred or very soft image."""
    return float(cv2.Laplacian(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())


def order_ok(lm, tol):
    """Forehead above nose above chin, and the upper lip above the lower lip.
    The lip test allows a closed mouth: the lips may be level within tol of the face height."""
    y = {k: lm[v2.FACE_IDX[k]].y for k in ("forehead", "nose", "chin", "lip_up", "lip_lo")}
    face_h = max(y["chin"] - y["forehead"], 1e-6)
    return (y["forehead"] < y["nose"] < y["chin"]) and (y["lip_up"] < y["lip_lo"] + tol * face_h)


def draw_frame(bgr, res, W, H):
    """Draw every face point as a dot, label only the key ones, and mark pose and hands."""
    out = bgr.copy()
    if res.face_landmarks is not None:
        lm = res.face_landmarks.landmark
        for name, idx in v2.FACE_IDX.items():
            p = (int(lm[idx].x * W), int(lm[idx].y * H))
            cv2.circle(out, p, 3, (0, 0, 255), -1)
            if name in LABELLED:
                cv2.putText(out, name, (p[0] + 6, p[1] + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)
    if res.pose_landmarks is not None:
        pl = res.pose_landmarks.landmark
        for k in (v2.P_SH_L, v2.P_SH_R, v2.P_EL_L, v2.P_EL_R):
            cv2.circle(out, (int(pl[k].x * W), int(pl[k].y * H)), 5, (255, 0, 0), -1)
    for hl in (res.left_hand_landmarks, res.right_hand_landmarks):
        if hl is not None:
            cv2.circle(out, (int(hl.landmark[0].x * W), int(hl.landmark[0].y * H)), 5, (0, 255, 0), -1)
    return out


def montage(images, path, cols=4, cell=320):
    if not images:
        return False
    tiles = [cv2.resize(im, (cell, cell), interpolation=cv2.INTER_AREA) for im in images]
    while len(tiles) % cols:
        tiles.append(np.zeros((cell, cell, 3), np.uint8))
    rows = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
    cv2.imwrite(str(path), np.vstack(rows))
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="merged")
    ap.add_argument("--n", type=int, default=20, help="clips to check")
    ap.add_argument("--frames-per-clip", type=int, default=3)
    ap.add_argument("--out", default="holistic_check")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--max-saved", type=int, default=16, help="failed frames saved per montage")
    ap.add_argument("--lip-tol", type=float, default=0.03,
                    help="closed-mouth tolerance as a share of face height (0 = strict)")
    ap.add_argument("--blur-thr", type=float, default=200.0,
                    help="clips whose median sharpness is below this are counted as blurred (calibrate it)")
    a = ap.parse_args()

    clips = []
    for wd in sorted((Path(a.root) / "train").iterdir()):
        if wd.is_dir():
            clips += [(wd.name, p) for p in sorted(wd.iterdir()) if p.suffix.lower() == ".mp4"]
    random.Random(a.seed).shuffle(clips)
    clips = clips[: a.n]
    if not clips:
        raise SystemExit(f"No train clips found under {a.root}/train")

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    hol = mp.solutions.holistic.Holistic(static_image_mode=True, model_complexity=1,
                                         refine_face_landmarks=True, min_detection_confidence=0.5)
    st = dict(frames=0, pose=0, face=0, left=0, right=0, order_ok=0, order_checked=0)
    per_clip = []
    all_tiles, miss_tiles, order_tiles = [], [], []
    for gloss, path in clips:
        frames = v2.clip_frames(path)
        if not frames:
            continue
        idx = np.linspace(0, len(frames) - 1, min(a.frames_per_clip, len(frames))).round().astype(int)
        c_frames = c_face = c_order_ok = c_order_n = 0
        for i in idx:
            bgr = frames[i]
            H, W = bgr.shape[:2]
            res = hol.process(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            st["frames"] += 1
            c_frames += 1
            st["pose"] += res.pose_landmarks is not None
            st["left"] += res.left_hand_landmarks is not None
            st["right"] += res.right_hand_landmarks is not None
            drawn = draw_frame(bgr, res, W, H)
            if res.face_landmarks is None:
                if len(miss_tiles) < a.max_saved:
                    cv2.putText(drawn, f"NO FACE  {gloss}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                    miss_tiles.append(drawn)
            else:
                st["face"] += 1
                c_face += 1
                lm = res.face_landmarks.landmark
                st["order_checked"] += 1
                c_order_n += 1
                ok = order_ok(lm, a.lip_tol)
                if ok:
                    st["order_ok"] += 1
                    c_order_ok += 1
                elif len(order_tiles) < a.max_saved:
                    cv2.putText(drawn, f"ORDER FAILED  {gloss}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)
                    order_tiles.append(drawn)
            if len(all_tiles) < 8:
                all_tiles.append(drawn)
        sharp = float(np.median([sharpness(f) for f in frames[::max(1, len(frames) // 8)]]))
        per_clip.append(dict(gloss=gloss, clip=path.name, frames=c_frames, face_found=c_face,
                             order_ok=c_order_ok, order_checked=c_order_n, sharpness=round(sharp, 1),
                             blurred=int(sharp < a.blur_thr)))
    hol.close()

    if st["frames"] == 0:
        raise SystemExit("No frames could be read.")

    montage(all_tiles, out / "montage_all.jpg")
    montage(miss_tiles, out / "montage_face_missing.jpg")
    montage(order_tiles, out / "montage_order_failed.jpg")

    with open(out / "per_clip.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(per_clip[0].keys()))
        w.writeheader()
        w.writerows(per_clip)

    f_total = st["frames"]
    summary = dict(
        frames_checked=f_total,
        pose_found=round(st["pose"] / f_total, 3),
        face_found=round(st["face"] / f_total, 3),
        left_hand_found=round(st["left"] / f_total, 3),
        right_hand_found=round(st["right"] / f_total, 3),
        order_check=round(st["order_ok"] / max(st["order_checked"], 1), 3),
        clips_with_any_face_miss=sum(1 for r in per_clip if r["face_found"] < r["frames"]),
        clips_checked=len(per_clip),
        lip_tolerance=a.lip_tol,
        blur_threshold=a.blur_thr,
        clips_blurred=sum(r["blurred"] for r in per_clip),
        sharpness_median=round(float(np.median([r["sharpness"] for r in per_clip])), 1),
    )
    by_word = defaultdict(lambda: [0, 0])
    for r in per_clip:
        by_word[r["gloss"]][0] += r["frames"]
        by_word[r["gloss"]][1] += r["face_found"]
    worst = sorted(((round(1 - face / fr, 2), w, fr) for w, (fr, face) in by_word.items() if fr), reverse=True)[:5]
    summary["words_with_most_face_misses"] = [dict(word=w, face_miss_share=m, frames=fr) for m, w, fr in worst]

    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    ok = summary["face_found"] >= 0.9 and summary["order_check"] >= 0.9
    print("\nFACE POINTS OK" if ok else "\nNOT OK: look at montage_face_missing.jpg and per_clip.csv")
    print(f"Saved in {out}: montage_all.jpg, montage_face_missing.jpg, montage_order_failed.jpg, per_clip.csv")


if __name__ == "__main__":
    main()
