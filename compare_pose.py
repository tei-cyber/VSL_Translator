#!/usr/bin/env python3
"""
compare_pose.py -- MediaPipe Pose vs YOLO11-pose vs AlphaPose on your hand-labelled side-view frames.

    python compare_pose.py --eval pose_eval --yolo yolo11x-pose.pt
    python compare_pose.py --eval pose_eval --yolo yolo11x-pose.pt --alphapose pose_eval/alphapose/results.json

Any subset works: MediaPipe always runs; --yolo runs YOLO11-pose on the frames; --alphapose reads
AlphaPose results.json for the same frames (AlphaPose runs in its own environment).

Inputs
  pose_eval/labels.csv        your clicks (from make_pose_eval.py annotate)
  pose_eval/frames/           the frames

Metric
  Error = distance between a detector's joint and your click, divided by the image height.
  PCK@0.05 = share of joints within 5% of the picture height. A missing point counts as a miss.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

JOINTS = ["l_shoulder", "r_shoulder", "l_elbow", "r_elbow"]
MP_IDX = {"l_shoulder": 11, "r_shoulder": 12, "l_elbow": 13, "r_elbow": 14}      # MediaPipe Pose
COCO_IDX = {"l_shoulder": 5, "r_shoulder": 6, "l_elbow": 7, "r_elbow": 8}        # COCO 17 (YOLO11-pose, AlphaPose)


def mediapipe_points(frames_dir, names):
    import mediapipe as mp
    out = {}
    with mp.solutions.pose.Pose(static_image_mode=True, model_complexity=1) as pose:
        for name in names:
            img = cv2.imread(str(Path(frames_dir) / name))
            if img is None:
                out[name] = None
                continue
            H, W = img.shape[:2]
            res = pose.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            if not res.pose_landmarks:
                out[name] = None
                continue
            lm = res.pose_landmarks.landmark
            out[name] = {j: (lm[MP_IDX[j]].x * W, lm[MP_IDX[j]].y * H) for j in JOINTS}
    return out


def yolo_points(frames_dir, names, weights, kp_conf):
    """YOLO11-pose on each frame. Keeps the most confident person. Returns {frame: {joint: (x_px, y_px) | None}}."""
    from ultralytics import YOLO
    model = YOLO(weights)
    out = {}
    for name in names:
        img = cv2.imread(str(Path(frames_dir) / name))
        if img is None:
            out[name] = None
            continue
        res = model(img, verbose=False)[0]
        if res.keypoints is None or len(res.keypoints) == 0:
            out[name] = None
            continue
        i = int(np.argmax(res.boxes.conf.cpu().numpy()))
        xy = res.keypoints.xy[i].cpu().numpy()
        kc = res.keypoints.conf[i].cpu().numpy() if res.keypoints.conf is not None else np.ones(len(xy))
        out[name] = {j: (float(xy[COCO_IDX[j], 0]), float(xy[COCO_IDX[j], 1])) if kc[COCO_IDX[j]] >= kp_conf else None
                     for j in JOINTS}
    return out


def alphapose_points(results_json):
    """AlphaPose output -> {frame: {joint: (x_px, y_px) | None}}. Keeps the highest-score person per image."""
    data = json.loads(Path(results_json).read_text(encoding="utf-8"))
    best = {}
    for det in data:
        name = Path(str(det["image_id"])).name
        if name not in best or det.get("score", 0) > best[name].get("score", 0):
            best[name] = det
    out = {}
    for name, det in best.items():
        kp = np.array(det["keypoints"], dtype=float).reshape(-1, 3)
        out[name] = {j: (kp[COCO_IDX[j], 0], kp[COCO_IDX[j], 1]) if kp[COCO_IDX[j], 2] > 0 else None
                     for j in JOINTS}
    return out


def errors(preds, labels):
    rows = []
    for _, r in labels.iterrows():
        W, H = r["img_w"], r["img_h"]
        p = preds.get(r["frame"])
        for j in JOINTS:
            gx, gy = r[f"{j}_x"] * W, r[f"{j}_y"] * H
            pt = p.get(j) if p else None
            err = np.nan if pt is None else float(np.hypot(pt[0] - gx, pt[1] - gy) / H)
            rows.append(dict(frame=r["frame"], joint=j, err=err))
    return pd.DataFrame(rows)


def summarise(df, thr):
    out = {}
    for j in JOINTS + ["all"]:
        d = df if j == "all" else df[df.joint == j]
        found = d.err.notna()
        out[j] = dict(
            detected=round(float(found.mean()), 3),
            median_err=round(float(d.err.median()), 4) if found.any() else None,
            mean_err=round(float(d.err.mean()), 4) if found.any() else None,
            pck=round(float((d.err <= thr).mean()), 3),
        )
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval", default="pose_eval")
    ap.add_argument("--yolo", default=None, help="YOLO11-pose weights, e.g. yolo11x-pose.pt (downloads once)")
    ap.add_argument("--yolo-kp-conf", type=float, default=0.3, help="YOLO keypoint confidence below this = missing")
    ap.add_argument("--alphapose", default=None, help="AlphaPose results.json for the same frames")
    ap.add_argument("--pck-thr", type=float, default=0.05, help="PCK threshold as share of image height")
    a = ap.parse_args()

    ev = Path(a.eval)
    labels = pd.read_csv(ev / "labels.csv")
    if len(labels) == 0:
        sys.exit("labels.csv is empty. Run make_pose_eval.py annotate first.")
    names = labels["frame"].tolist()
    print(f"labelled frames: {len(names)}")

    methods = {"mediapipe_pose": mediapipe_points(ev / "frames", names)}
    if a.yolo:
        print(f"running YOLO11-pose ({a.yolo}) ...")
        methods["yolo11_pose"] = yolo_points(ev / "frames", names, a.yolo, a.yolo_kp_conf)
    if a.alphapose:
        ap_pred = alphapose_points(a.alphapose)
        missing = [n for n in names if n not in ap_pred]
        if missing:
            print(f"WARNING: AlphaPose has no output for {len(missing)} frames (counted as misses). "
                  "Check image_id values in results.json.")
        methods["alphapose"] = ap_pred

    res = {}
    for label, pred in methods.items():
        df = errors(pred, labels)
        res[label] = summarise(df, a.pck_thr)
        df.to_csv(ev / f"errors_{label}.csv", index=False)

    names_show = list(methods)
    print(f"\nPCK@{a.pck_thr} (share of joints within {a.pck_thr * 100:.0f}% of the picture height)")
    print(f"{'joint':12s}" + "".join(f"{m:>18s}" for m in names_show))
    for j in JOINTS + ["all"]:
        print(f"{j:12s}" + "".join(f"{res[m][j]['pck']:>18.3f}" for m in names_show))
    print("\nfound (share of joints with a point):")
    print("  " + " | ".join(f"{m} {res[m]['all']['detected']:.3f}" for m in names_show))
    print("\nmedian error (share of image height):")
    print("  " + " | ".join(f"{m} {res[m]['all']['median_err']}" for m in names_show))
    (ev / "pose_compare.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\nWrote {ev / 'pose_compare.json'} and per-method error files.")
    print("Decision rule: pick the simplest method that is within a few PCK points of the best on this side-view set.")


if __name__ == "__main__":
    main()
