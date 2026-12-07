#!/usr/bin/env python3
"""
Phase 0: Export golden numerical parity test vectors from Python (vsl_features.py + vsl_model_fp16.tflite)
so the Android Kotlin FeatureEngine and LiteRT Conformer can be verified to < 1e-4 before UI work.

Writes:
  android_app/app/src/test/resources/golden_frame_vectors.json  (5 raw landmark frames -> 183-D vec)
  android_app/app/src/test/resources/golden_sequences.json      (10 unseen VSL400 seqs -> gap-filled + fp16 probs)
"""
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

os.environ.pop("WAYLAND_DISPLAY", None)
os.environ.pop("DISPLAY", None)

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import vsl_features as vf
from vsl_main import WordModel

OUT_DIR = ROOT / "android_app" / "app" / "src" / "test" / "resources"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def export_frame_vectors():
    ext = vf.GpuTasksExtractor(
        0.5, tracking=False, crop_hands=False, preset="v3",
        pose_delegate="CPU", face_delegate="CPU", hand_delegate="CPU",
    )
    cap = cv2.VideoCapture(str(ROOT / "datasets/video/video_0002.mp4"))
    frames = []
    for _ in range(120):
        ok, bgr = cap.read()
        if not ok:
            break
        frames.append(bgr)
    cap.release()

    # Pick 5 spread-out frames (mix of hands visible & resting)
    picks = [frames[i] for i in np.linspace(0, len(frames) - 1, 5).round().astype(int)]
    cases = []
    for idx, bgr in enumerate(picks):
        h, w = bgr.shape[:2]
        if w > h:
            x0 = (w - h) // 2
            bgr = np.ascontiguousarray(bgr[:, x0:x0 + h])
        rgb = vf.to_rgb_small(bgr, max_side=480)
        H, W = rgb.shape[:2]
        mp_img = ext._mp.Image(image_format=ext._mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        pr = ext.pose.detect(mp_img)
        fr = ext.face.detect(mp_img)
        hr = ext.hand.detect(mp_img)

        pose_lm = vf._wrap_lm(pr.pose_landmarks[0]) if pr.pose_landmarks else None
        face_lm = vf._wrap_lm(fr.face_landmarks[0]) if fr.face_landmarks else None
        left_lm, right_lm = ext._assign_hands(hr.hand_landmarks, pose_lm, W, H)
        res = SimpleNamespace(
            pose_landmarks=pose_lm, face_landmarks=face_lm,
            left_hand_landmarks=left_lm, right_hand_landmarks=right_lm,
        )
        vec, any_hand = vf.frame_vector(res, W, H)
        info = vf._describe_res(res, {"left": None, "right": None}, 0, W / H, 1.35)

        cases.append({
            "id": idx,
            "width": W,
            "height": H,
            "pose": [[float(p.x), float(p.y), float(getattr(p, "visibility", 1.0))] for p in pose_lm.landmark] if pose_lm else None,
            "face": [[float(p.x), float(p.y)] for p in face_lm.landmark] if face_lm else None,
            "hands": [[[float(p.x), float(p.y), float(p.z)] for p in hl] for hl in (hr.hand_landmarks or [])],
            "expected_vec": [round(float(x), 6) for x in vec],
            "expected_any_hand": bool(any_hand),
            "expected_any_raised_135": bool(info["any_raised"]),
        })
    ext.close()
    p = OUT_DIR / "golden_frame_vectors.json"
    p.write_text(json.dumps(cases), encoding="utf-8")
    print(f"Wrote {len(cases)} frame vector cases -> {p}")


def export_sequences():
    d = np.load(ROOT / "vsl400_gpu_front/dataset.npz")
    X_test, y_test = d["X_test"], d["y_test"]
    labels = json.loads((ROOT / "models/vsl400_conformer/labels.json").read_text(encoding="utf-8"))
    wm = WordModel(
        ROOT / "models/vsl400_conformer/vsl_model_fp16.tflite",
        ROOT / "models/vsl400_conformer/labels.json",
        use_gpu=False,
    )

    wanted = ["Bệnh viện", "Bác", "Bố", "Anh", "Phở", "Ăn", "Em", "Trường học", "Cảm ơn", "Đi"]
    chosen = []
    for w in wanted:
        if w in labels:
            cls_i = labels.index(w)
            matches = np.flatnonzero(y_test == cls_i)
            if len(matches):
                chosen.append(int(matches[0]))
    if len(chosen) < 10:
        for i in range(len(y_test)):
            if i not in chosen:
                chosen.append(i)
            if len(chosen) >= 10:
                break

    cases = []
    for idx in chosen[:10]:
        raw = X_test[idx].astype(np.float32)
        filled = vf.fill_hand_gaps(raw, wm.fill_gaps)
        p = wm.probs(raw)
        top5 = wm.top(p, k=5)
        cases.append({
            "test_idx": idx,
            "true_word": labels[int(y_test[idx])],
            "fill_gaps": wm.fill_gaps,
            "raw_seq": [[round(float(v), 5) for v in row] for row in raw],
            "filled_seq": [[round(float(v), 5) for v in row] for row in filled],
            "expected_top1": top5[0][0],
            "expected_top1_prob": round(float(top5[0][1]), 5),
            "expected_top5": [[w, round(float(pr), 5)] for w, pr in top5],
        })
    p = OUT_DIR / "golden_sequences.json"
    p.write_text(json.dumps(cases, ensure_ascii=False), encoding="utf-8")
    ok = sum(1 for c in cases if c["true_word"] == c["expected_top1"])
    print(f"Wrote {len(cases)} sequence cases ({ok}/{len(cases)} Top-1 correct on fp16.tflite) -> {p}")


if __name__ == "__main__":
    export_frame_vectors()
    export_sequences()
