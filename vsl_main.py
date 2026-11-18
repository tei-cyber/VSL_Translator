#!/usr/bin/env python3
"""
vsl_main.py -- live VSL demo: YOLO11-pose skeleton + MediaPipe Hands features + trained word model.

    python vsl_main.py --source 0                              # webcam
    python vsl_main.py --source clip.mp4 --save out.mp4        # video file, save annotated output
    python vsl_main.py --source 0 --no-words                   # skeleton only (no word model)

Pipeline per frame
  1. YOLO11-pose finds the body and draws the full skeleton (shoulders, elbows, wrists, hips, legs).
  2. MediaPipe Hands finds the fingers. These 132 numbers per frame are what the word model was trained on.
  3. The last --window frames are kept in a rolling buffer and resampled to 32 evenly spaced frames,
     the same input the word model was trained on (vsl_features.sample_indices).
  4. The TFLite word model gives the top words. Predictions are shown only above --conf.

Important: the word model uses hand features only. YOLO's body keypoints are drawn for checking
and are NOT fed to the word model, because it was not trained on them.
"""
import argparse
import json
import os
import sys
import time
from collections import deque
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import glob

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import vsl_features as vf

# COCO 17 skeleton (YOLO11-pose uses this layout)
EDGES = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), (11, 12),
         (11, 13), (13, 15), (12, 14), (14, 16)]


class WordModel:
    """The exported TFLite word model: input (1, SEQ_LEN, FEAT) float32, output softmax over labels."""

    def __init__(self, tflite_path, labels_path):
        import tensorflow as tf
        self.it = tf.lite.Interpreter(model_path=str(tflite_path))
        self.it.allocate_tensors()
        self.inp = self.it.get_input_details()[0]
        self.out = self.it.get_output_details()[0]
        self.labels = json.loads(Path(labels_path).read_text(encoding="utf-8"))
        shape = tuple(self.inp["shape"][1:])
        if shape != (vf.SEQ_LEN, vf.FEAT):
            sys.exit(f"Model input {shape} does not match vsl_features ({vf.SEQ_LEN}, {vf.FEAT}). "
                     "Rebuild the sequences and the model with the same vsl_features.py.")

    def predict(self, seq):
        self.it.set_tensor(self.inp["index"], seq[None].astype(np.float32))
        self.it.invoke()
        p = self.it.get_tensor(self.out["index"])[0]
        top = np.argsort(-p)[:3]
        return [(self.labels[i], float(p[i])) for i in top]


def pick_device(requested):
    """'auto' = the first NVIDIA GPU if PyTorch can see one, else CPU. Prints what it chose and why."""
    import torch
    if requested == "auto":
        requested = "cuda:0" if torch.cuda.is_available() else "cpu"
    if requested.startswith("cuda") and not torch.cuda.is_available():
        sys.exit("You asked for the GPU, but PyTorch cannot see CUDA. Check: "
                 "python -c \"import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())\"")
    if requested.startswith("cuda"):
        print(f"YOLO device: {requested} ({torch.cuda.get_device_name(0)})")
    else:
        print("YOLO device: cpu (no GPU visible to PyTorch)")
    return requested


class Skeleton:
    """YOLO11-pose wrapper. Keeps the most confident person and returns 17 COCO keypoints."""

    def __init__(self, weights, conf, device="auto"):
        from ultralytics import YOLO
        self.model = YOLO(weights)
        self.conf = conf
        self.device = pick_device(device)
        self.model(np.zeros((320, 320, 3), np.uint8), verbose=False, device=self.device)   # warm-up

    def __call__(self, bgr):
        res = self.model(bgr, verbose=False, conf=self.conf, device=self.device)[0]
        if res.keypoints is None or len(res.keypoints) == 0:
            return None
        i = int(np.argmax(res.boxes.conf.cpu().numpy()))
        xy = res.keypoints.xy[i].cpu().numpy()
        if len(xy) != 17:
            sys.exit(f"Pose model returned {len(xy)} keypoints; the skeleton drawing expects the 17 COCO points.")
        kc = res.keypoints.conf[i].cpu().numpy() if res.keypoints.conf is not None else np.ones(len(xy))
        return xy, kc


def draw_skeleton(img, sk):
    if sk is None:
        return
    xy, kc = sk
    for a, b in EDGES:
        if kc[a] > 0.3 and kc[b] > 0.3:
            cv2.line(img, tuple(xy[a].astype(int)), tuple(xy[b].astype(int)), (0, 220, 255), 2)
    for i in range(len(xy)):
        if kc[i] > 0.3:
            cv2.circle(img, tuple(xy[i].astype(int)), 4, (0, 255, 0), -1)


def draw_hands(img, hands):
    H, W = img.shape[:2]
    for pts, label in hands:
        for x, y, _ in pts:
            cv2.circle(img, (int(x * W), int(y * H)), 2, (255, 0, 255), -1)


# OpenCV's built-in fonts only cover basic Latin, so Vietnamese diacritics (ế, ử, ệ ...) show as boxes.
# Text is drawn with Pillow using a TrueType font that covers Vietnamese (DejaVu, Noto or Liberation).
FONT_PATTERNS = ["/usr/share/fonts/**/DejaVuSans.ttf", "/usr/share/fonts/**/NotoSans-Regular.ttf",
                 "/usr/share/fonts/**/LiberationSans-Regular.ttf"]
_font_cache, _font_path, PENDING = {}, None, []


def load_font(size):
    global _font_path
    if _font_path is None:
        for pattern in FONT_PATTERNS:
            found = glob.glob(pattern, recursive=True)
            if found:
                _font_path = found[0]
                break
        if _font_path is None:
            sys.exit("No Vietnamese-capable font found. Install one: sudo pacman -S ttf-dejavu")
    if size not in _font_cache:
        _font_cache[size] = ImageFont.truetype(_font_path, size)
    return _font_cache[size]


def put(img, text, y, scale=0.6, color=(255, 255, 255)):
    """Queue a line of text; flush() draws all queued lines once per frame."""
    PENDING.append((text, y, int(28 * scale), color))


def flush(img):
    if not PENDING:
        return
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil)
    for text, y, size, color in PENDING:
        rgb = (color[2], color[1], color[0])
        draw.text((10, y), text, font=load_font(size), fill=rgb, stroke_width=2, stroke_fill=(0, 0, 0))
    img[:] = cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)
    PENDING.clear()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default="0", help="camera index (0) or a video file path")
    ap.add_argument("--yolo", default="yolo11m-pose.pt", help="YOLO11-pose weights (downloads once)")
    ap.add_argument("--yolo-conf", type=float, default=0.4)
    ap.add_argument("--device", default="auto", help="auto | cuda:0 | cpu  (YOLO runs on this device)")
    ap.add_argument("--word-model", default="vsl_lstm/vsl_model_fp32.tflite")
    ap.add_argument("--labels", default="vsl_lstm/labels.json")
    ap.add_argument("--no-words", action="store_true", help="skeleton and hands only")
    ap.add_argument("--window", type=int, default=60, help="frames kept in the rolling window (resampled to 32)")
    ap.add_argument("--conf", type=float, default=0.5, help="show a word only above this probability")
    ap.add_argument("--hand-conf", type=float, default=0.5)
    ap.add_argument("--track-conf", type=float, default=0.5,
                    help="tracker confidence to keep following a hand. Raise (0.7) if it drifts near the face or other hand")
    ap.add_argument("--hand-tracking", action="store_true",
                    help="follow hands between frames (recovers faster when the hand turns); live video only")
    ap.add_argument("--min-hand-frac", type=float, default=0.5,
                    help="predict only if hands were seen in at least this share of the window")
    ap.add_argument("--stable", type=int, default=3,
                    help="show a word only after the same top word wins this many frames in a row")
    ap.add_argument("--mirror", action="store_true", help="mirror the image (webcam only)")
    ap.add_argument("--save", default=None, help="write the annotated video to this file")
    ap.add_argument("--headless", action="store_true", help="no window; print predictions")
    a = ap.parse_args()

    skeleton = Skeleton(a.yolo, a.yolo_conf, a.device)
    print("Word model: TFLite on CPU (small model, CPU is fast enough)")
    print("Hands: MediaPipe on CPU (MediaPipe Hands does not use CUDA on Linux)")
    hands = vf.make_extractor(a.hand_conf, tracking=a.hand_tracking, track_conf=a.track_conf)
    print("Hand mode:", "tracking" if a.hand_tracking else "per-frame detection")
    print("Features:", "v2 (body-aware)" if vf.IS_V2 else "v1 (hands only)")
    words = None if a.no_words else WordModel(a.word_model, a.labels)

    src = int(a.source) if a.source.isdigit() else a.source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        sys.exit(f"Could not open source {a.source}. For a camera, check the index (ls /dev/video*).")
    is_cam = isinstance(src, int)
    writer = None
    buf = deque(maxlen=a.window)
    hand_seen = deque(maxlen=a.window)
    last_shown, fps, t_prev, n = None, 0.0, None, 0
    streak, candidate = 0, None

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if is_cam and a.mirror:
            frame = cv2.flip(frame, 1)
        n += 1
        now = time.perf_counter()
        if t_prev is not None:
            fps = 0.9 * fps + 0.1 / max(now - t_prev, 1e-6) if fps else 1.0 / max(now - t_prev, 1e-6)
        t_prev = now

        # 1) body skeleton (YOLO) -- for display only
        sk = skeleton(frame)
        draw_skeleton(frame, sk)

        # 2) hand features (MediaPipe) -- these feed the word model
        rgb = vf.to_rgb_small(frame)
        vec, seen = hands(rgb)
        buf.append(vec)
        hand_seen.append(seen)
        n_hands = int(seen)

        # 3) word prediction from the rolling window
        hands_frac = float(np.mean(hand_seen)) if hand_seen else 0.0
        if words is not None and len(buf) == a.window:
            if hands_frac < a.min_hand_frac:
                # hands are down / not visible: no sign, so no word
                last_shown, candidate, streak = None, None, 0
            else:
                idx = vf.sample_indices(len(buf))
                seq = np.stack([buf[i] for i in idx])
                top = [(w, pr) for w, pr in words.predict(seq)]
                top_word = top[0]
                if top_word[0] != "no_sign" and top_word[1] >= a.conf:
                    streak = streak + 1 if top[0][0] == candidate else 1
                    candidate = top[0][0]
                    if streak >= a.stable:
                        last_shown = [(w, pr) for w, pr in top if w != "no_sign"]
                else:
                    candidate, streak = None, 0
                    last_shown = None
            if a.headless and n % 15 == 0:
                shown = last_shown[0][0] if last_shown else "(no sign)"
                print(f"frame {n}: hands {hands_frac:.2f} -> {shown}")

        put(frame, f"FPS {fps:4.1f} | hands {'yes' if n_hands else 'no'} | body {'yes' if sk is not None else 'no'}", 25)
        if words is not None:
            if len(buf) < a.window:
                put(frame, f"collecting frames {len(buf)}/{a.window}", 52, 0.6, (200, 200, 200))
            elif hands_frac < a.min_hand_frac:
                put(frame, "(hands down)", 52, 0.6, (200, 200, 200))
            elif last_shown:
                put(frame, f"{last_shown[0][0]}  {last_shown[0][1] * 100:.0f}%", 52, 0.9, (0, 255, 0))
                put(frame, "  ".join(f"{w} {p * 100:.0f}%" for w, p in last_shown[1:]), 80, 0.55, (200, 255, 200))
            else:
                put(frame, "(no confident word)", 52, 0.6, (200, 200, 200))

        flush(frame)
        if a.save:
            if writer is None:
                h, w = frame.shape[:2]
                writer = cv2.VideoWriter(a.save, cv2.VideoWriter_fourcc(*"mp4v"), 20.0, (w, h))
            writer.write(frame)
        if not a.headless:
            cv2.imshow("VSL demo (q to quit)", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    if writer is not None:
        writer.release()
    if not a.headless:
        cv2.destroyAllWindows()
    print(f"done: {n} frames")


if __name__ == "__main__":
    main()
