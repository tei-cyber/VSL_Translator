#!/usr/bin/env python3
"""
vsl_main.py -- live VSL demo.

    VSL_FEATURES=v2 python vsl_main.py --source 0 --word-model v3_bilstm/vsl_model_fp32.tflite --labels v3_bilstm/labels.json
    python vsl_main.py --source clip.mp4 --save out.mp4
    VSL_FEATURES=v2 python vsl_main.py --source 0 --no-words           # skeleton and features only

Pipeline per frame
  1. The feature extractor produces the word model's input for the frame:
       v1 (default): MediaPipe Hands only, 132 values
       v2 (VSL_FEATURES=v2): MediaPipe Holistic, hands + body contact + upper body + face touch points
                              + head/torso + face flag, 183 values
     The word model was trained on the same feature set, selected by VSL_FEATURES.
  2. Hand and arm skeletons are drawn directly from MediaPipe Holistic.
  3. The last --window frames are kept in a rolling buffer and resampled to SEQ_LEN evenly spaced
     frames (32 for v1, 64 for v2), the same input the model was trained on.
  4. The TFLite word model gives the top words. A word is shown only above --conf and after --stable frames.
"""
import argparse
import json
import os
import sys
import time
from collections import deque
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")
import glob
import zipfile

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import vsl_features as vf


class WordModel:
    """Word classifier: input (1, SEQ_LEN, FEAT) float32, output softmax over labels.
    Uses Keras on CUDA GPU (~2.5 ms/call, zero CPU load) when use_gpu=True and vsl_model.keras is
    present alongside the TFLite file; otherwise falls back seamlessly to 4-thread TFLite on CPU."""

    def __init__(self, tflite_path, labels_path, use_gpu=True):
        self.labels = json.loads(Path(labels_path).read_text(encoding="utf-8"))
        cfg_path = Path(tflite_path).with_name("inference_config.json")
        self.cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
        self.fill_gaps = int(self.cfg.get("fill_gaps", 0))
        self.conf_threshold = self.cfg.get("conf_threshold")
        self.ns = self.labels.index("no_sign") if "no_sign" in self.labels else None
        self._gpu_fn = None
        self.it = None
        self.backend = "CPU (TFLite)"

        keras_path = Path(tflite_path).with_name("vsl_model.keras")
        if use_gpu and keras_path.exists() and self.cfg.get("model"):
            try:
                import tensorflow as tf
                if tf.config.list_physical_devices("GPU"):
                    from train_and_prep import train_vsl_lstm as T
                    norm = None
                    if self.cfg.get("standardize"):
                        with zipfile.ZipFile(keras_path) as z:
                            mc = json.loads(z.read("config.json").decode())
                            for lyr in mc["config"]["layers"]:
                                if lyr["name"] == "standardise":
                                    norm = (lyr["config"]["mean"], lyr["config"]["variance"])
                                    break
                    T.FRONT.update(norm=norm, deltas=self.cfg.get("deltas", False), conv=self.cfg.get("conv", False))
                    m = T.make_model(self.cfg["model"], len(self.labels),
                                     dropout=self.cfg.get("dropout", 0.3),
                                     layers_n=self.cfg.get("lstm_layers", 1))
                    m.load_weights(str(keras_path))

                    @tf.function(reduce_retracing=True)
                    def _infer(x):
                        return m(x, training=False)

                    _ = _infer(tf.zeros((1, vf.SEQ_LEN, vf.FEAT), tf.float32))
                    self._gpu_fn = _infer
                    self.backend = "GPU (RTX 3070)"
                    print(f"Word model: {self.backend} ({keras_path.name})")
                    return
            except Exception as e:
                print(f"GPU load skipped ({e}); falling back to TFLite CPU")

        try:
            from ai_edge_litert.interpreter import Interpreter
        except ImportError:
            try:
                from tflite_runtime.interpreter import Interpreter
            except ImportError:
                import tensorflow as tf
                Interpreter = tf.lite.Interpreter
        self.it = Interpreter(model_path=str(tflite_path), num_threads=min(4, os.cpu_count() or 1))
        self.it.allocate_tensors()
        self.inp = self.it.get_input_details()[0]
        self.out = self.it.get_output_details()[0]
        shape = tuple(self.inp["shape"][1:])
        if shape != (vf.SEQ_LEN, vf.FEAT):
            sys.exit(f"Model input {shape} does not match vsl_features ({vf.SEQ_LEN}, {vf.FEAT}). "
                     "Rebuild the sequences and the model with the same vsl_features.py.")
        print(f"Word model: {self.backend}")

    def probs(self, seq):
        seq = vf.fill_hand_gaps(seq, self.fill_gaps)      # same fill as in training
        x = seq[None].astype(np.float32)
        if self._gpu_fn is not None:
            return self._gpu_fn(x).numpy()[0]
        self.it.set_tensor(self.inp["index"], x)
        self.it.invoke()
        return self.it.get_tensor(self.out["index"])[0].copy()

    def top(self, p, k=3):
        return [(self.labels[i], float(p[i])) for i in np.argsort(-p)[:k]]

    def predict(self, seq):
        return self.top(self.probs(seq))


def draw_hands(img, hands):
    H, W = img.shape[:2]
    for pts, label in hands:
        for x, y, _ in pts:
            cv2.circle(img, (int(x * W), int(y * H)), 2, (255, 0, 255), -1)


HAND_EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11),
              (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]
SOURCE_COLOR = {"holistic": (0, 255, 0), "crop": (0, 165, 255)}     # green = full frame, orange = wrist crop


def draw_extractor(img, last, draw_pose=True):
    """Draw what the feature extractor found: hand skeletons (green = Holistic, orange = wrist crop,
    thick = hand in signing space) and the arms from the Holistic body pose."""
    H, W = img.shape[:2]
    pose = last.get("pose")
    if draw_pose and pose:
        for a, b in (("sh_l", "sh_r"), ("sh_l", "el_l"), ("el_l", "wr_l"), ("sh_r", "el_r"), ("el_r", "wr_r")):
            pa, pb = pose[a], pose[b]
            if pa[2] > 0.3 and pb[2] > 0.3:
                cv2.line(img, (int(pa[0] * W), int(pa[1] * H)), (int(pb[0] * W), int(pb[1] * H)), (0, 220, 255), 2)
    for key, pts in (last.get("hands") or {}).items():
        if pts is None:
            continue
        col = SOURCE_COLOR.get(last["source"].get(key), (255, 0, 255))
        th = 2 if last["raised"].get(key) else 1
        p = (pts * [W, H]).astype(int)
        for a, b in HAND_EDGES:
            cv2.line(img, tuple(p[a]), tuple(p[b]), col, th)
        for q in p:
            cv2.circle(img, tuple(q), 2, (255, 255, 255), -1)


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
    ap.add_argument("--cam-width", type=int, default=1280, help="ask the webcam for this width (hands keep detail)")
    ap.add_argument("--cam-height", type=int, default=720)
    ap.add_argument("--word-model", default="models/vsl400_conformer/vsl_model_fp32.tflite")
    ap.add_argument("--labels", default="models/vsl400_conformer/labels.json")
    ap.add_argument("--no-words", action="store_true", help="skeleton and hands only")
    ap.add_argument("--window", type=int, default=60, help="frames kept in the rolling window (resampled to SEQ_LEN)")
    ap.add_argument("--conf", type=float, default=None,
                    help="show a word only above this (smoothed) probability. Default: conf_threshold from the "
                         "model's inference_config.json (chosen on validation), else 0.5")
    ap.add_argument("--margin", type=float, default=0.1, help="top word must beat the second by this much")
    ap.add_argument("--smooth", type=float, default=0.5,
                    help="probability smoothing across frames, 0 = off, 0.8 = very smooth (fewer flickering words)")
    ap.add_argument("--hand-conf", type=float, default=0.5)
    ap.add_argument("--preset", default=None, help="v2 extractor preset: v3 (default) or legacy (as the old build)")
    ap.add_argument("--enhance-light", action="store_true", help="boost contrast of hand crops (dim rooms)")
    ap.add_argument("--no-crop-hands", action="store_true",
                    help="v2 only: do not re-detect missed hands on wrist crops (the default is to re-detect)")
    ap.add_argument("--track-conf", type=float, default=0.5,
                    help="tracker confidence to keep following a hand. Raise (0.7) if it drifts near the face or other hand")
    ap.add_argument("--detect-mode", choices=["auto", "track", "static"], default="auto",
                    help="track: follow body and hands from frame to frame (steadier, fewer lost hands); "
                         "static: detect every frame from scratch (as the training data). auto = track for a camera")
    ap.add_argument("--hand-tracking", action="store_true", help="same as --detect-mode track (kept for old commands)")
    ap.add_argument("--min-hand-frac", type=float, default=0.5,
                    help="predict only if a hand was in signing space in at least this share of the window")
    ap.add_argument("--release", type=int, default=6,
                    help="clear the word at once if fewer than 2 of the last N frames had a hand in signing space")
    ap.add_argument("--raise-level", type=float, default=None,
                    help="signing space: wrist less than this many shoulder widths below the neck (default 1.6). "
                         "Lower it if resting hands on the desk still count as raised")
    ap.add_argument("--stable", type=int, default=3,
                    help="show a word only after the same top word wins this many predictions in a row")
    ap.add_argument("--pred-every", type=int, default=3,
                    help="run the word model every N frames (3 = ~3x faster with no accuracy loss)")
    ap.add_argument("--mirror", action="store_true", help="mirror the image (webcam only)")
    ap.add_argument("--save", default=None, help="write the annotated video to this file")
    ap.add_argument("--headless", action="store_true", help="no window; print predictions")
    a = ap.parse_args()

    src = int(a.source) if a.source.isdigit() else a.source
    is_cam = isinstance(src, int)
    mode = "track" if a.hand_tracking else a.detect_mode
    tracking = (mode == "track") or (mode == "auto" and is_cam)
    print("Word model: TFLite on CPU (small model, CPU is fast enough)")
    if vf.IS_V2:
        kw = dict(enhance=True) if a.enhance_light else {}
        if a.raise_level is not None:
            kw["raise_level"] = a.raise_level
        hands = vf.make_extractor(a.hand_conf, tracking=tracking, track_conf=a.track_conf,
                                  crop_hands=not a.no_crop_hands, preset=a.preset, refine_face=False, **kw)
        print("Extractor settings:", hands.settings)
    else:
        hands = vf.make_extractor(a.hand_conf, tracking=tracking, track_conf=a.track_conf)
    print("Hand mode:", "tracking" if tracking else "per-frame detection")
    print("Features:", "v2 (body-aware)" if vf.IS_V2 else "v1 (hands only)")
    words = None if a.no_words else WordModel(a.word_model, a.labels)
    conf = a.conf if a.conf is not None else (words.conf_threshold if words and words.conf_threshold else 0.5)
    if words is not None:
        print(f"Word threshold {conf:.2f} | hand-gap fill {words.fill_gaps} | smoothing {a.smooth} | margin {a.margin}")

    cap = cv2.VideoCapture(src)
    if is_cam:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, a.cam_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, a.cam_height)
    if not cap.isOpened():
        sys.exit(f"Could not open source {a.source}. For a camera, check the index (ls /dev/video*).")
    if is_cam:
        print(f"Camera: {int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}")
    writer = None
    buf = deque(maxlen=a.window)
    raised_hist = deque(maxlen=a.window)
    last_shown, fps, t_prev, n = None, 0.0, None, 0
    streak, candidate, p_smooth = 0, None, None

    def reset():
        nonlocal last_shown, candidate, streak, p_smooth
        last_shown, candidate, streak, p_smooth = None, None, 0, None

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        n += 1
        now = time.perf_counter()
        if t_prev is not None:
            fps = 0.9 * fps + 0.1 / max(now - t_prev, 1e-6) if fps else 1.0 / max(now - t_prev, 1e-6)
        t_prev = now

        # 1) features (MediaPipe) on UNFLIPPED frame so right hand stays in slot 1 (matches training).
        full = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        vec, seen = hands(vf.to_rgb_small(frame, max_side=480), full_rgb=full)
        last = getattr(hands, "last", {}) or {}
        raised = bool(last.get("any_raised", seen))
        buf.append(vec)
        raised_hist.append(raised)

        # 2) display skeletons (drawn directly from MediaPipe Holistic), then mirror display only
        if vf.IS_V2:
            draw_extractor(frame, last, draw_pose=True)
        if is_cam and a.mirror:
            frame = cv2.flip(frame, 1)

        # 3) word prediction from the rolling window
        raised_frac = float(np.mean(raised_hist)) if raised_hist else 0.0
        recent = list(raised_hist)[-a.release:]
        resting = raised_frac < a.min_hand_frac or sum(recent) < 2
        if words is not None and len(buf) == a.window:
            if resting:
                # hands down / not in signing space: no sign, so no word (the model is not asked)
                reset()
            elif n % max(1, a.pred_every) == 0:
                idx = vf.sample_indices(len(buf))
                p = words.probs(np.stack([buf[i] for i in idx]))
                p_smooth = p if p_smooth is None or a.smooth <= 0 else a.smooth * p_smooth + (1 - a.smooth) * p
                top = words.top(p_smooth)
                (w1, p1), (_, p2) = top[0], top[1]
                if w1 != "no_sign" and p1 >= conf and p1 - p2 >= a.margin:
                    streak = streak + 1 if w1 == candidate else 1
                    candidate = w1
                    if streak >= a.stable:
                        last_shown = [(w, pr) for w, pr in top if w != "no_sign"]
                else:
                    candidate, streak, last_shown = None, 0, None
            if a.headless and n % 15 == 0:
                shown = last_shown[0][0] if last_shown else "(no sign)"
                print(f"frame {n}: raised {raised_frac:.2f} -> {shown}")

        src_txt = ""
        if last.get("source"):
            src_txt = " | L " + (last["source"].get("left") or "-") + " R " + (last["source"].get("right") or "-")
        put(frame, f"FPS {fps:4.1f} | hand {'up' if raised else ('seen' if seen else 'no')}{src_txt}", 25)
        if words is not None:
            if len(buf) < a.window:
                put(frame, f"collecting frames {len(buf)}/{a.window}", 52, 0.6, (200, 200, 200))
            elif resting:
                put(frame, "(resting)", 52, 0.6, (200, 200, 200))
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
