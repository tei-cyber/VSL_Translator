#!/usr/bin/env python3
"""
Live webcam test for the palm / hand classifier exported by the training notebooks.

    python webcam_palm_test.py --profile edge          # INT8 TFLite from export_edge/
    python webcam_palm_test.py --profile server        # Keras model on the GPU from export_server/

The model classifies ONE cropped window as hand / no-hand, so the script needs a way to pick windows.
Three modes, switch live with the keys below:

    1  GUIDE    fixed square box in the middle: tests the classifier on its own (put your hand in the box)
    2  SKIN     skin-colour blobs -> square windows (+ optional face exclusion): your real pipeline's proposals
    3  SLIDING  multi-scale windows over the whole frame (slow): shows false positives anywhere in the picture

Keys:  1/2/3 or m = mode | t / T = threshold +/- 0.05 | + / - = guide box size | f = face exclusion (skin mode)
       d = show skin mask | h = hide/show HUD | s = save screenshot | space = pause | q or Esc = quit

No camera? Use a video file and/or headless mode:
    python webcam_palm_test.py --profile edge --video clip.mp4 --headless --max-frames 200 --out-video out.mp4
"""
import argparse
import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import cv2
import numpy as np

MODES = ["guide", "skin", "sliding"]


# --------------------------------------------------------------------------------------- models
class TFLiteModel:
    """TFLite interpreter (INT8 or float). Input: float32 RGB 0-255, shape (N, S, S, 3)."""

    def __init__(self, path, threads=1):
        try:                                            # newest package first (tf.lite.Interpreter is being removed)
            from ai_edge_litert.interpreter import Interpreter
        except ImportError:
            try:
                from tflite_runtime.interpreter import Interpreter
            except ImportError:
                import tensorflow as tf
                Interpreter = tf.lite.Interpreter
        self.it = Interpreter(model_path=str(path), num_threads=threads)
        self.it.allocate_tensors()
        self.inp = self.it.get_input_details()[0]
        self.out = self.it.get_output_details()[0]
        self.batch = int(self.inp["shape"][0])
        dt = np.dtype(self.inp["dtype"]).name
        self.label = f"TFLite {dt} | {Path(path).name} | {threads} thread{'s' if threads != 1 else ''}"

    def _set_batch(self, n):
        if n != self.batch:
            shape = list(self.inp["shape"])
            shape[0] = n
            self.it.resize_tensor_input(self.inp["index"], shape)
            self.it.allocate_tensors()
            self.inp = self.it.get_input_details()[0]
            self.out = self.it.get_output_details()[0]
            self.batch = n

    def _run(self, x):
        dt = self.inp["dtype"]
        if dt in (np.int8, np.uint8):
            scale, zero = self.inp["quantization"]
            info = np.iinfo(dt)
            x = np.clip(np.round(x / scale + zero), info.min, info.max).astype(dt)
        else:
            x = x.astype(dt)
        self.it.set_tensor(self.inp["index"], x)
        self.it.invoke()
        y = self.it.get_tensor(self.out["index"]).astype(np.float32).reshape(len(x), -1)[:, 0]
        if self.out["dtype"] in (np.int8, np.uint8):
            scale, zero = self.out["quantization"]
            y = (y - zero) * scale
        return y

    def predict(self, x):
        n = len(x)
        try:
            self._set_batch(n)
            return self._run(x)
        except Exception:                       # interpreter can't resize -> one window at a time
            self._set_batch(1)
            return np.concatenate([self._run(x[i:i + 1]) for i in range(n)])


class KerasModel:
    """Full Keras model (GPU if TensorFlow sees one)."""

    def __init__(self, path):
        import tensorflow as tf
        for g in tf.config.list_physical_devices("GPU"):
            try:
                tf.config.experimental.set_memory_growth(g, True)
            except Exception:
                pass
        self.tf = tf
        self.model = tf.keras.models.load_model(str(path), compile=False)
        dev = "GPU" if tf.config.list_physical_devices("GPU") else "CPU"
        self.label = f"Keras fp32 | {Path(path).name} | {dev}"
        s = self.model.input_shape[1]
        # one compiled graph for any number of windows (avoids slow eager calls and re-tracing)
        self.fn = tf.function(lambda x: self.model(x, training=False),
                              input_signature=[tf.TensorSpec([None, s, s, 3], tf.float32)])
        self.predict(np.zeros((1, s, s, 3), np.float32))        # warm-up

    def predict(self, x):
        y = self.fn(self.tf.constant(x, self.tf.float32)).numpy()
        return y.reshape(len(x), -1)[:, 0].astype(np.float32)


def load_model(args):
    export_dir = Path(args.export_dir or f"export_{args.profile}")
    cfg_path = export_dir / "inference_config.json"
    if not cfg_path.exists():
        sys.exit(f"Could not find {cfg_path}. Run the {args.profile} notebook first, or pass --export-dir.")
    cfg = json.loads(cfg_path.read_text())
    files = cfg.get("files", {})
    backend = args.backend
    if backend == "auto":
        backend = "tflite" if args.profile == "edge" else "keras"
    if backend == "tflite":
        key = next((k for k in ("tflite_int8", "tflite_fp16") if k in files), None)
        if key is None:
            sys.exit(f"No TFLite file listed in {cfg_path}. Available: {files}")
        model = TFLiteModel(export_dir / files[key], threads=args.threads)
    else:
        if "keras" not in files:
            sys.exit(f"No Keras file listed in {cfg_path}. Available: {files}")
        model = KerasModel(export_dir / files["keras"])
    size = int(cfg["input_size"][0])
    thr = args.threshold if args.threshold is not None else float(cfg.get("threshold", 0.5))
    return model, size, thr, cfg


# --------------------------------------------------------------------------------------- windows
def square_box(cx, cy, side, W, H):
    side = int(max(16, min(side, W, H)))
    x0 = int(np.clip(cx - side / 2, 0, W - side))
    y0 = int(np.clip(cy - side / 2, 0, H - side))
    return (x0, y0, x0 + side, y0 + side)


def guide_boxes(frame, st):
    H, W = frame.shape[:2]
    return [square_box(W / 2, H / 2, st.guide_frac * min(W, H), W, H)]


def sliding_boxes(frame):
    H, W = frame.shape[:2]
    boxes = []
    for frac in (0.35, 0.5, 0.7):
        side = int(frac * min(W, H))
        step = max(1, side // 2)
        for y in range(0, H - side + 1, step):
            for x in range(0, W - side + 1, step):
                boxes.append((x, y, x + side, y + side))
    return boxes


class SkinProposer:
    """Skin-colour blobs (YCrCb) -> square windows. Optional Haar face exclusion (Mask_Hand = Skin AND NOT Face)."""

    def __init__(self, face_every=6):
        self.face_every = face_every
        self.faces = []
        path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
        self.cascade = cv2.CascadeClassifier(str(path)) if path.exists() else None
        if self.cascade is not None and self.cascade.empty():
            self.cascade = None
        self.k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        self.k9 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        self.mask = None

    def propose(self, frame, st, frame_idx, max_cands=4):
        H, W = frame.shape[:2]
        small = cv2.resize(frame, (W // 2, H // 2), interpolation=cv2.INTER_AREA)
        mask = cv2.inRange(cv2.cvtColor(small, cv2.COLOR_BGR2YCrCb), (0, 133, 77), (255, 173, 127))
        if st.face_excl and self.cascade is not None:
            if frame_idx % self.face_every == 0:
                gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
                self.faces = list(self.cascade.detectMultiScale(gray, 1.2, 5, minSize=(30, 30)))
            for (x, y, w, h) in self.faces:      # grow the box a bit: hair and neck are skin-coloured too
                x0, y0 = int(x - 0.15 * w), int(y - 0.25 * h)
                cv2.rectangle(mask, (x0, y0), (int(x0 + 1.3 * w), int(y0 + 1.7 * h)), 0, -1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.k5)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.k9, iterations=2)
        self.mask = mask
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        area_total = mask.shape[0] * mask.shape[1]
        boxes = []
        for c in sorted(cnts, key=cv2.contourArea, reverse=True)[:8]:
            frac = cv2.contourArea(c) / area_total
            if frac < 0.012 or frac > 0.55:
                continue
            x, y, w, h = cv2.boundingRect(c)
            boxes.append(square_box((x + w / 2) * 2, (y + h / 2) * 2, max(w, h) * 2 * 1.15, W, H))
            if len(boxes) >= max_cands:
                break
        return boxes


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / max(ua, 1)


def nms(boxes, scores, thr=0.3, keep=5):
    order = np.argsort(scores)[::-1]
    out = []
    for i in order:
        if all(iou(boxes[i], boxes[j]) < thr for j in out):
            out.append(i)
        if len(out) >= keep:
            break
    return out


# --------------------------------------------------------------------------------------- app
@dataclass
class State:
    mode: str = "guide"
    threshold: float = 0.5
    guide_frac: float = 0.5
    face_excl: bool = True
    show_mask: bool = False
    hud: bool = True
    paused: bool = False
    save: bool = False


def handle_key(k, st):
    """Returns False to quit."""
    if k < 0:
        return True
    if k in (27, ord("q")):
        return False
    if k == ord("1"):
        st.mode = "guide"
    elif k == ord("2"):
        st.mode = "skin"
    elif k == ord("3"):
        st.mode = "sliding"
    elif k == ord("m"):
        st.mode = MODES[(MODES.index(st.mode) + 1) % len(MODES)]
    elif k == ord("t"):
        st.threshold = min(0.99, round(st.threshold + 0.05, 2))
    elif k == ord("T"):
        st.threshold = max(0.01, round(st.threshold - 0.05, 2))
    elif k in (ord("+"), ord("=")):
        st.guide_frac = min(0.95, round(st.guide_frac + 0.05, 2))
    elif k in (ord("-"), ord("_")):
        st.guide_frac = max(0.15, round(st.guide_frac - 0.05, 2))
    elif k == ord("f"):
        st.face_excl = not st.face_excl
    elif k == ord("d"):
        st.show_mask = not st.show_mask
    elif k == ord("h"):
        st.hud = not st.hud
    elif k == ord("s"):
        st.save = True
    elif k == ord(" "):
        st.paused = not st.paused
    return True


def put_text(img, text, org, scale=0.55, color=(255, 255, 255), thick=1):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def classify(model, frame, boxes, size):
    if not boxes:
        return np.zeros(0, np.float32), 0.0
    batch = np.stack([cv2.resize(cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2RGB), (size, size),
                                 interpolation=cv2.INTER_AREA).astype(np.float32) for x0, y0, x1, y1 in boxes])
    t0 = time.perf_counter()
    probs = model.predict(batch)
    return probs, (time.perf_counter() - t0) * 1000


def draw(frame, boxes, probs, st):
    out = frame.copy()
    hits = 0
    if st.mode == "sliding":
        idx = [i for i in np.argsort(probs)[::-1] if probs[i] > st.threshold]
        keep = [idx[i] for i in nms([boxes[i] for i in idx], probs[idx], 0.3, 5)] if idx else []
        hits = len(idx)
        for i in keep:
            x0, y0, x1, y1 = boxes[i]
            cv2.rectangle(out, (x0, y0), (x1, y1), (0, 200, 0), 3)
            put_text(out, f"{probs[i]:.2f}", (x0 + 4, y1 - 8), 0.55, (0, 255, 0), 1)
    else:
        for (x0, y0, x1, y1), p in zip(boxes, probs):
            hit = p > st.threshold
            hits += int(hit)
            col = (0, 200, 0) if hit else (0, 0, 220)
            cv2.rectangle(out, (x0, y0), (x1, y1), col, 3 if hit else 1)
            put_text(out, f"{'HAND' if hit else 'no hand'} {p:.2f}", (x0 + 4, y1 - 8), 0.65, col, 2)
    return out, hits


def open_source(args):
    if args.video:
        cap = cv2.VideoCapture(args.video)
        if not cap.isOpened():
            sys.exit(f"Could not open video file {args.video}")
        return cap, False
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        sys.exit(f"Could not open camera {args.camera}.\n"
                 "  - list cameras:      ls /dev/video*\n"
                 "  - Arch permissions:  sudo usermod -aG video $USER   (then log out/in)\n"
                 "  - try another index: --camera 1")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    return cap, True


def main():
    ap = argparse.ArgumentParser(description="Live webcam test for the palm/hand classifier",
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--profile", choices=["edge", "server"], required=True, help="which trained model to run")
    ap.add_argument("--backend", choices=["auto", "tflite", "keras"], default="auto",
                    help="auto = TFLite for edge, Keras (GPU) for server; you can force either for either profile")
    ap.add_argument("--export-dir", default=None, help="default: export_<profile>/")
    ap.add_argument("--threshold", type=float, default=None, help="default: value saved by the notebook")
    ap.add_argument("--threads", type=int, default=1, help="TFLite CPU threads (1 mimics the Atom)")
    ap.add_argument("--mode", choices=MODES, default="guide")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--video", default=None, help="use a video file instead of a camera")
    ap.add_argument("--mirror", action=argparse.BooleanOptionalAction, default=None,
                    help="mirror the picture (default: on for camera, off for video)")
    ap.add_argument("--sliding-every", type=int, default=3, help="run the sliding-window scan every N frames")
    ap.add_argument("--headless", action="store_true", help="no window: process frames and print stats")
    ap.add_argument("--max-frames", type=int, default=0, help="stop after N frames (0 = until quit / end of video)")
    ap.add_argument("--out-video", default=None, help="write the annotated video to this file")
    ap.add_argument("--save-dir", default="captures", help="where 's' saves screenshots")
    args = ap.parse_args()

    model, size, thr, cfg = load_model(args)
    st = State(mode=args.mode, threshold=thr)
    cap, is_cam = open_source(args)
    mirror = is_cam if args.mirror is None else args.mirror
    skin = SkinProposer()
    print(f"Model   : {model.label}\nInput   : {size}x{size} RGB 0-255 | threshold {thr:.2f} | mode {st.mode}")
    if not args.headless:
        print("Keys    : 1/2/3 mode | t/T threshold | +/- guide size | f face excl | d mask | h HUD | s save | space pause | q quit")

    writer, win = None, "palm test (q to quit)"
    last = dict(boxes=[], probs=np.zeros(0, np.float32), ms=0.0)
    fps_ema, ms_ema, frame_idx, n_proc, t_start, t_prev = 0.0, 0.0, 0, 0, time.perf_counter(), None
    shown = None
    while True:
        if st.paused:
            t_prev = None                       # don't count paused time as a slow frame
        if not st.paused or shown is None:
            ok, frame = cap.read()
            if not ok:
                break
            if mirror:
                frame = cv2.flip(frame, 1)
            t0 = time.perf_counter()
            if st.mode == "guide":
                boxes = guide_boxes(frame, st)
            elif st.mode == "skin":
                boxes = skin.propose(frame, st, frame_idx)
            else:
                boxes = sliding_boxes(frame)
            if st.mode == "sliding" and frame_idx % max(1, args.sliding_every) != 0 and last["boxes"]:
                boxes, probs, ms = last["boxes"], last["probs"], 0.0           # reuse the last scan
            else:
                probs, ms = classify(model, frame, boxes, size)
                last = dict(boxes=boxes, probs=probs, ms=ms)
            out, hits = draw(frame, boxes, probs, st)
            if ms > 0:
                ms_ema = ms if ms_ema == 0 else 0.9 * ms_ema + 0.1 * ms
            now = time.perf_counter()
            if t_prev is not None:
                inst = 1.0 / max(now - t_prev, 1e-6)
                fps_ema = inst if fps_ema == 0 else 0.9 * fps_ema + 0.1 * inst
            t_prev = now
            if st.hud:
                top = float(probs.max()) if len(probs) else 0.0
                put_text(out, f"{args.profile.upper()} | {model.label}", (8, 18), 0.5)
                put_text(out, f"mode: {st.mode} | windows: {len(boxes)} | hits: {hits} | top p: {top:.2f} | thr {st.threshold:.2f}"
                              + (f" | face-excl {'on' if st.face_excl else 'off'}" if st.mode == "skin" else ""), (8, 38), 0.5)
                put_text(out, f"{fps_ema:5.1f} FPS | model {ms_ema:6.1f} ms per frame", (8, 58), 0.5,
                         (0, 255, 255))
            shown = out
            frame_idx += 1
            n_proc += 1
            if args.out_video:
                if writer is None:
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    writer = cv2.VideoWriter(args.out_video, fourcc, 20.0, (out.shape[1], out.shape[0]))
                writer.write(out)
        if not args.headless:
            cv2.imshow(win, shown)
            if st.show_mask and st.mode == "skin" and skin.mask is not None:
                cv2.imshow("skin mask", skin.mask)
            elif not st.show_mask:
                try:
                    cv2.destroyWindow("skin mask")
                except cv2.error:
                    pass
            key = cv2.waitKey(30 if st.paused else 1)
            if key != -1:
                key &= 0xFF
            if not handle_key(key, st):
                break
            if st.save:
                Path(args.save_dir).mkdir(exist_ok=True)
                p = Path(args.save_dir) / f"{args.profile}_{st.mode}_{time.strftime('%Y%m%d_%H%M%S')}.png"
                cv2.imwrite(str(p), shown)
                print("saved", p)
                st.save = False
        if args.max_frames and n_proc >= args.max_frames:
            break

    total = time.perf_counter() - t_start
    cap.release()
    if writer is not None:
        writer.release()
    if not args.headless:
        cv2.destroyAllWindows()
    if n_proc:
        print(f"Done: {n_proc} frames in {total:.1f}s ({n_proc / total:.1f} FPS overall) | "
              f"avg model time {ms_ema:.1f} ms per processed frame (last mode: {st.mode})")


if __name__ == "__main__":
    main()
