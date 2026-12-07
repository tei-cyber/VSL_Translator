#!/usr/bin/env python3
"""
app.py -- FastAPI Thesis Demo Web UI & REST API for VSL Translator.

    cd /home/tei/Main/Document/VSL_Translator && source .venv-train/bin/activate
    VSL_FEATURES=v2 python app.py --port 8080
    # or: VSL_FEATURES=v2 uvicorn app:app --host 127.0.0.1 --port 8080

Open:
  http://127.0.0.1:8080       Web UI (Video Translator, Live Camera, Evaluation Figures)
  http://127.0.0.1:8080/docs  Interactive Swagger / OpenAPI docs
"""
import argparse
import atexit
from collections import deque
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

# Force NVIDIA EGL (RTX 3070) for MediaPipe Tasks GPU without stripping DISPLAY/WAYLAND_DISPLAY
# (stripping DISPLAY causes eglGetDisplay error 0x3003 and falls back to CPU Legacy Holistic).
if Path("/usr/share/glvnd/egl_vendor.d/10_nvidia.json").exists():
    os.environ.setdefault("__EGL_VENDOR_LIBRARY_FILENAMES", "/usr/share/glvnd/egl_vendor.d/10_nvidia.json")
    os.environ.setdefault("__NV_PRIME_RENDER_OFFLOAD", "1")

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

os.environ.setdefault("VSL_FEATURES", "v2")
import gloss_to_vi as g2v
import vsl_features as vf
import vsl_main as vm

ROOT = Path(__file__).resolve().parent
UPLOAD_DIR = ROOT / "outputs" / "ui_jobs"
FIGURES_DIR = ROOT / "reports" / "figures"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PRESETS = {
    "ens3": {
        "name": "3x Multi-View Conformer Ensemble (400w — 91.3% Top-1 / 98.5% Top-5) [CPU + GPU]",
        "models": [
            "models/vsl400_conformer_mv_s1/vsl_model_fp32.tflite",
            "models/vsl400_conformer_mv_s2/vsl_model_fp32.tflite",
            "models/vsl400_conformer_mv_s3/vsl_model_fp32.tflite",
        ],
        "labels": "models/vsl400_conformer_mv_s3/labels.json",
        "extractor": "gpu",
        "hardware": "CPU + GPU",
    },
    "single": {
        "name": "Single Multi-View Conformer (400w — 90.5% Top-1 / 98.2% Top-5) [CPU + GPU]",
        "models": ["models/vsl400_conformer_mv_s3/vsl_model_fp32.tflite"],
        "labels": "models/vsl400_conformer_mv_s3/labels.json",
        "extractor": "gpu",
        "hardware": "CPU + GPU",
    },
    "front_ens3": {
        "name": "3x Front-Only Conformer Ensemble (400w — 89.1% Top-1 / 97.7% Top-5) [CPU + GPU]",
        "models": [
            "models/vsl400_conformer/vsl_model_fp32.tflite",
            "models/vsl400_conformer_s2/vsl_model_fp32.tflite",
            "models/vsl400_conformer_s3/vsl_model_fp32.tflite",
        ],
        "labels": "models/vsl400_conformer/labels.json",
        "extractor": "gpu",
        "hardware": "CPU + GPU",
    },
    "cpu_ens3": {
        "name": "3x Legacy Conformer Ensemble (400w — 89.1% Top-1) [CPU only]",
        "models": [
            "archive/models/cpu_holistic/models/vsl400_conformer/vsl_model_fp32.tflite",
            "archive/models/cpu_holistic/models/vsl400_conformer_s2/vsl_model_fp32.tflite",
            "archive/models/cpu_holistic/models/vsl400_conformer_s3/vsl_model_fp32.tflite",
        ],
        "labels": "archive/models/cpu_holistic/models/vsl400_conformer/labels.json",
        "extractor": "cpu",
        "hardware": "CPU only",
    },
    "cpu_nosign": {
        "name": "Legacy Conformer + no_sign (400w + rest — 87.8% Top-1) [CPU only]",
        "models": ["archive/models/cpu_holistic/models/vsl400_conformer_nosign/vsl_model_fp32.tflite"],
        "labels": "archive/models/cpu_holistic/models/vsl400_conformer_nosign/labels.json",
        "extractor": "cpu",
        "hardware": "CPU only",
    },
    "bilstm": {
        "name": "VSL400 2-Layer BiLSTM Baseline (400w — 77.5% Top-1) [CPU only]",
        "models": ["models/vsl400_bilstm/vsl_model_fp32.tflite"],
        "labels": "models/vsl400_bilstm/labels.json",
        "extractor": "cpu",
        "hardware": "CPU only",
    },
    "v3_bilstm": {
        "name": "ViSign BiLSTM Early Baseline (100w + rest — 71.2% Top-1) [CPU only]",
        "models": ["models/v3_bilstm/vsl_model_fp32.tflite"],
        "labels": "models/v3_bilstm/labels.json",
        "extractor": "cpu",
        "hardware": "CPU only",
    },
}

EVAL_REPORT_PATHS = {
    "vsl400_conformer_mv_s3": "models/vsl400_conformer_mv_s3/report/per_class_test.csv",
    "vsl400_conformer_mv_s2": "models/vsl400_conformer_mv_s2/report/per_class_test.csv",
    "vsl400_conformer_mv_s1": "models/vsl400_conformer_mv_s1/report/per_class_test.csv",
    "vsl400_conformer": "models/vsl400_conformer/report/per_class_test.csv",
    "vsl400_conformer_s2": "models/vsl400_conformer_s2/report/per_class_test.csv",
    "vsl400_conformer_s3": "models/vsl400_conformer_s3/report/per_class_test.csv",
    "qipedc_cross_dataset": "reports/qipedc_cross_dataset/per_class_test.csv",
    "cpu_conformer": "archive/models/cpu_holistic/models/vsl400_conformer/report/per_class_test.csv",
    "cpu_nosign": "archive/models/cpu_holistic/models/vsl400_conformer_nosign/report/per_class_test.csv",
    "vsl400_bilstm": "models/vsl400_bilstm/report/per_class_test.csv",
    "v3_bilstm": "models/v3_bilstm/report/per_class_test.csv",
}


def transcode_web_mp4(src_vid: Path, dst_mp4: Path, scale_w: int = 0) -> Path:
    """Transcode OpenCV mp4v to browser-universal H.264 MP4 (+faststart, even dims), with VP8 WebM fallback."""
    if dst_mp4.exists() and dst_mp4.stat().st_size > 0:
        return dst_mp4
    if shutil.which("ffmpeg"):
        tmp = dst_mp4.with_suffix(".tmp.mp4")
        vf_str = f"scale={scale_w}:-2" if scale_w else "scale=trunc(iw/2)*2:trunc(ih/2)*2"
        r = subprocess.run(
            ["ffmpeg", "-y", "-i", str(src_vid), "-vf", vf_str,
             "-c:v", "libx264", "-profile:v", "baseline", "-level", "3.1",
             "-preset", "veryfast", "-crf", "23",
             "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an", str(tmp)],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        if r.returncode == 0 and tmp.exists() and tmp.stat().st_size > 0:
            os.replace(tmp, dst_mp4)
            return dst_mp4
        if tmp.exists():
            tmp.unlink()
        # Fallback to VP8 WebM if libx264 unavailable
        webm = dst_mp4.with_suffix(".webm")
        tmp_w = webm.with_suffix(".tmp.webm")
        r2 = subprocess.run(
            ["ffmpeg", "-y", "-i", str(src_vid), "-vf", vf_str,
             "-c:v", "libvpx", "-deadline", "realtime", "-cpu-used", "6",
             "-b:v", "1M", "-pix_fmt", "yuv420p", "-an", str(tmp_w)],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        if r2.returncode == 0 and tmp_w.exists() and tmp_w.stat().st_size > 0:
            os.replace(tmp_w, webm)
            return webm
        if tmp_w.exists():
            tmp_w.unlink()
    return src_vid


app = FastAPI(
    title="VSL Translator API",
    description="400-word Vietnamese Sign Language Video & Live Translator (3x Multi-View Conformer Ensemble: 91.3% Top-1 / 98.5% Top-5)",
    version="3.1.0",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount("/figures", StaticFiles(directory=str(FIGURES_DIR)), name="figures")
app.mount("/jobs", StaticFiles(directory=str(UPLOAD_DIR)), name="jobs")


def _span_motion(span):
    """Return (max_wrist_disp, max_finger_std) across visible hand slots in a 183-D feature span.
    Real VSL400 signs have w_disp >= 0.18 or f_std >= 0.60; a motionless held hand stays near 0.01-0.06."""
    arr = np.asarray(span, dtype=np.float32)
    if arr.ndim != 2 or len(arr) < 2 or arr.shape[1] < 132:
        return 0.0, 0.0
    w_disp, f_std = 0.0, 0.0
    for off in (0, 66):
        vis = arr[:, off + 65] > 0.5
        if int(vis.sum()) >= 2:
            w = arr[vis, off + 63:off + 65]
            f = arr[vis, off:off + 63]
            wd = float(np.linalg.norm(w.max(axis=0) - w.min(axis=0)))
            fs = float(np.linalg.norm(f.std(axis=0)))
            if wd > w_disp:
                w_disp = wd
            if fs > f_std:
                f_std = fs
    return w_disp, f_std


class LiveSession:
    """Manages a single background webcam + MediaPipe v3 + TFLite live recognition loop + sentence buffer."""

    def __init__(self):
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None
        self._jpg = None
        self._llm_model = "qwen2.5:3b"
        self._lang = "vi"
        self._auto_translate = True
        self._last_commit_t = 0.0
        self._rest_since = None
        self._translated_len = 0
        self.state = {
            "running": False, "word": "", "conf": 0.0, "top3": [],
            "status": "Stopped", "fps": 0.0, "hand": "no", "error": "",
            "buffer": [], "sentence": "", "sentence_backend": "", "sentence_ms": 0.0,
        }

    def start(self, source=0, preset="single", conf=0.70, mirror=True, enhance=False,
              llm="qwen2.5:3b", auto_translate=True, lang="vi"):
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return self.state
            self._stop.clear()
            self._jpg = None
            self._llm_model = llm
            self._lang = "en" if str(lang).lower().startswith("en") else "vi"
            self._auto_translate = auto_translate
            self._last_commit_t = 0.0
            self._rest_since = None
            self._translated_len = 0
            self.state = {
                "running": True, "word": "", "conf": 0.0, "top3": [],
                "status": "Starting camera...", "fps": 0.0, "hand": "no", "error": "",
                "buffer": [], "sentence": "", "sentence_backend": "", "sentence_ms": 0.0,
            }
            self._thread = threading.Thread(
                target=self._run, args=(source, preset, conf, mirror, enhance), daemon=True
            )
            self._thread.start()
            return self.state

    def stop(self):
        self._stop.set()
        t = self._thread
        if t is not None and t.is_alive():
            t.join(timeout=3.0)
        with self._lock:
            self._jpg = None
            self.state.update(running=False, status="Stopped", word="", conf=0.0, top3=[], fps=0.0, hand="no")
        return self.state

    def undo(self):
        with self._lock:
            if self.state["buffer"]:
                self.state["buffer"].pop()
                self._translated_len = 0
                if not self.state["buffer"]:
                    self.state.update(sentence="", sentence_backend="", sentence_ms=0.0)
            return self.state

    def clear_buffer(self):
        with self._lock:
            self.state["buffer"] = []
            self.state.update(sentence="", sentence_backend="", sentence_ms=0.0)
            self._translated_len = 0
            return self.state

    def replace_last(self, new_word: str):
        with self._lock:
            if self.state["buffer"]:
                self.state["buffer"][-1]["word"] = new_word
                self.state["buffer"][-1]["conf"] = 1.0
                self._translated_len = 0
            return self.state

    def translate_now(self, llm: str = None, lang: str = None):
        with self._lock:
            if llm:
                self._llm_model = llm
            if lang:
                self._lang = "en" if str(lang).lower().startswith("en") else "vi"
            buf = list(self.state["buffer"])
            model = self._llm_model
            out_lang = self._lang
        if not buf:
            return self.state
        res = g2v.translate_sequence(buf, model=model, lang=out_lang)
        with self._lock:
            self.state.update(
                sentence=res["sentence"],
                sentence_backend=res["backend"] + (" (fallback)" if res.get("fallback") else ""),
                sentence_ms=res["latency_ms"],
            )
            self._translated_len = len(buf)
            return self.state

    def get_jpg(self):
        with self._lock:
            return self._jpg

    def _run(self, source, preset_key, conf, mirror, enhance):
        cap = None
        hands = None
        try:
            cfg = MODEL_PRESETS.get(preset_key, MODEL_PRESETS["ens3"])
            labels_path = ROOT / cfg["labels"]
            models_list = [vm.WordModel(ROOT / m, labels_path, use_gpu=False) for m in cfg["models"]]
            words = models_list[0]
            kw = {"enhance": True} if enhance else {}
            prev_ext_env = os.environ.get("VSL_EXTRACTOR")
            os.environ["VSL_EXTRACTOR"] = cfg.get("extractor", "gpu")
            try:
                hands = vf.make_extractor(0.5, tracking=True, track_conf=0.5, crop_hands=True,
                                          preset="v3", refine_face=False, raise_level=1.35, **kw)
            finally:
                if prev_ext_env is None:
                    os.environ.pop("VSL_EXTRACTOR", None)
                else:
                    os.environ["VSL_EXTRACTOR"] = prev_ext_env

            cap = cv2.VideoCapture(int(source))
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            cap.set(cv2.CAP_PROP_FPS, 30)
            if not cap.isOpened():
                raise RuntimeError(f"Could not open camera index {source}")

            window, short_win, min_frames, release, smooth, margin, stable, pred_every = 42, 18, 12, 4, 0.35, 0.12, 2, 2
            buf = deque(maxlen=window)
            raised_hist = deque(maxlen=window)
            last_shown, last_guess, fps, t_prev, frame_i = None, None, 0.0, None, 0
            streak, candidate, p_smooth = 0, None, None
            rested_since_commit = True
            hand_still = False
            ema_cap = ema_mp = ema_pose = ema_face = ema_hand = ema_cls = ema_enc = 0.0

            while not self._stop.is_set():
                t_c0 = time.perf_counter()
                ok, frame = cap.read()
                t_c1 = time.perf_counter()
                if not ok:
                    time.sleep(0.01)
                    continue
                frame_i += 1
                now = time.perf_counter()
                if t_prev is not None:
                    dt = max(now - t_prev, 1e-6)
                    fps = 0.9 * fps + 0.1 / dt if fps else 1.0 / dt
                t_prev = now
                # Center-crop 16:9 webcam (1280x720) to 1:1 square (720x720) to match VSL400 1080x1080 aspect.
                # Prevents 0.56x horizontal handshape distortion in normalized landmark coordinates.
                fh, fw = frame.shape[:2]
                if fw > fh:
                    x0 = (fw - fh) // 2
                    frame = np.ascontiguousarray(frame[:, x0:x0 + fh])
                cam_h, cam_w = frame.shape[:2]

                # IMPORTANT: run MediaPipe on the UNFLIPPED frame so the signer's right hand stays in
                # slot 1 (matching VSL400 training). Only flip the preview JPEG at the end if mirror=True.
                full = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                vec, seen = hands(vf.to_rgb_small(frame, max_side=480), full_rgb=full)
                t_mp = time.perf_counter()
                pm, fm, hm = getattr(hands, "last_ms", (0.0, 0.0, 0.0))
                cap_ms = (t_c1 - t_c0) * 1000.0
                mp_ms = (t_mp - t_c1) * 1000.0
                cls_ms = 0.0
                if frame_i in (5, 15) or frame_i % 60 == 0:
                    print(f"[LIVE] f={frame_i} fps={fps:.1f} cap={cap_ms:.1f}ms "
                          f"mp={mp_ms:.1f}ms (pose={pm:.1f} face={fm:.1f} hand={hm:.1f})", flush=True)
                last = getattr(hands, "last", {}) or {}
                raised = bool(last.get("any_raised", seen))
                buf.append(vec)
                raised_hist.append(raised)
                vm.draw_extractor(frame, last, draw_pose=True)

                recent = list(raised_hist)[-release:]
                raised_idx = [i for i, r in enumerate(raised_hist) if r]
                resting = sum(recent) < 2 or len(raised_idx) < min_frames

                status_txt = ""
                if resting:
                    hand_still = False
                    if sum(recent) < 2:
                        last_shown, last_guess, candidate, streak, p_smooth = None, None, None, 0, None
                        rested_since_commit = True
                        status_txt = "Resting (hands down)"
                        if self._rest_since is None:
                            self._rest_since = now
                        if (self._auto_translate and (now - self._rest_since) >= 1.2
                                and len(self.state["buffer"]) > 0
                                and self._translated_len != len(self.state["buffer"])):
                            self._translated_len = len(self.state["buffer"])
                            threading.Thread(target=self.translate_now, daemon=True).start()
                    else:
                        self._rest_since = None
                        status_txt = f"Signing... ({len(raised_idx)}/{min_frames})"
                else:
                    self._rest_since = None
                    if frame_i % pred_every == 0:
                        # Dual-window live decoder + signing motion gate:
                        # Block closed-set softmax hallucinations (e.g. 'Chạy') when a flat hand is held motionless.
                        lo, hi = raised_idx[0], raised_idx[-1]
                        active = list(buf)[lo:hi + 1]
                        wd_all, fs_all = _span_motion(active)
                        wd_rec, fs_rec = _span_motion(active[-10:])
                        has_motion = (wd_all >= 0.18) or (fs_all >= 0.60)
                        recent_still = len(active) >= 10 and (wd_rec < 0.09) and (fs_rec < 0.35)
                        if not has_motion or recent_still:
                            hand_still = True
                            last_shown, last_guess, candidate, streak, p_smooth = None, None, None, 0, None
                            if recent_still:
                                # Flush stale initial-raise frames so holding a hand flat never re-triggers
                                tail_b = list(buf)[-4:]
                                tail_r = list(raised_hist)[-4:]
                                buf.clear(); buf.extend(tail_b)
                                raised_hist.clear(); raised_hist.extend(tail_r)
                        else:
                            hand_still = False
                            t_cls0 = time.perf_counter()

                            def _score_span(span):
                                idx_s = vf.sample_indices(len(span))
                                seq_in = np.stack([span[i] for i in idx_s])
                                if len(models_list) == 1:
                                    return words.probs(seq_in)
                                return np.mean([m.probs(seq_in) for m in models_list], axis=0)

                            p_full = _score_span(active)
                            if len(active) >= short_win + 2:
                                short_span = active[-short_win:]
                                wd_s, fs_s = _span_motion(short_span)
                                if wd_s >= 0.14 or fs_s >= 0.50:
                                    p_short = _score_span(short_span)
                                    # Prefer short window only when clearly more confident (+0.05 bias for full compound sign)
                                    p = p_short if float(p_short.max()) > float(p_full.max()) + 0.05 else p_full
                                else:
                                    p = p_full
                            else:
                                p = p_full
                            cls_ms = (time.perf_counter() - t_cls0) * 1000.0
                            p_smooth = p if p_smooth is None else smooth * p_smooth + (1 - smooth) * p
                            top = words.top(p_smooth)
                            (w1, p1), (_, p2) = top[0], top[1]
                            last_guess = (w1, p1) if w1 != "no_sign" else None
                            fast_hit = p1 >= max(conf, 0.82) and (p1 - p2) >= 0.30
                            if w1 != "no_sign" and p1 >= conf and (p1 - p2) >= margin:
                                streak = streak + 1 if w1 == candidate else 1
                                candidate = w1
                                if streak >= stable or fast_hit:
                                    last_shown = [(w, pr) for w, pr in top if w != "no_sign"]
                                    # Commit word to sentence buffer if different from previous or after rest/cooldown
                                    committed = False
                                    with self._lock:
                                        cur_buf = self.state["buffer"]
                                        prev_w = cur_buf[-1]["word"] if cur_buf else None
                                        can_commit = (w1 != prev_w and (now - self._last_commit_t) >= 0.65) or (
                                            w1 == prev_w and rested_since_commit and (now - self._last_commit_t) >= 1.5
                                        )
                                        if can_commit:
                                            cur_buf.append({
                                                "word": w1,
                                                "conf": round(p1, 4),
                                                "top3": [[w, round(pr, 4)] for w, pr in last_shown[:3]],
                                            })
                                            self._last_commit_t = now
                                            rested_since_commit = False
                                            committed = True
                                            # Instant word-by-word offline sentence preview (< 1 ms)
                                            self.state["sentence"] = g2v.rule_based_vi(g2v.normalize_slots(cur_buf))
                                            self.state["sentence_backend"] = "live preview"
                                            self.state["sentence_ms"] = 0.0
                                    if committed:
                                        # Flush old sign frames immediately so the next word starts clean without lowering hands
                                        tail_b = list(buf)[-4:]
                                        tail_r = list(raised_hist)[-4:]
                                        buf.clear(); buf.extend(tail_b)
                                        raised_hist.clear(); raised_hist.extend(tail_r)
                                        p_smooth, candidate, streak = None, None, 0
                            else:
                                candidate, streak, last_shown = None, 0, None
                    if hand_still:
                        status_txt = "Hand still (move hand to sign)"
                    elif last_shown:
                        status_txt = "Signing"
                    elif last_guess:
                        status_txt = f"Low conf: {last_guess[0]} ({last_guess[1]*100:.0f}%)"
                    else:
                        status_txt = "No confident word"

                t_enc0 = time.perf_counter()
                h, w = frame.shape[:2]
                if w > 800:
                    frame = cv2.resize(frame, (800, int(h * 800 / w)), interpolation=cv2.INTER_AREA)
                if mirror:
                    frame = cv2.flip(frame, 1)
                ok_enc, enc = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 78])
                enc_ms = (time.perf_counter() - t_enc0) * 1000.0

                a = 0.15 if frame_i > 1 else 1.0
                ema_cap = (1 - a) * ema_cap + a * cap_ms
                ema_mp = (1 - a) * ema_mp + a * mp_ms
                ema_pose = (1 - a) * ema_pose + a * pm
                ema_face = (1 - a) * ema_face + a * fm
                ema_hand = (1 - a) * ema_hand + a * hm
                if cls_ms > 0:
                    ema_cls = (1 - a) * ema_cls + a * cls_ms if ema_cls else cls_ms
                ema_enc = (1 - a) * ema_enc + a * enc_ms
                proc_ms = max(ema_mp + ema_cls / pred_every + ema_enc, 0.1)

                with self._lock:
                    if ok_enc:
                        self._jpg = enc.tobytes()
                    self.state.update(
                        running=True,
                        word=last_shown[0][0] if last_shown else "",
                        conf=round(last_shown[0][1], 4) if last_shown else 0.0,
                        top3=[[w, round(pr, 4)] for w, pr in (last_shown or [])],
                        status=status_txt,
                        fps=round(fps, 1),
                        hand="up" if raised else ("seen" if seen else "no"),
                        perf={
                            "fps": round(fps, 1),
                            "max_fps": round(1000.0 / proc_ms, 1),
                            "cap_ms": round(ema_cap, 1),
                            "mp_ms": round(ema_mp, 1),
                            "pose_ms": round(ema_pose, 1),
                            "face_ms": round(ema_face, 1),
                            "hand_ms": round(ema_hand, 1),
                            "cls_ms": round(ema_cls, 2),
                            "enc_ms": round(ema_enc, 1),
                            "res": f"{cam_w}x{cam_h}",
                            "extractor": getattr(hands, "backend", "MediaPipe"),
                            "classifier": getattr(words, "backend", "TFLite"),
                        },
                        error="",
                    )
        except Exception as e:
            import traceback
            traceback.print_exc()
            with self._lock:
                self.state.update(running=False, status="Error", error=str(e))
        finally:
            if cap is not None:
                cap.release()
            if hands is not None:
                try:
                    hands.close()
                except Exception:
                    pass
            with self._lock:
                self.state["running"] = False


LIVE = LiveSession()
atexit.register(LIVE.stop)


INDEX_HTML = """<!doctype html>
<html lang="vi">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>VSL Translator</title>
<style>
  :root {
    --bg: #f6f6f4;
    --surface: #ffffff;
    --border: #dfdfd9;
    --text: #1c1c1a;
    --muted: #65655e;
    --accent: #1f3a5f;
    --accent-hover: #162b47;
    --soft: #eff2f6;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.5;
  }
  header {
    background: var(--surface);
    border-bottom: 1px solid var(--border);
    padding: 16px 28px;
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 12px;
  }
  header h1 { margin: 0; font-size: 18px; font-weight: 600; letter-spacing: -0.01em; }
  .subtitle { color: var(--muted); font-size: 13px; margin-left: 10px; font-weight: 400; }
  .api-link { color: var(--muted); text-decoration: none; font-size: 13px; }
  .api-link:hover { color: var(--text); text-decoration: underline; }

  nav.tabs {
    background: var(--surface);
    border-bottom: 1px solid var(--border);
    padding: 0 28px;
    display: flex;
    gap: 24px;
  }
  .tab {
    padding: 11px 2px;
    cursor: pointer;
    border: none;
    background: none;
    color: var(--muted);
    font-size: 14px;
    font-weight: 500;
    border-bottom: 2px solid transparent;
    margin-bottom: -1px;
  }
  .tab:hover { color: var(--text); }
  .tab.active { color: var(--accent); border-bottom-color: var(--accent); font-weight: 600; }

  main { max-width: 1080px; margin: 24px auto; padding: 0 20px 56px; }
  .panel { display: none; }
  .panel.active { display: block; }

  .card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 20px 22px;
    margin-bottom: 18px;
  }
  .card h2 { margin: 0 0 14px; font-size: 15px; font-weight: 600; color: var(--text); }
  .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 18px; align-items: start; }
  .grid-2 { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
  @media (max-width: 820px) { .grid, .grid-2 { grid-template-columns: 1fr; } }

  label { display: block; font-size: 12px; font-weight: 500; color: var(--muted); margin: 12px 0 5px; }
  label:first-of-type { margin-top: 0; }
  select, input[type=file], input[type=text] {
    width: 100%;
    padding: 8px 10px;
    border: 1px solid var(--border);
    border-radius: 5px;
    background: var(--surface);
    color: var(--text);
    font-size: 13.5px;
  }
  select:focus, input[type=text]:focus { outline: none; border-color: var(--accent); }

  button.primary {
    margin-top: 16px;
    width: 100%;
    padding: 10px 14px;
    border: none;
    border-radius: 5px;
    background: var(--accent);
    color: #fff;
    font-size: 14px;
    font-weight: 500;
    cursor: pointer;
  }
  button.primary:hover { background: var(--accent-hover); }
  button.primary:disabled { opacity: 0.55; cursor: wait; }
  button.primary.stop { background: #991b1b; }
  button.primary.stop:hover { background: #7f1d1d; }
  .live-box {
    width: 100%;
    min-height: 320px;
    max-height: 460px;
    border-radius: 5px;
    background: #141413;
    border: 1px solid var(--border);
    display: flex;
    align-items: center;
    justify-content: center;
    overflow: hidden;
    color: #999;
    font-size: 13.5px;
  }
  .live-box img { width: 100%; height: auto; display: block; }
  .meta-row { display: flex; justify-content: space-between; font-size: 13px; color: var(--muted); padding: 6px 0; border-bottom: 1px solid #f0f0ec; }
  .check-row { display: flex; gap: 16px; margin-top: 12px; font-size: 13.5px; color: var(--text); }
  .check-row label { display: inline-flex; align-items: center; gap: 6px; margin: 0; font-size: 13.5px; color: var(--text); cursor: pointer; }
  .check-row input { width: auto; }
  .chip-bar { display: flex; flex-wrap: wrap; gap: 6px; min-height: 34px; padding: 8px; background: var(--bg); border: 1px solid var(--border); border-radius: 5px; }
  .chip { padding: 4px 10px; background: var(--surface); border: 1px solid var(--border); border-radius: 4px; font-size: 13.5px; font-weight: 500; }
  .chip-alt { padding: 3px 9px; background: var(--soft); border: 1px solid #cbd5e1; border-radius: 4px; font-size: 12.5px; color: var(--accent); cursor: pointer; }
  .chip-alt:hover { background: var(--accent); color: #fff; }
  .btn-row { display: flex; gap: 8px; margin-top: 10px; }
  .btn-sec { padding: 7px 12px; border: 1px solid var(--border); border-radius: 5px; background: var(--surface); color: var(--text); font-size: 13px; cursor: pointer; }
  .btn-sec:hover { background: var(--bg); }
  .sent-box { margin-top: 10px; padding: 14px 16px; background: var(--soft); border: 1px solid #cbd5e1; border-radius: 5px; font-size: 17px; font-weight: 600; color: var(--accent); }
  .sent-box.empty { background: var(--bg); border-color: var(--border); color: var(--muted); font-size: 13.5px; font-weight: 400; }

  .view-bar { display: flex; gap: 6px; margin-bottom: 12px; }
  .view-btn {
    padding: 6px 12px;
    border: 1px solid var(--border);
    border-radius: 5px;
    background: var(--surface);
    color: var(--text);
    font-size: 13px;
    cursor: pointer;
  }
  .view-btn:hover { background: var(--bg); }
  .view-btn.active { background: var(--accent); color: #fff; border-color: var(--accent); }

  video {
    width: 100%;
    max-height: 400px;
    border-radius: 5px;
    background: #111;
    display: block;
  }
  .gloss-box {
    margin-top: 12px;
    padding: 12px 14px;
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: 5px;
    font-size: 18px;
    font-weight: 600;
    color: var(--text);
  }
  .gloss-box.empty { color: var(--muted); font-size: 13.5px; font-weight: 400; }
  .links { margin-top: 10px; font-size: 13px; }
  .links a { color: var(--accent); text-decoration: none; margin-right: 14px; font-weight: 500; }
  .links a:hover { text-decoration: underline; }
  .status { margin: 10px 0 0; font-size: 13px; color: var(--muted); }

  table { width: 100%; border-collapse: collapse; font-size: 13.5px; font-variant-numeric: tabular-nums; }
  th, td { padding: 8px 10px; border-bottom: 1px solid var(--border); text-align: left; }
  th { font-size: 12px; font-weight: 600; color: var(--muted); background: var(--bg); }
  tr:last-child td { border-bottom: none; }

  .word-count { font-size: 12px; color: var(--muted); margin: 8px 0 6px; }
  .word-list {
    max-height: 380px;
    overflow-y: auto;
    border: 1px solid var(--border);
    border-radius: 5px;
  }
  .word-item {
    padding: 8px 12px;
    font-size: 14px;
    cursor: pointer;
    border-bottom: 1px solid #f0f0ec;
  }
  .word-item:last-child { border-bottom: none; }
  .word-item:hover { background: var(--bg); }
  .word-item.selected { background: var(--soft); color: var(--accent); font-weight: 600; }

  .cmd {
    display: block;
    padding: 12px 14px;
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: 5px;
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 12.5px;
    color: var(--text);
    overflow-x: auto;
    white-space: pre-wrap;
    word-break: break-all;
  }
  .fig {
    width: 100%;
    border: 1px solid var(--border);
    border-radius: 5px;
    margin-bottom: 14px;
    background: #fff;
    display: block;
  }
</style>
</head>
<body>
<header>
  <div>
    <h1 style="display:inline">VSL Translator</h1>
    <span class="subtitle" data-i18n="subtitle">Vietnamese Sign Language · 400 words</span>
  </div>
  <div style="display:flex;align-items:center;gap:12px">
    <div style="display:inline-flex;border:1px solid var(--border);border-radius:5px;overflow:hidden">
      <button id="langViBtn" class="view-btn" style="border:none;border-radius:0;padding:4px 10px" onclick="setUiLang('vi')">VI</button>
      <button id="langEnBtn" class="view-btn active" style="border:none;border-radius:0;padding:4px 10px" onclick="setUiLang('en')">EN</button>
    </div>
    <a class="api-link" href="/docs" target="_blank" data-i18n="apiDocs">API Docs</a>
  </div>
</header>

<nav class="tabs">
  <button class="tab active" onclick="showTab('translate', this)" data-i18n="tabTranslate">Video Translation</button>
  <button class="tab" onclick="showTab('live', this)" data-i18n="tabLive">Live Camera</button>
  <button class="tab" onclick="showTab('results', this)" data-i18n="tabEval">Evaluation</button>
</nav>

<main>
  <section id="translate" class="panel active">
    <div class="grid">
      <div class="card">
        <h2 data-i18n="inputVideo">Input Video</h2>
        <label data-i18n="videoFile">Video file (.mp4, .mov, .avi)</label>
        <input id="vidFile" type="file" accept="video/*">
        <label data-i18n="model">Model</label>
        <select id="preset">
          <option value="ens3">3x Multi-View Conformer Ensemble (400w — 91.3% Top-1 / 98.5% Top-5) [CPU + GPU]</option>
          <option value="single">Single Multi-View Conformer (400w — 90.5% Top-1 / 98.2% Top-5) [CPU + GPU]</option>
          <option value="front_ens3">3x Front-Only Conformer Ensemble (400w — 89.1% Top-1 / 97.7% Top-5) [CPU + GPU]</option>
          <option value="cpu_ens3">3x Legacy Conformer Ensemble (400w — 89.1% Top-1) [CPU only]</option>
          <option value="cpu_nosign">Legacy Conformer + no_sign (400w + rest — 87.8% Top-1) [CPU only]</option>
          <option value="bilstm">VSL400 2-Layer BiLSTM Baseline (400w — 77.5% Top-1) [CPU only]</option>
          <option value="v3_bilstm">ViSign BiLSTM Early Baseline (100w + rest — 71.2% Top-1) [CPU only]</option>
        </select>
        <div class="grid-2">
          <div>
            <label data-i18n="segmentation">Segmentation</label>
            <select id="mode">
              <option value="auto">Auto (&le;4.5s clip, &gt;4.5s multi)</option>
              <option value="clip">Single sign</option>
              <option value="multi">Multi-sign video</option>
            </select>
          </div>
          <div>
            <label data-i18n="tta">Timing Mode</label>
            <select id="tta">
              <option value="5" data-i18n="tta5">Multi-window (5x, trims pauses — recommended)</option>
              <option value="1" data-i18n="tta1">Full clip only (1x, exact boundaries)</option>
            </select>
          </div>
        </div>
        <div class="grid-2">
          <div>
            <label data-i18n="stage2Llm">Sentence LLM (Stage 2)</label>
            <select id="vidLlm">
              <option value="qwen2.5:3b">qwen2.5:3b (Ollama — best) [GPU / CPU fallback]</option>
              <option value="qwen2.5:1.5b">qwen2.5:1.5b (Ollama — fastest) [GPU / CPU fallback]</option>
              <option value="gemma3:4b">gemma3:4b (Ollama — high fluency) [GPU / CPU fallback]</option>
              <option value="offline">Offline rule-based [CPU only]</option>
            </select>
          </div>
          <div>
            <label data-i18n="outLang">Output Language</label>
            <select id="vidLang">
              <option value="vi">Tiếng Việt</option>
              <option value="en">English</option>
            </select>
          </div>
        </div>
        <button id="runBtn" class="primary" onclick="runTranslate()" data-i18n="translateBtn">Translate</button>
        <p id="status" class="status"></p>
      </div>

      <div class="card">
        <h2 data-i18n="resultTitle">Result</h2>
        <video id="outVid" controls playsinline preload="auto"></video>
        <div id="viSent" class="sent-box empty" data-i18n="sentPlaceholder">Translated sentence will appear here.</div>
        <div id="gloss" class="gloss-box empty" style="font-size:14px">Gloss: —</div>
        <div id="dlLinks" class="links"></div>
      </div>
    </div>

    <div class="card" id="segCard" style="display:none">
      <h2 data-i18n="segmentsTitle">Segments</h2>
      <table>
        <thead>
          <tr><th>Time</th><th>Status</th><th>Prediction</th><th>Confidence</th><th>Top-5</th></tr>
        </thead>
        <tbody id="segBody"></tbody>
      </table>
    </div>
  </section>

  <section id="live" class="panel">
    <div class="grid">
      <div class="card">
        <h2 data-i18n="webcamFeed">Webcam Feed</h2>
        <div class="live-box" id="liveBox">
          <img id="liveFeed" style="display:none" alt="Live camera feed">
          <span id="livePlaceholder" data-i18n="camOff">Camera is off. Click "Start Live Camera" to begin.</span>
        </div>
        <div class="check-row">
          <label><input id="liveMirror" type="checkbox" checked> <span data-i18n="mirrorImg">Mirror image</span></label>
          <label><input id="liveEnhance" type="checkbox"> <span data-i18n="lowLight">Low-light boost</span></label>
          <label><input id="liveAutoTr" type="checkbox" checked> <span data-i18n="autoTr">Auto-translate on rest</span></label>
        </div>
        <div class="grid-2" style="margin-top:8px">
          <div>
            <label data-i18n="camIndex">Camera Index</label>
            <select id="liveSource">
              <option value="0">Camera 0 (default)</option>
              <option value="1">Camera 1</option>
              <option value="2">Camera 2</option>
            </select>
          </div>
          <div>
            <label><span data-i18n="confThr">Confidence Threshold</span> (<span id="confVal">0.70</span>)</label>
            <input id="liveConf" type="range" min="0.30" max="0.95" step="0.05" value="0.70"
                   oninput="document.getElementById('confVal').textContent=parseFloat(this.value).toFixed(2)"
                   style="width:100%;margin-top:8px">
          </div>
        </div>
        <label data-i18n="model">Model</label>
        <select id="livePreset">
          <option value="ens3">3x Multi-View Conformer Ensemble (400w — 91.3% Top-1) [CPU + GPU]</option>
          <option value="single">Single Multi-View Conformer (400w — 90.5% Top-1) [CPU + GPU]</option>
          <option value="front_ens3">3x Front-Only Conformer Ensemble (400w — 89.1% Top-1) [CPU + GPU]</option>
          <option value="cpu_nosign">Legacy Conformer + no_sign (400w + rest — 87.8%) [CPU only]</option>
          <option value="cpu_ens3">3x Legacy Conformer Ensemble (400w — 89.1%) [CPU only]</option>
          <option value="bilstm">VSL400 2-Layer BiLSTM (400w — 77.5%) [CPU only]</option>
          <option value="v3_bilstm">ViSign BiLSTM (100w + rest — 71.2%) [CPU only]</option>
        </select>
        <div class="grid-2">
          <div>
            <label data-i18n="stage2Llm">Sentence LLM (Stage 2)</label>
            <select id="liveLlm">
              <option value="qwen2.5:3b">qwen2.5:3b (Ollama — recommended) [GPU / CPU fallback]</option>
              <option value="qwen2.5:1.5b">qwen2.5:1.5b (Ollama — fastest) [GPU / CPU fallback]</option>
              <option value="gemma3:4b">gemma3:4b (Ollama — high fluency) [GPU / CPU fallback]</option>
              <option value="offline">Offline rule-based [CPU only]</option>
            </select>
          </div>
          <div>
            <label data-i18n="outLang">Output Language</label>
            <select id="liveLang" onchange="if(liveOn) liveTranslateNow()">
              <option value="vi">Tiếng Việt</option>
              <option value="en">English</option>
            </select>
          </div>
        </div>
        <button id="liveToggle" class="primary" onclick="toggleLive()" data-i18n="startCam">Start Live Camera</button>
        <p id="liveErr" class="status" style="color:#991b1b"></p>
      </div>

      <div class="card">
        <h2 data-i18n="livePredTitle">Live Prediction &amp; Sentence Builder</h2>
        <div id="liveWord" class="gloss-box empty" data-i18n="camStopped">Camera stopped</div>
        <div class="meta-row"><span data-i18n="statusLbl">Status</span><strong id="liveStatus">Stopped</strong></div>
        <div class="meta-row"><span data-i18n="confLbl">Confidence</span><strong id="liveConfOut">—</strong></div>
        <div class="meta-row">
          <span data-i18n="handsFps">Hands / FPS</span>
          <span>
            <strong id="liveHand">—</strong>
            <button class="chip-alt" id="perfToggle" onclick="togglePerf()" style="margin-left:8px" data-i18n="showStats">Show Stats</button>
          </span>
        </div>
        <div id="livePerfBox" style="display:none;margin-top:8px;padding:10px 12px;background:#f8f9fa;border:1px solid var(--border);border-radius:6px;font-size:12.5px">
          <div class="meta-row" style="padding:3px 0"><span>Webcam FPS / Pipeline Max</span><strong id="perfFps">—</strong></div>
          <div class="meta-row" style="padding:3px 0"><span>Camera Capture (cap)</span><strong id="perfCap">—</strong></div>
          <div class="meta-row" style="padding:3px 0"><span>MediaPipe Total (Pose / Face / Hand)</span><strong id="perfMp">—</strong></div>
          <div class="meta-row" style="padding:3px 0"><span>Conformer / Draw+JPEG</span><strong id="perfCls">—</strong></div>
          <div class="meta-row" style="padding:3px 0"><span>Extractor / Classifier</span><strong id="perfBack">—</strong></div>
        </div>

        <label style="margin-top:14px" data-i18n="glossBuf">Gloss Sequence Buffer</label>
        <div id="liveBuffer" class="chip-bar"><span style="color:var(--muted);font-size:13px" data-i18n="signPrompt">Sign words to build a sentence...</span></div>
        <div id="liveFixRow" style="margin-top:6px;display:none;font-size:12.5px;color:var(--muted)">
          <span data-i18n="replaceLast">Replace last word:</span> <span id="liveFixChips"></span>
        </div>
        <div class="btn-row">
          <button class="btn-sec" onclick="liveTranslateNow()" data-i18n="translateNow">Translate Now</button>
          <button class="btn-sec" onclick="liveUndo()" data-i18n="undoBtn">Undo</button>
          <button class="btn-sec" onclick="liveClear()" data-i18n="clearBtn">Clear</button>
        </div>

        <label style="margin-top:14px"><span data-i18n="outSentence">Translated Sentence</span> <span id="liveSentMeta" style="font-weight:400"></span></label>
        <div id="liveSentence" class="sent-box empty" data-i18n="restHint">Pause with hands down (2s) or click "Translate Now".</div>
      </div>
    </div>
  </section>

  <section id="results" class="panel">
    <div class="card">
      <h2 data-i18n="perWordTitle">Per-Word Accuracy &amp; F1 (400 Words)</h2>
      <div class="grid-2" style="margin-bottom:10px">
        <div>
          <label data-i18n="searchWord">Search Word</label>
          <input id="evalSearch" type="text" placeholder="Filter word (e.g. Anh, Bố, Phở)..." oninput="renderPerWord()">
        </div>
        <div class="grid-2">
          <div>
            <label data-i18n="model">Model</label>
            <select id="evalModel" onchange="loadPerWord()">
              <option value="vsl400_conformer_mv_s3">Multi-View Conformer s3 (400w — 90.5% Top-1 / 98.2% Top-5) [CPU + GPU]</option>
              <option value="vsl400_conformer_mv_s2">Multi-View Conformer s2 (400w — 90.0% Top-1 / 98.1% Top-5) [CPU + GPU]</option>
              <option value="vsl400_conformer_mv_s1">Multi-View Conformer s1 (400w — 90.0% Top-1 / 97.7% Top-5) [CPU + GPU]</option>
              <option value="vsl400_conformer">Front-Only Conformer s1 (400w — 87.3%) [CPU + GPU]</option>
              <option value="vsl400_conformer_s2">Conformer s2 (400w — 87.0%) [CPU + GPU]</option>
              <option value="vsl400_conformer_s3">Conformer s3 (400w — 87.1%) [CPU + GPU]</option>
              <option value="qipedc_cross_dataset">QIPEDC Zero-Shot Cross-Dataset (135w / 239 clips — 57.3% Top-1 / 67.0% Top-5)</option>
              <option value="cpu_conformer">Legacy Conformer (400w — 87.5%) [CPU only]</option>
              <option value="cpu_nosign">Legacy Conformer + no_sign (400w — 87.8%) [CPU only]</option>
              <option value="vsl400_bilstm">VSL400 2L BiLSTM (400w — 77.5%) [CPU only]</option>
              <option value="v3_bilstm">ViSign BiLSTM (100w — 71.2%) [CPU only]</option>
            </select>
          </div>
          <div>
            <label data-i18n="sortBy">Sort By</label>
            <select id="evalSort" onchange="renderPerWord()">
              <option value="f1_desc">F1: High to Low</option>
              <option value="f1_asc">F1: Low to High</option>
              <option value="acc_desc">Accuracy: High to Low</option>
              <option value="acc_asc">Accuracy: Low to High</option>
              <option value="name">Word (A–Z)</option>
            </select>
          </div>
        </div>
      </div>
      <div id="evalStats" class="word-count"></div>
      <div style="max-height:420px;overflow-y:auto;border:1px solid var(--border);border-radius:5px">
        <table>
          <thead>
            <tr><th>#</th><th data-i18n="colWord">Word</th><th data-i18n="colAcc">Accuracy (Recall)</th><th data-i18n="colPrec">Precision</th><th data-i18n="colF1">F1 Score</th><th>Test</th><th>Train</th></tr>
          </thead>
          <tbody id="evalBody"></tbody>
        </table>
      </div>
    </div>
    <div class="card">
      <h2 data-i18n="evalFigs">Evaluation Figures (Signer-Held-Out)</h2>
      <div id="figs"></div>
    </div>
  </section>
</main>

<script>
let liveOn = false, liveTimer = null, perWordRows = [], uiLang = 'en';
const I18N = {
  en: {
    subtitle: 'Vietnamese Sign Language · 400 words', apiDocs: 'API Docs',
    tabTranslate: 'Video Translation', tabLive: 'Live Camera', tabEval: 'Evaluation',
    inputVideo: 'Input Video', videoFile: 'Video file (.mp4, .mov, .avi)', model: 'Model',
    segmentation: 'Segmentation', tta: 'Timing Mode',
    tta5: 'Multi-window (5x, trims pauses — recommended)',
    tta1: 'Full clip only (1x, exact boundaries)',
    stage2Llm: 'Sentence LLM (Stage 2)',
    outLang: 'Output Language', translateBtn: 'Translate', resultTitle: 'Result',
    sentPlaceholder: 'Translated sentence will appear here.', segmentsTitle: 'Segments',
    webcamFeed: 'Webcam Feed', camOff: 'Camera is off. Click "Start Live Camera" to begin.',
    mirrorImg: 'Mirror image', lowLight: 'Low-light boost', autoTr: 'Auto-translate on rest',
    camIndex: 'Camera Index', confThr: 'Confidence Threshold',
    startCam: 'Start Live Camera', stopCam: 'Stop Live Camera',
    livePredTitle: 'Live Prediction & Sentence Builder', camStopped: 'Camera stopped',
    statusLbl: 'Status', confLbl: 'Confidence', handsFps: 'Hands / FPS',
    showStats: 'Show Stats', hideStats: 'Hide Stats',
    glossBuf: 'Gloss Sequence Buffer', signPrompt: 'Sign words to build a sentence...',
    replaceLast: 'Replace last word:', translateNow: 'Translate Now', undoBtn: 'Undo', clearBtn: 'Clear',
    outSentence: 'Translated Sentence', restHint: 'Pause with hands down (2s) or click "Translate Now".',
    vocabTitle: 'VSL400 Vocabulary', refClip: 'Reference Clip',
    perWordTitle: 'Per-Word Accuracy & F1 (400 Words)', searchWord: 'Search Word', sortBy: 'Sort By',
    colWord: 'Word', colAcc: 'Accuracy (Recall)', colPrec: 'Precision', colF1: 'F1 Score',
    evalFigs: 'Evaluation Figures (Signer-Held-Out)',
  },
  vi: {
    subtitle: 'Ngôn ngữ Ký hiệu Việt Nam · 400 từ', apiDocs: 'Tài liệu API',
    tabTranslate: 'Dịch Video', tabLive: 'Camera Trực Tiếp', tabEval: 'Đánh Giá',
    inputVideo: 'Video Đầu Vào', videoFile: 'Tệp video (.mp4, .mov, .avi)', model: 'Mô hình',
    segmentation: 'Phân đoạn ký hiệu', tta: 'Chế độ lấy mẫu thời gian',
    tta5: 'Đa khung (5x, lọc khoảng nghỉ — khuyên dùng)',
    tta1: 'Toàn bộ đoạn (1x, giữ nguyên biên)',
    stage2Llm: 'Mô hình ghép câu (Stage 2)',
    outLang: 'Ngôn ngữ đầu ra', translateBtn: 'Dịch Video', resultTitle: 'Kết Quả',
    sentPlaceholder: 'Câu dịch hoàn chỉnh sẽ hiển thị ở đây.', segmentsTitle: 'Chi Tiết Phân Đoạn',
    webcamFeed: 'Khung Hình Webcam', camOff: 'Camera đang tắt. Nhấn "Bật Camera" để bắt đầu.',
    mirrorImg: 'Lật gương hình', lowLight: 'Tăng sáng yếu', autoTr: 'Tự dịch khi hạ tay',
    camIndex: 'Chọn Camera', confThr: 'Ngưỡng tin cậy',
    startCam: 'Bật Camera', stopCam: 'Tắt Camera',
    livePredTitle: 'Nhận Diện & Ghép Câu Trực Tiếp', camStopped: 'Camera đang tắt',
    statusLbl: 'Trạng thái', confLbl: 'Độ tin cậy', handsFps: 'Tay / FPS',
    showStats: 'Xem Thông Số', hideStats: 'Ẩn Thông Số',
    glossBuf: 'Chuỗi Ký Hiệu Đã Nhận', signPrompt: 'Thực hiện ký hiệu để ghép câu...',
    replaceLast: 'Đổi từ vừa nhận:', translateNow: 'Dịch Ngay', undoBtn: 'Hoàn Tác', clearBtn: 'Xóa Hết',
    outSentence: 'Câu Dịch Hoàn Chỉnh', restHint: 'Hạ tay nghỉ 2 giây hoặc nhấn "Dịch Ngay".',
    vocabTitle: 'Từ Vựng VSL400', refClip: 'Video Mẫu',
    perWordTitle: 'Độ Chính Xác & F1 Từng Từ (400 Từ)', searchWord: 'Tìm Từ', sortBy: 'Sắp Xếp',
    colWord: 'Từ vựng', colAcc: 'Độ chính xác (Recall)', colPrec: 'Precision', colF1: 'Điểm F1',
    evalFigs: 'Biểu Đồ Đánh Giá (Signer-Held-Out)',
  },
};
function setUiLang(lang, syncOut = true){
  uiLang = lang === 'vi' ? 'vi' : 'en';
  localStorage.setItem('vsl_lang', uiLang);
  document.getElementById('langViBtn').classList.toggle('active', uiLang === 'vi');
  document.getElementById('langEnBtn').classList.toggle('active', uiLang === 'en');
  const dict = I18N[uiLang];
  document.querySelectorAll('[data-i18n]').forEach(el => {
    const k = el.getAttribute('data-i18n');
    if(dict[k]) el.textContent = dict[k];
  });
  const btn = document.getElementById('liveToggle');
  if(btn) btn.textContent = liveOn ? dict.stopCam : dict.startCam;
  const pBtn = document.getElementById('perfToggle');
  const pBox = document.getElementById('livePerfBox');
  if(pBtn && pBox) pBtn.textContent = pBox.style.display === 'none' ? dict.showStats : dict.hideStats;
  if(syncOut){
    document.getElementById('vidLang').value = uiLang;
    document.getElementById('liveLang').value = uiLang;
  }
}
function showTab(id, btn){
  document.querySelectorAll('.panel').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
  document.getElementById(id).classList.add('active');
  btn.classList.add('active');
}
async function toggleLive(){
  const btn = document.getElementById('liveToggle');
  const feed = document.getElementById('liveFeed');
  const ph = document.getElementById('livePlaceholder');
  const err = document.getElementById('liveErr');
  err.textContent = '';
  btn.disabled = true;
  try {
    if(!liveOn){
      const q = new URLSearchParams({
        source: document.getElementById('liveSource').value,
        preset: document.getElementById('livePreset').value,
        conf: document.getElementById('liveConf').value,
        mirror: document.getElementById('liveMirror').checked,
        enhance: document.getElementById('liveEnhance').checked,
        llm: document.getElementById('liveLlm').value,
        auto_translate: document.getElementById('liveAutoTr').checked,
        lang: document.getElementById('liveLang').value,
      });
      await fetch('/api/live/start?' + q.toString(), { method: 'POST' });
      liveOn = true;
      feed.src = '/api/live/stream?t=' + Date.now();
      feed.style.display = 'block';
      ph.style.display = 'none';
      btn.textContent = I18N[uiLang].stopCam;
      btn.classList.add('stop');
      liveTimer = setInterval(pollLive, 250);
    } else {
      await stopLiveUI();
    }
  } catch(e){
    err.textContent = 'Error: ' + e.message;
  } finally {
    btn.disabled = false;
  }
}
async function stopLiveUI(){
  if(liveTimer){ clearInterval(liveTimer); liveTimer = null; }
  await fetch('/api/live/stop', { method: 'POST' }).catch(()=>{});
  liveOn = false;
  const btn = document.getElementById('liveToggle');
  const feed = document.getElementById('liveFeed');
  const ph = document.getElementById('livePlaceholder');
  feed.src = '';
  feed.style.display = 'none';
  ph.style.display = 'inline';
  btn.textContent = I18N[uiLang].startCam;
  btn.classList.remove('stop');
  const w = document.getElementById('liveWord');
  w.classList.add('empty'); w.textContent = I18N[uiLang].camStopped;
  document.getElementById('liveStatus').textContent = 'Stopped';
  document.getElementById('liveConfOut').textContent = '—';
  document.getElementById('liveHand').textContent = '—';
}
async function liveUndo(){
  const s = await (await fetch('/api/live/undo', { method: 'POST' })).json();
  renderLiveState(s);
}
async function liveClear(){
  const s = await (await fetch('/api/live/clear', { method: 'POST' })).json();
  renderLiveState(s);
}
async function liveReplace(word){
  const s = await (await fetch('/api/live/replace?word=' + encodeURIComponent(word), { method: 'POST' })).json();
  renderLiveState(s);
}
async function liveTranslateNow(){
  const llm = document.getElementById('liveLlm').value;
  const lang = document.getElementById('liveLang').value;
  document.getElementById('liveSentMeta').textContent = '(...)';
  const s = await (await fetch('/api/live/translate?llm=' + encodeURIComponent(llm) + '&lang=' + encodeURIComponent(lang), { method: 'POST' })).json();
  renderLiveState(s);
}
function togglePerf(){
  const box = document.getElementById('livePerfBox');
  const btn = document.getElementById('perfToggle');
  const open = box.style.display === 'none';
  box.style.display = open ? 'block' : 'none';
  btn.textContent = open ? I18N[uiLang].hideStats : I18N[uiLang].showStats;
}
function renderLiveState(s){
  document.getElementById('liveStatus').textContent = s.status || '—';
  const fpsTxt = s.fps ? `${s.fps.toFixed(1)} FPS` : '—';
  document.getElementById('liveHand').textContent = `${s.hand || '—'} · ${fpsTxt}`;
  if(s.perf){
    const pf = s.perf;
    document.getElementById('perfFps').textContent = `${pf.fps} FPS (GPU capacity: ${pf.max_fps} FPS · ${pf.res})`;
    document.getElementById('perfCap').textContent = `${pf.cap_ms} ms`;
    document.getElementById('perfMp').textContent = `${pf.mp_ms} ms (${pf.pose_ms} / ${pf.face_ms} / ${pf.hand_ms} ms)`;
    document.getElementById('perfCls').textContent = `${pf.cls_ms} ms / ${pf.enc_ms} ms`;
    document.getElementById('perfBack').textContent = `${pf.extractor} · ${pf.classifier}`;
  }
  const w = document.getElementById('liveWord');
  if(s.word){
    w.classList.remove('empty');
    w.textContent = s.word;
    document.getElementById('liveConfOut').textContent = `${(s.conf * 100).toFixed(1)}%`;
  } else {
    w.classList.add('empty');
    w.textContent = s.status || 'No sign';
    document.getElementById('liveConfOut').textContent = '—';
  }
  const buf = s.buffer || [];
  if(typeof window._lastBufLen === 'number' && buf.length > window._lastBufLen){
    try {
      const ctx = window._beepCtx || (window._beepCtx = new (window.AudioContext || window.webkitAudioContext)());
      const o = ctx.createOscillator(), g = ctx.createGain();
      o.type = 'sine'; o.frequency.value = 880;
      g.gain.setValueAtTime(0.06, ctx.currentTime);
      g.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + 0.06);
      o.connect(g); g.connect(ctx.destination); o.start(); o.stop(ctx.currentTime + 0.06);
    } catch(_){}
  }
  window._lastBufLen = buf.length;
  const bEl = document.getElementById('liveBuffer');
  if(buf.length){
    bEl.innerHTML = buf.map(it => `<span class="chip">${it.word}</span>`).join('');
    const last = buf[buf.length - 1];
    const alts = (last.top3 || []).filter(x => x[0] !== last.word && x[0] !== 'no_sign');
    const fixRow = document.getElementById('liveFixRow');
    if(alts.length){
      fixRow.style.display = 'block';
      document.getElementById('liveFixChips').innerHTML = alts.map(x =>
        `<button class="chip-alt" onclick="liveReplace('${x[0].replace(/'/g,"\\'")}')">${x[0]} (${(x[1]*100).toFixed(0)}%)</button>`
      ).join(' ');
    } else {
      fixRow.style.display = 'none';
    }
  } else {
    bEl.innerHTML = '<span style="color:var(--muted);font-size:13px">Sign words to build a sentence...</span>';
    document.getElementById('liveFixRow').style.display = 'none';
  }
  const sentEl = document.getElementById('liveSentence');
  if(s.sentence){
    sentEl.classList.remove('empty');
    sentEl.textContent = s.sentence;
    document.getElementById('liveSentMeta').textContent = s.sentence_backend ? `(${s.sentence_backend}, ${s.sentence_ms}ms)` : '';
  } else {
    sentEl.classList.add('empty');
    sentEl.textContent = 'Pause with hands down (1.2s) or click "Translate Now".';
    document.getElementById('liveSentMeta').textContent = '';
  }
}
async function pollLive(){
  try {
    const s = await (await fetch('/api/live/state')).json();
    renderLiveState(s);
    if(s.error){
      document.getElementById('liveErr').textContent = s.error;
      await stopLiveUI();
    }
  } catch(e){}
}
window.addEventListener('beforeunload', () => { if(liveOn) navigator.sendBeacon('/api/live/stop'); });
async function runTranslate(){
  const f = document.getElementById('vidFile').files[0];
  if(!f){ alert('Select a video file first.'); return; }
  const btn = document.getElementById('runBtn'), st = document.getElementById('status');
  btn.disabled = true; st.textContent = 'Running extraction and inference...';
  try {
    const fd = new FormData();
    fd.append('file', f);
    fd.append('preset', document.getElementById('preset').value);
    fd.append('mode', document.getElementById('mode').value);
    fd.append('tta', document.getElementById('tta').value);
    fd.append('llm', document.getElementById('vidLlm').value);
    fd.append('lang', document.getElementById('vidLang').value);
    const res = await fetch('/api/translate', { method: 'POST', body: fd });
    const data = await res.json();
    if(!res.ok) throw new Error(data.detail || 'Translation failed');
    const vs = document.getElementById('viSent');
    if(data.vietnamese_sentence){
      vs.classList.remove('empty');
      vs.textContent = data.vietnamese_sentence;
    } else {
      vs.classList.add('empty');
      vs.textContent = 'No sign detected.';
    }
    const g = document.getElementById('gloss');
    if(data.gloss_sequence && data.gloss_sequence.length){
      g.classList.remove('empty');
      g.textContent = 'Glosses: ' + data.gloss_sequence.join('  ·  ');
    } else {
      g.classList.add('empty');
      g.textContent = 'Glosses: —';
    }
    const ov = document.getElementById('outVid');
    ov.src = data.video_url + '?t=' + Date.now();
    ov.load();
    ov.play().catch(() => {});
    document.getElementById('dlLinks').innerHTML =
      `<a href="${data.video_url}" download="vsl_translated.mp4">Download video (.mp4)</a>` +
      `<a href="${data.srt_url}" download>Download .srt</a>` +
      `<a href="${data.json_url}" download>Download .json</a>`;
    const body = document.getElementById('segBody');
    body.innerHTML = '';
    (data.segments || []).forEach(s => {
      const tr = document.createElement('tr');
      const top5 = (s.top5 || []).map(x => `${x[0]} (${(x[1]*100).toFixed(0)}%)`).join(', ');
      tr.innerHTML = `<td>${s.start_sec.toFixed(2)}s – ${s.end_sec.toFixed(2)}s</td>` +
        `<td>${s.accepted ? 'Accepted' : 'Skipped'}</td><td><strong>${s.word}</strong></td>` +
        `<td>${(s.conf*100).toFixed(1)}%</td><td style="color:var(--muted)">${top5}</td>`;
      body.appendChild(tr);
    });
    document.getElementById('segCard').style.display = 'block';
    st.textContent = `Finished in ${data.elapsed_sec}s.`;
  } catch(e){
    st.textContent = 'Error: ' + e.message;
  } finally {
    btn.disabled = false;
  }
}
async function loadPerWord(){
  const m = document.getElementById('evalModel').value;
  perWordRows = await (await fetch('/api/per_word?model=' + encodeURIComponent(m))).json();
  renderPerWord();
}
function renderPerWord(){
  const q = document.getElementById('evalSearch').value.trim().toLowerCase();
  const sort = document.getElementById('evalSort').value;
  let rows = perWordRows.filter(r => r.word.toLowerCase().includes(q));
  if(sort === 'f1_desc') rows.sort((a,b) => b.f1 - a.f1 || a.word.localeCompare(b.word));
  else if(sort === 'f1_asc') rows.sort((a,b) => a.f1 - b.f1 || a.word.localeCompare(b.word));
  else if(sort === 'acc_desc') rows.sort((a,b) => b.acc - a.acc || a.word.localeCompare(b.word));
  else if(sort === 'acc_asc') rows.sort((a,b) => a.acc - b.acc || a.word.localeCompare(b.word));
  else rows.sort((a,b) => a.word.localeCompare(b.word));
  const avgAcc = rows.length ? (rows.reduce((s,r)=>s+r.acc,0)/rows.length).toFixed(1) : '0.0';
  const avgF1 = rows.length ? (rows.reduce((s,r)=>s+r.f1,0)/rows.length).toFixed(1) : '0.0';
  document.getElementById('evalStats').textContent =
    `Showing ${rows.length} / ${perWordRows.length} classes · Mean Accuracy ${avgAcc}% · Mean F1 ${avgF1}%`;
  const body = document.getElementById('evalBody');
  body.innerHTML = rows.map((r, i) => `<tr>
    <td style="color:var(--muted)">${i + 1}</td>
    <td><strong>${r.word}</strong></td>
    <td>${r.acc.toFixed(1)}%</td>
    <td>${r.prec.toFixed(1)}%</td>
    <td><span style="display:inline-block;width:54px">${r.f1.toFixed(1)}%</span>
        <span style="display:inline-block;width:90px;height:7px;background:#e5e7eb;border-radius:4px;vertical-align:middle">
          <span style="display:block;width:${Math.min(100, r.f1)}%;height:100%;background:var(--accent);border-radius:4px"></span>
        </span></td>
    <td>${r.test}</td>
    <td style="color:var(--muted)">${r.train}</td>
  </tr>`).join('');
}
async function loadInit(){
  setUiLang(localStorage.getItem('vsl_lang') || 'en', false);
  const figs = await (await fetch('/api/figures')).json();
  const figTitles = {
    '01_model_progression.png': '01. Model Accuracy Progression (100 → 400 Words)',
    '02_training_curves.png': '02. Validation Macro F1 & Loss Curves',
    '03_per_word_f1_dist.png': '03. Per-Word F1 Distribution (400 Words)',
    '04_top_confusions.png': '04. Top 15 Confused Sign Pairs',
    '05_llm_gloss_benchmark.png': '05. Stage 2 Local LLM Gloss-to-Vietnamese Benchmark',
    '06_cpu_vs_gpu_benchmark.png': '06. CPU-Only vs. GPU-Accelerated Deployment Benchmark',
    '07_qipedc_cross_dataset.png': '07. Zero-Shot Cross-Dataset Generalization on QIPEDC (239 clips, 135 words)',
  };
  document.getElementById('figs').innerHTML = figs.map(f =>
    `<div style="margin-bottom:18px"><div style="font-size:13px;font-weight:600;color:var(--muted);margin-bottom:6px">${figTitles[f] || f}</div><img class="fig" src="/figures/${f}" alt="${f}"></div>`
  ).join('');
  loadPerWord();
}
loadInit();
</script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def index():
    return INDEX_HTML


@app.get("/api/presets")
def get_presets():
    return {k: v["name"] for k, v in MODEL_PRESETS.items()}


@app.get("/api/figures")
def get_figures():
    return sorted(p.name for p in FIGURES_DIR.glob("*.png"))


@app.get("/api/per_word")
def get_per_word(model: str = Query("vsl400_conformer")):
    import csv
    if model not in EVAL_REPORT_PATHS:
        raise HTTPException(status_code=400, detail="Unknown model")
    p = ROOT / EVAL_REPORT_PATHS[model]
    if not p.exists():
        raise HTTPException(status_code=404, detail="Report not found")
    rows = []
    with open(p, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            word = r.get("") or r.get("word") or next(iter(r.values()))
            rows.append({
                "word": word,
                "acc": round(float(r["recall"]) * 100, 1),
                "prec": round(float(r["precision"]) * 100, 1),
                "f1": round(float(r["f1-score"]) * 100, 1),
                "test": int(float(r["test_videos"])),
                "train": int(float(r["train_videos"])),
            })
    return rows


@app.post("/api/live/start")
def live_start(
    source: int = Query(0),
    preset: str = Query("ens3"),
    conf: float = Query(0.70),
    mirror: bool = Query(True),
    enhance: bool = Query(False),
    llm: str = Query("qwen2.5:3b"),
    auto_translate: bool = Query(True),
    lang: str = Query("vi"),
):
    if preset not in MODEL_PRESETS:
        preset = "ens3"
    return LIVE.start(source=source, preset=preset, conf=conf, mirror=mirror,
                      enhance=enhance, llm=llm, auto_translate=auto_translate, lang=lang)


@app.post("/api/live/stop")
def live_stop():
    return LIVE.stop()


@app.post("/api/live/undo")
def live_undo():
    return LIVE.undo()


@app.post("/api/live/clear")
def live_clear():
    return LIVE.clear_buffer()


@app.post("/api/live/replace")
def live_replace(word: str = Query(...)):
    return LIVE.replace_last(word)


@app.post("/api/live/translate")
def live_translate(llm: str = Query(None), lang: str = Query(None)):
    return LIVE.translate_now(llm=llm, lang=lang)


@app.get("/api/live/state")
def live_state():
    return LIVE.state


@app.get("/api/live/stream")
def live_stream():
    def gen():
        while LIVE.state.get("running"):
            jpg = LIVE.get_jpg()
            if jpg is not None:
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
            time.sleep(0.015)
    return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=frame")


@app.post("/api/translate")
async def translate_uploaded_video(
    file: UploadFile = File(...),
    preset: str = Form("ens3"),
    mode: str = Form("auto"),
    tta: int = Form(5),
    llm: str = Form("qwen2.5:3b"),
    lang: str = Form("vi"),
):
    if preset not in MODEL_PRESETS:
        raise HTTPException(status_code=400, detail=f"Invalid preset: {preset}")
    if mode not in ("auto", "clip", "multi"):
        raise HTTPException(status_code=400, detail=f"Invalid mode: {mode}")
    lang = "en" if str(lang).lower().startswith("en") else "vi"

    job_id = uuid.uuid4().hex[:10]
    jdir = UPLOAD_DIR / job_id
    jdir.mkdir(parents=True, exist_ok=True)
    fname = Path(file.filename or "upload.mp4").name
    in_path = jdir / (fname if fname.lower().endswith((".mp4", ".mov", ".avi", ".mkv", ".webm")) else "upload.mp4")
    in_path.write_bytes(await file.read())

    cfg = MODEL_PRESETS[preset]
    raw_mp4, web_mp4 = jdir / "out_raw.mp4", jdir / "out.mp4"
    srt_p, json_p = jdir / "out.srt", jdir / "out.json"

    cmd = [
        sys.executable, str(ROOT / "translate_video.py"),
        "--source", str(in_path), "--mode", mode, "--tta", str(tta), "--llm", llm, "--lang", lang,
        "--word-model", *[str(ROOT / m) for m in cfg["models"]],
        "--labels", str(ROOT / cfg["labels"]),
        "--save", str(raw_mp4), "--srt", str(srt_p), "--json", str(json_p),
    ]
    env = dict(os.environ, VSL_FEATURES="v2", VSL_EXTRACTOR=cfg.get("extractor", "gpu"))
    t0 = time.perf_counter()
    r = subprocess.run(cmd, env=env, capture_output=True, text=True)
    elapsed = round(time.perf_counter() - t0, 1)
    if r.returncode != 0 or not json_p.exists():
        raise HTTPException(status_code=500, detail=(r.stderr or r.stdout)[-800:])

    final_vid = transcode_web_mp4(raw_mp4, web_mp4)
    res = json.loads(json_p.read_text(encoding="utf-8"))
    res.update(
        elapsed_sec=elapsed,
        video_url=f"/jobs/{job_id}/{final_vid.name}",
        srt_url=f"/jobs/{job_id}/out.srt",
        json_url=f"/jobs/{job_id}/out.json",
    )
    return res


if __name__ == "__main__":
    import uvicorn
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    a = ap.parse_args()
    uvicorn.run(app, host=a.host, port=a.port)
