"""
Isolated experiment: test MediaPipe Tasks PoseLandmarker, FaceLandmarker,
and HandLandmarker individually on Delegate.GPU vs Delegate.CPU, and compare
FPS against legacy mp.solutions.holistic (CPU).

Runs each GPU delegate test in a subprocess so any C++ segfault is caught cleanly.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models" / "mediapipe_tasks"

TASKS = {
    "pose": "pose_landmarker_full.task",
    "face": "face_landmarker.task",
    "hand": "hand_landmarker.task",
}


def find_sample_video() -> Path:
    root = ROOT
    candidates = [
        root / "datasets" / "video" / "video_0002.mp4",
        root / "datasets" / "video" / "video_0001.mp4",
    ]
    for c in candidates:
        if c.exists():
            return c
    for p in (root / "datasets").rglob("*.mp4"):
        return p
    raise FileNotFoundError("No sample .mp4 found under datasets/")


def load_frames(video_path: Path, n_frames: int = 60, max_side: int = 480):
    cap = cv2.VideoCapture(str(video_path))
    frames = []
    while len(frames) < n_frames:
        ok, bgr = cap.read()
        if not ok:
            break
        h, w = bgr.shape[:2]
        s = min(1.0, max_side / max(h, w))
        if s < 1.0:
            bgr = cv2.resize(bgr, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
        frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    cap.release()
    if not frames:
        raise RuntimeError(f"Could not read frames from {video_path}")
    return frames


def bench_single(task: str, delegate_name: str, video_path: Path, n_frames: int):
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision

    model_path = MODELS_DIR / TASKS[task]
    if not model_path.exists():
        raise FileNotFoundError(model_path)

    delegate = (
        mp_python.BaseOptions.Delegate.GPU
        if delegate_name == "GPU"
        else mp_python.BaseOptions.Delegate.CPU
    )
    base = mp_python.BaseOptions(model_asset_path=str(model_path), delegate=delegate)
    frames = load_frames(video_path, n_frames=n_frames)

    if task == "pose":
        opts = vision.PoseLandmarkerOptions(
            base_options=base,
            running_mode=vision.RunningMode.VIDEO,
            num_poses=1,
        )
        landmarker = vision.PoseLandmarker.create_from_options(opts)
    elif task == "face":
        opts = vision.FaceLandmarkerOptions(
            base_options=base,
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1,
        )
        landmarker = vision.FaceLandmarker.create_from_options(opts)
    elif task == "hand":
        opts = vision.HandLandmarkerOptions(
            base_options=base,
            running_mode=vision.RunningMode.VIDEO,
            num_hands=2,
        )
        landmarker = vision.HandLandmarker.create_from_options(opts)
    else:
        raise ValueError(task)

    # Warmup 5 frames
    for i in range(min(5, len(frames))):
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=frames[i])
        landmarker.detect_for_video(mp_img, i * 33)

    detected = 0
    t0 = time.perf_counter()
    for i, rgb in enumerate(frames):
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        res = landmarker.detect_for_video(mp_img, (i + 10) * 33)
        if task == "pose" and res.pose_landmarks:
            detected += 1
        elif task == "face" and res.face_landmarks:
            detected += 1
        elif task == "hand" and res.hand_landmarks:
            detected += 1
    dt = time.perf_counter() - t0
    landmarker.close()
    print(json.dumps({
        "task": task,
        "delegate": delegate_name,
        "frames": len(frames),
        "detected": detected,
        "ms_per_frame": round(dt * 1000 / len(frames), 2),
        "fps": round(len(frames) / dt, 1),
    }))


def bench_combo(pose_del: str, face_del: str, hand_del: str, video_path: Path, n_frames: int):
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision

    def mk_base(task: str, dname: str):
        d = mp_python.BaseOptions.Delegate.GPU if dname == "GPU" else mp_python.BaseOptions.Delegate.CPU
        return mp_python.BaseOptions(model_asset_path=str(MODELS_DIR / TASKS[task]), delegate=d)

    frames = load_frames(video_path, n_frames=n_frames)
    pose = vision.PoseLandmarker.create_from_options(
        vision.PoseLandmarkerOptions(base_options=mk_base("pose", pose_del), running_mode=vision.RunningMode.VIDEO, num_poses=1)
    )
    face = vision.FaceLandmarker.create_from_options(
        vision.FaceLandmarkerOptions(base_options=mk_base("face", face_del), running_mode=vision.RunningMode.VIDEO, num_faces=1)
    )
    hand = vision.HandLandmarker.create_from_options(
        vision.HandLandmarkerOptions(base_options=mk_base("hand", hand_del), running_mode=vision.RunningMode.VIDEO, num_hands=2)
    )

    for i in range(min(5, len(frames))):
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=frames[i])
        ts = i * 33
        pose.detect_for_video(mp_img, ts)
        face.detect_for_video(mp_img, ts)
        hand.detect_for_video(mp_img, ts)

    t0 = time.perf_counter()
    for i, rgb in enumerate(frames):
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        ts = (i + 10) * 33
        pose.detect_for_video(mp_img, ts)
        face.detect_for_video(mp_img, ts)
        hand.detect_for_video(mp_img, ts)
    dt = time.perf_counter() - t0
    pose.close()
    face.close()
    hand.close()
    print(json.dumps({
        "combo": f"pose={pose_del},face={face_del},hand={hand_del}",
        "frames": len(frames),
        "ms_per_frame": round(dt * 1000 / len(frames), 2),
        "fps": round(len(frames) / dt, 1),
    }))


def bench_holistic(video_path: Path, n_frames: int):
    import mediapipe as mp

    frames = load_frames(video_path, n_frames=n_frames)
    hol = mp.solutions.holistic.Holistic(
        static_image_mode=False,
        model_complexity=1,
        refine_face_landmarks=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    for rgb in frames[:5]:
        hol.process(rgb)
    t0 = time.perf_counter()
    for rgb in frames:
        hol.process(rgb)
    dt = time.perf_counter() - t0
    hol.close()
    print(json.dumps({
        "task": "legacy_holistic",
        "delegate": "CPU",
        "frames": len(frames),
        "ms_per_frame": round(dt * 1000 / len(frames), 2),
        "fps": round(len(frames) / dt, 1),
    }))


def run_sub(args_list):
    p = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), *args_list],
        capture_output=True,
        text=True,
        timeout=90,
    )
    if p.returncode == 0:
        for line in reversed(p.stdout.strip().splitlines()):
            if line.startswith("{"):
                return {"ok": True, "result": json.loads(line)}
        return {"ok": True, "raw": p.stdout.strip()}
    err_lines = [l for l in (p.stderr + "\n" + p.stdout).splitlines() if l.strip()]
    return {"ok": False, "returncode": p.returncode, "tail": err_lines[-8:]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", choices=["single", "combo", "holistic"], default=None)
    ap.add_argument("--task", choices=["pose", "face", "hand"], default=None)
    ap.add_argument("--delegate", choices=["GPU", "CPU"], default="GPU")
    ap.add_argument("--combo", default="GPU,GPU,CPU")
    ap.add_argument("--video", type=Path, default=None)
    ap.add_argument("--frames", type=int, default=60)
    args = ap.parse_args()

    video = args.video or find_sample_video()

    if args.worker == "single":
        bench_single(args.task, args.delegate, video, args.frames)
        return
    if args.worker == "combo":
        p, f, h = args.combo.split(",")
        bench_combo(p, f, h, video, args.frames)
        return
    if args.worker == "holistic":
        bench_holistic(video, args.frames)
        return

    print(f"Sample video: {video} ({args.frames} frames, max_side=480)")
    summary = {}

    print("\n--- Baseline: legacy mp.solutions.holistic (CPU) ---")
    r = run_sub(["--worker", "holistic", "--video", str(video), "--frames", str(args.frames)])
    print(r)
    summary["legacy_holistic_cpu"] = r

    gpu_ok = {}
    for task in ("pose", "face", "hand"):
        for d in ("GPU", "CPU"):
            print(f"\n--- {task} ({d}) ---")
            r = run_sub(["--worker", "single", "--task", task, "--delegate", d, "--video", str(video), "--frames", str(args.frames)])
            print(r)
            summary[f"{task}_{d.lower()}"] = r
            if d == "GPU":
                gpu_ok[task] = r["ok"]

    best_combo = ",".join("GPU" if gpu_ok[t] else "CPU" for t in ("pose", "face", "hand"))
    print(f"\n--- Combined 3-model pipeline ({best_combo}) ---")
    r = run_sub(["--worker", "combo", "--combo", best_combo, "--video", str(video), "--frames", str(args.frames)])
    print(r)
    summary["combo"] = r

    out = ROOT / "reports" / "mp_gpu_fps_benchmark.json"
    out.write_text(json.dumps(summary, indent=2))
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
