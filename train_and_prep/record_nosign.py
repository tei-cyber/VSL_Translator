#!/usr/bin/env python3
"""
record_nosign.py -- record your own "no sign" webcam clips for the no_sign class.

    python record_nosign.py --out datasets/negatives/own --sec 10

Why: the word model's no_sign class was built from other people, other cameras and the edges of word
videos. The live demo sees YOU, on THIS webcam, in THIS room. A few minutes of your own resting and
fidgeting is the strongest fix for words appearing when you are not signing.

How:
  SPACE  start recording one clip (it stops by itself after --sec seconds)
  n      next prompt          q  quit
Follow the prompt on screen while recording. Aim for at least 3-4 clips per prompt (about 5-10 minutes total),
in your usual lighting and sitting position, plus a few in other light. Clips are saved as
<out>/<prompt>_<time>.mp4 at the camera's resolution.

Then rebuild no_sign with:  build_no_sign.py ... --own-root datasets/negatives/own
"""
import argparse
import time
from pathlib import Path

import cv2

PROMPTS = [
    ("rest_desk", "Hands resting on the desk / keyboard"),
    ("rest_lap", "Hands in your lap, out of view"),
    ("arms_crossed", "Arms crossed, then uncrossed"),
    ("face_touch", "Touch face: scratch nose, rub eyes, chin on hand"),
    ("hair_glasses", "Adjust hair, glasses, collar"),
    ("typing_mouse", "Type and use the mouse"),
    ("phone_cup", "Pick up phone / cup, drink, put it down"),
    ("talking", "Talk and move your hands naturally, but do NOT sign"),
    ("hands_up_idle", "Hands raised in front of chest, still or slowly moving, NOT signing"),
    ("stretch", "Stretch, lean back, lean in to the screen"),
    ("enter_leave", "Lean out of view and come back"),
]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", type=int, default=0, help="camera index")
    ap.add_argument("--out", default="datasets/negatives/own")
    ap.add_argument("--sec", type=float, default=10.0, help="seconds per clip")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--mirror", action="store_true", help="mirror the PREVIEW only (saved video is not mirrored)")
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(a.source)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, a.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, a.height)
    if not cap.isOpened():
        raise SystemExit(f"Could not open camera {a.source}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    p_i, writer, t0, path = 0, None, None, None
    done = {k: len(list(out.glob(f"{k}_*.mp4"))) for k, _ in PROMPTS}

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        key_name, text = PROMPTS[p_i]
        if writer is not None:
            writer.write(frame)
            if time.time() - t0 >= a.sec:
                writer.release()
                writer = None
                done[key_name] += 1
                print(f"saved {path}")
        view = cv2.flip(frame, 1) if a.mirror else frame.copy()
        rec = writer is not None
        cv2.putText(view, f"[{p_i + 1}/{len(PROMPTS)}] {text}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (0, 0, 255) if rec else (0, 255, 0), 2)
        status = f"REC {a.sec - (time.time() - t0):4.1f}s" if rec else "SPACE record | n next prompt | q quit"
        cv2.putText(view, f"{status}   clips for this prompt: {done[key_name]}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.imshow("record no-sign (q to quit)", view)
        k = cv2.waitKey(1) & 0xFF
        if k == ord("q"):
            break
        if k == ord("n") and not rec:
            p_i = (p_i + 1) % len(PROMPTS)
        if k == ord(" ") and not rec:
            h, w = frame.shape[:2]
            path = out / f"{key_name}_{time.strftime('%Y%m%d_%H%M%S')}.mp4"
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
            t0 = time.time()
    if writer is not None:
        writer.release()
    cap.release()
    cv2.destroyAllWindows()
    print("clips per prompt:", done)


if __name__ == "__main__":
    main()
