"""Real-time SIBI alphabet recognition with OpenCV + MediaPipe + the trained CNN.

Usage
-----
    python sibi_camera_recognition.py                 # recognition
    python sibi_camera_recognition.py --camera 1      # another webcam
    python sibi_camera_recognition.py --collect A     # save ROIs of letter A to extra_test/A/

Keys: Q = quit | S (collect mode) = save the current hand ROI.

Improvements over the ASL reference script:
* Shared preprocessing (utils/) -> identical ROI to training (square box + padding).
* The CNN receives the UNFLIPPED frame; the mirror effect is only for display.
* Probability averaging over the last N frames; the displayed confidence belongs to
  the smoothed class (the ASL version showed the latest frame's max probability).
* Buffer reset when the hand disappears, strictly increasing MediaPipe timestamps.
* Low-confidence predictions are rejected ("Unrecognized Gesture").
* FPS, detection status, error handling and proper resource cleanup.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from utils.preprocessing import (MODELS_DIR, PROJECT_ROOT, HandDetector, draw_bbox,
                                 extract_hand_roi, load_config)
from utils.prediction import ModelConsistencyError, SIBIPredictor, TemporalSmoother, decide

WINDOW = "SIBI Alphabet Recognition"
GREEN, ORANGE, RED, WHITE = (60, 180, 75), (0, 140, 255), (60, 60, 220), (255, 255, 255)


def parse_args():
    p = argparse.ArgumentParser(description="Real-time SIBI alphabet recognition")
    p.add_argument("--camera", type=int, default=None, help="camera index (default from config: 0)")
    p.add_argument("--threshold", type=float, default=None, help="override confidence threshold")
    p.add_argument("--buffer", type=int, default=None, help="smoothing buffer size (frames)")
    p.add_argument("--collect", type=str, default=None, metavar="LETTER",
                   help="collect ROIs for an independent test set into extra_test/<LETTER>/")
    p.add_argument("--every", type=int, default=1,
                   help="run the CNN every N frames while a hand is visible (2 = faster)")
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--height", type=int, default=480)
    return p.parse_args()


def put_label(img, text, org, color, scale=0.8, thickness=2):
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    x, y = org
    cv2.rectangle(img, (x - 6, y - th - 8), (x + tw + 6, y + 8), (30, 30, 30), -1)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


def mirror_box(box, width):
    """Convert a box from the unflipped frame to the mirrored display frame."""
    x1, y1, x2, y2 = box
    return width - x2, y1, width - x1, y2


def main() -> int:
    args = parse_args()
    config = load_config()
    cam_cfg = config["camera"]
    camera_index = args.camera if args.camera is not None else int(cam_cfg.get("index", 0))
    buffer_size = args.buffer or int(config["smoothing"]["buffer_size"])
    collect_letter = args.collect.upper() if args.collect else None

    if config.get("_loaded_from") is None:
        print("WARNING: models/model_config.json not found - using default preprocessing settings.")

    # ---- model -----------------------------------------------------------------
    predictor = None
    if collect_letter is None:
        try:
            predictor = SIBIPredictor.from_project(config)
        except (FileNotFoundError, ImportError) as exc:
            print(f"ERROR: {exc}")
            return 1
        except (ModelConsistencyError, RuntimeError) as exc:
            print(f"ERROR: model / class mapping / config mismatch -> {exc}")
            return 1
        if args.threshold is not None:
            predictor.threshold = args.threshold
        print(f"Model loaded: {len(predictor.class_names)} classes | threshold {predictor.threshold:.2f} "
              f"| buffer {buffer_size} frames")
    else:
        if collect_letter not in [chr(c) for c in range(65, 91)]:
            print("ERROR: --collect expects a single letter A-Z")
            return 1
        collect_dir = PROJECT_ROOT / "extra_test" / collect_letter
        collect_dir.mkdir(parents=True, exist_ok=True)
        print(f"Collect mode: press S to save the hand ROI to {collect_dir}")

    # ---- hand detector + camera ------------------------------------------------
    try:
        detector = HandDetector(MODELS_DIR / config["hand_landmarker_filename"], mode="video", config=config)
    except FileNotFoundError as exc:
        print(f"ERROR: {exc}")
        return 1

    backend = cv2.CAP_DSHOW if sys.platform.startswith("win") else cv2.CAP_ANY
    cap = cv2.VideoCapture(camera_index, backend)
    if not cap.isOpened():
        cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        detector.close()
        print(f"ERROR: webcam {camera_index} could not be opened. Try --camera 1 or close other apps "
              "that use the camera.")
        return 1
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))   # faster capture on many webcams
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)                              # always use the newest frame
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    smoother = TemporalSmoother(buffer_size, config["smoothing"].get("method", "probability_average"))
    fps, last_t, saved = 0.0, time.perf_counter(), 0
    mirror = bool(cam_cfg.get("mirror_display", True))
    flip_input = bool(cam_cfg.get("flip_model_input", False))
    failures = 0
    frame_idx, smoothed = 0, None
    every = max(1, args.every)

    try:
        while True:
            ok, frame_bgr = cap.read()
            if not ok or frame_bgr is None:
                failures += 1
                if failures > 30:
                    print("ERROR: no frames received from the webcam.")
                    break
                continue
            failures = 0
            h, w = frame_bgr.shape[:2]

            # Model input: unflipped RGB frame (same orientation as dataset photos)
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            model_frame = cv2.flip(frame_rgb, 1) if flip_input else frame_rgb
            result = extract_hand_roi(model_frame, detector, config, allow_fallback=False)

            display = cv2.flip(frame_bgr, 1) if mirror else frame_bgr.copy()
            status_text, status_color = "No Hand Detected", RED

            if result.status == "hand" and result.model_input is not None:
                box = result.bbox
                if mirror != flip_input:      # box lives in model_frame coordinates
                    box = mirror_box(box, w)
                label_text, color = "", ORANGE
                if predictor is not None:
                    frame_idx += 1
                    if smoothed is None or frame_idx % every == 0:
                        try:
                            probs = predictor.probabilities(result.model_input)
                        except ModelConsistencyError as exc:
                            print(f"ERROR: {exc}")
                            break
                        smoothed = smoother.update(probs)
                    if smoother.is_full:
                        pred = decide(smoothed, predictor.class_names, predictor.threshold)
                        if pred.accepted:
                            label_text, color = f"{pred.label}  {pred.confidence * 100:.0f}%", GREEN
                            status_text, status_color = "Hand Detected", GREEN
                        else:
                            label_text = f"Unrecognized Gesture ({pred.confidence * 100:.0f}%)"
                            status_text, status_color = "Low Confidence", ORANGE
                    else:
                        label_text = f"Analyzing... {len(smoother.buffer)}/{smoother.buffer.maxlen}"
                        status_text, status_color = "Hand Detected", ORANGE
                else:
                    label_text, color = f"Collect {collect_letter} - press S", ORANGE
                    status_text, status_color = f"Saved {saved}", GREEN
                display = draw_bbox(display, box, label_text, color)

                roi_small = cv2.cvtColor(result.roi, cv2.COLOR_RGB2BGR)
                display[10:10 + roi_small.shape[0], w - roi_small.shape[1] - 10:w - 10] = roi_small
            else:
                smoother.reset()          # hand lost -> start a fresh buffer
                smoothed = None

            now = time.perf_counter()
            fps = 0.9 * fps + 0.1 * (1.0 / max(now - last_t, 1e-6))
            last_t = now
            put_label(display, f"FPS: {fps:4.1f}", (16, 34), WHITE, 0.7)
            put_label(display, status_text, (16, 70), status_color, 0.7)
            put_label(display, "Q: quit" + ("  S: save ROI" if collect_letter else ""), (16, h - 18), WHITE, 0.6)
            cv2.imshow(WINDOW, display)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q")):
                break
            if collect_letter and key in (ord("s"), ord("S")) and result.status == "hand":
                out = collect_dir / f"{collect_letter}_{int(time.time() * 1000)}.jpg"
                cv2.imwrite(str(out), cv2.cvtColor(result.roi, cv2.COLOR_RGB2BGR))
                saved += 1
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        detector.close()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
