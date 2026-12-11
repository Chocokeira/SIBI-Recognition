"""Lightweight smoke tests for the local SIBI project.

Run:  python smoke_test.py

Checks project files, preprocessing output shape, test-filename label parsing,
smoothing logic and - if the trained model is present - model loading,
input/output shape, class mapping and one prediction.
Webcam and Streamlit UI still have to be tested manually.
"""

from __future__ import annotations

import sys

import numpy as np

from utils.dataset_utils import SIBI_CLASSES, parse_label_from_filename
from utils.preprocessing import MODELS_DIR, HandDetector, extract_hand_roi, load_config
from utils.prediction import TemporalSmoother, decide

results = []


def check(name, fn):
    try:
        msg = fn()
        results.append(("PASS", name, msg or ""))
    except FileNotFoundError as exc:
        results.append(("SKIP", name, str(exc)))
    except Exception as exc:  # report every failure, keep going
        results.append(("FAIL", name, f"{type(exc).__name__}: {exc}"))


config = load_config()


def t_config():
    if config.get("_loaded_from") is None:
        raise FileNotFoundError("models/model_config.json not found (defaults are used until training)")
    return f"dataset {config.get('dataset_version')}, img {config['img_size']}, threshold {config['confidence_threshold']}"


def t_filename_labels():
    cases = {"A (4).jpg": "A", "C (2).jpg": "C", "Z (4).jpg": "Z", "desktop.ini": None, "broken.jpg": None}
    for name, expected in cases.items():
        got = parse_label_from_filename(name)
        assert got == expected, f"{name}: expected {expected}, got {got}"


def t_preprocessing():
    img = np.full((480, 640, 3), 180, np.uint8)
    with HandDetector(MODELS_DIR / config["hand_landmarker_filename"], "image", config) as det:
        r1 = extract_hand_roi(img, det, config, allow_fallback=True)
        r2 = extract_hand_roi(img, det, config, allow_fallback=False)
    size = config["img_size"]
    assert r1.model_input.shape == (size, size, 3) and r1.model_input.dtype == np.uint8
    assert r2.status == "no_hand" and r2.model_input is None
    return f"ROI shape {r1.model_input.shape}, blank image -> '{r1.status}' / '{r2.status}'"


def t_smoothing():
    s = TemporalSmoother(3)
    for k in (1, 1, 2):
        p = np.full(26, 0.001); p[k] = 0.9; s.update(p / p.sum())
    out = s.update(np.eye(26)[1])
    assert int(out.argmax()) == 1
    assert decide(np.full(26, 1 / 26), SIBI_CLASSES, 0.7).accepted is False


def t_classes():
    from utils.prediction import load_class_names
    classes = load_class_names(MODELS_DIR / config["classes_filename"])
    assert classes == SIBI_CLASSES, f"unexpected class list: {classes}"
    return f"{len(classes)} classes A-Z"


def t_model():
    from utils.prediction import SIBIPredictor
    predictor = SIBIPredictor.from_project(config)
    roi = np.full((config["img_size"], config["img_size"], 3), 128, np.uint8)
    probs = predictor.probabilities(roi)
    assert probs.shape == (len(predictor.class_names),)
    assert abs(probs.sum() - 1.0) < 1e-3, f"probabilities sum to {probs.sum()}"
    return f"input {predictor.model.input_shape}, output {predictor.model.output_shape}"


check("model_config.json", t_config)
check("test filename label parsing", t_filename_labels)
check("preprocessing + MediaPipe", t_preprocessing)
check("temporal smoothing / threshold", t_smoothing)
check("classes_letters.json", t_classes)
check("trained model load + predict", t_model)

width = max(len(n) for _, n, _ in results)
for status, name, msg in results:
    print(f"[{status}] {name:<{width}}  {msg}")
print("\nManual tests still required: webcam (sibi_camera_recognition.py) and Streamlit UI (app.py).")
sys.exit(1 if any(s == "FAIL" for s, _, _ in results) else 0)
