"""Shared image preprocessing for training, evaluation, upload, snapshot and webcam.

One pipeline is used everywhere so that the CNN always receives the same kind
of input:

    RGB image -> MediaPipe hand detection -> square bounding box + padding
    -> crop (out-of-frame area filled by border replication)
    -> resize to IMG_SIZE x IMG_SIZE -> uint8 RGB

Pixel normalisation (/255) happens INSIDE the model (a Rescaling layer), so
every program feeds raw 0-255 RGB values and cannot forget to normalise.

This module does not depend on TensorFlow.
"""

from __future__ import annotations

import copy
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageOps

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"

DEFAULT_CONFIG: Dict[str, Any] = {
    "project_name": "SIBI Alphabet Recognition",
    "model_filename": "sibi_final.keras",
    "model_filename_h5": "sibi_final.h5",
    "classes_filename": "classes_letters.json",
    "hand_landmarker_filename": "hand_landmarker.task",
    "dataset_version": None,          # "V02" or "RAW" - written by the notebook
    "num_classes": 26,
    "img_size": 128,
    "channels": 3,
    "color_mode": "RGB",
    "normalization": "rescale_1_over_255_inside_model",
    "model_architecture": "custom_cnn",
    "preprocessing_method": "mediapipe_hand_roi",   # training ROI strategy (set by the notebook)
    "roi": {
        "padding_ratio": 0.25,        # extra margin around the hand bbox (fraction of bbox side)
        "square": True,               # keep aspect ratio by using a square crop
        "border_mode": "replicate",   # how to fill area outside the frame
        "fallback": "full_image",     # what to do when no hand is detected (dataset/upload)
        "multi_hand": "union",        # if >1 hand detected: union of boxes
    },
    "hand_detection": {
        "num_hands": 1,
        "min_hand_detection_confidence": 0.6,
        "min_hand_presence_confidence": 0.5,
        "min_tracking_confidence": 0.5,
    },
    "confidence_threshold": 0.70,
    "smoothing": {"method": "probability_average", "buffer_size": 7},
    "camera": {"index": 0, "mirror_display": True, "flip_model_input": False},
}


# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------

def _deep_update(base: Dict[str, Any], new: Dict[str, Any]) -> Dict[str, Any]:
    for key, value in new.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_update(base[key], value)
        else:
            base[key] = value
    return base


def load_config(path: Optional[Path] = None) -> Dict[str, Any]:
    """Load models/model_config.json merged over DEFAULT_CONFIG."""
    config = copy.deepcopy(DEFAULT_CONFIG)
    path = Path(path) if path else MODELS_DIR / "model_config.json"
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            _deep_update(config, json.load(f))
        config["_loaded_from"] = str(path)
    else:
        config["_loaded_from"] = None
    return config


def save_config(config: Dict[str, Any], path: Path) -> None:
    clean = {k: v for k, v in config.items() if not k.startswith("_")}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(clean, f, indent=2)


# --------------------------------------------------------------------------
# Image loading
# --------------------------------------------------------------------------

def load_image_rgb(source: Any) -> np.ndarray:
    """Load an image (path, file-like, PIL image or array) as an RGB uint8 array.

    EXIF orientation is applied (phone photos), alpha / grayscale are converted
    to 3-channel RGB. Raises ValueError for unreadable input.
    """
    if isinstance(source, np.ndarray):
        arr = source
        if arr.ndim == 2:
            arr = np.stack([arr] * 3, axis=-1)
        if arr.shape[-1] == 4:
            arr = arr[..., :3]
        return np.ascontiguousarray(arr.astype(np.uint8))
    try:
        img = source if isinstance(source, Image.Image) else Image.open(source)
        img = ImageOps.exif_transpose(img)
        return np.asarray(img.convert("RGB"), dtype=np.uint8).copy()
    except Exception as exc:  # PIL raises many exception types
        raise ValueError(f"Invalid or unreadable image: {exc}") from exc


# --------------------------------------------------------------------------
# MediaPipe hand detection
# --------------------------------------------------------------------------

@dataclass
class HandDetection:
    landmarks: List[np.ndarray]            # per hand: (21, 2) normalised x, y
    handedness: List[str]
    scores: List[float]

    @property
    def found(self) -> bool:
        return len(self.landmarks) > 0


class HandDetector:
    """Thin wrapper around the MediaPipe Hand Landmarker Tasks API.

    mode="image" : independent images (dataset, upload, snapshot)
    mode="video" : webcam stream; timestamps are guaranteed strictly increasing.
    Use as a context manager or call close() to release native resources.
    """

    def __init__(self, model_path: Optional[Path] = None, mode: str = "image",
                 config: Optional[Dict[str, Any]] = None):
        import mediapipe as mp  # imported here so the module loads without mediapipe

        config = config or DEFAULT_CONFIG
        model_path = Path(model_path) if model_path else MODELS_DIR / config["hand_landmarker_filename"]
        if not model_path.exists():
            raise FileNotFoundError(
                f"Hand Landmarker model not found: {model_path}. "
                "Place hand_landmarker.task in the models/ folder."
            )
        hd = config["hand_detection"]
        running_mode = (mp.tasks.vision.RunningMode.VIDEO if mode == "video"
                        else mp.tasks.vision.RunningMode.IMAGE)
        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
            running_mode=running_mode,
            num_hands=int(hd["num_hands"]),
            min_hand_detection_confidence=float(hd["min_hand_detection_confidence"]),
            min_hand_presence_confidence=float(hd["min_hand_presence_confidence"]),
            min_tracking_confidence=float(hd["min_tracking_confidence"]),
        )
        self._mp = mp
        self.mode = mode
        self._landmarker = mp.tasks.vision.HandLandmarker.create_from_options(options)
        self._last_ts = -1

    def _next_timestamp_ms(self) -> int:
        ts = int(time.monotonic() * 1000)
        if ts <= self._last_ts:          # never repeat / go back in time
            ts = self._last_ts + 1
        self._last_ts = ts
        return ts

    def detect(self, image_rgb: np.ndarray) -> HandDetection:
        mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB,
                                  data=np.ascontiguousarray(image_rgb))
        if self.mode == "video":
            result = self._landmarker.detect_for_video(mp_image, self._next_timestamp_ms())
        else:
            result = self._landmarker.detect(mp_image)
        lms, hands, scores = [], [], []
        for i, hand in enumerate(result.hand_landmarks or []):
            lms.append(np.array([[p.x, p.y] for p in hand], dtype=np.float32))
            if result.handedness and i < len(result.handedness):
                cat = result.handedness[i][0]
                hands.append(cat.category_name)
                scores.append(float(cat.score))
            else:
                hands.append("Unknown")
                scores.append(float("nan"))
        return HandDetection(lms, hands, scores)

    def close(self) -> None:
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


# --------------------------------------------------------------------------
# ROI extraction
# --------------------------------------------------------------------------

def landmarks_to_bbox(detection: HandDetection, width: int, height: int,
                      multi_hand: str = "union") -> Optional[Tuple[int, int, int, int]]:
    """Tight pixel bbox (x1, y1, x2, y2) around the detected hand(s)."""
    if not detection.found:
        return None
    hands = detection.landmarks if multi_hand == "union" else detection.landmarks[:1]
    pts = np.concatenate(hands, axis=0)
    x1, y1 = pts[:, 0].min() * width, pts[:, 1].min() * height
    x2, y2 = pts[:, 0].max() * width, pts[:, 1].max() * height
    return int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))


def expand_bbox(bbox: Tuple[int, int, int, int], padding_ratio: float = 0.25,
                square: bool = True) -> Tuple[int, int, int, int]:
    """Add padding and (optionally) make the box square around its centre.

    The box may extend beyond the image; `crop_with_padding` fills that area,
    so the hand is never squashed or cut off.
    """
    x1, y1, x2, y2 = bbox
    w, h = max(x2 - x1, 1), max(y2 - y1, 1)
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    if square:
        side = max(w, h) * (1.0 + 2.0 * padding_ratio)
        half_w = half_h = side / 2.0
    else:
        half_w = w * (1.0 + 2.0 * padding_ratio) / 2.0
        half_h = h * (1.0 + 2.0 * padding_ratio) / 2.0
    return (int(round(cx - half_w)), int(round(cy - half_h)),
            int(round(cx + half_w)), int(round(cy + half_h)))


_BORDERS = {"replicate": cv2.BORDER_REPLICATE, "constant": cv2.BORDER_CONSTANT,
            "reflect": cv2.BORDER_REFLECT_101}


def crop_with_padding(image: np.ndarray, box: Tuple[int, int, int, int],
                      border_mode: str = "replicate") -> np.ndarray:
    """Crop `box` from `image`; parts outside the image are filled with `border_mode`."""
    h, w = image.shape[:2]
    x1, y1, x2, y2 = box
    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"Invalid ROI box: {box}")
    pad_left, pad_top = max(0, -x1), max(0, -y1)
    pad_right, pad_bottom = max(0, x2 - w), max(0, y2 - h)
    crop = image[max(0, y1):min(h, y2), max(0, x1):min(w, x2)]
    if crop.size == 0:
        raise ValueError(f"ROI lies completely outside the image: {box}")
    if pad_left or pad_top or pad_right or pad_bottom:
        crop = cv2.copyMakeBorder(crop, pad_top, pad_bottom, pad_left, pad_right,
                                  _BORDERS.get(border_mode, cv2.BORDER_REPLICATE), value=0)
    return crop


def pad_to_square(image: np.ndarray, border_mode: str = "replicate") -> np.ndarray:
    """Pad the shorter side so the image becomes square (keeps the aspect ratio)."""
    h, w = image.shape[:2]
    side = max(h, w)
    top = (side - h) // 2
    left = (side - w) // 2
    return cv2.copyMakeBorder(image, top, side - h - top, left, side - w - left,
                              _BORDERS.get(border_mode, cv2.BORDER_REPLICATE), value=0)


def resize_square(image: np.ndarray, size: int) -> np.ndarray:
    interp = cv2.INTER_AREA if max(image.shape[:2]) > size else cv2.INTER_LINEAR
    return cv2.resize(image, (size, size), interpolation=interp)


@dataclass
class PreprocessResult:
    model_input: Optional[np.ndarray]     # (IMG, IMG, 3) uint8 RGB, None if rejected
    roi: Optional[np.ndarray]             # same as model_input (for display)
    bbox: Optional[Tuple[int, int, int, int]]   # padded box in original-image pixels
    status: str                           # "hand" | "fallback_full_image" | "no_hand"
    detection: Optional[HandDetection] = None


def extract_hand_roi(image_rgb: np.ndarray, detector: Optional[HandDetector],
                     config: Dict[str, Any], allow_fallback: bool = True,
                     detection: Optional[HandDetection] = None,
                     force_full_image: bool = False) -> PreprocessResult:
    """Full shared preprocessing for ONE RGB image.

    allow_fallback=True    -> dataset / upload / snapshot: if no hand is found the
                              whole image (padded to a square) is used.
    allow_fallback=False   -> webcam: no hand means no prediction.
    force_full_image=True  -> skip hand detection (only for the "full_image"
                              training strategy chosen in the notebook).
    """
    if image_rgb is None or image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise ValueError("Expected an RGB image with shape (H, W, 3)")
    size = int(config["img_size"])
    roi_cfg = config["roi"]
    h, w = image_rgb.shape[:2]

    use_mediapipe = not force_full_image
    if use_mediapipe and detection is None and detector is not None:
        detection = detector.detect(image_rgb)

    if use_mediapipe and detection is not None and detection.found:
        tight = landmarks_to_bbox(detection, w, h, roi_cfg.get("multi_hand", "union"))
        box = expand_bbox(tight, float(roi_cfg["padding_ratio"]), bool(roi_cfg["square"]))
        crop = crop_with_padding(image_rgb, box, roi_cfg["border_mode"])
        if not roi_cfg["square"]:
            crop = pad_to_square(crop, roi_cfg["border_mode"])
        roi = resize_square(crop, size)
        return PreprocessResult(roi, roi, box, "hand", detection)

    if use_mediapipe and not allow_fallback:
        return PreprocessResult(None, None, None, "no_hand", detection)

    # Fallback (or preprocessing_method == "full_image"): whole image, aspect ratio kept
    roi = resize_square(pad_to_square(image_rgb, roi_cfg["border_mode"]), size)
    status = "fallback_full_image" if use_mediapipe else "full_image"
    return PreprocessResult(roi, roi, (0, 0, w, h), status, detection)


def to_batch(model_input: np.ndarray) -> np.ndarray:
    """(H, W, 3) uint8 -> (1, H, W, 3) float32 in 0..255 (model rescales internally)."""
    return model_input.astype(np.float32)[None, ...]


def draw_bbox(image_bgr_or_rgb: np.ndarray, box: Tuple[int, int, int, int], text: str = "",
              color: Tuple[int, int, int] = (0, 200, 0)) -> np.ndarray:
    """Draw a box and label on a copy of the image (coordinates are clipped)."""
    out = image_bgr_or_rgb.copy()
    h, w = out.shape[:2]
    x1, y1, x2, y2 = box
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w - 1, x2), min(h - 1, y2)
    thickness = max(2, int(round(min(h, w) / 300)))
    cv2.rectangle(out, (x1, y1), (x2, y2), color, thickness)
    if text:
        scale = max(0.6, min(h, w) / 700)
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
        ty = y1 - 8 if y1 - th - 12 > 0 else y2 + th + 8
        cv2.rectangle(out, (x1, ty - th - 6), (x1 + tw + 8, ty + 4), color, -1)
        cv2.putText(out, text, (x1 + 4, ty), cv2.FONT_HERSHEY_SIMPLEX, scale,
                    (255, 255, 255), 2, cv2.LINE_AA)
    return out
