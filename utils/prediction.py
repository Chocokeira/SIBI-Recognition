"""Model loading, consistency checks, prediction, thresholding and temporal smoothing.

TensorFlow is imported lazily inside `load_sibi_model`, so the helpers below
(top-k, threshold, smoothing) can be used and tested without TensorFlow.
"""

from __future__ import annotations

import json
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from .preprocessing import MODELS_DIR, to_batch


class ModelConsistencyError(RuntimeError):
    """Raised when model, class mapping and configuration do not match."""


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------

def load_class_names(path: Optional[Path] = None) -> List[str]:
    path = Path(path) if path else MODELS_DIR / "classes_letters.json"
    if not path.exists():
        raise FileNotFoundError(f"Class mapping not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        classes = json.load(f)
    if not isinstance(classes, list) or not all(isinstance(c, str) for c in classes):
        raise ModelConsistencyError(f"{path.name} must contain a JSON list of class names")
    if len(set(classes)) != len(classes):
        raise ModelConsistencyError(f"{path.name} contains duplicate class names")
    return classes


def find_model_file(config: Dict[str, Any], models_dir: Path = MODELS_DIR) -> Path:
    """Prefer the native .keras file, fall back to .h5."""
    for name in (config.get("model_filename"), config.get("model_filename_h5")):
        if name and (Path(models_dir) / name).exists():
            return Path(models_dir) / name
    raise FileNotFoundError(
        f"No trained model found in {models_dir} "
        f"(expected {config.get('model_filename')} or {config.get('model_filename_h5')}). "
        "Train the model with SIBI_CNN.ipynb and copy the files into models/."
    )


def load_sibi_model(config: Dict[str, Any], models_dir: Path = MODELS_DIR):
    """Load the trained Keras model (without compiling - inference only)."""
    path = find_model_file(config, models_dir)   # fail early with a clear message
    try:
        import tensorflow as tf  # lazy import
    except ImportError as exc:
        raise ImportError("TensorFlow is not installed. Run: python -m pip install -r requirements.txt") from exc
    try:
        model = tf.keras.models.load_model(path, compile=False)
    except Exception as exc:
        raise RuntimeError(
            f"Failed to load model {path.name}: {exc}. Make sure the local TensorFlow/Keras "
            "version matches the one used in Colab (see model_config.json -> 'versions')."
        ) from exc
    return model, path


def validate_model(model: Any, class_names: Sequence[str], config: Dict[str, Any]) -> None:
    """Check input shape, output size and class mapping against each other."""
    in_shape = tuple(model.input_shape)[1:]
    expected_in = (int(config["img_size"]), int(config["img_size"]), int(config["channels"]))
    if in_shape != expected_in:
        raise ModelConsistencyError(
            f"Input shape mismatch: model expects {in_shape}, config says {expected_in}")
    n_out = int(model.output_shape[-1])
    if n_out != len(class_names):
        raise ModelConsistencyError(
            f"Class mapping mismatch: model has {n_out} outputs, "
            f"classes_letters.json has {len(class_names)} classes")
    if int(config.get("num_classes", n_out)) != n_out:
        raise ModelConsistencyError(
            f"num_classes in config ({config['num_classes']}) != model outputs ({n_out})")


# --------------------------------------------------------------------------
# Prediction
# --------------------------------------------------------------------------

@dataclass
class Prediction:
    label: Optional[str]          # None when rejected (low confidence)
    best_label: str               # arg-max class, even if rejected
    confidence: float
    accepted: bool
    probabilities: np.ndarray = field(repr=False)
    top_k: List[tuple] = field(default_factory=list)


def predict_probabilities(model: Any, model_input: np.ndarray) -> np.ndarray:
    """model_input: (H, W, 3) uint8 RGB ROI -> probability vector."""
    batch = to_batch(model_input)
    try:
        out = model(batch, training=False)      # direct call: much faster than predict() for 1 image
    except TypeError:
        out = model.predict(batch, verbose=0)
    return np.asarray(out, dtype=np.float64)[0]


def top_k_predictions(probs: np.ndarray, class_names: Sequence[str], k: int = 3) -> List[tuple]:
    idx = np.argsort(probs)[::-1][:k]
    return [(class_names[i], float(probs[i])) for i in idx]


def decide(probs: np.ndarray, class_names: Sequence[str], threshold: float,
           k: int = 3) -> Prediction:
    """Apply the confidence threshold to a probability vector."""
    probs = np.asarray(probs, dtype=np.float64)
    if probs.shape[-1] != len(class_names):
        raise ModelConsistencyError(
            f"Probability vector has {probs.shape[-1]} entries but there are "
            f"{len(class_names)} classes")
    best = int(np.argmax(probs))
    conf = float(probs[best])
    accepted = conf >= threshold
    return Prediction(class_names[best] if accepted else None, class_names[best], conf,
                      accepted, probs, top_k_predictions(probs, class_names, k))


class TemporalSmoother:
    """Smooth per-frame predictions over the last N frames.

    method="probability_average": average the probability vectors, the reported
        confidence is the averaged probability of the winning class.
    method="majority_vote": most frequent arg-max class, the reported confidence
        is the mean probability of THAT class over the buffer (not the latest
        frame's maximum, which was a bug in the ASL version).
    Call reset() whenever the hand disappears.
    """

    def __init__(self, buffer_size: int = 7, method: str = "probability_average"):
        if buffer_size < 1:
            raise ValueError("buffer_size must be >= 1")
        if method not in ("probability_average", "majority_vote"):
            raise ValueError(f"Unknown smoothing method: {method}")
        self.method = method
        self.buffer: deque = deque(maxlen=buffer_size)

    def reset(self) -> None:
        self.buffer.clear()

    @property
    def is_full(self) -> bool:
        return len(self.buffer) == self.buffer.maxlen

    def update(self, probs: np.ndarray) -> np.ndarray:
        """Add one frame and return the smoothed probability vector."""
        self.buffer.append(np.asarray(probs, dtype=np.float64))
        stack = np.stack(self.buffer)
        if self.method == "probability_average":
            return stack.mean(axis=0)
        votes = np.bincount(stack.argmax(axis=1), minlength=stack.shape[1])
        winner = int(votes.argmax())
        smoothed = stack.mean(axis=0)
        # make sure the winner is the arg-max of the returned vector
        out = np.zeros_like(smoothed)
        out[winner] = smoothed[winner]
        rest = [i for i in range(len(out)) if i != winner]
        out[rest] = np.minimum(smoothed[rest], smoothed[winner] - 1e-9)
        return out


class SIBIPredictor:
    """Convenience bundle: model + class names + config, validated on creation."""

    def __init__(self, model: Any, class_names: Sequence[str], config: Dict[str, Any]):
        validate_model(model, class_names, config)
        self.model = model
        self.class_names = list(class_names)
        self.config = config
        self.threshold = float(config.get("confidence_threshold", 0.70))
        self._infer = self._build_compiled_inference()

    def _build_compiled_inference(self):
        """Compile the forward pass once with tf.function (much faster per frame than eager calls)."""
        try:
            import tensorflow as tf
        except ImportError:
            return None
        size = int(self.config["img_size"])
        model = self.model

        @tf.function(input_signature=[tf.TensorSpec((1, size, size, 3), tf.float32)])
        def infer(x):
            return model(x, training=False)

        return infer

    @classmethod
    def from_project(cls, config: Dict[str, Any], models_dir: Path = MODELS_DIR) -> "SIBIPredictor":
        model, _ = load_sibi_model(config, models_dir)
        classes = load_class_names(Path(models_dir) / config.get("classes_filename",
                                                                "classes_letters.json"))
        return cls(model, classes, config)

    def probabilities(self, model_input: np.ndarray) -> np.ndarray:
        size = int(self.config["img_size"])
        if model_input.shape != (size, size, 3):
            raise ModelConsistencyError(
                f"ROI has shape {model_input.shape}, expected {(size, size, 3)}")
        if self._infer is not None:
            return np.asarray(self._infer(to_batch(model_input)), dtype=np.float64)[0]
        return predict_probabilities(self.model, model_input)

    def predict(self, model_input: np.ndarray, k: int = 3) -> Prediction:
        return decide(self.probabilities(model_input), self.class_names, self.threshold, k)
