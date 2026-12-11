"""Shared utilities for the SIBI Alphabet Recognition project.

Modules
-------
dataset_utils  : dataset discovery, label parsing, manifest, duplicate analysis
preprocessing  : configuration, MediaPipe hand detection, ROI extraction, resizing
prediction     : model / class-mapping loading, prediction, thresholding, smoothing

`preprocessing` and `dataset_utils` do not import TensorFlow, so they can be
used (and tested) without a TensorFlow installation. `prediction` imports
TensorFlow lazily, only when a model is actually loaded.
"""

__version__ = "1.0.0"
