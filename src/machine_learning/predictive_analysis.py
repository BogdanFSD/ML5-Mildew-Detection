"""Shared preprocessing for the fitted pipeline and the Streamlit app."""

from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import sklearn
from PIL import Image, ImageFilter

_ARTIFACT = Path(__file__).resolve().parents[2] / "outputs" / "leaf_model.joblib"
_LABELS = {"healthy": "Healthy", "powdery_mildew": "Powdery mildew"}


def _features(images, *, mode):
    return np.stack([_describe(image, mode) for image in images])


def _describe(image, mode):
    resized = image.convert("RGB").resize((128, 128), Image.Resampling.BILINEAR)
    rgb = np.asarray(resized, dtype=np.float32)
    if mode == "corners":
        # Four 16x16 corners. Compute each separately to avoid artificial seams.
        return np.mean(
            [
                _statistics(rgb[row, col])
                for row in (slice(16), slice(-16, None))
                for col in (slice(16), slice(-16, None))
            ],
            axis=0,
        )
    if mode == "full":
        return _statistics(rgb)
    if mode == "mean":
        return rgb.mean(axis=(0, 1))
    raise ValueError(f"Unknown image feature mode {mode!r}")


def _statistics(rgb):
    resized = Image.fromarray(rgb.astype(np.uint8))
    mean = rgb.mean(axis=(0, 1))

    # Channel variation and detail at two spatial scales.
    stats = [mean, rgb.std(axis=(0, 1))]
    for radius in (1, 3):
        blurred = resized.filter(ImageFilter.GaussianBlur(radius))
        detail = np.abs(rgb - np.asarray(blurred))
        stats.extend([detail.mean(axis=(0, 1)), detail.std(axis=(0, 1))])
    return np.concatenate(stats)


@lru_cache(maxsize=1)
def _load(path, modified):
    # Only load the trusted artifact produced by train.py, never an upload.
    model = joblib.load(path)
    if model["sklearn"] != sklearn.__version__:
        raise ValueError(f"{path} requires scikit-learn {model['sklearn']}")
    classes = model["pipeline"].classes_.tolist()
    if set(classes) != set(_LABELS) or classes != model["report"]["classes"]:
        raise ValueError(f"Unexpected classes in {path}")
    return model


def _model():
    return _load(_ARTIFACT, _ARTIFACT.stat().st_mtime_ns)
