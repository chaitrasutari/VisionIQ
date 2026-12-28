"""Backend registry. VISIONIQ_BACKEND picks one: transformer, motion or auto."""
from __future__ import annotations

import logging
import os

from .base import Detection, Detector, clamp_box
from .motion import MotionDetector
from .transformer import TransformerDetector, DEFAULT_MODEL

log = logging.getLogger(__name__)
__all__ = ["Detection", "Detector", "clamp_box", "MotionDetector",
           "TransformerDetector", "build_detector"]


def build_detector(backend: str | None = None, model_name: str | None = None) -> Detector:
    """Build the detector named by `backend`.

    auto (the default) tries the transformer and falls back to motion, so a
    machine without the weights still serves requests.
    """
    backend = (backend or os.getenv("VISIONIQ_BACKEND", "auto")).lower()
    model_name = model_name or os.getenv("VISIONIQ_MODEL", DEFAULT_MODEL)

    if backend == "motion":
        return MotionDetector()
    if backend == "transformer":
        detector = TransformerDetector(model_name)
        detector.load()  # fail now rather than on the first frame
        return detector
    if backend != "auto":
        raise ValueError(f"Unknown backend {backend!r}: use transformer, motion or auto.")

    try:
        detector = TransformerDetector(model_name)
        detector.load()
        return detector
    except Exception as exc:  # no transformers, no weights, no network
        log.warning("Falling back to the motion backend: %s", exc)
        return MotionDetector()
