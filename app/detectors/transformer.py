"""Transformer detection backend (DETR-family models from Hugging Face).

The weights are not in this repository. The first call downloads them, so the
service falls back to the motion backend when they are unavailable, which keeps
CI and offline machines working.
"""
from __future__ import annotations

import logging
from typing import List

import numpy as np

from .base import Detection, clamp_box

log = logging.getLogger(__name__)
DEFAULT_MODEL = "hustvl/yolos-tiny"


class TransformerDetector:
    """Wraps a Hugging Face object-detection model."""

    def __init__(self, model_name: str = DEFAULT_MODEL):
        self.name = f"transformer:{model_name}"
        self.model_name = model_name
        self._model = None
        self._processor = None

    def load(self) -> None:
        """Load weights. Raises if transformers or the weights are missing."""
        from transformers import AutoImageProcessor, AutoModelForObjectDetection

        self._processor = AutoImageProcessor.from_pretrained(self.model_name)
        self._model = AutoModelForObjectDetection.from_pretrained(self.model_name)
        self._model.eval()
        log.info("Loaded %s", self.model_name)

    def detect(self, frame: np.ndarray, threshold: float = 0.5) -> List[Detection]:
        if self._model is None:
            self.load()
        import torch

        height, width = frame.shape[:2]
        rgb = frame[:, :, ::-1]  # BGR to RGB
        inputs = self._processor(images=rgb, return_tensors="pt")
        with torch.no_grad():
            outputs = self._model(**inputs)
        processed = self._processor.post_process_object_detection(
            outputs, threshold=threshold, target_sizes=torch.tensor([[height, width]])
        )[0]
        out = []
        for score, label, box in zip(processed["scores"], processed["labels"], processed["boxes"]):
            out.append(Detection(
                label=self._model.config.id2label[int(label)],
                score=round(float(score), 4),
                box=clamp_box(box.tolist(), width, height),
            ))
        return sorted(out, key=lambda d: -d.score)
