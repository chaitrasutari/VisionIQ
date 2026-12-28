"""Motion backend: background subtraction with OpenCV.

No model weights, so it runs anywhere. It finds moving regions rather than
naming objects, which makes it the fallback when the transformer weights are
unavailable and the backend used by the tests.
"""
from __future__ import annotations

from typing import List

import cv2
import numpy as np

from .base import Detection, clamp_box


class MotionDetector:
    name = "motion"

    def __init__(self, min_area_fraction: float = 0.002, history: int = 120):
        self.min_area_fraction = min_area_fraction
        self._subtractor = cv2.createBackgroundSubtractorMOG2(
            history=history, varThreshold=32, detectShadows=False
        )

    def detect(self, frame: np.ndarray, threshold: float = 0.5) -> List[Detection]:
        height, width = frame.shape[:2]
        mask = self._subtractor.apply(cv2.GaussianBlur(frame, (5, 5), 0))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        min_area = self.min_area_fraction * width * height
        out = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < min_area:
                continue
            x, y, w, h = cv2.boundingRect(contour)
            # Score by how much of the frame moved, capped so it stays a probability.
            score = min(1.0, area / (0.25 * width * height))
            if score < threshold:
                continue
            out.append(Detection("motion", round(float(score), 4),
                                 clamp_box((x, y, x + w, y + h), width, height)))
        return sorted(out, key=lambda d: -d.score)
