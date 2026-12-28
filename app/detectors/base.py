"""Detector interface shared by every backend."""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import List, Protocol

import numpy as np


@dataclass(frozen=True)
class Detection:
    """One detected object. The box is in pixels: x1, y1, x2, y2."""

    label: str
    score: float
    box: tuple[int, int, int, int]

    def as_dict(self) -> dict:
        d = asdict(self)
        d["box"] = list(self.box)
        return d


class Detector(Protocol):
    name: str

    def detect(self, frame: np.ndarray, threshold: float) -> List[Detection]:
        """Return the objects found in one BGR frame."""
        ...


def clamp_box(box, width: int, height: int) -> tuple[int, int, int, int]:
    """Keep a box inside the frame and in x1 < x2, y1 < y2 order."""
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    x1, x2 = sorted((x1, x2))
    y1, y2 = sorted((y1, y2))
    return (max(0, min(x1, width)), max(0, min(y1, height)),
            max(0, min(x2, width)), max(0, min(y2, height)))
