"""Rolling counts over recent frames, for the dashboard."""
from __future__ import annotations

import time
from collections import Counter, deque
from threading import Lock
from typing import Iterable

from .detectors import Detection


class Analytics:
    """Keeps the last `window_seconds` of detections and summarizes them.

    Safe to call from several requests at once.
    """

    def __init__(self, window_seconds: float = 60.0, max_frames: int = 2000):
        self.window_seconds = window_seconds
        self._frames: deque[tuple[float, int, float]] = deque(maxlen=max_frames)
        self._labels: deque[tuple[float, str]] = deque(maxlen=max_frames * 20)
        self._lock = Lock()

    def record(self, detections: Iterable[Detection], latency_ms: float,
               now: float | None = None) -> None:
        now = time.monotonic() if now is None else now
        detections = list(detections)
        with self._lock:
            self._frames.append((now, len(detections), latency_ms))
            for d in detections:
                self._labels.append((now, d.label))

    def _trim(self, now: float) -> None:
        cutoff = now - self.window_seconds
        while self._frames and self._frames[0][0] < cutoff:
            self._frames.popleft()
        while self._labels and self._labels[0][0] < cutoff:
            self._labels.popleft()

    def snapshot(self, now: float | None = None) -> dict:
        now = time.monotonic() if now is None else now
        with self._lock:
            self._trim(now)
            frames = list(self._frames)
            labels = [label for _, label in self._labels]
        if not frames:
            return {"window_seconds": self.window_seconds, "frames": 0, "objects": 0,
                    "fps": 0.0, "avg_latency_ms": 0.0, "p95_latency_ms": 0.0, "by_label": {}}
        latencies = sorted(l for _, _, l in frames)
        span = frames[-1][0] - frames[0][0]
        return {
            "window_seconds": self.window_seconds,
            "frames": len(frames),
            "objects": sum(c for _, c, _ in frames),
            # One frame cannot give a rate, so report 0 until there are two.
            "fps": round((len(frames) - 1) / span, 2) if span > 0 else 0.0,
            "avg_latency_ms": round(sum(latencies) / len(latencies), 2),
            "p95_latency_ms": round(latencies[min(len(latencies) - 1,
                                                  int(0.95 * len(latencies)))], 2),
            "by_label": dict(Counter(labels).most_common()),
        }
