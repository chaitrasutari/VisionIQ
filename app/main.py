"""VisionIQ API: REST for single frames, WebSocket for a live stream."""
from __future__ import annotations

import base64
import binascii
import logging
import os
import time
from pathlib import Path
from contextlib import asynccontextmanager

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .analytics import Analytics
from .detectors import build_detector

log = logging.getLogger(__name__)
MAX_UPLOAD_BYTES = int(os.getenv("VISIONIQ_MAX_UPLOAD_BYTES", 8 * 1024 * 1024))
state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["detector"] = build_detector()
    state["analytics"] = Analytics(float(os.getenv("VISIONIQ_WINDOW_SECONDS", 60)))
    log.info("Detector backend: %s", state["detector"].name)
    yield
    state.clear()


app = FastAPI(title="VisionIQ", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o for o in os.getenv("VISIONIQ_CORS_ORIGINS", "http://localhost:5173").split(",") if o],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


class FrameMessage(BaseModel):
    """One WebSocket frame: a base64 JPEG or PNG, without a data URL prefix."""

    image: str
    threshold: float = Field(0.5, ge=0.0, le=1.0)


def decode_image(raw: bytes) -> np.ndarray:
    frame = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError("Not a readable image.")
    return frame


def run_detection(frame: np.ndarray, threshold: float) -> dict:
    started = time.perf_counter()
    detections = state["detector"].detect(frame, threshold)
    latency_ms = (time.perf_counter() - started) * 1000
    state["analytics"].record(detections, latency_ms)
    height, width = frame.shape[:2]
    return {
        "backend": state["detector"].name,
        "frame": {"width": width, "height": height},
        "latency_ms": round(latency_ms, 2),
        "count": len(detections),
        "detections": [d.as_dict() for d in detections],
    }


@app.get("/health")
def health() -> dict:
    detector = state.get("detector")
    return {"status": "ok" if detector else "starting",
            "backend": detector.name if detector else None}


@app.post("/detect")
async def detect(file: UploadFile = File(...),
                 threshold: float = Query(0.5, ge=0.0, le=1.0)) -> dict:
    raw = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, f"Image larger than {MAX_UPLOAD_BYTES} bytes.")
    try:
        frame = decode_image(raw)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return run_detection(frame, threshold)


@app.get("/analytics")
def analytics() -> dict:
    return state["analytics"].snapshot()


def mount_dashboard(application: FastAPI) -> None:
    """Serve the built dashboard at / when a build is present.

    The Docker image builds web/ into /srv/web_dist; running the API alone for
    local development has no build, and then only the API routes exist.
    """
    dist = Path(os.getenv("VISIONIQ_WEB_DIST", "web_dist"))
    if (dist / "index.html").exists():
        application.mount("/", StaticFiles(directory=dist, html=True), name="dashboard")
        log.info("Serving the dashboard from %s", dist)
    else:
        log.info("No dashboard build at %s; serving the API only", dist)


@app.websocket("/ws/detect")
async def ws_detect(websocket: WebSocket) -> None:
    """Take one JSON frame at a time and answer with its detections.

    A bad frame gets an error message and the connection stays open, so one
    dropped frame doesn't end the stream.
    """
    await websocket.accept()
    try:
        while True:
            payload = await websocket.receive_json()
            try:
                message = FrameMessage(**payload)
                raw = base64.b64decode(message.image, validate=True)
                frame = decode_image(raw)
            except (TypeError, ValueError, binascii.Error) as exc:
                await websocket.send_json({"error": f"Bad frame: {exc}"})
                continue
            await websocket.send_json(run_detection(frame, message.threshold))
    except WebSocketDisconnect:
        log.info("Client disconnected")


# Mounting "/" shadows anything declared after it, so this goes last.
mount_dashboard(app)
