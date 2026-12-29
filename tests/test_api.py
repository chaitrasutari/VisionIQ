import base64
import io

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.analytics import Analytics
from app.detectors import Detection, MotionDetector, build_detector, clamp_box
from app.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:  # lifespan builds the detector
        yield c


def frame_bytes(frame) -> bytes:
    ok, buf = cv2.imencode(".jpg", frame)
    assert ok
    return buf.tobytes()


def moving_frames(size=240, box=60):
    """A pale background, then a dark square that moves: real motion to find."""
    frames = []
    for step in range(6):
        f = np.full((size, size, 3), 220, np.uint8)
        x = 20 + step * 25
        f[80:80 + box, x:x + box] = 20
        frames.append(f)
    return frames


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["backend"]


def test_detect_finds_the_moving_square(client):
    found = []
    for frame in moving_frames():
        body = client.post("/detect", files={"file": ("f.jpg", frame_bytes(frame), "image/jpeg")},
                           params={"threshold": 0.0}).json()
        found.append(body["count"])
    assert body["frame"] == {"width": 240, "height": 240}
    assert max(found) >= 1, "the moving square should be detected in some frame"
    for d in body["detections"]:
        x1, y1, x2, y2 = d["box"]
        assert 0 <= x1 < x2 <= 240 and 0 <= y1 < y2 <= 240
        assert 0.0 <= d["score"] <= 1.0


def test_detect_rejects_a_file_that_is_not_an_image(client):
    r = client.post("/detect", files={"file": ("x.jpg", b"not an image", "image/jpeg")})
    assert r.status_code == 400


def test_detect_rejects_a_too_large_upload(client):
    big = b"\xff" * (8 * 1024 * 1024 + 10)
    assert client.post("/detect", files={"file": ("x.jpg", big, "image/jpeg")}).status_code == 413


def test_threshold_out_of_range_is_rejected(client):
    assert client.post("/detect", files={"file": ("f.jpg", frame_bytes(moving_frames()[0]),
                                                  "image/jpeg")},
                       params={"threshold": 1.5}).status_code == 422


def test_websocket_streams_and_survives_a_bad_frame(client):
    frames = moving_frames()
    with client.websocket_connect("/ws/detect") as ws:
        for frame in frames:
            ws.send_json({"image": base64.b64encode(frame_bytes(frame)).decode(),
                          "threshold": 0.0})
            reply = ws.receive_json()
            assert "detections" in reply
        ws.send_json({"image": "@@@not base64@@@"})
        assert "error" in ws.receive_json()
        ws.send_json({"image": base64.b64encode(frame_bytes(frames[-1])).decode()})
        assert "detections" in ws.receive_json()  # still alive


def test_analytics_endpoint_counts_frames(client):
    body = client.get("/analytics").json()
    assert body["frames"] > 0 and body["avg_latency_ms"] >= 0


def test_analytics_forgets_old_frames():
    a = Analytics(window_seconds=10)
    a.record([Detection("cat", 0.9, (0, 0, 1, 1))], 5.0, now=100.0)
    a.record([Detection("dog", 0.8, (0, 0, 1, 1))], 7.0, now=105.0)
    snap = a.snapshot(now=106.0)
    assert snap["frames"] == 2 and snap["by_label"] == {"cat": 1, "dog": 1}
    assert snap["fps"] == 0.2  # two frames, five seconds apart
    assert a.snapshot(now=200.0)["frames"] == 0


def test_analytics_of_a_single_frame_reports_no_rate():
    a = Analytics()
    a.record([], 4.0, now=1.0)
    assert a.snapshot(now=1.0)["fps"] == 0.0


def test_clamp_box_orders_and_bounds():
    assert clamp_box((30, 40, 10, 5), 20, 20) == (10, 5, 20, 20)
    assert clamp_box((-9, -9, 5, 5), 20, 20) == (0, 0, 5, 5)


def test_motion_detector_ignores_a_still_frame():
    detector = MotionDetector()
    still = np.full((120, 120, 3), 128, np.uint8)
    for _ in range(5):
        detections = detector.detect(still, 0.0)
    assert detections == []


def test_unknown_backend_is_rejected():
    with pytest.raises(ValueError):
        build_detector("banana")


def test_motion_backend_can_be_forced():
    assert build_detector("motion").name == "motion"


def test_the_dashboard_is_served_when_a_build_is_present(tmp_path, monkeypatch):
    """The Space serves the built dashboard at / from the same app."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient as Client

    dist = tmp_path / "dist"
    dist.mkdir()
    (dist / "index.html").write_text("<title>VisionIQ</title>")
    monkeypatch.setenv("VISIONIQ_WEB_DIST", str(dist))

    from app.main import health, mount_dashboard

    application = FastAPI()
    application.get("/health")(health)
    mount_dashboard(application)
    with Client(application) as c:
        assert "VisionIQ" in c.get("/").text          # the build is served
        assert c.get("/health").status_code == 200    # routes are not shadowed


def test_no_dashboard_mount_without_a_build(tmp_path, monkeypatch):
    from fastapi import FastAPI

    monkeypatch.setenv("VISIONIQ_WEB_DIST", str(tmp_path / "absent"))
    from app.main import mount_dashboard

    application = FastAPI()
    mount_dashboard(application)
    assert not any(getattr(r, "name", "") == "dashboard" for r in application.routes)
