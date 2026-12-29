# VisionIQ

Real-time object detection served over REST and a WebSocket, with a React
dashboard that draws boxes on the camera feed and shows rolling analytics.

```
browser camera ──JPEG frames──> WebSocket ──> detector ──> boxes + labels
                                                  │
                                            rolling counts ──> GET /analytics
```

## Demo

![Three photographs streamed in turn, with boxes and labels for a cat, cups, spoons, a dining table and a person](demo/demo.gif)

*The transformer backend, `hustvl/yolos-tiny`, on three CC0 photographs in
`demo/samples/`: a cat, a cafe table and a cameraman. The espresso shot alone
returns 12 objects at once. Measured on two CPU cores: 3.4 frames per second at
about 284 ms per frame.*

**Live demo.** The Space runs detection *in your browser* with
transformers.js: `Xenova/yolos-tiny` quantized to int8, fetched once and cached.
No frame leaves your machine, and a static Space costs nothing to host. The
FastAPI service in this repository is the server version of the same thing,
faster per frame but needing somewhere to run.

**Before and after.** `demo/before-after.mp4` runs the same clip through both
backends side by side. The motion backend manages 47 frames per second at 12 ms
but labels everything `motion`; the transformer names each object and runs at
3.5 frames per second at 280 ms. That is the whole trade-off in one frame.

`Dockerfile.space` builds the API and the dashboard into one container for a
Hugging Face Space, served on port 7860. Upload an image, which works anywhere,
or press *Start camera* to stream frames over the WebSocket — the camera needs
the page open in its own tab, since an embedded frame blocks camera access.

## What is here

| Part | Where | What it does |
|---|---|---|
| API | `app/main.py` | `POST /detect` for one image, `/ws/detect` for a stream, `GET /analytics`, `GET /health` |
| Detector backends | `app/detectors/` | A transformer backend and a motion backend behind one interface |
| Analytics | `app/analytics.py` | Counts per label, frames per second and latency over a rolling window |
| Dashboard | `web/` | React and Vite: camera feed, boxes, live stats |
| Space image | `Dockerfile.space` | Builds the dashboard and serves it beside the API |
| Tests | `tests/` | 15 tests covering the API, the window maths, bad input and the dashboard mount |

## Run it

The API needs Python 3.10 or newer:

```bash
pip install -r requirements.txt
uvicorn app.main:app --reload
```

The dashboard needs Node 18 or newer:

```bash
cd web && npm install && npm run dev   # http://localhost:5173
```

Or both at once with `docker compose up --build`.

Detect a single image:

```bash
curl -F file=@frame.jpg "http://localhost:8000/detect?threshold=0.5"
```

```json
{
  "backend": "transformer:hustvl/yolos-tiny",
  "frame": {"width": 640, "height": 480},
  "latency_ms": 184.2,
  "count": 2,
  "detections": [{"label": "person", "score": 0.97, "box": [34, 51, 220, 470]}]
}
```

## Detection backends

Set `VISIONIQ_BACKEND`:

- **`transformer`** — a DETR-family model from Hugging Face, `hustvl/yolos-tiny`
  by default, which names objects (person, car, dog). The weights are not in
  this repository and download on first use, so this backend needs network
  access the first time it runs.
- **`motion`** — background subtraction with OpenCV. No weights and no
  download, so it runs anywhere, but it reports *where* something moved rather
  than *what* it is. Every box is labelled `motion`.
- **`auto`** (default) — tries the transformer and falls back to motion.

The tests run against the motion backend, so CI needs no model download. The
accuracy of the transformer backend is whatever the chosen checkpoint reports;
this repository does not benchmark it, and no accuracy figure here is measured
on a custom dataset.

## Settings

| Variable | Default | Meaning |
|---|---|---|
| `VISIONIQ_BACKEND` | `auto` | `transformer`, `motion` or `auto` |
| `VISIONIQ_MODEL` | `hustvl/yolos-tiny` | Hugging Face model id |
| `VISIONIQ_WINDOW_SECONDS` | `60` | Analytics window |
| `VISIONIQ_MAX_UPLOAD_BYTES` | `8388608` | Largest accepted image |
| `VISIONIQ_CORS_ORIGINS` | `http://localhost:5173` | Comma-separated allowed origins |
| `VISIONIQ_WEB_DIST` | `web_dist` | Dashboard build to serve at `/`, if present |

## Test

```bash
VISIONIQ_BACKEND=motion pytest
```

## Notes and limits

- Frames are sent as base64 JPEGs over the WebSocket, one in flight at a time,
  so a slow detector cannot build up a backlog of frames.
- The analytics window lives in memory in one process. Running several workers
  would need shared storage such as Redis.
- There is no authentication, so do not expose it to the internet as it is.
