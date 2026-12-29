---
title: VisionIQ
emoji: 👁️
colorFrom: blue
colorTo: indigo
sdk: static
app_file: index.html
pinned: false
license: mit
---

# VisionIQ

Object detection with a live dashboard: boxes over the image, per-label counts,
frame rate and latency percentiles.

**Everything runs in your browser.** The model (`Xenova/yolos-tiny`, quantized)
is fetched once and cached, then inference happens on your own machine — no
image or video frame is ever uploaded. Upload a photo, or press *Start camera*
to stream from your webcam; for the camera, open this Space in its own tab,
since an embedded frame blocks camera access.

The repository behind this also contains the server version: a FastAPI service
with REST and WebSocket endpoints that runs the full-size PyTorch model, which
is faster per frame but needs somewhere to run.

Source: https://github.com/chaitrasutari/VisionIQ
