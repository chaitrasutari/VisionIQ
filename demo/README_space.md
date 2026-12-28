---
title: VisionIQ
emoji: 👁️
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
license: mit
---

# VisionIQ

Real-time object detection with a live dashboard: boxes drawn over the feed,
per-label counts, frame rate and latency percentiles.

**Two ways to try it.** Upload an image, which works everywhere. Or press
*Start camera* to stream frames over a WebSocket — for that, open this Space in
its own tab rather than embedded, since an embedded frame blocks camera access.

Detection runs a DETR-family transformer (`hustvl/yolos-tiny`). If the weights
cannot be fetched, the service falls back to OpenCV motion detection, which
finds movement but cannot name objects; each result names the backend that
produced it. That fallback compares consecutive frames, so a single uploaded
image gives it nothing to compare against and it reports the whole frame — the
camera stream is where that backend means anything.

Source: https://github.com/chaitrasutari/VisionIQ
