import { useCallback, useEffect, useRef, useState } from "react";

import { Analytics } from "./analytics.js";
import { backendName, canvasFromImage, detectCanvas, loadDetector } from "./localDetector.js";

// With no server behind it, the page runs detection in the browser instead.
const LOCAL = import.meta.env.VITE_LOCAL_INFERENCE === "true";
const localAnalytics = new Analytics(60);

const API = import.meta.env.VITE_API_URL ?? "http://localhost:8000";
const WS = API.replace(/^http/, "ws") + "/ws/detect";
const PALETTE = ["#2563eb", "#db2777", "#16a34a", "#d97706", "#7c3aed", "#0891b2"];

/** Colour per label, so a label keeps the same colour across frames. */
function colourFor(label, labels) {
  const index = labels.indexOf(label);
  return PALETTE[(index < 0 ? 0 : index) % PALETTE.length];
}

/** Draws the video frame and the boxes on top of it. */
function Overlay({ videoRef, stillRef, result, labels }) {
  const canvasRef = useRef(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    const video = videoRef.current;
    const still = stillRef?.current;
    // A still from an upload wins over the camera, so the demo works either way.
    const source = still ?? video;
    const width = still ? still.naturalWidth : video?.videoWidth;
    const height = still ? still.naturalHeight : video?.videoHeight;
    if (!canvas || !source || !width) return;
    canvas.width = width;
    canvas.height = height;
    const ctx = canvas.getContext("2d");
    ctx.drawImage(source, 0, 0, canvas.width, canvas.height);
    if (!result) return;
    const scaleX = canvas.width / result.frame.width;
    const scaleY = canvas.height / result.frame.height;
    ctx.lineWidth = 2;
    ctx.font = "14px system-ui, sans-serif";
    ctx.textBaseline = "top";
    for (const d of result.detections) {
      const [x1, y1, x2, y2] = d.box;
      const colour = colourFor(d.label, labels);
      ctx.strokeStyle = colour;
      ctx.strokeRect(x1 * scaleX, y1 * scaleY, (x2 - x1) * scaleX, (y2 - y1) * scaleY);
      const text = `${d.label} ${(d.score * 100).toFixed(0)}%`;
      const width = ctx.measureText(text).width + 8;
      ctx.fillStyle = colour;
      ctx.fillRect(x1 * scaleX, Math.max(0, y1 * scaleY - 18), width, 18);
      ctx.fillStyle = "#fff";
      ctx.fillText(text, x1 * scaleX + 4, Math.max(0, y1 * scaleY - 17));
    }
  }, [result, videoRef, stillRef, labels]);

  return <canvas ref={canvasRef} className="feed" />;
}

function Stats({ analytics, result }) {
  if (!analytics) return null;
  const tiles = [
    ["Objects now", result ? result.count : 0],
    ["Frames in window", analytics.frames],
    ["Frames per second", analytics.fps],
    ["Latency, average", `${analytics.avg_latency_ms} ms`],
    ["Latency, 95th", `${analytics.p95_latency_ms} ms`],
  ];
  return (
    <>
      <div className="tiles">
        {tiles.map(([label, value]) => (
          <div className="tile" key={label}>
            <span className="tile-value">{value}</span>
            <span className="tile-label">{label}</span>
          </div>
        ))}
      </div>
      <h2>Objects seen in the last {analytics.window_seconds} seconds</h2>
      <table>
        <thead>
          <tr><th>Label</th><th>Count</th></tr>
        </thead>
        <tbody>
          {Object.entries(analytics.by_label).map(([label, count]) => (
            <tr key={label}>
              <td><span className="dot" style={{ background: colourFor(label, Object.keys(analytics.by_label)) }} />{label}</td>
              <td>{count}</td>
            </tr>
          ))}
          {Object.keys(analytics.by_label).length === 0 && (
            <tr><td colSpan={2}>Nothing yet.</td></tr>
          )}
        </tbody>
      </table>
    </>
  );
}

export default function App() {
  const videoRef = useRef(null);
  const stillRef = useRef(null);
  const socketRef = useRef(null);
  const [streaming, setStreaming] = useState(false);
  const [result, setResult] = useState(null);
  const [analytics, setAnalytics] = useState(null);
  const [threshold, setThreshold] = useState(0.5);
  const [error, setError] = useState(null);
  const [loadingPercent, setLoadingPercent] = useState(null);
  const runningRef = useRef(false);
  const thresholdRef = useRef(threshold);
  thresholdRef.current = threshold;

  const stop = useCallback(() => {
    runningRef.current = false;
    socketRef.current?.close();
    socketRef.current = null;
    videoRef.current?.srcObject?.getTracks().forEach((t) => t.stop());
    setStreaming(false);
  }, []);

  const start = useCallback(async () => {
    setError(null);
    try {
      stillRef.current = null;
      const stream = await navigator.mediaDevices.getUserMedia({ video: true });
      videoRef.current.srcObject = stream;
      await videoRef.current.play();
      if (LOCAL) {
        setLoadingPercent(0);
        await loadDetector(setLoadingPercent);
        setLoadingPercent(null);
        runningRef.current = true;
        setStreaming(true);
        runLocalLoop();
        return;
      }
      const socket = new WebSocket(WS);
      socketRef.current = socket;
      socket.onerror = () => setError("Lost the connection to the API.");
      socket.onmessage = (event) => {
        const payload = JSON.parse(event.data);
        if (payload.error) setError(payload.error);
        else setResult(payload);
        sendFrame(); // one frame in flight at a time, so the queue can't grow
      };
      socket.onopen = () => { setStreaming(true); sendFrame(); };
    } catch (err) {
      setError(`Could not start the camera: ${err.message}`);
    }
  }, []);

  /** Copy the current video frame into a canvas. */
  function frameCanvas() {
    const video = videoRef.current;
    if (!video?.videoWidth) return null;
    const canvas = document.createElement("canvas");
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    canvas.getContext("2d").drawImage(video, 0, 0);
    return canvas;
  }

  /** Detect frame after frame in the browser, one at a time. */
  async function runLocalLoop() {
    while (runningRef.current) {
      const canvas = frameCanvas();
      if (!canvas) {
        await new Promise((r) => setTimeout(r, 100));
        continue;
      }
      try {
        const payload = await detectCanvas(canvas, thresholdRef.current);
        if (!runningRef.current) return;
        localAnalytics.record(payload.detections, payload.latency_ms);
        setResult(payload);
      } catch (err) {
        setError(`Detection failed: ${err.message}`);
        runningRef.current = false;
      }
    }
  }

  /** Grab the current video frame as a JPEG and send it. */
  function sendFrame() {
    const socket = socketRef.current;
    const video = videoRef.current;
    if (!socket || socket.readyState !== WebSocket.OPEN || !video?.videoWidth) return;
    const canvas = document.createElement("canvas");
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    canvas.getContext("2d").drawImage(video, 0, 0);
    const image = canvas.toDataURL("image/jpeg", 0.7).split(",")[1];
    socket.send(JSON.stringify({ image, threshold: thresholdRef.current }));
  }

  /** Detect on a still image, for visitors without a camera. */
  async function detectImage(file) {
    setError(null);
    if (LOCAL) {
      try {
        setLoadingPercent(0);
        await loadDetector(setLoadingPercent);
        setLoadingPercent(null);
        const image = new Image();
        image.src = URL.createObjectURL(file);
        await image.decode();
        const payload = await detectCanvas(canvasFromImage(image), threshold);
        localAnalytics.record(payload.detections, payload.latency_ms);
        stillRef.current = image;
        setResult(payload);
      } catch (err) {
        setLoadingPercent(null);
        setError(`Could not detect on that image: ${err.message}`);
      }
      return;
    }
    const body = new FormData();
    body.append("file", file);
    try {
      const response = await fetch(`${API}/detect?threshold=${threshold}`, { method: "POST", body });
      if (!response.ok) throw new Error(`API returned ${response.status}`);
      const payload = await response.json();
      const image = new Image();
      image.onload = () => { stillRef.current = image; setResult(payload); };
      image.src = URL.createObjectURL(file);
    } catch (err) {
      setError(`Could not detect on that image: ${err.message}`);
    }
  }

  useEffect(() => () => stop(), [stop]);

  useEffect(() => {
    const id = setInterval(() => {
      if (LOCAL) {
        setAnalytics(localAnalytics.snapshot());
        return;
      }
      fetch(`${API}/analytics`).then((r) => r.json()).then(setAnalytics).catch(() => {});
    }, 1000);
    return () => clearInterval(id);
  }, []);

  return (
    <main>
      <header>
        <h1>VisionIQ</h1>
        <p>
          {LOCAL
            ? "Live object detection running entirely in your browser. Nothing is uploaded."
            : "Live object detection, streamed over a WebSocket."}{" "}
          Backend: {result?.backend ?? (LOCAL ? backendName : "not connected")}.
        </p>
      </header>
      {error && <p className="error">{error}</p>}
      {loadingPercent !== null && (
        <p className="notice">
          Fetching the model, {loadingPercent}% — this happens once, then the
          browser caches it.
        </p>
      )}
      <div className="controls">
        <button onClick={streaming ? stop : start}>{streaming ? "Stop" : "Start camera"}</button>
        <label className="upload">
          Or detect on an image
          <input type="file" accept="image/*"
                 onChange={(e) => e.target.files?.[0] && detectImage(e.target.files[0])} />
        </label>
        <label>
          Confidence: {threshold.toFixed(2)}
          <input type="range" min="0" max="1" step="0.05" value={threshold}
                 onChange={(e) => setThreshold(Number(e.target.value))} />
        </label>
      </div>
      <video ref={videoRef} playsInline muted hidden />
      <Overlay videoRef={videoRef} stillRef={stillRef} result={result} labels={Object.keys(analytics?.by_label ?? {})} />
      <Stats analytics={analytics} result={result} />
    </main>
  );
}
