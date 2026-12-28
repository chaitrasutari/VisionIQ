import { useCallback, useEffect, useRef, useState } from "react";

const API = import.meta.env.VITE_API_URL ?? "http://localhost:8000";
const WS = API.replace(/^http/, "ws") + "/ws/detect";
const PALETTE = ["#2563eb", "#db2777", "#16a34a", "#d97706", "#7c3aed", "#0891b2"];

/** Colour per label, so a label keeps the same colour across frames. */
function colourFor(label, labels) {
  const index = labels.indexOf(label);
  return PALETTE[(index < 0 ? 0 : index) % PALETTE.length];
}

/** Draws the video frame and the boxes on top of it. */
function Overlay({ videoRef, result, labels }) {
  const canvasRef = useRef(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    const video = videoRef.current;
    if (!canvas || !video || !video.videoWidth) return;
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    const ctx = canvas.getContext("2d");
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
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
  }, [result, videoRef, labels]);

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
  const socketRef = useRef(null);
  const [streaming, setStreaming] = useState(false);
  const [result, setResult] = useState(null);
  const [analytics, setAnalytics] = useState(null);
  const [threshold, setThreshold] = useState(0.5);
  const [error, setError] = useState(null);
  const thresholdRef = useRef(threshold);
  thresholdRef.current = threshold;

  const stop = useCallback(() => {
    socketRef.current?.close();
    socketRef.current = null;
    videoRef.current?.srcObject?.getTracks().forEach((t) => t.stop());
    setStreaming(false);
  }, []);

  const start = useCallback(async () => {
    setError(null);
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ video: true });
      videoRef.current.srcObject = stream;
      await videoRef.current.play();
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

  useEffect(() => () => stop(), [stop]);

  useEffect(() => {
    const id = setInterval(() => {
      fetch(`${API}/analytics`).then((r) => r.json()).then(setAnalytics).catch(() => {});
    }, 1000);
    return () => clearInterval(id);
  }, []);

  return (
    <main>
      <header>
        <h1>VisionIQ</h1>
        <p>Live object detection, streamed over a WebSocket. Backend: {result?.backend ?? "not connected"}.</p>
      </header>
      {error && <p className="error">{error}</p>}
      <div className="controls">
        <button onClick={streaming ? stop : start}>{streaming ? "Stop" : "Start camera"}</button>
        <label>
          Confidence: {threshold.toFixed(2)}
          <input type="range" min="0" max="1" step="0.05" value={threshold}
                 onChange={(e) => setThreshold(Number(e.target.value))} />
        </label>
      </div>
      <video ref={videoRef} playsInline muted hidden />
      <Overlay videoRef={videoRef} result={result} labels={Object.keys(analytics?.by_label ?? {})} />
      <Stats analytics={analytics} result={result} />
    </main>
  );
}
