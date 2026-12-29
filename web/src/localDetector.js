/**
 * In-browser object detection with transformers.js.
 *
 * The hosted demo is a static page with no server, so detection runs on the
 * visitor's own machine: the ONNX weights are fetched from the Hugging Face
 * hub once and cached by the browser. Results are shaped exactly like the
 * FastAPI service's, so the dashboard does not care which one produced them.
 */

const MODEL = import.meta.env.VITE_MODEL ?? "Xenova/yolos-tiny";

let detectorPromise = null;

/**
 * Serve the ONNX Runtime WebAssembly files from this site rather than a public
 * CDN: one less third party in the path, and the page keeps working if that
 * CDN is blocked or down.
 */
async function useLocalRuntime() {
  const { env } = await import("@huggingface/transformers");
  env.backends.onnx.wasm.wasmPaths = new URL("ort/", document.baseURI).href;
  env.allowLocalModels = false; // weights come from the Hugging Face hub
}

/** Load the model once and reuse it. `onProgress` reports the download. */
export function loadDetector(onProgress) {
  if (!detectorPromise) {
    detectorPromise = (async () => {
      await useLocalRuntime();
      const { pipeline } = await import("@huggingface/transformers");
      return pipeline("object-detection", MODEL, {
        dtype: "q8", // quantized: roughly a quarter of the download, same labels
        progress_callback: (p) => {
          if (onProgress && p.status === "progress" && p.total) {
            onProgress(Math.round((p.loaded / p.total) * 100));
          }
        },
      });
    })().catch((error) => {
      detectorPromise = null; // let a later attempt retry
      throw error;
    });
  }
  return detectorPromise;
}

export const backendName = `browser:${MODEL}`;

/**
 * Detect objects in a canvas.
 * Returns { backend, frame, latency_ms, count, detections } — the same shape
 * the REST and WebSocket endpoints return.
 */
export async function detectCanvas(canvas, threshold) {
  const detector = await loadDetector();
  const started = performance.now();
  const output = await detector(canvas.toDataURL("image/jpeg", 0.8), {
    threshold,
    percentage: false,
  });
  const latency = performance.now() - started;

  const detections = output
    .map(({ label, score, box }) => ({
      label,
      score: Math.round(score * 10000) / 10000,
      box: [
        Math.max(0, Math.round(box.xmin)),
        Math.max(0, Math.round(box.ymin)),
        Math.min(canvas.width, Math.round(box.xmax)),
        Math.min(canvas.height, Math.round(box.ymax)),
      ],
    }))
    .sort((a, b) => b.score - a.score);

  return {
    backend: backendName,
    frame: { width: canvas.width, height: canvas.height },
    latency_ms: Math.round(latency * 100) / 100,
    count: detections.length,
    detections,
  };
}

/** Draw an image file into a canvas, so it can be detected on. */
export function canvasFromImage(image) {
  const canvas = document.createElement("canvas");
  canvas.width = image.naturalWidth;
  canvas.height = image.naturalHeight;
  canvas.getContext("2d").drawImage(image, 0, 0);
  return canvas;
}
