/**
 * Rolling analytics in the browser.
 *
 * Mirrors app/analytics.py, so the static page shows the same tiles as the
 * served dashboard: per-label counts, frames per second and latency
 * percentiles over a moving window.
 */
export class Analytics {
  constructor(windowSeconds = 60) {
    this.windowSeconds = windowSeconds;
    this.frames = []; // { at, count, latency }
    this.labels = []; // { at, label }
  }

  record(detections, latencyMs, now = performance.now() / 1000) {
    this.frames.push({ at: now, count: detections.length, latency: latencyMs });
    for (const d of detections) this.labels.push({ at: now, label: d.label });
  }

  snapshot(now = performance.now() / 1000) {
    const cutoff = now - this.windowSeconds;
    this.frames = this.frames.filter((f) => f.at >= cutoff);
    this.labels = this.labels.filter((l) => l.at >= cutoff);

    if (this.frames.length === 0) {
      return {
        window_seconds: this.windowSeconds, frames: 0, objects: 0, fps: 0,
        avg_latency_ms: 0, p95_latency_ms: 0, by_label: {},
      };
    }

    const latencies = this.frames.map((f) => f.latency).sort((a, b) => a - b);
    const span = this.frames[this.frames.length - 1].at - this.frames[0].at;
    const counts = {};
    for (const { label } of this.labels) counts[label] = (counts[label] ?? 0) + 1;
    const byLabel = Object.fromEntries(
      Object.entries(counts).sort((a, b) => b[1] - a[1])
    );

    const round = (n) => Math.round(n * 100) / 100;
    return {
      window_seconds: this.windowSeconds,
      frames: this.frames.length,
      objects: this.frames.reduce((sum, f) => sum + f.count, 0),
      // One frame cannot give a rate, so report 0 until there are two.
      fps: span > 0 ? round((this.frames.length - 1) / span) : 0,
      avg_latency_ms: round(latencies.reduce((a, b) => a + b, 0) / latencies.length),
      p95_latency_ms: round(
        latencies[Math.min(latencies.length - 1, Math.floor(0.95 * latencies.length))]
      ),
      by_label: byLabel,
    };
  }
}
