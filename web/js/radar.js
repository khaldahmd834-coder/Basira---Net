// Polar radar: crisp at any size (devicePixelRatio aware), animated with
// requestAnimationFrame independently of the telemetry rate. Colours come
// from each detection's server-side `threat`; sectors are not re-derived here.

export const THREAT_COLORS = { high: "#ff4d6d", near: "#ff9f43", low: "#00e5a8" };

// Display only: matches SECTOR_EDGE_DEG in basira/rules.py.
const SECTOR_EDGE_DEG = 12;

export class Radar {
  constructor(canvas, { maxDist = 5, halfFov = 35 } = {}) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.maxDist = maxDist;
    this.halfFov = halfFov;
    this.detections = [];
    this.priorityId = null;
    this.sweep = -halfFov;
    this.reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    this.w = 0;
    this.h = 0;
    new ResizeObserver(() => this.resize()).observe(canvas);
    this.resize();
    requestAnimationFrame(() => this.frame());
  }

  resize() {
    const rect = this.canvas.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    this.w = Math.max(1, rect.width);
    this.h = Math.max(1, rect.height);
    this.canvas.width = Math.round(this.w * dpr);
    this.canvas.height = Math.round(this.h * dpr);
    this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  }

  update(detections, priorityId) {
    this.detections = Array.isArray(detections) ? detections : [];
    this.priorityId = priorityId;
  }

  frame() {
    if (!this.reducedMotion) {
      this.sweep += 0.9;
      if (this.sweep > this.halfFov) this.sweep = -this.halfFov;
    }
    this.draw();
    requestAnimationFrame(() => this.frame());
  }

  point(deg, r) {
    const rad = ((deg - 90) * Math.PI) / 180;
    return [this.cx + Math.cos(rad) * r, this.cy + Math.sin(rad) * r];
  }

  draw() {
    const { ctx, w, h, halfFov, maxDist } = this;
    const sinHalf = Math.sin((halfFov * Math.PI) / 180);
    this.cx = w / 2;
    this.cy = h - 16;
    const maxR = Math.max(10, Math.min((w - 40) / (2 * sinHalf), h - 36));
    this.maxR = maxR;
    ctx.clearRect(0, 0, w, h);

    const a0 = ((-halfFov - 90) * Math.PI) / 180;
    const a1 = ((halfFov - 90) * Math.PI) / 180;

    // Field-of-view fan
    ctx.beginPath();
    ctx.moveTo(this.cx, this.cy);
    ctx.arc(this.cx, this.cy, maxR, a0, a1);
    ctx.closePath();
    ctx.fillStyle = "rgba(0, 229, 168, 0.035)";
    ctx.fill();

    // Center sector band
    const c0 = ((-SECTOR_EDGE_DEG - 90) * Math.PI) / 180;
    const c1 = ((SECTOR_EDGE_DEG - 90) * Math.PI) / 180;
    ctx.beginPath();
    ctx.moveTo(this.cx, this.cy);
    ctx.arc(this.cx, this.cy, maxR, c0, c1);
    ctx.closePath();
    ctx.fillStyle = "rgba(0, 229, 168, 0.05)";
    ctx.fill();

    // Distance rings
    ctx.lineWidth = 1;
    ctx.font = "11px 'Segoe UI', system-ui, sans-serif";
    ctx.textBaseline = "middle";
    for (let m = 1; m <= maxDist; m++) {
      const r = (m / maxDist) * maxR;
      ctx.beginPath();
      ctx.arc(this.cx, this.cy, r, a0, a1);
      ctx.strokeStyle = m === maxDist ? "#2c3a50" : "#1f2a3b";
      ctx.stroke();
      const [lx, ly] = this.point(halfFov, r);
      ctx.fillStyle = "#5d6d84";
      ctx.fillText(`${m} m`, lx + 6, ly);
    }

    // Sector rays
    for (const [deg, color] of [[-halfFov, "#2c3a50"], [-SECTOR_EDGE_DEG, "rgba(0,229,168,0.3)"],
                                [SECTOR_EDGE_DEG, "rgba(0,229,168,0.3)"], [halfFov, "#2c3a50"]]) {
      const [x, y] = this.point(deg, maxR);
      ctx.beginPath();
      ctx.moveTo(this.cx, this.cy);
      ctx.lineTo(x, y);
      ctx.strokeStyle = color;
      ctx.stroke();
    }

    // Sector labels
    ctx.fillStyle = "#8fa1b9";
    ctx.font = "600 10px 'Segoe UI', system-ui, sans-serif";
    ctx.textAlign = "center";
    for (const [deg, text] of [[-24, "LEFT"], [0, "CENTER"], [24, "RIGHT"]]) {
      const [x, y] = this.point(deg, maxR + 12);
      ctx.fillText(text, x, Math.max(8, y));
    }
    ctx.textAlign = "left";

    // Sweep
    if (!this.reducedMotion) {
      const [sx, sy] = this.point(this.sweep, maxR);
      const grad = ctx.createLinearGradient(this.cx, this.cy, sx, sy);
      grad.addColorStop(0, "rgba(0,229,168,0)");
      grad.addColorStop(1, "rgba(0,229,168,0.45)");
      ctx.beginPath();
      ctx.moveTo(this.cx, this.cy);
      ctx.lineTo(sx, sy);
      ctx.strokeStyle = grad;
      ctx.lineWidth = 2;
      ctx.stroke();
      ctx.lineWidth = 1;
    }

    // Blips (farthest first so the nearest are drawn on top)
    const sorted = [...this.detections].sort((a, b) => b.distance_m - a.distance_m);
    for (const d of sorted) {
      const dist = Math.min(maxDist, Math.max(0.2, Number(d.distance_m) || 0));
      const [x, y] = this.point(Number(d.angle_deg) || 0, (dist / maxDist) * maxR);
      const color = THREAT_COLORS[d.threat] || THREAT_COLORS.low;
      const beyond = Number(d.distance_m) > maxDist;

      if (d.track_id === this.priorityId) {
        ctx.beginPath();
        ctx.arc(x, y, 12, 0, Math.PI * 2);
        ctx.strokeStyle = color;
        ctx.lineWidth = 1.5;
        ctx.stroke();
        ctx.lineWidth = 1;
      }
      ctx.beginPath();
      ctx.arc(x, y, d.motion_intent === "APPROACHING" ? 7 : 5, 0, Math.PI * 2);
      ctx.fillStyle = beyond ? "rgba(143,161,185,0.6)" : color;
      ctx.fill();
      ctx.strokeStyle = "#080b12";
      ctx.lineWidth = 1.5;
      ctx.stroke();
      ctx.lineWidth = 1;

      ctx.fillStyle = "#e6edf7";
      ctx.font = "600 10px 'Cascadia Mono', Consolas, monospace";
      ctx.fillText(d.track_id >= 0 ? `#${d.track_id}` : "new", x + 10, y);
    }

    // Observer
    ctx.beginPath();
    ctx.arc(this.cx, this.cy, 4, 0, Math.PI * 2);
    ctx.fillStyle = "#e6edf7";
    ctx.fill();
  }
}
