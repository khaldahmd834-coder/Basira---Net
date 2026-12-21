// DOM rendering. Every piece of server text goes through textContent or
// createElement, never innerHTML, so names from roles.json or stream URLs
// can never inject markup into the page.

const $ = (id) => document.getElementById(id);

const HEALTH_ORDER = ["camera", "models", "detector", "depth", "faces", "speech", "sonar"];
const HEALTH_LABEL = {
  camera: "Camera", models: "Models", detector: "Detector", depth: "Depth",
  faces: "Faces", speech: "Speech", sonar: "Sonar",
};
const HEALTH_LEVEL = {
  live: "ok", ready: "ok",
  starting: "pending", loading: "pending", switching: "pending",
  fallback: "warn", unavailable: "warn", degraded: "warn",
  empty: "off", disabled: "off", off: "off",
  no_signal: "bad", failed: "bad",
};
const HEALTH_HINT = {
  "models:degraded": "Some models are missing: run scripts/prefetch_models.py",
  "depth:fallback": "Depth model missing: distances use a geometric guess",
  "detector:unavailable": "YOLO not loaded: no objects will be detected",
  "faces:disabled": "Face recognition not installed or turned off",
  "faces:empty": "No reference photos in known_faces/",
  "speech:unavailable": "No text-to-speech voice: sonar only",
  "sonar:unavailable": "Sonar pings play on Windows only",
  "camera:no_signal": "No frames from the camera",
};

const chipEls = new Map();

export function renderHealth(health = {}) {
  const list = $("healthChips");
  for (const key of HEALTH_ORDER) {
    const value = health[key];
    if (value === undefined) continue;
    let li = chipEls.get(key);
    if (!li) {
      li = document.createElement("li");
      li.className = "chip";
      const dot = document.createElement("span");
      dot.className = "dot";
      dot.setAttribute("aria-hidden", "true");
      const name = document.createElement("span");
      name.textContent = HEALTH_LABEL[key];
      const state = document.createElement("strong");
      li.append(dot, name, state);
      list.append(li);
      chipEls.set(key, li);
    }
    const level = HEALTH_LEVEL[value] || "off";
    li.dataset.level = level;
    li.lastChild.textContent = String(value).replace(/_/g, " ");
    li.title = HEALTH_HINT[`${key}:${value}`] || `${HEALTH_LABEL[key]}: ${value}`;
  }
}

export function renderConnection(state) {
  const pill = $("connPill");
  const text = { open: "Live", connecting: "Connecting", closed: "Disconnected" }[state] || state;
  pill.dataset.level = { open: "ok", connecting: "pending", closed: "bad" }[state] || "off";
  $("connText").textContent = text;
}

export function renderOverlay(title, detail) {
  const overlay = $("feedOverlay");
  overlay.hidden = !title;
  $("overlayTitle").textContent = title || "";
  $("overlayDetail").textContent = detail || "";
}

function pathLevel(status) {
  if (status === "PATH CLEAR") return "clear";
  if (status === "OBSTACLE AHEAD") return "danger";
  if (["STARTING", "LOADING", "NO SIGNAL", "NO GUIDANCE"].includes(status)) return "idle";
  return "warn";
}

const fmt = (value, digits, unit = "") =>
  Number.isFinite(Number(value)) ? `${Number(value).toFixed(digits)}${unit}` : "–";

function subject(d) {
  if (d.person_name && d.person_name !== "Unknown") {
    return `${d.person_role ? `${d.person_role} ` : ""}${d.person_name}`;
  }
  return d.label;
}

function renderTargets(detections, priorityId) {
  const rows = [...detections]
    .sort((a, b) => a.distance_m - b.distance_m)
    .map((d) => {
      const tr = document.createElement("tr");
      tr.dataset.threat = d.threat || "low";
      if (d.track_id === priorityId) tr.classList.add("priority");
      const motion = d.motion_intent || "STEADY";
      const cells = [
        [d.track_id >= 0 ? `#${d.track_id}` : "new", "id"],
        [subject(d), ""],
        [d.sector || "", ""],
        [fmt(d.distance_m, 2, " m"), "num"],
        [motion.toLowerCase(),
          motion === "APPROACHING" ? "motion-approaching" : motion === "MOVING AWAY" ? "motion-away" : ""],
      ];
      for (const [text, cls] of cells) {
        const td = document.createElement("td");
        td.textContent = text;
        if (cls) td.className = cls;
        tr.append(td);
      }
      return tr;
    });
  $("targetRows").replaceChildren(...rows);
  $("targetsEmpty").hidden = rows.length > 0;
  $("trackCount").textContent = String(rows.length);
}

export function renderTelemetry(t) {
  const health = t.health || {};
  renderHealth(health);

  const status = t.path_status || "STARTING";
  const badge = $("pathStatus");
  badge.textContent = status;
  badge.dataset.level = pathLevel(status);

  const alertEl = $("alertText");
  if (alertEl.textContent !== (t.latest_alert || "")) alertEl.textContent = t.latest_alert || "";
  $("sceneText").textContent = t.scene_summary || "";

  const sectors = t.sectors || {};
  $("secLeft").textContent = String(sectors.left ?? 0);
  $("secCenter").textContent = String(sectors.center ?? 0);
  $("secRight").textContent = String(sectors.right ?? 0);

  const m = t.metrics || {};
  $("mInf").textContent = fmt(m.inference_ms, 1, " ms");
  $("mFps").textContent = fmt(m.proc_fps, 1, " fps");
  $("mCam").textContent = fmt(m.camera_fps, 1, " fps");
  $("mTracks").textContent = String(m.active_tracks ?? 0);

  $("sourceBadge").textContent = t.source_label || "No camera";
  for (const btn of document.querySelectorAll("[data-source]")) {
    btn.setAttribute("aria-pressed", String(String(t.active_source) === btn.dataset.source));
  }
  for (const btn of document.querySelectorAll("[data-mode]")) {
    btn.setAttribute("aria-pressed", String(btn.dataset.mode === t.view_mode));
  }
  const audioBtn = $("btnAudio");
  audioBtn.setAttribute("aria-pressed", String(!!t.audio_enabled));
  audioBtn.firstChild.textContent = t.audio_enabled ? "Audio on " : "Audio off ";

  renderTargets(t.detections || [], t.priority_track_id);
  if (t.version) $("versionText").textContent = `Basira-Net v${t.version}`;
}

const MAX_LOG = 8;

export function logEvent(text, kind = "info") {
  const li = document.createElement("li");
  li.dataset.kind = kind;
  const time = document.createElement("time");
  time.textContent = new Date().toLocaleTimeString([], { hour12: false });
  const span = document.createElement("span");
  span.textContent = text;
  li.append(time, span);
  const log = $("eventLog");
  log.prepend(li);
  while (log.children.length > MAX_LOG) log.lastChild.remove();
}
