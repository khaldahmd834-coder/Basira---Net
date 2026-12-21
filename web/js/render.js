// DOM rendering. Every piece of server text goes through textContent or
// createElement, never innerHTML, so names from roles.json or stream URLs
// can never inject markup into the page.

const $ = (id) => document.getElementById(id);

const HEALTH_ORDER = ["camera", "models", "detector", "depth", "distance", "faces", "speech", "sonar"];
const HEALTH_LABEL = {
  camera: "Camera", models: "Models", detector: "Detector", depth: "Depth",
  distance: "Distance", faces: "Faces", speech: "Speech", sonar: "Sonar",
};
const HEALTH_LEVEL = {
  live: "ok", ready: "ok", speaking: "ok", calibrated: "ok",
  starting: "pending", loading: "pending", switching: "pending", recovering: "pending",
  fallback: "warn", unavailable: "warn", degraded: "warn", default: "warn",
  empty: "off", disabled: "off", off: "off",
  no_signal: "bad", failed: "bad",
};
const HEALTH_HINT = {
  "models:degraded": "Some models are missing: run scripts/prefetch_models.py",
  "depth:fallback": "Depth model missing: distances use a geometric guess",
  "detector:unavailable": "YOLO not loaded: no objects will be detected",
  "faces:disabled": "Face recognition not installed or turned off",
  "faces:empty": "No reference photos yet: enrol people in the Setup panel",
  "distance:default": "Default calibration: calibrate in the Setup panel for accurate metres",
  "speech:recovering": "The voice got stuck and is being restarted",
  "speech:unavailable": "No text-to-speech voice: sonar only",
  "sonar:unavailable": "Sonar pings play on Windows only",
  "camera:no_signal": "No frames from the camera",
};

const chipEls = new Map();

export function renderHealth(health = {}, reasons = {}) {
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
    li.title = reasons[key] || HEALTH_HINT[`${key}:${value}`] || `${HEALTH_LABEL[key]}: ${value}`;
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
        [fmt(d.distance_m, 1, " m"), "num"],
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
  const diag = t.diagnostics || {};
  renderHealth(health, diag.reasons || {});
  renderSetup(health, diag);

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

function setStatus(el, text, level) {
  if (el.textContent !== text) el.textContent = text;
  el.dataset.level = level || "";
}

function renderSetup(health, diag) {
  // Audio
  const audio = diag.audio || {};
  const speech = health.speech || "unknown";
  let audioText = `Speech ${speech}`;
  if (audio.voice) audioText += ` · ${audio.voice}`;
  if (audio.spoken_count !== undefined) audioText += ` · ${audio.spoken_count} spoken`;
  if (audio.recoveries) audioText += ` · ${audio.recoveries} voice restart(s)`;
  if (audio.last_error && speech !== "ready" && speech !== "speaking") audioText += ` · ${audio.last_error}`;
  setStatus($("audioInfo"), audioText,
    { ready: "ok", speaking: "ok", recovering: "warn", unavailable: "bad", loading: "" }[speech] || "warn");

  // Faces
  const faces = health.faces || "loading";
  const people = diag.people || [];
  const reason = (diag.reasons || {}).faces || "";
  let faceText;
  if (faces === "ready") faceText = `Ready · ${people.length} known: ${people.join(", ")}`;
  else if (faces === "empty") faceText = `Ready to enrol · ${reason || "no people yet"}`;
  else if (faces === "loading") faceText = "Loading…";
  else faceText = `Disabled · ${reason || "face recognition is off"}`;
  setStatus($("faceInfo"), faceText, { ready: "ok", empty: "warn", disabled: "bad" }[faces] || "");
  $("btnEnroll").disabled = !(faces === "ready" || faces === "empty");

  // Calibration
  const cal = diag.calibration;
  if (cal) {
    let calText = cal.source === "measured"
      ? `Calibrated ${cal.created || ""} · ${cal.points.length} point(s)` +
        (cal.max_error_m !== null && cal.max_error_m !== undefined ? ` · fit error ≤ ${Number(cal.max_error_m).toFixed(2)} m` : "")
      : "Default calibration (not measured on this camera)";
    if (cal.pending && cal.pending.length) {
      calText += ` · captured: ${cal.pending.map((p) => `${p.real_m} m`).join(", ")} (press Save)`;
    }
    setStatus($("calibInfo"), calText, cal.source === "measured" ? "ok" : "warn");
    const t = cal.target;
    const hint = t
      ? `Target: ${t.label} #${t.track_id} · shows ${fmt(t.shown_m, 1, " m")} · raw ${fmt(t.raw_m, 2)}` +
        (t.clipped ? " · cut off by the picture edge" : "")
      : "No steady target yet: stand still in view for 2 s.";
    if ($("calibTarget").textContent !== hint) $("calibTarget").textContent = hint;
  }
}

const MAX_LOG = 10;

// Repeated identical events are collapsed into one line with a counter.
export function logEvent(text, kind = "info") {
  const log = $("eventLog");
  const first = log.firstElementChild;
  const now = new Date().toLocaleTimeString([], { hour12: false });
  if (first && first.dataset.text === text && first.dataset.kind === kind) {
    const n = Number(first.dataset.count || "1") + 1;
    first.dataset.count = String(n);
    first.querySelector("time").textContent = now;
    first.querySelector(".count").textContent = `×${n}`;
    return;
  }
  const li = document.createElement("li");
  li.dataset.kind = kind;
  li.dataset.text = text;
  li.dataset.count = "1";
  const time = document.createElement("time");
  time.textContent = now;
  const span = document.createElement("span");
  span.textContent = text;
  const count = document.createElement("span");
  count.className = "count";
  li.append(time, span, count);
  log.prepend(li);
  while (log.children.length > MAX_LOG) log.lastChild.remove();
}
