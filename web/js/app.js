// Basira-Net Mission Control: wires the connection, controls and views.

import { Connection } from "./connection.js";
import { Radar } from "./radar.js";
import { logEvent, renderConnection, renderOverlay, renderTelemetry } from "./render.js";

const $ = (id) => document.getElementById(id);

const radar = new Radar($("radar"));
let lastSpokenCount = null;
let lastPriority = null;
let lastHealth = {};
let wasDisconnected = false;

const feed = $("feed");
function reloadFeed() {
  feed.src = `/video_feed?r=${Date.now()}`;
}
feed.addEventListener("error", () => setTimeout(reloadFeed, 2000));

const HEALTH_EVENTS = {
  "models:ready": ["AI models loaded; guidance active", "system"],
  "models:degraded": ["Models loaded with parts missing; guidance is limited", "error"],
  "models:failed": ["AI models failed to load (see server console)", "error"],
  "camera:live": ["Camera signal live", "system"],
  "camera:no_signal": ["Camera signal lost", "error"],
  "speech:unavailable": ["No speech voice available; sonar only", "error"],
  "speech:recovering": ["Voice got stuck; restarting it", "error"],
  "faces:ready": ["Face recognition ready", "system"],
  "distance:calibrated": ["Distance calibration applied", "system"],
};

function noteHealthChanges(health) {
  for (const [key, value] of Object.entries(health)) {
    if (lastHealth[key] !== undefined && lastHealth[key] !== value) {
      const event = HEALTH_EVENTS[`${key}:${value}`];
      if (event) logEvent(...event);
    }
  }
  lastHealth = { ...health };
}

function onMessage(t) {
  renderTelemetry(t);
  radar.update(t.detections, t.priority_track_id);
  noteHealthChanges(t.health || {});

  // Log what was actually SPOKEN (not every frame's wording), so the log
  // shows real events; when speech is off, log only a change of target.
  const audio = (t.diagnostics || {}).audio || {};
  if (audio.spoken_count !== undefined) {
    if (lastSpokenCount !== null && audio.spoken_count > lastSpokenCount && audio.last_spoken) {
      logEvent(`🔊 ${audio.last_spoken}`, "alert");
    }
    lastSpokenCount = audio.spoken_count;
  }
  const speaking = ["ready", "speaking"].includes((t.health || {}).speech) && t.audio_enabled;
  if (!speaking && t.priority_track_id !== lastPriority && t.priority_track_id !== null && t.latest_alert) {
    logEvent(t.latest_alert, "alert");
  }
  lastPriority = t.priority_track_id;

  for (const notice of t.notices || []) {
    if (notice.kind === "camera") {
      logEvent(notice.ok ? `Switched to ${notice.source_label}` : notice.error || "Camera switch failed",
        notice.ok ? "system" : "error");
    } else if (notice.kind === "error") {
      logEvent(`Command refused: ${notice.message}`, "error");
    } else if (["audio", "faces", "calibration"].includes(notice.kind)) {
      logEvent(notice.message || `${notice.kind} done`, notice.ok ? "system" : "error");
      if (notice.kind === "faces") $("btnEnroll").textContent = "Enrol person";
    }
  }
}

function onState(state) {
  renderConnection(state);
  if (state === "closed") {
    wasDisconnected = true;
    renderOverlay("DISCONNECTED", "Reconnecting to the Basira-Net server…");
  } else if (state === "open") {
    renderOverlay("", "");
    if (wasDisconnected) {
      // The server may have restarted: re-open the video stream too.
      reloadFeed();
      logEvent("Reconnected to server", "system");
    }
    wasDisconnected = false;
  }
}

const conn = new Connection("/ws", { onMessage, onState });

function send(payload) {
  if (!conn.send(payload)) logEvent("Not connected; command not sent", "error");
}

function setMode(mode) {
  send({ action: "set_view_mode", mode });
}

function switchSource(source) {
  const value = String(source).trim();
  if (!value) return;
  logEvent(`Switching camera to ${value}…`, "system");
  send({ action: "switch_source", source: value });
}

function toggleAudio() {
  const on = $("btnAudio").getAttribute("aria-pressed") === "true";
  send({ action: "toggle_audio", enabled: !on });
}

function testAudio() {
  send({ action: "test_audio" });
}

function snapshot() {
  const a = document.createElement("a");
  a.href = "/api/snapshot";
  a.download = "";
  a.click();
}

$("enrollForm").addEventListener("submit", (ev) => {
  ev.preventDefault();
  const name = $("enrollName").value.trim();
  if (!name) {
    logEvent("Type the person's name first", "error");
    $("enrollName").focus();
    return;
  }
  $("btnEnroll").textContent = "Enrolling…";
  send({ action: "enroll_face", name });
});
$("calibForm").addEventListener("submit", (ev) => {
  ev.preventDefault();
  send({ action: "calibrate_capture", distance_m: $("calibDistance").value });
});
$("btnCalibSave").addEventListener("click", () => send({ action: "calibrate_save" }));
$("btnCalibReset").addEventListener("click", () => send({ action: "calibrate_reset" }));
$("btnTestAudio").addEventListener("click", testAudio);

function describeScene() {
  send({ action: "describe_scene" });
  logEvent("Scene description requested", "system");
}

for (const btn of document.querySelectorAll("[data-mode]")) {
  btn.addEventListener("click", () => setMode(btn.dataset.mode));
}
for (const btn of document.querySelectorAll("[data-source]")) {
  btn.addEventListener("click", () => switchSource(btn.dataset.source));
}
$("sourceForm").addEventListener("submit", (ev) => {
  ev.preventDefault();
  switchSource($("customSource").value);
});
$("btnAudio").addEventListener("click", toggleAudio);
$("btnDescribe").addEventListener("click", describeScene);

document.addEventListener("keydown", (ev) => {
  if (ev.ctrlKey || ev.metaKey || ev.altKey) return;
  const tag = (ev.target && ev.target.tagName) || "";
  if (tag === "INPUT" || tag === "TEXTAREA") return;
  const key = ev.key.toLowerCase();
  const actions = {
    1: () => setMode("camera"),
    2: () => setMode("depth"),
    3: () => setMode("split"),
    d: describeScene,
    m: toggleAudio,
    t: testAudio,
    s: snapshot,
  };
  if (actions[key]) {
    ev.preventDefault();
    actions[key]();
  }
});
