// Basira-Net Mission Control: wires the connection, controls and views.

import { Connection } from "./connection.js";
import { Radar } from "./radar.js";
import { logEvent, renderConnection, renderOverlay, renderTelemetry } from "./render.js";

const $ = (id) => document.getElementById(id);

const radar = new Radar($("radar"));
let lastAlert = "";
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

  if (t.latest_alert && t.latest_alert !== lastAlert) {
    lastAlert = t.latest_alert;
    logEvent(t.latest_alert, "alert");
  }
  for (const notice of t.notices || []) {
    if (notice.kind === "camera") {
      logEvent(notice.ok ? `Switched to ${notice.source_label}` : notice.error || "Camera switch failed",
        notice.ok ? "system" : "error");
    } else if (notice.kind === "error") {
      logEvent(`Command refused: ${notice.message}`, "error");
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
  };
  if (actions[key]) {
    ev.preventDefault();
    actions[key]();
  }
});
