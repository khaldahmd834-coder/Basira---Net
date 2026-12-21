# Changes

## v0.4.0: demo hardening (branch `demo-hardening`)

Details, verification and the demo checklist are in
[docs/DEMO_HARDENING_v0.4.md](docs/DEMO_HARDENING_v0.4.md).

- **Stable distances**: robust depth normalisation; boxes cut off by the picture edge no longer use their height; a per-track filter rejects spikes; the shown value (0.1 m steps) and spoken levels have hysteresis. One value is used by the overlay, table, radar and voice, and one sticky priority target.
- **On-site distance calibration** in the dashboard (Capture / Save / Reset). The default anchors are unchanged.
- **Speech keeps working**: the cause was pyttsx3 going silent after its first sentence on a worker thread (reproduced). Windows now uses SAPI directly and asynchronously. Event-based alerts (new, escalation, approaching, moved, closer, reminders). Self-healing voice, mute stops the current sentence, Test audio button.
- **Faces**: the exact reason is shown when faces are off; `insightface>=2.0` (a ready-made wheel, no Build Tools needed); enrolment from the dashboard and `face_engine.py --enroll/--status`.
- Snapshot button, Distance chip, a deduplicated event log of spoken alerts.
- 129 tests (was 80).

**Behaviour changes:** the voice now speaks on events and reminders, not every 3.5 s. Distances show 1 decimal. `track_cooldown_s`, `category_cooldown_s` and `ema_alpha` are still accepted but unused.

## v0.3.0 — architecture overhaul (branch `architecture-overhaul`)

Full details, the audit ledger and the demo runbook are in
[docs/ENGINEERING_REPORT.md](docs/ENGINEERING_REPORT.md). Summary:

**Structure**
- Code moved into the `basira/` package (history kept with `git mv`). New
  modules: `pipeline.py` (MissionControl), `commands.py` (input
  validation), `paths.py` (anchored paths, offline mode). `sectors.py`
  became `rules.py` and now also owns threat, priority and wording rules.
- `dashboard.html` replaced by `web/` (HTML + CSS + ES modules, no build step).

**Breaking changes**
- `python camera_stream.py` / `spatial_engine.py` / `audio_guidance.py` are now
  `python -m basira.camera_stream` (etc.). `python app.py` and
  `python face_engine.py --rebuild` are unchanged.
- Models are stored in `models/` (an existing `yolov8n.pt` in the project root
  is still used). The Depth model is cached in `models/hf/`, so it downloads
  once more unless prefetched.
- `import sectors` → `from basira import rules`.
- `supervision` minimum raised to 0.22.

**Fixes and hardening**
- Server answers immediately; camera and models load in the background, with
  live video and a "Loading AI models" banner meanwhile.
- Health telemetry (`camera`, `models`, `detector`, `depth`, `faces`, `speech`,
  `sonar`) shown as chips; `models: degraded` when YOLO is missing.
- Same frame never processed twice (`VideoStream.read_latest` with sequence
  numbers); video feed only sends new pictures.
- Tracker restarted on camera switch (ids no longer carry over).
- Face matching on its own thread (`FaceWorker`); never stalls a frame.
- Face cache rebuilt automatically when photos change (fingerprint).
- Host allow-list + same-origin check on WebSocket and POST routes (blocks
  DNS rebinding); every command validated in `commands.py`.
- Camera switches run in the background per connection; a second switch while
  one runs is refused; network streams time out after 5 s.
- Alert text, spoken alert and scene summary use one priority rule.
- `--offline` flag and `scripts/prefetch_models.py` for exhibition prep.
- 80 automated tests in `tests/` (fakes; no webcam or AI libraries needed).

**Not changed:** the distance calibration (your revert stands; see
report risk R1).

---

## v0.2 — fixes after the first code review (PR #1)

This section lists every change made to fix the problems found in the code
review. Each entry says what was wrong, what was changed, and where.

Testing: the changes were checked with a test script that uses fake cameras
and models (30 checks, all passing), and the dashboard's JavaScript was
syntax-checked. The real models (YOLO, Depth-Anything, InsightFace) and a real
camera were **not** run, so please do one full run with a camera before the
exhibition.

---

## 1. Reliability (could break a live demo)

### 1.1 One bad frame no longer stops the whole pipeline — `app.py`
**Before:** any error while processing a frame (for example a model error)
ended the background thread silently. The dashboard kept showing the last
picture and old data, and nothing updated until the app was restarted.
**Now:** each frame runs inside its own error handler (`_pipeline_loop` calls
`_pipeline_step`). An error is logged, that frame is skipped, and the next
frame is processed. Repeated errors are logged at most once every 5 seconds
so the console is not flooded.

### 1.2 Switching cameras no longer freezes the dashboard — `app.py`
**Before:** opening a camera (several seconds, up to ~30 s for a network URL)
ran on the web server's main loop, so the video and the live data stopped
for everyone until it finished.
**Now:** `/api/camera` and the WebSocket `switch_source` command open the
camera in a worker thread (`asyncio.to_thread`). Video and data keep flowing
while the camera opens.

### 1.3 The app starts with no camera connected — `camera_stream.py`, `app.py`
**Before:** if no camera could be opened, `VideoStream` raised an error during
startup and the server never came up.
**Now:** `VideoStream` has a new option `require_source` (default `True`, the
old behaviour). The app uses `require_source=False`, so it starts anyway.
When no frames arrive for 1 second, the video shows a **NO CAMERA SIGNAL**
card and the status pill shows `NO SIGNAL`. A camera can then be chosen from
the dashboard.

### 1.4 Face recognition dependencies are listed — `requirements-faces.txt` (new)
**Before:** `insightface` and `onnxruntime` were not in any requirements file,
so face recognition was quietly switched off on every fresh install.
**Now:** they are in a separate `requirements-faces.txt`. They are kept apart
from `requirements.txt` because `insightface` needs C++ build tools on
Windows; if it fails to install, the main install still works.

### 1.5 Files are found wherever the app is started from — `face_engine.py`, `spatial_engine.py`
**Before:** `known_faces/`, `data/known_faces_cache.npz` and `yolov8n.pt` were
looked up in the folder the command was run from. Starting the app from
another folder lost the faces and downloaded the model again.
**Now:** they are always looked up in the project folder
(`DEFAULT_KNOWN_DIR`, `DEFAULT_CACHE_PATH`, `DEFAULT_YOLO_PATH`).

### 1.6 The dashboard no longer loads anything from the internet — `dashboard.html`
**Before:** the page loaded Tailwind CSS from `cdn.tailwindcss.com`, which
goes against "offline-first" and fails without internet.
**Now:** the Tailwind script and its class names were removed; the page's
own CSS already styles everything. *Visible effect:* cards and buttons now use
the colours written in the page's own CSS (Tailwind was overriding some of
them), so the look changes slightly.

## 2. Audio

### 2.1 Sounds are no longer played late — `audio_guidance.py`
**Before:** while a sentence was being spoken (2–3 s), sonar pings piled up
and were all played afterwards, describing positions that were no longer true.
**Now:** a new small queue (`_AudioQueue`) keeps only the newest sonar ping,
and every sound has a maximum age (sonar 0.4 s, alerts 2.5 s, scene
description 10 s). Anything older is skipped instead of played.

### 2.2 "Describe Scene" is never lost — `audio_guidance.py`
**Before:** when the queue was full (32 items), new sounds were dropped
silently, including the description the user had just asked for.
**Now:** when the queue is full, the least important waiting sound is
removed to make room for a more important one.

### 2.3 Muting is immediate — `audio_guidance.py`, `app.py`
**Before:** turning audio off stopped new sounds, but everything already
waiting was still played.
**Now:** muting calls the new `AudioGuidanceEngine.clear()`, which empties the
queue.

### 2.4 Old cooldown entries are cleaned up — `audio_guidance.py`
The per-object "recently announced" tables grew with every new object for the
whole run. Entries older than 60 seconds are now removed.

## 3. Correctness

### 3.1 Spoken direction and sector always agree — `sectors.py` (new), `audio_guidance.py`, `spatial_engine.py`, `dashboard.html`
**Before:** sectors used ±12° but the spoken alerts used ±10°, so an object
at 11° was shown as CENTER but announced "from the right".
**Now:** one shared rule in `sectors.py` (`SECTOR_EDGE_DEG = 12`,
`classify_sector`). The engine and the voice alerts use it, and the dashboard
uses the same value (`SECTOR_EDGE_DEG` constant in the page script).

### 3.2 The alert text and the voice talk about the same object — `app.py`, `audio_guidance.py`
**Before:** the dashboard alert described the *nearest* object, while the
voice described the *most dangerous* one (nearest or fastest approaching),
so they could disagree.
**Now:** both use the new `pick_priority_detection()`.

### 3.3 Objects without a tracker ID no longer share history — `spatial_engine.py`
**Before:** before the tracker assigned IDs, boxes were numbered 0, 1, 2… on
every frame, so different objects shared the same distance smoothing and
speed history. This could produce false "approaching" readings.
**Now:** such boxes get negative placeholder IDs (`-1`, `-2`, …) and no
smoothing, speed or face history is kept for them.

### 3.4 Per-object memory is cleaned up — `spatial_engine.py`
Smoothing, speed and face-cache data are now removed for objects not seen
for 5 seconds (`_prune_stale_tracks`, `TRACK_RETENTION_S`).

### 3.5 Face recognition picks the right face and costs less — `face_engine.py`, `spatial_engine.py`
- It now matches the **largest** face in the person's box (`_largest_face`)
  instead of the first one found, which could be someone behind them. The
  same applies when building the cache from photos.
- At most **one** new face lookup runs per frame, so several people walking
  in together no longer make the video stutter. Others are checked on the
  following frames.
- The cache file is now closed after loading.

### 3.6 Calibration comment matches the code — `spatial_engine.py`
The comment above `CALIBRATION_ANCHOR_NEAR/FAR` described different numbers
from the actual settings. It now explains what the settings really do
(above 1 m: estimate minus 0.5 m).

### 3.7 Arabic names on the video overlay — `spatial_engine.py`
OpenCV can only draw Latin letters, so Arabic names showed as `???`. The
overlay now shows `person (known)` for those; the dashboard (HTML) still
shows the full name.

## 4. Security (the server only listens on this computer)

### 4.1 Other websites can no longer control the app — `app.py`
**Before:** any website open in the same browser could connect to
`ws://127.0.0.1:8000/ws`, read the live data (including recognized names) and
switch the camera to any file or URL.
**Now:** browser connections are accepted only from the dashboard's own
address (`_origin_allowed`); others are closed with code 1008.

### 4.2 Alert log cannot inject HTML — `dashboard.html`
The alert history was inserted with `innerHTML`, and alerts contain names
from `roles.json`. It is now built with `textContent`.

### 4.3 A bad WebSocket message no longer disables the buttons — `app.py`
**Before:** one malformed message ended the command receiver silently; the
data kept updating but every later button press was ignored.
**Now:** bad messages are logged and skipped, and the receiver keeps running.

## 5. Cleanup

- **README.md** — finished the cut-off code block and added install, first-run
  (download models once), run, audio and security sections.
- **audio_guidance.py** — removed unused Arabic code (`ARABIC_LABELS`,
  `_format_arabic_distance`, `_format_arabic_direction`) and the misleading
  alias `format_arabic_alert` (it returned English). `app.py` now calls
  `format_english_alert` directly. Docstrings no longer say "Arabic TTS".
- **dashboard.html** — the radar dots and the legend now use one colour rule
  (`blipColor`); before, the legend ignored the "close ahead" case. Inline
  styles on the alert boxes moved into CSS (`.alert-box.scene`).
- **audio_guidance.py** — an error while playing a sound is now caught and
  logged instead of stopping the audio thread.

## Files

| File | Status |
|------|--------|
| `app.py` | changed |
| `audio_guidance.py` | changed |
| `camera_stream.py` | changed |
| `dashboard.html` | changed |
| `face_engine.py` | changed |
| `spatial_engine.py` | changed |
| `README.md` | changed |
| `sectors.py` | new |
| `requirements-faces.txt` | new |
| `CHANGES.md` | new (this file) |
