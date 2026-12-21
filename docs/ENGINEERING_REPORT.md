# Basira-Net v0.3.0: Engineering Report

> **Update (v0.4.0):** risks R1 (distance) and R3 (pyttsx3) are addressed in
> [DEMO_HARDENING_v0.4.md](DEMO_HARDENING_v0.4.md).

Branch `architecture-overhaul`, based on `main` after PR #1 (v0.2).
Everything below was checked against the code itself, not against earlier claims.

---

## 1. Executive engineering report

### Where v0.2 stood
PR #1 fixed most of the first review's findings, and I confirmed each one in
the code. Several fixes were **partial**, though, and the audit found
**17 new issues** (ledger, section 3). The most serious ones came from three
root causes:

1. **No owner for startup or state.** Camera, models and audio were built in
   the server's startup hook and shared through module globals. Startup
   therefore blocked: on a first run the server did not answer while models
   downloaded. Nothing recorded what had failed, so a missing YOLO or depth
   model left the dashboard looking "fine" while guidance was silently empty.
2. **The same rules lived in several places.** Sector edges, threat colours and
   "most urgent object" rules were written separately in the engine, the audio
   module and the dashboard JavaScript. The scene summary picked its target
   with a different formula than the spoken alert.
3. **The security check trusted the Host header.** Comparing Origin with
   Host is defeated by DNS rebinding, because the attacker controls both. The
   POST routes had no check at all.

### Architectural decisions
| Decision | Why |
|---|---|
| `basira/` package, with thin `app.py` and `face_engine.py` at the root | Clear module boundaries and keeps the two documented commands working. History is kept via `git mv`. |
| `MissionControl` (pipeline.py) owns lifecycle, frame loop and health | One place decides what is running. Startup is non-blocking (server → camera → models) and every part reports `ready / degraded / failed`. |
| `rules.py` as the single source of truth | Sector, threat, priority and wording are computed once on the server and sent with each detection. The UI only draws `sector` and `threat`. |
| `commands.py` validates all input | WebSocket and HTTP share one validator. Bad input returns a readable notice instead of reaching OpenCV. |
| Host allow-list plus same-origin check | Blocks cross-site requests and DNS rebinding on the WebSocket and every POST route. |
| `FaceWorker` thread | Face matching (around 100 ms or more on CPU, not measured here) can no longer stall the video. |
| Frame sequence numbers (`read_latest`) | No frame is analysed twice, and the MJPEG stream sends only new pictures. |
| `models/` folder + `--offline` + `prefetch_models.py` | The whole project folder can be copied to the booth laptop and run with no network. |
| Factories injected into `MissionControl` | The server, pipeline and security can be tested with fakes. That's how 80 tests run without a webcam or PyTorch. |

### Why this UI stack
I chose **plain HTML + CSS + native ES modules, with no framework and no build step.**
- **The booth may have no internet.** The original page broke offline
  because of a CDN, and any npm/bundler step adds a toolchain that must work
  on the demo laptop. Here the browser loads five local files straight from
  the Python server. There is nothing to build, and Node isn't needed at
  demo time.
- **The UI is small.** One screen, about 800 lines of JS and CSS across four
  modules (`connection`, `radar`, `render`, `app`). A framework would add
  more weight than it saves.
- **Trade-off:** no component framework and no type checking. This is
  mitigated by the module split, by rendering everything through
  `textContent` (enforced by a test), and by a test that fails if any file in
  `web/` references an external URL.

The redesign has a clear hierarchy (video → guidance → radar → objects → log),
health chips, explicit loading, no-signal, disconnected and degraded states, a
DPR-aware responsive radar, keyboard shortcuts (1/2/3/D/M), focus rings, an
`aria-live` alert, a skip link, reduced-motion support, and a layout that
stacks below 1100 px.

### Remaining risks
- **R1. Distance accuracy (open).** On the exhibition camera, a person at 1 m reads about 1.8 m and at 2 m about 3.0 m. The re-fit was reverted by the owner, so the calibration is unchanged. The root causes found in the code are:
  - (a) the depth map is min-max normalised per frame, so the nearest object always reads about 1.0 and the depth term is almost constant;
  - (b) the person-height estimate assumes the whole 1.70 m body is in view, but at 1–2 m it is not;
  - (c) the camera's 70° field of view is assumed, not measured.

  Recommended next step: a small calibration capture (stand at marked distances, record raw values), and ignore box height when a person box touches the top or bottom of the frame.
- **R2. Hardware and model paths are untested here** (section 4.3).
- **R3. pyttsx3 `runAndWait()` on a worker thread** can stall on some versions and voices. If speech stops after the first sentence, that is the suspect.
- **R4. Tracker reset relies on Ultralytics' behaviour** with `persist=False`, which re-creates the tracker. Check it by switching cameras and watching the IDs restart.
- **R5. Performance is not measured.** No FPS or latency figures are claimed. The values on the dashboard are measured live.
- **R6. Privacy.** `known_faces/` holds photos of real people. It is git-ignored; get consent before adding anyone.
- **R7. One shared state.** Several open dashboards control the same camera, which is intended for a single booth.

---

## 2. Repository structure

```
Basira---Net/
├── app.py                     Entry point: `python app.py [--offline] [--camera N] [--host/--port]`; also `uvicorn app:app`
├── face_engine.py             Entry point: `python face_engine.py --rebuild` (face cache)
├── basira/                    Application package
│   ├── __init__.py            Version (0.3.0)
│   ├── paths.py               Project-anchored paths (web/, models/, data/, known_faces/) and offline mode
│   ├── rules.py               Single source of truth: sectors, threat, hazards, priority, spoken wording
│   ├── commands.py            Validation of every dashboard command (sources, view modes, audio)
│   ├── camera_stream.py       Threaded capture, hot-swap with fallback, frame sequence numbers, stream timeouts
│   ├── spatial_engine.py      YOLO tracking, depth, distance/velocity, tracker reset, scene summary, overlay
│   ├── face_engine.py         Optional InsightFace registry, auto-rebuilding cache, background FaceWorker
│   ├── audio_guidance.py      Stereo sonar + English TTS with a stale-proof priority queue
│   ├── pipeline.py            MissionControl: non-blocking startup, frame loop, health, telemetry, status cards
│   └── server.py              FastAPI app: dashboard, MJPEG feed, WebSocket, REST, Host/Origin security, CLI
├── web/                       Dashboard (served at /, assets at /static; no build, no CDN)
│   ├── index.html             Page structure and accessible controls
│   ├── css/app.css            Design system: tokens, layout, states, responsive and reduced motion
│   └── js/
│       ├── app.js             Wiring: commands, keyboard shortcuts, event log, feed reconnect
│       ├── connection.js      WebSocket with backoff reconnect
│       ├── radar.js           DPR-aware polar radar, threat colours from the server
│       └── render.js          Safe DOM rendering (textContent only): telemetry, health chips, table
├── scripts/
│   └── prefetch_models.py     Download all models into models/ once; `--check` for offline readiness
├── tests/                     80 pytest tests; fakes for camera/models (no webcam or torch needed)
│   ├── conftest.py            FakeStream / FakeEngine / FakeAudio and helpers
│   ├── test_rules.py          Sector edges, spoken direction == sector, threat, priority
│   ├── test_audio.py          Queue priority, staleness, sonar replacement, pruning
│   ├── test_spatial.py        Tracker ids, pruning, reset, non-blocking faces, scene/alert agreement
│   ├── test_commands.py       Command and source validation
│   ├── test_server.py         Startup states, health, security, WebSocket behaviour, switching, assets
│   └── test_offline_and_io.py Camera without device, frame sequencing, face fingerprint, no external URLs
├── docs/ENGINEERING_REPORT.md This report
├── requirements.txt           Runtime dependencies
├── requirements-faces.txt     Optional face recognition (insightface, onnxruntime)
├── requirements-dev.txt       Test dependencies (light: no torch)
├── pytest.ini                 Test configuration
├── README.md                  Setup and usage
├── CHANGES.md                 Change history (v0.2 and v0.3)
└── .gitignore                 Excludes models/, data/, known_faces/, *.pt, *.npz, caches
```
Local only, never committed: `models/` (weights and caches), `data/` (face cache),
`known_faces/` (photos), `.venv/`, `__pycache__/`.

---

## 3. Audit and fix ledger

**Status meanings:** *Fixed* = verified in the code and covered by a test or
a smoke run. *Partial* = fixed in part. *Open* = not fixed.

### 3.1 Findings from the first review (state after PR #1 → after v0.3)

| # | Finding | After PR #1 (verified) | v0.3 |
|---|---|---|---|
| F1 | One frame error stops the pipeline | Fixed | Kept; test `test_pipeline_survives_frame_errors` |
| F2 | Camera switch blocks the event loop | **Partial**: off-loop, but the WebSocket receiver awaited it, so mute/view commands waited | Fixed: background task per connection, concurrent switch refused |
| F3 | Server dies without a camera | **Partial**: no-camera OK, but model loading still blocked startup | Fixed: server answers at once, camera then models load in the background |
| F4 | Face dependencies missing | Fixed (`requirements-faces.txt`) | Kept |
| F5 | Paths depend on the working directory | **Partial**: HF/InsightFace caches still in the user's home | Fixed: everything under the project's `models/` (legacy root `yolov8n.pt` still honoured) |
| F6 | Not offline-ready (CDN) | **Partial**: CDN removed, but no offline mode and models re-checked online | Fixed: `--offline`, `prefetch_models.py --check`, test for external URLs |
| F7 | Stale audio queue | Fixed | Kept; tests |
| F8 | Sector/direction mismatch | **Partial**: dashboard re-derived sectors/colours; scene summary used another priority formula | Fixed: `rules.py` only; server sends `sector`/`threat`; test checks 701 angles |
| F9 | Tracker ID mixing | **Partial**: placeholders fixed; tracker not reset on camera switch | Fixed: `reset_tracking()` → `persist=False` once (R4) |
| F10 | Unbounded per-track memory | Fixed | Kept; tests |
| F11 | Calibration comment drift | Fixed (comment) | Accuracy itself **Open** (R1) |
| F12 | Face matching stalls the video | **Partial**: throttled to 1 per frame, still synchronous | Fixed: `FaceWorker` thread; test shows a 0.5 s match does not delay a frame |
| F13 | WebSocket origin | **Partial**: bypassable via DNS rebinding; POST routes unchecked | Fixed: Host allow-list + same-origin on WS and POST; tests |
| F14 | XSS in alert log | Fixed | Whole UI uses textContent; test forbids raw HTML APIs |
| F15 | Bad WS message kills receiver | Fixed | Validation in `commands.py`, refusal returned as a notice |

### 3.2 New issues found in this audit

| # | Issue | Status |
|---|---|---|
| N1 | DNS rebinding bypasses the origin check | Fixed (F13) |
| N2 | Server unreachable while models load (minutes on first run) | Fixed (F3) |
| N3 | Missing YOLO/depth/voice not shown anywhere ("looks fine") | Fixed: health chips; `models: degraded` |
| N4 | Same camera frame processed repeatedly | Fixed: `read_latest` sequence numbers |
| N5 | MJPEG resent unchanged pictures about 33×/s | Fixed: send on change only |
| N6 | Alert and scene summary could name different objects | Fixed (F8) |
| N7 | Tracker IDs carried over after a camera switch | Fixed (F9) |
| N8 | Slow switch delayed other commands on the same connection | Fixed (F2) |
| N9 | Two simultaneous switches could interleave | Fixed: refused with a message |
| N10 | Network stream open/read could block indefinitely | Fixed: 5 s FFMPEG timeouts (honoured only by OpenCV builds that support them) |
| N11 | Face cache never noticed new photos | Fixed: metadata fingerprint triggers rebuild |
| N12 | `face_engine.py --rebuild` built the cache twice on first run | Fixed: `autoload=False` |
| N13 | `supervision` 0.21 legacy BoxAnnotator draws its own labels | Mitigated: minimum raised to 0.22. *Behaviour of 0.21 not verified here.* |
| N14 | Video never recovered after a server restart | Fixed: feed reloads on reconnect or error |
| N15 | Radar blurry and stretched (fixed canvas size) | Fixed: DPR-aware, resizes with layout |
| N16 | No automated tests | Fixed: 80 tests |
| N17 | Ctrl+C could hang while a browser holds the video stream | Mitigated: `timeout_graceful_shutdown=3`. *Not verified (see 4.3)* |
| N18 | During a camera switch the feed said "NO CAMERA SIGNAL – pick a camera" | Fixed: "SWITCHING CAMERA" card |
| N19 | Distance overestimated on the real camera | **Open** (R1) |

### 3.3 Regressions
No functional regressions were found in PR #1. One intentional visual change
from PR #1 (removing Tailwind) is superseded by the new UI.

---

## 4. Demo and verification runbook (Windows, PowerShell or cmd)

### 4.1 One-time setup (with internet)
```
cd D:\Khalid\Basira---Net
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install -r requirements-faces.txt      # optional; needs C++ Build Tools
pip install -r requirements-dev.txt
python -m pytest                           # expect: 80 passed
python scripts/prefetch_models.py          # downloads into models\
python scripts/prefetch_models.py --check  # expect all [ok], exit code 0
python face_engine.py --rebuild            # only if known_faces\ has photos
```
Then copy the whole `Basira---Net` folder, including `models\` and the
`.venv` if the booth laptop is the same machine, to the demo laptop.

### 4.2 At the booth
```
.venv\Scripts\activate
python app.py --offline
```
Open http://127.0.0.1:8000.

**No-camera start check** (do this first, so you know the fallback works):
```
python app.py --offline --camera no_camera
```
Expect: the page opens at once, the feed shows **NO CAMERA SIGNAL**, the Camera
chip is red, and the other chips show the model state. Press Ctrl+C to stop.

**Health from a terminal:** `curl http://127.0.0.1:8000/api/health`

### 4.3 Live camera checklist (these were NOT tested by me)
1. Video appears within a few seconds, with the "Loading AI models" banner.
2. The chips become Models/Detector/Depth **ready**. Faces is ready if photos are set up; Speech and Sonar ready.
3. Walk towards the camera: the alert text, the voice and the radar dot all name the same object and side.
4. Measure the distance at 1, 2 and 3 m with a tape and note the readings (R1).
5. Switch cameras (Laptop / Phone buttons). Expect "SWITCHING CAMERA", then live video with **new** track IDs (R4).
6. Press M (mute): silence at once. Press D: the scene is spoken.
7. Unplug the camera: NO CAMERA SIGNAL within about 1 s. Plug it in and press its button.
8. Stop the server with Ctrl+C while the page is open: it should exit within about 3 s (N17).
9. Restart the server: the open page reconnects and the video returns by itself.

### 4.4 What was verified and how
| Check | Result |
|---|---|
| `python -m pytest` (scratch venv: OpenCV, FastAPI, numpy; no torch/ultralytics/transformers) | 80 passed |
| `pyflakes` on basira/, scripts/, tests/, root scripts | clean |
| `node --check` on all web/js modules | clean |
| Real `python app.py --offline --camera no_such_device.mp4` (no AI libraries installed) | Answered in 2.5 s; health showed camera `no_signal`, detector `unavailable`, depth `fallback`, speech `unavailable`; unknown Host → 400; video feed served JPEG parts |
| Dashboard in Chrome against the real server and pipeline, with synthetic frames and detections | Camera and Split views rendered; chips, guidance, radar, table and log populated; no console errors |

**Not verified here:** a real webcam, YOLO, Depth-Anything, InsightFace,
pyttsx3 speech, audible sonar, GPU, real FPS or latency, graceful Ctrl+C
shutdown (the smoke test stopped the process with a hard terminate), and
OpenCV's FFMPEG timeout support.

### 4.5 Rollback
- Back to v0.2 (PR #1 state): `git switch main`. The models in `models\` are
  ignored by v0.2; it uses `yolov8n.pt` in the project root and the
  user-profile caches, so it may download again.
- Back to a specific earlier commit: `git log --oneline`, then `git switch --detach <commit>`.
- Uninstall nothing: v0.3 adds no runtime dependency beyond v0.2
  (`requirements-dev.txt` is only for tests).
