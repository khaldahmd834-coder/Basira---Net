# Basira-Net

Modular, offline-first spatial perception, polar radar, and acoustic guidance prototype (**Working Prototype / PoC**) developed for the Faculty of Mathematical Sciences and Computer Science (FMCS), University of Gezira exhibition.

## Overview
Basira-Net focuses on general object and obstacle awareness—mapping detected targets into spatial sectors (`LEFT`, `CENTER`, `RIGHT`), estimating distance and approach behavior, rendering a live polar radar, and delivering audio guidance without requiring cloud inference for every frame. Offline VIP/faculty face recognition is included as an optional, distance-gated layer on top of `person` tracks.

## Layout
```
app.py                 start the server (python app.py --help)
face_engine.py         rebuild the face cache (python face_engine.py --rebuild)
basira/                the application package
  rules.py             sector / threat / priority / wording rules (single source of truth)
  tracking.py          per-track distance filter and hysteresis (stable shown/spoken values)
  calibration.py       default and on-site distance calibration
  camera_stream.py     threaded capture, hot-swap, frame sequence numbers
  spatial_engine.py    YOLO tracking, depth, distance, velocity, scene summary
  face_engine.py       optional offline face registry + background FaceWorker
  audio_guidance.py    sonar pings and English speech with a stale-proof queue
  pipeline.py          MissionControl: startup, frame loop, health, telemetry
  commands.py          validation of every dashboard command
  server.py            FastAPI app: dashboard, video, WebSocket, security
  paths.py             project-anchored paths and offline mode
web/                   dashboard (plain HTML/CSS/JS modules, no build, no CDN)
scripts/prefetch_models.py   download all models once for offline use
tests/                 automated tests (no webcam or AI libraries needed)
docs/ENGINEERING_REPORT.md   architecture, audit ledger, demo runbook (v0.3)
docs/DEMO_HARDENING_v0.4.md  distance / audio / faces fixes, demo checklist (v0.4)
```

## Install
Python 3.10 or newer.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
pip install -r requirements-faces.txt   # optional face recognition (see the file for the Windows note)
```

## Prepare for offline use (once, with internet)
```bash
python scripts/prefetch_models.py          # downloads YOLO, depth and face models into models/
python scripts/prefetch_models.py --check  # confirms everything is present
```
Everything lands in the project's `models/` folder, so the whole folder can be
copied to the exhibition laptop.

## Run
```bash
python app.py              # cameras 0 then 1, http://127.0.0.1:8000
python app.py --offline    # never touch the network (use at the booth)
python app.py --camera 1   # try a different camera first
```
The page opens immediately. The live video appears as soon as the camera
opens, with a "Loading AI models" banner until guidance is ready. With no
camera the feed shows **NO CAMERA SIGNAL** and a camera can be chosen from the
page. The chips at the top show exactly what is working (camera, models,
detector, depth, faces, speech, sonar).

Keyboard: `1` `2` `3` camera / depth / split view, `D` describe scene, `M` mute,
`T` test audio, `S` snapshot.

Before a demo, use the **Setup** panel on the page:
- **Distance calibration**: stand at a measured 1 m, 2 m (and 3 m) mark, press
  Capture at each, then Save. Saved in `data/calibration.json`; Reset returns
  to the defaults.
- **Faces**: type a name and press Enrol person (3–5 times, slightly
  different angles). The Faces chip and panel say exactly why faces are off,
  if they are.

Speech uses the Windows voice (SAPI) directly; pyttsx3 is used on other systems.

Standalone tools (moved into the package):
- `python -m basira.camera_stream` — camera preview only
- `python -m basira.spatial_engine` — detection + depth window
- `python -m basira.audio_guidance` — plays three simulated alerts

Audio: sonar pings use `winsound`, so they play on Windows only; speech
(`pyttsx3`) needs an installed system voice.

## Local VIP Face Cache (Optional)
1. Place reference photos under `known_faces/<person_key>/` and add optional titles in `known_faces/roles.json`:
   ```json
   { "dr_ahmed": { "name": "Ahmed Ali", "role": "Dr." } }
   ```
2. The cache is rebuilt automatically when the photos change. To rebuild by hand:
   ```bash
   python face_engine.py --rebuild
   ```
3. Or enrol from the dashboard (Setup → Faces), or from the command line:
   ```bash
   python face_engine.py --enroll "Dr Ahmed" --camera 0     # SPACE = capture, Q = done
   python face_engine.py --enroll "Dr Ahmed" --image photo.jpg
   python face_engine.py --status                           # what works, and why not
   ```
`known_faces/`, `data/` and `models/` are excluded from Git.

## Tests
```bash
pip install -r requirements-dev.txt
python -m pytest
```
The tests use fake cameras and models; they do not prove camera, model or
speech behaviour on real hardware (see the runbook in docs/ENGINEERING_REPORT.md).

## Security
The server listens on `127.0.0.1` only. It accepts only the Host names
`127.0.0.1` and `localhost`, and control requests only from the dashboard page
itself, so other websites cannot read the data or control the camera (including
via DNS rebinding). To show the dashboard on another device, see
`python app.py --help` (`--host 0.0.0.0 --allow-host <this-PC-IP>`).

See [CHANGES.md](CHANGES.md) for the change history.
