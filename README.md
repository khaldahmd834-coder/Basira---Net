# Basira-Net

Modular, offline-first spatial perception, polar radar, and acoustic guidance prototype (**Working Prototype / PoC**) developed for the Faculty of Mathematical Sciences and Computer Science (FMCS), University of Gezira exhibition.

## Overview
Basira-Net focuses on general object and obstacle awareness—mapping detected targets into spatial sectors (`LEFT`, `CENTER`, `RIGHT`), estimating distance and approach behavior, rendering a live polar radar, and delivering audio guidance without requiring cloud inference for every frame. Offline VIP/faculty face recognition is included as an optional, distance-gated layer on top of `person` tracks.

## Core Modules
- `camera_stream.py` — Thread-safe video capture with live source switching (`0` / `1` / custom)
- `spatial_engine.py` — Object detection, tracking, monocular depth estimation, sector mapping, and `describe_scene()`
- `audio_guidance.py` — Priority-queued sonar cues and cooldown-throttled English speech alerts
- `face_engine.py` — Optional offline face embeddings registry (`known_faces/` + cached `.npz` index)
- `sectors.py` — The single left / center / right rule shared by the engine, the voice alerts and the dashboard
- `app.py` & `dashboard.html` — WebSocket telemetry server and Mission-Control UI (`Camera`, `Depth`, `Split`, polar radar)

## Install
Python 3.10 or newer.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
```

Optional face recognition (see `requirements-faces.txt` for the Windows build-tools note):

```bash
pip install -r requirements-faces.txt
```

## First run needs internet (once)
Everything runs offline **after** the models have been downloaded once:

- `yolov8n.pt` (object detection) is saved next to the code.
- `Depth-Anything-V2-Small` (depth) goes to the Hugging Face cache.
- `buffalo_l` (faces, only if installed) goes to `~/.insightface`.

Start the app once with internet before the exhibition, wait until the log shows
the models loaded, and it will work without internet from then on.

## Run
```bash
python app.py
```
Then open <http://127.0.0.1:8000>. The app starts even without a camera; the
feed then shows **NO CAMERA SIGNAL** and a camera can be picked from the top bar
(`Laptop (0)`, `Phone/Ext (1)`, or a custom index / stream URL).

Standalone tools:
- `python camera_stream.py` — camera preview only (`S` switch camera, `Q` quit)
- `python spatial_engine.py` — detection + depth window (`D` depth, `S` camera, `Q` quit)
- `python audio_guidance.py` — plays three simulated alerts

Audio: the sonar pings use `winsound`, so they play on Windows only; speech
(`pyttsx3`) works on every platform with a system voice installed.

## Local VIP Face Cache (Optional)
1. Place reference photos under `known_faces/<person_key>/` and add optional titles in `known_faces/roles.json`, for example:
   ```json
   { "dr_ahmed": { "name": "Ahmed Ali", "role": "Dr." } }
   ```
2. Build or refresh the local cache manually before a demo (new photos are not picked up until you do):
   ```bash
   python face_engine.py --rebuild
   ```
`known_faces/` and the cache are looked up in the project folder, wherever the app is started from.
Names written in Arabic show in full on the dashboard; the video overlay (which can only draw Latin letters) shows them as `person (known)`.

## Security note
The server listens on `127.0.0.1` only. The live WebSocket accepts connections
only from the dashboard page itself, so other websites open in the same browser
cannot read the data or control the camera.

See [CHANGES.md](CHANGES.md) for the list of fixes made after the code review.
