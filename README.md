# Basira-Net

Modular, offline-first spatial perception, polar radar, and acoustic guidance prototype (**Working Prototype / PoC**) developed for the Faculty of Mathematical Sciences and Computer Science (FMCS), University of Gezira exhibition.

## Overview
Basira-Net focuses on general object and obstacle awareness—mapping detected targets into spatial sectors (`LEFT`, `CENTER`, `RIGHT`), estimating distance and approach behavior, rendering a live polar radar, and delivering audio guidance without requiring cloud inference for every frame. Offline VIP/faculty face recognition is included as an optional, distance-gated layer on top of `person` tracks.

## Core Modules
- `camera_stream.py` — Thread-safe video capture with live source switching (`0` / `1` / custom)
- `spatial_engine.py` — Object detection, tracking, monocular depth estimation, sector mapping, and `describe_scene()`
- `audio_guidance.py` — Priority-queued audio alerts, sonar cues, and cooldown-throttled TTS
- `face_engine.py` — Optional offline face embeddings registry (`known_faces/` + cached `.npz` index)
- `app.py` & `dashboard.html` — WebSocket telemetry server and Mission-Control UI (`Camera`, `Depth`, `Split`, polar radar)

## Local VIP Face Cache (Optional)
1. Place reference photos under `known_faces/<person_key>/` and add optional titles in `known_faces/roles.json`.
2. Build or refresh the local cache manually before a demo:
   ```bash
   python face_engine.py --rebuild
