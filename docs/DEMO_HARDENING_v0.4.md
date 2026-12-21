# Basira-Net v0.4.0: Demo-Blocker Report

Branch `demo-hardening`, based on `main` (v0.3.0). This report covers the three
blockers found in testing: jittery distances, speech that stops after the
first alert, and faces stuck on "disabled".

---

## 1. Root causes and fixes

### Blocker 1: jittery and unrealistic distances

Each cause below is something I found in the v0.3 code; the measured effect is noted where I have one.

| # | Cause (v0.3 code) | Effect | Fix (v0.4) |
|---|---|---|---|
| D1 | `_estimate_normalized_depth` rescaled every depth map to this frame's own min and max | Any change elsewhere in the picture (a hand, a bright window) changed the depth value of a person standing still, so their distance jumped by metres | `_normalise_depth`: 2nd and 98th percentile bounds, smoothed over time |
| D2 | Depth ran only every 3rd frame, while box height changed every frame | The two halves of the estimate moved at different times, causing a sawtooth | A per-track filter removes it (D5) |
| D3 | The person-height estimate assumed the whole 1.70 m body is visible. At 1–2 m it is cut off by the picture edge | The box looks short, so the person reads as far away. This is a likely cause of "1 m reads 1.8 m". `_update_depth_scale` also learned from these cut-off boxes | Boxes touching the top or bottom edge use depth only and are left out of the scale estimate (`clipped` field) |
| D4 | Depth scale adapted 30% per frame | It reacted to every glitch, and moved all objects at once | 10% per frame, from fully visible boxes only |
| D5 | Smoothing was a per-frame EMA (α 0.3, so it depended on frame rate), with no outlier rejection. Velocity came from the first and last of 8 samples | Spikes went straight through, and velocity noise caused false "approaching" alerts and colour flips | `tracking.DistanceFilter`: a time-based alpha-beta filter that ignores single-frame spikes and follows real jumps within 4 frames |
| D6 | Overlay and table showed 2 decimals, and speech rounded to whole metres | Values like 2.21/2.29 kept changing, and the voice alternated between "2 meters" and "3 meters" | Hysteresis: the shown value moves in 0.1 m steps; spoken levels are 0.5 / 1 / 1.5 / 2 / 3 … m with a margin; sector changes need a 2° margin; "approaching" has a release band |
| D7 | No calibration for the actual camera | The defaults were never measured on the exhibition camera | Distance calibration panel (Capture / Save / Reset) and `data/calibration.json`. The defaults are unchanged (raw 1.00 → 0.50 m, raw 2.00 → 1.50 m), and the stale comment is fixed |

**Single source of truth.** `SpatialDetection.distance_m` now holds the stable value shown everywhere: overlay, table and radar. `spoken_distance_m` is what the voice says. `raw_distance_m` keeps the unfiltered per-frame value for diagnostics. The alert text, the radar ring and the voice all use **one** priority target. That target is "sticky": a different object must be 25% riskier to take over, so two similar objects no longer swap every frame.

### Blocker 2: speech only once

| # | Cause | Evidence | Fix |
|---|---|---|---|
| A1 | **pyttsx3 2.99 `runAndWait()` on a worker thread speaks only the first sentence.** Every later call returns at once, with no sound and no error | Reproduced on this PC (Windows 11, Python 3.13.4). First call 3.4 s, then 0.08 s, 0.08 s, 0.10 s. Calling SAPI directly took 3.4–4.0 s for every sentence | On Windows, `SapiSpeaker` drives the SAPI voice directly through COM (comtypes is already a pyttsx3 dependency), asynchronously. Other systems use pyttsx3 with a fresh engine per sentence |
| A2 | Speech blocked the single audio thread for about 3.5 s, while alerts expired after 2.5 s | Sentences queued during speech went stale before they could be spoken | Speech and sonar now run on separate threads. Asynchronous SAPI lets a waiting urgent alert interrupt a less urgent sentence |
| A3 | Blanket cooldowns (3.5 s per track, 2 s per label), with no notion of what had changed | Important changes could be suppressed | `AlertPolicy` speaks on events (new, escalation to high, starts approaching, changed side, a spoken level closer), plus reminders every 4, 6 or 10 s by threat level, 1.5 s apart (0.6 s if urgent). An event blocked by the gap stays pending, because it is compared to what was spoken, not to what was seen |
| A4 | A stuck voice or COM error made speech silent with nothing reported | | Watchdog (6 s + 0.12 s per character). A stuck or failed voice is cancelled and re-created, counted as `recoveries`, with the error shown in the UI. If no voice is available, it retries every 10 s |
| A5 | Mute only cleared the queue | The current sentence finished speaking | Mute now also cancels the current sentence; measured 0.09 s to silence |
| A6 | "Browser autoplay / Web Audio" | **Not a cause.** All audio plays on the server PC (winsound + SAPI); the page plays no sound. Nothing to unlock | Added a **Test audio** button and `T` key, a status line (voice, spoken count, restarts, last error), and a `speaking` chip |
| A7 | WebSocket delivery | Telemetry was sent every 50 ms with no problems found. The event log, though, logged every per-frame change of alert wording | The log now records what was actually spoken (🔊) and folds repeated identical lines into one with a ×N counter |

### Blocker 3: faces disabled

| # | Cause | Fix |
|---|---|---|
| F1 | The user's Python (3.13) has **no insightface or onnxruntime installed** (I checked `C:\...\Python313\python.exe`; neither imports). `requirements-faces.txt` asked for `insightface>=0.7.3` and warned about C++ Build Tools | insightface **2.2 ships as a ready-made wheel**. Installed and run here: the `buffalo_l` model loaded and found 6 faces in the bundled sample image. Requirement is now `insightface>=2.0` |
| F2 | In `--offline` mode without a downloaded model, faces turned off silently | A specific reason is shown: missing package, offline without the model, model load error, no photos, or no usable face in the photos |
| F3 | No way to add people except copying files and rebuilding by hand | **Enrol person** in the dashboard Setup panel saves a photo to `known_faces/<Name>/`, updates the cache, and starts matching at once. CLI: `--enroll NAME --image/--camera`, plus `--status` |
| F4 | `FaceAnalysis` loaded all 5 buffalo_l models | `allowed_modules=["detection","recognition"]`. Matching a crop took 0.13 s on this PC (one measurement) |
| F5 | Matching on the worker thread and enrolment could use the model at the same time | A registry `RLock`. The cache is written to a temp file and then renamed |
| F6 | Names are used as folder names | `person_key` accepts letters (Arabic included), digits, spaces and `. ' - _`, and rejects `/ \ ..` and over-long names |

---

## 2. File map (changes in v0.4)

```
basira/
  tracking.py        NEW  DistanceFilter, LevelHysteresis, sector/motion hysteresis, stabilise()
  calibration.py     NEW  default and measured calibration, fit, load/save data/calibration.json
  rules.py           +    spoken levels, display step and margins, speech_distance()
  spatial_engine.py  ~    robust depth normalisation, clipped boxes, stable fields,
                          calibration_target / set_calibration, face_reason, ensure_face_worker
  audio_guidance.py  ~    AlertPolicy, sticky_priority, alert_for, SapiSpeaker / Pyttsx3Speaker,
                          speech and sonar threads, watchdog, test_audio, details()
  face_engine.py     ~    reasons, diagnostics, enroll(), person_key, lock, --status / --enroll
  pipeline.py        ~    one priority target, diagnostics telemetry, test_audio / enroll /
                          calibration actions
  commands.py        +    test_audio, enroll_face, calibrate_capture / save / reset
  server.py          +    background command runner, GET /api/snapshot
web/index.html, js/app.js, js/render.js, css/app.css
                     ~    Test audio, Setup panel (Faces, Distance calibration), Snapshot,
                          Distance chip, reasons in chip tooltips, spoken-event log with ×N
tests/test_tracking.py, test_audio_policy.py, test_faces_and_commands.py   NEW
tests/test_server.py (+5), test_spatial.py, test_audio.py, conftest.py      updated
requirements-faces.txt   insightface>=2.0
```
`data/calibration.json`, `known_faces/` and `models/` stay git-ignored.

---

## 3. Verification

### Executed here
| Check | Result |
|---|---|
| `python -m pytest` (scratch venv; no torch, ultralytics or transformers) | **129 passed** |
| `pyflakes basira tests scripts` | clean |
| `node --check web/js/*.js` | clean |
| pyttsx3 2.99 on a worker thread, 4 sentences at volume 0 | 3.4 s, then 0.10 / 0.08 / 0.08 s: silent after the first (the bug) |
| `AudioGuidanceEngine` + real SAPI voice (Microsoft David) at volume 0, scripted scene | 4 events (new → moved → escalation → approaching) all spoken: 4.41 / 3.52 / 3.46 / 3.50 s |
| Mute during a long sentence | stopped after 0.09 s |
| insightface 2.2 + onnxruntime 1.32 (Python 3.13), buffalo_l, bundled sample image `t1` | Enrolled one face; the same face (resized to 80%) matched at similarity 1.00 in 0.13 s; another face → Unknown (0.06); reloaded from the cache → ready. Same-photo match only: recognising a *different* photo of the same person was **not** tested |
| Dashboard in Chrome against the real server, pipeline and SpatialEngine (no models, jittery synthetic boxes), real SAPI at volume 0 | Setup panel, chips, Test audio row, one-decimal distances matching across overlay, table and radar, reminders folded ×3 in the log, `speaking` chip. No console errors |
| Distance filter on synthetic data (±0.25 m noise, 15 fps) | Spread on a still target cut 2.7×; average lag 0.11 m for a person walking at 1 m/s |

### Not executed (needs your webcam, models or GPU)
- Real YOLO and Depth-Anything distances. Whether D1/D3 fully explain "1 m → 1.8 m" is unproven. Calibrating with the Distance calibration panel fixes the scale either way.
- Recognition of real people across different photos, lighting and distances.
- Audible output: speaker volume, and sonar pings over speech.
- Frame rate with face matching running, and the GPU path.

---

## 4. Exhibition demo checklist and fallback plan (PowerShell)

### Setup (once, with internet)
```powershell
cd D:\Khalid\Basira---Net
python -m venv .venv; .venv\Scripts\Activate.ps1
pip install -r requirements.txt -r requirements-faces.txt
python scripts/prefetch_models.py           # YOLO, depth and face models into models\
python scripts/prefetch_models.py --check
python face_engine.py --status              # expect: Face recognition: empty (packages present)
```

### Enrol faces
From the dashboard: **Setup → Faces**. Type the name and press **Enrol person** 3–5 times while the person faces the camera from slightly different angles. From the command line instead:
```powershell
python face_engine.py --enroll "Dr Ahmed" --role "Dr." --camera 0       # SPACE = capture, Q = done
python face_engine.py --enroll "Dr Ahmed" --image C:\photos\ahmed1.jpg
python face_engine.py --rebuild             # after copying photos into known_faces\<Name>\
python face_engine.py --status
```

### Run without a camera (fallback check)
```powershell
python app.py --offline --camera no_camera
# Expected: page opens, NO CAMERA SIGNAL, Speech "ready", Test audio speaks
```

### Live demo
```powershell
python app.py --offline
# open http://127.0.0.1:8000
```
1. Press **T**: you should hear "Audio test…" and pings left, centre, right.
2. Calibrate distances: stand at a taped 1 m mark and press **Capture**, then 2 m and 3 m, then **Save**. The Distance chip becomes `calibrated`.
3. Walk towards the camera. The voice should speak the new target, then "approaching", then a closer level. The log shows each spoken line once.
4. An enrolled person appears with their name in the table, and the voice says the name.

### Verify audio and WebSocket events from a terminal
```powershell
Invoke-RestMethod http://127.0.0.1:8000/api/health | ConvertTo-Json
# Dashboard Event log: every spoken sentence appears with 🔊
# Setup -> audio line shows "N spoken"; N must keep increasing during the demo
```

### Fallback plan
| Symptom | Action |
|---|---|
| Silent voice | Look at the audio line under Guidance; restarts are automatic. Press **T**. Check Windows volume and the output device. Sonar still works |
| Distances off | Recalibrate (Reset, then Capture 2–3 points, then Save). Keep the camera at chest height, level |
| Faces disabled | Hover over the Faces chip or read the Setup panel for the reason; `python face_engine.py --status` |
| Laptop camera fails | Press **Phone / Ext (1)** or type a stream URL |
| Anything else | `git switch main` returns to v0.3.0. Saved files (`data\`, `known_faces\`) are not touched |
