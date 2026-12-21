"""Mission-Control FastAPI + WebSocket backend for Basira-Net."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import json
import logging
from pathlib import Path
import threading
import time
from typing import Any, Dict, List, Optional, Union
from urllib.parse import urlparse

import cv2
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
import numpy as np
from pydantic import BaseModel
import uvicorn

from audio_guidance import AudioGuidanceEngine, format_english_alert, pick_priority_detection
from camera_stream import VideoStream
from spatial_engine import SpatialEngine, draw_debug_overlay

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
logger = logging.getLogger("basira.app")

BASE_DIR = Path(__file__).resolve().parent
DASHBOARD_PATH = BASE_DIR / "dashboard.html"

# Objects farther than this are not announced or shown as the alert.
ALERT_DISTANCE_M = 5.0
# After this long without a camera frame, the feed shows a "no signal" card.
NO_SIGNAL_AFTER_S = 1.0
# Pipeline errors are logged at most this often (a broken frame source can
# otherwise fail 60 times a second and flood the console).
ERROR_LOG_INTERVAL_S = 5.0


class CameraRequest(BaseModel):
    source: Union[int, str]


class ViewModeRequest(BaseModel):
    mode: str  # "camera", "depth", or "split"


class AudioRequest(BaseModel):
    enabled: bool


def _status_card_jpeg(lines: List[str], width: int = 1280, height: int = 720) -> Optional[bytes]:
    """Render a dark card with centered text lines as JPEG bytes."""
    img = np.full((height, width, 3), (23, 15, 11), dtype=np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    y = height // 2 - (len(lines) - 1) * 24
    for idx, text in enumerate(lines):
        scale = 1.1 if idx == 0 else 0.7
        color = (168, 229, 0) if idx == 0 else (185, 161, 143)
        (tw, _), _ = cv2.getTextSize(text, font, scale, 2)
        cv2.putText(img, text, ((width - tw) // 2, y), font, scale, color, 2, cv2.LINE_AA)
        y += 48
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return buf.tobytes() if ok else None


class MissionControlState:
    """Owns background CV/audio threads and thread-safe telemetry/JPEG buffers."""

    def __init__(self) -> None:
        self.stream: Optional[VideoStream] = None
        self.engine: Optional[SpatialEngine] = None
        self.audio: Optional[AudioGuidanceEngine] = None

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._worker: Optional[threading.Thread] = None

        self.view_mode: str = "camera"  # "camera" | "depth" | "split"
        self.audio_enabled: bool = True
        self.latest_jpeg: Optional[bytes] = None
        self.latest_alert: str = "System ready for navigation"
        self._last_frame_at: float = time.perf_counter()
        self._showing_no_signal: bool = False
        self.latest_telemetry: Dict[str, Any] = {
            "detections": [],
            "metrics": {"inference_ms": 0.0, "proc_fps": 0.0, "camera_fps": 0.0, "active_tracks": 0},
            "active_source": None,
            "source_label": "Initializing...",
            "view_mode": "camera",
            "depth_enabled": False,
            "audio_enabled": True,
            "latest_alert": self.latest_alert,
            "path_status": "PATH CLEAR",
            "scene_summary": "Path clear. No objects detected.",
        }

    def start(self) -> None:
        # require_source=False: the dashboard still opens with no camera
        # plugged in, and a camera can be picked from it afterwards.
        self.stream = VideoStream(
            sources=[0, 1], width=1280, height=720, target_fps=60, require_source=False
        ).start()
        self.engine = SpatialEngine()
        self.audio = AudioGuidanceEngine()
        self._last_frame_at = time.perf_counter()
        self._stop_event.clear()
        self._worker = threading.Thread(
            target=self._pipeline_loop, daemon=True, name="BasiraPipeline"
        )
        self._worker.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._worker and self._worker.is_alive():
            self._worker.join(timeout=2.0)
        if self.audio:
            self.audio.stop()
        if self.stream:
            self.stream.stop()

    def switch_source(self, source: Union[int, str]) -> Dict[str, Any]:
        """Open a new camera. Blocking (can take seconds): call off the event loop."""
        if isinstance(source, str) and source.strip().isdigit():
            source = int(source.strip())
        elif isinstance(source, str):
            source = source.strip()
            if not source:
                return {"ok": False, "active_source": self.stream.active_source if self.stream else None,
                        "source_label": self.stream.source_label if self.stream else "No Camera"}
        ok = self.stream.switch_source(source) if self.stream else False
        return {
            "ok": ok,
            "active_source": self.stream.active_source if self.stream else None,
            "source_label": self.stream.source_label if self.stream else "No Camera",
        }

    def set_view_mode(self, mode: str) -> str:
        if mode in ("camera", "depth", "split"):
            with self._lock:
                self.view_mode = mode
        return self.view_mode

    def set_audio_enabled(self, enabled: bool) -> bool:
        with self._lock:
            self.audio_enabled = bool(enabled)
            audio_on = self.audio_enabled
        if not audio_on and self.audio:
            # Muting is immediate: sounds already waiting are dropped too.
            self.audio.clear()
        return audio_on

    def describe_scene(self) -> Dict[str, Any]:
        if not self.engine:
            return {"path_status": "PATH CLEAR", "summary": "Engine not ready."}
        scene = self.engine.describe_scene()
        with self._lock:
            audio_on = self.audio_enabled
        if audio_on and self.audio:
            self.audio.announce_scene(scene["summary"])
        return scene

    def get_jpeg(self) -> Optional[bytes]:
        with self._lock:
            return self.latest_jpeg

    def get_telemetry(self) -> Dict[str, Any]:
        with self._lock:
            return dict(self.latest_telemetry)

    def _pipeline_loop(self) -> None:
        """Run the per-frame pipeline; one bad frame never stops the loop."""
        last_error_log = 0.0
        suppressed_errors = 0
        while not self._stop_event.is_set():
            try:
                self._pipeline_step()
            except Exception:
                now = time.perf_counter()
                if now - last_error_log >= ERROR_LOG_INTERVAL_S:
                    extra = f" ({suppressed_errors} similar errors hidden)" if suppressed_errors else ""
                    logger.exception("Pipeline error; skipping this frame%s", extra)
                    last_error_log = now
                    suppressed_errors = 0
                else:
                    suppressed_errors += 1
                time.sleep(0.05)

    def _pipeline_step(self) -> None:
        assert self.stream is not None
        assert self.engine is not None
        assert self.audio is not None

        ok, frame = self.stream.read()
        if not ok or frame is None:
            if time.perf_counter() - self._last_frame_at > NO_SIGNAL_AFTER_S:
                self._show_no_signal()
            time.sleep(0.01)
            return
        self._last_frame_at = time.perf_counter()
        self._showing_no_signal = False

        result = self.engine.process_frame(frame)

        with self._lock:
            mode = self.view_mode
            audio_on = self.audio_enabled

        if audio_on and result.detections:
            self.audio.update_detections(result.detections)
            # Same choice as the spoken alert, so text and voice always match.
            target = pick_priority_detection(result.detections, ALERT_DISTANCE_M)
            if target is not None:
                alert_text = format_english_alert(
                    target.label,
                    target.distance_m,
                    target.velocity_mps,
                    target.angle_deg,
                    target.person_name,
                    target.person_role,
                )
            else:
                alert_text = "Path clear"
        elif not audio_on:
            alert_text = "Audio muted"
        else:
            alert_text = "No nearby obstacles"

        scene = self.engine.describe_scene(result.detections)

        if mode == "depth":
            display = result.depth_heatmap
        elif mode == "split":
            debug = draw_debug_overlay(frame, result)
            display = cv2.resize(np.hstack([debug, result.depth_heatmap]), (1280, 360))
        else:
            display = draw_debug_overlay(frame, result)

        ok_jpg, buf = cv2.imencode(".jpg", display, [cv2.IMWRITE_JPEG_QUALITY, 80])
        jpeg_bytes = buf.tobytes() if ok_jpg else None

        det_list: List[Dict[str, Any]] = [
            {
                "track_id": d.track_id,
                "label": d.label,
                "confidence": round(d.confidence, 2),
                "bbox": list(d.bbox),
                "distance_m": d.distance_m,
                "velocity_mps": d.velocity_mps,
                "angle_deg": d.angle_deg,
                "sector": d.sector,
                "motion_intent": d.motion_intent,
                "person_name": d.person_name,
                "person_role": d.person_role,
                "face_confidence": d.face_confidence,
            }
            for d in result.detections
        ]

        telemetry = {
            "detections": det_list,
            "metrics": {
                **result.metrics,
                "camera_fps": round(self.stream.fps, 1),
            },
            "active_source": self.stream.active_source,
            "source_label": self.stream.source_label,
            "view_mode": mode,
            "depth_enabled": mode in ("depth", "split"),
            "audio_enabled": audio_on,
            "latest_alert": alert_text,
            "path_status": scene["path_status"],
            "scene_summary": scene["summary"],
        }

        with self._lock:
            if jpeg_bytes is not None:
                self.latest_jpeg = jpeg_bytes
            self.latest_alert = alert_text
            self.latest_telemetry = telemetry

    def _show_no_signal(self) -> None:
        """Replace the feed with a 'no camera signal' card and clear stale data."""
        assert self.stream is not None
        if self._showing_no_signal:
            # Keep source info fresh (a switch may be in progress) but do not
            # re-render the card every 10 ms.
            with self._lock:
                self.latest_telemetry = {
                    **self.latest_telemetry,
                    "active_source": self.stream.active_source,
                    "source_label": self.stream.source_label,
                }
            return
        self._showing_no_signal = True
        label = self.stream.source_label
        card = _status_card_jpeg(
            ["NO CAMERA SIGNAL", f"Source: {label}", "Pick a camera at the top of the page"]
        )
        with self._lock:
            mode = self.view_mode
            audio_on = self.audio_enabled
            if card is not None:
                self.latest_jpeg = card
            self.latest_alert = "No camera signal"
            self.latest_telemetry = {
                "detections": [],
                "metrics": {"inference_ms": 0.0, "proc_fps": 0.0, "camera_fps": 0.0, "active_tracks": 0},
                "active_source": self.stream.active_source,
                "source_label": label,
                "view_mode": mode,
                "depth_enabled": mode in ("depth", "split"),
                "audio_enabled": audio_on,
                "latest_alert": "No camera signal",
                "path_status": "NO SIGNAL",
                "scene_summary": "No camera signal. Nothing can be described.",
            }


state = MissionControlState()


@asynccontextmanager
async def lifespan(_: FastAPI):
    state.start()
    logger.info("Basira-Net Mission Control running at http://127.0.0.1:8000")
    try:
        yield
    finally:
        state.stop()
        logger.info("Basira-Net Mission Control stopped cleanly.")


app = FastAPI(title="Basira-Net Mission Control", lifespan=lifespan)


def _origin_allowed(origin: Optional[str], host: Optional[str]) -> bool:
    """Accept only the dashboard's own page (same host:port) or non-browser clients.

    Browsers let any website open a WebSocket to 127.0.0.1, so without this
    check a page on the internet could read the live data (including
    recognized names) and switch the camera to any file or URL.
    """
    if not origin:
        return True  # not a browser page (e.g. a script or test client)
    return bool(host) and urlparse(origin).netloc.lower() == host.lower()


@app.get("/", response_class=HTMLResponse)
async def index() -> HTMLResponse:
    return HTMLResponse(DASHBOARD_PATH.read_text(encoding="utf-8"))


@app.get("/video_feed")
async def video_feed() -> StreamingResponse:
    async def frame_generator():
        while True:
            jpg = state.get_jpeg()
            if jpg is not None:
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
                )
            await asyncio.sleep(0.03)

    return StreamingResponse(
        frame_generator(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@app.post("/api/camera")
async def api_camera(req: CameraRequest) -> JSONResponse:
    # Opening a camera blocks for up to several seconds; run it in a worker
    # thread so the video feed and live data keep flowing meanwhile.
    return JSONResponse(await asyncio.to_thread(state.switch_source, req.source))


@app.post("/api/view_mode")
async def api_view_mode(req: ViewModeRequest) -> JSONResponse:
    return JSONResponse({"view_mode": state.set_view_mode(req.mode)})


@app.post("/api/audio")
async def api_audio(req: AudioRequest) -> JSONResponse:
    return JSONResponse({"audio_enabled": state.set_audio_enabled(req.enabled)})


@app.post("/api/describe_scene")
async def api_describe_scene() -> JSONResponse:
    return JSONResponse(state.describe_scene())


async def _handle_command(msg: Dict[str, Any]) -> None:
    action = msg.get("action")
    if action == "switch_source":
        await asyncio.to_thread(state.switch_source, msg.get("source", 0))
    elif action == "set_view_mode":
        state.set_view_mode(str(msg.get("mode", "camera")))
    elif action == "toggle_audio":
        state.set_audio_enabled(bool(msg.get("enabled", True)))
    elif action == "describe_scene":
        state.describe_scene()


@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket) -> None:
    if not _origin_allowed(ws.headers.get("origin"), ws.headers.get("host")):
        logger.warning("Rejected WebSocket from origin %s", ws.headers.get("origin"))
        await ws.close(code=1008)
        return
    await ws.accept()

    async def receiver() -> None:
        while True:
            try:
                raw = await ws.receive_text()
            except WebSocketDisconnect:
                return
            # A malformed or failing command is logged and skipped; it must
            # not end the receiver, or every later button press is ignored.
            try:
                msg = json.loads(raw)
            except ValueError:
                logger.warning("Ignored WebSocket message that is not JSON: %.200s", raw)
                continue
            try:
                if isinstance(msg, dict):
                    await _handle_command(msg)
            except Exception:
                logger.exception("Bad WebSocket command ignored: %.200s", raw)

    recv_task = asyncio.create_task(receiver())
    try:
        while not recv_task.done():
            await ws.send_json(state.get_telemetry())
            await asyncio.sleep(0.05)
    except Exception:
        # Client went away (the exact exception depends on the server backend).
        pass
    finally:
        recv_task.cancel()


if __name__ == "__main__":
    print("\n  Basira-Net (بصيرة) Mission Control")
    print("  Open in browser: http://127.0.0.1:8000\n")
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="info")
