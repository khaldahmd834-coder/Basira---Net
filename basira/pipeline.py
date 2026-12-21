"""Mission control: owns the camera, the models, the audio and the frame loop.

Startup is non-blocking and predictable:
  1. The web server answers immediately (the page shows "Starting...").
  2. A bootstrap thread opens the camera, so live video appears within
     seconds, with a "Loading AI models" banner.
  3. The same thread then loads the models (minutes on a first run while
     they download); guidance starts as soon as they are ready.
Any part that fails (no camera, no model, no voice) is reported in the
`health` block of the telemetry instead of stopping the app.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from basira import __version__, calibration as calib
from basira.commands import parse_source, parse_view_mode

logger = logging.getLogger(__name__)

# After this long without a camera frame, the feed shows a "no signal" card.
NO_SIGNAL_AFTER_S = 1.0
# Pipeline errors are logged at most this often (a broken frame source can
# otherwise fail 60 times a second and flood the console).
ERROR_LOG_INTERVAL_S = 5.0

_BG = (23, 15, 11)          # #0b0f17 in BGR
_ACCENT = (168, 229, 0)     # #00e5a8
_MUTED = (185, 161, 143)    # #8fa1b9
_WARN = (67, 159, 255)      # #ff9f43
_DANGER = (109, 77, 255)    # #ff4d6d


def render_card(lines: Sequence[str], color: Tuple[int, int, int] = _ACCENT,
                width: int = 1280, height: int = 720) -> Optional[bytes]:
    """A dark card with centered text lines, as JPEG bytes."""
    img = np.full((height, width, 3), _BG, dtype=np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    y = height // 2 - (len(lines) - 1) * 24
    for idx, text in enumerate(lines):
        scale = 1.1 if idx == 0 else 0.7
        (tw, _), _ = cv2.getTextSize(text, font, scale, 2)
        cv2.putText(img, text, ((width - tw) // 2, y), font, scale,
                    color if idx == 0 else _MUTED, 2, cv2.LINE_AA)
        y += 48
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return buf.tobytes() if ok else None


def draw_banner(frame: np.ndarray, text: str) -> np.ndarray:
    """A strip across the top of the live picture (e.g. while models load)."""
    out = frame.copy()
    h, w = out.shape[:2]
    bar_h = max(36, h // 14)
    strip = out[0:bar_h, 0:w]
    cv2.addWeighted(np.full_like(strip, _BG), 0.8, strip, 0.2, 0, strip)
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = bar_h / 52.0
    (tw, th), _ = cv2.getTextSize(text, font, scale, 2)
    cv2.putText(out, text, ((w - tw) // 2, (bar_h + th) // 2), font, scale, _WARN, 2, cv2.LINE_AA)
    return out


def detection_to_dict(d: Any) -> Dict[str, Any]:
    return {
        "track_id": d.track_id,
        "label": d.label,
        "confidence": round(float(d.confidence), 2),
        "bbox": [int(v) for v in d.bbox],
        "distance_m": d.distance_m,
        "velocity_mps": d.velocity_mps,
        "angle_deg": d.angle_deg,
        "sector": d.sector,
        "motion_intent": d.motion_intent,
        "threat": d.threat,
        "person_name": d.person_name,
        "person_role": d.person_role,
        "face_confidence": d.face_confidence,
        "spoken_distance_m": getattr(d, "spoken_distance_m", 0.0),
        "raw_distance_m": getattr(d, "raw_distance_m", 0.0),
        "clipped": bool(getattr(d, "clipped", False)),
    }


def _default_stream_factory(sources: Sequence[Any]) -> Callable[[], Any]:
    def make() -> Any:
        from basira.camera_stream import VideoStream

        return VideoStream(
            sources=list(sources), width=1280, height=720, target_fps=60,
            require_source=False,
        ).start()
    return make


def _default_engine_factory() -> Any:
    from basira.spatial_engine import SpatialEngine

    return SpatialEngine()


def _default_audio_factory() -> Any:
    from basira.audio_guidance import AudioGuidanceEngine

    return AudioGuidanceEngine()


class MissionControl:
    """Owns background threads and the thread-safe telemetry/JPEG buffers."""

    def __init__(
        self,
        sources: Sequence[Any] = (0, 1),
        stream_factory: Optional[Callable[[], Any]] = None,
        engine_factory: Optional[Callable[[], Any]] = None,
        audio_factory: Optional[Callable[[], Any]] = None,
        overlay: Optional[Callable[[np.ndarray, Any], np.ndarray]] = None,
    ) -> None:
        self._stream_factory = stream_factory or _default_stream_factory(sources)
        self._engine_factory = engine_factory or _default_engine_factory
        self._audio_factory = audio_factory or _default_audio_factory
        self._overlay = overlay

        self.stream: Any = None
        self.engine: Any = None
        self.audio: Any = None

        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._switch_lock = threading.Lock()
        self._bootstrap_thread: Optional[threading.Thread] = None
        self._pipeline_thread: Optional[threading.Thread] = None

        self.view_mode: str = "camera"
        self.audio_enabled: bool = True
        self._camera_phase: str = "starting"   # starting | ready | failed
        self._models_phase: str = "loading"    # loading | ready | degraded | failed
        self._switching: bool = False

        self._last_seq: int = 0
        self._last_frame_at: float = 0.0
        self._got_frame: bool = False
        self._card_key: Optional[Tuple[str, ...]] = None

        self._priority_id: Optional[int] = None
        self._last_frame: Optional[np.ndarray] = None
        self._last_detections: List[Any] = []
        self._calib_session = calib.CalibrationSession()
        self._busy_lock = threading.Lock()  # one enrolment at a time

        self._jpeg: Optional[bytes] = None
        self._jpeg_seq: int = 0
        self._telemetry_seq: int = 0
        self._telemetry: Dict[str, Any] = self._base_telemetry(
            path_status="STARTING", alert="Starting up", summary="Starting up."
        )

    # ------------------------------------------------------------ lifecycle

    def start(self) -> None:
        self._stop.clear()
        self._bootstrap_thread = threading.Thread(
            target=self._bootstrap, daemon=True, name="BasiraBootstrap"
        )
        self._pipeline_thread = threading.Thread(
            target=self._pipeline_loop, daemon=True, name="BasiraPipeline"
        )
        self._bootstrap_thread.start()
        self._pipeline_thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._pipeline_thread and self._pipeline_thread.is_alive():
            self._pipeline_thread.join(timeout=2.0)
        for part in (self.engine, self.audio, self.stream):
            if part is not None:
                try:
                    part.stop()
                except Exception:
                    logger.exception("Error while stopping %s", type(part).__name__)

    def _bootstrap(self) -> None:
        try:
            self.audio = self._audio_factory()
        except Exception:
            logger.exception("Audio subsystem failed to start; continuing silent")

        try:
            self.stream = self._stream_factory()
            self._camera_phase = "ready"
            self._last_frame_at = time.perf_counter()
        except Exception:
            self._camera_phase = "failed"
            logger.exception("Camera subsystem failed to start")

        if self._stop.is_set():
            return
        try:
            engine = self._engine_factory()
        except Exception:
            self._models_phase = "failed"
            logger.exception("AI models failed to load; showing video without guidance")
            return
        if self._stop.is_set():
            engine.stop()
            return
        self.engine = engine
        status = engine.status()
        # "ready" only when objects can actually be detected; otherwise the
        # app runs but the dashboard must say guidance is degraded.
        self._models_phase = "ready" if status.get("detector") == "ready" else "degraded"
        log = logger.info if self._models_phase == "ready" else logger.warning
        log("Models %s: %s", self._models_phase, status)

    # -------------------------------------------------------------- health

    def _has_signal(self, now: float) -> bool:
        return self._got_frame and (now - self._last_frame_at) <= NO_SIGNAL_AFTER_S

    def health(self) -> Dict[str, str]:
        now = time.perf_counter()
        if self._switching:
            camera = "switching"
        elif self._camera_phase != "ready":
            camera = self._camera_phase
        elif self._has_signal(now):
            camera = "live"
        elif not self._got_frame and now - self._last_frame_at <= NO_SIGNAL_AFTER_S:
            camera = "starting"
        else:
            camera = "no_signal"

        out = {"camera": camera, "models": self._models_phase}
        if self.engine is not None:
            out.update(self.engine.status())
        else:
            pending = "loading" if self._models_phase == "loading" else "unavailable"
            out.update({"detector": pending, "depth": pending, "faces": pending})
        if self.audio is not None:
            out.update(self.audio.status())
        else:
            out.update({"speech": "unavailable", "sonar": "unavailable"})
        return out

    # --------------------------------------------------------------- controls

    def switch_source(self, source: Any) -> Dict[str, Any]:
        """Open another camera. Blocking (seconds): call it off the event loop."""
        src = parse_source(source)
        stream = self.stream
        if stream is None:
            return {"ok": False, "error": "camera is not ready yet",
                    "active_source": None, "source_label": "No Camera"}
        if not self._switch_lock.acquire(blocking=False):
            return {"ok": False, "error": "a camera switch is already in progress",
                    "active_source": stream.active_source, "source_label": stream.source_label}
        try:
            self._switching = True
            ok = bool(stream.switch_source(src))
            self._got_frame = False
            self._last_frame_at = time.perf_counter()
            if self.engine is not None:
                self.engine.reset_tracking()
            if self.audio is not None:
                self.audio.clear()
        finally:
            self._switching = False
            self._switch_lock.release()
        return {
            "ok": ok,
            "error": None if ok else f"could not open {src!r}; kept {stream.source_label}",
            "active_source": stream.active_source,
            "source_label": stream.source_label,
        }

    def set_view_mode(self, mode: Any) -> str:
        parsed = parse_view_mode(mode)
        with self._lock:
            self.view_mode = parsed
        return parsed

    def set_audio_enabled(self, enabled: bool) -> bool:
        with self._lock:
            self.audio_enabled = bool(enabled)
            audio_on = self.audio_enabled
        if not audio_on and self.audio is not None:
            # Muting is immediate: sounds already waiting are dropped too.
            self.audio.clear()
        return audio_on

    def test_audio(self) -> Dict[str, Any]:
        """Play the test sentence and pings (works even while muted)."""
        if self.audio is None or not hasattr(self.audio, "test_audio"):
            return {"ok": False, "message": "audio is not ready"}
        self.audio.test_audio()
        status = self.audio.status()
        if status.get("speech") not in ("ready", "speaking"):
            return {"ok": False, "message": f"speech is {status.get('speech')}; only sonar will play"}
        return {"ok": True, "message": "Audio test playing"}

    # ----------------------------------------------------------------- faces

    def enroll_face(self, name: Any) -> Dict[str, Any]:
        """Save the person in front of the camera as NAME. Blocking: off the loop."""
        from basira.face_engine import EnrollError, person_key

        try:
            person_key(name)
        except EnrollError as exc:
            return {"ok": False, "message": str(exc)}
        engine = self.engine
        registry = getattr(engine, "face_registry", None) if engine is not None else None
        if registry is None or not getattr(registry, "model_ready", False):
            reason = engine.face_reason() if engine is not None else "models are still loading"
            return {"ok": False, "message": f"face recognition unavailable: {reason}"}
        frame, dets = self._last_frame, list(self._last_detections)
        if frame is None:
            return {"ok": False, "message": "no camera picture yet"}
        if not self._busy_lock.acquire(blocking=False):
            return {"ok": False, "message": "an enrolment is already running"}
        try:
            crop = _person_crop(frame, dets, self._priority_id)
            result = registry.enroll(name, crop)
            engine.ensure_face_worker()
            return {"ok": True, "message": f"Enrolled {result['name']} ({result['photos']} photo(s))"}
        except EnrollError as exc:
            return {"ok": False, "message": str(exc)}
        finally:
            self._busy_lock.release()

    # ----------------------------------------------------------- calibration

    def calibration_capture(self, real_m: float) -> Dict[str, Any]:
        engine = self.engine
        if engine is None or not hasattr(engine, "calibration_target"):
            return {"ok": False, "message": "models are still loading"}
        target = engine.calibration_target()
        if target is None:
            return {"ok": False, "message": "no steady tracked object yet: stand still in view for 2 s"}
        points = self._calib_session.add(target["raw_m"], real_m)
        warn = " (box cut off by the picture edge; step back if you can)" if target["clipped"] else ""
        return {"ok": True, "points": len(points),
                "message": f"Captured {target['label']} at {real_m:.2f} m "
                           f"(raw {target['raw_m']:.2f}){warn}"}

    def calibration_save(self) -> Dict[str, Any]:
        engine = self.engine
        points = self._calib_session.snapshot()
        if engine is None:
            return {"ok": False, "message": "models are still loading"}
        if not points:
            return {"ok": False, "message": "capture at least one distance first"}
        try:
            cal = calib.Calibration.fit(points)
        except ValueError as exc:
            return {"ok": False, "message": str(exc)}
        calib.save(cal)
        engine.set_calibration(cal)
        self._calib_session.clear()
        err = cal.describe()["max_error_m"]
        return {"ok": True, "message": f"Calibration saved ({len(points)} point(s), "
                                       f"largest error {err:.2f} m)"}

    def calibration_reset(self) -> Dict[str, Any]:
        self._calib_session.clear()
        calib.delete()
        if self.engine is not None and hasattr(self.engine, "set_calibration"):
            self.engine.set_calibration(calib.Calibration())
        return {"ok": True, "message": "Distance calibration reset to the defaults"}

    def describe_scene(self) -> Dict[str, Any]:
        if self.engine is None:
            return {"path_status": "LOADING", "summary": "Models are still loading."}
        scene = self.engine.describe_scene()
        with self._lock:
            audio_on = self.audio_enabled
        if audio_on and self.audio is not None:
            self.audio.announce_scene(scene["summary"])
        return scene

    def get_jpeg(self) -> Tuple[int, Optional[bytes]]:
        with self._lock:
            return self._jpeg_seq, self._jpeg

    def get_telemetry(self) -> Dict[str, Any]:
        with self._lock:
            return dict(self._telemetry)

    # ------------------------------------------------------------ frame loop

    def _pipeline_loop(self) -> None:
        """Run the per-frame pipeline; one bad frame never stops the loop."""
        last_error_log = 0.0
        suppressed = 0
        while not self._stop.is_set():
            try:
                self._step()
            except Exception:
                now = time.perf_counter()
                if now - last_error_log >= ERROR_LOG_INTERVAL_S:
                    extra = f" ({suppressed} similar errors hidden)" if suppressed else ""
                    logger.exception("Pipeline error; skipping this frame%s", extra)
                    last_error_log = now
                    suppressed = 0
                else:
                    suppressed += 1
                time.sleep(0.05)

    def _step(self) -> None:
        stream = self.stream
        if stream is None:
            if self._camera_phase == "failed":
                self._publish_card(("camera_failed",), ["CAMERA SUBSYSTEM FAILED", "See the console log"],
                                   _DANGER, "NO SIGNAL", "Camera failed to start")
            else:
                self._publish_card(("starting",), ["STARTING", "Opening camera..."],
                                   _ACCENT, "STARTING", "Starting up")
            time.sleep(0.05)
            return

        # Waits for a frame we have not processed yet: the same picture is
        # never analysed twice when the pipeline is faster than the camera.
        seq, frame = stream.read_latest(self._last_seq, timeout=0.1)
        now = time.perf_counter()
        if frame is None:
            if self._switching:
                self._publish_card(("switching",), ["SWITCHING CAMERA", "Opening the new source..."],
                                   _ACCENT, "NO SIGNAL", "Switching camera")
            elif not self._has_signal(now) and now - self._last_frame_at > NO_SIGNAL_AFTER_S:
                self._publish_card(("no_signal", stream.source_label),
                                   ["NO CAMERA SIGNAL", f"Source: {stream.source_label}",
                                    "Pick a camera at the top of the page"],
                                   _WARN, "NO SIGNAL", "No camera signal")
            return

        self._last_seq = seq
        self._last_frame = frame
        self._last_frame_at = now
        self._got_frame = True
        self._card_key = None

        with self._lock:
            mode = self.view_mode
            audio_on = self.audio_enabled

        engine = self.engine
        if engine is None:
            text = ("AI models failed to load - video only" if self._models_phase == "failed"
                    else "Loading AI models - guidance starts when ready")
            self._publish_frame(
                draw_banner(frame, text),
                self._base_telemetry(
                    path_status="LOADING" if self._models_phase == "loading" else "NO GUIDANCE",
                    alert=text, summary=text, mode=mode, audio_on=audio_on,
                ),
            )
            return

        result = engine.process_frame(frame)
        self._last_detections = result.detections

        from basira.audio_guidance import alert_for, sticky_priority

        # One target for the alert text, the radar ring and the voice.
        target = sticky_priority(result.detections, self._priority_id)
        self._priority_id = target.track_id if target is not None else None
        if not audio_on:
            alert_text = "Audio muted"
        elif target is None:
            alert_text = "Path clear" if result.detections else "No nearby obstacles"
        else:
            alert_text = alert_for(target)
        if audio_on and self.audio is not None and target is not None:
            self.audio.update_detections(result.detections, priority=target)

        scene = engine.describe_scene(result.detections)

        overlay = self._overlay or _default_overlay
        if mode == "depth":
            display = result.depth_heatmap
        elif mode == "split":
            display = cv2.resize(np.hstack([overlay(frame, result), result.depth_heatmap]), (1280, 360))
        else:
            display = overlay(frame, result)

        telemetry = self._base_telemetry(
            path_status=scene["path_status"], alert=alert_text, summary=scene["summary"],
            mode=mode, audio_on=audio_on,
        )
        telemetry["detections"] = [detection_to_dict(d) for d in result.detections]
        telemetry["metrics"] = {**result.metrics, "camera_fps": round(stream.fps, 1)}
        telemetry["sectors"] = scene["sectors"]
        telemetry["priority_track_id"] = target.track_id if target is not None else None
        self._publish_frame(display, telemetry)

    # ------------------------------------------------------------ publishing

    def _base_telemetry(self, path_status: str, alert: str, summary: str,
                        mode: Optional[str] = None, audio_on: Optional[bool] = None) -> Dict[str, Any]:
        stream = self.stream
        mode = self.view_mode if mode is None else mode
        audio_on = self.audio_enabled if audio_on is None else audio_on
        return {
            "version": __version__,
            "detections": [],
            "metrics": {"inference_ms": 0.0, "proc_fps": 0.0,
                        "camera_fps": round(stream.fps, 1) if stream is not None else 0.0,
                        "active_tracks": 0},
            "active_source": stream.active_source if stream is not None else None,
            "source_label": stream.source_label if stream is not None else "No Camera",
            "view_mode": mode,
            "depth_enabled": mode in ("depth", "split"),
            "audio_enabled": audio_on,
            "latest_alert": alert,
            "path_status": path_status,
            "scene_summary": summary,
            "sectors": {"left": 0, "center": 0, "right": 0},
            "priority_track_id": None,
            "health": self.health(),
            "diagnostics": self._diagnostics(),
        }

    def _diagnostics(self) -> Dict[str, Any]:
        """Reasons and details behind the health chips."""
        engine, audio = self.engine, self.audio
        reasons: Dict[str, str] = {}
        out: Dict[str, Any] = {"reasons": reasons}
        if engine is not None:
            if hasattr(engine, "face_reason"):
                reasons["faces"] = engine.face_reason()
            registry = getattr(engine, "face_registry", None)
            out["people"] = registry.people() if registry is not None and hasattr(registry, "people") else []
            cal = getattr(engine, "calibration", None)
            if cal is not None:
                info = cal.describe()
                info["pending"] = [{"raw_m": round(x, 2), "real_m": round(y, 2)}
                                   for x, y in self._calib_session.snapshot()]
                target = engine.calibration_target() if hasattr(engine, "calibration_target") else None
                info["target"] = target
                out["calibration"] = info
        if audio is not None and hasattr(audio, "details"):
            details = audio.details()
            out["audio"] = details
            if details.get("last_error"):
                reasons["speech"] = details["last_error"]
        return out

    def _publish_frame(self, display: np.ndarray, telemetry: Dict[str, Any]) -> None:
        ok, buf = cv2.imencode(".jpg", display, [cv2.IMWRITE_JPEG_QUALITY, 80])
        with self._lock:
            if ok:
                self._jpeg = buf.tobytes()
                self._jpeg_seq += 1
            self._telemetry_seq += 1
            telemetry["seq"] = self._telemetry_seq
            self._telemetry = telemetry

    def _publish_card(self, key: Tuple[str, ...], lines: List[str], color: Tuple[int, int, int],
                      path_status: str, alert: str) -> None:
        """Show a status card; re-render the picture only when the state changes."""
        telemetry = self._base_telemetry(path_status=path_status, alert=alert, summary=alert)
        jpeg = render_card(lines, color) if key != self._card_key else None
        with self._lock:
            if jpeg is not None:
                self._jpeg = jpeg
                self._jpeg_seq += 1
                self._card_key = key
            self._telemetry_seq += 1
            telemetry["seq"] = self._telemetry_seq
            self._telemetry = telemetry


def _person_crop(frame: np.ndarray, detections: List[Any], prefer_id: Optional[int]) -> np.ndarray:
    """The person to enrol: the priority person, else the biggest person box,
    else the whole picture (the largest face in it is used)."""
    people = [d for d in detections if getattr(d, "label", "") == "person"]
    if not people:
        return frame.copy()
    chosen = next((d for d in people if d.track_id == prefer_id), None)
    if chosen is None:
        chosen = max(people, key=lambda d: (d.bbox[2] - d.bbox[0]) * (d.bbox[3] - d.bbox[1]))
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = chosen.bbox
    pad_x, pad_y = int((x2 - x1) * 0.2), int((y2 - y1) * 0.1)
    crop = frame[max(0, y1 - pad_y):min(h, y2 + pad_y), max(0, x1 - pad_x):min(w, x2 + pad_x)]
    return crop.copy() if crop.size else frame.copy()


def _default_overlay(frame: np.ndarray, result: Any) -> np.ndarray:
    from basira.spatial_engine import draw_debug_overlay

    return draw_debug_overlay(frame, result)
