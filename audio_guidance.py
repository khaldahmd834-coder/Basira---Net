"""Spatial audio guidance (stereo sonar + offline Arabic TTS) for Basira-Net."""

from __future__ import annotations

from dataclasses import dataclass, field
import io
import itertools
import logging
import math
import queue
import threading
import time
from typing import Any, Dict, Iterable, Optional, Tuple
import wave

import numpy as np

try:
    import winsound
except ImportError:  # Non-Windows fallback
    winsound = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

ARABIC_LABELS: Dict[str, str] = {
    "person": "شخص",
    "car": "سيارة",
    "bicycle": "دراجة",
    "motorcycle": "دراجة نارية",
    "bus": "حافلة",
    "truck": "شاحنة",
    "chair": "كرسي",
    "couch": "أريكة",
    "dining table": "طاولة",
    "door": "باب",
    "dog": "كلب",
    "cat": "قطة",
}


def _extract_detection(det: Any) -> Tuple[int, str, float, float, float]:
    """Extract (track_id, label, distance_m, velocity_mps, angle_deg)."""
    if isinstance(det, dict):
        return (
            int(det["track_id"]),
            str(det["label"]),
            float(det["distance_m"]),
            float(det.get("velocity_mps", 0.0)),
            float(det.get("angle_deg", 0.0)),
        )
    return (
        int(det.track_id),
        str(det.label),
        float(det.distance_m),
        float(getattr(det, "velocity_mps", 0.0)),
        float(getattr(det, "angle_deg", 0.0)),
    )


def _format_arabic_distance(distance_m: float) -> str:
    if distance_m < 1.0:
        return "أقل من متر"
    rounded = int(round(distance_m))
    if rounded == 1:
        return "متر واحد"
    if rounded == 2:
        return "مترين"
    if 3 <= rounded <= 10:
        return f"{rounded} أمتار"
    return f"{rounded} متراً"


def _format_arabic_direction(angle_deg: float) -> str:
    if angle_deg <= -10.0:
        return "من اليسار"
    if angle_deg >= 10.0:
        return "من اليمين"
    return "أمامك"


def format_english_alert(
    label: str,
    distance_m: float,
    velocity_mps: float,
    angle_deg: float,
    person_name: str = "",
    person_role: str = "",
) -> str:
    """Build a concise English navigation warning."""
    if angle_deg <= -10.0:
        direction = "from the left"
    elif angle_deg >= 10.0:
        direction = "from the right"
    else:
        direction = "ahead"

    subject = (
        f"{person_role} {person_name}".strip()
        if person_name and person_name != "Unknown"
        else label
    )
    action = "approaching" if velocity_mps < -0.25 else "detected"
    dist_str = f"{distance_m:.1f} meters" if distance_m < 2.0 else f"{int(round(distance_m))} meters"
    return f"Caution, {subject} {action} {direction} at {dist_str}"


# Backward-compatible alias for app.py
format_arabic_alert = format_english_alert


def synthesize_sonar_pulse(
    angle_deg: float,
    distance_m: float,
    fov_half_deg: float = 35.0,
    sample_rate: int = 44100,
    duration_s: float = 0.11,
) -> bytes:
    """Synthesize a stereo-panned sonar ping as in-memory WAV bytes."""
    n_samples = int(sample_rate * duration_s)
    t = np.linspace(0.0, duration_s, n_samples, endpoint=False, dtype=np.float32)

    # Higher pitch for closer hazards
    freq = 920.0 if distance_m <= 1.5 else (740.0 if distance_m <= 3.0 else 580.0)
    tone = np.sin(2.0 * math.pi * freq * t)

    # Smooth attack/decay envelope to avoid clicks
    attack = max(1, int(0.015 * sample_rate))
    envelope = np.exp(-18.0 * t).astype(np.float32)
    envelope[:attack] *= np.linspace(0.0, 1.0, attack, dtype=np.float32)
    mono = tone * envelope * 0.45

    # Constant-power stereo panning (-1 = left, +1 = right)
    pan = float(np.clip(angle_deg / max(1.0, fov_half_deg), -1.0, 1.0))
    theta = (pan + 1.0) * (math.pi / 4.0)
    left_gain = math.cos(theta)
    right_gain = math.sin(theta)

    stereo = np.column_stack([mono * left_gain, mono * right_gain])
    pcm16 = np.clip(stereo * 32767.0, -32768, 32767).astype(np.int16)

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue()


@dataclass(order=True)
class _AudioTask:
    priority: float
    seq: int
    kind: str = field(compare=False)  # "sonar" or "speech"
    payload: Dict[str, Any] = field(compare=False)


class AudioGuidanceEngine:
    """Background-threaded spatial audio & Arabic TTS alert engine."""

    def __init__(
        self,
        max_alert_distance_m: float = 5.0,
        track_cooldown_s: float = 3.5,
        category_cooldown_s: float = 2.0,
        fov_half_deg: float = 35.0,
        enable_tts: bool = True,
        enable_sonar: bool = True,
    ) -> None:
        self.max_alert_distance_m = float(max_alert_distance_m)
        self.track_cooldown_s = float(track_cooldown_s)
        self.category_cooldown_s = float(category_cooldown_s)
        self.fov_half_deg = float(fov_half_deg)
        self.enable_tts = bool(enable_tts)
        self.enable_sonar = bool(enable_sonar)

        self._queue: queue.PriorityQueue[_AudioTask] = queue.PriorityQueue(maxsize=32)
        self._seq = itertools.count()
        self._stop_event = threading.Event()
        self._state_lock = threading.Lock()

        self._last_track_alert: Dict[int, float] = {}
        self._last_category_alert: Dict[str, float] = {}
        self._last_person_alert: Dict[str, float] = {}
        self._last_sonar_time: float = 0.0

        self._worker = threading.Thread(
            target=self._worker_loop, daemon=True, name="BasiraAudioWorker"
        )
        self._worker.start()

    def update_detections(
        self, detections: Iterable[Any], timestamp: Optional[float] = None
    ) -> None:
        """Score detections and enqueue prioritized sonar/speech alerts."""
        now = float(timestamp) if timestamp is not None else time.perf_counter()

        best_candidate: Optional[Tuple[float, int, str, float, float, float, str, str]] = None
        for det in detections:
            track_id, label, dist_m, vel_mps, angle_deg = _extract_detection(det)
            if dist_m > self.max_alert_distance_m:
                continue

            p_name = str(det.get("person_name", "") if isinstance(det, dict) else getattr(det, "person_name", ""))
            p_role = str(det.get("person_role", "") if isinstance(det, dict) else getattr(det, "person_role", ""))

            # Higher risk for closer and approaching objects
            approach_bonus = max(0.0, -vel_mps) * 1.5
            risk = (1.0 / max(dist_m, 0.25)) + approach_bonus
            if best_candidate is None or risk > best_candidate[0]:
                best_candidate = (risk, track_id, label, dist_m, vel_mps, angle_deg, p_name, p_role)

        if best_candidate is None:
            return

        risk, track_id, label, dist_m, vel_mps, angle_deg, p_name, p_role = best_candidate

        # Sonar pulse spacing scales with proximity (0.25s close -> 1.1s far)
        sonar_interval = float(np.clip(0.25 + (dist_m / self.max_alert_distance_m) * 0.85, 0.25, 1.1))
        with self._state_lock:
            if self.enable_sonar and (now - self._last_sonar_time >= sonar_interval):
                self._last_sonar_time = now
                self._enqueue(
                    priority=-risk,
                    kind="sonar",
                    payload={"angle_deg": angle_deg, "distance_m": dist_m},
                )

            last_t = self._last_track_alert.get(track_id, -1e9)
            last_c = self._last_category_alert.get(label, -1e9)
            last_p = self._last_person_alert.get(p_name, -1e9) if p_name and p_name != "Unknown" else -1e9
            if (
                self.enable_tts
                and (now - last_t >= self.track_cooldown_s)
                and (now - last_c >= self.category_cooldown_s)
                and (now - last_p >= self.track_cooldown_s * 2.0)
            ):
                self._last_track_alert[track_id] = now
                self._last_category_alert[label] = now
                if p_name and p_name != "Unknown":
                    self._last_person_alert[p_name] = now
                text = format_english_alert(label, dist_m, vel_mps, angle_deg, p_name, p_role)
                self._enqueue(
                    priority=-risk - 1.0,
                    kind="speech",
                    payload={"text": text},
                )

    def announce_scene(self, scene_summary: str) -> None:
        """Enqueue an on-demand English scene description without blocking."""
        if not self.enable_tts or not scene_summary:
            return
        self._enqueue(
            priority=-100.0,
            kind="speech",
            payload={"text": scene_summary},
        )

    def _enqueue(self, priority: float, kind: str, payload: Dict[str, Any]) -> None:
        task = _AudioTask(
            priority=priority,
            seq=next(self._seq),
            kind=kind,
            payload=payload,
        )
        try:
            self._queue.put_nowait(task)
        except queue.Full:
            pass

    def _init_tts(self) -> Tuple[Any, bool]:
        """Initialize pyttsx3 on the worker thread and select an English voice."""
        try:
            import pyttsx3

            engine = pyttsx3.init()
            engine.setProperty("rate", 175)
            voices = engine.getProperty("voices") or []
            english_voice_id = None
            for voice in voices:
                vid = str(getattr(voice, "id", "")).lower()
                vname = str(getattr(voice, "name", "")).lower()
                if "en" in vid or "english" in vname:
                    english_voice_id = voice.id
                    break

            if english_voice_id:
                engine.setProperty("voice", english_voice_id)
                logger.info("Selected English TTS voice: %s", english_voice_id)
                return engine, True
            if voices:
                logger.info("Using default system TTS voice")
                return engine, True

            logger.warning(
                "No TTS voice installed on Windows; falling back to sonar-only mode"
            )
            return None, False
        except Exception as exc:
            logger.warning(
                "pyttsx3 unavailable (%s); falling back to sonar-only mode", exc
            )
            return None, False

    def _worker_loop(self) -> None:
        tts_engine, tts_ready = self._init_tts() if self.enable_tts else (None, False)

        while not self._stop_event.is_set():
            try:
                task = self._queue.get(timeout=0.1)
            except queue.Empty:
                continue

            if task.kind == "sonar":
                wav_bytes = synthesize_sonar_pulse(
                    angle_deg=task.payload["angle_deg"],
                    distance_m=task.payload["distance_m"],
                    fov_half_deg=self.fov_half_deg,
                )
                if winsound is not None:
                    winsound.PlaySound(wav_bytes, winsound.SND_MEMORY)
            elif task.kind == "speech" and tts_ready and tts_engine is not None:
                try:
                    tts_engine.say(task.payload["text"])
                    tts_engine.runAndWait()
                except Exception as exc:
                    logger.warning("TTS playback error: %s", exc)

            self._queue.task_done()

    def stop(self) -> None:
        """Stop the audio worker thread cleanly."""
        self._stop_event.set()
        if self._worker.is_alive() and threading.current_thread() is not self._worker:
            self._worker.join(timeout=2.0)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")

    audio = AudioGuidanceEngine(track_cooldown_s=3.0, category_cooldown_s=2.0)
    samples = [
        {"track_id": 1, "label": "person", "distance_m": 2.0, "velocity_mps": -0.8, "angle_deg": -30.0},
        {"track_id": 2, "label": "car", "distance_m": 3.0, "velocity_mps": -1.2, "angle_deg": 30.0},
        {"track_id": 3, "label": "chair", "distance_m": 1.2, "velocity_mps": -0.4, "angle_deg": 0.0},
    ]

    try:
        for sample in samples:
            print("Simulating:", sample)
            audio.update_detections([sample])
            time.sleep(2.2)
    finally:
        audio.stop()
        print("AudioGuidanceEngine stopped.")
