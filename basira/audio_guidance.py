"""Spatial audio guidance (stereo sonar + offline English speech) for Basira-Net.

Try it without a camera:  python -m basira.audio_guidance

Three parts:
  AlertPolicy    decides WHAT to say and WHEN (pure logic, unit-tested):
                 speak on events (new hazard, becomes high threat, starts
                 approaching, changes side, gets a level closer) and repeat
                 only as a reminder per threat level, instead of a blanket
                 "one alert per N seconds" rule.
  speech thread  says it. On Windows it drives the SAPI voice directly,
                 asynchronously, so speech can be interrupted by a more
                 urgent alert or by Mute, and a stuck voice is detected and
                 re-created (self-healing).
  sonar thread   plays stereo pings, independent of speech.

Why not pyttsx3 on Windows: with pyttsx3 2.99 on a worker thread, the first
runAndWait() speaks and every later call returns at once without a sound
(reproduced: 3.4 s, then 0.08 s per sentence). That is the "speaks once at
startup, then silent" bug. pyttsx3 is still used on other systems, with a
fresh engine per sentence.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import heapq
import io
import itertools
import logging
import math
import sys
import threading
import time
from typing import Any, Callable, Dict, Iterable, List, Optional
import wave

import numpy as np

from basira import rules

try:
    import winsound
except ImportError:  # Non-Windows fallback: sonar is silent, speech still works
    winsound = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

# How long a queued sound stays worth playing. Anything older is skipped
# instead of being played late, when it no longer matches the scene.
SONAR_MAX_AGE_S = 0.4
ALERT_MAX_AGE_S = 2.5
SCENE_MAX_AGE_S = 10.0

# Alert policy timing.
MIN_GAP_S = 1.5            # between two non-urgent alerts
URGENT_MIN_GAP_S = 0.6     # an urgent alert may follow this soon
REMINDER_S = {"high": 4.0, "near": 6.0, "low": 10.0}
KNOWN_PERSON_REMINDER_FACTOR = 2.0
PRIORITY_STICKINESS = 1.25  # a new target must be this much riskier to take over

# Speech watchdog: a sentence taking longer than this is considered stuck.
SPEECH_TIMEOUT_BASE_S = 6.0
SPEECH_TIMEOUT_PER_CHAR_S = 0.12

# Cooldown entries for tracks not heard from in this long are removed.
COOLDOWN_RETENTION_S = 60.0

_THREAT_RANK = {"low": 0, "near": 1, "high": 2}


def _field(det: Any, name: str, default: Any = None) -> Any:
    if isinstance(det, dict):
        return det.get(name, default)
    return getattr(det, name, default)


def _threat_of(det: Any) -> str:
    threat = _field(det, "threat")
    if threat in _THREAT_RANK:
        return str(threat)
    angle = float(_field(det, "angle_deg", 0.0) or 0.0)
    sector = str(_field(det, "sector", "") or rules.classify_sector(angle))
    return rules.threat_level(sector, float(_field(det, "distance_m", 99.0)),
                              float(_field(det, "velocity_mps", 0.0) or 0.0))


# Backward-compatible names (the rules now live in basira.rules).
detection_risk = rules.risk_score


def pick_priority_detection(
    detections: Iterable[Any], max_distance_m: float = rules.ALERT_DISTANCE_M
) -> Optional[Any]:
    """The most urgent detection within range; see rules.pick_priority."""
    return rules.pick_priority(detections, max_distance_m)


def format_english_alert(
    label: str,
    distance_m: float,
    velocity_mps: float,
    angle_deg: float,
    person_name: str = "",
    person_role: str = "",
    sector: Optional[str] = None,
) -> str:
    """Build a concise English navigation warning.

    Pass the snapped spoken distance (rules.speech_distance) and the
    detection's sector so the words match the screen exactly.
    """
    subject = rules.subject_name(label, person_name, person_role)
    action = "approaching" if rules.is_approaching(velocity_mps) else "detected"
    if sector in ("left", "center", "right"):
        direction = {"left": "from the left", "right": "from the right"}.get(sector, "ahead")
    else:
        direction = rules.direction_phrase(angle_deg)
    return f"Caution, {subject} {action} {direction} at {rules.spoken_distance(distance_m)}"


def alert_for(det: Any) -> str:
    """The alert sentence for one detection (shown and spoken alike)."""
    return format_english_alert(
        str(_field(det, "label", "object")),
        rules.speech_distance(det),
        float(_field(det, "velocity_mps", 0.0) or 0.0),
        float(_field(det, "angle_deg", 0.0) or 0.0),
        str(_field(det, "person_name", "") or ""),
        str(_field(det, "person_role", "") or ""),
        sector=_field(det, "sector"),
    )


def sticky_priority(detections: List[Any], previous_id: Optional[int],
                    max_distance_m: float = rules.ALERT_DISTANCE_M) -> Optional[Any]:
    """rules.pick_priority, but the current target is kept unless another
    is clearly riskier, so two similar objects do not swap every frame."""
    best = rules.pick_priority(detections, max_distance_m)
    if best is None or previous_id is None or _field(best, "track_id") == previous_id:
        return best
    for det in detections:
        if _field(det, "track_id") == previous_id and float(_field(det, "distance_m", 99)) <= max_distance_m:
            risk = lambda d: rules.risk_score(float(_field(d, "distance_m")),  # noqa: E731
                                              float(_field(d, "velocity_mps", 0.0) or 0.0))
            if risk(best) < risk(det) * PRIORITY_STICKINESS:
                return det
    return best


@dataclass
class Alert:
    text: str
    urgent: bool
    reason: str      # new | escalation | approaching | moved | closer | reminder
    track_id: int


@dataclass
class _Spoken:
    level: float
    sector: str
    threat: str
    motion: str
    at: float


class AlertPolicy:
    """Event-driven decision of when to speak (no threads, no audio)."""

    def __init__(self, min_gap_s: float = MIN_GAP_S, urgent_min_gap_s: float = URGENT_MIN_GAP_S,
                 reminder_s: Optional[Dict[str, float]] = None) -> None:
        self.min_gap_s = min_gap_s
        self.urgent_min_gap_s = urgent_min_gap_s
        self.reminder_s = dict(REMINDER_S if reminder_s is None else reminder_s)
        self._spoken: Dict[int, _Spoken] = {}
        self._last_any = -1e9
        self._last_prune = 0.0

    def reset(self) -> None:
        self._spoken.clear()
        self._last_any = -1e9

    def decide(self, det: Any, now: float) -> Optional[Alert]:
        """Given the current priority detection, return an Alert or None."""
        track_id = int(_field(det, "track_id", -1))
        if track_id < 0:
            return None  # not tracked yet: sonar only, no words
        self._prune(now)
        level = rules.speech_distance(det)
        sector = str(_field(det, "sector", "") or "center")
        threat = _threat_of(det)
        motion = str(_field(det, "motion_intent", "") or
                     rules.motion_intent(float(_field(det, "velocity_mps", 0.0) or 0.0)))
        prev = self._spoken.get(track_id)

        reason, urgent = None, False
        if prev is None:
            reason, urgent = "new", threat == "high"
        elif _THREAT_RANK[threat] > _THREAT_RANK.get(prev.threat, 0):
            reason, urgent = "escalation", threat == "high"
        elif motion == "APPROACHING" and prev.motion != "APPROACHING":
            reason, urgent = "approaching", True
        elif sector != prev.sector:
            reason = "moved"
        elif level < prev.level:
            reason, urgent = "closer", threat == "high"
        else:
            wait = self.reminder_s.get(threat, 10.0)
            name = str(_field(det, "person_name", "") or "")
            if name and name != "Unknown":
                wait *= KNOWN_PERSON_REMINDER_FACTOR
            if now - prev.at >= wait:
                reason = "reminder"
        if reason is None:
            return None

        gap = self.urgent_min_gap_s if urgent else self.min_gap_s
        if now - self._last_any < gap:
            return None  # the event stays pending: it is compared to what was SPOKEN
        self._spoken[track_id] = _Spoken(level, sector, threat, motion, now)
        self._last_any = now
        return Alert(alert_for(det), urgent, reason, track_id)

    def _prune(self, now: float) -> None:
        if now - self._last_prune < 10.0:
            return
        self._last_prune = now
        for key in [k for k, s in self._spoken.items() if now - s.at > COOLDOWN_RETENTION_S]:
            del self._spoken[key]


def synthesize_sonar_pulse(
    angle_deg: float,
    distance_m: float,
    fov_half_deg: float = rules.HALF_FOV_DEG,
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
    stereo = np.column_stack([mono * math.cos(theta), mono * math.sin(theta)])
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
    priority: float  # lower plays first
    seq: int
    kind: str = field(compare=False)  # "sonar" or "speech"
    payload: Dict[str, Any] = field(compare=False)
    created: float = field(compare=False, default=0.0)
    max_age_s: float = field(compare=False, default=ALERT_MAX_AGE_S)


class _AudioQueue:
    """Small priority queue that drops stale sounds instead of playing them late.

    - At most one sonar ping waits at a time (a newer ping replaces it).
    - When full, the least important task is dropped to make room for a more
      important one, so an on-demand scene description is never lost.
    """

    def __init__(self, maxsize: int = 32) -> None:
        self._maxsize = maxsize
        self._heap: List[_AudioTask] = []
        self._cond = threading.Condition()

    def put(self, task: _AudioTask) -> bool:
        with self._cond:
            if task.kind == "sonar":
                self._heap = [t for t in self._heap if t.kind != "sonar"]
                heapq.heapify(self._heap)
            if len(self._heap) >= self._maxsize:
                worst = max(self._heap)
                if task < worst:
                    self._heap.remove(worst)
                    heapq.heapify(self._heap)
                else:
                    return False
            heapq.heappush(self._heap, task)
            self._cond.notify()
            return True

    def get(self, timeout: float) -> Optional[_AudioTask]:
        """Return the next task that is still fresh, or None after timeout."""
        deadline = time.perf_counter() + timeout
        with self._cond:
            while True:
                while self._heap:
                    task = heapq.heappop(self._heap)
                    if time.perf_counter() - task.created <= task.max_age_s:
                        return task
                remaining = deadline - time.perf_counter()
                if remaining <= 0:
                    return None
                self._cond.wait(remaining)

    def peek_priority(self) -> Optional[float]:
        with self._cond:
            return self._heap[0].priority if self._heap else None

    def clear(self) -> None:
        with self._cond:
            self._heap.clear()

    def __len__(self) -> int:
        with self._cond:
            return len(self._heap)


# --------------------------------------------------------------- speakers
# A speaker is created and used on the speech thread only.
#   start(text)  begin speaking (may return before the sentence ends)
#   wait(ms)     True when finished
#   cancel()     stop at once
#   close()


class SapiSpeaker:
    """Windows SAPI voice via COM, asynchronous and interruptible."""

    name = "sapi"
    _ASYNC, _PURGE = 1, 2

    def __init__(self) -> None:
        import comtypes
        import comtypes.client

        comtypes.CoInitialize()
        self._comtypes = comtypes
        self._voice = comtypes.client.CreateObject("SAPI.SpVoice")
        voices = self._voice.GetVoices()
        if voices.Count == 0:
            raise RuntimeError("no SAPI voice installed")
        for i in range(voices.Count):
            desc = str(voices.Item(i).GetDescription()).lower()
            if "english" in desc:
                self._voice.Voice = voices.Item(i)
                break
        self._voice.Rate = 1
        self.voice_name = str(self._voice.Voice.GetDescription())

    def start(self, text: str) -> None:
        self._voice.Speak(text, self._ASYNC | self._PURGE)

    def wait(self, ms: int) -> bool:
        return bool(self._voice.WaitUntilDone(int(ms)))

    def cancel(self) -> None:
        self._voice.Speak("", self._ASYNC | self._PURGE)

    def close(self) -> None:
        try:
            self.cancel()
        finally:
            self._voice = None
            self._comtypes.CoUninitialize()


class Pyttsx3Speaker:
    """Fallback for macOS/Linux: blocking, a fresh engine per sentence."""

    name = "pyttsx3"

    def __init__(self) -> None:
        import pyttsx3

        self._pyttsx3 = pyttsx3
        engine = pyttsx3.init()
        voices = engine.getProperty("voices") or []
        if not voices:
            raise RuntimeError("no TTS voice installed")
        self._voice_id = next((v.id for v in voices
                               if "en" in str(v.id).lower() or "english" in str(v.name).lower()), None)
        self.voice_name = str(self._voice_id or "default")
        engine.stop()

    def start(self, text: str) -> None:
        engine = self._pyttsx3.init()
        engine.setProperty("rate", 175)
        if self._voice_id:
            engine.setProperty("voice", self._voice_id)
        engine.say(text)
        engine.runAndWait()
        engine.stop()

    def wait(self, ms: int) -> bool:
        return True

    def cancel(self) -> None:
        pass

    def close(self) -> None:
        pass


def default_speaker_factory() -> Any:
    if sys.platform == "win32":
        try:
            return SapiSpeaker()
        except Exception as exc:
            logger.warning("SAPI voice unavailable (%s); trying pyttsx3", exc)
    return Pyttsx3Speaker()


class AudioGuidanceEngine:
    """Background spatial sonar and English speech alerts."""

    def __init__(
        self,
        max_alert_distance_m: float = rules.ALERT_DISTANCE_M,
        track_cooldown_s: float = 3.5,     # unused since v0.4 (see AlertPolicy); kept for callers
        category_cooldown_s: float = 2.0,  # unused since v0.4
        fov_half_deg: float = rules.HALF_FOV_DEG,
        enable_tts: bool = True,
        enable_sonar: bool = True,
        speaker_factory: Optional[Callable[[], Any]] = None,
        policy: Optional[AlertPolicy] = None,
    ) -> None:
        self.max_alert_distance_m = float(max_alert_distance_m)
        self.fov_half_deg = float(fov_half_deg)
        self.enable_tts = bool(enable_tts)
        self.enable_sonar = bool(enable_sonar)
        self.policy = policy or AlertPolicy()
        self._speaker_factory = speaker_factory or default_speaker_factory

        self._speech_q = _AudioQueue(maxsize=16)
        self._sonar_q = _AudioQueue(maxsize=2)
        self._seq = itertools.count()
        self._stop_event = threading.Event()
        self._cancel_event = threading.Event()
        self._state_lock = threading.Lock()
        self._last_sonar_time: float = 0.0

        # Status, read by the dashboard.
        self._speech_status: str = "loading" if self.enable_tts else "off"
        self.voice_name = ""
        self.spoken_count = 0
        self.last_spoken = ""
        self.last_spoken_at: Optional[float] = None  # time.time()
        self.last_error = ""
        self.recoveries = 0
        self._speaking = False

        self._speech_thread = threading.Thread(target=self._speech_loop, daemon=True,
                                               name="BasiraSpeech")
        self._sonar_thread = threading.Thread(target=self._sonar_loop, daemon=True,
                                              name="BasiraSonar")
        self._speech_thread.start()
        self._sonar_thread.start()

    # ------------------------------------------------------------- status

    def status(self) -> Dict[str, str]:
        """What audio can actually be heard, for the dashboard's health chips."""
        if not self.enable_sonar:
            sonar = "off"
        else:
            sonar = "ready" if winsound is not None else "unavailable"
        speech = self._speech_status
        if speech == "ready" and self._speaking:
            speech = "speaking"
        return {"speech": speech, "sonar": sonar}

    def details(self) -> Dict[str, Any]:
        """Audio diagnostics for the dashboard's audio panel."""
        return {
            "voice": self.voice_name,
            "spoken_count": self.spoken_count,
            "last_spoken": self.last_spoken,
            "last_spoken_at": self.last_spoken_at,
            "last_error": self.last_error,
            "recoveries": self.recoveries,
            "queued": len(self._speech_q),
        }

    # ------------------------------------------------------------- inputs

    def update_detections(self, detections: Iterable[Any], timestamp: Optional[float] = None,
                          priority: Any = None) -> Optional[Alert]:
        """Queue sonar for the priority target and speech when an event happens.

        `priority` is the target chosen by the pipeline (same one the screen
        shows); when omitted it is chosen here with rules.pick_priority.
        Returns the Alert that was queued, if any.
        """
        now = float(timestamp) if timestamp is not None else time.perf_counter()
        best = priority if priority is not None else rules.pick_priority(
            list(detections), self.max_alert_distance_m)
        if best is None or float(_field(best, "distance_m", 99.0)) > self.max_alert_distance_m:
            return None

        dist_m = float(_field(best, "distance_m"))
        angle = float(_field(best, "angle_deg", 0.0) or 0.0)
        risk = rules.risk_score(dist_m, float(_field(best, "velocity_mps", 0.0) or 0.0))

        with self._state_lock:
            # Sonar spacing scales with proximity (0.25 s close -> 1.1 s far).
            interval = float(np.clip(0.25 + (dist_m / self.max_alert_distance_m) * 0.85, 0.25, 1.1))
            if self.enable_sonar and now - self._last_sonar_time >= interval:
                self._last_sonar_time = now
                self._put(self._sonar_q, -risk, "sonar",
                          {"angle_deg": angle, "distance_m": dist_m}, SONAR_MAX_AGE_S)

            if not self.enable_tts:
                return None
            alert = self.policy.decide(best, now)
        if alert is None:
            return None
        # Urgent alerts sort first and interrupt a less urgent sentence.
        self._put(self._speech_q, (-50.0 if alert.urgent else 0.0) - risk, "speech",
                  {"text": alert.text, "urgent": alert.urgent}, ALERT_MAX_AGE_S)
        return alert

    def announce_scene(self, scene_summary: str) -> None:
        """Enqueue an on-demand English scene description without blocking."""
        if not self.enable_tts or not scene_summary:
            return
        self._put(self._speech_q, -100.0, "speech",
                  {"text": scene_summary, "urgent": True}, SCENE_MAX_AGE_S)

    def test_audio(self) -> None:
        """Speak a test sentence and ping left, centre and right."""
        # The sonar queue keeps one ping at a time; space them on a helper thread.
        threading.Thread(target=self._test_pings, daemon=True).start()
        self._put(self._speech_q, -200.0, "speech",
                  {"text": "Audio test. Basira-Net speech is working.", "urgent": True},
                  SCENE_MAX_AGE_S)

    def _test_pings(self) -> None:
        for angle in (-30.0, 0.0, 30.0):
            self._put(self._sonar_q, 0.0, "sonar", {"angle_deg": angle, "distance_m": 2.0}, 1.0)
            time.sleep(0.35)

    def clear(self) -> None:
        """Drop every waiting sound and stop the current sentence (mute / camera switch)."""
        self._speech_q.clear()
        self._sonar_q.clear()
        self._cancel_event.set()
        with self._state_lock:
            self.policy.reset()

    def _put(self, q: _AudioQueue, priority: float, kind: str, payload: Dict[str, Any],
             max_age_s: float) -> None:
        task = _AudioTask(priority=priority, seq=next(self._seq), kind=kind, payload=payload,
                          created=time.perf_counter(), max_age_s=max_age_s)
        if not q.put(task):
            logger.debug("Audio queue full; dropped %s task", kind)

    # ------------------------------------------------------------- workers

    def _sonar_loop(self) -> None:
        while not self._stop_event.is_set():
            task = self._sonar_q.get(timeout=0.1)
            if task is None or winsound is None:
                continue
            try:
                wav = synthesize_sonar_pulse(task.payload["angle_deg"], task.payload["distance_m"],
                                             fov_half_deg=self.fov_half_deg)
                winsound.PlaySound(wav, winsound.SND_MEMORY)
            except Exception as exc:
                logger.warning("Sonar playback error: %s", exc)

    def _open_speaker(self) -> Any:
        try:
            speaker = self._speaker_factory()
            self.voice_name = str(getattr(speaker, "voice_name", ""))
            self._speech_status = "ready"
            logger.info("Speech ready (%s: %s)", getattr(speaker, "name", "?"), self.voice_name)
            return speaker
        except Exception as exc:
            self._speech_status = "unavailable"
            self.last_error = f"no speech voice: {exc}"
            logger.warning("Speech unavailable (%s); sonar only", exc)
            return None

    def _speech_loop(self) -> None:
        if not self.enable_tts:
            return
        speaker = self._open_speaker()
        retry_at = 0.0
        while not self._stop_event.is_set():
            if speaker is None:
                # Self-healing: keep trying to get a voice back.
                if time.perf_counter() >= retry_at:
                    speaker = self._open_speaker()
                    retry_at = time.perf_counter() + 10.0
                if speaker is None:
                    self._speech_q.get(timeout=0.2)  # drop speech while there is no voice
                    continue
            task = self._speech_q.get(timeout=0.1)
            if task is None:
                self._cancel_event.clear()
                continue
            self._cancel_event.clear()
            ok = self._say(speaker, task)
            if not ok:
                self.recoveries += 1
                logger.warning("Speech voice stuck or failed; re-creating it (%d)", self.recoveries)
                try:
                    speaker.close()
                except Exception:
                    pass
                self._speech_status = "recovering"
                speaker = self._open_speaker()
                retry_at = time.perf_counter() + 10.0
        if speaker is not None:
            try:
                speaker.close()
            except Exception:
                pass

    def _say(self, speaker: Any, task: _AudioTask) -> bool:
        """Speak one sentence; False when the voice must be re-created."""
        text = str(task.payload["text"])
        limit = SPEECH_TIMEOUT_BASE_S + SPEECH_TIMEOUT_PER_CHAR_S * len(text)
        started = time.perf_counter()
        self._speaking = True
        try:
            speaker.start(text)
            self.spoken_count += 1
            self.last_spoken = text
            self.last_spoken_at = time.time()
            while not speaker.wait(50):
                if self._stop_event.is_set() or self._cancel_event.is_set():
                    speaker.cancel()
                    return True
                head = self._speech_q.peek_priority()
                if head is not None and head < task.priority and head <= -50.0:
                    speaker.cancel()  # a more urgent alert is waiting
                    return True
                if time.perf_counter() - started > limit:
                    self.last_error = f"speech timed out after {limit:.0f} s"
                    return False
            return True
        except Exception as exc:
            self.last_error = f"speech error: {exc}"
            logger.warning("Speech error: %s", exc)
            return False
        finally:
            self._speaking = False

    def stop(self) -> None:
        """Stop the audio threads."""
        self._stop_event.set()
        self.clear()
        for th in (self._speech_thread, self._sonar_thread):
            if th.is_alive() and threading.current_thread() is not th:
                th.join(timeout=2.0)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")

    audio = AudioGuidanceEngine()
    samples = [
        {"track_id": 1, "label": "person", "distance_m": 2.0, "velocity_mps": -0.8, "angle_deg": -30.0},
        {"track_id": 2, "label": "car", "distance_m": 3.0, "velocity_mps": -1.2, "angle_deg": 30.0},
        {"track_id": 3, "label": "chair", "distance_m": 1.2, "velocity_mps": -0.4, "angle_deg": 0.0},
    ]
    try:
        for sample in samples:
            print("Simulating:", sample)
            audio.update_detections([sample])
            time.sleep(4.0)
        print("Spoken:", audio.details())
    finally:
        audio.stop()
        print("AudioGuidanceEngine stopped.")


if __name__ == "__main__":
    main()
