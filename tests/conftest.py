"""Shared fakes. The tests never need a webcam, PyTorch or downloaded models."""

from __future__ import annotations

from pathlib import Path
import sys
import threading
import time
from typing import Any, List

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from basira.spatial_engine import SpatialDetection, SpatialResult  # noqa: E402


class FakeStream:
    """Delivers numbered synthetic frames, like VideoStream.read_latest."""

    def __init__(self, switch_delay: float = 0.0) -> None:
        self.active_source: Any = 0
        self.source_label = "Fake (0)"
        self.fps = 30.0
        self.has_frames = True
        self.switch_delay = switch_delay
        self.switch_calls = 0
        self._seq = 0
        self._lock = threading.Lock()

    def read_latest(self, after_seq: int, timeout: float = 0.1):
        if not self.has_frames:
            time.sleep(min(timeout, 0.02))
            return after_seq, None
        time.sleep(0.005)
        with self._lock:
            self._seq += 1
            return self._seq, np.zeros((120, 160, 3), np.uint8)

    def switch_source(self, src: Any) -> bool:
        time.sleep(self.switch_delay)
        self.switch_calls += 1
        self.active_source = src
        self.source_label = f"Fake ({src})"
        return True

    def stop(self) -> None:
        pass


class FakeEngine:
    """Returns scripted detections; can raise on chosen frames."""

    def __init__(self, fail_on: tuple = ()) -> None:
        self.calls = 0
        self.fail_on = set(fail_on)
        self.reset_count = 0
        self.detections: List[SpatialDetection] = []

    def process_frame(self, frame: np.ndarray) -> SpatialResult:
        self.calls += 1
        if self.calls in self.fail_on:
            raise RuntimeError("synthetic frame failure")
        return SpatialResult(detections=list(self.detections), depth_heatmap=frame.copy(),
                             metrics={"inference_ms": 1.0, "proc_fps": 10.0,
                                      "active_tracks": len(self.detections)})

    def describe_scene(self, dets=None):
        from basira.spatial_engine import SpatialEngine

        helper = SpatialEngine(load_models=False, enable_faces=False)
        return helper.describe_scene(self.detections if dets is None else dets)

    def reset_tracking(self) -> None:
        self.reset_count += 1

    def status(self):
        return {"detector": "ready", "depth": "fallback", "faces": "disabled", "device": "cpu"}

    def stop(self) -> None:
        pass


class FakeAudio:
    def __init__(self) -> None:
        self.cleared = 0
        self.scenes: List[str] = []
        self.updates = 0

    def update_detections(self, dets, timestamp=None, priority=None) -> None:
        self.updates += 1

    def announce_scene(self, text: str) -> None:
        self.scenes.append(text)

    def test_audio(self) -> None:
        self.scenes.append("test")

    def clear(self) -> None:
        self.cleared += 1

    def status(self):
        return {"speech": "ready", "sonar": "ready"}

    def stop(self) -> None:
        pass


def make_detection(track_id=1, label="person", distance=2.0, velocity=0.0, angle=0.0, **kw):
    from basira import rules

    sector = rules.classify_sector(angle)
    return SpatialDetection(
        track_id=track_id, label=label, confidence=0.9, bbox=(10, 10, 60, 100),
        distance_m=distance, velocity_mps=velocity, angle_deg=angle, sector=sector,
        motion_intent=rules.motion_intent(velocity),
        threat=rules.threat_level(sector, distance, velocity), **kw,
    )


def wait_until(predicate, timeout: float = 3.0, interval: float = 0.02) -> bool:
    deadline = time.perf_counter() + timeout
    while time.perf_counter() < deadline:
        if predicate():
            return True
        time.sleep(interval)
    return predicate()


@pytest.fixture
def fake_parts():
    return FakeStream(), FakeEngine(), FakeAudio()
