"""Event-driven alerts and the self-healing speech thread (fake speakers, no sound)."""

import threading
import time

from basira import audio_guidance as ag
from conftest import make_detection, wait_until


def det(track_id=1, distance=3.0, velocity=0.0, angle=0.0, **kw):
    d = make_detection(track_id, "person", distance=distance, velocity=velocity, angle=angle, **kw)
    d.spoken_distance_m = 0.0
    return d


def test_new_target_is_spoken_then_quiet_until_reminder():
    p = ag.AlertPolicy()
    first = p.decide(det(distance=3.0, angle=-25), now=0.0)
    assert first is not None and first.reason == "new"
    # Same state: nothing new to say for a while...
    assert p.decide(det(distance=3.0, angle=-25), now=2.0) is None
    assert p.decide(det(distance=3.0, angle=-25), now=9.0) is None
    # ...then a reminder (low threat: 10 s).
    again = p.decide(det(distance=3.0, angle=-25), now=10.5)
    assert again is not None and again.reason == "reminder"


def test_important_events_speak_again_promptly():
    """The v0.3 complaint: after the first alert, changes were not spoken."""
    p = ag.AlertPolicy()
    assert p.decide(det(distance=4.0, angle=25), now=0.0).reason == "new"
    moved = p.decide(det(distance=4.0, angle=0), now=2.0)          # changed side
    assert moved is not None and moved.reason == "moved"
    close = p.decide(det(distance=2.0, angle=0), now=4.0)          # 2 m ahead -> high threat
    assert close is not None and close.reason == "escalation" and close.urgent
    approach = p.decide(det(distance=2.0, angle=0, velocity=-0.8), now=4.8)
    assert approach is not None and approach.reason == "approaching" and approach.urgent


def test_global_gap_delays_but_does_not_lose_an_event():
    p = ag.AlertPolicy()
    p.decide(det(1, distance=4.0, angle=25), now=0.0)
    assert p.decide(det(1, distance=3.0, angle=25), now=0.5) is None   # inside 1.5 s gap
    later = p.decide(det(1, distance=3.0, angle=25), now=1.6)
    assert later is not None and later.reason == "closer"


def test_untracked_boxes_are_never_spoken():
    assert ag.AlertPolicy().decide(det(track_id=-1), now=0.0) is None


def test_alert_text_uses_the_stable_spoken_level_and_sector():
    d = det(distance=2.4, angle=-20)
    d.spoken_distance_m = 2.0
    assert ag.alert_for(d) == "Caution, person detected from the left at 2 meters"


def test_sticky_priority_keeps_target_when_scores_are_close():
    a = det(1, distance=2.0, angle=-20)
    b = det(2, distance=1.9, angle=20)
    assert ag.sticky_priority([a, b], previous_id=None).track_id == 2
    assert ag.sticky_priority([a, b], previous_id=1).track_id == 1
    c = det(3, distance=0.8, angle=20)
    assert ag.sticky_priority([a, c], previous_id=1).track_id == 3


class FakeSpeaker:
    name = "fake"
    voice_name = "Fake voice"

    def __init__(self, log, hang_on=None):
        self.log, self.hang_on, self.cancelled = log, hang_on, 0
        self._done_at = 0.0

    def start(self, text):
        self.log.append(text)
        self._done_at = time.perf_counter() + (999 if text == self.hang_on else 0.05)

    def wait(self, ms):
        time.sleep(ms / 1000.0)
        return time.perf_counter() >= self._done_at

    def cancel(self):
        self.cancelled += 1
        self._done_at = 0.0

    def close(self):
        pass


def make_engine(monkeypatch, factory):
    monkeypatch.setattr(ag, "winsound", None)
    return ag.AudioGuidanceEngine(speaker_factory=factory, enable_sonar=False)


def test_engine_keeps_speaking_after_the_first_alert(monkeypatch):
    spoken = []
    eng = make_engine(monkeypatch, lambda: FakeSpeaker(spoken))
    try:
        assert wait_until(lambda: eng.status()["speech"] == "ready")
        eng.update_detections([det(1, distance=4.0, angle=25)], timestamp=0.0)
        assert wait_until(lambda: len(spoken) == 1)
        eng.update_detections([det(1, distance=2.0, angle=25)], timestamp=3.0)
        eng.update_detections([det(1, distance=2.0, angle=0, velocity=-0.9)], timestamp=5.0)
        assert wait_until(lambda: len(spoken) == 3)
        assert eng.details()["spoken_count"] == 3
    finally:
        eng.stop()


def test_stuck_voice_is_recreated(monkeypatch):
    spoken, made = [], []
    monkeypatch.setattr(ag, "SPEECH_TIMEOUT_BASE_S", 0.2)
    monkeypatch.setattr(ag, "SPEECH_TIMEOUT_PER_CHAR_S", 0.0)

    def factory():
        made.append(1)
        return FakeSpeaker(spoken, hang_on="stuck" if len(made) == 1 else None)

    eng = make_engine(monkeypatch, factory)
    try:
        eng.announce_scene("stuck")
        assert wait_until(lambda: len(made) == 2)          # watchdog replaced the voice
        assert eng.details()["recoveries"] == 1
        eng.announce_scene("after recovery")
        assert wait_until(lambda: "after recovery" in spoken)
        assert eng.status()["speech"] in ("ready", "speaking")
    finally:
        eng.stop()


def test_mute_stops_the_current_sentence(monkeypatch):
    spoken = []
    holder = {}

    def factory():
        holder["s"] = FakeSpeaker(spoken, hang_on="long sentence")
        return holder["s"]

    eng = make_engine(monkeypatch, factory)
    try:
        eng.announce_scene("long sentence")
        assert wait_until(lambda: spoken == ["long sentence"])
        eng.clear()
        assert wait_until(lambda: holder["s"].cancelled >= 1)
        assert eng.details()["recoveries"] == 0
    finally:
        eng.stop()


def test_missing_voice_reports_unavailable(monkeypatch):
    def broken():
        raise RuntimeError("no voice")

    eng = make_engine(monkeypatch, broken)
    try:
        assert wait_until(lambda: eng.status()["speech"] == "unavailable")
        assert "no voice" in eng.details()["last_error"]
    finally:
        eng.stop()


def test_test_audio_queues_a_sentence(monkeypatch):
    spoken = []
    eng = make_engine(monkeypatch, lambda: FakeSpeaker(spoken))
    try:
        eng.test_audio()
        assert wait_until(lambda: any("Audio test" in s for s in spoken))
    finally:
        eng.stop()


def test_no_thread_leak_after_stop(monkeypatch):
    before = threading.active_count()
    eng = make_engine(monkeypatch, lambda: FakeSpeaker([]))
    eng.stop()
    assert wait_until(lambda: threading.active_count() <= before + 1)
