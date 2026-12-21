import itertools
import time
import types

import pytest

from basira import audio_guidance as ag

_seq = itertools.count()


def task(priority, kind="speech", max_age=10.0, age=0.0):
    return ag._AudioTask(priority=priority, seq=next(_seq), kind=kind, payload={},
                         created=time.perf_counter() - age, max_age_s=max_age)


def test_only_newest_sonar_waits():
    q = ag._AudioQueue(maxsize=8)
    q.put(task(-1, "sonar"))
    q.put(task(-2, "sonar"))
    q.put(task(-3, "speech"))
    assert len(q) == 2
    assert q.get(timeout=0.01).kind == "speech"  # priority -3 first
    assert q.get(timeout=0.01).priority == -2    # the newer sonar survived


def test_full_queue_makes_room_for_more_important_task():
    q = ag._AudioQueue(maxsize=2)
    assert q.put(task(-1)) and q.put(task(-2))
    assert q.put(task(-100))          # scene description gets in
    assert not q.put(task(5))         # less important than everything: refused
    got = [q.get(timeout=0.01).priority for _ in range(2)]
    assert got == [-100, -2]


def test_stale_tasks_are_skipped():
    q = ag._AudioQueue()
    q.put(task(-5, max_age=0.4, age=1.0))
    q.put(task(-1))
    assert q.get(timeout=0.05).priority == -1
    assert q.get(timeout=0.01) is None


def test_clear():
    q = ag._AudioQueue()
    q.put(task(-1))
    q.clear()
    assert len(q) == 0


@pytest.fixture
def silent_engine(monkeypatch):
    played = []
    monkeypatch.setattr(ag, "winsound",
                        types.SimpleNamespace(PlaySound=lambda b, f: played.append(len(b)), SND_MEMORY=4))
    eng = ag.AudioGuidanceEngine(enable_tts=False)
    yield eng, played
    eng.stop()


def test_sonar_plays_for_priority_target(silent_engine):
    eng, played = silent_engine
    dets = [{"track_id": 1, "label": "chair", "distance_m": 4.0, "velocity_mps": 0, "angle_deg": 0},
            {"track_id": 2, "label": "person", "distance_m": 2.0, "velocity_mps": -1.0, "angle_deg": 20}]
    eng.update_detections(dets)
    deadline = time.perf_counter() + 1.0
    while not played and time.perf_counter() < deadline:
        time.sleep(0.01)
    assert played


def test_old_cooldowns_are_pruned(silent_engine):
    eng, _ = silent_engine
    now = time.perf_counter()
    eng._last_track_alert[99] = now - 1000
    eng._last_track_alert[7] = now
    eng._last_prune = 0
    eng._prune_cooldowns(now)
    assert 99 not in eng._last_track_alert and 7 in eng._last_track_alert


def test_status_reports_speech_and_sonar(silent_engine):
    eng, _ = silent_engine
    assert eng.status() == {"speech": "off", "sonar": "ready"}


def test_sonar_pulse_is_valid_stereo_wav():
    data = ag.synthesize_sonar_pulse(angle_deg=-30, distance_m=1.0)
    assert data[:4] == b"RIFF" and data[8:12] == b"WAVE"
