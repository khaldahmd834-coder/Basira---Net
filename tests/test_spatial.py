import time

import numpy as np

from basira import rules
from basira.spatial_engine import SpatialDetection, SpatialEngine, _overlay_subject, draw_debug_overlay
from conftest import make_detection, wait_until

FRAME = np.zeros((720, 1280, 3), np.uint8)


class FakeRegistry:
    known_status = "ready"

    def __init__(self, delay=0.0):
        self.calls = 0
        self.delay = delay

    def match_face(self, crop):
        self.calls += 1
        time.sleep(self.delay)
        return "Ahmed Ali", "Dr.", 0.9


def engine_with(tracks, registry=None):
    eng = SpatialEngine(load_models=False, face_registry=registry, enable_faces=registry is not None)
    eng._run_tracking = lambda frame: [dict(t) for t in tracks]
    return eng


PERSON_A = {"track_id": 5, "label": "person", "confidence": 0.9, "bbox": (500, 100, 700, 700)}
PERSON_B = {"track_id": 6, "label": "person", "confidence": 0.9, "bbox": (100, 100, 300, 700)}
UNTRACKED = {"track_id": -1, "label": "chair", "confidence": 0.9, "bbox": (900, 400, 1100, 700)}


def test_untracked_boxes_keep_no_history():
    eng = engine_with([PERSON_A, UNTRACKED])
    eng.process_frame(FRAME, timestamp=1.0)
    eng.process_frame(FRAME, timestamp=1.1)
    assert -1 not in eng._ema_distances and -1 not in eng._track_history
    assert 5 in eng._ema_distances


def test_stale_tracks_are_pruned():
    eng = engine_with([PERSON_A])
    eng.process_frame(FRAME, timestamp=1.0)
    eng._run_tracking = lambda frame: []
    eng.process_frame(FRAME, timestamp=10.0)
    assert not eng._ema_distances and not eng._track_history and not eng._last_seen


def test_reset_tracking_clears_state_and_restarts_tracker():
    eng = engine_with([PERSON_A])
    eng.process_frame(FRAME, timestamp=1.0)
    eng.reset_tracking()
    eng._run_tracking = lambda frame: []
    eng.process_frame(FRAME, timestamp=1.1)
    assert not eng._ema_distances and eng._tracker_needs_reset


def test_face_matching_never_blocks_the_frame():
    registry = FakeRegistry(delay=0.5)
    eng = engine_with([PERSON_A, PERSON_B], registry)
    try:
        t0 = time.perf_counter()
        eng.process_frame(FRAME, timestamp=1.0)
        assert time.perf_counter() - t0 < 0.3  # a 0.5 s match did not stall the frame
        assert wait_until(lambda: registry.calls >= 1)
        names = []
        for i in range(60):
            res = eng.process_frame(FRAME, timestamp=1.0 + i * 0.05)
            names = [d.person_name for d in res.detections]
            if all(n == "Ahmed Ali" for n in names):
                break
            time.sleep(0.05)
        assert names == ["Ahmed Ali", "Ahmed Ali"]
    finally:
        eng.stop()


def test_detections_carry_rule_based_sector_and_threat():
    eng = engine_with([PERSON_A])
    det = eng.process_frame(FRAME, timestamp=1.0).detections[0]
    assert det.sector == rules.classify_sector(det.angle_deg)
    assert det.threat == rules.threat_level(det.sector, det.distance_m, det.velocity_mps)


def test_scene_summary_names_the_same_target_as_the_alert():
    eng = SpatialEngine(load_models=False, enable_faces=False)
    chair = make_detection(1, "chair", distance=1.5, angle=-20)
    person = make_detection(2, "person", distance=2.0, velocity=-1.5, angle=20)
    scene = eng.describe_scene([chair, person])
    assert scene["priority_target"]["track_id"] == rules.pick_priority([chair, person]).track_id == 2


def test_scene_status_values():
    eng = SpatialEngine(load_models=False, enable_faces=False)
    assert eng.describe_scene([])["path_status"] == "PATH CLEAR"
    assert eng.describe_scene([make_detection(1, distance=2.0, angle=0)])["path_status"] == "OBSTACLE AHEAD"
    assert eng.describe_scene([make_detection(1, distance=0.8, angle=-20)])["path_status"] == "OBSTACLE LEFT"


def test_status_without_models():
    st = SpatialEngine(load_models=False, enable_faces=False).status()
    assert st["detector"] == "unavailable" and st["depth"] == "fallback" and st["faces"] == "disabled"


def test_overlay_handles_arabic_names():
    det = SpatialDetection(1, "person", 0.9, (0, 0, 10, 10), 1.0, 0.0, 0.0,
                           person_name="أحمد", person_role="د.")
    assert _overlay_subject(det) == "person (known)"
    eng = engine_with([PERSON_A])
    assert draw_debug_overlay(FRAME, eng.process_frame(FRAME)).shape == FRAME.shape
