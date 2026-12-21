"""Distance stabilisation, hysteresis and calibration."""

import json
import random

import numpy as np
import pytest

from basira import calibration as calib, rules, tracking
from basira.spatial_engine import SpatialEngine

FRAME = np.zeros((720, 1280, 3), np.uint8)


def run_filter(values, fps=15.0):
    f = tracking.DistanceFilter()
    return [f.update(v, i / fps)[0] for i, v in enumerate(values)]


def test_filter_settles_on_a_steady_noisy_target():
    rng = random.Random(1)
    noisy = [2.0 + rng.uniform(-0.25, 0.25) for _ in range(150)]
    out = run_filter(noisy)[30:]
    _, raw_sd = tracking.summarize(noisy[30:])
    mean, sd = tracking.summarize(out)
    assert abs(mean - 2.0) < 0.1
    assert sd < raw_sd / 2.5


def test_filter_does_not_lag_far_behind_a_walking_person():
    """Smoothing must not show an approaching person much farther than they are."""
    rng = random.Random(3)
    f = tracking.DistanceFilter()
    errors = []
    for i in range(60):
        t = i / 15.0
        true = 5.0 - t                      # walking towards the camera at 1 m/s
        x, v = f.update(true + rng.uniform(-0.25, 0.25), t)
        if i > 20:
            errors.append(x - true)
    assert sum(errors) / len(errors) < 0.2
    assert v < -0.5                          # and it is seen as approaching


def test_single_spike_is_ignored_but_a_real_jump_is_followed():
    values = [3.0] * 20 + [1.0] + [3.0] * 10
    out = run_filter(values)
    assert min(out) > 2.7                       # one-frame "5 m -> 1 m" glitch ignored
    jump = run_filter([3.0] * 20 + [1.2] * 15)
    assert abs(jump[-1] - 1.2) < 0.2            # a persisting change is accepted


def test_display_value_does_not_flicker_between_steps():
    q = tracking.display_quantizer()
    shown = {q.update(v) for v in [2.21, 2.29, 2.24, 2.26, 2.22, 2.28] * 5}
    assert len(shown) == 1


def test_spoken_level_does_not_flip_between_2_and_3_meters():
    q = tracking.spoken_quantizer()
    levels = {q.update(v) for v in [2.45, 2.55, 2.49, 2.6, 2.4] * 5}
    assert len(levels) == 1
    assert q.update(3.2) == 3.0                 # a clear change still gets through


def test_sector_hysteresis_holds_near_the_edge():
    edge = rules.SECTOR_EDGE_DEG
    sector = tracking.sector_with_hysteresis(edge - 1, None)
    assert sector == "center"
    assert tracking.sector_with_hysteresis(edge + 1, sector) == "center"
    assert tracking.sector_with_hysteresis(edge + rules.SECTOR_MARGIN_DEG + 0.5, sector) == "right"


def test_spoken_distance_words():
    assert rules.spoken_distance(1.0) == "1 meter"
    assert rules.spoken_distance(1.5) == "1.5 meters"
    assert rules.spoken_distance(3.0) == "3 meters"


def test_engine_reports_one_consistent_distance(monkeypatch):
    rng = random.Random(2)
    eng = SpatialEngine(load_models=False, enable_faces=False)
    base = (520, 120, 760, 650)

    def jittery(frame):
        j = rng.randint(-12, 12)
        x1, y1, x2, y2 = base
        return [{"track_id": 3, "label": "person", "confidence": 0.9,
                 "bbox": (x1, y1 + j, x2, y2 - j)}]

    eng._run_tracking = jittery
    shown, raw = [], []
    for i in range(90):
        d = eng.process_frame(FRAME, timestamp=i / 15.0).detections[0]
        shown.append(d.distance_m)
        raw.append(d.raw_distance_m)
    # After the depth scale settles (~3 s), a steady person shows one value
    # while the raw per-frame estimate keeps moving.
    assert len(set(shown[45:])) == 1
    assert len(set(raw[45:])) > 5
    assert d.spoken_distance_m in rules.SPOKEN_LEVELS_M
    assert d.motion_intent == "STEADY" and d.threat == rules.threat_level(d.sector, d.distance_m, d.velocity_mps)


def test_clipped_box_does_not_use_box_height():
    eng = SpatialEngine(load_models=False, enable_faces=False)
    depth = np.full((720, 1280), 0.5, np.float32)
    full, clipped_full = eng._estimate_raw_distance("person", (500, 100, 700, 600), depth, 1280, 720)
    cut, clipped_cut = eng._estimate_raw_distance("person", (500, 0, 700, 720), depth, 1280, 720)
    assert not clipped_full and clipped_cut
    assert cut == pytest.approx(eng._depth_scale / 0.5)


def test_default_calibration_is_unchanged():
    cal = calib.Calibration()
    assert cal.apply(1.0) == pytest.approx(0.5)
    assert cal.apply(2.0) == pytest.approx(1.5)
    assert cal.apply(0.5) == pytest.approx(0.25)
    assert cal.source == "default"


def test_fit_from_measured_points_and_sanity_check():
    # The v0.3 report: real 1 m read 1.8 m, real 2 m read 3.0 m (shown values).
    # In raw terms that is raw 2.3 -> 1 m and raw 3.5 -> 2 m.
    cal = calib.Calibration.fit([(2.3, 1.0), (3.5, 2.0)])
    assert cal.apply(2.3) == pytest.approx(1.0, abs=0.01)
    assert cal.apply(3.5) == pytest.approx(2.0, abs=0.01)
    assert cal.describe()["max_error_m"] == pytest.approx(0.0, abs=0.01)
    one = calib.Calibration.fit([(2.0, 1.0)])
    assert one.apply(4.0) == pytest.approx(2.0)
    with pytest.raises(ValueError):
        calib.Calibration.fit([(2.0, 3.0), (3.0, 1.0)])


def test_calibration_save_load_and_reset(tmp_path):
    path = tmp_path / "calibration.json"
    cal = calib.Calibration.fit([(2.3, 1.0), (3.5, 2.0)])
    calib.save(cal, path)
    loaded = calib.load(path)
    assert loaded.source == "measured" and loaded.apply(3.5) == pytest.approx(2.0, abs=0.01)
    path.write_text(json.dumps({"knot_x": -1}), encoding="utf-8")
    assert calib.load(path).source == "default"   # broken file -> safe defaults
    calib.delete(path)
    assert not path.exists()


def test_calibration_target_needs_a_steady_track():
    eng = SpatialEngine(load_models=False, enable_faces=False)
    eng._run_tracking = lambda f: [{"track_id": 4, "label": "person", "confidence": 0.9,
                                    "bbox": (560, 100, 720, 650)}]
    eng.process_frame(FRAME, timestamp=0.0)
    assert eng.calibration_target() is None
    for i in range(1, 15):
        eng.process_frame(FRAME, timestamp=i / 15)
    target = eng.calibration_target()
    assert target["track_id"] == 4 and target["raw_m"] > 0 and target["samples"] >= 10
