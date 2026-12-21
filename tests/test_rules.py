import pytest

from basira import rules
from basira.audio_guidance import format_english_alert
from conftest import make_detection


@pytest.mark.parametrize("angle,sector", [
    (-35.0, "left"), (-12.01, "left"), (-12.0, "center"), (0.0, "center"),
    (12.0, "center"), (12.01, "right"), (35.0, "right"),
])
def test_sector_edges(angle, sector):
    assert rules.classify_sector(angle) == sector


def test_spoken_direction_always_matches_sector():
    expected = {"left": "from the left", "right": "from the right", "center": "ahead"}
    for tenth in range(-350, 351):
        angle = tenth / 10
        text = format_english_alert("chair", 2.0, 0.0, angle)
        assert expected[rules.classify_sector(angle)] in text, angle


def test_threat_levels():
    assert rules.threat_level("left", 4.0, -1.0) == "high"     # approaching
    assert rules.threat_level("center", 2.0, 0.0) == "high"    # close ahead
    assert rules.threat_level("right", 0.8, 0.0) == "near"     # very close, side
    assert rules.threat_level("right", 3.0, 0.0) == "low"


def test_path_hazard_matches_threat_for_center():
    assert rules.is_path_hazard("center", 2.5, 0.0)
    assert rules.is_path_hazard("center", 3.4, -0.5)
    assert not rules.is_path_hazard("center", 3.4, 0.0)
    assert rules.is_path_hazard("left", 0.9, 0.0)
    assert not rules.is_path_hazard("left", 1.5, 0.0)


def test_pick_priority_prefers_approaching_over_nearest():
    still_chair = make_detection(1, "chair", distance=1.5)
    rushing_person = make_detection(2, "person", distance=2.0, velocity=-1.5)
    assert rules.pick_priority([still_chair, rushing_person]).track_id == 2


def test_pick_priority_ignores_far_objects_and_works_on_dicts():
    assert rules.pick_priority([{"distance_m": 9.0, "velocity_mps": 0}]) is None
    near = {"track_id": 3, "distance_m": 1.0, "velocity_mps": 0}
    assert rules.pick_priority([{"distance_m": 4.0}, near]) is near


def test_subject_and_distance_wording():
    assert rules.subject_name("person", "Ahmed Ali", "Dr.") == "Dr. Ahmed Ali"
    assert rules.subject_name("person", "Unknown", "") == "person"
    assert rules.spoken_distance(1.24) == "1.2 meters"
    assert rules.spoken_distance(2.6) == "3 meters"
