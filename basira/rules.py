"""Single source of truth for Basira-Net's guidance rules.

Sector, threat, priority and wording rules live here and nowhere else. The
spatial engine, the spoken alerts, the scene summary and the telemetry sent
to the dashboard all call these functions, so they cannot disagree (for
example an object shown as CENTER but announced "from the right", or the
alert and the scene summary naming different objects).

The dashboard does not re-derive any of this: it draws the `sector` and
`threat` fields the server sends with every detection.
"""

from __future__ import annotations

from typing import Any, Iterable, Optional

# Horizontal field of view assumed for the camera (degrees, left to right).
FOV_DEG: float = 70.0
HALF_FOV_DEG: float = FOV_DEG / 2.0

# Objects within +/- this many degrees of straight ahead are "center".
SECTOR_EDGE_DEG: float = 12.0

# Objects farther than this are not announced and not used as the alert.
ALERT_DISTANCE_M: float = 5.0

# Moving towards the camera faster than this (m/s) counts as approaching.
APPROACH_SPEED_MPS: float = 0.25

# Hazard distances.
CENTER_HAZARD_M: float = 2.5           # anything ahead closer than this
CENTER_APPROACH_HAZARD_M: float = 3.5  # approaching objects ahead
SIDE_HAZARD_M: float = 1.0             # anything at the side closer than this


def _field(det: Any, name: str, default: Any = None) -> Any:
    """Read a field from a detection given as a dict or as an object."""
    if isinstance(det, dict):
        return det.get(name, default)
    return getattr(det, name, default)


def classify_sector(angle_deg: float) -> str:
    """Classify a horizontal polar angle into "left", "center" or "right"."""
    if angle_deg < -SECTOR_EDGE_DEG:
        return "left"
    if angle_deg > SECTOR_EDGE_DEG:
        return "right"
    return "center"


def is_approaching(velocity_mps: float) -> bool:
    return velocity_mps < -APPROACH_SPEED_MPS


def motion_intent(velocity_mps: float) -> str:
    if velocity_mps < -APPROACH_SPEED_MPS:
        return "APPROACHING"
    if velocity_mps > APPROACH_SPEED_MPS:
        return "MOVING AWAY"
    return "STEADY"


def is_path_hazard(sector: str, distance_m: float, velocity_mps: float) -> bool:
    """True when the object blocks or threatens the walking path."""
    if sector == "center":
        return distance_m <= CENTER_HAZARD_M or (
            is_approaching(velocity_mps) and distance_m <= CENTER_APPROACH_HAZARD_M
        )
    return distance_m < SIDE_HAZARD_M


def threat_level(sector: str, distance_m: float, velocity_mps: float) -> str:
    """"high" (red), "near" (orange) or "low" (green), as shown on the radar."""
    if is_approaching(velocity_mps) or (sector == "center" and distance_m <= CENTER_HAZARD_M):
        return "high"
    if distance_m < SIDE_HAZARD_M:
        return "near"
    return "low"


def risk_score(distance_m: float, velocity_mps: float) -> float:
    """Higher for closer and for approaching objects."""
    approach_bonus = max(0.0, -velocity_mps) * 1.5
    return (1.0 / max(distance_m, 0.25)) + approach_bonus


def pick_priority(
    detections: Iterable[Any], max_distance_m: float = ALERT_DISTANCE_M
) -> Optional[Any]:
    """The single most urgent detection within max_distance_m, or None.

    Ties keep the first detection, so the choice is stable frame to frame.
    """
    best: Optional[Any] = None
    best_risk = -1.0
    for det in detections:
        dist = float(_field(det, "distance_m", 1e9))
        if dist > max_distance_m:
            continue
        risk = risk_score(dist, float(_field(det, "velocity_mps", 0.0) or 0.0))
        if risk > best_risk:
            best, best_risk = det, risk
    return best


def direction_phrase(angle_deg: float) -> str:
    """Spoken direction, derived from the same sector rule as the radar."""
    return {"left": "from the left", "right": "from the right"}.get(
        classify_sector(angle_deg), "ahead"
    )


def location_phrase(sector: str) -> str:
    """Where an object is, for the scene summary ("ahead", "on the left")."""
    return "ahead" if sector == "center" else f"on the {sector}"


# --- Stability (hysteresis) settings, used by basira.tracking -------------

# Distance shown on screen: 0.1 m steps; from 2.2 it moves to 2.3 only above
# 2.30 (midpoint 2.25 + margin), so 2.21 / 2.29 m does not flicker.
DISPLAY_STEP_M: float = 0.1
DISPLAY_MARGIN_M: float = 0.05

# Distances spoken aloud snap to these levels (metres), with a margin so the
# voice does not alternate "2 meters" / "3 meters" around 2.5 m.
SPOKEN_LEVELS_M = (0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0, 12.0, 15.0, 20.0, 30.0, 50.0)
# Margin past the midpoint between two levels (2 -> 3 m above 2.75 m,
# 3 -> 2 m below 2.25 m):
SPOKEN_MARGIN_REL: float = 0.10   # fraction of the distance ...
SPOKEN_MARGIN_MIN_M: float = 0.15  # ... but at least this much

# An object must cross a sector edge by this many degrees to change sector.
SECTOR_MARGIN_DEG: float = 2.0
# Approaching starts below -APPROACH_SPEED_MPS and ends above -this.
APPROACH_RELEASE_MPS: float = 0.12


def nearest_spoken_level(distance_m: float) -> float:
    return min(SPOKEN_LEVELS_M, key=lambda level: abs(level - distance_m))


def speech_distance(det: Any) -> float:
    """The distance to say for a detection: its stable spoken level."""
    if isinstance(det, dict):
        spoken, shown = det.get("spoken_distance_m", 0.0), det.get("distance_m", 0.0)
    else:
        spoken, shown = getattr(det, "spoken_distance_m", 0.0), getattr(det, "distance_m", 0.0)
    spoken = float(spoken or 0.0)
    return spoken if spoken > 0 else nearest_spoken_level(float(shown))


def spoken_distance(distance_m: float) -> str:
    """Words for a distance; pass the snapped value (SpatialDetection.spoken_distance_m)."""
    if distance_m < 2.0:
        value = f"{distance_m:.1f}".rstrip("0").rstrip(".")
        return "1 meter" if value == "1" else f"{value} meters"
    return f"{int(round(distance_m))} meters"


def subject_name(label: str, person_name: str = "", person_role: str = "") -> str:
    """A recognised person's title and name, otherwise the object label."""
    if person_name and person_name != "Unknown":
        return f"{person_role} {person_name}".strip()
    return label
