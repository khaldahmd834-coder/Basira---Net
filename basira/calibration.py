"""Distance calibration: maps the engine's raw (uncalibrated) distance to metres.

Default = the original two anchors (raw 1.00 -> 0.50 m, raw 2.00 -> 1.50 m),
unchanged. Because every camera differs, the dashboard can capture your own
points ("stand at 1 m -> Capture", "stand at 2 m -> Capture", Save). A saved
calibration lives in data/calibration.json (not committed) and is loaded on
the next start; "Reset" deletes it and returns to the defaults.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import logging
from pathlib import Path
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from basira import paths

logger = logging.getLogger(__name__)

DEFAULT_ANCHOR_NEAR: Tuple[float, float] = (1.00, 0.50)
DEFAULT_ANCHOR_FAR: Tuple[float, float] = (2.00, 1.50)
_DEFAULT_A = (DEFAULT_ANCHOR_FAR[1] - DEFAULT_ANCHOR_NEAR[1]) / (DEFAULT_ANCHOR_FAR[0] - DEFAULT_ANCHOR_NEAR[0])
_DEFAULT_B = DEFAULT_ANCHOR_NEAR[1] - _DEFAULT_A * DEFAULT_ANCHOR_NEAR[0]
CALIBRATION_PATH: Path = paths.DATA_DIR / "calibration.json"

MIN_DISTANCE_M = 0.10
MAX_DISTANCE_M = 50.0
MAX_POINTS = 8


def _clip(value: float) -> float:
    return max(MIN_DISTANCE_M, min(MAX_DISTANCE_M, value))


@dataclass
class Calibration:
    """Two-segment linear map raw -> metres.

    Below the first knot the map is proportional (passes through 0); above it,
    linear with slope `a` and offset `b`. The defaults reproduce v0.3 exactly.
    """

    knot_x: float = DEFAULT_ANCHOR_NEAR[0]
    knot_y: float = DEFAULT_ANCHOR_NEAR[1]
    a: float = _DEFAULT_A
    b: float = _DEFAULT_B
    source: str = "default"            # "default" | "measured"
    points: List[Tuple[float, float]] = field(default_factory=list)  # (raw, real)
    created: str = ""

    def apply(self, raw_m: float) -> float:
        raw_m = max(0.0, float(raw_m))
        if raw_m <= self.knot_x:
            value = raw_m * (self.knot_y / max(1e-6, self.knot_x))
        else:
            value = self.a * raw_m + self.b
        return _clip(value)

    @classmethod
    def from_anchors(cls, near: Tuple[float, float], far: Tuple[float, float]) -> "Calibration":
        (x1, y1), (x2, y2) = near, far
        a = (y2 - y1) / max(1e-6, x2 - x1)
        return cls(knot_x=x1, knot_y=y1, a=a, b=y1 - a * x1)

    @classmethod
    def fit(cls, points: Sequence[Tuple[float, float]]) -> "Calibration":
        """Least-squares fit through measured (raw, real) points.

        One point: pure scale (real = raw * k). Two or more: a straight line,
        joined to the origin below the smallest raw value.
        """
        pts = [(float(x), float(y)) for x, y in points if x > 0.05 and y > 0.05]
        if not pts:
            raise ValueError("no usable calibration points")
        if len(pts) == 1 or len({round(x, 3) for x, _ in pts}) == 1:
            k = sum(y for _, y in pts) / sum(x for x, _ in pts)
            return cls(knot_x=1.0, knot_y=k, a=k, b=0.0, source="measured", points=pts,
                       created=time.strftime("%Y-%m-%d %H:%M"))
        n = len(pts)
        mx = sum(x for x, _ in pts) / n
        my = sum(y for _, y in pts) / n
        sxx = sum((x - mx) ** 2 for x, _ in pts)
        a = sum((x - mx) * (y - my) for x, y in pts) / sxx
        if a <= 0.05:
            raise ValueError("points do not increase with distance; capture again")
        b = my - a * mx
        knot_x = min(x for x, _ in pts)
        knot_y = a * knot_x + b
        if knot_y <= 0.05:  # line would go below zero before the first point
            knot_y = max(0.1, min(y for x, y in pts if x == knot_x))
        return cls(knot_x=knot_x, knot_y=knot_y, a=a, b=b, source="measured", points=pts,
                   created=time.strftime("%Y-%m-%d %H:%M"))

    def to_json(self) -> Dict[str, Any]:
        return {"knot_x": self.knot_x, "knot_y": self.knot_y, "a": self.a, "b": self.b,
                "source": self.source, "points": [list(p) for p in self.points],
                "created": self.created}

    @classmethod
    def from_json(cls, data: Dict[str, Any]) -> "Calibration":
        cal = cls(knot_x=float(data["knot_x"]), knot_y=float(data["knot_y"]),
                  a=float(data["a"]), b=float(data["b"]),
                  source=str(data.get("source", "measured")),
                  points=[(float(x), float(y)) for x, y in data.get("points", [])],
                  created=str(data.get("created", "")))
        if not (cal.knot_x > 0 and cal.knot_y > 0 and cal.a > 0):
            raise ValueError("invalid calibration values")
        return cal

    def describe(self) -> Dict[str, Any]:
        """For the dashboard: where the numbers come from, plus a sanity check."""
        residuals = [round(self.apply(x) - y, 2) for x, y in self.points]
        return {
            "source": self.source,
            "created": self.created,
            "points": [{"raw_m": round(x, 2), "real_m": round(y, 2)} for x, y in self.points],
            "max_error_m": max((abs(r) for r in residuals), default=None),
        }


def load(path: Optional[Path] = None) -> Calibration:
    path = path or CALIBRATION_PATH
    if path.exists():
        try:
            cal = Calibration.from_json(json.loads(path.read_text(encoding="utf-8")))
            logger.info("Loaded distance calibration from %s (%d points)", path, len(cal.points))
            return cal
        except Exception as exc:
            logger.warning("Ignoring unreadable calibration %s (%s); using defaults", path, exc)
    return Calibration()


def save(cal: Calibration, path: Optional[Path] = None) -> None:
    path = path or CALIBRATION_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(cal.to_json(), indent=2), encoding="utf-8")
    tmp.replace(path)


def delete(path: Optional[Path] = None) -> None:
    path = path or CALIBRATION_PATH
    try:
        path.unlink()
    except FileNotFoundError:
        pass


class CalibrationSession:
    """Collects (raw, real) points from the dashboard before saving."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.points: List[Tuple[float, float]] = []

    def add(self, raw_m: float, real_m: float) -> List[Tuple[float, float]]:
        with self._lock:
            # A new capture at the same real distance replaces the old one.
            self.points = [p for p in self.points if abs(p[1] - real_m) > 0.05]
            self.points.append((round(raw_m, 3), round(real_m, 3)))
            self.points = sorted(self.points, key=lambda p: p[1])[-MAX_POINTS:]
            return list(self.points)

    def clear(self) -> None:
        with self._lock:
            self.points = []

    def snapshot(self) -> List[Tuple[float, float]]:
        with self._lock:
            return list(self.points)
