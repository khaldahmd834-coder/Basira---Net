"""Per-track stabilisation: one place that turns noisy per-frame estimates
into the values everyone shows and speaks.

Raw monocular distance jumps from frame to frame (depth is re-normalised on
every frame and box heights wobble). For each tracked object we keep:

  DistanceFilter     time-based alpha-beta filter with spike rejection
                     -> smooth distance + velocity
  LevelHysteresis    snaps the smooth value to display steps (0.1 m) and to
                     spoken levels (1.5 m, 2 m, 3 m ...) without flicker
  sector / motion    left-center-right and approaching with a dead band

The resulting SpatialDetection fields are the single source of truth for the
video overlay, the table, the radar and the voice.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math
from typing import Callable, Deque, Optional, Sequence, Tuple

from basira import rules


def _alpha(dt: float, tau: float) -> float:
    """Exponential smoothing weight for a time step dt and time constant tau."""
    if tau <= 0:
        return 1.0
    return 1.0 - math.exp(-max(dt, 0.0) / tau)


class DistanceFilter:
    """Alpha-beta filter on distance with outlier gating.

    - Gains depend on elapsed time, not frame count, so smoothing feels the
      same at 8 fps and at 30 fps.
    - A single wild measurement (a "5 m -> 2 m" spike) is ignored; only when
      it persists for `confirm_n` frames is it accepted as a real jump.
    """

    def __init__(
        self,
        tau_s: float = 0.6,
        vel_tau_s: float = 0.8,
        gate_abs_m: float = 0.6,
        gate_rel: float = 0.30,
        confirm_n: int = 4,
        max_speed_mps: float = 4.0,
    ) -> None:
        self.tau_s = tau_s
        self.vel_tau_s = vel_tau_s
        self.gate_abs_m = gate_abs_m
        self.gate_rel = gate_rel
        self.confirm_n = max(1, confirm_n)
        self.max_speed_mps = max_speed_mps
        self.x: Optional[float] = None
        self.v: float = 0.0
        self.t: Optional[float] = None
        self._outliers = 0

    def update(self, z: float, t: float) -> Tuple[float, float]:
        if self.x is None or self.t is None:
            self.x, self.t = float(z), float(t)
            return self.x, 0.0
        dt = min(1.0, max(1e-3, t - self.t))
        self.t = t
        pred = max(0.05, self.x + self.v * dt)
        residual = z - pred
        gate = max(self.gate_abs_m, self.gate_rel * pred)
        if abs(residual) > gate:
            self._outliers += 1
            if self._outliers < self.confirm_n:
                # Probably a spike: keep the prediction, damp the velocity.
                self.x = pred
                self.v *= 0.5
                return self.x, self.v
            # The jump persisted: it is real (e.g. a new object took the id).
            self.x, self.v, self._outliers = float(z), 0.0, 0
            return self.x, self.v
        self._outliers = 0
        new_x = pred + _alpha(dt, self.tau_s) * residual
        inst_v = (new_x - self.x) / dt
        self.v += _alpha(dt, self.vel_tau_s) * (inst_v - self.v)
        self.v = max(-self.max_speed_mps, min(self.max_speed_mps, self.v))
        self.x = new_x
        return self.x, self.v


class LevelHysteresis:
    """Snap a value to levels; change level only once the value is `margin`
    past the midpoint between the current level and the new one."""

    def __init__(self, nearest: Callable[[float], float], margin: Callable[[float], float]) -> None:
        self._nearest = nearest
        self._margin = margin
        self.level: Optional[float] = None

    def update(self, x: float) -> float:
        candidate = self._nearest(x)
        if self.level is None:
            self.level = candidate
        elif candidate != self.level:
            past_midpoint = (abs(x - self.level) - abs(x - candidate)) / 2.0
            if past_midpoint > self._margin(x):
                self.level = candidate
        return self.level


def display_quantizer() -> LevelHysteresis:
    step = rules.DISPLAY_STEP_M
    return LevelHysteresis(
        nearest=lambda x: round(max(step, round(x / step) * step), 2),
        margin=lambda x: rules.DISPLAY_MARGIN_M,
    )


def spoken_quantizer() -> LevelHysteresis:
    return LevelHysteresis(
        nearest=rules.nearest_spoken_level,
        margin=lambda x: max(rules.SPOKEN_MARGIN_MIN_M, rules.SPOKEN_MARGIN_REL * x),
    )


def sector_with_hysteresis(angle_deg: float, previous: Optional[str]) -> str:
    """classify_sector, but an object must cross an edge by a margin to move."""
    plain = rules.classify_sector(angle_deg)
    if previous is None or plain == previous:
        return plain
    edge, margin = rules.SECTOR_EDGE_DEG, rules.SECTOR_MARGIN_DEG
    if previous == "center" and abs(angle_deg) < edge + margin:
        return "center"
    if previous == "left" and angle_deg < -edge + margin:
        return "left"
    if previous == "right" and angle_deg > edge - margin:
        return "right"
    return plain


def motion_with_hysteresis(velocity_mps: float, previous: Optional[str]) -> str:
    if previous == "APPROACHING" and velocity_mps < -rules.APPROACH_RELEASE_MPS:
        return "APPROACHING"
    if previous == "MOVING AWAY" and velocity_mps > rules.APPROACH_RELEASE_MPS:
        return "MOVING AWAY"
    return rules.motion_intent(velocity_mps)


@dataclass
class TrackState:
    """Everything remembered about one tracked object."""

    distance: DistanceFilter = field(default_factory=DistanceFilter)
    display: LevelHysteresis = field(default_factory=display_quantizer)
    spoken: LevelHysteresis = field(default_factory=spoken_quantizer)
    angle: Optional[float] = None
    sector: Optional[str] = None
    motion: Optional[str] = None
    last_seen: float = 0.0
    # Recent raw (uncalibrated) distances, for on-site calibration captures.
    recent_raw: Deque[float] = field(default_factory=lambda: deque(maxlen=45))
    raw_median: Optional[float] = None
    raw_samples: int = 0

    def update_angle(self, angle_deg: float, dt: float, tau_s: float = 0.25) -> float:
        if self.angle is None:
            self.angle = angle_deg
        else:
            self.angle += _alpha(dt, tau_s) * (angle_deg - self.angle)
        return self.angle


@dataclass
class StableReading:
    uncal_m: float      # filtered, before calibration (used to calibrate)
    estimate_m: float   # filtered and calibrated
    display_m: float    # what the screen shows (0.1 m steps, hysteresis)
    spoken_m: float     # what the voice says (levels, hysteresis)
    velocity_mps: float
    angle_deg: float
    sector: str
    motion: str


def stabilise(
    state: TrackState,
    raw_uncal_m: float,
    raw_angle_deg: float,
    now: float,
    calibrate: Callable[[float], float],
) -> StableReading:
    """Feed one frame's raw measurement through the track's filters."""
    dt = (now - state.last_seen) if state.last_seen else 0.0
    state.last_seen = now
    uncal, v_uncal = state.distance.update(raw_uncal_m, now)
    estimate = calibrate(uncal)
    # Velocity in calibrated metres: slope of the calibration around here.
    h = 0.25
    slope = (calibrate(uncal + h) - calibrate(max(0.05, uncal - h))) / (2 * h)
    velocity = v_uncal * slope
    if abs(velocity) < 0.08:
        velocity = 0.0
    angle = state.update_angle(raw_angle_deg, dt)
    state.sector = sector_with_hysteresis(angle, state.sector)
    state.motion = motion_with_hysteresis(velocity, state.motion)
    return StableReading(
        uncal_m=round(uncal, 3),
        estimate_m=round(estimate, 3),
        display_m=state.display.update(estimate),
        spoken_m=state.spoken.update(estimate),
        velocity_mps=round(velocity, 2),
        angle_deg=round(angle, 1),
        sector=state.sector,
        motion=state.motion,
    )


def instant_reading(raw_uncal_m: float, raw_angle_deg: float,
                    calibrate: Callable[[float], float]) -> StableReading:
    """For boxes without a track id yet: snapped but not filtered."""
    estimate = calibrate(raw_uncal_m)
    return StableReading(
        uncal_m=round(raw_uncal_m, 3),
        estimate_m=round(estimate, 3),
        display_m=display_quantizer().update(estimate),
        spoken_m=rules.nearest_spoken_level(estimate),
        velocity_mps=0.0,
        angle_deg=round(raw_angle_deg, 1),
        sector=rules.classify_sector(raw_angle_deg),
        motion="STEADY",
    )


def summarize(values: Sequence[float]) -> Tuple[float, float]:
    """(mean, standard deviation) — used by tests and the calibration check."""
    n = len(values)
    if n == 0:
        return 0.0, 0.0
    mean = sum(values) / n
    var = sum((v - mean) ** 2 for v in values) / n
    return mean, math.sqrt(var)
