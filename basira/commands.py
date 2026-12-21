"""Validation of control commands sent by the dashboard.

Every WebSocket message and HTTP control request goes through here before it
reaches the pipeline, so malformed or hostile input is rejected in one place
with a clear reason instead of reaching OpenCV or crashing a handler.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Any, Union

VIEW_MODES = ("camera", "depth", "split")
MAX_CAMERA_INDEX = 63
MAX_SOURCE_LENGTH = 512
MAX_MESSAGE_BYTES = 4096

SourceType = Union[int, str]


class CommandError(ValueError):
    """A command that is not valid; the message is safe to show the user."""


@dataclass(frozen=True)
class Command:
    action: str  # see ACTIONS
    value: Any = None


def parse_source(raw: Any) -> SourceType:
    """A camera index (0-63) or a stream URL / file path."""
    if isinstance(raw, bool):  # bool is an int subclass; never a camera
        raise CommandError("camera source must be a number or a URL")
    if isinstance(raw, int):
        index = raw
    elif isinstance(raw, str):
        text = raw.strip()
        if not text:
            raise CommandError("camera source is empty")
        if text.isdigit():
            index = int(text)
        else:
            if len(text) > MAX_SOURCE_LENGTH:
                raise CommandError("camera source is too long")
            if any(ord(ch) < 32 for ch in text):
                raise CommandError("camera source contains control characters")
            return text
    else:
        raise CommandError("camera source must be a number or a URL")
    if not 0 <= index <= MAX_CAMERA_INDEX:
        raise CommandError(f"camera index must be between 0 and {MAX_CAMERA_INDEX}")
    return index


def parse_view_mode(raw: Any) -> str:
    mode = str(raw).strip().lower() if raw is not None else ""
    if mode not in VIEW_MODES:
        raise CommandError(f"view mode must be one of: {', '.join(VIEW_MODES)}")
    return mode


def parse_enabled(raw: Any) -> bool:
    if isinstance(raw, bool):
        return raw
    raise CommandError("'enabled' must be true or false")


MIN_CALIBRATION_M = 0.3
MAX_CALIBRATION_M = 20.0


def parse_distance(raw: Any) -> float:
    """A measured distance in metres for a calibration capture."""
    if isinstance(raw, bool) or not isinstance(raw, (int, float, str)):
        raise CommandError("distance must be a number of metres")
    try:
        value = float(raw)
    except ValueError:
        raise CommandError("distance must be a number of metres") from None
    if not MIN_CALIBRATION_M <= value <= MAX_CALIBRATION_M:
        raise CommandError(f"distance must be between {MIN_CALIBRATION_M} and {MAX_CALIBRATION_M} m")
    return round(value, 3)


def parse_name(raw: Any) -> str:
    """A person's name for face enrolment (validated again by the face engine)."""
    if not isinstance(raw, str) or not raw.strip():
        raise CommandError("enter the person's name first")
    if len(raw) > 80:
        raise CommandError("name is too long")
    return " ".join(raw.split())


# Actions without arguments.
SIMPLE_ACTIONS = ("describe_scene", "test_audio", "calibrate_save", "calibrate_reset")


def parse_command(raw_text: str) -> Command:
    """Parse one WebSocket text message into a validated Command."""
    if len(raw_text.encode("utf-8", errors="replace")) > MAX_MESSAGE_BYTES:
        raise CommandError("message too large")
    try:
        msg = json.loads(raw_text)
    except ValueError:
        raise CommandError("message is not valid JSON") from None
    if not isinstance(msg, dict):
        raise CommandError("message must be a JSON object")

    action = msg.get("action")
    if action == "switch_source":
        return Command(action, parse_source(msg.get("source")))
    if action == "set_view_mode":
        return Command(action, parse_view_mode(msg.get("mode")))
    if action == "toggle_audio":
        return Command(action, parse_enabled(msg.get("enabled")))
    if action == "enroll_face":
        return Command(action, parse_name(msg.get("name")))
    if action == "calibrate_capture":
        return Command(action, parse_distance(msg.get("distance_m")))
    if action in SIMPLE_ACTIONS:
        return Command(action)
    raise CommandError(f"unknown action: {str(action)[:40]!r}")
