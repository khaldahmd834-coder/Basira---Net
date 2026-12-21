import json

import pytest

from basira.commands import Command, CommandError, parse_command, parse_source


@pytest.mark.parametrize("raw,expected", [
    (0, 0), (1, 1), ("2", 2), (" 3 ", 3),
    ("rtsp://192.168.1.5:8080/video", "rtsp://192.168.1.5:8080/video"),
])
def test_valid_sources(raw, expected):
    assert parse_source(raw) == expected


@pytest.mark.parametrize("raw", [True, -1, 64, "", "   ", None, 1.5, "a\nb", "x" * 513, ["0"]])
def test_invalid_sources(raw):
    with pytest.raises(CommandError):
        parse_source(raw)


@pytest.mark.parametrize("message,expected", [
    ({"action": "switch_source", "source": "1"}, Command("switch_source", 1)),
    ({"action": "set_view_mode", "mode": "SPLIT"}, Command("set_view_mode", "split")),
    ({"action": "toggle_audio", "enabled": False}, Command("toggle_audio", False)),
    ({"action": "describe_scene"}, Command("describe_scene")),
])
def test_valid_commands(message, expected):
    assert parse_command(json.dumps(message)) == expected


@pytest.mark.parametrize("raw", [
    "not json{",
    "[1, 2]",
    json.dumps({"action": "format_disk"}),
    json.dumps({"action": "set_view_mode", "mode": "thermal"}),
    json.dumps({"action": "toggle_audio", "enabled": "yes"}),
    json.dumps({"action": "switch_source", "source": "x" * 5000}),
])
def test_invalid_commands(raw):
    with pytest.raises(CommandError):
        parse_command(raw)
