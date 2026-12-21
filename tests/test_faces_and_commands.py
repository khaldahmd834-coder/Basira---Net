"""Face diagnostics/enrolment (fake model) and the new dashboard commands."""

import json

import numpy as np
import pytest

from basira import commands, face_engine as fe
from basira.commands import CommandError, parse_command


class FakeFace:
    def __init__(self, vec, box=(0, 0, 50, 50)):
        v = np.asarray(vec, np.float32)
        self.normed_embedding = v / np.linalg.norm(v)
        self.bbox = box


class FakeApp:
    """Returns the face 'encoded' in the image's first pixel value."""

    def get(self, img):
        if img.mean() == 0:
            return []
        k = int(img[0, 0, 0])
        vec = np.zeros(8, np.float32)
        vec[k % 8] = 1.0
        return [FakeFace(vec)]


def registry(tmp_path, monkeypatch, app=True):
    monkeypatch.setattr(fe, "package_versions", lambda: {"insightface": "2.2", "onnxruntime": "1.32"})
    monkeypatch.setattr(fe.FaceRegistry, "_init_model",
                        lambda self: setattr(self, "_app", FakeApp() if app else None))
    return fe.FaceRegistry(known_dir=tmp_path / "known_faces", cache_path=tmp_path / "cache.npz")


def face_image(k):
    img = np.full((64, 64, 3), 10, np.uint8)
    img[0, 0, 0] = k
    return img


@pytest.mark.parametrize("name,key", [("Dr Ahmed", "Dr_Ahmed"), ("  أحمد   علي ", "أحمد_علي"),
                                      ("O'Neil-Smith", "O'Neil-Smith")])
def test_person_key_accepts_names(name, key):
    assert fe.person_key(name) == key


@pytest.mark.parametrize("bad", ["", "   ", "../evil", "a/b", "a\\b", "x" * 41, "..", None, 5])
def test_person_key_rejects_unsafe_names(bad):
    with pytest.raises(fe.EnrollError):
        fe.person_key(bad)


def test_missing_packages_give_a_clear_reason(monkeypatch, tmp_path):
    monkeypatch.setattr(fe, "package_versions", lambda: {"insightface": "", "onnxruntime": "1.32"})
    reg = fe.FaceRegistry(known_dir=tmp_path, cache_path=tmp_path / "c.npz")
    assert reg.known_status == "disabled"
    assert "insightface not installed" in reg.reason and "requirements-faces.txt" in reg.reason


def test_offline_without_model_gives_a_clear_reason(monkeypatch, tmp_path):
    monkeypatch.setattr(fe, "package_versions", lambda: {"insightface": "2.2", "onnxruntime": "1.32"})
    monkeypatch.setattr(fe.paths, "insightface_root", lambda: tmp_path / "nowhere")
    monkeypatch.setattr(fe.paths, "offline_mode", lambda: True)
    reg = fe.FaceRegistry(known_dir=tmp_path, cache_path=tmp_path / "c.npz")
    assert reg.known_status == "disabled" and "prefetch_models.py" in reg.reason


def test_empty_registry_explains_how_to_add_people(tmp_path, monkeypatch):
    reg = registry(tmp_path, monkeypatch)
    assert reg.known_status == "empty" and "known_faces" in reg.reason


def test_enrol_then_match_then_reload_from_cache(tmp_path, monkeypatch):
    reg = registry(tmp_path, monkeypatch)
    out = reg.enroll("Dr Ahmed", face_image(3))
    assert out["name"] == "Dr Ahmed" and reg.known_status == "ready"
    assert (tmp_path / "known_faces" / "Dr_Ahmed").is_dir()
    roles = json.loads((tmp_path / "known_faces" / "roles.json").read_text(encoding="utf-8"))
    assert roles["Dr_Ahmed"]["name"] == "Dr Ahmed"
    assert reg.match_face(face_image(3))[0] == "Dr Ahmed"
    assert reg.match_face(face_image(5))[0] == "Unknown"
    # A new registry loads the cache (fingerprint matches) without rebuilding.
    reg2 = registry(tmp_path, monkeypatch)
    assert reg2.known_status == "ready" and reg2.people() == ["Dr Ahmed"]


def test_enrol_without_a_face_is_refused(tmp_path, monkeypatch):
    reg = registry(tmp_path, monkeypatch)
    with pytest.raises(fe.EnrollError, match="no face"):
        reg.enroll("Dr Ahmed", np.zeros((64, 64, 3), np.uint8))
    assert not (tmp_path / "known_faces" / "Dr_Ahmed").exists()


def test_rebuild_from_folder_photos(tmp_path, monkeypatch):
    import cv2

    folder = tmp_path / "known_faces" / "Sara_Omar"
    folder.mkdir(parents=True)
    cv2.imwrite(str(folder / "1.png"), face_image(2))
    reg = registry(tmp_path, monkeypatch)
    assert reg.known_status == "ready" and reg.people() == ["Sara Omar"]
    diag = reg.diagnostics()
    assert diag["photos"] == 1 and diag["person_folders"] == 1 and diag["packages"]["insightface"]


def test_cli_status_runs_without_face_packages(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(fe, "package_versions", lambda: {"insightface": "", "onnxruntime": ""})
    monkeypatch.setattr(fe.paths, "KNOWN_FACES_DIR", tmp_path)
    assert fe.main(["--status"]) == 0
    out = capsys.readouterr().out
    assert "disabled" in out and "NOT INSTALLED" in out


def test_new_commands_parse():
    assert parse_command('{"action": "test_audio"}').action == "test_audio"
    assert parse_command('{"action": "enroll_face", "name": " Dr  Ahmed "}').value == "Dr Ahmed"
    assert parse_command('{"action": "calibrate_capture", "distance_m": "1.5"}').value == 1.5
    assert parse_command('{"action": "calibrate_save"}').action == "calibrate_save"
    for bad in ('{"action": "enroll_face", "name": ""}',
                '{"action": "calibrate_capture", "distance_m": 0}',
                '{"action": "calibrate_capture", "distance_m": true}',
                '{"action": "calibrate_capture", "distance_m": "far"}'):
        with pytest.raises(CommandError):
            parse_command(bad)
    assert commands.parse_distance(20) == 20.0
