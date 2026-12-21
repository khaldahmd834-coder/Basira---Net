"""Camera, face-cache and offline-readiness checks (no hardware needed)."""

from pathlib import Path
import re
import time

import numpy as np
import pytest

from basira import paths
from basira.camera_stream import VideoStream
from basira.face_engine import FaceWorker, _largest_face, registry_fingerprint


def test_stream_starts_without_camera():
    vs = VideoStream(sources=["no_such_video.mp4"], require_source=False).start()
    try:
        assert vs.active_source is None
        assert vs.read() == (False, None)
        assert vs.read_latest(0, timeout=0.05) == (0, None)
    finally:
        vs.stop()


def test_stream_requires_source_by_default():
    with pytest.raises(RuntimeError):
        VideoStream(sources=["no_such_video.mp4"])


def test_read_latest_never_returns_the_same_frame_twice():
    vs = VideoStream(sources=["no_such_video.mp4"], require_source=False)
    with vs._frame_cond:  # simulate one captured frame
        vs._ok, vs._frame, vs._frame_seq = True, np.zeros((4, 4, 3), np.uint8), 7
    seq, frame = vs.read_latest(0, timeout=0.05)
    assert seq == 7 and frame is not None
    assert vs.read_latest(seq, timeout=0.05) == (7, None)


def test_fingerprint_changes_when_photos_change(tmp_path):
    person = tmp_path / "dr_ahmed"
    person.mkdir()
    photo = person / "1.jpg"
    photo.write_bytes(b"a")
    first = registry_fingerprint(tmp_path)
    assert registry_fingerprint(tmp_path) == first
    (person / "2.jpg").write_bytes(b"b")
    assert registry_fingerprint(tmp_path) != first
    (tmp_path / "notes.txt").write_text("ignored")
    second = registry_fingerprint(tmp_path)
    (tmp_path / "notes.txt").write_text("still ignored")
    assert registry_fingerprint(tmp_path) == second


def test_largest_face_is_chosen():
    class F:
        def __init__(self, box):
            self.bbox = box

    small, big = F([0, 0, 10, 10]), F([0, 0, 50, 60])
    assert _largest_face([small, big]) is big


def test_face_worker_returns_results_and_refuses_when_busy():
    class Slow:
        def match_face(self, crop):
            time.sleep(0.3)
            return "A", "B", 0.9

    worker = FaceWorker(Slow(), max_pending=1)
    try:
        crop = np.zeros((8, 8, 3), np.uint8)
        assert worker.submit(1, crop)
        time.sleep(0.05)              # worker picks up #1
        assert worker.submit(2, crop)  # queued
        assert not worker.submit(3, crop)  # busy: refused, not piled up
        deadline = time.perf_counter() + 2
        got = []
        while len(got) < 2 and time.perf_counter() < deadline:
            got += worker.take_results()
            time.sleep(0.02)
        assert sorted(k for k, *_ in got) == [1, 2]
    finally:
        worker.stop()


def test_paths_are_anchored_to_project():
    root = Path(__file__).resolve().parents[1]
    assert paths.PROJECT_ROOT == root
    assert paths.yolo_weights_path().parent in (root, root / "models")
    assert paths.KNOWN_FACES_DIR == root / "known_faces"


def test_offline_switch(monkeypatch):
    for var in ("BASIRA_OFFLINE", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        monkeypatch.delenv(var, raising=False)
    assert not paths.offline_mode()
    paths.enable_offline_mode()
    import os

    assert paths.offline_mode() and os.environ["HF_HUB_OFFLINE"] == "1"


def test_web_ui_has_no_external_urls():
    """The booth may have no internet: the UI must not load anything remote."""
    web = paths.WEB_DIR
    pattern = re.compile(r"""(src|href)\s*=\s*["'](https?:)?//|@import\s+url\(\s*["']?https?:|https?://(?!127\.0\.0\.1|localhost)""")
    offenders = []
    for path in web.rglob("*"):
        if path.suffix in {".html", ".css", ".js"}:
            for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                if pattern.search(line):
                    offenders.append(f"{path.relative_to(web)}:{lineno}: {line.strip()}")
    assert not offenders, offenders


def test_web_ui_never_writes_raw_html():
    raw_html = re.compile(r"\.(innerHTML|outerHTML)\s*[+]?=|insertAdjacentHTML|document\.write")
    for path in (paths.WEB_DIR / "js").glob("*.js"):
        assert not raw_html.search(path.read_text(encoding="utf-8")), path.name
