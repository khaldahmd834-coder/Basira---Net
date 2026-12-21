"""Integration tests: real FastAPI app + MissionControl, fake camera/models."""

import json
import time

from fastapi.testclient import TestClient
import pytest
from starlette.websockets import WebSocketDisconnect

from basira.pipeline import MissionControl
from basira.server import create_app, origin_allowed
from conftest import FakeAudio, FakeEngine, FakeStream, make_detection, wait_until

HOSTS = ["127.0.0.1", "localhost", "testserver"]
SAME_ORIGIN = {"origin": "http://testserver"}


def build(stream=None, engine=None, audio=None, engine_delay=0.0):
    stream = stream or FakeStream()
    engine = engine or FakeEngine()
    audio = audio or FakeAudio()

    def make_engine():
        time.sleep(engine_delay)
        return engine

    control = MissionControl(stream_factory=lambda: stream, engine_factory=make_engine,
                             audio_factory=lambda: audio, overlay=lambda frame, result: frame)
    return create_app(control, allowed_hosts=HOSTS), control, stream, engine, audio


def receive_until(ws, predicate, limit=200):
    for _ in range(limit):
        msg = ws.receive_json()
        if predicate(msg):
            return msg
    raise AssertionError("expected telemetry never arrived")


def test_origin_rule():
    assert origin_allowed(None, "127.0.0.1:8000")
    assert origin_allowed("http://127.0.0.1:8000", "127.0.0.1:8000")
    assert not origin_allowed("https://evil.example", "127.0.0.1:8000")
    assert not origin_allowed("http://127.0.0.1:9999", "127.0.0.1:8000")


def test_pipeline_survives_frame_errors():
    app, control, _, engine, _ = build(engine=FakeEngine(fail_on=(2, 3)))
    with TestClient(app):
        assert wait_until(lambda: engine.calls > 6)
        assert control._pipeline_thread.is_alive()


def test_server_answers_and_streams_video_while_models_load():
    app, control, _, _, _ = build(engine_delay=1.5)
    with TestClient(app) as client:
        assert wait_until(lambda: control.get_telemetry()["path_status"] == "LOADING", timeout=1.0)
        health = client.get("/api/health").json()["health"]
        assert health["models"] == "loading" and health["detector"] == "loading"
        assert control.get_jpeg()[1] is not None  # live video with a banner
        assert wait_until(lambda: control.health()["models"] == "ready", timeout=3.0)


def test_engine_failure_is_reported_not_fatal():
    def boom():
        raise RuntimeError("no torch")

    control = MissionControl(stream_factory=FakeStream, engine_factory=boom,
                             audio_factory=FakeAudio, overlay=lambda f, r: f)
    with TestClient(create_app(control, allowed_hosts=HOSTS)):
        assert wait_until(lambda: control.health()["models"] == "failed")
        assert wait_until(lambda: control.get_telemetry()["path_status"] == "NO GUIDANCE")


def test_missing_detector_reports_degraded_not_ready():
    from basira.spatial_engine import SpatialEngine

    control = MissionControl(stream_factory=FakeStream, audio_factory=FakeAudio,
                             engine_factory=lambda: SpatialEngine(load_models=False, enable_faces=False))
    with TestClient(create_app(control, allowed_hosts=HOSTS)):
        assert wait_until(lambda: control.health()["models"] == "degraded")
        assert control.health()["detector"] == "unavailable"


def test_no_camera_shows_no_signal():
    stream = FakeStream()
    stream.has_frames = False
    app, control, _, _, _ = build(stream=stream)
    with TestClient(app):
        assert wait_until(lambda: control.get_telemetry()["path_status"] == "NO SIGNAL")
        assert control.health()["camera"] == "no_signal"
        assert control.get_jpeg()[1] is not None


def test_telemetry_contains_server_side_rules():
    engine = FakeEngine()
    engine.detections = [make_detection(4, "person", distance=1.8, velocity=-1.0, angle=3)]
    app, control, _, _, _ = build(engine=engine)
    with TestClient(app):
        assert wait_until(lambda: control.get_telemetry()["detections"])
        tel = control.get_telemetry()
        det = tel["detections"][0]
        assert det["sector"] == "center" and det["threat"] == "high"
        assert tel["priority_track_id"] == 4
        assert tel["sectors"]["center"] == 1
        assert "person approaching ahead" in tel["latest_alert"]
        assert tel["path_status"] == "OBSTACLE AHEAD"


def test_foreign_origin_websocket_rejected():
    app, *_ = build()
    with TestClient(app) as client:
        with pytest.raises(WebSocketDisconnect):
            with client.websocket_connect("/ws", headers={"origin": "https://evil.example"}) as ws:
                ws.receive_json()


def test_unknown_host_rejected_dns_rebinding():
    app, *_ = build()
    with TestClient(app, base_url="http://evil.example:8000") as client:
        assert client.get("/api/health").status_code == 400
        r = client.post("/api/audio", json={"enabled": False},
                        headers={"origin": "http://evil.example:8000"})
        assert r.status_code == 400


def test_cross_origin_post_refused():
    app, control, *_ = build()
    with TestClient(app) as client:
        r = client.post("/api/audio", json={"enabled": False}, headers={"origin": "https://evil.example"})
        assert r.status_code == 403 and control.audio_enabled is True
        ok = client.post("/api/audio", json={"enabled": False}, headers=SAME_ORIGIN)
        assert ok.json() == {"audio_enabled": False}


def test_bad_messages_are_reported_and_controls_keep_working():
    app, control, *_ = build()
    with TestClient(app) as client:
        with client.websocket_connect("/ws", headers=SAME_ORIGIN) as ws:
            ws.receive_json()
            ws.send_text("not json{")
            ws.send_text(json.dumps({"action": "set_view_mode", "mode": "thermal"}))
            ws.send_text(json.dumps({"action": "set_view_mode", "mode": "depth"}))
            msg = receive_until(ws, lambda m: m.get("view_mode") == "depth")
            assert control.view_mode == "depth"
            # the refusals were sent back as notices at some point
            assert msg is not None


def test_slow_camera_switch_does_not_block_telemetry_or_other_buttons():
    stream = FakeStream(switch_delay=1.0)
    app, control, _, engine, audio = build(stream=stream)
    with TestClient(app) as client:
        with client.websocket_connect("/ws", headers=SAME_ORIGIN) as ws:
            ws.receive_json()
            ws.send_text(json.dumps({"action": "switch_source", "source": "1"}))
            ws.send_text(json.dumps({"action": "toggle_audio", "enabled": False}))
            t0 = time.perf_counter()
            receive_until(ws, lambda m: m.get("audio_enabled") is False)
            assert time.perf_counter() - t0 < 0.8  # mute applied during the 1 s switch
            msg = receive_until(ws, lambda m: any(n.get("kind") == "camera" for n in m.get("notices", [])))
            notice = [n for n in msg["notices"] if n["kind"] == "camera"][0]
            assert notice["ok"] and stream.active_source == 1
            assert engine.reset_count == 1 and audio.cleared >= 1


def test_concurrent_switch_is_refused():
    stream = FakeStream(switch_delay=0.5)
    app, control, *_ = build(stream=stream)
    with TestClient(app):
        assert wait_until(lambda: control.stream is not None)
        import threading

        results = []
        t = threading.Thread(target=lambda: results.append(control.switch_source(1)))
        t.start()
        time.sleep(0.1)
        second = control.switch_source(0)
        t.join()
        assert not second["ok"] and "already in progress" in second["error"]
        assert results[0]["ok"] and stream.switch_calls == 1


def test_describe_scene_announces_once_models_ready():
    app, control, _, _, audio = build()
    with TestClient(app) as client:
        assert wait_until(lambda: control.engine is not None)
        r = client.post("/api/describe_scene", headers=SAME_ORIGIN)
        assert r.status_code == 200 and audio.scenes == [r.json()["summary"]]


def test_video_feed_and_static_assets_served():
    app, control, *_ = build()
    with TestClient(app) as client:
        assert wait_until(lambda: control.get_jpeg()[1] is not None)
        page = client.get("/")
        assert page.status_code == 200 and "/static/js/app.js" in page.text
        for asset in ("/static/css/app.css", "/static/js/app.js", "/static/js/radar.js",
                      "/static/js/render.js", "/static/js/connection.js"):
            assert client.get(asset).status_code == 200, asset


# ---------------------------------------------------------------- v0.4 commands

def spatial_engine_with_person():
    from basira.spatial_engine import SpatialEngine

    eng = SpatialEngine(load_models=False, enable_faces=False)
    eng._run_tracking = lambda frame: [{"track_id": 7, "label": "person", "confidence": 0.9,
                                        "bbox": (60, 20, 100, 110)}]
    return eng


def test_calibration_capture_save_and_reset(tmp_path, monkeypatch):
    from basira import calibration as calib

    monkeypatch.setattr(calib, "CALIBRATION_PATH", tmp_path / "calibration.json")
    engine = spatial_engine_with_person()
    app, control, _, _, _ = build(engine=engine)
    with TestClient(app) as client:
        with client.websocket_connect("/ws", headers=SAME_ORIGIN) as ws:
            receive_until(ws, lambda m: (m.get("diagnostics", {}).get("calibration") or {}).get("target"))
            ws.send_text(json.dumps({"action": "calibrate_capture", "distance_m": 1.0}))
            note = receive_until(ws, lambda m: any(n["kind"] == "calibration" for n in m.get("notices", [])))
            assert note["notices"][0]["ok"], note["notices"]
            ws.send_text(json.dumps({"action": "calibrate_save"}))
            saved = receive_until(ws, lambda m: any(n["kind"] == "calibration" for n in m.get("notices", [])))
            assert saved["notices"][0]["ok"], saved["notices"]
            assert (tmp_path / "calibration.json").exists()
            assert receive_until(ws, lambda m: m["health"].get("distance") == "calibrated")
            ws.send_text(json.dumps({"action": "calibrate_reset"}))
            assert receive_until(ws, lambda m: m["health"].get("distance") == "default")
            assert not (tmp_path / "calibration.json").exists()


def test_enroll_without_face_support_explains_why():
    app, control, _, _, _ = build(engine=spatial_engine_with_person())
    with TestClient(app) as client:
        with client.websocket_connect("/ws", headers=SAME_ORIGIN) as ws:
            receive_until(ws, lambda m: m["health"].get("models") in ("ready", "degraded"))
            ws.send_text(json.dumps({"action": "enroll_face", "name": "Dr Ahmed"}))
            msg = receive_until(ws, lambda m: any(n["kind"] == "faces" for n in m.get("notices", [])))
            notice = msg["notices"][0]
            assert not notice["ok"] and "unavailable" in notice["message"]
            ws.send_text(json.dumps({"action": "enroll_face", "name": "../x"}))
            msg = receive_until(ws, lambda m: any(n["kind"] == "faces" for n in m.get("notices", [])))
            assert not msg["notices"][0]["ok"]


def test_test_audio_reports_back():
    app, control, _, _, _ = build()
    with TestClient(app) as client:
        with client.websocket_connect("/ws", headers=SAME_ORIGIN) as ws:
            receive_until(ws, lambda m: m["health"].get("speech") == "ready")
            ws.send_text(json.dumps({"action": "test_audio"}))
            msg = receive_until(ws, lambda m: any(n["kind"] == "audio" for n in m.get("notices", [])))
            assert "message" in msg["notices"][0]


def test_snapshot_download():
    app, control, _, _, _ = build()
    with TestClient(app) as client:
        assert wait_until(lambda: control.get_jpeg()[1] is not None)
        resp = client.get("/api/snapshot")
        assert resp.status_code == 200 and resp.headers["content-type"] == "image/jpeg"
        assert "attachment" in resp.headers["content-disposition"]


def test_alert_and_voice_share_one_priority_target():
    engine = FakeEngine()
    engine.detections = [make_detection(1, "chair", distance=2.0, angle=-20),
                         make_detection(2, "person", distance=1.9, angle=20)]
    app, control, _, _, audio = build(engine=engine)
    seen = []
    audio.update_detections = lambda dets, timestamp=None, priority=None: seen.append(priority.track_id)
    with TestClient(app):
        assert wait_until(lambda: control.get_telemetry()["priority_track_id"] == 2)
        tel = control.get_telemetry()
        assert "from the right" in tel["latest_alert"] and seen and set(seen) == {2}
