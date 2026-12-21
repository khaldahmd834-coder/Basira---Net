"""Mission-Control web server: dashboard, MJPEG video, telemetry WebSocket.

Start it with `python app.py` (see `python app.py --help`).
"""

from __future__ import annotations

import argparse
import asyncio
from contextlib import asynccontextmanager
import logging
import time
from typing import Any, Dict, List, Optional, Sequence, Set, Union
from urllib.parse import urlparse

from fastapi import Depends, FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from starlette.middleware.trustedhost import TrustedHostMiddleware

from basira import __version__, paths
from basira.commands import CommandError, parse_command, parse_source
from basira.pipeline import MissionControl

logger = logging.getLogger("basira.server")

DEFAULT_ALLOWED_HOSTS = ["127.0.0.1", "localhost"]
TELEMETRY_INTERVAL_S = 0.05


class CameraRequest(BaseModel):
    source: Union[int, str]


class ViewModeRequest(BaseModel):
    mode: str  # "camera", "depth", or "split"


class AudioRequest(BaseModel):
    enabled: bool


def origin_allowed(origin: Optional[str], host: Optional[str]) -> bool:
    """Accept only the dashboard's own page (same host:port) or non-browser clients.

    Combined with the Host allow-list (TrustedHostMiddleware) this blocks
    both cross-site requests and DNS rebinding: a hostile page can neither
    use its own origin nor make the browser send a foreign Host header.
    """
    if not origin:
        return True  # not a browser page (curl, scripts, tests)
    return bool(host) and urlparse(origin).netloc.lower() == host.lower()


def _require_same_origin(request: Request) -> None:
    if not origin_allowed(request.headers.get("origin"), request.headers.get("host")):
        raise HTTPException(status_code=403, detail="cross-origin request refused")


def create_app(
    control: Optional[MissionControl] = None,
    allowed_hosts: Sequence[str] = DEFAULT_ALLOWED_HOSTS,
) -> FastAPI:
    """Build the web app around a MissionControl (injectable for tests)."""
    control = control or MissionControl()

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        control.start()
        logger.info("Basira-Net %s Mission Control is up", __version__)
        try:
            yield
        finally:
            control.stop()
            logger.info("Basira-Net Mission Control stopped cleanly.")

    app = FastAPI(title="Basira-Net Mission Control", version=__version__, lifespan=lifespan)
    app.state.control = control
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=list(allowed_hosts))
    app.mount("/static", StaticFiles(directory=str(paths.WEB_DIR)), name="static")

    same_origin = [Depends(_require_same_origin)]

    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        return FileResponse(paths.WEB_DIR / "index.html", headers={"Cache-Control": "no-cache"})

    @app.get("/api/health")
    async def api_health() -> JSONResponse:
        tel = control.get_telemetry()
        return JSONResponse({
            "version": __version__,
            "health": tel.get("health", {}),
            "source_label": tel.get("source_label"),
            "path_status": tel.get("path_status"),
        })

    @app.get("/video_feed")
    async def video_feed(request: Request) -> StreamingResponse:
        async def frame_generator():
            last_seq = -1
            ticks = 0
            while True:
                seq, jpg = control.get_jpeg()
                if jpg is not None and seq != last_seq:
                    last_seq = seq
                    yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
                ticks += 1
                if ticks % 60 == 0 and await request.is_disconnected():
                    break
                await asyncio.sleep(0.015)

        return StreamingResponse(
            frame_generator(),
            media_type="multipart/x-mixed-replace; boundary=frame",
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/api/snapshot")
    async def api_snapshot() -> Response:
        """The current picture (with overlay) as a JPEG download."""
        _, jpg = control.get_jpeg()
        if jpg is None:
            raise HTTPException(status_code=404, detail="no picture yet")
        name = time.strftime("basira-%Y%m%d-%H%M%S.jpg")
        return Response(jpg, media_type="image/jpeg", headers={
            "Content-Disposition": f'attachment; filename="{name}"', "Cache-Control": "no-store"})

    @app.post("/api/camera", dependencies=same_origin)
    async def api_camera(req: CameraRequest) -> JSONResponse:
        try:
            source = parse_source(req.source)
        except CommandError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from None
        # Opening a camera blocks for seconds; keep the event loop free.
        return JSONResponse(await asyncio.to_thread(control.switch_source, source))

    @app.post("/api/view_mode", dependencies=same_origin)
    async def api_view_mode(req: ViewModeRequest) -> JSONResponse:
        try:
            return JSONResponse({"view_mode": control.set_view_mode(req.mode)})
        except CommandError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from None

    @app.post("/api/audio", dependencies=same_origin)
    async def api_audio(req: AudioRequest) -> JSONResponse:
        return JSONResponse({"audio_enabled": control.set_audio_enabled(req.enabled)})

    @app.post("/api/describe_scene", dependencies=same_origin)
    async def api_describe_scene() -> JSONResponse:
        return JSONResponse(control.describe_scene())

    @app.websocket("/ws")
    async def websocket_endpoint(ws: WebSocket) -> None:
        if not origin_allowed(ws.headers.get("origin"), ws.headers.get("host")):
            logger.warning("Rejected WebSocket from origin %s", ws.headers.get("origin"))
            await ws.close(code=1008)
            return
        await ws.accept()

        notices: List[Dict[str, Any]] = []
        background: Set[asyncio.Task] = set()

        async def run_switch(source: Any) -> None:
            result = await asyncio.to_thread(control.switch_source, source)
            notices.append({"kind": "camera", **result})

        def in_background(kind: str, func: Any, *args: Any) -> None:
            """Run a slow command off the event loop; report the result as a notice."""
            async def run() -> None:
                try:
                    result = await asyncio.to_thread(func, *args)
                except Exception:
                    logger.exception("Dashboard command %s failed", kind)
                    result = {"ok": False, "message": f"{kind} failed (see server console)"}
                notices.append({"kind": kind, **result})
            task = asyncio.create_task(run())
            background.add(task)
            task.add_done_callback(background.discard)

        async def receiver() -> None:
            while True:
                try:
                    raw = await ws.receive_text()
                except WebSocketDisconnect:
                    return
                try:
                    cmd = parse_command(raw)
                except CommandError as exc:
                    logger.warning("Ignored dashboard command: %s", exc)
                    notices.append({"kind": "error", "message": str(exc)})
                    continue
                try:
                    if cmd.action == "switch_source":
                        # Runs in the background so a slow camera never delays
                        # other buttons (mute, view mode) on this connection.
                        task = asyncio.create_task(run_switch(cmd.value))
                        background.add(task)
                        task.add_done_callback(background.discard)
                    elif cmd.action == "set_view_mode":
                        control.set_view_mode(cmd.value)
                    elif cmd.action == "toggle_audio":
                        control.set_audio_enabled(cmd.value)
                    elif cmd.action == "describe_scene":
                        control.describe_scene()
                    elif cmd.action == "test_audio":
                        notices.append({"kind": "audio", **control.test_audio()})
                    elif cmd.action == "enroll_face":
                        in_background("faces", control.enroll_face, cmd.value)
                    elif cmd.action == "calibrate_capture":
                        notices.append({"kind": "calibration", **control.calibration_capture(cmd.value)})
                    elif cmd.action == "calibrate_save":
                        in_background("calibration", control.calibration_save)
                    elif cmd.action == "calibrate_reset":
                        in_background("calibration", control.calibration_reset)
                except Exception:
                    logger.exception("Dashboard command %s failed", cmd.action)
                    notices.append({"kind": "error", "message": f"{cmd.action} failed"})

        recv_task = asyncio.create_task(receiver())
        try:
            while not recv_task.done():
                payload = control.get_telemetry()
                if notices:
                    payload["notices"] = notices[:]
                    notices.clear()
                await ws.send_json(payload)
                await asyncio.sleep(TELEMETRY_INTERVAL_S)
        except Exception:
            # Client went away (the exact exception depends on the server backend).
            pass
        finally:
            recv_task.cancel()

    return app


def main(argv: Optional[Sequence[str]] = None) -> int:
    import uvicorn

    parser = argparse.ArgumentParser(description="Basira-Net Mission Control")
    parser.add_argument("--host", default="127.0.0.1",
                        help="address to listen on (default 127.0.0.1 = this computer only)")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--camera", action="append", default=None, metavar="SOURCE",
                        help="camera index or stream URL to try, in order; repeatable "
                             "(default: 0 then 1)")
    parser.add_argument("--offline", action="store_true",
                        help="never download models; use only what is in models/")
    parser.add_argument("--allow-host", action="append", default=[], metavar="NAME",
                        help="extra Host name/IP allowed to open the dashboard "
                             "(needed with --host 0.0.0.0)")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
    if args.offline:
        paths.enable_offline_mode()
        logger.info("Offline mode: models are loaded from %s only", paths.MODELS_DIR)

    try:
        sources = [parse_source(s) for s in (args.camera or ["0", "1"])]
    except CommandError as exc:
        parser.error(f"--camera: {exc}")

    allowed = list(DEFAULT_ALLOWED_HOSTS) + list(args.allow_host)
    if args.host not in ("0.0.0.0", "::") and args.host not in allowed:
        allowed.append(args.host)
    if args.host in ("0.0.0.0", "::") and not args.allow_host:
        logger.warning("Listening on all interfaces, but only %s may open the dashboard; "
                       "add --allow-host <this-PC-IP> for other devices", allowed)

    app = create_app(MissionControl(sources=sources), allowed_hosts=allowed)
    shown = "127.0.0.1" if args.host in ("0.0.0.0", "::") else args.host
    print(f"\n  Basira-Net (بصيرة) Mission Control {__version__}")
    print(f"  Open in browser: http://{shown}:{args.port}\n")
    uvicorn.run(app, host=args.host, port=args.port, log_level="info",
                timeout_graceful_shutdown=3)
    return 0


# For `uvicorn basira.server:app` / `uvicorn app:app` (default settings).
app = create_app()
