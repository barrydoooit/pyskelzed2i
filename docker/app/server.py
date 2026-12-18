"""Network-facing FastAPI + WebSocket server for the pyzedskel2 Docker service."""

from __future__ import annotations

import asyncio
import hmac
import json
import os
import uuid
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, Header, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.responses import Response
from pydantic import BaseModel, Field

from .zed_manager import (
    VALID_MODALITIES,
    ClientSession,
    PipelineProfile,
    ZedServiceManager,
)

IDLE_TIMEOUT_SEC = float(os.environ.get("ZED_IDLE_TIMEOUT_SEC", "15"))
FUSION_CONFIG = os.environ.get("ZED_FUSION_CONFIG", "/app/config/zed360_config.json")
API_TOKEN = os.environ.get("ZED_API_TOKEN", "").strip()

manager = ZedServiceManager(idle_timeout_sec=IDLE_TIMEOUT_SEC, fusion_config_path=FUSION_CONFIG)


def _check_token(token: Optional[str]) -> None:
    if API_TOKEN and not hmac.compare_digest(token or "", API_TOKEN):
        raise HTTPException(status_code=401, detail="Invalid or missing API token")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    manager.start(asyncio.get_running_loop())
    try:
        yield
    finally:
        manager.shutdown()


app = FastAPI(title="pyzedskel2 On-Demand ZED Service", version="1.0.1", lifespan=lifespan)


class WakeRequest(BaseModel):
    modalities: List[str] = Field(default_factory=lambda: ["color", "body"])
    mode: str = "single"
    serial: Optional[str] = None
    resolution: str = "hd720"
    fps: int = 30
    depth_mode: str = "neural_light"
    body_format: str = "38"
    body_model: str = "accurate"
    origin_mode: str = "primary"
    rotate_180: bool = False


@app.get("/v1/health")
async def health() -> Dict[str, Any]:
    return {"ok": True}


@app.get("/v1/status")
async def status(x_zed_token: Optional[str] = Header(default=None)) -> Dict[str, Any]:
    _check_token(x_zed_token)
    return manager.get_status()


@app.get("/v1/devices")
async def devices(x_zed_token: Optional[str] = Header(default=None)) -> Dict[str, Any]:
    _check_token(x_zed_token)
    return await asyncio.to_thread(manager.list_devices)


@app.post("/v1/wake")
async def wake(req: WakeRequest, x_zed_token: Optional[str] = Header(default=None)) -> Dict[str, Any]:
    _check_token(x_zed_token)
    mods = {m.lower() for m in req.modalities} & VALID_MODALITIES
    if not mods:
        mods = {"color"}
    need_depth = "depth" in mods
    need_body = "body" in mods
    dm = req.depth_mode.lower() if (need_depth or need_body) else "none"
    prof = PipelineProfile(
        mode=req.mode.lower(),
        serial=req.serial,
        resolution=req.resolution.lower(),
        fps=req.fps,
        depth_mode=dm,
        need_color="color" in mods,
        need_depth=need_depth,
        need_body=need_body,
        body_format=req.body_format,
        body_model=req.body_model.lower(),
        origin_mode=req.origin_mode.lower(),
        rotate_180=req.rotate_180,
    )
    manager.manual_wake(prof)
    ok, meta, err = await asyncio.to_thread(manager.wait_until_running, 240.0)
    if not ok:
        raise HTTPException(status_code=503, detail=err or "Failed to wake ZED camera")
    return {"status": "running", "camera_meta": meta}


@app.post("/v1/sleep")
async def sleep(x_zed_token: Optional[str] = Header(default=None)) -> Dict[str, Any]:
    _check_token(x_zed_token)
    return manager.manual_sleep()


@app.get("/v1/snapshot")
async def snapshot(
    modalities: str = Query(default="color,body"),
    mode: str = Query(default="single"),
    serial: Optional[str] = Query(default=None),
    origin_mode: str = Query(default="primary"),
    resolution: str = Query(default="hd720"),
    depth_mode: str = Query(default="neural_light"),
    body_format: str = Query(default="38"),
    body_model: str = Query(default="accurate"),
    jpeg_quality: int = Query(default=85, ge=10, le=100),
    output: str = Query(default="json", pattern="^(json|jpeg)$"),
    x_zed_token: Optional[str] = Header(default=None),
) -> Response:
    _check_token(x_zed_token)
    mods = {m.strip().lower() for m in modalities.split(",") if m.strip()} & VALID_MODALITIES
    if output == "jpeg":
        mods = {"color"}
    if not mods:
        mods = {"body"}

    sid = f"snap-{uuid.uuid4().hex[:8]}"
    sess = ClientSession(
        session_id=sid,
        client_id="http-snapshot",
        modalities=mods,
        mode=mode.lower(),
        serial=serial.strip() if serial and serial.strip() else None,
        origin_mode=origin_mode.lower(),
        resolution=resolution.lower(),
        depth_mode=depth_mode.lower(),
        body_format=body_format,
        body_model=body_model.lower(),
        jpeg_quality=jpeg_quality,
    )
    manager.register_session(sess)
    try:
        ok, meta, err = await asyncio.to_thread(manager.wait_until_running, 240.0)
        if not ok:
            raise HTTPException(status_code=503, detail=err or "Camera failed to start")
        kind, data = await asyncio.wait_for(sess.queue.get(), timeout=15.0)
        if output == "jpeg":
            if kind != "bytes":
                raise HTTPException(status_code=500, detail="Expected binary color payload")
            hdr_len = int.from_bytes(data[:4], "little")
            hdr = json.loads(data[4 : 4 + hdr_len].decode("utf-8"))
            c_len = int(hdr.get("color_len", 0))
            jpeg_bytes = data[4 + hdr_len : 4 + hdr_len + c_len]
            return Response(content=jpeg_bytes, media_type="image/jpeg")
        if kind == "text":
            body = json.loads(data)
            body["camera_meta"] = meta
            return Response(content=json.dumps(body), media_type="application/json")
        hdr_len = int.from_bytes(data[:4], "little")
        hdr = json.loads(data[4 : 4 + hdr_len].decode("utf-8"))
        hdr["camera_meta"] = meta
        return Response(content=json.dumps(hdr), media_type="application/json")
    finally:
        manager.unregister_session(sid)


@app.websocket("/v1/stream")
async def stream_ws(ws: WebSocket) -> None:
    if API_TOKEN:
        token = ws.query_params.get("token") or ws.headers.get("x-zed-token")
        if not hmac.compare_digest(token or "", API_TOKEN):
            await ws.close(code=4401, reason="Unauthorized")
            return
    await ws.accept()
    sid = f"ws-{uuid.uuid4().hex[:10]}"
    sess: Optional[ClientSession] = None
    sender_task: Optional[asyncio.Task] = None

    try:
        init_raw = await asyncio.wait_for(ws.receive_text(), timeout=15.0)
        req = json.loads(init_raw)
        mods = {str(m).lower() for m in req.get("modalities", ["body"])} & VALID_MODALITIES
        if not mods:
            await ws.send_text(json.dumps({"type": "error", "detail": f"modalities must intersect {sorted(VALID_MODALITIES)}"}))
            await ws.close(code=4400)
            return

        sess = ClientSession(
            session_id=sid,
            client_id=str(req.get("client_id", sid)),
            modalities=mods,
            mode=str(req.get("mode", "single")).lower(),
            serial=str(req["serial"]) if req.get("serial") else None,
            resolution=str(req.get("resolution", "hd720")).lower(),
            fps=max(1, min(100, int(req.get("fps", 30)))),
            depth_mode=str(req.get("depth_mode", "neural_light")).lower(),
            body_format=str(req.get("body_format", "38")),
            body_model=str(req.get("body_model", "accurate")).lower(),
            origin_mode=str(req.get("origin_mode", "primary")).lower(),
            rotate_180=bool(req.get("rotate_180", False)),
            color_encoding=str(req.get("color_encoding", "jpeg")).lower(),
            jpeg_quality=max(10, min(100, int(req.get("jpeg_quality", 80)))),
            depth_encoding=str(req.get("depth_encoding", "png16")).lower(),
            max_fps=max(0.5, min(100.0, float(req.get("max_fps", 30.0)))),
        )
        manager.register_session(sess)
        await ws.send_text(json.dumps({"type": "starting", "session_id": sid, "modalities": sorted(mods)}))

        ok, meta, err = await asyncio.to_thread(manager.wait_until_running, 240.0)
        if not ok:
            await ws.send_text(json.dumps({"type": "error", "detail": err or "Camera startup failed"}))
            await ws.close(code=1011)
            return

        await ws.send_text(
            json.dumps(
                {
                    "type": "hello",
                    "session_id": sid,
                    "modalities": sorted(sess.modalities),
                    "camera_meta": meta,
                }
            )
        )

        async def _sender() -> None:
            assert sess is not None
            while True:
                kind, payload = await sess.queue.get()
                if kind == "text":
                    await ws.send_text(payload)
                else:
                    await ws.send_bytes(payload)

        sender_task = asyncio.create_task(_sender())

        while True:
            msg_text = await ws.receive_text()
            try:
                cmd = json.loads(msg_text)
            except json.JSONDecodeError:
                continue
            if cmd.get("type") == "ping":
                await ws.send_text(json.dumps({"type": "pong"}))
            else:
                manager.update_session(sid, cmd)
    except (WebSocketDisconnect, asyncio.TimeoutError):
        pass
    finally:
        if sender_task is not None:
            sender_task.cancel()
        if sess is not None:
            manager.unregister_session(sid)
