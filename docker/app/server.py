"""Network-facing FastAPI + WebSocket server for the pyzedskel2 Docker service."""

from __future__ import annotations

import asyncio
import hmac
import json
import os
import time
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


def _extract_client_tx_ns(raw_value: Any) -> Optional[int]:
    if isinstance(raw_value, int) and not isinstance(raw_value, bool):
        return raw_value
    return None


def _make_time_payload(
    msg_type: str,
    server_rx_ns: int,
    client_tx_ns: Optional[int] = None,
    seq: Any = None,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "type": msg_type,
        "server_rx_ns": server_rx_ns,
        "server_tx_ns": time.time_ns(),
        "server_monotonic_ns": time.monotonic_ns(),
    }
    if client_tx_ns is not None:
        payload["client_tx_ns"] = client_tx_ns
    if seq is not None:
        payload["seq"] = seq
    return payload


@asynccontextmanager
async def lifespan(_app: FastAPI):
    manager.start(asyncio.get_running_loop())
    try:
        yield
    finally:
        manager.shutdown()


app = FastAPI(title="pyzedskel2 On-Demand ZED Service", version="1.0.2", lifespan=lifespan)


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


@app.get("/v1/time")
async def server_time(
    client_tx_ns: Optional[int] = Query(default=None),
    x_zed_token: Optional[str] = Header(default=None),
) -> Dict[str, Any]:
    rx_ns = time.time_ns()
    _check_token(x_zed_token)
    return _make_time_payload("time", rx_ns, client_tx_ns=client_tx_ns)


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
        ok, meta, err = await asyncio.to_thread(manager.wait_until_running, 240.0, sid)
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
    send_lock = asyncio.Lock()

    async def _send_text(text: str) -> None:
        async with send_lock:
            await ws.send_text(text)

    async def _send_bytes(data: bytes) -> None:
        async with send_lock:
            await ws.send_bytes(data)

    async def _close_ws(code: int) -> None:
        async with send_lock:
            await ws.close(code=code)

    async def _handle_ping(cmd: Dict[str, Any], rx_ns: int) -> None:
        client_tx_ns = _extract_client_tx_ns(cmd.get("client_tx_ns"))
        seq = cmd.get("seq")
        # Capture server_tx_ns inside send_lock so any socket send queueing is
        # included in (server_tx_ns - server_rx_ns) and subtracted from RTT/offset.
        async with send_lock:
            payload = _make_time_payload("pong", rx_ns, client_tx_ns=client_tx_ns, seq=seq)
            await ws.send_text(json.dumps(payload))

    try:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + 15.0
        req: Optional[Dict[str, Any]] = None
        while True:
            remaining = deadline - loop.time()
            if remaining <= 0:
                raise asyncio.TimeoutError()
            raw_msg = await asyncio.wait_for(ws.receive_text(), timeout=remaining)
            rx_ns = time.time_ns()
            try:
                obj = json.loads(raw_msg)
            except json.JSONDecodeError:
                await _send_text(json.dumps({"type": "error", "detail": "Invalid JSON message"}))
                await _close_ws(code=4400)
                return
            if not isinstance(obj, dict):
                await _send_text(json.dumps({"type": "error", "detail": "Expected JSON object"}))
                await _close_ws(code=4400)
                return
            if obj.get("type") == "ping":
                await _handle_ping(obj, rx_ns)
                continue
            req = obj
            break

        mods = {str(m).lower() for m in req.get("modalities", ["body"])} & VALID_MODALITIES
        if not mods:
            await _send_text(json.dumps({"type": "error", "detail": f"modalities must intersect {sorted(VALID_MODALITIES)}"}))
            await _close_ws(code=4400)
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
        await _send_text(json.dumps({"type": "starting", "session_id": sid, "modalities": sorted(mods)}))

        async def _receiver() -> None:
            while True:
                msg_text = await ws.receive_text()
                rx_ns = time.time_ns()
                try:
                    cmd = json.loads(msg_text)
                except json.JSONDecodeError:
                    continue
                if not isinstance(cmd, dict):
                    continue
                if cmd.get("type") == "ping":
                    await _handle_ping(cmd, rx_ns)
                else:
                    manager.update_session(sid, cmd)

        async def _streamer() -> None:
            assert sess is not None
            ok, meta, err = await asyncio.to_thread(manager.wait_until_running, 240.0, sid)
            if not ok:
                await _send_text(json.dumps({"type": "error", "detail": err or "Camera startup failed"}))
                await _close_ws(code=1011)
                return
            await _send_text(
                json.dumps(
                    {
                        "type": "hello",
                        "session_id": sid,
                        "modalities": sorted(sess.modalities),
                        "camera_meta": meta,
                    }
                )
            )
            while True:
                kind, payload = await sess.queue.get()
                if kind == "text":
                    await _send_text(payload)
                else:
                    await _send_bytes(payload)

        recv_task = asyncio.create_task(_receiver())
        stream_task = asyncio.create_task(_streamer())
        try:
            done, pending = await asyncio.wait(
                {recv_task, stream_task},
                return_when=asyncio.FIRST_COMPLETED,
            )
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
            for task in done:
                exc = task.exception()
                if exc is not None and not isinstance(
                    exc, (WebSocketDisconnect, asyncio.CancelledError, ConnectionError)
                ):
                    raise exc
        finally:
            for task in (recv_task, stream_task):
                if not task.done():
                    task.cancel()
            await asyncio.gather(recv_task, stream_task, return_exceptions=True)
    except (WebSocketDisconnect, asyncio.TimeoutError, ConnectionError):
        pass
    finally:
        if sess is not None:
            manager.unregister_session(sid)
