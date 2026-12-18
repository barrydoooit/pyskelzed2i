#!/usr/bin/env python3
"""Example network client for the pyzedskel2 Docker streaming service."""

from __future__ import annotations

import argparse
import asyncio
import inspect
import json
import struct
import time

import websockets


async def run_client(args: argparse.Namespace) -> None:
    url = f"ws://{args.host}:{args.port}/v1/stream"
    connect_kwargs: dict = {"max_size": 32 * 1024 * 1024, "compression": None}
    if args.token:
        sig = inspect.signature(websockets.connect).parameters
        if "additional_headers" in sig:
            connect_kwargs["additional_headers"] = {"X-Zed-Token": args.token}
        elif "extra_headers" in sig:
            connect_kwargs["extra_headers"] = {"X-Zed-Token": args.token}
        else:
            url = f"{url}?token={args.token}"
    modalities = [m.strip() for m in args.modalities.split(",") if m.strip()]
    req = {
        "client_id": args.client_id,
        "modalities": modalities,
        "mode": args.mode,
        "serial": args.serial,
        "origin_mode": args.origin_mode,
        "resolution": args.resolution,
        "fps": args.fps,
        "depth_mode": args.depth_mode,
        "body_format": args.body_format,
        "body_model": args.body_model,
        "color_encoding": args.color_encoding,
        "jpeg_quality": args.jpeg_quality,
        "depth_encoding": args.depth_encoding,
        "max_fps": args.max_fps,
    }
    print(f"Connecting to {url} requesting modalities={modalities} ...")
    async with websockets.connect(url, **connect_kwargs) as ws:
        await ws.send(json.dumps(req))
        t0 = None
        count = 0
        while True:
            msg = await ws.recv()
            if isinstance(msg, str):
                obj = json.loads(msg)
                mtype = obj.get("type")
                if mtype in ("starting", "hello", "error"):
                    print(f"[{mtype}] {json.dumps(obj)[:240]}")
                    if mtype == "error":
                        return
                    if mtype == "hello":
                        t0 = time.monotonic()
                    continue
                hdr, c_len, d_len = obj, 0, 0
            else:
                hdr_len = struct.unpack("<I", msg[:4])[0]
                hdr = json.loads(msg[4 : 4 + hdr_len].decode("utf-8"))
                c_len = int(hdr.get("color_len", 0))
                d_len = int(hdr.get("depth_len", 0))

            if t0 is None:
                t0 = time.monotonic()
            count += 1
            if count == 1 or count % 15 == 0:
                elapsed = max(1e-3, time.monotonic() - t0)
                bodies = hdr.get("bodies", [])
                fusion_info = ""
                if "mean_camera_fused" in hdr:
                    fusion_info = (
                        f" | fused={hdr['mean_camera_fused']:.2f} "
                        f"| stdev={hdr.get('mean_stdev_between_camera_ms', 0.0):.1f}ms"
                    )
                print(
                    f"seq={hdr['frame_seq']:4d} | rx_fps={count/elapsed:5.1f} | "
                    f"cam_fps={hdr['sensor_fps']:5.1f}{fusion_info} | "
                    f"exp_end_ns={hdr['exposure_end_timestamp_ns']} | "
                    f"bodies={len(bodies)} | color={c_len}B | depth={d_len}B"
                )
            if args.frames > 0 and count >= args.frames:
                break


def main() -> None:
    p = argparse.ArgumentParser(description="Remote WebSocket client for pyzedskel2 Docker service")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--token", default="")
    p.add_argument("--client-id", default="remote-cli")
    p.add_argument("--modalities", default="body,color")
    p.add_argument("--mode", choices=["single", "fusion"], default="single")
    p.add_argument("--serial", default=None)
    p.add_argument("--origin-mode", choices=["primary", "world"], default="primary")
    p.add_argument("--resolution", choices=["vga", "hd720", "hd1080", "hd2k"], default="hd720")
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--depth-mode", default="neural_light")
    p.add_argument("--body-format", choices=["18", "34", "38"], default="38")
    p.add_argument("--body-model", choices=["fast", "medium", "accurate"], default="accurate")
    p.add_argument("--color-encoding", choices=["jpeg", "raw_bgrx"], default="jpeg")
    p.add_argument("--jpeg-quality", type=int, default=80)
    p.add_argument("--depth-encoding", choices=["png16", "raw_u16"], default="png16")
    p.add_argument("--max-fps", type=float, default=30.0)
    p.add_argument("--frames", type=int, default=60)
    args = p.parse_args()
    asyncio.run(run_client(args))


if __name__ == "__main__":
    main()
