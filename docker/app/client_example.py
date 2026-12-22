#!/usr/bin/env python3
"""Example network client and client-side clock sync helper for the pyzedskel2 Docker service."""

from __future__ import annotations

import argparse
import asyncio
import http.client
import inspect
import json
import struct
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable, Deque, Dict, Optional, Tuple

try:
    import websockets
except ImportError:
    websockets = None  # type: ignore[assignment]


@dataclass(frozen=True)
class ClockSample:
    """Single 4-timestamp (NTP-style) clock probe measurement."""

    t1_ns: int
    t2_ns: int
    t3_ns: int
    t4_ns: int
    rtt_ns: int
    offset_ns: int
    server_monotonic_ns: Optional[int] = None


class ClockSync:
    """Client-side 4-timestamp clock offset estimator.

    Sign convention:
        offset_ns = server_clock_ns - client_clock_ns
        client_ts_ns = server_ts_ns - offset_ns

    Works with either client Unix wall clock (`time.time_ns`) or client monotonic
    clock (`time.monotonic_ns`), using pure arbitrary-precision integer arithmetic
    so 19-digit nanosecond timestamps never lose precision to float64 rounding.
    """

    def __init__(
        self,
        window_size: int = 8,
        top_k: int = 3,
        clock_fn: Callable[[], int] = time.time_ns,
    ) -> None:
        self.window_size = max(1, int(window_size))
        self.top_k = max(1, int(top_k))
        self.clock_fn = clock_fn
        self._samples: Deque[ClockSample] = deque(maxlen=self.window_size)
        self._next_seq: int = 1
        self._offset_ns: Optional[int] = None
        self._min_rtt_ns: Optional[int] = None

    def reset(self) -> None:
        self._samples.clear()
        self._offset_ns = None
        self._min_rtt_ns = None

    def make_ping(self, seq: Optional[int] = None) -> Tuple[int, Dict[str, Any]]:
        if seq is None:
            seq = self._next_seq
            self._next_seq += 1
        t1_ns = int(self.clock_fn())
        return t1_ns, {"type": "ping", "client_tx_ns": t1_ns, "seq": seq}

    def record_pong(
        self,
        t1_ns: int,
        t2_ns: int,
        t3_ns: int,
        t4_ns: int,
        server_monotonic_ns: Optional[int] = None,
    ) -> Optional[ClockSample]:
        if t4_ns < t1_ns or t3_ns < t2_ns:
            return None
        rtt_ns = (t4_ns - t1_ns) - (t3_ns - t2_ns)
        if rtt_ns < 0:
            return None
        offset_ns = ((t2_ns - t1_ns) + (t3_ns - t4_ns)) // 2
        sample = ClockSample(
            t1_ns=t1_ns,
            t2_ns=t2_ns,
            t3_ns=t3_ns,
            t4_ns=t4_ns,
            rtt_ns=rtt_ns,
            offset_ns=offset_ns,
            server_monotonic_ns=server_monotonic_ns,
        )
        self._samples.append(sample)
        self._recompute()
        return sample

    def record_pong_message(
        self,
        msg: Dict[str, Any],
        t4_ns: Optional[int] = None,
        fallback_t1_ns: Optional[int] = None,
    ) -> Optional[ClockSample]:
        rx_ns = int(self.clock_fn()) if t4_ns is None else int(t4_ns)
        t1_raw = msg.get("client_tx_ns", fallback_t1_ns)
        t2_raw = msg.get("server_rx_ns")
        t3_raw = msg.get("server_tx_ns")
        if not all(isinstance(v, int) and not isinstance(v, bool) for v in (t1_raw, t2_raw, t3_raw)):
            return None
        mono_raw = msg.get("server_monotonic_ns")
        mono_ns = mono_raw if (isinstance(mono_raw, int) and not isinstance(mono_raw, bool)) else None
        return self.record_pong(t1_raw, t2_raw, t3_raw, rx_ns, server_monotonic_ns=mono_ns)

    def _recompute(self) -> None:
        if not self._samples:
            self._offset_ns = None
            self._min_rtt_ns = None
            return
        ranked = sorted(self._samples, key=lambda s: s.rtt_ns)
        best = ranked[: min(self.top_k, len(ranked))]
        self._min_rtt_ns = best[0].rtt_ns
        offsets = sorted(s.offset_ns for s in best)
        mid = len(offsets) // 2
        if len(offsets) % 2 == 1:
            self._offset_ns = offsets[mid]
        else:
            self._offset_ns = (offsets[mid - 1] + offsets[mid]) // 2

    @property
    def ready(self) -> bool:
        return self._offset_ns is not None

    @property
    def sample_count(self) -> int:
        return len(self._samples)

    @property
    def samples(self) -> Tuple[ClockSample, ...]:
        return tuple(self._samples)

    @property
    def offset_ns(self) -> Optional[int]:
        return self._offset_ns

    @property
    def offset_ms(self) -> Optional[float]:
        return None if self._offset_ns is None else self._offset_ns / 1e6

    @property
    def min_rtt_ns(self) -> Optional[int]:
        return self._min_rtt_ns

    @property
    def min_rtt_ms(self) -> Optional[float]:
        return None if self._min_rtt_ns is None else self._min_rtt_ns / 1e6

    @property
    def max_error_ms(self) -> Optional[float]:
        return None if self._min_rtt_ns is None else self._min_rtt_ns / 2e6

    def to_client_ns(self, server_ts_ns: int) -> int:
        if self._offset_ns is None:
            raise RuntimeError("ClockSync has no valid samples yet")
        return int(server_ts_ns) - self._offset_ns


def sync_clock_http(
    host: str,
    port: int = 8765,
    token: str = "",
    samples: int = 8,
    timeout_sec: float = 5.0,
    clock_sync: Optional[ClockSync] = None,
) -> ClockSync:
    """Measure server-vs-client clock offset over a persistent HTTP/1.1 connection to GET /v1/time."""
    n = max(1, int(samples))
    sync = clock_sync if clock_sync is not None else ClockSync(window_size=n, top_k=min(3, n))
    headers = {"X-Zed-Token": token} if token else {}
    conn = http.client.HTTPConnection(host, port, timeout=timeout_sec)
    try:
        for _ in range(n):
            t1_ns = int(sync.clock_fn())
            conn.request("GET", f"/v1/time?client_tx_ns={t1_ns}", headers=headers)
            resp = conn.getresponse()
            body = resp.read()
            t4_ns = int(sync.clock_fn())
            if resp.status != 200:
                raise RuntimeError(
                    f"GET /v1/time failed with HTTP {resp.status}: {body.decode('utf-8', 'replace')}"
                )
            sync.record_pong_message(json.loads(body.decode("utf-8")), t4_ns=t4_ns, fallback_t1_ns=t1_ns)
    finally:
        conn.close()
    return sync


async def sync_clock_ws_pre_subscribe(
    ws: Any,
    clock_sync: ClockSync,
    samples: int = 8,
    spacing_sec: float = 0.005,
    timeout_sec: float = 2.0,
) -> int:
    """Run a quiet pre-subscription ping/pong burst on an open /v1/stream WebSocket."""
    valid = 0
    for i in range(max(1, int(samples))):
        t1_ns, ping_msg = clock_sync.make_ping()
        await ws.send(json.dumps(ping_msg))
        raw = await asyncio.wait_for(ws.recv(), timeout=timeout_sec)
        t4_ns = int(clock_sync.clock_fn())
        if not isinstance(raw, str):
            continue
        obj = json.loads(raw)
        if obj.get("type") == "error":
            raise RuntimeError(obj.get("detail", "Server returned error during clock sync"))
        if obj.get("type") != "pong":
            continue
        sample = clock_sync.record_pong_message(obj, t4_ns=t4_ns, fallback_t1_ns=t1_ns)
        if sample is None:
            return valid
        valid += 1
        if spacing_sec > 0 and i + 1 < samples:
            await asyncio.sleep(spacing_sec)
    return valid


async def run_client(args: argparse.Namespace) -> None:
    if websockets is None:
        raise RuntimeError("The 'websockets' package is required for WebSocket streaming (pip install websockets)")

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
    req: Dict[str, Any] = {
        "client_id": args.client_id,
        "modalities": modalities,
        "mode": args.mode,
        "serial": args.serial,
        "camera_views": args.camera_views,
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
    if args.detection_confidence_threshold is not None:
        req["detection_confidence_threshold"] = args.detection_confidence_threshold
    if args.depth_max_m is not None:
        req["depth_max_m"] = args.depth_max_m

    clock_sync: Optional[ClockSync] = None
    if args.clock_sync_samples > 0:
        clock_fn = time.monotonic_ns if args.clock_sync_clock == "monotonic" else time.time_ns
        n = max(1, int(args.clock_sync_samples))
        clock_sync = ClockSync(window_size=n, top_k=min(3, n), clock_fn=clock_fn)

    print(f"Connecting to {url} requesting modalities={modalities} camera_views={args.camera_views} ...")
    async with websockets.connect(url, **connect_kwargs) as ws:
        if clock_sync is not None:
            valid = await sync_clock_ws_pre_subscribe(ws, clock_sync, samples=args.clock_sync_samples)
            if valid > 0 and clock_sync.ready:
                print(
                    f"[clock_sync] init ({args.clock_sync_clock}) samples={clock_sync.sample_count} "
                    f"offset={clock_sync.offset_ms:+.3f}ms min_rtt={clock_sync.min_rtt_ms:.3f}ms "
                    f"max_err=+/-{clock_sync.max_error_ms:.3f}ms"
                )
            else:
                print("[clock_sync] server pong did not include timestamps; using raw server timestamps")

        await ws.send(json.dumps(req))

        loop = asyncio.get_running_loop()
        pending_pongs: Dict[Any, Tuple[int, asyncio.Future]] = {}
        sync_task: Optional[asyncio.Task] = None

        async def _periodic_sync_loop() -> None:
            assert clock_sync is not None
            while True:
                await asyncio.sleep(args.clock_sync_interval)
                valid_in_burst = 0
                for i in range(max(1, int(args.clock_sync_samples))):
                    t1_ns, ping_msg = clock_sync.make_ping()
                    seq = ping_msg["seq"]
                    fut: asyncio.Future = loop.create_future()
                    pending_pongs[seq] = (t1_ns, fut)
                    await ws.send(json.dumps(ping_msg))
                    try:
                        sample = await asyncio.wait_for(fut, timeout=2.0)
                    except asyncio.TimeoutError:
                        pending_pongs.pop(seq, None)
                        break
                    if sample is not None:
                        valid_in_burst += 1
                    if i + 1 < args.clock_sync_samples:
                        await asyncio.sleep(0.01)
                if valid_in_burst > 0 and clock_sync.ready:
                    print(
                        f"[clock_sync] refresh ({args.clock_sync_clock}) samples={clock_sync.sample_count} "
                        f"offset={clock_sync.offset_ms:+.3f}ms min_rtt={clock_sync.min_rtt_ms:.3f}ms "
                        f"max_err=+/-{clock_sync.max_error_ms:.3f}ms"
                    )

        if clock_sync is not None and args.clock_sync_interval > 0:
            sync_task = asyncio.create_task(_periodic_sync_loop())

        t0 = None
        count = 0
        try:
            while True:
                msg = await ws.recv()
                rx_ns = int(clock_sync.clock_fn()) if clock_sync is not None else 0
                if isinstance(msg, str):
                    obj = json.loads(msg)
                    mtype = obj.get("type")
                    if mtype == "pong":
                        if clock_sync is not None:
                            pending = pending_pongs.pop(obj.get("seq"), None)
                            fallback_t1 = pending[0] if pending is not None else None
                            sample = clock_sync.record_pong_message(obj, t4_ns=rx_ns, fallback_t1_ns=fallback_t1)
                            if pending is not None and not pending[1].done():
                                pending[1].set_result(sample)
                        continue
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
                    views_info = ""
                    if "camera_views" in hdr:
                        parts = [
                            f"{v['serial']}:c={v.get('color_len',0)}B,d={v.get('depth_len',0)}B,dt={v.get('delta_ts_ms',0.0):+.1f}ms"
                            for v in hdr["camera_views"]
                        ]
                        views_info = " | views=[" + "; ".join(parts) + "]"
                    ts_info = f"exp_end_ns={hdr['exposure_end_timestamp_ns']}"
                    if clock_sync is not None and clock_sync.ready:
                        ts_info += f" | client_exp_end_ns={clock_sync.to_client_ns(hdr['exposure_end_timestamp_ns'])}"
                    print(
                        f"seq={hdr['frame_seq']:4d} | rx_fps={count/elapsed:5.1f} | "
                        f"cam_fps={hdr['sensor_fps']:5.1f}{fusion_info} | "
                        f"{ts_info} | "
                        f"bodies={len(bodies)} | color={c_len}B | depth={d_len}B{views_info}"
                    )
                if args.frames > 0 and count >= args.frames:
                    break
        finally:
            if sync_task is not None:
                sync_task.cancel()
                await asyncio.gather(sync_task, return_exceptions=True)


def main() -> None:
    p = argparse.ArgumentParser(description="Remote WebSocket client for pyzedskel2 Docker service")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--token", default="")
    p.add_argument("--client-id", default="remote-cli")
    p.add_argument("--modalities", default="body,color")
    p.add_argument("--mode", choices=["single", "fusion"], default="single")
    p.add_argument("--serial", default=None)
    p.add_argument("--camera-views", choices=["primary", "all"], default="primary")
    p.add_argument("--origin-mode", choices=["primary", "world"], default="primary")
    p.add_argument("--resolution", choices=["vga", "hd720", "hd1080", "hd2k"], default="hd720")
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--depth-mode", default="neural_light")
    p.add_argument("--body-format", choices=["18", "34", "38"], default="38")
    p.add_argument("--body-model", choices=["fast", "medium", "accurate"], default="accurate")
    p.add_argument("--detection-confidence-threshold", type=float, default=None)
    p.add_argument("--depth-max-m", type=float, default=None)
    p.add_argument("--color-encoding", choices=["jpeg", "raw_bgrx"], default="jpeg")
    p.add_argument("--jpeg-quality", type=int, default=80)
    p.add_argument("--depth-encoding", choices=["png16", "raw_u16"], default="png16")
    p.add_argument("--max-fps", type=float, default=30.0)
    p.add_argument("--frames", type=int, default=60)
    p.add_argument(
        "--clock-sync-samples",
        type=int,
        default=8,
        help="4-timestamp ping/pong samples per sync burst (0 disables client clock sync)",
    )
    p.add_argument(
        "--clock-sync-interval",
        type=float,
        default=0.0,
        help="Seconds between periodic mid-stream clock-sync refreshes (0 = initial sync only)",
    )
    p.add_argument(
        "--clock-sync-clock",
        choices=["wall", "monotonic"],
        default="wall",
        help="Client clock domain to convert frame timestamps into",
    )
    args = p.parse_args()
    asyncio.run(run_client(args))


if __name__ == "__main__":
    main()
