"""On-demand lifecycle and modality manager for the containerized ZED network service.

The control plane never imports pyzedskel2 or initializes CUDA directly. All ZED hardware
open/capture/inference happens inside an isolated spawn child process (`zed_worker.py`),
guaranteeing true 0 MiB container GPU VRAM (idle P-state) and USB autosuspend when sleeping.
"""

from __future__ import annotations

import asyncio
import glob
import json
import math
import multiprocessing as mp
import struct
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np

from .zed_worker import camera_worker_main, list_devices_isolated

VALID_MODALITIES = {"color", "depth", "body", "imu"}
VALID_CAMERA_VIEWS = {"primary", "all"}
DEFAULT_DETECTION_CONFIDENCE_THRESHOLD = 60.0
DEFAULT_DEPTH_MAX_M = 6.5
MIN_DETECTION_CONFIDENCE_THRESHOLD = 0.0
MAX_DETECTION_CONFIDENCE_THRESHOLD = 100.0
MIN_DEPTH_MAX_M = 0.5
MAX_DEPTH_MAX_M = 40.0
_RES_RANK = {"vga": 0, "hd720": 1, "hd1080": 2, "hd2k": 3}


def parse_camera_views(raw: Any, default: str = "primary") -> str:
    """Validate and normalize camera_views selector ('primary' or 'all')."""
    if raw is None:
        return default
    if isinstance(raw, bool):
        return "all" if raw else "primary"
    val = str(raw).strip().lower()
    if val in VALID_CAMERA_VIEWS:
        return val
    raise ValueError(f"camera_views must be one of {sorted(VALID_CAMERA_VIEWS)}, got {raw!r}")


def parse_confidence_threshold(raw: Any, default: float = DEFAULT_DETECTION_CONFIDENCE_THRESHOLD) -> float:
    """Parse and clamp a body detection confidence threshold into [0.0, 100.0]."""
    if raw is None or isinstance(raw, bool):
        return round(float(default), 2)
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return round(float(default), 2)
    if not math.isfinite(val):
        return round(float(default), 2)
    return round(max(MIN_DETECTION_CONFIDENCE_THRESHOLD, min(MAX_DETECTION_CONFIDENCE_THRESHOLD, val)), 2)


def parse_depth_max_m(raw: Any, default: float = DEFAULT_DEPTH_MAX_M) -> float:
    """Parse and clamp a maximum depth distance (meters) into [0.5, 40.0]."""
    if raw is None or isinstance(raw, bool):
        return round(float(default), 2)
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return round(float(default), 2)
    if not math.isfinite(val):
        return round(float(default), 2)
    return round(max(MIN_DEPTH_MAX_M, min(MAX_DEPTH_MAX_M, val)), 2)


_DEPTH_RANK = {
    "none": 0,
    "performance": 1,
    "quality": 2,
    "ultra": 3,
    "neural_light": 4,
    "neural": 5,
    "neural_plus": 6,
}
_MODEL_RANK = {"fast": 0, "medium": 1, "accurate": 2}


def query_usb_power_states() -> List[Dict[str, str]]:
    """Read sysfs USB runtime power status for attached Stereolabs ZED devices without waking them."""
    out: List[Dict[str, str]] = []
    for vid_path in sorted(glob.glob("/sys/bus/usb/devices/*/idVendor")):
        try:
            vid = Path(vid_path).read_text(encoding="utf-8").strip().lower()
            if vid != "2b03":
                continue
            dev_dir = Path(vid_path).parent
            pid = (dev_dir / "idProduct").read_text(encoding="utf-8").strip().lower()
            prod_p = dev_dir / "product"
            product = prod_p.read_text(encoding="utf-8").strip() if prod_p.exists() else "ZED"
            ctrl_p = dev_dir / "power" / "control"
            st_p = dev_dir / "power" / "runtime_status"
            out.append(
                {
                    "bus_path": dev_dir.name,
                    "vid_pid": f"{vid}:{pid}",
                    "product": product,
                    "power_control": ctrl_p.read_text(encoding="utf-8").strip() if ctrl_p.exists() else "unknown",
                    "runtime_status": st_p.read_text(encoding="utf-8").strip() if st_p.exists() else "unknown",
                }
            )
        except OSError:
            continue
    return out


def query_gpu_telemetry() -> Optional[Dict[str, Any]]:
    """Read metrics for the GPU assigned to this container via nvidia-smi."""
    try:
        raw = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,uuid,memory.used,memory.total,utilization.gpu,pstate,temperature.gpu,power.draw",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            timeout=3,
            text=True,
        ).strip()
        if not raw:
            return None
        parts = [p.strip() for p in raw.splitlines()[0].split(",")]
        if len(parts) < 8:
            return None
        return {
            "name": parts[0],
            "uuid": parts[1],
            "memory_used_mib": float(parts[2]),
            "memory_total_mib": float(parts[3]),
            "gpu_util_pct": float(parts[4]),
            "pstate": parts[5],
            "temperature_c": float(parts[6]),
            "power_draw_w": float(parts[7]),
        }
    except Exception:
        return None


@dataclass(frozen=True)
class PipelineProfile:
    mode: str = "single"
    serial: Optional[str] = None
    resolution: str = "hd720"
    fps: int = 30
    depth_mode: str = "none"
    need_color: bool = False
    need_depth: bool = False
    need_body: bool = False
    need_secondary_views: bool = False
    body_format: str = "38"
    body_model: str = "accurate"
    origin_mode: str = "primary"
    rotate_180: bool = False
    detection_confidence_threshold: float = DEFAULT_DETECTION_CONFIDENCE_THRESHOLD
    depth_max_m: float = DEFAULT_DEPTH_MAX_M


@dataclass
class ClientSession:
    session_id: str
    client_id: str
    modalities: Set[str]
    mode: str = "single"
    serial: Optional[str] = None
    camera_views: str = "primary"
    resolution: str = "hd720"
    fps: int = 30
    depth_mode: str = "neural_light"
    body_format: str = "38"
    body_model: str = "accurate"
    origin_mode: str = "primary"
    rotate_180: bool = False
    detection_confidence_threshold: Optional[float] = None
    depth_max_m: Optional[float] = None
    color_encoding: str = "jpeg"
    jpeg_quality: int = 80
    depth_encoding: str = "png16"
    max_fps: float = 30.0
    queue: asyncio.Queue = field(default_factory=lambda: asyncio.Queue(maxsize=2))
    created_at: float = field(default_factory=time.time)
    last_sent_mono: float = 0.0
    next_send_mono: float = 0.0
    frames_sent: int = 0
    frames_dropped: int = 0

    def needs_binary_frame(self) -> bool:
        return ("color" in self.modalities) or ("depth" in self.modalities)


def pack_binary_frame(header: Dict[str, Any], color_bytes: bytes, depth_bytes: bytes) -> bytes:
    header["color_len"] = len(color_bytes)
    header["depth_len"] = len(depth_bytes)
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    return struct.pack("<I", len(hdr_bytes)) + hdr_bytes + color_bytes + depth_bytes


def pack_multi_binary_frame(
    header: Dict[str, Any],
    view_entries: Sequence[Tuple[Dict[str, Any], bytes, Optional[str], bytes, Optional[str]]],
) -> bytes:
    """Pack a synchronized multi-camera binary frame.

    Each item in *view_entries* is ``(view_meta, color_bytes, color_enc, depth_bytes, depth_enc)``.
    The primary view is placed first so top-level ``color_len`` and ``depth_len`` always describe
    the primary camera payload starting at byte offset 0, while ``header["camera_views"]``
    describes exact byte offsets and lengths for every camera view in the payload.
    """
    chunks: List[bytes] = []
    views_out: List[Dict[str, Any]] = []
    offset = 0
    prim_color_len = 0
    prim_depth_len = 0
    prim_color_enc: Optional[str] = None
    prim_depth_enc: Optional[str] = None

    for idx, (vmeta, c_bytes, c_enc, d_bytes, d_enc) in enumerate(view_entries):
        entry = dict(vmeta)
        c_off = offset
        c_len = len(c_bytes)
        if c_len > 0:
            chunks.append(c_bytes)
            offset += c_len
        d_off = offset
        d_len = len(d_bytes)
        if d_len > 0:
            chunks.append(d_bytes)
            offset += d_len

        entry["color_offset"] = c_off
        entry["color_len"] = c_len
        if c_enc is not None:
            entry["color_encoding"] = c_enc
        entry["depth_offset"] = d_off
        entry["depth_len"] = d_len
        if d_enc is not None:
            entry["depth_encoding"] = d_enc
        views_out.append(entry)

        if idx == 0:
            prim_color_len = c_len
            prim_depth_len = d_len
            prim_color_enc = c_enc
            prim_depth_enc = d_enc

    header["color_len"] = prim_color_len
    header["depth_len"] = prim_depth_len
    if prim_color_enc is not None:
        header["color_encoding"] = prim_color_enc
    if prim_depth_enc is not None:
        header["depth_encoding"] = prim_depth_enc
    header["payload_len"] = offset
    header["camera_views"] = views_out

    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    return struct.pack("<I", len(hdr_bytes)) + hdr_bytes + b"".join(chunks)


class ZedServiceManager:
    """Manages on-demand ZED worker subprocess: 0 MiB container VRAM when idle, union-modality wake on demand."""

    def __init__(
        self,
        idle_timeout_sec: float = 15.0,
        fusion_config_path: str = "/app/config/zed360_config.json",
        default_detection_confidence_threshold: float = DEFAULT_DETECTION_CONFIDENCE_THRESHOLD,
        default_depth_max_m: float = DEFAULT_DEPTH_MAX_M,
    ) -> None:
        self.idle_timeout_sec = max(1.0, float(idle_timeout_sec))
        self.fusion_config_path = fusion_config_path
        self.default_detection_confidence_threshold = parse_confidence_threshold(
            default_detection_confidence_threshold, DEFAULT_DETECTION_CONFIDENCE_THRESHOLD
        )
        self.default_depth_max_m = parse_depth_max_m(default_depth_max_m, DEFAULT_DEPTH_MAX_M)
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._mp_ctx = mp.get_context("spawn")

        self._lock = threading.RLock()
        self._sessions: Dict[str, ClientSession] = {}
        self._manual_wake_profile: Optional[PipelineProfile] = None

        self._state: str = "sleeping"
        self._last_error: Optional[str] = None
        self._active_profile: Optional[PipelineProfile] = None
        self._active_meta: Optional[Dict[str, Any]] = None
        self._last_fps: float = 0.0
        self._total_frames: int = 0
        self._started_at: float = time.time()
        self._last_active_mono: float = 0.0
        self._cooldown_deadline_mono: Optional[float] = None

        self._worker_proc: Optional[Any] = None
        self._worker_stop_event: Optional[Any] = None
        self._worker_demand: Optional[Any] = None
        self._reader_thread: Optional[threading.Thread] = None

        self._reconcile_cond = threading.Condition(self._lock)
        self._shutdown = False
        self._supervisor_thread = threading.Thread(target=self._supervisor_loop, name="zed-supervisor", daemon=True)

    def start(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop
        if not self._supervisor_thread.is_alive():
            self._supervisor_thread.start()

    def shutdown(self) -> None:
        with self._lock:
            self._shutdown = True
            self._sessions.clear()
            self._manual_wake_profile = None
            self._sync_demand_locked()
            self._reconcile_cond.notify_all()
        if self._supervisor_thread.is_alive():
            self._supervisor_thread.join(timeout=12.0)
        self._stop_worker()

    def list_devices(self) -> Dict[str, Any]:
        return list_devices_isolated(timeout_sec=15.0)

    def _sync_demand_locked(self) -> None:
        demand = self._worker_demand
        if demand is None:
            return
        sessions = list(self._sessions.values())
        demand[0] = 1 if any("color" in s.modalities for s in sessions) else 0
        demand[1] = 1 if any("depth" in s.modalities for s in sessions) else 0
        demand[2] = 1 if any("body" in s.modalities for s in sessions) else 0
        demand[3] = 1 if any("imu" in s.modalities for s in sessions) else 0
        demand[4] = 1 if sessions else 0
        if len(demand) > 5:
            demand[5] = 1 if any(s.camera_views == "all" for s in sessions) else 0

    def _compute_desired_profile_locked(self) -> Optional[PipelineProfile]:
        if not self._sessions:
            return self._manual_wake_profile
        sessions = list(self._sessions.values())
        mode = "fusion" if any(s.mode == "fusion" for s in sessions) else "single"
        serial = next((s.serial for s in sessions if s.serial), None)
        res = max((s.resolution for s in sessions), key=lambda r: _RES_RANK.get(r, 1))
        fps = max(int(s.fps) for s in sessions)
        need_color = any("color" in s.modalities for s in sessions)
        need_depth = any("depth" in s.modalities for s in sessions)
        need_body = any("body" in s.modalities for s in sessions)
        need_secondary_views = (mode == "fusion") and any(
            s.camera_views == "all" and ("color" in s.modalities or "depth" in s.modalities)
            for s in sessions
        )
        if need_depth or need_body:
            cand_depths = [s.depth_mode for s in sessions if ("depth" in s.modalities or "body" in s.modalities)]
            depth_mode = max(cand_depths, key=lambda d: _DEPTH_RANK.get(d, 4))
            if depth_mode == "none":
                depth_mode = "neural_light"
        else:
            depth_mode = "none"
        body_format = max((s.body_format for s in sessions), key=lambda f: int(f))
        body_model = max((s.body_model for s in sessions), key=lambda m: _MODEL_RANK.get(m, 2))
        origin_mode = next((s.origin_mode for s in sessions if s.mode == "fusion"), "primary")
        rotate_180 = any(s.rotate_180 for s in sessions)
        if need_body:
            body_thresholds = [
                (
                    s.detection_confidence_threshold
                    if s.detection_confidence_threshold is not None
                    else self.default_detection_confidence_threshold
                )
                for s in sessions
                if "body" in s.modalities
            ]
            det_conf = min(body_thresholds)
        else:
            det_conf = self.default_detection_confidence_threshold
        if need_depth or need_body:
            depth_limits = [
                s.depth_max_m if s.depth_max_m is not None else self.default_depth_max_m
                for s in sessions
                if ("depth" in s.modalities or "body" in s.modalities)
            ]
            depth_max_m = max(depth_limits)
        else:
            depth_max_m = self.default_depth_max_m
        return PipelineProfile(
            mode=mode,
            serial=serial,
            resolution=res,
            fps=fps,
            depth_mode=depth_mode,
            need_color=need_color,
            need_depth=need_depth,
            need_body=need_body,
            need_secondary_views=need_secondary_views,
            body_format=body_format,
            body_model=body_model,
            origin_mode=origin_mode,
            rotate_180=rotate_180,
            detection_confidence_threshold=det_conf,
            depth_max_m=depth_max_m,
        )

    def _reconcile_state_locked(self) -> None:
        desired = self._compute_desired_profile_locked()
        if desired is None:
            return
        worker_alive = self._worker_proc is not None and self._worker_proc.is_alive()
        if worker_alive and self._active_meta is not None and desired == self._active_profile:
            self._state = "running"
        elif desired != self._active_profile:
            self._state = "starting"
            self._last_error = None

    def register_session(self, session: ClientSession) -> None:
        with self._lock:
            self._sessions[session.session_id] = session
            self._manual_wake_profile = None
            self._cooldown_deadline_mono = None
            self._last_active_mono = time.monotonic()
            self._sync_demand_locked()
            self._reconcile_state_locked()
            self._reconcile_cond.notify_all()

    def update_session(self, session_id: str, params: Dict[str, Any]) -> None:
        with self._lock:
            sess = self._sessions.get(session_id)
            if sess is None:
                return
            if "modalities" in params:
                mods = {str(m).lower() for m in params["modalities"]} & VALID_MODALITIES
                if mods:
                    sess.modalities = mods
            if "camera_views" in params and params["camera_views"] is not None:
                try:
                    sess.camera_views = parse_camera_views(params["camera_views"], sess.camera_views)
                except ValueError:
                    pass
            for key in (
                "mode",
                "serial",
                "resolution",
                "depth_mode",
                "body_format",
                "body_model",
                "origin_mode",
                "color_encoding",
                "depth_encoding",
            ):
                if key in params and params[key] is not None:
                    setattr(sess, key, str(params[key]).lower() if key != "serial" else str(params[key]))
            if "fps" in params and params["fps"] is not None:
                sess.fps = max(1, min(100, int(params["fps"])))
            if "jpeg_quality" in params and params["jpeg_quality"] is not None:
                sess.jpeg_quality = max(10, min(100, int(params["jpeg_quality"])))
            if "max_fps" in params and params["max_fps"] is not None:
                sess.max_fps = max(0.5, min(100.0, float(params["max_fps"])))
                sess.next_send_mono = 0.0
            if "rotate_180" in params and params["rotate_180"] is not None:
                sess.rotate_180 = bool(params["rotate_180"])
            if "detection_confidence_threshold" in params:
                raw_conf = params["detection_confidence_threshold"]
                if raw_conf is None:
                    sess.detection_confidence_threshold = None
                elif not isinstance(raw_conf, bool):
                    try:
                        val = float(raw_conf)
                        if math.isfinite(val):
                            sess.detection_confidence_threshold = parse_confidence_threshold(
                                val, self.default_detection_confidence_threshold
                            )
                    except (TypeError, ValueError):
                        pass
            if "depth_max_m" in params:
                raw_depth_max = params["depth_max_m"]
                if raw_depth_max is None:
                    sess.depth_max_m = None
                elif not isinstance(raw_depth_max, bool):
                    try:
                        val = float(raw_depth_max)
                        if math.isfinite(val):
                            sess.depth_max_m = parse_depth_max_m(val, self.default_depth_max_m)
                    except (TypeError, ValueError):
                        pass
            self._sync_demand_locked()
            self._reconcile_state_locked()
            self._reconcile_cond.notify_all()

    def unregister_session(self, session_id: str) -> None:
        with self._lock:
            self._sessions.pop(session_id, None)
            self._sync_demand_locked()
            if not self._sessions and self._manual_wake_profile is None and self._worker_proc is not None:
                self._cooldown_deadline_mono = time.monotonic() + self.idle_timeout_sec
                self._state = "cooldown"
            self._reconcile_cond.notify_all()

    def manual_wake(self, profile: PipelineProfile) -> None:
        with self._lock:
            self._manual_wake_profile = profile
            self._cooldown_deadline_mono = None
            self._reconcile_state_locked()
            self._reconcile_cond.notify_all()

    def manual_sleep(self) -> Dict[str, Any]:
        with self._lock:
            active_n = len(self._sessions)
            self._manual_wake_profile = None
            if active_n == 0:
                self._cooldown_deadline_mono = time.monotonic()
            self._reconcile_cond.notify_all()
        return {"active_sessions": active_n, "sleep_requested": active_n == 0}

    def wait_until_running(
        self, timeout_sec: float = 240.0, session_id: Optional[str] = None
    ) -> Tuple[bool, Optional[Dict[str, Any]], Optional[str]]:
        deadline = time.monotonic() + timeout_sec
        with self._lock:
            while time.monotonic() < deadline and not self._shutdown:
                if session_id is not None and session_id not in self._sessions:
                    return False, None, "Session disconnected"
                desired = self._compute_desired_profile_locked()
                if (
                    self._state == "running"
                    and self._active_meta is not None
                    and (desired is None or self._active_profile == desired)
                ):
                    return True, dict(self._active_meta), None
                if self._state == "error" and self._last_error is not None:
                    return False, None, self._last_error
                self._reconcile_cond.wait(timeout=0.25)
            return False, None, self._last_error or "Timed out waiting for ZED camera to start"

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            prof = self._active_profile
            cooldown_rem = (
                max(0.0, self._cooldown_deadline_mono - time.monotonic())
                if self._cooldown_deadline_mono is not None
                else None
            )
            sessions_info = [
                {
                    "session_id": s.session_id,
                    "client_id": s.client_id,
                    "modalities": sorted(s.modalities),
                    "mode": s.mode,
                    "camera_views": s.camera_views,
                    "frames_sent": s.frames_sent,
                    "frames_dropped": s.frames_dropped,
                }
                for s in self._sessions.values()
            ]
            worker_pid = self._worker_proc.pid if (self._worker_proc is not None and self._worker_proc.is_alive()) else None
            res = {
                "state": self._state,
                "last_error": self._last_error,
                "worker_pid": worker_pid,
                "uptime_sec": round(time.time() - self._started_at, 1),
                "idle_timeout_sec": self.idle_timeout_sec,
                "cooldown_remaining_sec": round(cooldown_rem, 1) if cooldown_rem is not None else None,
                "active_session_count": len(self._sessions),
                "sessions": sessions_info,
                "active_profile": prof.__dict__ if prof is not None else None,
                "camera_meta": dict(self._active_meta) if self._active_meta is not None else None,
                "live_fps": round(self._last_fps, 2),
                "total_frames": self._total_frames,
            }
        res["gpu"] = query_gpu_telemetry()
        res["usb_devices"] = query_usb_power_states()
        return res

    def _stop_worker(self) -> None:
        stop_ev = self._worker_stop_event
        proc = self._worker_proc
        reader = self._reader_thread

        if stop_ev is not None:
            stop_ev.set()

        if proc is not None:
            proc.join(timeout=8.0)
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=3.0)
            if proc.is_alive():
                proc.kill()
                proc.join(timeout=2.0)

        if reader is not None and reader.is_alive():
            reader.join(timeout=3.0)

        with self._lock:
            self._worker_proc = None
            self._worker_stop_event = None
            self._worker_demand = None
            self._reader_thread = None
            self._active_profile = None
            self._active_meta = None
            self._last_fps = 0.0
            self._cooldown_deadline_mono = None
            if self._state != "error":
                self._state = "sleeping"
            self._reconcile_cond.notify_all()

    def _start_worker(self, prof: PipelineProfile) -> Dict[str, Any]:
        stop_ev = self._mp_ctx.Event()
        demand = self._mp_ctx.Array("i", [0, 0, 0, 0, 0, 0], lock=False)
        ready_parent, ready_child = self._mp_ctx.Pipe(duplex=False)
        frame_parent, frame_child = self._mp_ctx.Pipe(duplex=False)

        with self._lock:
            self._worker_demand = demand
            self._sync_demand_locked()

        proc = self._mp_ctx.Process(
            target=camera_worker_main,
            args=(prof.__dict__, self.fusion_config_path, stop_ev, demand, ready_child, frame_child),
            name="zed-camera-worker",
            daemon=True,
        )
        proc.start()
        ready_child.close()
        frame_child.close()

        try:
            deadline = time.monotonic() + 240.0
            got_ready = False
            while time.monotonic() < deadline and not self._shutdown:
                if ready_parent.poll(0.25):
                    got_ready = True
                    break
                if not proc.is_alive():
                    break
            if not got_ready:
                stop_ev.set()
                proc.terminate()
                proc.join(timeout=5.0)
                raise RuntimeError(f"ZED worker exited prematurely during startup (exitcode={proc.exitcode})")
            kind, payload = ready_parent.recv()
            if kind != "ready":
                stop_ev.set()
                proc.join(timeout=5.0)
                raise RuntimeError(str(payload))
            meta = dict(payload)
        except Exception:
            try:
                ready_parent.close()
            except Exception:
                pass
            try:
                frame_parent.close()
            except Exception:
                pass
            with self._lock:
                self._worker_demand = None
            if proc.is_alive():
                stop_ev.set()
                proc.terminate()
                proc.join(timeout=3.0)
            raise
        finally:
            try:
                ready_parent.close()
            except Exception:
                pass

        reader = threading.Thread(
            target=self._reader_loop,
            args=(frame_parent, stop_ev),
            name="zed-frame-reader",
            daemon=True,
        )
        with self._lock:
            self._worker_proc = proc
            self._worker_stop_event = stop_ev
            self._reader_thread = reader
            self._active_profile = prof
            self._active_meta = meta
            self._state = "running"
            self._last_error = None
            self._reconcile_cond.notify_all()
        reader.start()
        return meta

    def _supervisor_loop(self) -> None:
        while True:
            action: Optional[str] = None
            target_profile: Optional[PipelineProfile] = None

            with self._lock:
                if self._shutdown:
                    break
                worker_alive = self._worker_proc is not None and self._worker_proc.is_alive()
                if self._worker_proc is not None and not worker_alive:
                    action = "cleanup_dead"
                else:
                    desired = self._compute_desired_profile_locked()
                    if desired is None:
                        if self._worker_proc is not None:
                            now = time.monotonic()
                            if self._cooldown_deadline_mono is None:
                                self._cooldown_deadline_mono = now + self.idle_timeout_sec
                                self._state = "cooldown"
                            rem = self._cooldown_deadline_mono - now
                            if rem <= 0.0:
                                action = "stop"
                            else:
                                self._reconcile_cond.wait(timeout=min(0.5, rem))
                                continue
                        else:
                            self._state = "sleeping"
                            self._reconcile_cond.wait(timeout=1.0)
                            continue
                    else:
                        self._cooldown_deadline_mono = None
                        if self._worker_proc is None or desired != self._active_profile:
                            action = "start"
                            target_profile = desired
                            self._state = "starting"
                            self._last_error = None
                        else:
                            if self._state != "running" and self._active_meta is not None:
                                self._state = "running"
                                self._reconcile_cond.notify_all()
                            self._reconcile_cond.wait(timeout=0.5)
                            continue

            if action in ("stop", "cleanup_dead"):
                self._stop_worker()
            elif action == "start" and target_profile is not None:
                if self._worker_proc is not None:
                    self._stop_worker()
                try:
                    self._start_worker(target_profile)
                except Exception as exc:
                    with self._lock:
                        self._state = "error"
                        self._last_error = str(exc)
                        self._active_profile = None
                        self._active_meta = None
                        self._reconcile_cond.notify_all()
                    time.sleep(1.0)

    def _enqueue_on_loop(self, sess: ClientSession, payload: Any) -> None:
        if sess.queue.full():
            try:
                sess.queue.get_nowait()
                sess.frames_dropped += 1
            except asyncio.QueueEmpty:
                pass
        try:
            sess.queue.put_nowait(payload)
            sess.frames_sent += 1
        except asyncio.QueueFull:
            sess.frames_dropped += 1

    def _reader_loop(self, frame_conn: Any, stop_ev: Any) -> None:
        try:
            while True:
                try:
                    pkt = frame_conn.recv()
                except (EOFError, OSError):
                    break

                if stop_ev.is_set():
                    continue

                kind = pkt[0]
                if kind == "tick":
                    with self._lock:
                        self._last_fps = float(pkt[1])
                        self._total_frames += 1
                    continue
                if kind == "capture_error":
                    with self._lock:
                        self._last_error = f"capture error: {pkt[1]}"
                    continue
                if kind != "frame":
                    continue

                if len(pkt) >= 7:
                    _, base_meta, bodies_cache, imu_cache, color_pkt, depth_pkt, views_pkt = pkt[:7]
                else:
                    _, base_meta, bodies_cache, imu_cache, color_pkt, depth_pkt = pkt[:6]
                    views_pkt = None

                now_mono = time.monotonic()
                with self._lock:
                    self._last_fps = float(base_meta["sensor_fps"])
                    self._total_frames += 1
                    active_fps = self._active_profile.fps if self._active_profile is not None else 0
                    sessions = list(self._sessions.values())

                if not sessions or self._loop is None:
                    continue

                due: List[ClientSession] = []
                for s in sessions:
                    if s.max_fps <= 0 or (active_fps > 0 and s.max_fps >= active_fps - 1e-6):
                        due.append(s)
                        continue
                    step = 1.0 / s.max_fps
                    tol = min(0.004, step * 0.08)
                    if s.next_send_mono <= 0.0 or (now_mono + tol) >= s.next_send_mono:
                        due.append(s)
                        if s.next_send_mono <= 0.0 or (now_mono - s.next_send_mono) > step:
                            s.next_send_mono = now_mono + step
                        else:
                            s.next_send_mono += step
                if not due:
                    continue

                color_arr = None
                if color_pkt is not None and any("color" in s.modalities for s in due):
                    c_shape, c_raw = color_pkt
                    color_arr = np.frombuffer(c_raw, dtype=np.uint8).reshape(c_shape)

                depth_arr = None
                if depth_pkt is not None and any("depth" in s.modalities for s in due):
                    d_shape, d_raw = depth_pkt
                    depth_arr = np.frombuffer(d_raw, dtype=np.uint16).reshape(d_shape)

                jpeg_cache: Dict[Tuple[str, int], bytes] = {}
                png16_cache: Dict[str, bytes] = {}

                def _encode_color(cache_key: str, pkt_c: Optional[Tuple[Tuple[int, ...], bytes]], arr_c: Optional[np.ndarray], enc: str, q: int) -> Tuple[bytes, Optional[str]]:
                    if pkt_c is None:
                        return b"", None
                    if enc == "raw_bgrx":
                        return pkt_c[1], "raw_bgrx"
                    k = (cache_key, q)
                    if k not in jpeg_cache:
                        if arr_c is None:
                            arr_c = np.frombuffer(pkt_c[1], dtype=np.uint8).reshape(pkt_c[0])
                        ok, buf = cv2.imencode(".jpg", arr_c[:, :, :3], [int(cv2.IMWRITE_JPEG_QUALITY), q])
                        jpeg_cache[k] = buf.tobytes() if ok else b""
                    return jpeg_cache[k], "jpeg"

                def _encode_depth(cache_key: str, pkt_d: Optional[Tuple[Tuple[int, ...], bytes]], arr_d: Optional[np.ndarray], enc: str) -> Tuple[bytes, Optional[str]]:
                    if pkt_d is None:
                        return b"", None
                    if enc == "raw_u16":
                        return pkt_d[1], "raw_u16"
                    if cache_key not in png16_cache:
                        if arr_d is None:
                            arr_d = np.frombuffer(pkt_d[1], dtype=np.uint16).reshape(pkt_d[0])
                        ok, buf = cv2.imencode(".png", arr_d, [int(cv2.IMWRITE_PNG_COMPRESSION), 1])
                        png16_cache[cache_key] = buf.tobytes() if ok else b""
                    return png16_cache[cache_key], "png16"

                for sess in due:
                    sess.last_sent_mono = now_mono
                    hdr = dict(base_meta)
                    hdr["modalities"] = sorted(sess.modalities)
                    if "body" in sess.modalities and bodies_cache is not None:
                        hdr["bodies"] = bodies_cache
                    if "imu" in sess.modalities and imu_cache is not None:
                        hdr["imu"] = imu_cache

                    if sess.camera_views == "all" and views_pkt is not None:
                        if not sess.needs_binary_frame():
                            hdr["camera_views"] = [dict(vm) for vm, _, _ in views_pkt]
                            payload: Any = ("text", json.dumps(hdr, separators=(",", ":")))
                        else:
                            packed_entries: List[Tuple[Dict[str, Any], bytes, Optional[str], bytes, Optional[str]]] = []
                            for v_meta, v_cpkt, v_dpkt in views_pkt:
                                sn = str(v_meta["serial"])
                                is_prim = bool(v_meta.get("is_primary"))
                                c_b, c_e = (
                                    _encode_color(
                                        "__primary__" if is_prim else sn,
                                        v_cpkt,
                                        color_arr if is_prim else None,
                                        sess.color_encoding,
                                        sess.jpeg_quality,
                                    )
                                    if "color" in sess.modalities
                                    else (b"", None)
                                )
                                d_b, d_e = (
                                    _encode_depth(
                                        "__primary__" if is_prim else sn,
                                        v_dpkt,
                                        depth_arr if is_prim else None,
                                        sess.depth_encoding,
                                    )
                                    if "depth" in sess.modalities
                                    else (b"", None)
                                )
                                packed_entries.append((v_meta, c_b, c_e, d_b, d_e))
                            payload = ("bytes", pack_multi_binary_frame(hdr, packed_entries))
                    elif not sess.needs_binary_frame():
                        payload = ("text", json.dumps(hdr, separators=(",", ":")))
                    else:
                        c_bytes, c_enc = (
                            _encode_color("__primary__", color_pkt, color_arr, sess.color_encoding, sess.jpeg_quality)
                            if "color" in sess.modalities
                            else (b"", None)
                        )
                        if c_enc is not None:
                            hdr["color_encoding"] = c_enc
                        d_bytes, d_enc = (
                            _encode_depth("__primary__", depth_pkt, depth_arr, sess.depth_encoding)
                            if "depth" in sess.modalities
                            else (b"", None)
                        )
                        if d_enc is not None:
                            hdr["depth_encoding"] = d_enc
                        payload = ("bytes", pack_binary_frame(hdr, c_bytes, d_bytes))

                    self._loop.call_soon_threadsafe(self._enqueue_on_loop, sess, payload)
        finally:
            try:
                frame_conn.close()
            except Exception:
                pass
            with self._lock:
                self._reconcile_cond.notify_all()
