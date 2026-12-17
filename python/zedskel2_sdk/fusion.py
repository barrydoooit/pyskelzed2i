"""
Multi-camera official `sl::Fusion` zero-copy Python wrapper (`Zed2iFusionSensor` & `FusionFrameGuard`).

Provides a single-device API feel identical to `Zed2iSensor` (`with sensor:`, `wait_frame()`,
`FrameGuard` subclass with fused `bodies`, primary camera `color_bgrx` / `depth_mm` / `depth_m`,
and primary per-frame `get_exposure_end_timestamp_ns()`), while optionally exposing synchronized
secondary camera views, 6-DoF camera poses, and official `sl::FusionMetrics`.
"""

from __future__ import annotations

import ctypes
import os
from ctypes import (
    POINTER,
    Structure,
    byref,
    c_char_p,
    c_float,
    c_int,
    c_int32,
    c_size_t,
    c_uint8,
    c_uint16,
    c_uint32,
    c_uint64,
    c_void_p,
)
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from .sensor import (
    ZS2_BODY_FORMAT_38,
    ZS2_BODY_MODEL_ACCURATE,
    ZS2_COORD_LEFT_HANDED_Y_UP,
    ZS2_DEPTH_NEURAL,
    ZS2_RESOLUTION_HD1080,
    ZS2_STREAM_DEFAULT,
    BodyFormat,
    CameraIntrinsics,
    FrameGuard,
    StereoCalibration,
    _CZs2CameraIntrinsics,
    _CZs2FrameView,
    _CZs2StereoCalibration,
    _intrinsics_from_c,
    _load_sdk_lib,
    bone_connections_for_format,
    joint_names_for_format,
)

ZS2_MAX_FUSION_CAMERAS = 8


class FusionOriginMode(IntEnum):
    PRIMARY_CAMERA = 0  # Re-anchor all poses by inv(T_world_primary) so primary camera is (0, 0, 0)
    WORLD = 1           # Preserve ZED360 / supplied world coordinate origin verbatim


ZS2_FUSION_ORIGIN_PRIMARY_CAMERA = int(FusionOriginMode.PRIMARY_CAMERA)
ZS2_FUSION_ORIGIN_WORLD = int(FusionOriginMode.WORLD)


class _CZs2FusionCameraSpec(Structure):
    _fields_ = [
        ("serial", c_char_p),
        ("svo_path", c_char_p),
        ("ip_address", c_char_p),
        ("port", c_uint16),
        ("has_pose", c_uint8),
        ("override_gravity", c_uint8),
        ("rotate_180", c_int32),
        ("sdk_gpu_id", c_int32),
        ("_pad", c_int32),
        ("pose_4x4", c_float * 16),
    ]


class _CZs2FusionConfig(Structure):
    _fields_ = [
        ("config_json_path", c_char_p),
        ("primary_serial", c_char_p),
        ("cameras", POINTER(_CZs2FusionCameraSpec)),
        ("camera_count", c_uint32),
        ("origin_mode", c_int32),
        ("resolution", c_int32),
        ("fps", c_int32),
        ("depth_mode", c_int32),
        ("body_format", c_int32),
        ("body_model", c_int32),
        ("coordinate_system", c_int32),
        ("stream_flags", c_uint32),
        ("enable_body_fitting", c_int32),
        ("enable_body_tracking_id", c_int32),
        ("override_gravity", c_int32),
        ("minimum_keypoints_threshold", c_int32),
        ("minimum_cameras_threshold", c_int32),
        ("sdk_gpu_id", c_int32),
        ("sdk_verbose", c_int32),
        ("detection_confidence_threshold", c_float),
        ("skeleton_smoothing", c_float),
        ("depth_min_m", c_float),
        ("depth_max_m", c_float),
        ("sync_window_ms", c_float),
        ("max_lateness_ms", c_float),
    ]


class _CZs2FusionCameraMetrics(Structure):
    _fields_ = [
        ("image_timestamp_ns", c_uint64),
        ("imu_timestamp_ns", c_uint64),
        ("exposure_end_timestamp_ns", c_uint64),
        ("serial_number", c_uint32),
        ("image_sync_trigger", c_uint32),
        ("sender_state", c_int32),
        ("is_present", c_uint32),
        ("received_fps", c_float),
        ("received_latency_ms", c_float),
        ("synced_latency_ms", c_float),
        ("ratio_detection", c_float),
        ("delta_ts_ms", c_float),
        ("width", c_uint32),
        ("height", c_uint32),
        ("is_primary", c_uint32),
        ("_pad0", c_uint32),
        ("_pad1", c_uint32),
    ]


class _CZs2FusionCameraFrame(Structure):
    _fields_ = [
        ("metrics", _CZs2FusionCameraMetrics),
        ("color_bgrx", POINTER(c_uint8)),
        ("depth_mm", POINTER(c_uint16)),
        ("depth_m", POINTER(c_float)),
    ]


class _CZs2FusionFrameView(Structure):
    _fields_ = [
        ("base", _CZs2FrameView),
        ("mean_camera_fused", c_float),
        ("mean_stdev_between_camera_ms", c_float),
        ("camera_count", c_uint32),
        ("primary_camera_index", c_uint32),
        ("cameras", _CZs2FusionCameraFrame * ZS2_MAX_FUSION_CAMERAS),
    ]


def _bind_fusion_api(lib: ctypes.CDLL) -> ctypes.CDLL:
    if getattr(lib, "_zs2_fusion_bound", False):
        return lib

    lib.zs2_fusion_default_config.argtypes = [POINTER(_CZs2FusionConfig)]
    lib.zs2_fusion_default_config.restype = None

    lib.zs2_fusion_open.argtypes = [POINTER(_CZs2FusionConfig), c_char_p, c_size_t]
    lib.zs2_fusion_open.restype = c_void_p

    lib.zs2_fusion_close.argtypes = [c_void_p]
    lib.zs2_fusion_close.restype = None

    lib.zs2_fusion_start.argtypes = [c_void_p, c_char_p, c_size_t]
    lib.zs2_fusion_start.restype = c_int

    lib.zs2_fusion_stop.argtypes = [c_void_p]
    lib.zs2_fusion_stop.restype = None

    lib.zs2_fusion_wait_frame.argtypes = [c_void_p, c_uint64, c_int32, POINTER(_CZs2FusionFrameView)]
    lib.zs2_fusion_wait_frame.restype = c_int

    lib.zs2_fusion_get_latest_frame.argtypes = [c_void_p, POINTER(_CZs2FusionFrameView)]
    lib.zs2_fusion_get_latest_frame.restype = c_int

    lib.zs2_fusion_release_frame.argtypes = [c_void_p, POINTER(_CZs2FusionFrameView)]
    lib.zs2_fusion_release_frame.restype = None

    lib.zs2_fusion_reset_skeleton.argtypes = [c_void_p]
    lib.zs2_fusion_reset_skeleton.restype = c_int

    lib.zs2_fusion_get_memory_rss_mb.argtypes = [c_void_p, POINTER(c_float), POINTER(c_float)]
    lib.zs2_fusion_get_memory_rss_mb.restype = None

    lib.zs2_fusion_get_primary_serial.argtypes = [c_void_p]
    lib.zs2_fusion_get_primary_serial.restype = c_char_p

    lib.zs2_fusion_get_pipeline_name.argtypes = [c_void_p]
    lib.zs2_fusion_get_pipeline_name.restype = c_char_p

    lib.zs2_fusion_get_camera_count.argtypes = [c_void_p]
    lib.zs2_fusion_get_camera_count.restype = c_int

    lib.zs2_fusion_get_camera_serial.argtypes = [c_void_p, c_int]
    lib.zs2_fusion_get_camera_serial.restype = c_char_p

    lib.zs2_fusion_get_camera_pose.argtypes = [c_void_p, c_int, POINTER(c_float)]
    lib.zs2_fusion_get_camera_pose.restype = c_int

    lib.zs2_fusion_get_resolution.argtypes = [c_void_p, POINTER(c_uint32), POINTER(c_uint32)]
    lib.zs2_fusion_get_resolution.restype = None

    lib.zs2_fusion_get_body_format.argtypes = [c_void_p]
    lib.zs2_fusion_get_body_format.restype = c_int

    lib.zs2_fusion_get_intrinsics.argtypes = [
        c_void_p,
        POINTER(_CZs2CameraIntrinsics),
        POINTER(_CZs2CameraIntrinsics),
    ]
    lib.zs2_fusion_get_intrinsics.restype = None

    lib.zs2_fusion_get_camera_intrinsics.argtypes = [c_void_p, c_int, POINTER(_CZs2CameraIntrinsics)]
    lib.zs2_fusion_get_camera_intrinsics.restype = c_int

    lib.zs2_fusion_get_stereo_calibration.argtypes = [c_void_p, POINTER(_CZs2StereoCalibration)]
    lib.zs2_fusion_get_stereo_calibration.restype = None

    lib.zs2_fusion_project_camera_to_depth.argtypes = [c_void_p, POINTER(c_float), POINTER(c_float)]
    lib.zs2_fusion_project_camera_to_depth.restype = None

    lib.zs2_fusion_project_camera_to_color.argtypes = [c_void_p, POINTER(c_float), POINTER(c_float)]
    lib.zs2_fusion_project_camera_to_color.restype = None

    lib.zs2_fusion_map_depth_to_color.argtypes = [c_void_p, c_int, c_int, c_float, POINTER(c_float)]
    lib.zs2_fusion_map_depth_to_color.restype = c_int

    lib.zs2_fusion_deproject_depth_to_camera.argtypes = [c_void_p, c_int, c_int, c_float, POINTER(c_float)]
    lib.zs2_fusion_deproject_depth_to_camera.restype = c_int

    lib._zs2_fusion_bound = True
    return lib


@dataclass(frozen=True)
class FusionCameraSpec:
    """Programmatic specification for one camera participating in `Zed2iFusionSensor`."""

    serial: Union[str, int]
    pose_4x4: Optional[np.ndarray] = None        # (4, 4) float32/float64 row-major T_world_cam (meters)
    override_gravity: bool = False               # False = IMU gravity leveled; True = strict rigid pose_4x4
    rotate_180: bool = False
    svo_path: Optional[os.PathLike | str] = None
    ip_address: Optional[str] = None             # Optional LAN sender IP (None = local INTRA_PROCESS)
    port: int = 0
    sdk_gpu_id: int = -1


class FusionCameraView:
    """Synchronized per-camera metrics, raw timestamps, and zero-copy RGB/Depth view inside a `FusionFrameGuard`."""

    def __init__(self, parent: "FusionFrameGuard", cf: _CZs2FusionCameraFrame) -> None:
        self._parent = parent
        self._cf = cf
        m = cf.metrics
        self.serial_number: int = int(m.serial_number)
        self.serial: str = str(self.serial_number)
        self.is_primary: bool = bool(m.is_primary)
        self.is_present: bool = bool(m.is_present)
        self.sender_state: int = int(m.sender_state)
        self.received_fps: float = float(m.received_fps)
        self.received_latency_ms: float = float(m.received_latency_ms)
        self.synced_latency_ms: float = float(m.synced_latency_ms)
        self.ratio_detection: float = float(m.ratio_detection)
        self.delta_ts_ms: float = float(m.delta_ts_ms)
        self.width: int = int(m.width)
        self.height: int = int(m.height)
        self.image_timestamp_ns: int = int(m.image_timestamp_ns)
        self.imu_timestamp_ns: int = int(m.imu_timestamp_ns)
        self.exposure_end_timestamp_ns: int = int(m.exposure_end_timestamp_ns)
        self.image_sync_trigger: bool = bool(m.image_sync_trigger)

    @property
    def exposure_end_timestamp_sec(self) -> float:
        return float(self.exposure_end_timestamp_ns) * 1e-9

    @property
    def color_bgrx(self) -> Optional[np.ndarray]:
        self._parent._require_open()
        if not bool(self._cf.color_bgrx) or self.width == 0 or self.height == 0:
            return None
        arr = np.ctypeslib.as_array(self._cf.color_bgrx, shape=(self.height, self.width, 4))
        arr.flags.writeable = False
        return arr

    @property
    def depth_mm(self) -> Optional[np.ndarray]:
        self._parent._require_open()
        if not bool(self._cf.depth_mm) or self.width == 0 or self.height == 0:
            return None
        arr = np.ctypeslib.as_array(self._cf.depth_mm, shape=(self.height, self.width))
        arr.flags.writeable = False
        return arr

    @property
    def depth_m(self) -> Optional[np.ndarray]:
        self._parent._require_open()
        if not bool(self._cf.depth_m) or self.width == 0 or self.height == 0:
            return None
        arr = np.ctypeslib.as_array(self._cf.depth_m, shape=(self.height, self.width))
        arr.flags.writeable = False
        return arr


class FusionFrameGuard(FrameGuard):
    """RAII zero-copy multi-camera Fusion frame; subclasses `FrameGuard` for 100% single-device API compatibility."""

    def __init__(
        self,
        lib: Optional[ctypes.CDLL],
        dev_ptr: Optional[c_void_p],
        fview: _CZs2FusionFrameView,
        _owner: Optional["Zed2iFusionSensor"] = None,
    ) -> None:
        self._fview = fview
        super().__init__(lib, dev_ptr, fview.base, _owner=_owner)  # type: ignore[arg-type]

        self.mean_camera_fused: float = float(fview.mean_camera_fused)
        self.mean_stdev_between_camera_ms: float = float(fview.mean_stdev_between_camera_ms)
        self.primary_camera_index: int = int(fview.primary_camera_index)

        n_cams = min(int(fview.camera_count), ZS2_MAX_FUSION_CAMERAS)
        self.camera_views: List[FusionCameraView] = [
            FusionCameraView(self, fview.cameras[i]) for i in range(n_cams)
        ]

    def get_camera_view(self, serial_or_index: Union[str, int]) -> Optional[FusionCameraView]:
        if isinstance(serial_or_index, int) and 0 <= serial_or_index < len(self.camera_views):
            return self.camera_views[serial_or_index]
        target = str(serial_or_index).strip()
        for cv in self.camera_views:
            if cv.serial == target:
                return cv
        return None

    def release(self) -> None:
        if self._released:
            return
        self._released = True
        dev = self._dev
        self._dev = None
        if self._lib is not None and dev and (self._owner is None or self._owner._dev):
            self._lib.zs2_fusion_release_frame(dev, byref(self._fview))


class Zed2iFusionSensor:
    """High-level zero-copy multi-camera `sl::Fusion` sensor with single-device `Zed2iSensor` ergonomics."""

    def __init__(
        self,
        *,
        config_path: Optional[os.PathLike | str] = None,
        cameras: Optional[Sequence[Union[FusionCameraSpec, str, int]]] = None,
        primary_serial: Optional[Union[str, int]] = None,
        origin_mode: int = ZS2_FUSION_ORIGIN_PRIMARY_CAMERA,
        resolution: int = ZS2_RESOLUTION_HD1080,
        fps: int = 30,
        depth_mode: int = ZS2_DEPTH_NEURAL,
        body_format: int = ZS2_BODY_FORMAT_38,
        body_model: int = ZS2_BODY_MODEL_ACCURATE,
        coordinate_system: int = ZS2_COORD_LEFT_HANDED_Y_UP,
        stream_flags: int = ZS2_STREAM_DEFAULT,
        enable_body_fitting: bool = True,
        enable_body_tracking_id: bool = True,
        override_gravity: Optional[bool] = None,
        detection_confidence_threshold: float = 40.0,
        minimum_keypoints_threshold: int = -1,
        minimum_cameras_threshold: int = -1,
        skeleton_smoothing: float = 0.0,
        depth_min_m: float = 0.3,
        depth_max_m: float = 10.0,
        sync_window_ms: float = 0.0,
        max_lateness_ms: float = 50.0,
        sdk_gpu_id: int = -1,
        sdk_verbose: int = 0,
        lib_path: Optional[os.PathLike | str] = None,
    ) -> None:
        self._lib = _bind_fusion_api(_load_sdk_lib(lib_path))
        cfg = _CZs2FusionConfig()
        self._lib.zs2_fusion_default_config(byref(cfg))

        self._json_b = str(Path(config_path).expanduser()).encode("utf-8") if config_path is not None else None
        self._prim_b = (
            str(primary_serial).strip().encode("utf-8")
            if primary_serial is not None and str(primary_serial).strip()
            else None
        )

        # Keep byte buffers alive during zs2_fusion_open
        self._cam_bytes: List[bytes] = []
        c_specs_arr = None
        if cameras is not None and len(cameras) > 0:
            if len(cameras) > ZS2_MAX_FUSION_CAMERAS:
                raise ValueError(f"At most {ZS2_MAX_FUSION_CAMERAS} cameras are supported in Fusion mode")
            c_specs_arr = (_CZs2FusionCameraSpec * len(cameras))()
            for idx, item in enumerate(cameras):
                spec = item if isinstance(item, FusionCameraSpec) else FusionCameraSpec(serial=item)
                sn_b = str(spec.serial).strip().encode("utf-8")
                self._cam_bytes.append(sn_b)
                cs = c_specs_arr[idx]
                cs.serial = sn_b
                if spec.svo_path is not None:
                    svo_b = str(Path(spec.svo_path).expanduser()).encode("utf-8")
                    self._cam_bytes.append(svo_b)
                    cs.svo_path = svo_b
                else:
                    cs.svo_path = None
                if spec.ip_address is not None and str(spec.ip_address).strip():
                    ip_b = str(spec.ip_address).strip().encode("utf-8")
                    self._cam_bytes.append(ip_b)
                    cs.ip_address = ip_b
                    cs.port = int(spec.port)
                else:
                    cs.ip_address = None
                    cs.port = 0
                if spec.pose_4x4 is not None:
                    mat = np.asarray(spec.pose_4x4, dtype=np.float32)
                    if mat.shape != (4, 4):
                        raise ValueError(f"pose_4x4 must have shape (4, 4), got {mat.shape}")
                    flat = mat.reshape(16)
                    for k in range(16):
                        cs.pose_4x4[k] = float(flat[k])
                    cs.has_pose = 1
                else:
                    cs.has_pose = 0
                cs.override_gravity = 1 if spec.override_gravity else 0
                cs.rotate_180 = 1 if spec.rotate_180 else 0
                cs.sdk_gpu_id = int(spec.sdk_gpu_id)
                cs._pad = 0

        cfg.config_json_path = self._json_b
        cfg.primary_serial = self._prim_b
        cfg.cameras = c_specs_arr if c_specs_arr is not None else None
        cfg.camera_count = len(cameras) if cameras is not None else 0
        cfg.origin_mode = int(origin_mode)
        cfg.resolution = int(resolution)
        cfg.fps = int(fps)
        cfg.depth_mode = int(depth_mode)
        cfg.body_format = int(body_format)
        cfg.body_model = int(body_model)
        cfg.coordinate_system = int(coordinate_system)
        cfg.stream_flags = int(stream_flags)
        cfg.enable_body_fitting = 1 if enable_body_fitting else 0
        cfg.enable_body_tracking_id = 1 if enable_body_tracking_id else 0
        cfg.override_gravity = -1 if override_gravity is None else (1 if override_gravity else 0)
        cfg.minimum_keypoints_threshold = int(minimum_keypoints_threshold)
        cfg.minimum_cameras_threshold = int(minimum_cameras_threshold)
        cfg.sdk_gpu_id = int(sdk_gpu_id)
        cfg.sdk_verbose = int(sdk_verbose)
        cfg.detection_confidence_threshold = float(detection_confidence_threshold)
        cfg.skeleton_smoothing = float(skeleton_smoothing)
        cfg.depth_min_m = float(depth_min_m)
        cfg.depth_max_m = float(depth_max_m)
        cfg.sync_window_ms = float(sync_window_ms)
        cfg.max_lateness_ms = float(max_lateness_ms)

        err = ctypes.create_string_buffer(512)
        self._dev = self._lib.zs2_fusion_open(byref(cfg), err, len(err))
        if not self._dev:
            raise RuntimeError(f"zs2_fusion_open failed: {err.value.decode('utf-8', 'replace')}")
        self._last_seq: int = 0

    @property
    def serial(self) -> str:
        """Primary camera serial number (matches `Zed2iSensor.serial`)."""
        return self._lib.zs2_fusion_get_primary_serial(self._dev).decode("utf-8", "replace")

    @property
    def primary_serial(self) -> str:
        return self.serial

    @property
    def model_name(self) -> str:
        return f"ZED Fusion ({self.camera_count}x)"

    @property
    def pipeline_name(self) -> str:
        return self._lib.zs2_fusion_get_pipeline_name(self._dev).decode("utf-8", "replace")

    @property
    def camera_count(self) -> int:
        return int(self._lib.zs2_fusion_get_camera_count(self._dev))

    @property
    def camera_serials(self) -> Tuple[str, ...]:
        return tuple(
            self._lib.zs2_fusion_get_camera_serial(self._dev, i).decode("utf-8", "replace")
            for i in range(self.camera_count)
        )

    @property
    def resolution(self) -> Tuple[int, int]:
        w = c_uint32(0)
        h = c_uint32(0)
        self._lib.zs2_fusion_get_resolution(self._dev, byref(w), byref(h))
        return int(w.value), int(h.value)

    @property
    def body_format(self) -> BodyFormat:
        return BodyFormat(int(self._lib.zs2_fusion_get_body_format(self._dev)))

    @property
    def joint_names(self) -> Tuple[str, ...]:
        return joint_names_for_format(self.body_format)

    @property
    def bone_connections(self) -> Tuple[Tuple[int, int], ...]:
        return bone_connections_for_format(self.body_format)

    def _resolve_camera_index(self, serial_or_index: Union[str, int]) -> int:
        if isinstance(serial_or_index, int) and 0 <= serial_or_index < self.camera_count:
            return serial_or_index
        target = str(serial_or_index).strip()
        for i, sn in enumerate(self.camera_serials):
            if sn == target:
                return i
        raise KeyError(f"Camera {serial_or_index!r} not in Fusion cameras {self.camera_serials}")

    def get_camera_pose(self, serial_or_index: Union[str, int]) -> np.ndarray:
        """Return `(4, 4)` `float32` camera-to-Fusion-origin transform matrix `T_origin_cam`."""
        idx = self._resolve_camera_index(serial_or_index)
        buf = (c_float * 16)()
        if self._lib.zs2_fusion_get_camera_pose(self._dev, idx, buf) != 0:
            raise RuntimeError(f"Failed to read pose for camera index {idx}")
        return np.ctypeslib.as_array(buf).reshape(4, 4).copy()

    def get_camera_poses(self) -> Dict[str, np.ndarray]:
        return {sn: self.get_camera_pose(i) for i, sn in enumerate(self.camera_serials)}

    def get_camera_intrinsics(self, serial_or_index: Union[str, int]) -> CameraIntrinsics:
        idx = self._resolve_camera_index(serial_or_index)
        intr = _CZs2CameraIntrinsics()
        if self._lib.zs2_fusion_get_camera_intrinsics(self._dev, idx, byref(intr)) != 0:
            raise RuntimeError(f"Failed to read intrinsics for camera index {idx}")
        return _intrinsics_from_c(intr)

    def start(self) -> None:
        self._last_seq = 0
        err = ctypes.create_string_buffer(512)
        if self._lib.zs2_fusion_start(self._dev, err, len(err)) != 0:
            raise RuntimeError(f"zs2_fusion_start failed: {err.value.decode('utf-8', 'replace')}")

    def stop(self) -> None:
        if self._dev:
            self._lib.zs2_fusion_stop(self._dev)

    def close(self) -> None:
        if self._dev:
            self._lib.zs2_fusion_close(self._dev)
            self._dev = None

    def reset_skeleton(self) -> None:
        self._lib.zs2_fusion_reset_skeleton(self._dev)

    def get_memory_rss_mb(self) -> Tuple[float, float]:
        host_mb = c_float(0.0)
        worker_mb = c_float(0.0)
        self._lib.zs2_fusion_get_memory_rss_mb(self._dev, byref(host_mb), byref(worker_mb))
        return float(host_mb.value), float(worker_mb.value)

    def get_intrinsics(self) -> Tuple[CameraIntrinsics, CameraIntrinsics]:
        depth_c = _CZs2CameraIntrinsics()
        color_c = _CZs2CameraIntrinsics()
        self._lib.zs2_fusion_get_intrinsics(self._dev, byref(depth_c), byref(color_c))
        return _intrinsics_from_c(depth_c), _intrinsics_from_c(color_c)

    def get_stereo_calibration(self) -> StereoCalibration:
        cal_c = _CZs2StereoCalibration()
        self._lib.zs2_fusion_get_stereo_calibration(self._dev, byref(cal_c))
        return StereoCalibration(
            left=_intrinsics_from_c(cal_c.left),
            right=_intrinsics_from_c(cal_c.right),
            baseline_m=float(cal_c.baseline_m),
            translation_m=(
                float(cal_c.translation_m[0]),
                float(cal_c.translation_m[1]),
                float(cal_c.translation_m[2]),
            ),
            rotation_vec=(
                float(cal_c.rotation_vec[0]),
                float(cal_c.rotation_vec[1]),
                float(cal_c.rotation_vec[2]),
            ),
        )

    def wait_frame(self, timeout_ms: int = 1000) -> Optional[FusionFrameGuard]:
        v = _CZs2FusionFrameView()
        rc = self._lib.zs2_fusion_wait_frame(self._dev, c_uint64(self._last_seq), c_int32(timeout_ms), byref(v))
        if rc == 1:
            self._last_seq = int(v.base.frame_seq)
            return FusionFrameGuard(self._lib, self._dev, v, _owner=self)
        if rc == 0:
            return None
        raise RuntimeError("zs2_fusion_wait_frame failed (fusion stopped)")

    def get_latest_frame(self) -> Optional[FusionFrameGuard]:
        v = _CZs2FusionFrameView()
        rc = self._lib.zs2_fusion_get_latest_frame(self._dev, byref(v))
        if rc == 1:
            self._last_seq = int(v.base.frame_seq)
            return FusionFrameGuard(self._lib, self._dev, v, _owner=self)
        return None

    def project_camera_to_depth(self, xyz_m: Tuple[float, float, float]) -> Tuple[float, float]:
        inp = (c_float * 3)(float(xyz_m[0]), float(xyz_m[1]), float(xyz_m[2]))
        out = (c_float * 2)()
        self._lib.zs2_fusion_project_camera_to_depth(self._dev, inp, out)
        return float(out[0]), float(out[1])

    def project_camera_to_color(self, xyz_m: Tuple[float, float, float]) -> Tuple[float, float]:
        inp = (c_float * 3)(float(xyz_m[0]), float(xyz_m[1]), float(xyz_m[2]))
        out = (c_float * 2)()
        self._lib.zs2_fusion_project_camera_to_color(self._dev, inp, out)
        return float(out[0]), float(out[1])

    def map_depth_to_color(self, dx: int, dy: int, depth_mm: float) -> Optional[Tuple[float, float]]:
        out = (c_float * 2)()
        if self._lib.zs2_fusion_map_depth_to_color(self._dev, int(dx), int(dy), c_float(depth_mm), out) != 0:
            return None
        return float(out[0]), float(out[1])

    def deproject_depth_to_camera(self, dx: int, dy: int, depth_mm: float) -> Optional[Tuple[float, float, float]]:
        out = (c_float * 3)()
        if self._lib.zs2_fusion_deproject_depth_to_camera(self._dev, int(dx), int(dy), c_float(depth_mm), out) != 0:
            return None
        return float(out[0]), float(out[1]), float(out[2])

    def __enter__(self) -> "Zed2iFusionSensor":
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
