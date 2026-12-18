"""
Zero-copy Python binding for `zedskel2_sdk.dll` (Windows x64) and `libzedskel2_sdk.so` (Linux).

Wraps the official Stereolabs ZED C++ SDK for ZED 2i (and other IMU-equipped ZED stereo cameras)
to provide real-time multi-modal streaming (RGB, millimeter/meter Depth, Stereo Right RGB,
Depth Confidence, BodyIndex mask, IMU telemetry, and official Stereolabs 3D Skeletons:
BODY_18 / BODY_34 / BODY_38 with HUMAN_BODY_FAST / MEDIUM / ACCURATE).
"""

from __future__ import annotations

import ctypes
import ctypes.util
import os
import sys
from ctypes import (
    POINTER,
    Structure,
    byref,
    c_char,
    c_char_p,
    c_double,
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
from enum import IntEnum, IntFlag
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

ZS2_MAX_BODIES = 16
ZS2_MAX_JOINTS = 38
ZS2_BODY_18_COUNT = 18
ZS2_BODY_34_COUNT = 34
ZS2_BODY_38_COUNT = 38


class TimestampClock(IntEnum):
    SYSTEM = 0         # sl::TIMESTAMP_CLOCK::SYSTEM_CLOCK (Unix epoch ns, default)
    MONOTONIC = 1      # sl::TIMESTAMP_CLOCK::MONOTONIC_CLOCK
    MONOTONIC_RAW = 2  # sl::TIMESTAMP_CLOCK::MONOTONIC_RAW_CLOCK


ZS2_CLOCK_SYSTEM = int(TimestampClock.SYSTEM)
ZS2_CLOCK_MONOTONIC = int(TimestampClock.MONOTONIC)
ZS2_CLOCK_MONOTONIC_RAW = int(TimestampClock.MONOTONIC_RAW)


class Resolution(IntEnum):
    HD2K = 0    # 2208 x 1242 (up to 15 FPS)
    HD1080 = 1  # 1920 x 1080 (up to 30 FPS, default)
    HD720 = 2   # 1280 x 720  (up to 60 FPS)
    VGA = 3     # 672  x 376  (up to 100 FPS)


class DepthMode(IntEnum):
    NONE = 0
    NEURAL_LIGHT = 1
    NEURAL = 2
    NEURAL_PLUS = 3
    NEURAL_MAX = 4
    PERFORMANCE = 5
    QUALITY = 6
    ULTRA = 7


class BodyFormat(IntEnum):
    BODY_18 = 0
    BODY_34 = 1
    BODY_38 = 2


class BodyModel(IntEnum):
    FAST = 0
    MEDIUM = 1
    ACCURATE = 2


class CoordinateSystem(IntEnum):
    LEFT_HANDED_Y_UP = 0   # +X right, +Y up, +Z forward (default, matches pykinectskel2)
    IMAGE = 1              # +X right, +Y down, +Z forward
    RIGHT_HANDED_Y_UP = 2  # +X right, +Y up, -Z forward
    RIGHT_HANDED_Z_UP = 3  # +X right, +Y forward, +Z up


class StreamFlags(IntFlag):
    DEPTH = 0x01
    COLOR = 0x02
    COLOR_RIGHT = 0x04
    BODY = 0x08
    BODY_INDEX = 0x10
    CONFIDENCE = 0x20
    SECONDARY_VIEWS = 0x40
    DEFAULT = 0x01 | 0x02 | 0x08
    ALL = 0x3F


class TrackingState(IntEnum):
    NOT_TRACKED = 0
    INFERRED = 1
    TRACKED = 2


class ActionState(IntEnum):
    IDLE = 0
    MOVING = 1


class Body38Joint(IntEnum):
    PELVIS = 0
    SPINE_1 = 1
    SPINE_2 = 2
    SPINE_3 = 3
    NECK = 4
    NOSE = 5
    LEFT_EYE = 6
    RIGHT_EYE = 7
    LEFT_EAR = 8
    RIGHT_EAR = 9
    LEFT_CLAVICLE = 10
    RIGHT_CLAVICLE = 11
    LEFT_SHOULDER = 12
    RIGHT_SHOULDER = 13
    LEFT_ELBOW = 14
    RIGHT_ELBOW = 15
    LEFT_WRIST = 16
    RIGHT_WRIST = 17
    LEFT_HIP = 18
    RIGHT_HIP = 19
    LEFT_KNEE = 20
    RIGHT_KNEE = 21
    LEFT_ANKLE = 22
    RIGHT_ANKLE = 23
    LEFT_BIG_TOE = 24
    RIGHT_BIG_TOE = 25
    LEFT_SMALL_TOE = 26
    RIGHT_SMALL_TOE = 27
    LEFT_HEEL = 28
    RIGHT_HEEL = 29
    LEFT_HAND_THUMB_4 = 30
    RIGHT_HAND_THUMB_4 = 31
    LEFT_HAND_INDEX_1 = 32
    RIGHT_HAND_INDEX_1 = 33
    LEFT_HAND_MIDDLE_4 = 34
    RIGHT_HAND_MIDDLE_4 = 35
    LEFT_HAND_PINKY_1 = 36
    RIGHT_HAND_PINKY_1 = 37


class Body34Joint(IntEnum):
    PELVIS = 0
    NAVAL_SPINE = 1
    CHEST_SPINE = 2
    NECK = 3
    LEFT_CLAVICLE = 4
    LEFT_SHOULDER = 5
    LEFT_ELBOW = 6
    LEFT_WRIST = 7
    LEFT_HAND = 8
    LEFT_HANDTIP = 9
    LEFT_THUMB = 10
    RIGHT_CLAVICLE = 11
    RIGHT_SHOULDER = 12
    RIGHT_ELBOW = 13
    RIGHT_WRIST = 14
    RIGHT_HAND = 15
    RIGHT_HANDTIP = 16
    RIGHT_THUMB = 17
    LEFT_HIP = 18
    LEFT_KNEE = 19
    LEFT_ANKLE = 20
    LEFT_FOOT = 21
    RIGHT_HIP = 22
    RIGHT_KNEE = 23
    RIGHT_ANKLE = 24
    RIGHT_FOOT = 25
    HEAD = 26
    NOSE = 27
    LEFT_EYE = 28
    LEFT_EAR = 29
    RIGHT_EYE = 30
    RIGHT_EAR = 31
    LEFT_HEEL = 32
    RIGHT_HEEL = 33


class Body18Joint(IntEnum):
    NOSE = 0
    NECK = 1
    RIGHT_SHOULDER = 2
    RIGHT_ELBOW = 3
    RIGHT_WRIST = 4
    LEFT_SHOULDER = 5
    LEFT_ELBOW = 6
    LEFT_WRIST = 7
    RIGHT_HIP = 8
    RIGHT_KNEE = 9
    RIGHT_ANKLE = 10
    LEFT_HIP = 11
    LEFT_KNEE = 12
    LEFT_ANKLE = 13
    RIGHT_EYE = 14
    LEFT_EYE = 15
    RIGHT_EAR = 16
    LEFT_EAR = 17


# Default JointType alias follows the default official BODY_38 format.
JointType = Body38Joint

ZS2_RESOLUTION_HD2K = int(Resolution.HD2K)
ZS2_RESOLUTION_HD1080 = int(Resolution.HD1080)
ZS2_RESOLUTION_HD720 = int(Resolution.HD720)
ZS2_RESOLUTION_VGA = int(Resolution.VGA)

ZS2_DEPTH_NONE = int(DepthMode.NONE)
ZS2_DEPTH_NEURAL_LIGHT = int(DepthMode.NEURAL_LIGHT)
ZS2_DEPTH_NEURAL = int(DepthMode.NEURAL)
ZS2_DEPTH_NEURAL_PLUS = int(DepthMode.NEURAL_PLUS)
ZS2_DEPTH_NEURAL_MAX = int(DepthMode.NEURAL_MAX)
ZS2_DEPTH_PERFORMANCE = int(DepthMode.PERFORMANCE)
ZS2_DEPTH_QUALITY = int(DepthMode.QUALITY)
ZS2_DEPTH_ULTRA = int(DepthMode.ULTRA)

ZS2_BODY_FORMAT_18 = int(BodyFormat.BODY_18)
ZS2_BODY_FORMAT_34 = int(BodyFormat.BODY_34)
ZS2_BODY_FORMAT_38 = int(BodyFormat.BODY_38)

ZS2_BODY_MODEL_FAST = int(BodyModel.FAST)
ZS2_BODY_MODEL_MEDIUM = int(BodyModel.MEDIUM)
ZS2_BODY_MODEL_ACCURATE = int(BodyModel.ACCURATE)

ZS2_COORD_LEFT_HANDED_Y_UP = int(CoordinateSystem.LEFT_HANDED_Y_UP)
ZS2_COORD_IMAGE = int(CoordinateSystem.IMAGE)
ZS2_COORD_RIGHT_HANDED_Y_UP = int(CoordinateSystem.RIGHT_HANDED_Y_UP)
ZS2_COORD_RIGHT_HANDED_Z_UP = int(CoordinateSystem.RIGHT_HANDED_Z_UP)

ZS2_STREAM_DEPTH = int(StreamFlags.DEPTH)
ZS2_STREAM_COLOR = int(StreamFlags.COLOR)
ZS2_STREAM_COLOR_RIGHT = int(StreamFlags.COLOR_RIGHT)
ZS2_STREAM_BODY = int(StreamFlags.BODY)
ZS2_STREAM_BODY_INDEX = int(StreamFlags.BODY_INDEX)
ZS2_STREAM_CONFIDENCE = int(StreamFlags.CONFIDENCE)
ZS2_STREAM_SECONDARY_VIEWS = int(StreamFlags.SECONDARY_VIEWS)
ZS2_STREAM_DEFAULT = int(StreamFlags.DEFAULT)
ZS2_STREAM_ALL = int(StreamFlags.ALL)

ZS2_ACTION_IDLE = int(ActionState.IDLE)
ZS2_ACTION_MOVING = int(ActionState.MOVING)

BODY_38_JOINT_NAMES: Tuple[str, ...] = (
    "Pelvis",
    "Spine1",
    "Spine2",
    "Spine3",
    "Neck",
    "Nose",
    "LeftEye",
    "RightEye",
    "LeftEar",
    "RightEar",
    "LeftClavicle",
    "RightClavicle",
    "LeftShoulder",
    "RightShoulder",
    "LeftElbow",
    "RightElbow",
    "LeftWrist",
    "RightWrist",
    "LeftHip",
    "RightHip",
    "LeftKnee",
    "RightKnee",
    "LeftAnkle",
    "RightAnkle",
    "LeftBigToe",
    "RightBigToe",
    "LeftSmallToe",
    "RightSmallToe",
    "LeftHeel",
    "RightHeel",
    "LeftHandThumb4",
    "RightHandThumb4",
    "LeftHandIndex1",
    "RightHandIndex1",
    "LeftHandMiddle4",
    "RightHandMiddle4",
    "LeftHandPinky1",
    "RightHandPinky1",
)

BODY_34_JOINT_NAMES: Tuple[str, ...] = (
    "Pelvis",
    "NavalSpine",
    "ChestSpine",
    "Neck",
    "LeftClavicle",
    "LeftShoulder",
    "LeftElbow",
    "LeftWrist",
    "LeftHand",
    "LeftHandtip",
    "LeftThumb",
    "RightClavicle",
    "RightShoulder",
    "RightElbow",
    "RightWrist",
    "RightHand",
    "RightHandtip",
    "RightThumb",
    "LeftHip",
    "LeftKnee",
    "LeftAnkle",
    "LeftFoot",
    "RightHip",
    "RightKnee",
    "RightAnkle",
    "RightFoot",
    "Head",
    "Nose",
    "LeftEye",
    "LeftEar",
    "RightEye",
    "RightEar",
    "LeftHeel",
    "RightHeel",
)

BODY_18_JOINT_NAMES: Tuple[str, ...] = (
    "Nose",
    "Neck",
    "RightShoulder",
    "RightElbow",
    "RightWrist",
    "LeftShoulder",
    "LeftElbow",
    "LeftWrist",
    "RightHip",
    "RightKnee",
    "RightAnkle",
    "LeftHip",
    "LeftKnee",
    "LeftAnkle",
    "RightEye",
    "LeftEye",
    "RightEar",
    "LeftEar",
)

# Official Stereolabs bone topologies (exact parity with ZED SDK sl/Camera.hpp).
BODY_38_BONE_CONNECTIONS: Tuple[Tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (4, 5), (5, 6), (6, 8), (5, 7), (7, 9),
    (3, 10), (10, 12), (12, 14), (14, 16),
    (16, 30), (16, 32), (16, 34), (16, 36),
    (3, 11), (11, 13), (13, 15), (15, 17),
    (17, 31), (17, 33), (17, 35), (17, 37),
    (0, 18), (18, 20), (20, 22), (22, 28), (22, 24), (22, 26),
    (0, 19), (19, 21), (21, 23), (23, 29), (23, 25), (23, 27),
)

BODY_34_BONE_CONNECTIONS: Tuple[Tuple[int, int], ...] = (
    (0, 1), (1, 2),
    (2, 4), (4, 5), (5, 6), (6, 7), (7, 8), (8, 9), (7, 10),
    (2, 11), (11, 12), (12, 13), (13, 14), (14, 15), (15, 16), (14, 17),
    (0, 18), (18, 19), (19, 20), (20, 21),
    (0, 22), (22, 23), (23, 24), (24, 25),
    (2, 3), (3, 26), (26, 27), (27, 28), (28, 29), (27, 30), (30, 31),
    (20, 32), (24, 33), (32, 21), (33, 25),
)

BODY_18_BONE_CONNECTIONS: Tuple[Tuple[int, int], ...] = (
    (0, 1),
    (1, 2), (2, 3), (3, 4),
    (1, 5), (5, 6), (6, 7),
    (2, 8), (8, 9), (9, 10),
    (5, 11), (11, 12), (12, 13),
    (2, 5), (8, 11),
    (0, 14), (14, 16),
    (0, 15), (15, 17),
)

JOINT_NAMES: Tuple[str, ...] = BODY_38_JOINT_NAMES
BONE_CONNECTIONS: Tuple[Tuple[int, int], ...] = BODY_38_BONE_CONNECTIONS


def joint_names_for_format(body_format: int) -> Tuple[str, ...]:
    fmt = int(body_format)
    if fmt == ZS2_BODY_FORMAT_18:
        return BODY_18_JOINT_NAMES
    if fmt == ZS2_BODY_FORMAT_34:
        return BODY_34_JOINT_NAMES
    return BODY_38_JOINT_NAMES


def bone_connections_for_format(body_format: int) -> Tuple[Tuple[int, int], ...]:
    fmt = int(body_format)
    if fmt == ZS2_BODY_FORMAT_18:
        return BODY_18_BONE_CONNECTIONS
    if fmt == ZS2_BODY_FORMAT_34:
        return BODY_34_BONE_CONNECTIONS
    return BODY_38_BONE_CONNECTIONS


class _CZs2CameraIntrinsics(Structure):
    _fields_ = [
        ("fx", c_float), ("fy", c_float),
        ("cx", c_float), ("cy", c_float),
        ("k1", c_float), ("k2", c_float), ("p1", c_float), ("p2", c_float), ("k3", c_float),
        ("v_fov", c_float), ("h_fov", c_float), ("d_fov", c_float),
        ("width", c_uint32), ("height", c_uint32),
    ]


class _CZs2StereoCalibration(Structure):
    _fields_ = [
        ("left", _CZs2CameraIntrinsics),
        ("right", _CZs2CameraIntrinsics),
        ("baseline_m", c_float),
        ("translation_m", c_float * 3),
        ("rotation_vec", c_float * 3),
        ("_reserved", c_float),
    ]


class _CZs2DeviceInfo(Structure):
    _fields_ = [
        ("serial_number", c_uint32),
        ("camera_model", c_int32),
        ("camera_state", c_int32),
        ("input_type", c_int32),
        ("device_id", c_int32),
        ("_reserved", c_int32),
        ("serial_str", c_char * 32),
        ("model_name", c_char * 64),
        ("path", c_char * 128),
    ]


class _CZs2Joint(Structure):
    _fields_ = [
        ("pos", c_float * 3),
        ("quat", c_float * 4),
        ("depth_uv", c_float * 2),
        ("color_uv", c_float * 2),
        ("confidence", c_float),
        ("tracking_state", c_uint32),
        ("_reserved", c_float),
    ]


class _CZs2Body(Structure):
    _fields_ = [
        ("tracking_id", c_uint64),
        ("is_tracked", c_uint8),
        ("slot_index", c_uint8),
        ("joint_count", c_uint16),
        ("clipped_edges", c_uint32),
        ("confidence", c_float),
        ("action_state", c_uint32),
        ("root_pos", c_float * 3),
        ("root_vel", c_float * 3),
        ("global_root_orientation", c_float * 4),
        ("bbox_2d", c_float * 4),
        ("joints", _CZs2Joint * ZS2_MAX_JOINTS),
    ]


class _CZs2FrameView(Structure):
    _fields_ = [
        ("frame_seq", c_uint64),
        ("timestamp_sec", c_double),
        ("image_timestamp_ns", c_uint64),
        ("skeleton_timestamp_ns", c_uint64),
        ("imu_timestamp_ns", c_uint64),
        ("exposure_end_timestamp_ns", c_uint64),
        ("host_receive_timestamp_ns", c_uint64),
        ("sensor_fps", c_float),
        ("skeleton_fps", c_float),
        ("skeleton_infer_ms", c_float),
        ("stream_flags", c_uint32),
        ("width", c_uint32),
        ("height", c_uint32),
        ("body_format", c_uint32),
        ("body_count", c_uint32),
        ("color_bgrx", POINTER(c_uint8)),
        ("color_right_bgrx", POINTER(c_uint8)),
        ("depth_mm", POINTER(c_uint16)),
        ("depth_m", POINTER(c_float)),
        ("confidence", POINTER(c_float)),
        ("body_index", POINTER(c_uint8)),
        ("floor_clip_plane", c_float * 4),
        ("up_vector", c_float * 4),
        ("imu_linear_accel", c_float * 3),
        ("imu_angular_vel", c_float * 3),
        ("imu_orientation", c_float * 4),
        ("imu_valid", c_uint32),
        ("image_sync_trigger", c_uint32),
        ("bodies", _CZs2Body * ZS2_MAX_BODIES),
        ("_slot_id", c_int32),
        ("_reserved", c_int32),
    ]


class _CZs2Config(Structure):
    _fields_ = [
        ("serial", c_char_p),
        ("svo_path", c_char_p),
        ("resolution", c_int32),
        ("fps", c_int32),
        ("depth_mode", c_int32),
        ("body_format", c_int32),
        ("body_model", c_int32),
        ("coordinate_system", c_int32),
        ("stream_flags", c_uint32),
        ("enable_body_fitting", c_int32),
        ("enable_body_tracking_id", c_int32),
        ("enable_floor_detection", c_int32),
        ("rotate_180", c_int32),
        ("mirror_skeleton", c_int32),
        ("minimum_keypoints_threshold", c_int32),
        ("sdk_gpu_id", c_int32),
        ("sdk_verbose", c_int32),
        ("detection_confidence_threshold", c_float),
        ("skeleton_smoothing", c_float),
        ("max_range_m", c_float),
        ("depth_min_m", c_float),
        ("depth_max_m", c_float),
    ]


_JOINT_DTYPE = np.dtype(
    [
        ("pos", np.float32, (3,)),
        ("quat", np.float32, (4,)),
        ("depth_uv", np.float32, (2,)),
        ("color_uv", np.float32, (2,)),
        ("confidence", np.float32),
        ("tracking_state", np.uint32),
        ("_reserved", np.float32),
    ],
    align=False,
)
assert _JOINT_DTYPE.itemsize == ctypes.sizeof(_CZs2Joint)

_ADDED_DLL_DIRS: dict[str, object] = {}


def _register_win32_dll_dirs(resolved_lib: str) -> None:
    if sys.platform != "win32" or not hasattr(os, "add_dll_directory"):
        return

    candidates: List[Path] = []
    lib_p = Path(resolved_lib)
    if lib_p.parent.is_dir():
        candidates.append(lib_p.parent)

    local_appdata = os.environ.get("LOCALAPPDATA")
    if local_appdata:
        candidates.append(Path(local_appdata) / "zedskel2-runtime" / "bin")

    zed_root = os.environ.get("ZED_SDK_ROOT_DIR")
    if zed_root:
        candidates.append(Path(zed_root) / "bin")
        candidates.append(Path(zed_root) / "dependencies")
    candidates.extend([
        Path(r"C:\Program Files (x86)\ZED SDK\bin"),
        Path(r"C:\Program Files\ZED SDK\bin"),
    ])

    cuda_path = os.environ.get("CUDA_PATH")
    if cuda_path:
        candidates.append(Path(cuda_path) / "bin")
    cuda_root = Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA")
    if cuda_root.is_dir():
        for ver_dir in sorted(cuda_root.iterdir(), reverse=True):
            candidates.append(ver_dir / "bin")

    for cand in candidates:
        try:
            if not cand.is_dir():
                continue
            norm = os.path.normcase(str(cand.resolve()))
            if norm not in _ADDED_DLL_DIRS:
                _ADDED_DLL_DIRS[norm] = os.add_dll_directory(str(cand.resolve()))
        except OSError:
            continue


def _resolve_lib_path(lib_path: Optional[os.PathLike | str]) -> str:
    if lib_path is not None:
        return str(Path(lib_path).expanduser().resolve())
    env_lib = os.environ.get("ZEDSKEL2_SDK_LIB")
    if env_lib:
        return str(Path(env_lib).expanduser().resolve())

    repo_root = Path(__file__).resolve().parents[2]
    if sys.platform == "win32":
        win_candidates = [
            repo_root / "bin" / "zedskel2_sdk.dll",
            repo_root / "lib" / "zedskel2_sdk.dll",
        ]
        local_appdata = os.environ.get("LOCALAPPDATA")
        if local_appdata:
            win_candidates.append(Path(local_appdata) / "zedskel2-runtime" / "bin" / "zedskel2_sdk.dll")
        for cand in win_candidates:
            if cand.is_file():
                return str(cand.resolve())
        sys_lib = ctypes.util.find_library("zedskel2_sdk")
        if sys_lib:
            return sys_lib
        return str(repo_root / "bin" / "zedskel2_sdk.dll")

    local_candidate = repo_root / "lib" / "libzedskel2_sdk.so"
    if local_candidate.is_file():
        return str(local_candidate)
    runtime_candidate = Path.home() / ".local" / "share" / "zedskel2-runtime" / "lib" / "libzedskel2_sdk.so"
    if runtime_candidate.is_file():
        return str(runtime_candidate)
    sys_lib = ctypes.util.find_library("zedskel2_sdk")
    if sys_lib:
        return sys_lib
    return str(local_candidate)


def _load_sdk_lib(lib_path: Optional[os.PathLike | str] = None) -> ctypes.CDLL:
    resolved = _resolve_lib_path(lib_path)
    _register_win32_dll_dirs(resolved)
    lib = ctypes.CDLL(resolved)

    lib.zs2_default_config.argtypes = [POINTER(_CZs2Config)]
    lib.zs2_default_config.restype = None

    lib.zs2_list_devices.argtypes = [POINTER(_CZs2DeviceInfo), c_int]
    lib.zs2_list_devices.restype = c_int

    lib.zs2_get_sdk_version.argtypes = []
    lib.zs2_get_sdk_version.restype = c_char_p

    lib.zs2_get_current_timestamp_ns.argtypes = []
    lib.zs2_get_current_timestamp_ns.restype = c_uint64

    lib.zs2_get_exposure_end_timestamp_ns.argtypes = [POINTER(_CZs2FrameView)]
    lib.zs2_get_exposure_end_timestamp_ns.restype = c_uint64

    lib.zs2_set_timestamp_clock.argtypes = [c_int]
    lib.zs2_set_timestamp_clock.restype = c_int

    lib.zs2_get_timestamp_clock.argtypes = []
    lib.zs2_get_timestamp_clock.restype = c_int

    lib.zs2_open.argtypes = [POINTER(_CZs2Config), c_char_p, c_size_t]
    lib.zs2_open.restype = c_void_p

    lib.zs2_close.argtypes = [c_void_p]
    lib.zs2_close.restype = None

    lib.zs2_start.argtypes = [c_void_p, c_char_p, c_size_t]
    lib.zs2_start.restype = c_int

    lib.zs2_stop.argtypes = [c_void_p]
    lib.zs2_stop.restype = None

    lib.zs2_wait_frame.argtypes = [c_void_p, c_uint64, c_int32, POINTER(_CZs2FrameView)]
    lib.zs2_wait_frame.restype = c_int

    lib.zs2_get_latest_frame.argtypes = [c_void_p, POINTER(_CZs2FrameView)]
    lib.zs2_get_latest_frame.restype = c_int

    lib.zs2_release_frame.argtypes = [c_void_p, POINTER(_CZs2FrameView)]
    lib.zs2_release_frame.restype = None

    lib.zs2_reset_skeleton.argtypes = [c_void_p]
    lib.zs2_reset_skeleton.restype = c_int

    lib.zs2_get_memory_rss_mb.argtypes = [c_void_p, POINTER(c_float), POINTER(c_float)]
    lib.zs2_get_memory_rss_mb.restype = None

    lib.zs2_get_serial.argtypes = [c_void_p]
    lib.zs2_get_serial.restype = c_char_p

    lib.zs2_get_model_name.argtypes = [c_void_p]
    lib.zs2_get_model_name.restype = c_char_p

    lib.zs2_get_pipeline_name.argtypes = [c_void_p]
    lib.zs2_get_pipeline_name.restype = c_char_p

    lib.zs2_get_resolution.argtypes = [c_void_p, POINTER(c_uint32), POINTER(c_uint32)]
    lib.zs2_get_resolution.restype = None

    lib.zs2_get_body_format.argtypes = [c_void_p]
    lib.zs2_get_body_format.restype = c_int

    lib.zs2_get_intrinsics.argtypes = [c_void_p, POINTER(_CZs2CameraIntrinsics), POINTER(_CZs2CameraIntrinsics)]
    lib.zs2_get_intrinsics.restype = None

    lib.zs2_get_stereo_calibration.argtypes = [c_void_p, POINTER(_CZs2StereoCalibration)]
    lib.zs2_get_stereo_calibration.restype = None

    lib.zs2_project_camera_to_depth.argtypes = [c_void_p, POINTER(c_float), POINTER(c_float)]
    lib.zs2_project_camera_to_depth.restype = None

    lib.zs2_project_camera_to_color.argtypes = [c_void_p, POINTER(c_float), POINTER(c_float)]
    lib.zs2_project_camera_to_color.restype = None

    lib.zs2_map_depth_to_color.argtypes = [c_void_p, c_int, c_int, c_float, POINTER(c_float)]
    lib.zs2_map_depth_to_color.restype = c_int

    lib.zs2_deproject_depth_to_camera.argtypes = [c_void_p, c_int, c_int, c_float, POINTER(c_float)]
    lib.zs2_deproject_depth_to_camera.restype = c_int

    lib.zs2_joint_count_for_format.argtypes = [c_int]
    lib.zs2_joint_count_for_format.restype = c_int

    lib.zs2_joint_name.argtypes = [c_int, c_int]
    lib.zs2_joint_name.restype = c_char_p

    return lib


@dataclass(frozen=True)
class CameraIntrinsics:
    fx: float
    fy: float
    cx: float
    cy: float
    k1: float
    k2: float
    p1: float
    p2: float
    k3: float
    v_fov: float
    h_fov: float
    d_fov: float
    width: int
    height: int


@dataclass(frozen=True)
class StereoCalibration:
    left: CameraIntrinsics
    right: CameraIntrinsics
    baseline_m: float
    translation_m: Tuple[float, float, float]
    rotation_vec: Tuple[float, float, float]


@dataclass(frozen=True)
class DeviceInfo:
    serial_number: int
    serial: str
    model_name: str
    camera_model: int
    camera_state: int
    input_type: int
    device_id: int
    path: str


@dataclass
class BodyData:
    tracking_id: int
    slot_index: int
    clipped_edges: int
    confidence: float
    action_state: int
    root_position: np.ndarray            # (3,) float32 CameraSpace meters
    root_velocity: np.ndarray            # (3,) float32 m/s
    global_root_orientation: np.ndarray  # (4,) float32 quaternion (x, y, z, w)
    bbox_2d: np.ndarray                  # (4,) float32 [x_min, y_min, x_max, y_max]
    joint_positions: np.ndarray          # (J, 3) float32 CameraSpace meters (X, Y, Z)
    joint_orientations: np.ndarray       # (J, 4) float32 quaternion (x, y, z, w)
    joint_depth_uv: np.ndarray           # (J, 2) float32 pixel (u, v) on rectified Depth
    joint_color_uv: np.ndarray           # (J, 2) float32 pixel (u, v) on rectified Color
    joint_confidences: np.ndarray        # (J,) float32 [0..100]
    joint_tracking_states: np.ndarray    # (J,) uint32 (0=NotTracked, 1=Inferred, 2=Tracked)
    is_tracked: bool = True


def _intrinsics_from_c(src: _CZs2CameraIntrinsics) -> CameraIntrinsics:
    return CameraIntrinsics(
        fx=float(src.fx),
        fy=float(src.fy),
        cx=float(src.cx),
        cy=float(src.cy),
        k1=float(src.k1),
        k2=float(src.k2),
        p1=float(src.p1),
        p2=float(src.p2),
        k3=float(src.k3),
        v_fov=float(src.v_fov),
        h_fov=float(src.h_fov),
        d_fov=float(src.d_fov),
        width=int(src.width),
        height=int(src.height),
    )


def get_sdk_version(lib_path: Optional[os.PathLike | str] = None) -> str:
    """Return the linked official Stereolabs ZED SDK version string."""
    lib = _load_sdk_lib(lib_path)
    return lib.zs2_get_sdk_version().decode("utf-8", "replace")


def get_current_timestamp_ns(lib_path: Optional[os.PathLike | str] = None) -> int:
    """Return the current official ZED SDK timestamp in nanoseconds (`sl::getCurrentTimeStamp()`)."""
    lib = _load_sdk_lib(lib_path)
    return int(lib.zs2_get_current_timestamp_ns())


def set_timestamp_clock(
    clock_mode: int,
    lib_path: Optional[os.PathLike | str] = None,
) -> None:
    """Set the process-wide ZED SDK timestamp clock source (`sl::setTimestampClock()`). Call before opening a camera."""
    lib = _load_sdk_lib(lib_path)
    if int(lib.zs2_set_timestamp_clock(int(clock_mode))) != 0:
        raise ValueError(f"Unsupported or rejected timestamp clock mode: {clock_mode!r}")


def get_timestamp_clock(lib_path: Optional[os.PathLike | str] = None) -> TimestampClock:
    """Return the active process-wide ZED SDK timestamp clock source (`sl::getTimestampClock()`)."""
    lib = _load_sdk_lib(lib_path)
    return TimestampClock(int(lib.zs2_get_timestamp_clock()))


def list_devices(
    max_devices: int = 16,
    lib_path: Optional[os.PathLike | str] = None,
) -> List[DeviceInfo]:
    """Enumerate connected ZED cameras via official `sl::Camera::getDeviceList()`."""
    lib = _load_sdk_lib(lib_path)
    cap = max(1, int(max_devices))
    arr = (_CZs2DeviceInfo * cap)()
    n = int(lib.zs2_list_devices(arr, cap))
    devices: List[DeviceInfo] = []
    for i in range(max(0, min(n, cap))):
        item = arr[i]
        devices.append(
            DeviceInfo(
                serial_number=int(item.serial_number),
                serial=item.serial_str.decode("utf-8", "replace"),
                model_name=item.model_name.decode("utf-8", "replace"),
                camera_model=int(item.camera_model),
                camera_state=int(item.camera_state),
                input_type=int(item.input_type),
                device_id=int(item.device_id),
                path=item.path.decode("utf-8", "replace"),
            )
        )
    return devices


class FrameGuard:
    """RAII zero-copy view into a C++ pinned FrameSlot; release via `with` block or `.release()`."""

    def __init__(
        self,
        lib: Optional[ctypes.CDLL],
        dev_ptr: Optional[c_void_p],
        view: _CZs2FrameView,
        _owner: Optional["Zed2iSensor"] = None,
    ) -> None:
        self._lib = lib
        self._dev = dev_ptr
        self._view = view
        self._owner = _owner
        self._released = False

        self.frame_seq: int = int(view.frame_seq)
        self.timestamp_sec: float = float(view.timestamp_sec)
        self.image_timestamp_ns: int = int(view.image_timestamp_ns)
        self.skeleton_timestamp_ns: int = int(view.skeleton_timestamp_ns)
        self.imu_timestamp_ns: int = int(view.imu_timestamp_ns)
        self.exposure_end_timestamp_ns: int = int(view.exposure_end_timestamp_ns)
        if self.exposure_end_timestamp_ns == 0 and self.image_timestamp_ns > 0:
            if view.image_sync_trigger and self.imu_timestamp_ns > 0 and self.image_timestamp_ns >= self.imu_timestamp_ns:
                self.exposure_end_timestamp_ns = self.imu_timestamp_ns + (self.image_timestamp_ns - self.imu_timestamp_ns) // 2
            else:
                self.exposure_end_timestamp_ns = self.image_timestamp_ns
        self.host_receive_timestamp_ns: int = int(view.host_receive_timestamp_ns)
        self.sensor_fps: float = float(view.sensor_fps)
        self.skeleton_fps: float = float(view.skeleton_fps)
        self.skeleton_infer_ms: float = float(view.skeleton_infer_ms)
        self.stream_flags: int = int(view.stream_flags)
        self.width: int = int(view.width)
        self.height: int = int(view.height)
        self.body_format: BodyFormat = BodyFormat(int(view.body_format))

        self.floor_clip_plane: np.ndarray = np.ctypeslib.as_array(view.floor_clip_plane).copy()
        self.up_vector: np.ndarray = np.ctypeslib.as_array(view.up_vector).copy()
        self.imu_linear_accel: np.ndarray = np.ctypeslib.as_array(view.imu_linear_accel).copy()
        self.imu_angular_vel: np.ndarray = np.ctypeslib.as_array(view.imu_angular_vel).copy()
        self.imu_orientation: np.ndarray = np.ctypeslib.as_array(view.imu_orientation).copy()
        self.imu_valid: bool = bool(view.imu_valid)
        self.image_sync_trigger: bool = bool(view.image_sync_trigger)

        self.bodies: List[BodyData] = []
        n_bodies = min(int(view.body_count), ZS2_MAX_BODIES)
        for i in range(n_bodies):
            cb = view.bodies[i]
            j_cnt = min(int(cb.joint_count), ZS2_MAX_JOINTS)
            if j_cnt <= 0:
                j_cnt = len(joint_names_for_format(self.body_format))
            raw_joints = np.frombuffer(cb.joints, dtype=_JOINT_DTYPE, count=j_cnt)
            self.bodies.append(
                BodyData(
                    tracking_id=int(cb.tracking_id),
                    slot_index=int(cb.slot_index),
                    clipped_edges=int(cb.clipped_edges),
                    confidence=float(cb.confidence),
                    action_state=int(cb.action_state),
                    root_position=np.ctypeslib.as_array(cb.root_pos).copy(),
                    root_velocity=np.ctypeslib.as_array(cb.root_vel).copy(),
                    global_root_orientation=np.ctypeslib.as_array(cb.global_root_orientation).copy(),
                    bbox_2d=np.ctypeslib.as_array(cb.bbox_2d).copy(),
                    joint_positions=np.array(raw_joints["pos"], dtype=np.float32, copy=True),
                    joint_orientations=np.array(raw_joints["quat"], dtype=np.float32, copy=True),
                    joint_depth_uv=np.array(raw_joints["depth_uv"], dtype=np.float32, copy=True),
                    joint_color_uv=np.array(raw_joints["color_uv"], dtype=np.float32, copy=True),
                    joint_confidences=np.array(raw_joints["confidence"], dtype=np.float32, copy=True),
                    joint_tracking_states=np.array(raw_joints["tracking_state"], dtype=np.uint32, copy=True),
                    is_tracked=bool(cb.is_tracked),
                )
            )

    @property
    def image_timestamp_sec(self) -> float:
        """Exact `image_timestamp_ns * 1e-9` (seconds)."""
        return float(self.image_timestamp_ns) * 1e-9

    @property
    def skeleton_timestamp_sec(self) -> float:
        """Exact `skeleton_timestamp_ns * 1e-9` (seconds)."""
        return float(self.skeleton_timestamp_ns) * 1e-9

    @property
    def imu_timestamp_sec(self) -> float:
        """Exact `imu_timestamp_ns * 1e-9` (seconds)."""
        return float(self.imu_timestamp_ns) * 1e-9

    @property
    def exposure_end_timestamp_sec(self) -> float:
        """Exact `exposure_end_timestamp_ns * 1e-9` (seconds)."""
        return float(self.exposure_end_timestamp_ns) * 1e-9

    def get_exposure_end_timestamp_ns(self) -> int:
        """Return per-frame center-row exposure-end host timestamp in nanoseconds.

        Equals `(imu_timestamp_ns + image_timestamp_ns) // 2` when ZED 2i hardware
        `image_sync_trigger` is active, otherwise falls back to `image_timestamp_ns`.
        """
        return self.exposure_end_timestamp_ns

    @property
    def host_receive_timestamp_sec(self) -> float:
        """Exact `host_receive_timestamp_ns * 1e-9` (seconds)."""
        return float(self.host_receive_timestamp_ns) * 1e-9

    def _require_open(self) -> None:
        if self._released:
            raise RuntimeError("FrameGuard has already been released")
        if self._owner is not None and not self._owner._dev:
            raise RuntimeError("Zed2iSensor has been closed")

    @property
    def color_bgrx(self) -> Optional[np.ndarray]:
        """Rectified left RGB image as read-only zero-copy `(H, W, 4)` `uint8` BGRA/BGRX view."""
        self._require_open()
        if not bool(self._view.color_bgrx) or self.width == 0 or self.height == 0:
            return None
        arr = np.ctypeslib.as_array(self._view.color_bgrx, shape=(self.height, self.width, 4))
        arr.flags.writeable = False
        return arr

    @property
    def registered_bgrx(self) -> Optional[np.ndarray]:
        """Alias of `color_bgrx`: on ZED cameras, rectified left RGB and Depth share pixel coordinates."""
        return self.color_bgrx

    @property
    def color_right_bgrx(self) -> Optional[np.ndarray]:
        """Rectified right RGB image as read-only zero-copy `(H, W, 4)` `uint8` BGRA/BGRX view."""
        self._require_open()
        if not bool(self._view.color_right_bgrx) or self.width == 0 or self.height == 0:
            return None
        arr = np.ctypeslib.as_array(self._view.color_right_bgrx, shape=(self.height, self.width, 4))
        arr.flags.writeable = False
        return arr

    @property
    def depth_mm(self) -> Optional[np.ndarray]:
        """Metric depth in millimeters as read-only zero-copy `(H, W)` `uint16` view (`0` = invalid)."""
        self._require_open()
        if not bool(self._view.depth_mm) or self.width == 0 or self.height == 0:
            return None
        arr = np.ctypeslib.as_array(self._view.depth_mm, shape=(self.height, self.width))
        arr.flags.writeable = False
        return arr

    @property
    def depth_m(self) -> Optional[np.ndarray]:
        """Native ZED floating-point metric depth in meters as read-only zero-copy `(H, W)` `float32` view."""
        self._require_open()
        if not bool(self._view.depth_m) or self.width == 0 or self.height == 0:
            return None
        arr = np.ctypeslib.as_array(self._view.depth_m, shape=(self.height, self.width))
        arr.flags.writeable = False
        return arr

    @property
    def confidence(self) -> Optional[np.ndarray]:
        """Per-pixel ZED depth confidence map `[0..100]` as read-only zero-copy `(H, W)` `float32` view."""
        self._require_open()
        if not bool(self._view.confidence) or self.width == 0 or self.height == 0:
            return None
        arr = np.ctypeslib.as_array(self._view.confidence, shape=(self.height, self.width))
        arr.flags.writeable = False
        return arr

    @property
    def body_index(self) -> Optional[np.ndarray]:
        """Per-pixel body slot mask (`0..15` = body slot, `255` = background) as `(H, W)` `uint8` view."""
        self._require_open()
        if not bool(self._view.body_index) or self.width == 0 or self.height == 0:
            return None
        arr = np.ctypeslib.as_array(self._view.body_index, shape=(self.height, self.width))
        arr.flags.writeable = False
        return arr

    def release(self) -> None:
        if self._released:
            return
        self._released = True
        dev = self._dev
        self._dev = None
        if self._lib is not None and dev and (self._owner is None or self._owner._dev):
            self._lib.zs2_release_frame(dev, byref(self._view))

    def __enter__(self) -> "FrameGuard":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.release()

    def __del__(self) -> None:
        self.release()


class Zed2iSensor:
    """High-level zero-copy Python interface to `zedskel2_sdk.dll` (Windows) / `libzedskel2_sdk.so` (Linux)."""

    def __init__(
        self,
        serial: Optional[str | int] = None,
        *,
        svo_path: Optional[os.PathLike | str] = None,
        resolution: int = ZS2_RESOLUTION_HD1080,
        fps: int = 30,
        depth_mode: int = ZS2_DEPTH_NEURAL,
        body_format: int = ZS2_BODY_FORMAT_38,
        body_model: int = ZS2_BODY_MODEL_ACCURATE,
        coordinate_system: int = ZS2_COORD_LEFT_HANDED_Y_UP,
        stream_flags: int = ZS2_STREAM_DEFAULT,
        enable_body_fitting: bool = True,
        enable_body_tracking_id: bool = True,
        enable_floor_detection: bool = True,
        rotate_180: bool = False,
        mirror_skeleton: bool = False,
        detection_confidence_threshold: float = 40.0,
        minimum_keypoints_threshold: int = -1,
        skeleton_smoothing: float = 0.0,
        max_range_m: float = -1.0,
        depth_min_m: float = 0.3,
        depth_max_m: float = 10.0,
        sdk_gpu_id: int = -1,
        sdk_verbose: int = 0,
        lib_path: Optional[os.PathLike | str] = None,
    ) -> None:
        self._lib = _load_sdk_lib(lib_path)
        cfg = _CZs2Config()
        self._lib.zs2_default_config(byref(cfg))

        self._serial_b = str(serial).strip().encode("utf-8") if serial is not None and str(serial).strip() else None
        self._svo_b = str(Path(svo_path).expanduser()).encode("utf-8") if svo_path is not None else None

        cfg.serial = self._serial_b
        cfg.svo_path = self._svo_b
        cfg.resolution = int(resolution)
        cfg.fps = int(fps)
        cfg.depth_mode = int(depth_mode)
        cfg.body_format = int(body_format)
        cfg.body_model = int(body_model)
        cfg.coordinate_system = int(coordinate_system)
        cfg.stream_flags = int(stream_flags)
        cfg.enable_body_fitting = 1 if enable_body_fitting else 0
        cfg.enable_body_tracking_id = 1 if enable_body_tracking_id else 0
        cfg.enable_floor_detection = 1 if enable_floor_detection else 0
        cfg.rotate_180 = 1 if rotate_180 else 0
        cfg.mirror_skeleton = 1 if mirror_skeleton else 0
        cfg.minimum_keypoints_threshold = int(minimum_keypoints_threshold)
        cfg.sdk_gpu_id = int(sdk_gpu_id)
        cfg.sdk_verbose = int(sdk_verbose)
        cfg.detection_confidence_threshold = float(detection_confidence_threshold)
        cfg.skeleton_smoothing = float(skeleton_smoothing)
        cfg.max_range_m = float(max_range_m)
        cfg.depth_min_m = float(depth_min_m)
        cfg.depth_max_m = float(depth_max_m)

        err = ctypes.create_string_buffer(512)
        self._dev = self._lib.zs2_open(byref(cfg), err, len(err))
        if not self._dev:
            raise RuntimeError(f"zs2_open failed: {err.value.decode('utf-8', 'replace')}")
        self._last_seq: int = 0

    @property
    def serial(self) -> str:
        return self._lib.zs2_get_serial(self._dev).decode("utf-8", "replace")

    @property
    def model_name(self) -> str:
        return self._lib.zs2_get_model_name(self._dev).decode("utf-8", "replace")

    @property
    def pipeline_name(self) -> str:
        return self._lib.zs2_get_pipeline_name(self._dev).decode("utf-8", "replace")

    @property
    def resolution(self) -> Tuple[int, int]:
        w = c_uint32(0)
        h = c_uint32(0)
        self._lib.zs2_get_resolution(self._dev, byref(w), byref(h))
        return int(w.value), int(h.value)

    @property
    def body_format(self) -> BodyFormat:
        return BodyFormat(int(self._lib.zs2_get_body_format(self._dev)))

    @property
    def joint_names(self) -> Tuple[str, ...]:
        return joint_names_for_format(self.body_format)

    @property
    def bone_connections(self) -> Tuple[Tuple[int, int], ...]:
        return bone_connections_for_format(self.body_format)

    def start(self) -> None:
        self._last_seq = 0
        err = ctypes.create_string_buffer(512)
        if self._lib.zs2_start(self._dev, err, len(err)) != 0:
            raise RuntimeError(f"zs2_start failed: {err.value.decode('utf-8', 'replace')}")

    def stop(self) -> None:
        if self._dev:
            self._lib.zs2_stop(self._dev)

    def close(self) -> None:
        if self._dev:
            self._lib.zs2_close(self._dev)
            self._dev = None

    def reset_skeleton(self) -> None:
        self._lib.zs2_reset_skeleton(self._dev)

    def get_memory_rss_mb(self) -> Tuple[float, float]:
        host_mb = c_float(0.0)
        worker_mb = c_float(0.0)
        self._lib.zs2_get_memory_rss_mb(self._dev, byref(host_mb), byref(worker_mb))
        return float(host_mb.value), float(worker_mb.value)

    def get_intrinsics(self) -> Tuple[CameraIntrinsics, CameraIntrinsics]:
        depth_c = _CZs2CameraIntrinsics()
        color_c = _CZs2CameraIntrinsics()
        self._lib.zs2_get_intrinsics(self._dev, byref(depth_c), byref(color_c))
        return _intrinsics_from_c(depth_c), _intrinsics_from_c(color_c)

    def get_stereo_calibration(self) -> StereoCalibration:
        cal_c = _CZs2StereoCalibration()
        self._lib.zs2_get_stereo_calibration(self._dev, byref(cal_c))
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

    def wait_frame(self, timeout_ms: int = 1000) -> Optional[FrameGuard]:
        v = _CZs2FrameView()
        rc = self._lib.zs2_wait_frame(self._dev, c_uint64(self._last_seq), c_int32(timeout_ms), byref(v))
        if rc == 1:
            self._last_seq = int(v.frame_seq)
            return FrameGuard(self._lib, self._dev, v, _owner=self)
        if rc == 0:
            return None
        raise RuntimeError("zs2_wait_frame failed (stream stopped or camera disconnected)")

    def get_latest_frame(self) -> Optional[FrameGuard]:
        v = _CZs2FrameView()
        rc = self._lib.zs2_get_latest_frame(self._dev, byref(v))
        if rc == 1:
            self._last_seq = int(v.frame_seq)
            return FrameGuard(self._lib, self._dev, v, _owner=self)
        return None

    def project_camera_to_depth(self, xyz_m: Tuple[float, float, float]) -> Tuple[float, float]:
        inp = (c_float * 3)(float(xyz_m[0]), float(xyz_m[1]), float(xyz_m[2]))
        out = (c_float * 2)()
        self._lib.zs2_project_camera_to_depth(self._dev, inp, out)
        return float(out[0]), float(out[1])

    def project_camera_to_color(self, xyz_m: Tuple[float, float, float]) -> Tuple[float, float]:
        inp = (c_float * 3)(float(xyz_m[0]), float(xyz_m[1]), float(xyz_m[2]))
        out = (c_float * 2)()
        self._lib.zs2_project_camera_to_color(self._dev, inp, out)
        return float(out[0]), float(out[1])

    def map_depth_to_color(self, dx: int, dy: int, depth_mm: float) -> Optional[Tuple[float, float]]:
        out = (c_float * 2)()
        if self._lib.zs2_map_depth_to_color(self._dev, int(dx), int(dy), c_float(depth_mm), out) != 0:
            return None
        return float(out[0]), float(out[1])

    def deproject_depth_to_camera(self, dx: int, dy: int, depth_mm: float) -> Optional[Tuple[float, float, float]]:
        out = (c_float * 3)()
        if self._lib.zs2_deproject_depth_to_camera(self._dev, int(dx), int(dy), c_float(depth_mm), out) != 0:
            return None
        return float(out[0]), float(out[1]), float(out[2])

    def __enter__(self) -> "Zed2iSensor":
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
