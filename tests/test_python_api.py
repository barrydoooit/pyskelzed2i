"""Unit tests for `pyzedskel2` / `zedskel2_sdk` public Python API, enums, topologies, and C ABI layout."""

from __future__ import annotations

import ctypes
import inspect
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

import pyzedskel2 as pzs2
import zedskel2_sdk as zs2
from zedskel2_sdk.fusion import (
    FusionFrameGuard,
    _CZs2FusionCameraFrame,
    _CZs2FusionCameraMetrics,
    _CZs2FusionCameraSpec,
    _CZs2FusionConfig,
    _CZs2FusionFrameView,
    _bind_fusion_api,
)
from zedskel2_sdk.sensor import (
    FrameGuard,
    _CZs2Body,
    _CZs2CameraIntrinsics,
    _CZs2Config,
    _CZs2DeviceInfo,
    _CZs2FrameView,
    _CZs2Joint,
    _CZs2StereoCalibration,
    _load_sdk_lib,
    _resolve_lib_path,
)


def test_public_exports_and_topologies() -> None:
    assert pzs2.Zed2iSensor is zs2.Zed2iSensor
    assert pzs2.Zed2iFusionSensor is zs2.Zed2iFusionSensor
    assert pzs2.FrameGuard is zs2.FrameGuard
    assert pzs2.FusionFrameGuard is zs2.FusionFrameGuard
    assert pzs2.FusionCameraSpec is zs2.FusionCameraSpec
    assert pzs2.FusionCameraView is zs2.FusionCameraView
    assert pzs2.FusionOriginMode is zs2.FusionOriginMode
    assert issubclass(zs2.FusionFrameGuard, zs2.FrameGuard)
    assert pzs2.BodyFormat is zs2.BodyFormat
    assert pzs2.BodyModel is zs2.BodyModel
    assert pzs2.DepthMode is zs2.DepthMode
    assert pzs2.Resolution is zs2.Resolution
    assert pzs2.JointType is zs2.Body38Joint

    assert len(zs2.BODY_38_JOINT_NAMES) == 38
    assert len(zs2.BODY_34_JOINT_NAMES) == 34
    assert len(zs2.BODY_18_JOINT_NAMES) == 18
    assert len(set(zs2.BODY_38_JOINT_NAMES)) == 38
    assert len(set(zs2.BODY_34_JOINT_NAMES)) == 34
    assert len(set(zs2.BODY_18_JOINT_NAMES)) == 18

    for fmt, names, bones in (
        (zs2.BodyFormat.BODY_38, zs2.BODY_38_JOINT_NAMES, zs2.BODY_38_BONE_CONNECTIONS),
        (zs2.BodyFormat.BODY_34, zs2.BODY_34_JOINT_NAMES, zs2.BODY_34_BONE_CONNECTIONS),
        (zs2.BodyFormat.BODY_18, zs2.BODY_18_JOINT_NAMES, zs2.BODY_18_BONE_CONNECTIONS),
    ):
        assert zs2.joint_names_for_format(fmt) == names
        assert zs2.bone_connections_for_format(fmt) == bones
        n = len(names)
        for a, b in bones:
            assert 0 <= a < n and 0 <= b < n and a != b

    assert zs2.StreamFlags.DEFAULT == (zs2.StreamFlags.DEPTH | zs2.StreamFlags.COLOR | zs2.StreamFlags.BODY)
    assert zs2.StreamFlags.ALL == 0x3F
    assert zs2.StreamFlags.SECONDARY_VIEWS == 0x40
    assert zs2.FusionOriginMode.PRIMARY_CAMERA == 0
    assert zs2.FusionOriginMode.WORLD == 1
    assert zs2.TrackingState.TRACKED == 2


def test_c_struct_abi_layout() -> None:
    assert ctypes.sizeof(_CZs2CameraIntrinsics) == 56
    assert ctypes.sizeof(_CZs2StereoCalibration) == 144
    assert ctypes.sizeof(_CZs2DeviceInfo) == 248
    assert ctypes.sizeof(_CZs2Joint) == 56
    assert ctypes.sizeof(_CZs2Body) == 2208

    if ctypes.sizeof(ctypes.c_void_p) == 8:
        assert ctypes.sizeof(_CZs2Config) == 96
        assert _CZs2Config.depth_max_m.offset == 92
        assert ctypes.sizeof(_CZs2FrameView) == 35552
        assert _CZs2FrameView.image_timestamp_ns.offset == 16
        assert _CZs2FrameView.skeleton_timestamp_ns.offset == 24
        assert _CZs2FrameView.imu_timestamp_ns.offset == 32
        assert _CZs2FrameView.exposure_end_timestamp_ns.offset == 40
        assert _CZs2FrameView.host_receive_timestamp_ns.offset == 48
        assert _CZs2FrameView.color_bgrx.offset == 88
        assert _CZs2FrameView.image_sync_trigger.offset == 212
        assert _CZs2FrameView.bodies.offset == 216
        assert _CZs2FrameView._slot_id.offset == 35544

        assert ctypes.sizeof(_CZs2FusionCameraSpec) == 104
        assert _CZs2FusionCameraSpec.pose_4x4.offset == 40
        assert ctypes.sizeof(_CZs2FusionConfig) == 112
        assert _CZs2FusionConfig.max_lateness_ms.offset == 108
        assert ctypes.sizeof(_CZs2FusionCameraMetrics) == 80
        assert ctypes.sizeof(_CZs2FusionCameraFrame) == 104
        assert ctypes.sizeof(_CZs2FusionFrameView) == 36400
        assert _CZs2FusionFrameView.base.offset == 0
        assert _CZs2FusionFrameView.mean_camera_fused.offset == 35552
        assert _CZs2FusionFrameView.cameras.offset == 35568


def test_frame_guard_and_sensor_signature() -> None:
    sig = inspect.signature(zs2.Zed2iSensor.__init__)
    assert sig.parameters["resolution"].default == zs2.ZS2_RESOLUTION_HD1080
    assert sig.parameters["fps"].default == 30
    assert sig.parameters["depth_mode"].default == zs2.ZS2_DEPTH_NEURAL
    assert sig.parameters["body_format"].default == zs2.ZS2_BODY_FORMAT_38
    assert sig.parameters["body_model"].default == zs2.ZS2_BODY_MODEL_ACCURATE
    assert sig.parameters["coordinate_system"].default == zs2.ZS2_COORD_LEFT_HANDED_Y_UP
    assert sig.parameters["stream_flags"].default == zs2.ZS2_STREAM_DEFAULT
    assert sig.parameters["rotate_180"].default is False
    assert sig.parameters["mirror_skeleton"].default is False

    # Synthetic zero-copy buffer test
    w, h = 8, 6
    color_buf = np.zeros((h, w, 4), dtype=np.uint8)
    color_buf[2, 3] = (10, 20, 30, 255)
    depth_mm_buf = np.full((h, w), 1500, dtype=np.uint16)
    depth_m_buf = np.full((h, w), 1.5, dtype=np.float32)

    view = _CZs2FrameView()
    view.frame_seq = 7
    view.timestamp_sec = 100.5
    view.image_timestamp_ns = 1797500000250000000
    view.skeleton_timestamp_ns = 1797500000250000000
    view.imu_timestamp_ns = 1797500000218600000
    view.host_receive_timestamp_ns = 1797500000255500000
    view.sensor_fps = 30.0
    view.skeleton_fps = 30.0
    view.skeleton_infer_ms = 11.2
    view.stream_flags = zs2.ZS2_STREAM_DEFAULT
    view.width = w
    view.height = h
    view.body_format = zs2.ZS2_BODY_FORMAT_38
    view.body_count = 1
    view.imu_valid = 1
    view.image_sync_trigger = 1
    view.color_bgrx = color_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
    view.depth_mm = depth_mm_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16))
    view.depth_m = depth_m_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    view.bodies[0].tracking_id = 42
    view.bodies[0].is_tracked = 1
    view.bodies[0].slot_index = 0
    view.bodies[0].joint_count = 38
    view.bodies[0].confidence = 91.5
    view.bodies[0].joints[0].pos[0] = 0.1
    view.bodies[0].joints[0].pos[1] = 0.2
    view.bodies[0].joints[0].pos[2] = 2.0
    view.bodies[0].joints[0].confidence = 88.0
    view.bodies[0].joints[0].tracking_state = zs2.TrackingState.TRACKED

    fg = FrameGuard(None, None, view)
    with fg:
        assert fg.frame_seq == 7
        assert fg.image_timestamp_ns == 1797500000250000000
        assert fg.skeleton_timestamp_ns == 1797500000250000000
        assert fg.imu_timestamp_ns == 1797500000218600000
        assert fg.exposure_end_timestamp_ns == 1797500000234300000
        assert fg.get_exposure_end_timestamp_ns() == 1797500000234300000
        assert math.isclose(fg.exposure_end_timestamp_sec, 1797500000.2343, abs_tol=1e-6)
        assert fg.host_receive_timestamp_ns == 1797500000255500000
        assert fg.image_sync_trigger is True
        assert math.isclose(fg.image_timestamp_sec, 1797500000.25, abs_tol=1e-6)
        assert math.isclose(fg.skeleton_timestamp_sec, 1797500000.25, abs_tol=1e-6)
        assert math.isclose(fg.imu_timestamp_sec, 1797500000.2186, abs_tol=1e-6)
        assert fg.color_bgrx is not None and fg.color_bgrx.shape == (h, w, 4)
        assert not fg.color_bgrx.flags.writeable
        assert tuple(fg.color_bgrx[2, 3]) == (10, 20, 30, 255)
        assert fg.registered_bgrx is not None and fg.registered_bgrx.shape == (h, w, 4)
        assert fg.depth_mm is not None and int(fg.depth_mm[0, 0]) == 1500
        assert fg.depth_m is not None and math.isclose(float(fg.depth_m[0, 0]), 1.5, abs_tol=1e-6)
        assert len(fg.bodies) == 1
        b0 = fg.bodies[0]
        assert b0.tracking_id == 42
        assert b0.is_tracked is True
        assert b0.root_position.shape == (3,)
        assert b0.root_velocity.shape == (3,)
        assert b0.joint_positions.shape == (38, 3)
        assert b0.joint_orientations.shape == (38, 4)
        assert b0.joint_confidences.shape == (38,)
        assert int(b0.joint_tracking_states[0]) == zs2.TrackingState.TRACKED
        assert math.isclose(float(b0.joint_positions[0, 2]), 2.0, abs_tol=1e-5)


def test_fusion_frame_guard_and_sensor_signature() -> None:
    sig = inspect.signature(zs2.Zed2iFusionSensor.__init__)
    assert sig.parameters["origin_mode"].default == zs2.ZS2_FUSION_ORIGIN_PRIMARY_CAMERA
    assert sig.parameters["resolution"].default == zs2.ZS2_RESOLUTION_HD1080
    assert sig.parameters["fps"].default == 30
    assert sig.parameters["depth_mode"].default == zs2.ZS2_DEPTH_NEURAL
    assert sig.parameters["body_format"].default == zs2.ZS2_BODY_FORMAT_38
    assert sig.parameters["body_model"].default == zs2.ZS2_BODY_MODEL_ACCURATE
    assert sig.parameters["stream_flags"].default == zs2.ZS2_STREAM_DEFAULT
    assert sig.parameters["override_gravity"].default is None

    w, h = 8, 6
    c0_buf = np.zeros((h, w, 4), dtype=np.uint8)
    c0_buf[1, 2] = (5, 15, 25, 255)
    c1_buf = np.zeros((h, w, 4), dtype=np.uint8)
    c1_buf[3, 4] = (50, 60, 70, 255)
    d0_mm = np.full((h, w), 1800, dtype=np.uint16)

    fview = _CZs2FusionFrameView()
    fview.base.frame_seq = 11
    fview.base.image_timestamp_ns = 1797500000250000000
    fview.base.skeleton_timestamp_ns = 1797500000250000000
    fview.base.imu_timestamp_ns = 1797500000218600000
    fview.base.image_sync_trigger = 1
    fview.base.width = w
    fview.base.height = h
    fview.base.body_format = zs2.ZS2_BODY_FORMAT_38
    fview.base.body_count = 1
    fview.base.color_bgrx = c0_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
    fview.base.depth_mm = d0_mm.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16))
    fview.base.bodies[0].tracking_id = 9
    fview.base.bodies[0].is_tracked = 1
    fview.base.bodies[0].joint_count = 38
    fview.base.bodies[0].joints[0].pos[2] = 2.5
    fview.base.bodies[0].joints[0].confidence = 95.0
    fview.base.bodies[0].joints[0].tracking_state = zs2.TrackingState.TRACKED

    fview.mean_camera_fused = 2.0
    fview.mean_stdev_between_camera_ms = 4.2
    fview.camera_count = 2
    fview.primary_camera_index = 0

    fview.cameras[0].metrics.serial_number = 36643521
    fview.cameras[0].metrics.is_primary = 1
    fview.cameras[0].metrics.is_present = 1
    fview.cameras[0].metrics.received_fps = 30.0
    fview.cameras[0].metrics.width = w
    fview.cameras[0].metrics.height = h
    fview.cameras[0].metrics.image_timestamp_ns = 1797500000250000000
    fview.cameras[0].metrics.imu_timestamp_ns = 1797500000218600000
    fview.cameras[0].metrics.exposure_end_timestamp_ns = 1797500000234300000
    fview.cameras[0].metrics.image_sync_trigger = 1
    fview.cameras[0].color_bgrx = c0_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
    fview.cameras[0].depth_mm = d0_mm.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16))

    fview.cameras[1].metrics.serial_number = 32125494
    fview.cameras[1].metrics.is_primary = 0
    fview.cameras[1].metrics.is_present = 1
    fview.cameras[1].metrics.received_fps = 29.8
    fview.cameras[1].metrics.width = w
    fview.cameras[1].metrics.height = h
    fview.cameras[1].metrics.image_timestamp_ns = 1797500000254000000
    fview.cameras[1].metrics.exposure_end_timestamp_ns = 1797500000254000000
    fview.cameras[1].color_bgrx = c1_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))

    fg = FusionFrameGuard(None, None, fview)
    assert isinstance(fg, FrameGuard)
    with fg:
        assert fg.frame_seq == 11
        assert fg.get_exposure_end_timestamp_ns() == 1797500000234300000
        assert math.isclose(fg.mean_camera_fused, 2.0, abs_tol=1e-5)
        assert math.isclose(fg.mean_stdev_between_camera_ms, 4.2, abs_tol=1e-5)
        assert len(fg.camera_views) == 2
        assert fg.primary_camera_index == 0
        c0 = fg.get_camera_view("36643521")
        c1 = fg.get_camera_view(1)
        assert c0 is not None and c0.is_primary is True
        assert c1 is not None and c1.serial == "32125494" and c1.is_primary is False
        assert c0.color_bgrx is not None and tuple(c0.color_bgrx[1, 2]) == (5, 15, 25, 255)
        assert c1.color_bgrx is not None and tuple(c1.color_bgrx[3, 4]) == (50, 60, 70, 255)
        assert fg.color_bgrx is not None and tuple(fg.color_bgrx[1, 2]) == (5, 15, 25, 255)
        assert len(fg.bodies) == 1 and fg.bodies[0].tracking_id == 9


def test_native_library_if_built() -> None:
    resolved = Path(_resolve_lib_path(None))
    if not resolved.is_file():
        return
    lib = _bind_fusion_api(_load_sdk_lib(resolved))
    cfg = _CZs2Config()
    cfg.resolution = 99
    cfg.stream_flags = 0
    lib.zs2_default_config(ctypes.byref(cfg))
    assert cfg.resolution == zs2.ZS2_RESOLUTION_HD1080
    assert cfg.fps == 30
    assert cfg.depth_mode == zs2.ZS2_DEPTH_NEURAL
    assert cfg.body_format == zs2.ZS2_BODY_FORMAT_38
    assert cfg.body_model == zs2.ZS2_BODY_MODEL_ACCURATE
    assert cfg.stream_flags == zs2.ZS2_STREAM_DEFAULT
    assert zs2.get_timestamp_clock(resolved) == zs2.TimestampClock.SYSTEM
    assert zs2.get_current_timestamp_ns(resolved) > 1_000_000_000_000_000_000
    fv = _CZs2FrameView()
    fv.image_timestamp_ns = 1797500000250000000
    fv.imu_timestamp_ns = 1797500000218500000
    fv.image_sync_trigger = 1
    assert int(lib.zs2_get_exposure_end_timestamp_ns(ctypes.byref(fv))) == 1797500000234250000

    fcfg = _CZs2FusionConfig()
    fcfg.origin_mode = 99
    fcfg.resolution = 99
    lib.zs2_fusion_default_config(ctypes.byref(fcfg))
    assert fcfg.origin_mode == zs2.ZS2_FUSION_ORIGIN_PRIMARY_CAMERA
    assert fcfg.resolution == zs2.ZS2_RESOLUTION_HD1080
    assert fcfg.fps == 30
    assert fcfg.body_format == zs2.ZS2_BODY_FORMAT_38
    assert fcfg.stream_flags == zs2.ZS2_STREAM_DEFAULT
    assert math.isclose(fcfg.max_lateness_ms, 50.0, abs_tol=1e-5)

    for fmt, expected_names in (
        (zs2.ZS2_BODY_FORMAT_18, zs2.BODY_18_JOINT_NAMES),
        (zs2.ZS2_BODY_FORMAT_34, zs2.BODY_34_JOINT_NAMES),
        (zs2.ZS2_BODY_FORMAT_38, zs2.BODY_38_JOINT_NAMES),
    ):
        assert int(lib.zs2_joint_count_for_format(fmt)) == len(expected_names)
        for idx, expected in enumerate(expected_names):
            actual = lib.zs2_joint_name(fmt, idx).decode("utf-8")
            assert actual == expected, f"fmt={fmt} idx={idx}: {actual} != {expected}"


def test_docker_worker_body_serialization() -> None:
    import importlib.util

    worker_path = Path(__file__).resolve().parents[1] / "docker" / "app" / "zed_worker.py"
    spec = importlib.util.spec_from_file_location("_test_zed_worker", worker_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    view = _CZs2FrameView()
    view.body_format = zs2.ZS2_BODY_FORMAT_38
    view.body_count = 1
    view.bodies[0].tracking_id = 17
    view.bodies[0].is_tracked = 1
    view.bodies[0].slot_index = 0
    view.bodies[0].joint_count = 38
    view.bodies[0].confidence = 87.654
    view.bodies[0].action_state = zs2.ZS2_ACTION_MOVING
    view.bodies[0].root_pos[0] = 1.23456
    view.bodies[0].root_pos[1] = 0.5
    view.bodies[0].root_pos[2] = 2.75
    view.bodies[0].root_vel[0] = -0.12345
    view.bodies[0].root_vel[1] = 0.0
    view.bodies[0].root_vel[2] = 0.45
    view.bodies[0].global_root_orientation[3] = 1.0
    view.bodies[0].bbox_2d[0] = 100.25
    view.bodies[0].bbox_2d[1] = 50.5
    view.bodies[0].bbox_2d[2] = 300.75
    view.bodies[0].bbox_2d[3] = 500.0
    view.bodies[0].joints[0].pos[0] = 1.23456
    view.bodies[0].joints[0].pos[1] = 0.5
    view.bodies[0].joints[0].pos[2] = 2.75
    view.bodies[0].joints[0].confidence = 92.34
    view.bodies[0].joints[0].tracking_state = zs2.TrackingState.TRACKED

    fg = FrameGuard(None, None, view)
    with fg:
        serialized = mod._serialize_bodies(fg.bodies, np)
        assert len(serialized) == 1
        item = serialized[0]
        assert item["tracking_id"] == 17
        assert item["is_tracked"] is True
        assert item["action_state"] == int(zs2.ZS2_ACTION_MOVING)
        assert item["root_pos"] == [1.2346, 0.5, 2.75]
        assert item["root_vel"] == [-0.1235, 0.0, 0.45]
        assert len(item["joint_positions"]) == 38
        assert len(item["joint_tracking_states"]) == 38
        assert item["joint_tracking_states"][0] == int(zs2.TrackingState.TRACKED)


def test_clock_sync_estimator() -> None:
    import importlib.util

    client_path = Path(__file__).resolve().parents[1] / "docker" / "app" / "client_example.py"
    spec = importlib.util.spec_from_file_location("_test_client_example", client_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_test_client_example"] = mod
    spec.loader.exec_module(mod)

    ClockSync = mod.ClockSync

    # 1. Exact positive offset with symmetric 2 ms RTT and 0.2 ms server processing time
    true_offset = 123_456_789
    cs = ClockSync(window_size=8, top_k=3)
    t1 = 1_797_600_000_000_000_000
    t2 = t1 + true_offset + 1_000_000
    t3 = t2 + 200_000
    t4 = t1 + 1_000_000 + 200_000 + 1_000_000
    sample = cs.record_pong(t1, t2, t3, t4, server_monotonic_ns=42_000_000_000)
    assert sample is not None
    assert sample.rtt_ns == 2_000_000
    assert sample.offset_ns == true_offset
    assert cs.ready is True
    assert cs.offset_ns == true_offset
    assert cs.min_rtt_ns == 2_000_000
    assert cs.to_client_ns(t1 + true_offset + 5_000_000) == t1 + 5_000_000

    # 2. Exact negative offset
    neg_offset = -87_654_321
    cs_neg = ClockSync(window_size=8, top_k=3)
    t2n = t1 + neg_offset + 1_500_000
    t3n = t2n + 100_000
    t4n = t1 + 3_100_000
    sn = cs_neg.record_pong(t1, t2n, t3n, t4n)
    assert sn is not None
    assert sn.rtt_ns == 3_000_000
    assert cs_neg.offset_ns == neg_offset
    assert cs_neg.to_client_ns(t1 + neg_offset) == t1

    # 3. Min-RTT top-k filtering rejects +50 ms asymmetric downstream jitter spikes
    cs_jit = ClockSync(window_size=8, top_k=3)
    base_off = 50_000_000
    for up_ns, down_ns in (
        (500_000, 50_500_000),  # +50 ms asymmetric spike
        (600_000, 600_000),
        (500_000, 500_000),
        (550_000, 550_000),
        (400_000, 40_400_000),  # +40 ms asymmetric spike
    ):
        proc_ns = 150_000
        s = cs_jit.record_pong(t1, t1 + base_off + up_ns, t1 + base_off + up_ns + proc_ns, t1 + up_ns + proc_ns + down_ns)
        assert s is not None
    assert cs_jit.min_rtt_ns == 1_000_000
    assert cs_jit.offset_ns == base_off

    # 4. Large 19-digit offset (server Unix ns vs client monotonic ns) with even top_k has zero float64 rounding loss
    big_off = 1_797_600_000_000_000_123
    cs_mono = ClockSync(window_size=4, top_k=2, clock_fn=lambda: 500_000_000_000)
    mt1 = 500_000_000_000
    for rtt_half in (400_000, 450_000):
        cs_mono.record_pong(mt1, mt1 + big_off + rtt_half, mt1 + big_off + rtt_half + 50_000, mt1 + 2 * rtt_half + 50_000)
    assert cs_mono.offset_ns == big_off
    assert cs_mono.to_client_ns(mt1 + big_off + 999) == mt1 + 999

    # 5. Reject impossible / backward-clock / legacy-pong samples without corrupting state
    assert cs_jit.record_pong(t1, t1 + 100, t1 + 100, t1 - 1) is None
    assert cs_jit.record_pong(t1, t1 + 500, t1 + 400, t1 + 1000) is None
    assert cs_jit.record_pong(t1, t1 + 100, t1 + 900, t1 + 500) is None
    assert cs_jit.record_pong_message({"type": "pong"}, t4_ns=t1 + 1000) is None
    assert cs_jit.offset_ns == base_off

    # 6. Sliding window replaces stale offset after a full refresh burst
    cs_win = ClockSync(window_size=4, top_k=3)
    for _ in range(4):
        cs_win.record_pong(t1, t1 + 10_000_000 + 500_000, t1 + 10_000_000 + 600_000, t1 + 1_100_000)
    assert cs_win.offset_ns == 10_000_000
    for _ in range(4):
        cs_win.record_pong(t1, t1 + 25_000_000 + 600_000, t1 + 25_000_000 + 700_000, t1 + 1_300_000)
    assert cs_win.offset_ns == 25_000_000


def test_docker_server_time_protocol() -> None:
    import asyncio

    try:
        import cv2  # noqa: F401
        import fastapi  # noqa: F401
    except ImportError:
        return

    docker_dir = str(Path(__file__).resolve().parents[1] / "docker")
    if docker_dir not in sys.path:
        sys.path.insert(0, docker_dir)
    from app import server as srv

    assert srv._extract_client_tx_ns(12345) == 12345
    assert srv._extract_client_tx_ns(True) is None
    assert srv._extract_client_tx_ns("12345") is None
    assert srv._extract_client_tx_ns(None) is None

    res = asyncio.run(srv.server_time(client_tx_ns=1_797_600_000_123_456_789, x_zed_token=srv.API_TOKEN or None))
    assert res["type"] == "time"
    assert res["client_tx_ns"] == 1_797_600_000_123_456_789
    assert isinstance(res["server_rx_ns"], int) and res["server_rx_ns"] > 1_000_000_000_000_000_000
    assert isinstance(res["server_tx_ns"], int) and res["server_tx_ns"] >= res["server_rx_ns"]
    assert isinstance(res["server_monotonic_ns"], int) and res["server_monotonic_ns"] > 0

    pong = srv._make_time_payload("pong", res["server_rx_ns"], client_tx_ns=999, seq=7)
    assert pong["type"] == "pong"
    assert pong["client_tx_ns"] == 999
    assert pong["seq"] == 7
    assert pong["server_tx_ns"] >= pong["server_rx_ns"]

    ok, meta, err = srv.manager.wait_until_running(timeout_sec=5.0, session_id="nonexistent-session")
    assert ok is False and meta is None and err == "Session disconnected"


if __name__ == "__main__":
    test_public_exports_and_topologies()
    test_c_struct_abi_layout()
    test_frame_guard_and_sensor_signature()
    test_fusion_frame_guard_and_sensor_signature()
    test_docker_worker_body_serialization()
    test_clock_sync_estimator()
    test_docker_server_time_protocol()
    test_native_library_if_built()
    print("RESULT: PYTHON API & C ABI CHECK PASSED.")
