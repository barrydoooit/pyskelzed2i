"""
End-to-end live verification script for multi-camera `pyzedskel2.Zed2iFusionSensor` (`sl::Fusion`):
  1. Verifies C ABI shared library + official ZED SDK version and lists connected ZED cameras.
  2. Opens `Zed2iFusionSensor` via ZED360 JSON, explicit camera serial list, or auto-discovery.
  3. Verifies camera poses (including PRIMARY_CAMERA identity check when override_gravity=True),
     intrinsics, projection/deprojection round-trip, fused 3D bodies, primary RGB/Depth,
     optional secondary camera views, per-frame hardware timestamps & exposure_end_timestamp_ns,
     and official `sl::FusionMetrics`.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

import pyzedskel2 as pzs2

_RES_MAP = {
    "hd2k": pzs2.Resolution.HD2K,
    "hd1080": pzs2.Resolution.HD1080,
    "hd720": pzs2.Resolution.HD720,
    "vga": pzs2.Resolution.VGA,
}
_FMT_MAP = {
    "18": pzs2.BodyFormat.BODY_18,
    "34": pzs2.BodyFormat.BODY_34,
    "38": pzs2.BodyFormat.BODY_38,
}
_MODEL_MAP = {
    "fast": pzs2.BodyModel.FAST,
    "medium": pzs2.BodyModel.MEDIUM,
    "accurate": pzs2.BodyModel.ACCURATE,
}
_DEPTH_MAP = {
    "neural_light": pzs2.DepthMode.NEURAL_LIGHT,
    "neural": pzs2.DepthMode.NEURAL,
    "neural_plus": pzs2.DepthMode.NEURAL_PLUS,
    "neural_max": pzs2.DepthMode.NEURAL_MAX,
}


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify pyzedskel2 multi-camera sl::Fusion live streaming")
    parser.add_argument("--lib-path", type=Path, default=None)
    parser.add_argument("--config", type=Path, default=None, help="Official ZED360 JSON configuration file")
    parser.add_argument(
        "--cameras",
        type=str,
        default=None,
        help="Comma-separated camera serial numbers (omitted = auto-discover all connected cameras)",
    )
    parser.add_argument("--primary", type=str, default=None, help="Primary camera serial number")
    parser.add_argument("--origin", choices=["primary", "world"], default="primary")
    parser.add_argument(
        "--override-gravity",
        choices=["auto", "true", "false"],
        default="auto",
        help="Override Fusion gravity alignment (true = strict rigid poses)",
    )
    parser.add_argument("--resolution", choices=list(_RES_MAP), default="hd1080")
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--depth-mode", choices=list(_DEPTH_MAP), default="neural")
    parser.add_argument("--body-format", choices=list(_FMT_MAP), default="38")
    parser.add_argument("--body-model", choices=list(_MODEL_MAP), default="accurate")
    parser.add_argument("--secondary-views", action="store_true")
    parser.add_argument("--duration", type=float, default=8.0)
    parser.add_argument("--min-fps", type=float, default=0.0, help="Optional minimum Fusion FPS threshold (0 = disable)")
    parser.add_argument(
        "--min-fused-cams",
        type=float,
        default=0.0,
        help="Optional minimum mean_camera_fused threshold (0 = disable)",
    )
    parser.add_argument("--sdk-verbose", type=int, default=0)
    args = parser.parse_args()

    print(f"[1/3] Official ZED SDK version: {pzs2.get_sdk_version(args.lib_path)}")
    devices = pzs2.list_devices(lib_path=args.lib_path)
    print(f"[2/3] Connected ZED cameras: {len(devices)}")
    for d in devices:
        print(f"      serial={d.serial} model={d.model_name} state={d.camera_state} path={d.path}")
    if not devices and args.config is None:
        print("FAIL: No ZED cameras detected.")
        return 1

    cameras_arg = None
    if args.config is None and args.cameras:
        serials = [s.strip() for s in args.cameras.split(",") if s.strip()]
        cameras_arg = []
        for idx, sn in enumerate(serials):
            pose = np.eye(4, dtype=np.float32)
            if idx > 0:
                pose[0, 3] = 0.5 * idx  # Tentative horizontal offset for uncalibrated testing
            cameras_arg.append(pzs2.FusionCameraSpec(serial=sn, pose_4x4=pose))

    origin_mode = (
        pzs2.FusionOriginMode.PRIMARY_CAMERA if args.origin == "primary" else pzs2.FusionOriginMode.WORLD
    )
    override_gravity = None
    if args.override_gravity == "true":
        override_gravity = True
    elif args.override_gravity == "false":
        override_gravity = False

    stream_flags = pzs2.StreamFlags.DEFAULT
    if args.secondary_views:
        stream_flags |= pzs2.StreamFlags.SECONDARY_VIEWS

    print(
        f"[3/3] Opening Zed2iFusionSensor (origin={args.origin}, res={args.resolution}@{args.fps}fps, "
        f"depth={args.depth_mode}, format=BODY_{args.body_format}, model={args.body_model}, "
        f"secondary_views={args.secondary_views}, duration={args.duration:.1f}s)..."
    )

    n_frames = 0
    n_timeouts = 0
    max_bodies = 0
    max_tracked_joints = 0
    mean_fused_samples: list[float] = []
    stdev_ms_samples: list[float] = []
    infer_ms_samples: list[float] = []
    primary_sync_ok = 0
    primary_rgb_ok = 0
    sec_rgb_ok = 0
    last_sensor_fps = 0.0
    last_skel_fps = 0.0
    last_cam_summary: list[str] = []

    with pzs2.Zed2iFusionSensor(
        config_path=args.config,
        cameras=cameras_arg,
        primary_serial=args.primary,
        origin_mode=origin_mode,
        resolution=_RES_MAP[args.resolution],
        fps=args.fps,
        depth_mode=_DEPTH_MAP[args.depth_mode],
        body_format=_FMT_MAP[args.body_format],
        body_model=_MODEL_MAP[args.body_model],
        stream_flags=stream_flags,
        override_gravity=override_gravity,
        sdk_verbose=args.sdk_verbose,
        lib_path=args.lib_path,
    ) as sensor:
        w, h = sensor.resolution
        expected_joints = len(sensor.joint_names)
        depth_intr, color_intr = sensor.get_intrinsics()
        print(
            f"      Opened {sensor.model_name} | primary={sensor.primary_serial} | "
            f"cameras={sensor.camera_serials} | res={w}x{h} | format={sensor.body_format.name} "
            f"({expected_joints} joints) | pipeline={sensor.pipeline_name}"
        )

        poses = sensor.get_camera_poses()
        for sn, pose in poses.items():
            t = pose[:3, 3]
            print(f"      Pose[{sn}]: t=({t[0]:+.3f}, {t[1]:+.3f}, {t[2]:+.3f}) m")
        if origin_mode == pzs2.FusionOriginMode.PRIMARY_CAMERA and override_gravity is True:
            prim_pose = poses[sensor.primary_serial]
            assert np.allclose(prim_pose, np.eye(4, dtype=np.float32), atol=1e-4), (
                f"Expected primary pose == Identity with PRIMARY_CAMERA + override_gravity=True, got:\n{prim_pose}"
            )

        # Projection / deprojection round-trip check on primary camera
        cx_i, cy_i = int(round(depth_intr.cx)), int(round(depth_intr.cy))
        xyz = sensor.deproject_depth_to_camera(cx_i, cy_i, 2000.0)
        assert xyz is not None
        u_c, v_c = sensor.project_camera_to_color(xyz)
        assert abs(u_c - cx_i) < 1e-1 and abs(v_c - cy_i) < 1e-1, (
            f"Round-trip mismatch: ({cx_i}, {cy_i}) -> {xyz} -> ({u_c:.2f}, {v_c:.2f})"
        )

        t_end = time.monotonic() + args.duration
        while time.monotonic() < t_end:
            frame = sensor.wait_frame(timeout_ms=2000)
            if frame is None:
                n_timeouts += 1
                continue
            with frame:
                assert isinstance(frame, pzs2.FrameGuard)
                n_frames += 1
                rgb = frame.color_bgrx
                depth_mm = frame.depth_mm
                depth_m = frame.depth_m
                if rgb is not None:
                    assert rgb.shape == (h, w, 4)
                    primary_rgb_ok += 1
                if depth_mm is not None:
                    assert depth_mm.shape == (h, w)
                if depth_m is not None:
                    assert depth_m.shape == (h, w)
                assert frame.image_timestamp_ns > 1_000_000_000_000_000_000
                assert frame.host_receive_timestamp_ns > 1_000_000_000_000_000_000

                exp_end = frame.get_exposure_end_timestamp_ns()
                assert exp_end == frame.exposure_end_timestamp_ns
                if frame.image_sync_trigger and frame.imu_timestamp_ns > 0:
                    primary_sync_ok += 1
                    expected_exp = (
                        frame.imu_timestamp_ns + (frame.image_timestamp_ns - frame.imu_timestamp_ns) // 2
                        if frame.image_timestamp_ns >= frame.imu_timestamp_ns
                        else frame.image_timestamp_ns
                    )
                    assert exp_end == expected_exp

                if args.secondary_views and len(frame.camera_views) > 1:
                    all_sec = True
                    for cv in frame.camera_views:
                        if not cv.is_primary and cv.color_bgrx is None:
                            all_sec = False
                    if all_sec:
                        sec_rgb_ok += 1

                mean_fused_samples.append(frame.mean_camera_fused)
                stdev_ms_samples.append(frame.mean_stdev_between_camera_ms)
                infer_ms_samples.append(frame.skeleton_infer_ms)
                last_sensor_fps = frame.sensor_fps
                last_skel_fps = frame.skeleton_fps
                last_cam_summary = [
                    f"{cv.serial}({'P' if cv.is_primary else 'S'}):present={int(cv.is_present)},"
                    f"fps={cv.received_fps:.1f},lat={cv.synced_latency_ms:.1f}ms,"
                    f"dt={cv.delta_ts_ms:.1f}ms,state={cv.sender_state}"
                    for cv in frame.camera_views
                ]

                if len(frame.bodies) > max_bodies:
                    max_bodies = len(frame.bodies)
                for b in frame.bodies:
                    assert b.joint_positions.shape[1] == 3
                    assert b.joint_color_uv.shape[1] == 2
                    tracked = int((b.joint_tracking_states == pzs2.TrackingState.TRACKED).sum())
                    if tracked > max_tracked_joints:
                        max_tracked_joints = tracked

        # Refresh and inspect final live camera poses
        live_poses = sensor.get_camera_poses()
        for sn, pose in live_poses.items():
            t = pose[:3, 3]
            print(f"      LivePose[{sn}]: t=({t[0]:+.3f}, {t[1]:+.3f}, {t[2]:+.3f}) m")
        host_mb, _ = sensor.get_memory_rss_mb()

    mean_fused = float(np.mean(mean_fused_samples)) if mean_fused_samples else 0.0
    mean_stdev = float(np.mean(stdev_ms_samples)) if stdev_ms_samples else 0.0
    mean_infer = float(np.mean(infer_ms_samples)) if infer_ms_samples else 0.0

    print(
        f"      Captured {n_frames} fused frames (timeouts={n_timeouts}) | "
        f"Fusion FPS={last_sensor_fps:.1f} | Skel FPS={last_skel_fps:.1f} | "
        f"mean_proc={mean_infer:.2f} ms | RSS={host_mb:.1f} MB"
    )
    print(
        f"      mean_camera_fused={mean_fused:.2f} | mean_stdev_between_camera={mean_stdev:.2f} ms | "
        f"primary_rgb={primary_rgb_ok}/{n_frames} | primary_sync_trigger={primary_sync_ok}/{n_frames} | "
        f"max_bodies={max_bodies} (max_tracked_joints={max_tracked_joints})"
    )
    if args.secondary_views:
        print(f"      secondary_views_rgb_present={sec_rgb_ok}/{n_frames}")
    if last_cam_summary:
        print("      Per-camera stats: " + " | ".join(last_cam_summary))

    if n_frames < 5:
        print(f"FAIL: Expected >= 5 fused frames, got {n_frames}.")
        return 2
    if primary_rgb_ok < max(1, int(n_frames * 0.8)):
        print(f"FAIL: Primary RGB presence too low ({primary_rgb_ok}/{n_frames}).")
        return 3
    if args.min_fps > 0.0 and last_sensor_fps < args.min_fps:
        print(f"FAIL: Fusion FPS {last_sensor_fps:.2f} below --min-fps {args.min_fps:.2f}.")
        return 4
    if args.min_fused_cams > 0.0 and mean_fused < args.min_fused_cams:
        print(f"FAIL: mean_camera_fused {mean_fused:.2f} below --min-fused-cams {args.min_fused_cams:.2f}.")
        return 5

    print("RESULT: LIVE MULTI-CAMERA FUSION VERIFICATION PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
