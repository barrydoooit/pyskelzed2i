"""
End-to-end live verification script for Windows x64 and Linux `pyzedskel2`:
  1. Verifies C ABI shared library symbols, joint tables, and official ZED SDK version.
  2. Enumerates connected ZED cameras (`list_devices`).
  3. Opens live ZED 2i via `pyzedskel2.Zed2iSensor` with official BODY_38 + HUMAN_BODY_ACCURATE,
     verifies intrinsics, stereo calibration, projection/deprojection round-trip accuracy,
     streams RGB + Depth + official 3D skeletons + optional BodyIndex & Right RGB,
     tracks FPS/latency/drop stability (specifically checking 5m extension cable reliability),
     and closes cleanly.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

import pyzedskel2 as pzs2
from zedskel2_sdk.sensor import _load_sdk_lib, _resolve_lib_path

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
    parser = argparse.ArgumentParser(description="Verify pyzedskel2 shared library + live ZED 2i sensor")
    parser.add_argument("--lib-path", type=Path, default=None)
    parser.add_argument("--serial", type=str, default=None)
    parser.add_argument("--resolution", choices=list(_RES_MAP), default="hd1080")
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--depth-mode", choices=list(_DEPTH_MAP), default="neural")
    parser.add_argument("--body-format", choices=list(_FMT_MAP), default="38")
    parser.add_argument("--body-model", choices=list(_MODEL_MAP), default="accurate")
    parser.add_argument("--all-streams", action="store_true")
    parser.add_argument("--rotate-180", action="store_true")
    parser.add_argument("--duration", type=float, default=10.0, help="Live streaming duration (seconds)")
    args = parser.parse_args()

    resolved_lib = _resolve_lib_path(args.lib_path)
    print(f"[1/3] Checking C ABI shared library: {resolved_lib}")
    _load_sdk_lib(args.lib_path)
    sdk_ver = pzs2.get_sdk_version(args.lib_path)
    print(f"      Linked official Stereolabs ZED SDK version: {sdk_ver}")

    print("[2/3] Enumerating connected ZED devices...")
    devices = pzs2.list_devices(lib_path=args.lib_path)
    if not devices:
        print("FAIL: No ZED devices detected by official ZED SDK.")
        return 1
    for d in devices:
        print(f"      Found: model={d.model_name} serial={d.serial} state={d.camera_state} path={d.path}")

    body_fmt = _FMT_MAP[args.body_format]
    expected_joints = len(pzs2.joint_names_for_format(body_fmt))
    stream_flags = pzs2.StreamFlags.ALL if args.all_streams else pzs2.StreamFlags.DEFAULT
    print(
        f"[3/3] Opening live ZED 2i ({args.resolution}@{args.fps}fps, depth={args.depth_mode}, "
        f"format=BODY_{args.body_format}, model={args.body_model}, duration={args.duration:.1f}s)..."
    )

    n_frames = 0
    n_timeouts = 0
    max_bodies = 0
    max_tracked_joints = 0
    infer_ms_list: list[float] = []
    frame_gap_ms_list: list[float] = []
    steady_gap_ms_list: list[float] = []
    last_ts_ns: int | None = None
    last_sensor_fps = 0.0
    last_skel_fps = 0.0
    valid_depth_ratio_sum = 0.0
    imu_ok_frames = 0
    sync_trigger_frames = 0
    imu_minus_img_ms: list[float] = []

    with pzs2.Zed2iSensor(
        serial=args.serial,
        resolution=_RES_MAP[args.resolution],
        fps=args.fps,
        depth_mode=_DEPTH_MAP[args.depth_mode],
        body_format=body_fmt,
        body_model=_MODEL_MAP[args.body_model],
        stream_flags=stream_flags,
        rotate_180=args.rotate_180,
        lib_path=args.lib_path,
    ) as sensor:
        w, h = sensor.resolution
        depth_intr, color_intr = sensor.get_intrinsics()
        stereo = sensor.get_stereo_calibration()
        print(
            f"      Opened model={sensor.model_name} serial={sensor.serial} res={w}x{h} "
            f"pipeline={sensor.pipeline_name}"
        )
        print(
            f"      Intrinsics: fx={color_intr.fx:.2f} fy={color_intr.fy:.2f} "
            f"cx={color_intr.cx:.2f} cy={color_intr.cy:.2f} baseline={stereo.baseline_m * 1000.0:.2f} mm"
        )

        # Projection / deprojection round-trip check
        cx_i, cy_i = int(round(depth_intr.cx)), int(round(depth_intr.cy))
        xyz = sensor.deproject_depth_to_camera(cx_i, cy_i, 2000.0)
        assert xyz is not None and abs(xyz[2] - 2.0) < 1e-4
        u_d, v_d = sensor.project_camera_to_depth(xyz)
        u_c, v_c = sensor.project_camera_to_color(xyz)
        assert abs(u_d - cx_i) < 1e-2 and abs(v_d - cy_i) < 1e-2
        assert abs(u_c - cx_i) < 1e-2 and abs(v_c - cy_i) < 1e-2
        mapped = sensor.map_depth_to_color(cx_i, cy_i, 2000.0)
        assert mapped == (float(cx_i), float(cy_i))

        t_end = time.monotonic() + args.duration
        while time.monotonic() < t_end:
            frame = sensor.wait_frame(timeout_ms=1500)
            if frame is None:
                n_timeouts += 1
                continue
            with frame:
                n_frames += 1
                rgb = frame.color_bgrx
                depth_mm = frame.depth_mm
                depth_m = frame.depth_m
                assert rgb is not None and rgb.shape == (h, w, 4)
                assert depth_mm is not None and depth_mm.shape == (h, w)
                assert depth_m is not None and depth_m.shape == (h, w)
                assert frame.image_timestamp_ns > 1_000_000_000_000_000_000
                assert frame.skeleton_timestamp_ns == frame.image_timestamp_ns
                assert frame.host_receive_timestamp_ns > 1_000_000_000_000_000_000
                if args.all_streams:
                    assert frame.color_right_bgrx is not None and frame.color_right_bgrx.shape == (h, w, 4)
                    assert frame.confidence is not None and frame.confidence.shape == (h, w)
                    assert frame.body_index is not None and frame.body_index.shape == (h, w)

                valid_depth_ratio_sum += float(np.count_nonzero(depth_mm)) / float(w * h)
                if frame.imu_valid:
                    imu_ok_frames += 1
                    assert frame.imu_timestamp_ns > 1_000_000_000_000_000_000
                    if frame.image_sync_trigger:
                        sync_trigger_frames += 1
                        expected_exp_end = (
                            frame.imu_timestamp_ns + (frame.image_timestamp_ns - frame.imu_timestamp_ns) // 2
                            if frame.image_timestamp_ns >= frame.imu_timestamp_ns
                            else frame.image_timestamp_ns
                        )
                        assert frame.exposure_end_timestamp_ns == expected_exp_end
                        assert frame.get_exposure_end_timestamp_ns() == expected_exp_end
                        imu_minus_img_ms.append((frame.imu_timestamp_ns - frame.image_timestamp_ns) * 1e-6)
                if last_ts_ns is not None and frame.image_timestamp_ns > last_ts_ns:
                    gap_ms = (frame.image_timestamp_ns - last_ts_ns) * 1e-6
                    frame_gap_ms_list.append(gap_ms)
                    if n_frames > 35:
                        steady_gap_ms_list.append(gap_ms)
                last_ts_ns = frame.image_timestamp_ns
                last_sensor_fps = frame.sensor_fps
                last_skel_fps = frame.skeleton_fps
                infer_ms_list.append(frame.skeleton_infer_ms)

                if len(frame.bodies) > max_bodies:
                    max_bodies = len(frame.bodies)
                for b in frame.bodies:
                    assert b.joint_positions.shape == (expected_joints, 3)
                    assert b.joint_orientations.shape == (expected_joints, 4)
                    assert b.joint_color_uv.shape == (expected_joints, 2)
                    tracked = int((b.joint_tracking_states == pzs2.TrackingState.TRACKED).sum())
                    if tracked > max_tracked_joints:
                        max_tracked_joints = tracked
        host_mb, _ = sensor.get_memory_rss_mb()

    mean_infer = float(np.mean(infer_ms_list)) if infer_ms_list else 0.0
    p95_infer = float(np.percentile(infer_ms_list, 95)) if infer_ms_list else 0.0
    mean_gap = float(np.mean(frame_gap_ms_list)) if frame_gap_ms_list else 0.0
    max_gap = float(np.max(frame_gap_ms_list)) if frame_gap_ms_list else 0.0
    steady_max_gap = float(np.max(steady_gap_ms_list)) if steady_gap_ms_list else max_gap
    mean_depth_valid = (valid_depth_ratio_sum / n_frames * 100.0) if n_frames else 0.0

    print(
        f"      Captured {n_frames} frames (timeouts={n_timeouts}) | "
        f"Sensor FPS={last_sensor_fps:.1f} | Skeleton FPS={last_skel_fps:.1f}"
    )
    print(
        f"      Latency: mean={mean_infer:.2f} ms, p95={p95_infer:.2f} ms | "
        f"HW gap: mean={mean_gap:.2f} ms, max={max_gap:.2f} ms, steady_max={steady_max_gap:.2f} ms"
    )
    mean_imu_offset = float(np.mean(imu_minus_img_ms)) if imu_minus_img_ms else 0.0
    print(
        f"      Valid depth={mean_depth_valid:.1f}% | IMU valid={imu_ok_frames}/{n_frames} | "
        f"HW sync_trigger={sync_trigger_frames}/{n_frames} (mean imu-img={mean_imu_offset:+.2f} ms) | "
        f"Max bodies={max_bodies} (max tracked joints={max_tracked_joints}/{expected_joints}) | "
        f"RSS={host_mb:.1f} MB"
    )

    min_expected_frames = max(5, int(args.duration * args.fps * 0.5))
    if n_frames < min_expected_frames:
        print(f"FAIL: Expected >= {min_expected_frames} frames in {args.duration:.1f}s, got {n_frames}.")
        return 2
    if mean_depth_valid < 5.0:
        print(f"FAIL: Valid depth coverage unexpectedly low ({mean_depth_valid:.1f}%).")
        return 3

    print("RESULT: LIVE ZED 2i VERIFICATION PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
