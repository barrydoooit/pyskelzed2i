"""Command-line quickstart entry point (`zedskel2-demo`)."""

from __future__ import annotations

import argparse

from .sensor import (
    BodyFormat,
    BodyModel,
    DepthMode,
    Resolution,
    StreamFlags,
    TrackingState,
    Zed2iSensor,
    get_sdk_version,
    list_devices,
)

_RES_MAP = {
    "hd2k": Resolution.HD2K,
    "hd1080": Resolution.HD1080,
    "hd720": Resolution.HD720,
    "vga": Resolution.VGA,
}
_DEPTH_MAP = {
    "none": DepthMode.NONE,
    "neural_light": DepthMode.NEURAL_LIGHT,
    "neural": DepthMode.NEURAL,
    "neural_plus": DepthMode.NEURAL_PLUS,
    "neural_max": DepthMode.NEURAL_MAX,
}
_FMT_MAP = {
    "18": BodyFormat.BODY_18,
    "34": BodyFormat.BODY_34,
    "38": BodyFormat.BODY_38,
}
_MODEL_MAP = {
    "fast": BodyModel.FAST,
    "medium": BodyModel.MEDIUM,
    "accurate": BodyModel.ACCURATE,
}


def run_demo() -> None:
    parser = argparse.ArgumentParser(
        description="Stream real-time RGB, Depth, and official Stereolabs 3D skeletons from ZED 2i"
    )
    parser.add_argument("--list", action="store_true", help="List connected ZED cameras and exit")
    parser.add_argument("--serial", type=str, default=None, help="Specific ZED camera serial number")
    parser.add_argument("--svo", type=str, default=None, help="Optional .svo/.svo2 file for offline replay")
    parser.add_argument("--resolution", choices=list(_RES_MAP), default="hd1080")
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--depth-mode", choices=list(_DEPTH_MAP), default="neural")
    parser.add_argument("--body-format", choices=list(_FMT_MAP), default="38")
    parser.add_argument("--body-model", choices=list(_MODEL_MAP), default="accurate")
    parser.add_argument("--rotate-180", action="store_true", help="Upside-down camera mounting")
    parser.add_argument("--all-streams", action="store_true", help="Enable Right RGB, Confidence, and BodyIndex masks")
    parser.add_argument("--frames", type=int, default=90, help="Number of frames to read (0 = until Ctrl+C)")
    args = parser.parse_args()

    if args.list:
        print(f"ZED SDK version: {get_sdk_version()}")
        devs = list_devices()
        if not devs:
            print("No ZED cameras detected.")
            return
        for d in devs:
            print(f"  id={d.device_id} model={d.model_name} serial={d.serial} state={d.camera_state} path={d.path}")
        return

    stream_flags = StreamFlags.ALL if args.all_streams else StreamFlags.DEFAULT
    body_fmt = _FMT_MAP[args.body_format]
    with Zed2iSensor(
        serial=args.serial,
        svo_path=args.svo,
        resolution=_RES_MAP[args.resolution],
        fps=args.fps,
        depth_mode=_DEPTH_MAP[args.depth_mode],
        body_format=body_fmt,
        body_model=_MODEL_MAP[args.body_model],
        stream_flags=stream_flags,
        rotate_180=args.rotate_180,
    ) as sensor:
        depth_intr, color_intr = sensor.get_intrinsics()
        w, h = sensor.resolution
        print(
            f"Connected: model={sensor.model_name} serial={sensor.serial} "
            f"res={w}x{h} pipeline={sensor.pipeline_name} "
            f"Intr=({color_intr.fx:.1f},{color_intr.fy:.1f})"
        )
        joint_names = sensor.joint_names
        count = 0
        try:
            while args.frames <= 0 or count < args.frames:
                frame = sensor.wait_frame(timeout_ms=1000)
                if frame is None:
                    continue
                with frame:
                    count += 1
                    if frame.bodies:
                        b0 = frame.bodies[0]
                        tracked = int((b0.joint_tracking_states == TrackingState.TRACKED).sum())
                        ref_idx = 0
                        ref_name = joint_names[ref_idx]
                        ref_xyz = b0.joint_positions[ref_idx]
                        ref_uv = b0.joint_color_uv[ref_idx]
                        print(
                            f"[#{frame.frame_seq:05d}] {frame.sensor_fps:4.1f} FPS | "
                            f"infer={frame.skeleton_infer_ms:5.2f} ms | "
                            f"Bodies={len(frame.bodies)} ({tracked}/{len(joint_names)} tracked) | "
                            f"{ref_name}=({ref_xyz[0]:+.2f},{ref_xyz[1]:+.2f},{ref_xyz[2]:.2f}m) -> "
                            f"RGB=({ref_uv[0]:.0f},{ref_uv[1]:.0f})"
                        )
                    elif count == 1 or count % 30 == 0:
                        host_mb, _ = sensor.get_memory_rss_mb()
                        rgb_shape = frame.color_bgrx.shape if frame.color_bgrx is not None else None
                        depth_shape = frame.depth_mm.shape if frame.depth_mm is not None else None
                        print(
                            f"[#{frame.frame_seq:05d}] {frame.sensor_fps:4.1f} FPS | "
                            f"infer={frame.skeleton_infer_ms:5.2f} ms | RAM={host_mb:.0f} MB | "
                            f"RGB={rgb_shape} Depth={depth_shape}"
                        )
        except KeyboardInterrupt:
            pass
