#!/usr/bin/env python3
"""Zero-copy Python quickstart example for `pyzedskel2` on ZED 2i."""

from __future__ import annotations

from pyzedskel2 import (
    Body38Joint,
    BodyFormat,
    BodyModel,
    DepthMode,
    Resolution,
    StreamFlags,
    TrackingState,
    Zed2iSensor,
)


def main() -> None:
    with Zed2iSensor(
        resolution=Resolution.HD1080,
        fps=30,
        depth_mode=DepthMode.NEURAL,
        body_format=BodyFormat.BODY_38,
        body_model=BodyModel.ACCURATE,
        stream_flags=StreamFlags.DEFAULT,
    ) as sensor:
        w, h = sensor.resolution
        print(
            f"Connected to {sensor.model_name} (serial={sensor.serial}, "
            f"res={w}x{h}, pipeline={sensor.pipeline_name})"
        )
        for i in range(90):
            frame = sensor.wait_frame(timeout_ms=1000)
            if frame is None:
                continue
            with frame:
                if frame.bodies:
                    b0 = frame.bodies[0]
                    pelvis = b0.joint_positions[Body38Joint.PELVIS]
                    nose = b0.joint_positions[Body38Joint.NOSE]
                    nose_uv = b0.joint_color_uv[Body38Joint.NOSE]
                    tracked = int((b0.joint_tracking_states == TrackingState.TRACKED).sum())
                    print(
                        f"[#{frame.frame_seq:05d}] {frame.sensor_fps:4.1f} FPS | "
                        f"infer={frame.skeleton_infer_ms:5.2f} ms | "
                        f"Bodies={len(frame.bodies)} ({tracked}/38 tracked) | "
                        f"Pelvis=({pelvis[0]:+.2f},{pelvis[1]:+.2f},{pelvis[2]:.2f}m) | "
                        f"Nose=({nose[0]:+.2f},{nose[1]:+.2f},{nose[2]:.2f}m) -> RGB=({nose_uv[0]:.0f},{nose_uv[1]:.0f})"
                    )
                elif i % 30 == 0:
                    print(
                        f"[#{frame.frame_seq:05d}] {frame.sensor_fps:4.1f} FPS | "
                        f"infer={frame.skeleton_infer_ms:5.2f} ms | "
                        f"RGB={frame.color_bgrx.shape} Depth={frame.depth_mm.shape}"
                    )


if __name__ == "__main__":
    main()
