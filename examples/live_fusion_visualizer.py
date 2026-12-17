#!/usr/bin/env python3
"""
Multi-camera live 4-pane visualizer for `pyzedskel2.Zed2iFusionSensor`:
  - Top-Left:     Primary camera RGB + fused 3D skeleton projected onto primary 2D
  - Top-Right:    Secondary camera synchronized RGB (or primary Depth if single view)
  - Bottom-Left:  Fused 3D Skeleton Front View (X-Y meters)
  - Bottom-Right: Fused 3D Skeleton Top-Down View (X-Z meters + all camera frustum positions)
"""

from __future__ import annotations

import argparse

import cv2
import numpy as np

from pyzedskel2 import (
    BodyFormat,
    BodyModel,
    DepthMode,
    FusionOriginMode,
    Resolution,
    StreamFlags,
    TrackingState,
    Zed2iFusionSensor,
)

_RES_MAP = {
    "hd2k": Resolution.HD2K,
    "hd1080": Resolution.HD1080,
    "hd720": Resolution.HD720,
    "vga": Resolution.VGA,
}
_DEPTH_MAP = {
    "neural_light": DepthMode.NEURAL_LIGHT,
    "neural": DepthMode.NEURAL,
    "neural_plus": DepthMode.NEURAL_PLUS,
}
_FMT_MAP = {"18": BodyFormat.BODY_18, "34": BodyFormat.BODY_34, "38": BodyFormat.BODY_38}
_MODEL_MAP = {"fast": BodyModel.FAST, "medium": BodyModel.MEDIUM, "accurate": BodyModel.ACCURATE}
_ORIGIN_MAP = {"primary": FusionOriginMode.PRIMARY_CAMERA, "world": FusionOriginMode.WORLD}
_BODY_COLORS = ((0, 230, 255), (80, 255, 120), (255, 180, 50), (220, 120, 255))


def _draw_2d(img: np.ndarray, bodies, bones, sx: float, sy: float) -> None:
    h, w = img.shape[:2]
    for b_idx, body in enumerate(bodies):
        col = _BODY_COLORS[b_idx % len(_BODY_COLORS)]
        uv = body.joint_color_uv
        st = body.joint_tracking_states
        for a, b in bones:
            if st[a] == TrackingState.NOT_TRACKED or st[b] == TrackingState.NOT_TRACKED:
                continue
            ua, va = float(uv[a, 0]), float(uv[a, 1])
            ub, vb = float(uv[b, 0]), float(uv[b, 1])
            if ua < -1e5 or ub < -1e5:
                continue
            pa = (int(round(ua * sx)), int(round(va * sy)))
            pb = (int(round(ub * sx)), int(round(vb * sy)))
            if -w < pa[0] < 2 * w and -h < pa[1] < 2 * h:
                cv2.line(img, pa, pb, col, 2, cv2.LINE_AA)
        for j in range(len(uv)):
            if st[j] == TrackingState.NOT_TRACKED or float(uv[j, 0]) < -1e5:
                continue
            pt = (int(round(float(uv[j, 0]) * sx)), int(round(float(uv[j, 1]) * sy)))
            if 0 <= pt[0] < w and 0 <= pt[1] < h:
                cv2.circle(img, pt, 3, (0, 255, 80) if st[j] == TrackingState.TRACKED else (0, 165, 255), -1, cv2.LINE_AA)


def _render_front(w: int, h: int, bodies, bones) -> np.ndarray:
    pane = np.full((h, w, 3), (22, 24, 28), dtype=np.uint8)
    x_min, x_max, y_min, y_max = -2.5, 2.5, -1.2, 1.8

    def to_px(x: float, y: float) -> tuple[int, int]:
        return (
            int(round((x - x_min) / (x_max - x_min) * (w - 1))),
            int(round((1.0 - (y - y_min) / (y_max - y_min)) * (h - 1))),
        )

    for gx in np.arange(-2.5, 2.51, 0.5):
        cv2.line(pane, to_px(float(gx), y_min), to_px(float(gx), y_max), (52, 56, 64) if abs(gx) < 1e-3 else (36, 40, 46), 1)
    for gy in np.arange(-1.0, 1.81, 0.5):
        cv2.line(pane, to_px(x_min, float(gy)), to_px(x_max, float(gy)), (52, 56, 64) if abs(gy) < 1e-3 else (36, 40, 46), 1)

    for b_idx, body in enumerate(bodies):
        col = _BODY_COLORS[b_idx % len(_BODY_COLORS)]
        pos, st = body.joint_positions, body.joint_tracking_states
        for a, b in bones:
            if st[a] == TrackingState.NOT_TRACKED or st[b] == TrackingState.NOT_TRACKED:
                continue
            if np.isfinite(pos[a]).all() and np.isfinite(pos[b]).all():
                cv2.line(pane, to_px(float(pos[a, 0]), float(pos[a, 1])), to_px(float(pos[b, 0]), float(pos[b, 1])), col, 2, cv2.LINE_AA)
        for j in range(len(pos)):
            if st[j] != TrackingState.NOT_TRACKED and np.isfinite(pos[j]).all():
                pt = to_px(float(pos[j, 0]), float(pos[j, 1]))
                if 0 <= pt[0] < w and 0 <= pt[1] < h:
                    cv2.circle(pane, pt, 4, (0, 255, 80) if st[j] == TrackingState.TRACKED else (0, 165, 255), -1, cv2.LINE_AA)

    cv2.putText(pane, "Fused 3D Front View (X-Y m)", (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (215, 225, 235), 1, cv2.LINE_AA)
    return pane


def _render_top(w: int, h: int, bodies, bones, cam_poses: dict[str, np.ndarray], primary_serial: str) -> np.ndarray:
    pane = np.full((h, w, 3), (22, 24, 28), dtype=np.uint8)
    x_min, x_max, z_min, z_max = -3.0, 3.0, -1.0, 5.0

    def to_px(x: float, z: float) -> tuple[int, int]:
        return (
            int(round((x - x_min) / (x_max - x_min) * (w - 1))),
            int(round((1.0 - (z - z_min) / (z_max - z_min)) * (h - 1))),
        )

    for gx in np.arange(-3.0, 3.01, 1.0):
        cv2.line(pane, to_px(float(gx), z_min), to_px(float(gx), z_max), (52, 56, 64) if abs(gx) < 1e-3 else (36, 40, 46), 1)
    for gz in np.arange(-1.0, 5.01, 1.0):
        cv2.line(pane, to_px(x_min, float(gz)), to_px(x_max, float(gz)), (52, 56, 64) if abs(gz) < 1e-3 else (36, 40, 46), 1)

    for sn, pose in cam_poses.items():
        tx, tz = float(pose[0, 3]), float(pose[2, 3])
        fwd_x, fwd_z = float(pose[0, 2]), float(pose[2, 2])
        p0 = to_px(tx, tz)
        p1 = to_px(tx + fwd_x * 0.6, tz + fwd_z * 0.6)
        col = (0, 220, 255) if sn == primary_serial else (255, 160, 80)
        cv2.arrowedLine(pane, p0, p1, col, 2, cv2.LINE_AA, tipLength=0.25)
        cv2.circle(pane, p0, 5, col, -1, cv2.LINE_AA)
        cv2.putText(pane, f"{'P:' if sn == primary_serial else ''}{sn[-4:]}", (p0[0] + 6, p0[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1, cv2.LINE_AA)

    for b_idx, body in enumerate(bodies):
        col = _BODY_COLORS[b_idx % len(_BODY_COLORS)]
        pos, st = body.joint_positions, body.joint_tracking_states
        for a, b in bones:
            if st[a] == TrackingState.NOT_TRACKED or st[b] == TrackingState.NOT_TRACKED:
                continue
            if np.isfinite(pos[a]).all() and np.isfinite(pos[b]).all():
                cv2.line(pane, to_px(float(pos[a, 0]), float(pos[a, 2])), to_px(float(pos[b, 0]), float(pos[b, 2])), col, 2, cv2.LINE_AA)
        for j in range(len(pos)):
            if st[j] != TrackingState.NOT_TRACKED and np.isfinite(pos[j]).all():
                pt = to_px(float(pos[j, 0]), float(pos[j, 2]))
                if 0 <= pt[0] < w and 0 <= pt[1] < h:
                    cv2.circle(pane, pt, 3, (0, 255, 80) if st[j] == TrackingState.TRACKED else (0, 165, 255), -1, cv2.LINE_AA)

    cv2.putText(pane, "Fused 3D Top-Down View (X-Z m)", (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (215, 225, 235), 1, cv2.LINE_AA)
    return pane


def main() -> None:
    parser = argparse.ArgumentParser(description="Live multi-camera ZED 2i Fusion 4-pane visualizer")
    parser.add_argument("--config", type=str, default=None, help="Official ZED360 calibration JSON path")
    parser.add_argument("--primary", type=str, default=None, help="Primary camera serial number")
    parser.add_argument("--origin", choices=list(_ORIGIN_MAP), default="primary")
    parser.add_argument("--resolution", choices=list(_RES_MAP), default="hd720")
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--depth-mode", choices=list(_DEPTH_MAP), default="neural")
    parser.add_argument("--body-format", choices=list(_FMT_MAP), default="38")
    parser.add_argument("--body-model", choices=list(_MODEL_MAP), default="accurate")
    args = parser.parse_args()

    pane_w, pane_h = 720, 405
    with Zed2iFusionSensor(
        config_path=args.config,
        primary_serial=args.primary,
        origin_mode=_ORIGIN_MAP[args.origin],
        resolution=_RES_MAP[args.resolution],
        fps=args.fps,
        depth_mode=_DEPTH_MAP[args.depth_mode],
        body_format=_FMT_MAP[args.body_format],
        body_model=_MODEL_MAP[args.body_model],
        stream_flags=StreamFlags.DEFAULT | StreamFlags.SECONDARY_VIEWS,
    ) as sensor:
        src_w, src_h = sensor.resolution
        sx, sy = pane_w / float(max(1, src_w)), pane_h / float(max(1, src_h))
        bones = sensor.bone_connections
        win = f"pyzedskel2 Fusion ({sensor.camera_count}x) - Primary {sensor.primary_serial}"
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win, pane_w * 2, pane_h * 2)
        print(f"Fusion visualizer running: cameras={sensor.camera_serials}, primary={sensor.primary_serial}")

        while True:
            frame = sensor.wait_frame(timeout_ms=1000)
            if frame is None:
                continue
            with frame:
                prim_bgr = (
                    cv2.resize(frame.color_bgrx[:, :, :3], (pane_w, pane_h), interpolation=cv2.INTER_AREA)
                    if frame.color_bgrx is not None
                    else np.zeros((pane_h, pane_w, 3), dtype=np.uint8)
                )
                sec_bgr = None
                sec_sn = ""
                for cv_cam in frame.camera_views:
                    if not cv_cam.is_primary and cv_cam.color_bgrx is not None:
                        sec_bgr = cv2.resize(cv_cam.color_bgrx[:, :, :3], (pane_w, pane_h), interpolation=cv2.INTER_AREA)
                        sec_sn = cv_cam.serial
                        break
                if sec_bgr is None and frame.depth_mm is not None:
                    d_small = cv2.resize(frame.depth_mm, (pane_w, pane_h), interpolation=cv2.INTER_NEAREST)
                    d_u8 = np.clip((d_small.astype(np.float32) / 6000.0) * 255.0, 0, 255).astype(np.uint8)
                    sec_bgr = cv2.applyColorMap(255 - d_u8, cv2.COLORMAP_TURBO)
                    sec_bgr[d_small == 0] = (18, 18, 18)
                elif sec_bgr is None:
                    sec_bgr = np.zeros((pane_h, pane_w, 3), dtype=np.uint8)

                bodies = frame.bodies
                fps_val = frame.sensor_fps
                fused_n = frame.mean_camera_fused
                stdev_ms = frame.mean_stdev_between_camera_ms

            _draw_2d(prim_bgr, bodies, bones, sx, sy)
            cv2.putText(
                prim_bgr,
                f"Primary {sensor.primary_serial} | {fps_val:4.1f} FPS | fused={fused_n:.1f} cam | stdev={stdev_ms:.1f}ms | bodies={len(bodies)}",
                (10, 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                sec_bgr,
                f"Secondary {sec_sn or 'Depth'} | [R] Reset  [S] Snap  [Q/ESC] Quit",
                (10, 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

            cam_poses = sensor.get_camera_poses()
            front_3d = _render_front(pane_w, pane_h, bodies, bones)
            top_3d = _render_top(pane_w, pane_h, bodies, bones, cam_poses, sensor.primary_serial)
            canvas = np.vstack([np.hstack([prim_bgr, sec_bgr]), np.hstack([front_3d, top_3d])])
            cv2.imshow(win, canvas)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27) or cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key in (ord("r"), ord("R")):
                sensor.reset_skeleton()
            elif key in (ord("s"), ord("S")):
                cv2.imwrite("zed2i_fusion_snapshot.png", canvas)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
