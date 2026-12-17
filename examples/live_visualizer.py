#!/usr/bin/env python3
"""
Cross-platform 4-pane real-time visualizer for `pyzedskel2`:
  - Top-Left:     Rectified RGB + official 2D Skeleton overlay + BBox / Tracking ID
  - Top-Right:    Colorized Depth (0..6 m) + 2D Skeleton overlay
  - Bottom-Left:  Real-time 3D Skeleton Front View (Camera Space X-Y in meters)
  - Bottom-Right: Real-time 3D Skeleton Top-Down View (Camera Space X-Z in meters + FOV cone)

Hotkeys:
  [R]     Reset official body tracker & floor plane
  [S]     Save PNG snapshot (`zed2i_snapshot.png`)
  [Q/ESC] Quit cleanly
"""

from __future__ import annotations

import argparse
import math

import cv2
import numpy as np

from pyzedskel2 import (
    BodyFormat,
    BodyModel,
    DepthMode,
    Resolution,
    StreamFlags,
    TrackingState,
    Zed2iSensor,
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
    "neural_max": DepthMode.NEURAL_MAX,
}
_FMT_MAP = {"18": BodyFormat.BODY_18, "34": BodyFormat.BODY_34, "38": BodyFormat.BODY_38}
_MODEL_MAP = {"fast": BodyModel.FAST, "medium": BodyModel.MEDIUM, "accurate": BodyModel.ACCURATE}

_BODY_COLORS = (
    (0, 230, 255),
    (80, 255, 120),
    (255, 180, 50),
    (220, 120, 255),
    (90, 180, 255),
    (180, 255, 90),
)


def _draw_2d_skeletons(img: np.ndarray, bodies, bones, scale_x: float, scale_y: float) -> None:
    h, w = img.shape[:2]
    for b_idx, body in enumerate(bodies):
        edge_col = _BODY_COLORS[b_idx % len(_BODY_COLORS)]
        uv = body.joint_color_uv
        st = body.joint_tracking_states
        # Bounding box & ID badge
        x0, y0, x1, y1 = body.bbox_2d
        if x1 > x0 and y1 > y0:
            p0 = (max(0, int(round(x0 * scale_x))), max(0, int(round(y0 * scale_y))))
            p1 = (min(w - 1, int(round(x1 * scale_x))), min(h - 1, int(round(y1 * scale_y))))
            cv2.rectangle(img, p0, p1, edge_col, 1, cv2.LINE_AA)
            z_m = float(body.root_position[2])
            label = f"ID {body.tracking_id} | {z_m:.2f}m | {body.confidence:.0f}%"
            cv2.putText(
                img,
                label,
                (p0[0], max(18, p0[1] - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                edge_col,
                1,
                cv2.LINE_AA,
            )

        for a, b in bones:
            if st[a] == TrackingState.NOT_TRACKED or st[b] == TrackingState.NOT_TRACKED:
                continue
            ua, va = float(uv[a, 0]), float(uv[a, 1])
            ub, vb = float(uv[b, 0]), float(uv[b, 1])
            if ua < -1e5 or ub < -1e5:
                continue
            pa = (int(round(ua * scale_x)), int(round(va * scale_y)))
            pb = (int(round(ub * scale_x)), int(round(vb * scale_y)))
            if -w < pa[0] < 2 * w and -h < pa[1] < 2 * h and -w < pb[0] < 2 * w and -h < pb[1] < 2 * h:
                cv2.line(img, pa, pb, edge_col, 2, cv2.LINE_AA)

        for idx in range(len(uv)):
            if st[idx] == TrackingState.NOT_TRACKED:
                continue
            u, v = float(uv[idx, 0]), float(uv[idx, 1])
            if u < -1e5:
                continue
            pt = (int(round(u * scale_x)), int(round(v * scale_y)))
            if 0 <= pt[0] < w and 0 <= pt[1] < h:
                dot_col = (0, 255, 80) if st[idx] == TrackingState.TRACKED else (0, 165, 255)
                cv2.circle(img, pt, 3, dot_col, -1, cv2.LINE_AA)


def _render_3d_front_view(w: int, h: int, bodies, bones) -> np.ndarray:
    """Orthographic 3D front view: X in [-2.0, +2.0] m, Y in [-1.2, +1.4] m."""
    pane = np.full((h, w, 3), (22, 24, 28), dtype=np.uint8)
    x_min, x_max = -2.0, 2.0
    y_min, y_max = -1.2, 1.4

    def to_px(x_m: float, y_m: float) -> tuple[int, int]:
        px = int(round((x_m - x_min) / (x_max - x_min) * (w - 1)))
        py = int(round((1.0 - (y_m - y_min) / (y_max - y_min)) * (h - 1)))
        return px, py

    # Grid lines every 0.5 m
    for gx in np.arange(-2.0, 2.01, 0.5):
        p0, p1 = to_px(float(gx), y_min), to_px(float(gx), y_max)
        col = (60, 65, 72) if abs(gx) < 1e-3 else (38, 42, 48)
        cv2.line(pane, p0, p1, col, 1)
    for gy in np.arange(-1.0, 1.5, 0.5):
        p0, p1 = to_px(x_min, float(gy)), to_px(x_max, float(gy))
        col = (60, 65, 72) if abs(gy) < 1e-3 else (38, 42, 48)
        cv2.line(pane, p0, p1, col, 1)

    for b_idx, body in enumerate(bodies):
        edge_col = _BODY_COLORS[b_idx % len(_BODY_COLORS)]
        pos = body.joint_positions
        st = body.joint_tracking_states
        for a, b in bones:
            if st[a] == TrackingState.NOT_TRACKED or st[b] == TrackingState.NOT_TRACKED:
                continue
            if not (np.isfinite(pos[a]).all() and np.isfinite(pos[b]).all()):
                continue
            cv2.line(
                pane,
                to_px(float(pos[a, 0]), float(pos[a, 1])),
                to_px(float(pos[b, 0]), float(pos[b, 1])),
                edge_col,
                2,
                cv2.LINE_AA,
            )
        for idx in range(len(pos)):
            if st[idx] == TrackingState.NOT_TRACKED or not np.isfinite(pos[idx]).all():
                continue
            pt = to_px(float(pos[idx, 0]), float(pos[idx, 1]))
            if 0 <= pt[0] < w and 0 <= pt[1] < h:
                dot_col = (0, 255, 80) if st[idx] == TrackingState.TRACKED else (0, 165, 255)
                cv2.circle(pane, pt, 4, dot_col, -1, cv2.LINE_AA)

    cv2.putText(
        pane,
        "3D Skeleton Front View (X-Y meters, +Y up)",
        (12, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (210, 220, 230),
        1,
        cv2.LINE_AA,
    )
    return pane


def _render_3d_top_view(w: int, h: int, bodies, bones, h_fov_deg: float) -> np.ndarray:
    """Bird's-eye 3D top-down view: X in [-2.5, +2.5] m, Z in [0.0, 5.0] m."""
    pane = np.full((h, w, 3), (22, 24, 28), dtype=np.uint8)
    x_min, x_max = -2.5, 2.5
    z_min, z_max = 0.0, 5.0

    def to_px(x_m: float, z_m: float) -> tuple[int, int]:
        px = int(round((x_m - x_min) / (x_max - x_min) * (w - 1)))
        py = int(round((1.0 - (z_m - z_min) / (z_max - z_min)) * (h - 24))) + 12
        return px, py

    # Range rings every 1.0 m and camera FOV cone
    cam_pt = to_px(0.0, 0.0)
    for r_m in (1.0, 2.0, 3.0, 4.0, 5.0):
        rx = int(round(r_m / (x_max - x_min) * (w - 1)))
        rz = int(round(r_m / (z_max - z_min) * (h - 24)))
        cv2.ellipse(pane, cam_pt, (rx, rz), 0, 180, 360, (42, 46, 54), 1, cv2.LINE_AA)
        lp = to_px(0.05, r_m)
        cv2.putText(pane, f"{r_m:.0f}m", lp, cv2.FONT_HERSHEY_SIMPLEX, 0.42, (110, 120, 130), 1, cv2.LINE_AA)

    half_fov = math.radians(max(40.0, min(140.0, h_fov_deg)) * 0.5)
    fov_x = z_max * math.tan(half_fov)
    cv2.line(pane, cam_pt, to_px(-fov_x, z_max), (55, 75, 95), 1, cv2.LINE_AA)
    cv2.line(pane, cam_pt, to_px(fov_x, z_max), (55, 75, 95), 1, cv2.LINE_AA)
    cv2.circle(pane, cam_pt, 5, (0, 200, 255), -1, cv2.LINE_AA)

    for b_idx, body in enumerate(bodies):
        edge_col = _BODY_COLORS[b_idx % len(_BODY_COLORS)]
        pos = body.joint_positions
        st = body.joint_tracking_states
        for a, b in bones:
            if st[a] == TrackingState.NOT_TRACKED or st[b] == TrackingState.NOT_TRACKED:
                continue
            if not (np.isfinite(pos[a]).all() and np.isfinite(pos[b]).all()):
                continue
            cv2.line(
                pane,
                to_px(float(pos[a, 0]), float(pos[a, 2])),
                to_px(float(pos[b, 0]), float(pos[b, 2])),
                edge_col,
                2,
                cv2.LINE_AA,
            )
        for idx in range(len(pos)):
            if st[idx] == TrackingState.NOT_TRACKED or not np.isfinite(pos[idx]).all():
                continue
            pt = to_px(float(pos[idx, 0]), float(pos[idx, 2]))
            if 0 <= pt[0] < w and 0 <= pt[1] < h:
                dot_col = (0, 255, 80) if st[idx] == TrackingState.TRACKED else (0, 165, 255)
                cv2.circle(pane, pt, 3, dot_col, -1, cv2.LINE_AA)

    cv2.putText(
        pane,
        "3D Skeleton Top-Down View (X-Z meters, +Z forward)",
        (12, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (210, 220, 230),
        1,
        cv2.LINE_AA,
    )
    return pane


def main() -> None:
    parser = argparse.ArgumentParser(description="Live 4-pane ZED 2i RGB + Depth + 3D Skeleton visualizer")
    parser.add_argument("--serial", type=str, default=None)
    parser.add_argument("--svo", type=str, default=None)
    parser.add_argument("--resolution", choices=list(_RES_MAP), default="hd1080")
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--depth-mode", choices=list(_DEPTH_MAP), default="neural")
    parser.add_argument("--body-format", choices=list(_FMT_MAP), default="38")
    parser.add_argument("--body-model", choices=list(_MODEL_MAP), default="accurate")
    parser.add_argument("--rotate-180", action="store_true")
    parser.add_argument("--pane-width", type=int, default=720)
    parser.add_argument("--pane-height", type=int, default=405)
    args = parser.parse_args()

    pane_w = max(320, int(args.pane_width))
    pane_h = max(200, int(args.pane_height))

    with Zed2iSensor(
        serial=args.serial,
        svo_path=args.svo,
        resolution=_RES_MAP[args.resolution],
        fps=args.fps,
        depth_mode=_DEPTH_MAP[args.depth_mode],
        body_format=_FMT_MAP[args.body_format],
        body_model=_MODEL_MAP[args.body_model],
        stream_flags=StreamFlags.DEFAULT,
        rotate_180=args.rotate_180,
    ) as sensor:
        src_w, src_h = sensor.resolution
        _depth_intr, color_intr = sensor.get_intrinsics()
        bones = sensor.bone_connections
        sx = pane_w / float(src_w)
        sy = pane_h / float(src_h)
        win_name = f"pyzedskel2 Live Demo - {sensor.model_name} (SN {sensor.serial})"
        cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win_name, pane_w * 2, pane_h * 2)
        print(f"Visualizer running: {win_name} ({src_w}x{src_h}, {sensor.pipeline_name})")
        print("Hotkeys: [R] Reset skeleton  |  [S] Save snapshot  |  [Q / ESC] Quit")

        while True:
            frame = sensor.wait_frame(timeout_ms=1000)
            if frame is None:
                continue
            with frame:
                bgr_small = cv2.resize(frame.color_bgrx[:, :, :3], (pane_w, pane_h), interpolation=cv2.INTER_AREA)
                depth_small = cv2.resize(frame.depth_mm, (pane_w, pane_h), interpolation=cv2.INTER_NEAREST)
                bodies = frame.bodies
                fps_val = frame.sensor_fps
                infer_ms = frame.skeleton_infer_ms
                seq = frame.frame_seq

            # Colorize depth (0..6000 mm)
            depth_u8 = np.clip((depth_small.astype(np.float32) / 6000.0) * 255.0, 0, 255).astype(np.uint8)
            depth_vis = cv2.applyColorMap(255 - depth_u8, cv2.COLORMAP_TURBO)
            depth_vis[depth_small == 0] = (18, 18, 18)

            _draw_2d_skeletons(bgr_small, bodies, bones, sx, sy)
            _draw_2d_skeletons(depth_vis, bodies, bones, sx, sy)

            cv2.putText(
                bgr_small,
                f"RGB {src_w}x{src_h} | {fps_val:4.1f} FPS | infer={infer_ms:4.1f} ms | bodies={len(bodies)}",
                (12, 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                depth_vis,
                f"Depth (0-6m) | #{seq} | [R] Reset  [S] Snap  [Q/ESC] Quit",
                (12, 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

            front_3d = _render_3d_front_view(pane_w, pane_h, bodies, bones)
            top_3d = _render_3d_top_view(pane_w, pane_h, bodies, bones, color_intr.h_fov)

            canvas = np.vstack([
                np.hstack([bgr_small, depth_vis]),
                np.hstack([front_3d, top_3d]),
            ])
            cv2.imshow(win_name, canvas)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            if cv2.getWindowProperty(win_name, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key in (ord("r"), ord("R")):
                sensor.reset_skeleton()
                print("Skeleton tracker reset.")
            elif key in (ord("s"), ord("S")):
                cv2.imwrite("zed2i_snapshot.png", canvas)
                print("Saved zed2i_snapshot.png")

        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
