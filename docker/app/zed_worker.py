"""Isolated spawn-mode worker subprocess for ZED capture and CUDA/TensorRT inference.

Running all libsl_zed / CUDA calls strictly inside this ephemeral child process guarantees
that when the service enters idle sleep, the worker exits and the OS kernel releases 100%
of container GPU VRAM (returning the GPU to idle P-state) and all ZED USB device handles.
"""

from __future__ import annotations

import multiprocessing as mp
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def _serialize_intrinsics(intr: Any) -> Dict[str, Any]:
    return {
        "fx": float(intr.fx),
        "fy": float(intr.fy),
        "cx": float(intr.cx),
        "cy": float(intr.cy),
        "width": int(intr.width),
        "height": int(intr.height),
    }


def _serialize_bodies(bodies: List[Any], np_mod: Any) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for b in bodies:
        out.append(
            {
                "tracking_id": int(b.tracking_id),
                "is_tracked": bool(getattr(b, "is_tracked", True)),
                "confidence": round(float(b.confidence), 2),
                "action_state": int(b.action_state),
                "root_pos": [round(float(x), 4) for x in b.root_position],
                "root_vel": [round(float(x), 4) for x in b.root_velocity],
                "global_root_orientation": [round(float(x), 5) for x in b.global_root_orientation],
                "bbox_2d": [round(float(x), 1) for x in b.bbox_2d],
                "joint_positions": np_mod.round(b.joint_positions, 4).tolist(),
                "joint_orientations": np_mod.round(b.joint_orientations, 5).tolist(),
                "joint_confidences": np_mod.round(b.joint_confidences, 1).tolist(),
                "joint_tracking_states": b.joint_tracking_states.astype(int).tolist(),
                "joint_color_uv": np_mod.round(b.joint_color_uv, 1).tolist(),
            }
        )
    return out


def _list_devices_child(conn: Any) -> None:
    try:
        import pyzedskel2 as pzs2

        devs = pzs2.list_devices()
        payload = {
            "sdk_version": pzs2.get_sdk_version(),
            "devices": [
                {
                    "id": d.device_id,
                    "serial": d.serial,
                    "model_name": d.model_name,
                    "camera_state": d.camera_state,
                    "path": d.path,
                }
                for d in devs
            ],
        }
        conn.send(("ok", payload))
    except Exception as exc:
        conn.send(("error", str(exc)))
    finally:
        try:
            conn.close()
        except Exception:
            pass


def list_devices_isolated(timeout_sec: float = 15.0) -> Dict[str, Any]:
    """Enumerate ZED devices in a short-lived child process so the main server never touches CUDA."""
    ctx = mp.get_context("spawn")
    parent_conn, child_conn = ctx.Pipe(duplex=False)
    proc = ctx.Process(target=_list_devices_child, args=(child_conn,), name="zed-list-devices", daemon=True)
    proc.start()
    child_conn.close()
    try:
        if not parent_conn.poll(timeout_sec):
            proc.terminate()
            raise TimeoutError("Timed out enumerating ZED devices")
        kind, data = parent_conn.recv()
        if kind != "ok":
            raise RuntimeError(str(data))
        return data
    finally:
        parent_conn.close()
        proc.join(timeout=5.0)
        if proc.is_alive():
            proc.kill()
            proc.join(timeout=2.0)


def camera_worker_main(
    profile_dict: Dict[str, Any],
    fusion_config_path: str,
    stop_event: Any,
    demand_flags: Any,
    ready_conn: Any,
    frame_conn: Any,
) -> None:
    """Child process entrypoint: owns the ZED SDK instance and CUDA context exclusively."""
    import numpy as np
    import pyzedskel2 as pzs2

    res_map = {
        "hd2k": pzs2.Resolution.HD2K,
        "hd1080": pzs2.Resolution.HD1080,
        "hd720": pzs2.Resolution.HD720,
        "vga": pzs2.Resolution.VGA,
    }
    depth_map = {
        "none": pzs2.DepthMode.NONE,
        "performance": pzs2.DepthMode.PERFORMANCE,
        "quality": pzs2.DepthMode.QUALITY,
        "ultra": pzs2.DepthMode.ULTRA,
        "neural_light": pzs2.DepthMode.NEURAL_LIGHT,
        "neural": pzs2.DepthMode.NEURAL,
        "neural_plus": pzs2.DepthMode.NEURAL_PLUS,
    }
    fmt_map = {
        "18": pzs2.BodyFormat.BODY_18,
        "34": pzs2.BodyFormat.BODY_34,
        "38": pzs2.BodyFormat.BODY_38,
    }
    model_map = {
        "fast": pzs2.BodyModel.FAST,
        "medium": pzs2.BodyModel.MEDIUM,
        "accurate": pzs2.BodyModel.ACCURATE,
    }

    sensor = None
    is_fusion = profile_dict["mode"] == "fusion"
    try:
        need_color = bool(profile_dict["need_color"])
        need_depth = bool(profile_dict["need_depth"])
        need_body = bool(profile_dict["need_body"])
        need_secondary = bool(profile_dict.get("need_secondary_views", False))

        flags = 0
        if need_color or (not need_depth and not need_body):
            flags |= int(pzs2.StreamFlags.COLOR)
        if need_depth:
            flags |= int(pzs2.StreamFlags.DEPTH)
        if need_body:
            flags |= int(pzs2.StreamFlags.BODY)
        if is_fusion and need_secondary and (need_color or need_depth):
            flags |= int(pzs2.StreamFlags.SECONDARY_VIEWS)

        res_enum = res_map.get(profile_dict["resolution"], pzs2.Resolution.HD720)
        dm_enum = depth_map.get(profile_dict["depth_mode"], pzs2.DepthMode.NONE)
        bf_enum = fmt_map.get(profile_dict["body_format"], pzs2.BodyFormat.BODY_38)
        bm_enum = model_map.get(profile_dict["body_model"], pzs2.BodyModel.ACCURATE)
        det_conf = float(profile_dict.get("detection_confidence_threshold", 60.0))
        depth_max_m = float(profile_dict.get("depth_max_m", 6.5))

        if is_fusion:
            cfg_path = fusion_config_path if Path(fusion_config_path).is_file() else None
            origin = (
                pzs2.FusionOriginMode.WORLD
                if profile_dict["origin_mode"] == "world"
                else pzs2.FusionOriginMode.PRIMARY_CAMERA
            )
            sensor = pzs2.Zed2iFusionSensor(
                config_path=cfg_path,
                primary_serial=profile_dict["serial"],
                origin_mode=origin,
                resolution=res_enum,
                fps=int(profile_dict["fps"]),
                depth_mode=dm_enum,
                body_format=bf_enum,
                body_model=bm_enum,
                stream_flags=flags,
                detection_confidence_threshold=det_conf,
                depth_max_m=depth_max_m,
            )
            sensor.start()
            w, h = sensor.resolution
            _, color_intr = sensor.get_intrinsics()
            stereo = sensor.get_stereo_calibration()
            cam_intrinsics: Dict[str, Dict[str, Any]] = {}
            for sn in sensor.camera_serials:
                try:
                    cam_intrinsics[str(sn)] = _serialize_intrinsics(sensor.get_camera_intrinsics(sn))
                except Exception:
                    pass
            meta: Dict[str, Any] = {
                "mode": "fusion",
                "serial": sensor.primary_serial,
                "camera_serials": list(sensor.camera_serials),
                "model_name": sensor.model_name,
                "pipeline_name": sensor.pipeline_name,
                "resolution": [w, h],
                "body_format": sensor.body_format.name,
                "joint_names": list(sensor.joint_names),
                "bone_connections": [list(pair) for pair in sensor.bone_connections],
                "color_intrinsics": _serialize_intrinsics(color_intr),
                "camera_intrinsics": cam_intrinsics,
                "baseline_m": stereo.baseline_m,
                "detection_confidence_threshold": det_conf,
                "depth_max_m": depth_max_m,
                "camera_poses": {k: v.tolist() for k, v in sensor.get_camera_poses().items()},
            }
        else:
            sensor = pzs2.Zed2iSensor(
                serial=profile_dict["serial"],
                resolution=res_enum,
                fps=int(profile_dict["fps"]),
                depth_mode=dm_enum,
                body_format=bf_enum,
                body_model=bm_enum,
                stream_flags=flags,
                rotate_180=bool(profile_dict["rotate_180"]),
                detection_confidence_threshold=det_conf,
                depth_max_m=depth_max_m,
            )
            sensor.start()
            w, h = sensor.resolution
            _, color_intr = sensor.get_intrinsics()
            stereo = sensor.get_stereo_calibration()
            intr_dict = _serialize_intrinsics(color_intr)
            meta = {
                "mode": "single",
                "serial": sensor.serial,
                "camera_serials": [sensor.serial],
                "model_name": sensor.model_name,
                "pipeline_name": sensor.pipeline_name,
                "resolution": [w, h],
                "body_format": sensor.body_format.name,
                "joint_names": list(sensor.joint_names),
                "bone_connections": [list(pair) for pair in sensor.bone_connections],
                "color_intrinsics": intr_dict,
                "camera_intrinsics": {str(sensor.serial): intr_dict},
                "baseline_m": stereo.baseline_m,
                "detection_confidence_threshold": det_conf,
                "depth_max_m": depth_max_m,
            }

        ready_conn.send(("ready", meta))
        ready_conn.close()
        ready_conn = None

        primary_serial = str(meta["serial"])
        last_tick_mono = 0.0
        cached_poses: Optional[Dict[str, List[List[float]]]] = None
        last_pose_refresh_seq = -1

        while not stop_event.is_set():
            try:
                frame = sensor.wait_frame(timeout_ms=250)
            except Exception as exc:
                try:
                    frame_conn.send(("capture_error", str(exc)))
                except (BrokenPipeError, EOFError, OSError):
                    break
                time.sleep(0.1)
                continue

            if frame is None:
                continue

            with frame:
                want_color = bool(demand_flags[0])
                want_depth = bool(demand_flags[1])
                want_body = bool(demand_flags[2])
                want_imu = bool(demand_flags[3])
                any_client = bool(demand_flags[4])
                want_secondary = bool(demand_flags[5]) if len(demand_flags) > 5 else False

                if not any_client:
                    now_m = time.monotonic()
                    if now_m - last_tick_mono >= 0.25:
                        last_tick_mono = now_m
                        try:
                            frame_conn.send(("tick", float(frame.sensor_fps)))
                        except (BrokenPipeError, EOFError, OSError):
                            break
                    continue

                fseq = int(frame.frame_seq)
                base_meta: Dict[str, Any] = {
                    "type": "frame",
                    "frame_seq": fseq,
                    "width": int(frame.width),
                    "height": int(frame.height),
                    "sensor_fps": round(float(frame.sensor_fps), 2),
                    "skeleton_fps": round(float(frame.skeleton_fps), 2),
                    "skeleton_infer_ms": round(float(frame.skeleton_infer_ms), 2),
                    "exposure_end_timestamp_ns": int(frame.get_exposure_end_timestamp_ns()),
                    "image_timestamp_ns": int(frame.image_timestamp_ns),
                    "skeleton_timestamp_ns": int(frame.skeleton_timestamp_ns),
                    "imu_timestamp_ns": int(frame.imu_timestamp_ns),
                    "host_receive_timestamp_ns": int(frame.host_receive_timestamp_ns),
                    "image_sync_trigger": bool(frame.image_sync_trigger),
                }
                if hasattr(frame, "mean_camera_fused"):
                    base_meta["mean_camera_fused"] = round(float(frame.mean_camera_fused), 2)
                    base_meta["mean_stdev_between_camera_ms"] = round(
                        float(frame.mean_stdev_between_camera_ms), 2
                    )

                bodies_data = _serialize_bodies(frame.bodies, np) if want_body else None
                imu_data = None
                if want_imu:
                    imu_data = {
                        "valid": bool(frame.imu_valid),
                        "linear_accel": [round(float(x), 4) for x in frame.imu_linear_accel],
                        "angular_vel": [round(float(x), 4) for x in frame.imu_angular_vel],
                        "orientation": [round(float(x), 5) for x in frame.imu_orientation],
                        "up_vector": [round(float(x), 4) for x in frame.up_vector],
                    }

                color_pkt = None
                if want_color and frame.color_bgrx is not None:
                    c_arr = frame.color_bgrx
                    color_pkt = (c_arr.shape, c_arr.tobytes())

                depth_pkt = None
                if want_depth and frame.depth_mm is not None:
                    d_arr = frame.depth_mm
                    depth_pkt = (d_arr.shape, d_arr.tobytes())

                views_pkt: Optional[List[Tuple[Dict[str, Any], Optional[Tuple[Tuple[int, ...], bytes]], Optional[Tuple[Tuple[int, ...], bytes]]]]] = None
                if want_secondary:
                    if is_fusion and (cached_poses is None or fseq <= 5 or (fseq - last_pose_refresh_seq) >= 30):
                        try:
                            cached_poses = {k: v.tolist() for k, v in sensor.get_camera_poses().items()}
                            last_pose_refresh_seq = fseq
                        except Exception:
                            pass
                    raw_views = getattr(frame, "camera_views", None)
                    if raw_views:
                        # Order with primary camera first so primary plane offsets always begin at 0
                        ordered_views = sorted(raw_views, key=lambda cv: (0 if cv.is_primary else 1, cv.serial))
                        views_pkt = []
                        for cv in ordered_views:
                            sn = str(cv.serial)
                            is_prim = bool(cv.is_primary)
                            if is_prim:
                                v_color_pkt = color_pkt
                                v_depth_pkt = depth_pkt
                            else:
                                v_color_pkt = None
                                if want_color and cv.color_bgrx is not None:
                                    vc = cv.color_bgrx
                                    v_color_pkt = (vc.shape, vc.tobytes())
                                v_depth_pkt = None
                                if want_depth and cv.depth_mm is not None:
                                    vd = cv.depth_mm
                                    v_depth_pkt = (vd.shape, vd.tobytes())
                            v_meta: Dict[str, Any] = {
                                "serial": sn,
                                "is_primary": is_prim,
                                "is_present": bool(cv.is_present),
                                "width": int(cv.width),
                                "height": int(cv.height),
                                "exposure_end_timestamp_ns": int(cv.exposure_end_timestamp_ns),
                                "image_timestamp_ns": int(cv.image_timestamp_ns),
                                "imu_timestamp_ns": int(cv.imu_timestamp_ns),
                                "image_sync_trigger": bool(cv.image_sync_trigger),
                                "delta_ts_ms": round(float(cv.delta_ts_ms), 3),
                                "received_fps": round(float(cv.received_fps), 2),
                                "synced_latency_ms": round(float(cv.synced_latency_ms), 2),
                            }
                            if cached_poses is not None and sn in cached_poses:
                                v_meta["pose_4x4"] = cached_poses[sn]
                            views_pkt.append((v_meta, v_color_pkt, v_depth_pkt))
                    else:
                        v_meta = {
                            "serial": primary_serial,
                            "is_primary": True,
                            "is_present": True,
                            "width": int(frame.width),
                            "height": int(frame.height),
                            "exposure_end_timestamp_ns": int(base_meta["exposure_end_timestamp_ns"]),
                            "image_timestamp_ns": int(base_meta["image_timestamp_ns"]),
                            "imu_timestamp_ns": int(base_meta["imu_timestamp_ns"]),
                            "image_sync_trigger": bool(base_meta["image_sync_trigger"]),
                            "delta_ts_ms": 0.0,
                        }
                        views_pkt = [(v_meta, color_pkt, depth_pkt)]

                try:
                    frame_conn.send(("frame", base_meta, bodies_data, imu_data, color_pkt, depth_pkt, views_pkt))
                except (BrokenPipeError, EOFError, OSError):
                    break

    except Exception as exc:
        traceback.print_exc()
        if ready_conn is not None:
            try:
                ready_conn.send(("error", str(exc)))
            except Exception:
                pass
        else:
            try:
                frame_conn.send(("capture_error", f"{type(exc).__name__}: {exc}"))
            except Exception:
                pass
    finally:
        if sensor is not None:
            try:
                sensor.close()
            except Exception:
                pass
        if ready_conn is not None:
            try:
                ready_conn.close()
            except Exception:
                pass
        try:
            frame_conn.close()
        except Exception:
            pass
