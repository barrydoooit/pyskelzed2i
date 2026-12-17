# Data Structures & Coordinate Systems Reference (EN)

[English](data_structures.en.md) | [繁體中文](data_structures.zh-TW.md) | [简体中文](data_structures.zh-CN.md)

This document describes the coordinate conventions, C/C++ structs (`include/zedskel2_sdk.h`), and zero-copy Python classes (`zedskel2_sdk` / `pyzedskel2`).

---

## 1. Coordinate Systems & Units

### 1.1 3D Camera Space (`pos` / `joint_positions`)
All 3D joint positions and deprojected points are expressed in **meters (`float32`)** with origin `(0, 0, 0)` at the rectified Left Camera optical center, always referenced in `sl::REFERENCE_FRAME::CAMERA`.

The default coordinate system (`CoordinateSystem.LEFT_HANDED_Y_UP`) matches `pykinectskel2` CameraSpace axis-for-axis:
- **`+X` (meters)**: Horizontal axis pointing right (`u` increases -> `+X` when `mirror_skeleton=False`).
- **`+Y` (meters)**: Vertical axis pointing **up** (`v` increases -> `-Y`).
- **`+Z` (meters)**: Optical depth axis pointing **forward** out of the lens (`> 0` in front of the camera).
- **Upside-down mount (`rotate_180=True`)**: Passes `sl::FLIP_MODE::ON` directly to the official ZED SDK so RGB, Depth, intrinsics, IMU, and 3D skeletons are all flipped 180 degrees natively.

### 1.2 Joint Orientations (`quat` / `joint_orientations`)
- Local bone orientation quaternion **`(x, y, z, w)`** (`float32`) from official Stereolabs `local_orientation_per_joint` when `enable_body_fitting=True` with `BODY_34` or `BODY_38`. Unavailable joints return `(0, 0, 0, 0)`.
- `BodyData.global_root_orientation` provides the `(4,)` global root orientation quaternion `(x, y, z, w)`.

### 1.3 2D Image Spaces
On ZED stereo cameras, rectified Left RGB and Depth share the **exact same pixel grid** (`W x H`):
- `HD2K`: `2208 x 1242` (up to 15 FPS)
- `HD1080` (default): `1920 x 1080` (up to 30 FPS)
- `HD720`: `1280 x 720` (up to 60 FPS)
- `VGA`: `672 x 376` (up to 100 FPS)

Unprojected or invalid joints (`tracking_state == 0`) have UV coordinates set to `(-1e6, -1e6)`.

---

## 2. Enumerations & Bitmasks

### 2.1 `Zs2StreamFlags` / `StreamFlags`
| Hex | C Flag | Python Flag | Enabled Output Buffer |
| :---: | :--- | :--- | :--- |
| `0x01` | `ZS2_STREAM_DEPTH` | `StreamFlags.DEPTH` | `depth_mm` (`H x W uint16` mm) + `depth_m` (`H x W float32` m) |
| `0x02` | `ZS2_STREAM_COLOR` | `StreamFlags.COLOR` | `color_bgrx` (`H x W x 4 uint8` BGRA/BGRX) |
| `0x04` | `ZS2_STREAM_COLOR_RIGHT` | `StreamFlags.COLOR_RIGHT` | `color_right_bgrx` (`H x W x 4 uint8` BGRA/BGRX) |
| `0x08` | `ZS2_STREAM_BODY` | `StreamFlags.BODY` | `bodies` (official 3D skeletons) |
| `0x10` | `ZS2_STREAM_BODY_INDEX` | `StreamFlags.BODY_INDEX` | `body_index` (`H x W uint8` player mask, `0..15` or `255`) |
| `0x20` | `ZS2_STREAM_CONFIDENCE` | `StreamFlags.CONFIDENCE` | `confidence` (`H x W float32` depth confidence `0..100`) |
| `0x0B` | `ZS2_STREAM_DEFAULT` | `StreamFlags.DEFAULT` | `DEPTH \| COLOR \| BODY` |
| `0x3F` | `ZS2_STREAM_ALL` | `StreamFlags.ALL` | All six single-camera streams enabled |
| `0x40` | `ZS2_STREAM_SECONDARY_VIEWS` | `StreamFlags.SECONDARY_VIEWS` | Fusion mode: also retrieve synchronized RGB/Depth for non-primary cameras in `frame.camera_views` |

### 2.2 `Zs2TrackingState` / `TrackingState`
| Value | Meaning | Mapping from ZED `keypoint_confidence` |
| :---: | :--- | :--- |
| `0` | `NOT_TRACKED` | Non-finite 3D position or confidence `<= 0` |
| `1` | `INFERRED` | Finite 3D position with `0 < confidence < 50` |
| `2` | `TRACKED` | Finite 3D position with `confidence >= 50` |

---

## 3. Core Frame Container (`Zs2FrameView` / `FrameGuard`)

Image arrays are **zero-copy read-only views** into a 4-slot pinned C++ ring pool and remain valid until exiting `with frame:` / calling `frame.release()`.

| Field | C Type | Python Type / Shape | Description |
| :--- | :--- | :--- | :--- |
| `frame_seq` | `uint64_t` | `int` | Monotonic frame sequence number (`>= 1`) |
| `timestamp_sec` | `double` | `float` | Host monotonic clock timestamp at frame acquire (s) |
| `image_timestamp_ns` | `uint64_t` | `int` | Raw official `zed.getTimestamp(TIME_REFERENCE::IMAGE)` (ns, Unix epoch by default; also `.image_timestamp_sec`) |
| `skeleton_timestamp_ns` | `uint64_t` | `int` | Raw official `sl::Bodies::timestamp` attached to the retrieved 3D skeletons (ns, `0` if body tracking disabled; also `.skeleton_timestamp_sec`) |
| `imu_timestamp_ns` | `uint64_t` | `int` | Raw official `sensors_data.imu.timestamp` queried at `TIME_REFERENCE::IMAGE` (ns, `0` if unavailable; also `.imu_timestamp_sec`) |
| `exposure_end_timestamp_ns` | `uint64_t` | `int` | Per-frame center-row exposure-end host timestamp: `(imu_timestamp_ns + image_timestamp_ns) // 2` when `image_sync_trigger` is `True`, else `image_timestamp_ns` (also `.exposure_end_timestamp_sec`, `.get_exposure_end_timestamp_ns()`, C API `zs2_get_exposure_end_timestamp_ns()`) |
| `image_sync_trigger` | `uint32_t` | `bool` | Raw official `sensors_data.image_sync_trigger` (`True` = `imu_timestamp_ns` was stamped by ZED 2i's hardware CMOS VSYNC trigger for this frame) |
| `host_receive_timestamp_ns` | `uint64_t` | `int` | Raw host Unix epoch clock sampled immediately after `grab()` returns (ns; also `.host_receive_timestamp_sec`) |
| `sensor_fps` / `skeleton_fps` | `float` | `float` | Rolling 30-frame capture and skeleton update rates (Hz) |
| `skeleton_infer_ms` | `float` | `float` | Per-frame `grab()` + `retrieveBodies()` latency (ms) |
| `color_bgrx` / `registered_bgrx` | `const uint8_t*` | `(H, W, 4)` `uint8` | Rectified Left RGB (`B, G, R, A/X`) |
| `color_right_bgrx` | `const uint8_t*` | `(H, W, 4)` `uint8` | Rectified Right RGB (when `COLOR_RIGHT` enabled) |
| `depth_mm` | `const uint16_t*` | `(H, W)` `uint16` | Metric depth in millimeters (`0` = invalid) |
| `depth_m` | `const float*` | `(H, W)` `float32` | Native metric depth in meters (`NaN`/non-positive = invalid) |
| `confidence` | `const float*` | `(H, W)` `float32` | Depth confidence `[0..100]` |
| `body_index` | `const uint8_t*` | `(H, W)` `uint8` | Per-pixel body slot (`0..15`, `255` = background) |
| `floor_clip_plane` | `float[4]` | `(4,)` `float32` | Floor plane `(a, b, c, d)` from `findFloorPlane()` |
| `up_vector` | `float[4]` | `(4,)` `float32` | Unit up vector derived from ZED 2i accelerometer |
| `imu_linear_accel` / `imu_angular_vel` / `imu_orientation` | `float[3]` / `[3]` / `[4]` | `(3,)` / `(3,)` / `(4,)` `float32` | ZED 2i IMU telemetry synchronized to `IMAGE` timestamp |
| `bodies` | `Zs2Body[16]` | `List[BodyData]` | Active tracked bodies (`len <= 16`) |

---

## 4. Official Skeleton Formats (`BODY_38`, `BODY_34`, `BODY_18`)

- **`BODY_38` (default, 38 joints)**: `Body38Joint` / `BODY_38_JOINT_NAMES` / `BODY_38_BONE_CONNECTIONS`
  - Pelvis (0), Spine1–3 (1–3), Neck (4), Nose (5), Eyes/Ears (6–9), Clavicles/Shoulders/Elbows/Wrists (10–17), Hips/Knees/Ankles (18–23), BigToes/SmallToes/Heels (24–29), Thumb4/Index1/Middle4/Pinky1 (30–37).
- **`BODY_34` (34 joints)**: `Body34Joint` / `BODY_34_JOINT_NAMES` / `BODY_34_BONE_CONNECTIONS`
- **`BODY_18` (18 joints, COCO-18)**: `Body18Joint` / `BODY_18_JOINT_NAMES` / `BODY_18_BONE_CONNECTIONS`

Use `joint_names_for_format(fmt)` and `bone_connections_for_format(fmt)` (or `sensor.joint_names` / `sensor.bone_connections`) to query the active topology dynamically.

---

## 5. Multi-Camera Fusion (`Zed2iFusionSensor` / `FusionFrameGuard` / `Zs2FusionFrameView`)

- **Origin modes (`FusionOriginMode`)**:
  - `PRIMARY_CAMERA` (`0`, default): Left-multiplies every camera's extrinsic pose by `inv(T_world_primary)` so the primary camera sits at `(0, 0, 0)` (with IMU gravity leveling when `override_gravity=False`, or exact camera-axis alignment when `override_gravity=True`).
  - `WORLD` (`1`): Preserves the ZED360 JSON or user-supplied world coordinate origin verbatim.
- **Single-device compatibility**: `FusionFrameGuard` subclasses `FrameGuard` (C struct `Zs2FusionFrameView` embeds `Zs2FrameView base` at byte offset `0`). `frame.bodies` holds official fused 3D skeletons, `frame.color_bgrx` / `frame.depth_mm` / `frame.depth_m` hold the synchronized primary camera planes, `frame.get_exposure_end_timestamp_ns()` returns the primary camera's per-frame hardware exposure-end timestamp, and `body.joint_color_uv` projects fused 3D joints onto the primary camera image using live `inv(T_origin_primary)`.
- **Multi-camera extensions**:
  - `frame.mean_camera_fused`, `frame.mean_stdev_between_camera_ms`: official `sl::FusionMetrics`.
  - `frame.camera_views` / `frame.get_camera_view(serial_or_index)`: per-camera `FusionCameraView` with `received_fps`, `synced_latency_ms`, `is_present`, `sender_state`, per-camera raw timestamps, and optional zero-copy `color_bgrx` / `depth_mm` / `depth_m` when `StreamFlags.SECONDARY_VIEWS` is enabled.
  - `sensor.get_camera_pose(serial_or_index)` / `sensor.get_camera_poses()`: `(4, 4)` `float32` row-major `T_origin_cam` matrices in meters.
