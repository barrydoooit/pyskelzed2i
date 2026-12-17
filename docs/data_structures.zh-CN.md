# 数据结构与坐标系说明 (简体中文)

[English](data_structures.en.md) | [繁體中文](data_structures.zh-TW.md) | [简体中文](data_structures.zh-CN.md)

本文档说明 `pyzedskel2`（`include/zedskel2_sdk.h` 与 `zedskel2_sdk`）所使用的坐标系约定、C/C++ 结构体与零拷贝 Python 接口。

---

## 1. 坐标系与单位

默认坐标系为 `CoordinateSystem.LEFT_HANDED_Y_UP`（`+X` 向右、`+Y` 向上、`+Z` 向前，单位：米 `float32`，原点位于校正后左目光学中心），与 `pykinectskel2` CameraSpace 逐轴一致。倒装相机可设置 `rotate_180=True`（调用官方 `sl::FLIP_MODE::ON`）。

在 ZED 相机上，校正后的左目 RGB 与深度图共享完全相同的像素网格（默认 `HD1080` `1920x1080@30fps`，可配置 `HD2K` / `HD720` / `VGA`）。

---

## 2. 串流标志 (`StreamFlags`)

- `DEPTH` (`0x01`): `depth_mm` (`uint16` 毫米) 与 `depth_m` (`float32` 米)
- `COLOR` (`0x02`): `color_bgrx` (`uint8` `H x W x 4` BGRA/BGRX)
- `COLOR_RIGHT` (`0x04`): `color_right_bgrx`（右目校正图）
- `BODY` (`0x08`): `bodies`（官方 3D 人体骨架）
- `BODY_INDEX` (`0x10`): `body_index`（`uint8` 人体分割掩码，`0..15` 为人物，`255` 为背景）
- `CONFIDENCE` (`0x20`): `confidence`（`float32` 深度置信度 `0..100`）
- `DEFAULT` (`0x0B`): `DEPTH | COLOR | BODY`
- `ALL` (`0x3F`): 启用全部单机流
- `SECONDARY_VIEWS` (`0x40`): 多相机 Fusion 模式下同时取回副相机同步 RGB / 深度（位于 `frame.camera_views`）

---

## 3. 每帧真实硬件时间戳 (`FrameGuard` / `Zs2FrameView`)

所有时间戳均为官方 ZED SDK 与 ZED 2i 硬件逐帧直接回报的原始真实数值，不经滑动窗口或滤波估算：

- `exposure_end_timestamp_ns`（及 `.exposure_end_timestamp_sec`、`frame.get_exposure_end_timestamp_ns()`、C API `zs2_get_exposure_end_timestamp_ns()`）：当帧画面中心行曝光结束主机时间戳；当 `image_sync_trigger == True` 时为 `(imu_timestamp_ns + image_timestamp_ns) // 2`（仅用本帧原始硬件值，无滑动窗口），否则回退为 `image_timestamp_ns`。
- `image_timestamp_ns`（及 `.image_timestamp_sec`）：官方 `zed.getTimestamp(TIME_REFERENCE::IMAGE)` 原始纳秒（整张双目图像到达主机内存时刻，已排除 GPU 推理耗时）。
- `skeleton_timestamp_ns`（及 `.skeleton_timestamp_sec`）：官方 `sl::Bodies::timestamp` 原始纳秒，严格对应骨架所依据的采集帧。
- `imu_timestamp_ns`（及 `.imu_timestamp_sec`）与 `image_sync_trigger`：官方 `getSensorsData(..., TIME_REFERENCE::IMAGE)` 回报的板载硬件触发时间戳；当 `image_sync_trigger == True` 时，为 ZED 2i 左目 CMOS 传感器硬件 VSYNC 开始读出该帧的真实触发时刻。
- `host_receive_timestamp_ns`（及 `.host_receive_timestamp_sec`）：主机于 `grab()` 返回当下读取的系统 Unix 纳秒时间。
- `timestamp_sec`：主机单调时钟（秒）。
- 模块函数：`get_current_timestamp_ns()`、`get_timestamp_clock()`、`set_timestamp_clock(TimestampClock.SYSTEM / MONOTONIC / MONOTONIC_RAW)`。

---

## 4. 官方骨架格式 (`BODY_38` / `BODY_34` / `BODY_18`)

默认使用 **`BODY_38` + `HUMAN_BODY_ACCURATE`** 并开启 `enable_body_fitting=True` 输出关节局部四元数朝向；同时完整支持切换官方 `BODY_34`、`BODY_18` 及 `HUMAN_BODY_FAST` / `MEDIUM` / `ACCURATE`。

---

## 5. 多相机联合模式 (`Zed2iFusionSensor` / `FusionFrameGuard`)

- **原点模式 (`FusionOriginMode`)**：默认 `PRIMARY_CAMERA`（将外参左乘 `inv(T_world_primary)` 使主相机位于 `(0, 0, 0)`），也可切换 `WORLD` 原样保留 ZED360 世界原点。
- **单机兼容**：`FusionFrameGuard` 继承自 `FrameGuard`，`frame.bodies` 为官方融合 3D 骨架，`frame.color_bgrx` / `depth_mm` / `depth_m` 与 `frame.get_exposure_end_timestamp_ns()` 对应主相机同步帧；另可通过 `frame.mean_camera_fused`、`frame.camera_views` 及 `sensor.get_camera_poses()` 访问各相机指标、外参与可选副相机画面。
