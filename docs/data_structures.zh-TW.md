# 數據結構與座標系說明 (繁體中文)

[English](data_structures.en.md) | [繁體中文](data_structures.zh-TW.md) | [简体中文](data_structures.zh-CN.md)

本文件說明 `pyzedskel2`（`include/zedskel2_sdk.h` 與 `zedskel2_sdk`）所使用的座標系約定、C/C++ 結構體與零拷貝 Python 介面。

---

## 1. 座標系與單位

### 1.1 3D 相機空間 (`pos` / `joint_positions`)
所有 3D 關節座標與反投影點皆以 **公尺 (`float32`)** 表示，原點 `(0, 0, 0)` 位於校正後左目相機光學中心，參考系固定為 `sl::REFERENCE_FRAME::CAMERA`。

預設座標系（`CoordinateSystem.LEFT_HANDED_Y_UP`）與 `pykinectskel2` 的 CameraSpace 逐軸一致：
- **`+X`（公尺）**：水平向右（`mirror_skeleton=False` 時與像素欄 `u` 同向）。
- **`+Y`（公尺）**：垂直向上（與像素列 `v` 反向）。
- **`+Z`（公尺）**：沿鏡頭光軸向前（鏡頭前方為正）。
- **倒裝支援 (`rotate_180=True`)**：直接啟用官方 ZED SDK `sl::FLIP_MODE::ON`，RGB、深度、內參、IMU 與 3D 骨架一併原生旋轉 180 度。

### 1.2 2D 圖像空間
在 ZED 雙目相機上，校正後的左目 RGB 與深度圖天然共用完全相同的像素網格（`W x H`）：
- `HD2K`: `2208 x 1242`（最高 15 FPS）
- `HD1080`（預設）: `1920 x 1080`（最高 30 FPS）
- `HD720`: `1280 x 720`（最高 60 FPS）
- `VGA`: `672 x 376`（最高 100 FPS）

---

## 2. 串流旗標 (`StreamFlags`)

| 十六進位 | Python 旗標 | 啟用緩衝區 |
| :---: | :--- | :--- |
| `0x01` | `StreamFlags.DEPTH` | `depth_mm` (`H x W uint16` 毫米) + `depth_m` (`H x W float32` 公尺) |
| `0x02` | `StreamFlags.COLOR` | `color_bgrx` (`H x W x 4 uint8` BGRA/BGRX) |
| `0x04` | `StreamFlags.COLOR_RIGHT` | `color_right_bgrx`（右目校正圖） |
| `0x08` | `StreamFlags.BODY` | `bodies`（官方 3D 人體骨架） |
| `0x10` | `StreamFlags.BODY_INDEX` | `body_index` (`H x W uint8` 人體槽位遮罩，`0..15` / `255` 背景) |
| `0x20` | `StreamFlags.CONFIDENCE` | `confidence` (`H x W float32` 深度置信度 `0..100`) |
| `0x0B` | `StreamFlags.DEFAULT` | `DEPTH \| COLOR \| BODY` |
| `0x3F` | `StreamFlags.ALL` | 單機全部六種串流 |
| `0x40` | `StreamFlags.SECONDARY_VIEWS` | 多相機 Fusion 模式額外取回副相機同步 RGB / 深度（位於 `frame.camera_views`） |

---

## 3. 每幀真實硬體時間戳 (`FrameGuard` / `Zs2FrameView`)

所有時間戳皆為官方 ZED SDK 與 ZED 2i 硬體逐幀直接回報的原始真實數值，不經滑動窗口或濾波估算：

- `exposure_end_timestamp_ns`（及 `.exposure_end_timestamp_sec`、`frame.get_exposure_end_timestamp_ns()`、C API `zs2_get_exposure_end_timestamp_ns()`）：當幀畫面中心列曝光結束主機時間戳；當 `image_sync_trigger == True` 時為 `(imu_timestamp_ns + image_timestamp_ns) // 2`（僅用本幀原始硬體值，無滑動窗口），否則回退為 `image_timestamp_ns`。
- `image_timestamp_ns`（及 `.image_timestamp_sec`）：官方 `zed.getTimestamp(TIME_REFERENCE::IMAGE)` 原始奈秒（整張雙目影像送達主機記憶體時刻，已排除 GPU 推論耗時）。
- `skeleton_timestamp_ns`（及 `.skeleton_timestamp_sec`）：官方 `sl::Bodies::timestamp` 原始奈秒，嚴格對應骨架所依據的擷取幀。
- `imu_timestamp_ns`（及 `.imu_timestamp_sec`）與 `image_sync_trigger`：官方 `getSensorsData(..., TIME_REFERENCE::IMAGE)` 回報的板載硬體觸發時間戳；當 `image_sync_trigger == True` 時，為 ZED 2i 左目 CMOS 感測器硬體 VSYNC 開始讀出該幀的真實觸發時刻。
- `host_receive_timestamp_ns`（及 `.host_receive_timestamp_sec`）：主機於 `grab()` 返回當下讀取的系統 Unix 奈秒時間。
- `timestamp_sec`：主機單調時鐘（秒）。
- 模組函式：`get_current_timestamp_ns()`、`get_timestamp_clock()`、`set_timestamp_clock(TimestampClock.SYSTEM / MONOTONIC / MONOTONIC_RAW)`。

---

## 4. 官方骨架格式 (`BODY_38` / `BODY_34` / `BODY_18`)

- 預設採用 **`BODY_38`（38 關節）+ `HUMAN_BODY_ACCURATE`**，並開啟 `enable_body_fitting=True` 輸出關節局部四元數朝向（`joint_orientations`）。
- 亦支援切換至官方 `BODY_34`（34 關節）與 `BODY_18`（18 關節），可透過 `sensor.joint_names` 與 `sensor.bone_connections` 動態查詢當前格式的關節名稱與骨骼連線。

---

## 5. 多相機聯合模式 (`Zed2iFusionSensor` / `FusionFrameGuard` / `Zs2FusionFrameView`)

- **座標系原點模式 (`FusionOriginMode`)**：
  - `PRIMARY_CAMERA`（`0`，預設）：將各相機外參統一左乘主相機逆矩陣 `inv(T_world_primary)`，使主相機位於 `(0, 0, 0)`（`override_gravity=False` 時保留 IMU 重力水平校正，`override_gravity=True` 時嚴格貼合主相機光軸）。
  - `WORLD`（`1`）：原樣保留 ZED360 標定檔或使用者提供的世界原點。
- **單機相容設計**：`FusionFrameGuard` 繼承自 `FrameGuard`（C 端 `Zs2FusionFrameView` 於偏移 `0` 嵌入 `Zs2FrameView base`）。`frame.bodies` 為官方融合 3D 骨架，`frame.color_bgrx` / `depth_mm` / `depth_m` 為同步主相機影像，`frame.get_exposure_end_timestamp_ns()` 回傳主相機逐幀曝光結束時間戳，`body.joint_color_uv` 以即時 `inv(T_origin_primary)` 將融合 3D 關節投影至主相機畫面。
- **多相機擴充資訊**：`frame.mean_camera_fused`、`frame.mean_stdev_between_camera_ms`、`frame.camera_views` / `frame.get_camera_view(...)`（含各機 FPS、同步延遲、各機原始時間戳及開啟 `StreamFlags.SECONDARY_VIEWS` 時的零拷貝副相機影像），以及 `sensor.get_camera_poses()` 查詢每台相機 `(4, 4)` 外參矩陣。
