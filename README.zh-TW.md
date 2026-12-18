# pyzedskel2 — ZED 2i 跨平台 C/C++17 與 Python 零拷貝 3D 骨架 SDK

[English](README.md) | [繁體中文](README.zh-TW.md) | [简体中文](README.zh-CN.md)

仿照 `pykinectskel2` 設計的 Windows / Linux 跨平台低延遲 C/C++17 與零拷貝 Python 封裝，專為 **Stereolabs ZED 2i**（及其他內建 IMU 之 ZED 雙目相機）打造。底層直接鏈接 **Stereolabs 官方原版 ZED C++ SDK**，即時輸出校正後的 **RGB 視頻流**、毫米/公尺 **深度視頻流**、可選 **右目 RGB**、**深度置信度圖**、**人體分割遮罩 (`body_index`)**、**IMU 姿態數據** 以及 **官方 3D 人體骨架模型**（支援 `BODY_18`、`BODY_34`、`BODY_38` 與 `HUMAN_BODY_FAST` / `MEDIUM` / `ACCURATE`）。

Python 端透過 `ctypes` 直接調用編譯好的 C ABI 動態庫，僅依賴 `numpy`，可於任意 Python 3.9–3.14+ 與 `uv` 環境無縫安裝，不依賴綁定 Python 小版本的 `pyzed` wheel。

- **數據結構與座標系說明**：[English](docs/data_structures.en.md) | [繁體中文](docs/data_structures.zh-TW.md) | [简体中文](docs/data_structures.zh-CN.md)
- **Docker 按需網路服務使用手冊**：[English](docs/docker_service.en.md) | [繁體中文](docs/docker_service.zh-TW.md) | [简体中文](docs/docker_service.zh-CN.md)
- **官方 ZED SDK 5.6 修補與繞過日誌**：[English](docs/zed_sdk_56_workarounds.en.md) | [繁體中文](docs/zed_sdk_56_workarounds.zh-TW.md) | [简体中文](docs/zed_sdk_56_workarounds.zh-CN.md)

---

## 環境需求

1. **NVIDIA 顯示卡**（計算能力 >= 7.5，例如 RTX 20/30/40/50 系列或 Jetson）與新版 NVIDIA 驅動。
2. **Stereolabs 官方 ZED SDK**（建議 5.x，例如 ZED SDK 5.7.0）及對應的 **CUDA Toolkit**。
3. **C++17 編譯環境與 CMake >= 3.18**：
   - **Windows x64**：Visual Studio 2022 或 Visual Studio Build Tools 2022（含 C++ 桌面開發工具）。
   - **Linux**：`build-essential cmake`。

---

## 編譯與安裝

### Windows x64

```powershell
# 1. 鏈接官方 ZED SDK 編譯 zedskel2_sdk.dll（並可選部署至 %LOCALAPPDATA%\zedskel2-runtime\bin）
powershell -ExecutionPolicy Bypass -File .\scripts\build_windows_sdk.ps1 -StageRuntime

# 2. 安裝 Python 套件（僅需 numpy）
uv venv .venv
.venv\Scripts\python -m pip install -e .

# 3. 執行離線 ABI 測試與 ZED 2i 實機串流驗證
.venv\Scripts\python tests\test_python_api.py
.venv\Scripts\python tests\verify_live.py --duration 10
```

### Linux (Ubuntu x86_64 / Jetson)

```bash
# 1. 鏈接 /usr/local/zed 編譯 libzedskel2_sdk.so
./scripts/build_linux_sdk.sh --stage-runtime

# 2. 安裝 Python 套件
python3 -m venv .venv
.venv/bin/pip install -e .

# 3. 驗證 C ABI 與 ZED 2i 實機串流
.venv/bin/python tests/test_python_api.py
.venv/bin/python tests/verify_live.py --duration 10
```

> **首次啟用 TensorRT 模型說明**：首次啟動官方神經深度（`NEURAL`）或骨架模型（`HUMAN_BODY_ACCURATE`）時，官方 ZED SDK 會自動下載並為本機 GPU 編譯 TensorRT 引擎（一次性耗時約 30–90 秒，之後自動快取於磁碟）。

---

## Python 快速上手

`pyzedskel2` 與 `zedskel2_sdk` 匯出完全相同的 API（預設 `HD1080@30FPS`、`BODY_38`、`HUMAN_BODY_ACCURATE`、座標系為 `+X 右 / +Y 上 / +Z 前` 與 `pykinectskel2` 一致）：

```python
from pyzedskel2 import Body38Joint, StreamFlags, TrackingState, Zed2iSensor

with Zed2iSensor(stream_flags=StreamFlags.DEFAULT) as sensor:
    depth_intr, color_intr = sensor.get_intrinsics()
    while True:
        frame = sensor.wait_frame(timeout_ms=1000)
        if frame is None:
            continue
        with frame:  # 區塊內為零拷貝唯讀視圖
            rgb = frame.color_bgrx    # (1080, 1920, 4) uint8 BGRA/BGRX
            depth = frame.depth_mm    # (1080, 1920) uint16 毫米 (0=無效)
            depth_m = frame.depth_m   # (1080, 1920) float32 公尺

            for body in frame.bodies:
                pelvis = body.joint_positions[Body38Joint.PELVIS]
                uv = body.joint_color_uv[Body38Joint.PELVIS]
                if body.joint_tracking_states[Body38Joint.PELVIS] == TrackingState.TRACKED:
                    print(f"{frame.sensor_fps:.1f} FPS | Pelvis={pelvis} -> px={uv}")
```

### 命令列工具與即時視覺化

```bash
zedskel2-demo --list
zedskel2-demo --frames 90
python examples/live_visualizer.py
python examples/live_fusion_visualizer.py
```

### 多相機聯合模式 (`Zed2iFusionSensor`)

`Zed2iFusionSensor` 封裝官方 `sl::Fusion`，對呼叫端維持與單機 `Zed2iSensor` 幾乎一致的體感（`with sensor:`、`wait_frame()`、`FusionFrameGuard` 繼承自 `FrameGuard`）。預設採用 `FusionOriginMode.PRIMARY_CAMERA`（將各相機外參左乘主相機逆矩陣，使主相機位於 `(0, 0, 0)`）；若要保留 ZED360 標定出的世界原點，可設 `origin_mode=FusionOriginMode.WORLD`。

```python
from pyzedskel2 import Body38Joint, FusionOriginMode, StreamFlags, Zed2iFusionSensor

with Zed2iFusionSensor(
    config_path="zed360_config.json",  # 或省略並改傳 cameras=[FusionCameraSpec(...)] / 自動偵測
    primary_serial="36643521",
    origin_mode=FusionOriginMode.PRIMARY_CAMERA,
    stream_flags=StreamFlags.DEFAULT | StreamFlags.SECONDARY_VIEWS,
) as sensor:
    while True:
        frame = sensor.wait_frame(timeout_ms=1000)
        if frame is None:
            continue
        with frame:
            ts_ns = frame.get_exposure_end_timestamp_ns()  # 主相機當幀曝光結束時間戳
            for body in frame.bodies:                      # 官方多視角融合 3D 骨架
                pelvis = body.joint_positions[Body38Joint.PELVIS]
                print(f"Fused cams={frame.mean_camera_fused:.1f} | ts={ts_ns} | Pelvis={pelvis}")
```

---

## 授權與第三方聲明

- **原始碼**：採用 [Apache License 2.0](LICENSE) 授權。
- **Stereolabs ZED SDK**：本倉庫不包含亦不散佈任何 Stereolabs 專有二進位檔或 AI 模型權重，請依官方條款另行安裝。詳見 [NOTICE](NOTICE)。
