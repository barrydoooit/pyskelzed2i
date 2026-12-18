# pyzedskel2 — ZED 2i 跨平台 C/C++17 与 Python 零拷贝 3D 骨架 SDK

[English](README.md) | [繁體中文](README.zh-TW.md) | [简体中文](README.zh-CN.md)

仿照 `pykinectskel2` 设计的 Windows / Linux 跨平台低延迟 C/C++17 与零拷贝 Python 封装，面向 **Stereolabs ZED 2i**（及其他内置 IMU 的 ZED 双目相机）。底层直接链接 **Stereolabs 官方原版 ZED C++ SDK**，实时输出校正后的 **RGB 视频流**、毫米/米 **深度视频流**、可选 **右目 RGB**、**深度置信度图**、**人体分割掩码 (`body_index`)**、**IMU 姿态数据** 以及 **官方 3D 人体骨架模型**（支持 `BODY_18`、`BODY_34`、`BODY_38` 与 `HUMAN_BODY_FAST` / `MEDIUM` / `ACCURATE`）。

Python 端通过 `ctypes` 直接调用编译后的 C ABI 动态库，仅依赖 `numpy`，支持任意 Python 3.9–3.14+ 与 `uv` 环境，无需依赖绑定 Python 小版本的 `pyzed` wheel。

- **数据结构与坐标系说明**：[English](docs/data_structures.en.md) | [繁體中文](docs/data_structures.zh-TW.md) | [简体中文](docs/data_structures.zh-CN.md)
- **Docker 按需网络服务使用手册**：[English](docs/docker_service.en.md) | [繁體中文](docs/docker_service.zh-TW.md) | [简体中文](docs/docker_service.zh-CN.md)
- **官方 ZED SDK 5.6 修补与绕过日志**：[English](docs/zed_sdk_56_workarounds.en.md) | [繁體中文](docs/zed_sdk_56_workarounds.zh-TW.md) | [简体中文](docs/zed_sdk_56_workarounds.zh-CN.md)

---

## 编译与安装

### Windows x64

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\build_windows_sdk.ps1 -StageRuntime
uv venv .venv
.venv\Scripts\python -m pip install -e .
.venv\Scripts\python tests\test_python_api.py
.venv\Scripts\python tests\verify_live.py --duration 10
```

### Linux (Ubuntu x86_64 / Jetson)

```bash
./scripts/build_linux_sdk.sh --stage-runtime
python3 -m venv .venv
.venv/bin/pip install -e .
.venv/bin/python tests/test_python_api.py
.venv/bin/python tests/verify_live.py --duration 10
```

---

## Python 快速上手

```python
from pyzedskel2 import Body38Joint, StreamFlags, TrackingState, Zed2iSensor

with Zed2iSensor(stream_flags=StreamFlags.DEFAULT) as sensor:
    while True:
        frame = sensor.wait_frame(timeout_ms=1000)
        if frame is None:
            continue
        with frame:
            rgb = frame.color_bgrx    # (1080, 1920, 4) uint8 BGRA/BGRX
            depth = frame.depth_mm    # (1080, 1920) uint16 毫米 (0=无效)
            for body in frame.bodies:
                pelvis = body.joint_positions[Body38Joint.PELVIS]
                if body.joint_tracking_states[Body38Joint.PELVIS] == TrackingState.TRACKED:
                    print(f"{frame.sensor_fps:.1f} FPS | Pelvis={pelvis}")
```

### 多相机联合模式 (`Zed2iFusionSensor`)

`Zed2iFusionSensor` 封装官方 `sl::Fusion`，提供与单机 `Zed2iSensor` 一致的调用体验（`FusionFrameGuard` 继承自 `FrameGuard`）。默认 `FusionOriginMode.PRIMARY_CAMERA` 将坐标系原点锚定至主相机，也可切换为 `FusionOriginMode.WORLD` 保留 ZED360 世界原点；支持加载官方 ZED360 JSON、手动传入 `FusionCameraSpec(serial, pose_4x4)` 或自动发现本机相机，并提供多相机实时可视化脚本 `examples/live_fusion_visualizer.py`。

---

## 许可与第三方声明

- **源代码**：采用 [Apache License 2.0](LICENSE) 许可。
- **Stereolabs ZED SDK**：本仓库不分发任何 Stereolabs 专有二进制或 AI 模型文件，请按官方条款另行安装。详见 [NOTICE](NOTICE)。
