# pyzedskel2 — ZED 2i Cross-Platform C/C++17 & Python 3D Skeleton SDK

[English](README.md) | [繁體中文](README.zh-TW.md) | [简体中文](README.zh-CN.md)

Low-overhead native Windows & Linux C/C++17 and zero-copy Python wrapper modeled after `pykinectskel2` for the **Stereolabs ZED 2i** stereo camera (and other IMU-equipped ZED cameras). Links directly against the **official Stereolabs ZED C++ SDK**, providing real-time streaming of rectified **RGB**, millimeter & metric **Depth**, optional **Right RGB**, **Depth Confidence**, **BodyIndex** masks, **IMU telemetry**, and **official Stereolabs 3D skeletons** (`BODY_18`, `BODY_34`, `BODY_38` with `HUMAN_BODY_FAST` / `MEDIUM` / `ACCURATE`).

Because the Python package binds the compiled C ABI shared library directly via `ctypes`, it requires **only `numpy`** in Python (`>=3.9`), works cleanly with `uv` / `venv` across Python 3.9–3.14+, and never depends on Python-version-locked `pyzed` wheels.

- **Data Structures & Coordinate Reference**: [English](docs/data_structures.en.md) | [繁體中文](docs/data_structures.zh-TW.md) | [简体中文](docs/data_structures.zh-CN.md)
- **Docker On-Demand Network Service Manual**: [English](docs/docker_service.en.md) | [繁體中文](docs/docker_service.zh-TW.md) | [简体中文](docs/docker_service.zh-CN.md)
- **Upstream ZED SDK 5.6 Patch & Workaround Log**: [English](docs/zed_sdk_56_workarounds.en.md) | [繁體中文](docs/zed_sdk_56_workarounds.zh-TW.md) | [简体中文](docs/zed_sdk_56_workarounds.zh-CN.md)

---

## Repository Layout

```text
├── CMakeLists.txt                   # CMake build for zedskel2_sdk (.dll/.so), C++ demo, and ABI tests
├── pyproject.toml                   # PEP 621 Python package (`pip install -e .` / `uv pip install -e .`)
├── LICENSE / NOTICE                 # Apache-2.0 license and third-party Stereolabs SDK notice
├── include/zedskel2_sdk.h           # Public C ABI (`zs2_*`, `zs2_fusion_*`) & C++17 RAII wrappers
├── src/zedskel2_sdk.cpp             # Multi-threaded 4-slot pinned zero-copy single-camera runtime
├── src/zedskel2_fusion.cpp          # Multi-camera official `sl::Fusion` zero-copy runtime
├── src/zedskel2_cond_fix.c          # Linux LD_PRELOAD guard for ZED SDK 5.6 Fusion lost-wakeup stall
├── src/tools/zedskel2_visualizer.cpp# Optional C++ OpenCV live RGB + Depth + Skeleton visualizer
├── python/zedskel2_sdk/             # Zero-copy Python binding (`Zed2iSensor`, `Zed2iFusionSensor`, CLI)
├── python/pyzedskel2/               # Alias package re-exporting `zedskel2_sdk`
├── scripts/
│   ├── build_windows_sdk.ps1        # Windows x64 MSVC build & runtime staging script
│   └── build_linux_sdk.sh           # Linux x86_64/arm64 build & runtime staging script
├── examples/                        # `python_sdk_demo.py`, `live_visualizer.py`, `live_fusion_visualizer.py`, `cpp_sdk_demo.cpp`
├── docker/                          # Optional on-demand low-idle-power Docker network service (REST + WebSocket)
└── tests/                           # Offline C++/Python ABI tests, `verify_live.py`, `verify_fusion_live.py`
```

---

## Prerequisites

1. **NVIDIA GPU** with Compute Capability >= 7.5 (RTX 20/30/40/50 series or Jetson) and up-to-date NVIDIA driver.
2. **Official Stereolabs ZED SDK** (recommended 5.x, e.g. ZED SDK 5.7.0) + matching **CUDA Toolkit** from [Stereolabs Developers](https://www.stereolabs.com/developers).
3. **C++17 toolchain + CMake >= 3.18**:
   - **Windows x64**: Visual Studio 2022 (or Visual Studio Build Tools 2022 with Desktop C++ workload).
   - **Linux**: `build-essential cmake`.

---

## Build & Installation

### Windows x64

```powershell
# 1. Build zedskel2_sdk.dll against official ZED SDK (and optionally stage to %LOCALAPPDATA%\zedskel2-runtime\bin)
powershell -ExecutionPolicy Bypass -File .\scripts\build_windows_sdk.ps1 -StageRuntime

# 2. Install Python package (zero pyzed wheel dependency; only numpy required)
uv venv .venv
.venv\Scripts\python -m pip install -e .

# 3. Run offline ABI tests and live ZED 2i verification
.venv\Scripts\python tests\test_python_api.py
.venv\Scripts\python tests\verify_live.py --duration 10
```

### Linux (Ubuntu x86_64 / Jetson)

```bash
# 1. Build libzedskel2_sdk.so against /usr/local/zed
./scripts/build_linux_sdk.sh --stage-runtime

# 2. Install Python package
python3 -m venv .venv
.venv/bin/pip install -e .

# 3. Verify C ABI and live ZED 2i stream
.venv/bin/python tests/test_python_api.py
.venv/bin/python tests/verify_live.py --duration 10
```

> **First-run TensorRT optimization note**: On the very first launch of an official neural depth (`NEURAL`) or body tracking model (`HUMAN_BODY_ACCURATE`), the official ZED SDK automatically downloads and optimizes its TensorRT engine for your GPU (typically 30–90 seconds once, then cached permanently on disk).

---

## Python API Quickstart

Both `pyzedskel2` and `zedskel2_sdk` expose the identical Python API, designed to mirror `pykinectskel2`:

```python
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

with Zed2iSensor(
    resolution=Resolution.HD1080,
    fps=30,
    depth_mode=DepthMode.NEURAL,
    body_format=BodyFormat.BODY_38,
    body_model=BodyModel.ACCURATE,
    stream_flags=StreamFlags.DEFAULT,
) as sensor:
    depth_intr, color_intr = sensor.get_intrinsics()
    while True:
        frame = sensor.wait_frame(timeout_ms=1000)
        if frame is None:
            continue
        with frame:  # Zero-copy views valid inside this block
            rgb = frame.color_bgrx       # (H, W, 4) uint8 BGRA/BGRX (rectified left)
            depth = frame.depth_mm       # (H, W) uint16 millimeters (0 = invalid)
            depth_m = frame.depth_m      # (H, W) float32 meters (native ZED depth)

            for body in frame.bodies:
                pelvis_xyz = body.joint_positions[Body38Joint.PELVIS]   # (X, Y, Z) meters
                pelvis_uv = body.joint_color_uv[Body38Joint.PELVIS]     # (u, v) pixels
                if body.joint_tracking_states[Body38Joint.PELVIS] == TrackingState.TRACKED:
                    print(f"{frame.sensor_fps:.1f} FPS | Pelvis={pelvis_xyz} -> px={pelvis_uv}")
```

### CLI & Live Visualizer

```bash
# List connected ZED cameras
zedskel2-demo --list

# Stream 90 frames (HD1080@30fps, BODY_38, HUMAN_BODY_ACCURATE)
zedskel2-demo --frames 90

# Live OpenCV RGB + Depth + 3D Skeleton overlay (requires opencv-python)
python examples/live_visualizer.py

# Multi-camera live Fusion visualizer (ZED360 JSON or auto-discovered cameras)
python examples/live_fusion_visualizer.py
```

### Multi-Camera Fusion (`Zed2iFusionSensor`)

`Zed2iFusionSensor` wraps official Stereolabs `sl::Fusion` behind the same single-device interface as `Zed2iSensor` (`with sensor:`, `wait_frame()`, and `FusionFrameGuard` subclassing `FrameGuard`). By default (`FusionOriginMode.PRIMARY_CAMERA`), all camera extrinsics are left-multiplied by `inv(T_world_primary)` so the primary camera sits at `(0, 0, 0)`; pass `origin_mode=FusionOriginMode.WORLD` to keep the ZED360 world origin verbatim.

```python
from pyzedskel2 import (
    Body38Joint,
    FusionOriginMode,
    StreamFlags,
    Zed2iFusionSensor,
)

# Load a ZED360 calibration JSON (or omit config_path to pass FusionCameraSpec / auto-discover)
with Zed2iFusionSensor(
    config_path="zed360_config.json",
    primary_serial="36643521",
    origin_mode=FusionOriginMode.PRIMARY_CAMERA,
    stream_flags=StreamFlags.DEFAULT | StreamFlags.SECONDARY_VIEWS,
) as sensor:
    while True:
        frame = sensor.wait_frame(timeout_ms=1000)
        if frame is None:
            continue
        with frame:
            exp_end_ns = frame.get_exposure_end_timestamp_ns()  # Primary camera per-frame timestamp
            rgb_primary = frame.color_bgrx                      # Primary camera RGB
            for body in frame.bodies:                           # Official fused 3D skeletons
                pelvis = body.joint_positions[Body38Joint.PELVIS]
                print(f"Fused cams={frame.mean_camera_fused:.1f} | ts={exp_end_ns} | Pelvis={pelvis}")
```

### Coordinate Projection Utilities

```python
u_d, v_d = sensor.project_camera_to_depth((0.0, 0.2, 2.0))
u_c, v_c = sensor.project_camera_to_color((0.0, 0.2, 2.0))
rgb_uv   = sensor.map_depth_to_color(dx=960, dy=540, depth_mm=2000.0)
xyz_m    = sensor.deproject_depth_to_camera(dx=960, dy=540, depth_mm=2000.0)
```

---

## C++17 Quickstart

```cpp
#include "zedskel2_sdk.h"
#include <cstdio>

int main() {
    Zs2Config cfg{};
    zs2_default_config(&cfg);
    zs2::Device dev(&cfg);
    dev.start();

    uint64_t seq = 0;
    while (auto frame = dev.wait_frame(seq, 1000)) {
        seq = frame->frame_seq;
        for (uint32_t i = 0; i < frame->body_count; ++i) {
            const auto& pelvis = frame->bodies[i].joints[ZS2_B38_PELVIS];
            std::printf("Pelvis: (%.2f, %.2f, %.2f m)\n",
                        pelvis.pos[0], pelvis.pos[1], pelvis.pos[2]);
        }
    }
}
```

---

## License & Third-Party Notice

- **Source Code**: Licensed under the [Apache License, Version 2.0](LICENSE) (`Copyright 2026 barrydoooit`).
- **Stereolabs ZED SDK Runtime**: This repository does **not** distribute Stereolabs ZED SDK binaries or AI models. Install the official ZED SDK separately under Stereolabs' license terms. See [NOTICE](NOTICE).
