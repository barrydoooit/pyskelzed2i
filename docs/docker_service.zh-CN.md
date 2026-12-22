# Docker 按需 ZED 网络服务使用手册 (简体中文)

[English](docker_service.en.md) | [繁體中文](docker_service.zh-TW.md) | [简体中文](docker_service.zh-CN.md)

本手册说明如何部署、配置并调用位于 `docker/` 目录下的常驻低功耗 ZED Docker 网络服务（基于 `pyzedskel2` 与官方 Stereolabs ZED C++ SDK 构建）。

任何外部机器或应用程序均可通过 HTTP REST 与 WebSocket 连接，按需声明所需的数据模态（`color`、`depth`、`body`、`imu`）以及单机／多机融合模式（`single` / `fusion`）。当没有任何客户端连接时，服务会自动关闭相机、退出隔离的 CUDA 子进程以 100% 释放容器显存，并让 ZED USB 接口进入低功耗待机。

---

## 1. 架构与低功耗休眠设计

```text
外部网络客户端 (Python / C++ / Web)
          |  HTTP REST + WebSocket (默认 TCP 8765)
          v
+-------------------------------------------------------------+
| Docker 容器 (非 privileged，通过 cgroup 严格绑定单卡 GPU)     |
|                                                             |
|  1. 控制面 (FastAPI / Uvicorn)                              |
|     - 永不导入 pyzedskel2 或初始化 CUDA                      |
|     - 计算所有活跃客户端的模态并集，自动降级或升级管线        |
|     - 管理空闲冷却计时器 (默认 15 秒)                        |
|                                                             |
|  2. 隔离采集推理子进程 (multiprocessing "spawn")             |
|     - 仅在有客户端连接 (或 /v1/wake) 时启动                  |
|     - 运行 pyzedskel2 (官方 ZED SDK + TensorRT)              |
|     - 休眠时正常退出 -> 操作系统彻底回收 100% 容器 GPU 显存  |
|       并释放 USB 句柄，使相机自动进入 USB autosuspend        |
+-------------------------------------------------------------+
```

核心设计特点：
- **真正的 0 MiB 显存休眠**：由于主控制进程不触碰 CUDA，空闲超时后子进程退出即可让容器显存归零（**0 MiB**）、GPU 回落至空闲省电档位（`P8`），配合可选的 Linux udev 规则后，ZED 相机 USB 接口同步进入 `suspended` 低功耗状态。
- **最小管线按需调度**：
  - 仅请求 `["color"]` 时，会以 `DepthMode.NONE` 打开相机，不加载深度或骨架神经网络。
  - 若同时有多个客户端连接，服务会取分辨率、帧率、深度模式与骨架模型的并集开启单一硬件管线，再分别只向各客户端转发其请求的模态与编码格式。
- **模型与标定文件持久化缓存**：宿主机目录 `./cache/zed-resources`（官方模型及对应 GPU 的 TensorRT `.model2_optimized-*` 引擎）与 `./cache/zed-settings`（相机出厂标定文件 `SN<序列号>.conf`）挂载进容器，首次编译后冷唤醒通常只需约 3 秒。
- **兼容无头服务器驱动**：`docker/Dockerfile` 内置轻量级 `libnvcuvid.so.1` / `libnvidia-encode.so.1` 后备 stub，并排在系统库搜索路径之后。宿主机安装完整驱动时自动优先使用原生库；在未安装视频编解码包的无头计算服务器上，无需修改宿主机驱动即可正常运行 USB 实时采集、神经深度与 3D 骨架推理。
- **严格容器隔离与最小权限**：容器不使用 `--privileged`，运行于独立 bridge 网络命名空间（通过 `ports` 仅转发 `8765`，无法访问宿主机 `127.0.0.1` 服务），移除全部 Linux capabilities（`cap_drop: [ALL]`），开启 `no-new-privileges:true` 与只读根文件系统（`read_only: true`），限制 `mem_limit: 8g` 与 `pids_limit: 1024`，仅通过 NVIDIA Container Toolkit 的 `device_ids` 暴露单张指定 GPU，并以 cgroup 规则限制仅访问 V4L2（`81:*`）与 USB（`189:*`）。

---

## 2. 环境需求与快速部署

### 2.1 宿主机环境需求 (Linux x86_64)

1. NVIDIA 显卡及支持 CUDA 13.0 的 Linux 驱动（对应 `docker/Dockerfile` 中的 `stereolabs/zed:5.6-*-cuda13.0-ubuntu24.04` 基础镜像；若宿主机驱动版本较旧，可对应调整基础镜像标签）。
2. Docker Engine + Docker Compose v2 + NVIDIA Container Toolkit（已执行 `nvidia-ctk runtime configure --runtime=docker`）。
3. 通过 USB 3.0 连接的 Stereolabs ZED 2i（或兼容 ZED 相机）。

### 2.2 可选：启用 USB 自动休眠规则

若希望相机在休眠期间自动进入 Linux USB `suspended` 低功耗待机，可在宿主机安装附带的 udev 规则：

```bash
sudo cp docker/99-zed-powersave.rules /etc/udev/rules.d/99-zed-powersave.rules
sudo udevadm control --reload-rules
sudo udevadm trigger --subsystem-match=usb
```

### 2.3 构建与启动

```bash
cd docker
cp .env.example .env
# 编辑 .env 设置 ZED_GPU_ID（显卡编号如 0，或 `nvidia-smi -L` 查到的完整 GPU UUID）、
# ZED_PORT、ZED_IDLE_TIMEOUT_SEC 与可选的 ZED_API_TOKEN。

mkdir -p cache/zed-resources cache/zed-settings config
docker compose up -d --build
```

检查容器健康状态与待机信息：

```bash
docker compose ps
curl -s http://127.0.0.1:8765/v1/health
curl -s http://127.0.0.1:8765/v1/status
```

在运行中的容器内验证 Linux C ABI 加载：

```bash
docker exec pyzedskel2-service /opt/pyzedskel2/bin/test_abi_layout
```

> **首次 TensorRT 优化说明**：在该型号 GPU 上第一次启用神经深度（`neural_light` / `neural`）或骨架模型（`accurate`）时，官方 ZED SDK 会自动下载并编译对应的 TensorRT 引擎到 `./cache/zed-resources/`（通常一次性耗时 45–120 秒），之后每次从完全休眠冷唤醒仅需约 3 秒。

---

## 3. 环境变量说明 (`docker/.env`)

| 变量名 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `ZED_GPU_ID` | `0` | 分配给容器的专属 GPU。可填数字编号（如 `0`、`1`）或完整 NVIDIA UUID（从 `nvidia-smi -L` 获取，多卡主机强烈建议使用 UUID）。 |
| `ZED_BIND_HOST` | `0.0.0.0` | 宿主机端口转发绑定地址（`${ZED_BIND_HOST}:${ZED_PORT}:8765`）。可改为 `127.0.0.1` 或特定 VPN／网卡 IP 以限制访问范围。 |
| `ZED_PORT` | `8765` | HTTP REST 与 WebSocket（`/v1/stream`）共用 TCP 端口。 |
| `ZED_IDLE_TIMEOUT_SEC` | `15` | 最后一个客户端断开后的冷却秒数，到期后关闭相机并退出工作子进程。 |
| `ZED_API_TOKEN` | *(空)* | 可选访问鉴权 Token。设置后，HTTP 请求需携带请求头 `X-Zed-Token: <token>`，WebSocket 需携带查询参数 `?token=<token>` 或请求头 `X-Zed-Token`。`/v1/health` 保持免鉴权供 Docker 健康检查使用。 |

---

## 4. HTTP REST API 接口说明

基础地址：`http://<主机>:<端口>`（默认端口 `8765`）。

- **`GET /v1/health`**：存活探针（免 Token，不唤醒相机），返回 `{"ok": true}`。
- **`GET /v1/time`**：轻量级四时间戳对时端点（**不**唤醒休眠中的相机；若启用 `ZED_API_TOKEN` 需携带 `X-Zed-Token`）。支持可选查询参数 `client_tx_ns`，返回与每帧时间完全同源的宿主 `CLOCK_REALTIME` 纳秒 `server_rx_ns`、`server_tx_ns` 及 `server_monotonic_ns`。
- **`GET /v1/status`**：返回生命周期状态（`sleeping` / `starting` / `running` / `cooldown` / `error`）、活跃会话、当前管线配置、GPU 遥测（`nvidia-smi`）与 USB 电源状态（`sysfs`），不会唤醒休眠中的相机。
- **`GET /v1/devices`**：在独立短生命周期子进程中枚举已连接的 ZED 相机（不让主进程占用显存）。
- **`POST /v1/wake`**：按 JSON 参数手动预热并唤醒相机（保持运行直至调用 `/v1/sleep` 或流式客户端连接后断开）。
- **`POST /v1/sleep`**：清除手动唤醒标志；若当前无活跃客户端则立即退出子进程进入休眠。
- **`GET /v1/snapshot`**：按需抓取单帧。查询参数支持 `modalities`（默认 `color,body`）、`mode`（`single` / `fusion`）、`serial`、`camera_views`（`primary` / `all`）、`origin_mode`（`primary` / `world`）、`resolution`（默认 `hd720`）、`depth_mode`（默认 `neural_light`）、`body_format`（默认 `38`）、`body_model`（默认 `accurate`）、`color_encoding`、`depth_encoding`、`jpeg_quality`（`10`–`100`）以及 `output`（`json` 返回完整元数据＋骨架＋IMU，`jpeg` 直接返回主相机左目 RGB `image/jpeg`，`binary` 返回完整二进制帧，在 `camera_views=all` 时包含全部同步相机）。

---

## 5. WebSocket 实时流式协议 (`WS /v1/stream`)

端点：`ws://<主机>:<端口>/v1/stream`（若启用 `ZED_API_TOKEN`，则附带 `?token=<token>`）。

### 5.1 连接握手与订阅 JSON

连接建立后 15 秒内，客户端**必须**发送首条 JSON 文本消息声明所需模态与参数：

```json
{
  "client_id": "my-gesture-app",
  "modalities": ["body", "color", "imu"],
  "mode": "single",
  "serial": null,
  "resolution": "hd720",
  "fps": 30,
  "depth_mode": "neural_light",
  "body_format": "38",
  "body_model": "accurate",
  "origin_mode": "primary",
  "rotate_180": false,
  "color_encoding": "jpeg",
  "jpeg_quality": 80,
  "depth_encoding": "png16",
  "max_fps": 30.0
}
```

- `modalities`：非空列表，取值自 `{"color", "depth", "body", "imu"}`。
- `mode`：`"single"` 或 `"fusion"`；`origin_mode`：`"primary"` 或 `"world"`（多机融合有效）；`camera_views`：`"primary"`（默认，仅主相机 RGB／深度，完全兼容 v1.0.x）或 `"all"`（融合模式下同步输出所有相机的 RGB 与／或深度，并在帧头 `camera_views` 中附带各视角的字节偏移量、时间戳与实时 `pose_4x4`；`hello.camera_meta.camera_intrinsics` 附带各相机内参）。
- `color_encoding`：`"jpeg"` 或 `"raw_bgrx"`；`depth_encoding`：`"png16"`（无损 16 位毫米深度 PNG）或 `"raw_u16"`（未压缩 `H x W uint16` 毫米深度，CPU 开销更低）。
- 服务端依次返回 `{"type": "starting", ...}` 与 `{"type": "hello", "camera_meta": {...}}` 后开始推流；在**任意阶段**（发送订阅前、等待 `starting` 启动期间或流式过程中）均可随时发送 `{"type": "ping", "client_tx_ns": <int>, "seq": <any>}` 获取带 `server_rx_ns` / `server_tx_ns` / `server_monotonic_ns` 的 `pong` 对时响应（订阅前发送不会唤醒相机），订阅后亦可发送部分字段（如 `{"modalities": ["body"], "max_fps": 15}`）热更新订阅。

### 5.2 客户端主导的时钟同步

服务端始终保留原始逐帧时间戳（不改写、不主动推送偏移量），由客户端自行决定何时通过 `GET /v1/time` 或 WebSocket `ping` 探测并按四时间戳公式换算为本地时钟（兼容 `time.time_ns()` 与 `time.monotonic_ns()`）：

```text
rtt_ns       = (t4 - t1) - (t3 - t2)
offset_ns    = ((t2 - t1) + (t3 - t4)) // 2    # 服务端时钟 - 客户端时钟
client_ts_ns = server_ts_ns - offset_ns        # 对称路径误差上界 <= rtt_ns / 2
```

推荐连续探测 8–16 次并取 RTT 最小的 3 笔偏移量的整数中位数。`docker/app/client_example.py` 已内置零外部依赖的 `ClockSync` 与 `sync_clock_http` 参考实现，并支持 `--clock-sync-samples`、`--clock-sync-interval` 与 `--clock-sync-clock` 参数。

### 5.3 帧封包格式（文本帧 vs 二进制帧）

- **仅订阅 `body` 与／或 `imu`**：每帧以 **WebSocket Text** 发送单个 UTF-8 JSON 对象。
- **包含 `color` 与／或 `depth`**：每帧以 **WebSocket Binary** 打包发送：

```text
+--------------------+------------------------+------------------+------------------+
| uint32_le hdr_len  | UTF-8 JSON 头部        | color_bytes      | depth_bytes      |
| (4 bytes)          | (hdr_len bytes)        | (color_len B)    | (depth_len B)    |
+--------------------+------------------------+------------------+------------------+
```

JSON 头部包含真实逐帧硬件时间戳（`exposure_end_timestamp_ns`、`image_timestamp_ns`、`skeleton_timestamp_ns`、`imu_timestamp_ns`、`host_receive_timestamp_ns`、`image_sync_trigger`）、`bodies` 数组、`imu` 对象及 `color_len` / `depth_len`。当 `camera_views == "all"` 时，二进制载荷按相机顺序依次拼接（主相机固定位于偏移 `0`），JSON 头部额外提供 `payload_len` 与 `camera_views` 数组（含每台相机的 `serial`、`color_offset`、`color_len`、`depth_offset`、`depth_len`、`delta_ts_ms`、`pose_4x4`）。详细坐标系与数据结构定义请参阅 [数据结构与坐标系说明](data_structures.zh-CN.md)。

---

## 6. 客户端示例

命令行示例（见 `docker/app/client_example.py`）：

```bash
pip install websockets
python docker/app/client_example.py \
  --host 127.0.0.1 --port 8765 \
  --modalities body,color,imu \
  --mode fusion --origin-mode world \
  --resolution hd720 --fps 30 --frames 60 \
  --clock-sync-samples 8 --clock-sync-interval 0
```

自定义 Python 异步接收与解码示例可参考英文版或繁体中文版第 6.2 节（代码完全通用）。

---

## 7. 多相机融合与运维要点

- **多相机融合**：将多台 ZED 相机接在直连 USB 3.0 根端口（有独立控制器时优先分流），在 `docker/docker-compose.yml` 的 `devices:` 中取消注释或补充 `/dev/video2`、`/dev/video3` 等节点，并将 ZED360 标定文件（同机多相机使用 `INTRA PROCESS`）保存为 `docker/config/zed360_config.json`，客户端请求 `"mode": "fusion"`（可选 `"origin_mode": "primary"` 或 `"world"`）即可；本机多相机融合采用生产者-消费者采集栅栏节拍，并在 Linux 容器内自动通过 `LD_PRELOAD` 加载 `libzedskel2_cond_fix.so` 以消除 ZED SDK 5.x `ReSynchronizedQueue` 的 lost-wakeup 100 ms 停顿，稳定维持满帧 30 FPS。
- **日志与隔离检查**：`cd docker && docker compose logs -f`；执行 `docker exec pyzedskel2-service nvidia-smi -L` 可确认容器仅能访问 `ZED_GPU_ID` 指定的单张 GPU。
- **不挂载 `/dev/hidraw0` 的原因**：Linux 下官方 ZED SDK 通过 `libusb`（`/dev/bus/usb`）直接读取 IMU 并会卸载内核 `usbhid` 驱动，导致 `/dev/hidraw0` 节点消失；挂载 `/dev/bus/usb` 与 `c 189:* rmw` 即可稳定读取 IMU。
- **深度流 CPU 优化**：高速局域网下将 `"depth_encoding"` 设为 `"raw_u16"` 可省去 16 位 PNG 压缩开销，获得更稳定的 30 FPS。
- **网络安全**：在共享网络中请设置 `ZED_API_TOKEN` 或通过防火墙／VPN 限制 `ZED_PORT` 访问来源。
