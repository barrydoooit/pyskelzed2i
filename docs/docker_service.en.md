# Docker On-Demand ZED Network Service Manual (English)

[English](docker_service.en.md) | [繁體中文](docker_service.zh-TW.md) | [简体中文](docker_service.zh-CN.md)

This manual describes how to deploy, configure, and consume the always-on, low-idle-power Dockerized network service (`docker/`) built on `pyzedskel2` and the official Stereolabs ZED C++ SDK.

External applications on any machine over the network interact with the service over HTTP REST and WebSocket, declaring which modalities (`color`, `depth`, `body`, `imu`) and capture mode (`single` or `fusion`) they need. When no clients are connected, the service automatically closes the camera, terminates its isolated CUDA worker process to release 100% of container GPU VRAM, and lets the ZED USB interfaces drop into low-power standby.

---

## 1. Architecture & Idle Power Design

```text
External Network Clients (Python / C++ / Web)
          |  HTTP REST + WebSocket (default TCP 8765)
          v
+-------------------------------------------------------------+
| Docker Container (non-privileged, GPU-pinned via cgroup)    |
|                                                             |
|  1. Control Plane (FastAPI / Uvicorn)                       |
|     - Never imports pyzedskel2 or initializes CUDA          |
|     - Computes union of active client modality requests     |
|     - Manages idle cooldown timer (default 15 s)            |
|                                                             |
|  2. Ephemeral Camera Worker (multiprocessing "spawn")       |
|     - Spawned only when >= 1 client connects (or /v1/wake)  |
|     - Runs pyzedskel2 (official ZED SDK + TensorRT)         |
|     - Exits cleanly on sleep -> OS reclaims 100% GPU VRAM   |
|       and releases USB handles (USB runtime autosuspend)    |
+-------------------------------------------------------------+
```

Key design properties:
- **True zero-VRAM sleep**: Because the control plane never loads CUDA, exiting the `spawn` worker returns container GPU memory usage to **0 MiB**, allows the GPU to drop to its idle P-state (`P8`), and allows Linux USB runtime power management to suspend the ZED camera (`suspended`) when the optional udev rule is installed.
- **Minimal-pipeline modality negotiation**:
  - A client requesting only `["color"]` wakes the camera with `DepthMode.NONE` (no neural depth or skeleton inference).
  - Adding a `["body"]` or `["depth"]` client upgrades the active pipeline to the union of requested resolutions, frame rates, depth modes, and body models, then fans frames out to each client with only the modalities and encodings that client asked for.
- **Persistent model & calibration cache**: Host directories `./cache/zed-resources` (downloaded official models + GPU-specific TensorRT `.model2_optimized-*` engines) and `./cache/zed-settings` (camera factory calibration `SN<serial>.conf`) are bind-mounted into the container so cold wake after the first run typically takes ~3 seconds.
- **Headless server compatibility**: The multi-stage `docker/Dockerfile` compiles minimal fallback stubs for `libnvcuvid.so.1` and `libnvidia-encode.so.1` placed *after* system library directories in `LD_LIBRARY_PATH`. Real host NVDEC/NVENC libraries take precedence when installed; headless compute hosts without video decode/encode driver packages still run live USB ZED capture, neural depth, and 3D skeleton inference cleanly without modifying host drivers.
- **Strict containment & GPU isolation**: The container never uses `--privileged`, runs in its own isolated bridge network (`ports: 8765:8765`, blocking access to host `127.0.0.1` services), drops all Linux capabilities (`cap_drop: [ALL]`), enables `no-new-privileges:true` and `read_only: true`, enforces `mem_limit: 8g` and `pids_limit: 1024`, restricts GPU visibility via NVIDIA Container Toolkit (`device_ids`), and limits device cgroups strictly to V4L2 (`81:*`) and USB (`189:*`).

---

## 2. Prerequisites & Quickstart

### 2.1 Host Prerequisites (Linux x86_64)

1. NVIDIA GPU with up-to-date Linux NVIDIA driver compatible with CUDA 13.0 (matching the `stereolabs/zed:5.6-*-cuda13.0-ubuntu24.04` base images in `docker/Dockerfile`; adjust the base image tag if your host uses an older CUDA driver).
2. Docker Engine + Docker Compose v2 + NVIDIA Container Toolkit (`nvidia-ctk runtime configure --runtime=docker`).
3. Stereolabs ZED 2i (or compatible ZED camera) connected via USB 3.0.

### 2.2 Optional: Enable USB Runtime Autosuspend

To let the ZED camera enter low-power USB `suspended` mode automatically whenever the Docker service sleeps:

```bash
sudo cp docker/99-zed-powersave.rules /etc/udev/rules.d/99-zed-powersave.rules
sudo udevadm control --reload-rules
sudo udevadm trigger --subsystem-match=usb
```

### 2.3 Build & Start

```bash
cd docker
cp .env.example .env
# Edit .env to set ZED_GPU_ID (index such as 0, or full GPU UUID from `nvidia-smi -L`),
# ZED_PORT, ZED_IDLE_TIMEOUT_SEC, and optional ZED_API_TOKEN.

mkdir -p cache/zed-resources cache/zed-settings config
docker compose up -d --build
```

Verify the container health and idle state:

```bash
docker compose ps
curl -s http://127.0.0.1:8765/v1/health
curl -s http://127.0.0.1:8765/v1/status
```

Verify C ABI loading inside the live container:

```bash
docker exec pyzedskel2-service /opt/pyzedskel2/bin/test_abi_layout
```

> **First-run TensorRT optimization**: The very first time a neural depth (`neural_light` / `neural`) or body tracking (`accurate`) model runs on a given GPU model, the official ZED SDK downloads and compiles a TensorRT engine into `./cache/zed-resources/` (typically 45–120 seconds once). Subsequent cold wakes reuse the cached engine in ~3 seconds.

---

## 3. Configuration Reference (`docker/.env`)

| Variable | Default | Description |
| :--- | :--- | :--- |
| `ZED_GPU_ID` | `0` | GPU assigned exclusively to the container. Accepts either a numeric index (`0`, `1`) or a full NVIDIA UUID (`GPU-xxxxxxxx-...` from `nvidia-smi -L`, recommended on multi-GPU hosts). |
| `ZED_BIND_HOST` | `0.0.0.0` | Host interface address bound by `ports` (`${ZED_BIND_HOST}:${ZED_PORT}:8765`). Set to `127.0.0.1` or a specific VPN/LAN IP to restrict exposure. |
| `ZED_PORT` | `8765` | TCP port for both HTTP REST and WebSocket (`/v1/stream`). |
| `ZED_IDLE_TIMEOUT_SEC` | `15` | Cooldown seconds after the last client disconnects before closing the camera and exiting the worker process. |
| `ZED_API_TOKEN` | *(empty)* | Optional shared secret token. When non-empty, HTTP requests must pass header `X-Zed-Token: <token>` and WebSocket clients must pass `?token=<token>` or header `X-Zed-Token`. `/v1/health` remains unauthenticated for Docker healthchecks. |

---

## 4. HTTP REST API Reference

Base URL: `http://<host>:<port>` (default port `8765`).

### 4.1 `GET /v1/health`

Lightweight liveness probe (no auth required, does not wake the camera).

```json
{"ok": true}
```

### 4.2 `GET /v1/time`

Lightweight 4-timestamp clock probe for client-driven timestamp alignment (does **not** wake a sleeping camera; requires `X-Zed-Token` when `ZED_API_TOKEN` is set). Uses the exact same host `CLOCK_REALTIME` Unix epoch nanosecond clock as every frame timestamp (`exposure_end_timestamp_ns`, `image_timestamp_ns`, etc.).

Optional query parameter: `client_tx_ns` (integer client send timestamp in nanoseconds, echoed back verbatim).

```json
{
  "type": "time",
  "client_tx_ns": 1797600000123456789,
  "server_rx_ns": 1797600000125100000,
  "server_tx_ns": 1797600000125120000,
  "server_monotonic_ns": 84512345678901
}
```

### 4.3 `GET /v1/status`

Returns daemon lifecycle state, active sessions, current pipeline profile, GPU telemetry (`nvidia-smi`), and Stereolabs USB power status (`sysfs`) without waking a sleeping camera.

Possible `state` values:
- `"sleeping"`: Worker exited; camera closed, 0 MiB container GPU VRAM, USB eligible for `suspended`.
- `"starting"`: Worker spawned and initializing ZED camera / TensorRT engines.
- `"running"`: Camera streaming actively to one or more sessions (or manual wake).
- `"cooldown"`: Zero active sessions; counting down `cooldown_remaining_sec` toward `"sleeping"`.
- `"error"`: Startup failed; see `last_error`.

Example response while idle:

```json
{
  "state": "sleeping",
  "last_error": null,
  "worker_pid": null,
  "uptime_sec": 312.4,
  "idle_timeout_sec": 15.0,
  "cooldown_remaining_sec": null,
  "active_session_count": 0,
  "sessions": [],
  "active_profile": null,
  "camera_meta": null,
  "live_fps": 0.0,
  "total_frames": 120,
  "gpu": {
    "name": "NVIDIA RTX ...",
    "uuid": "GPU-...",
    "memory_used_mib": 2.0,
    "memory_total_mib": 24576.0,
    "gpu_util_pct": 0.0,
    "pstate": "P8",
    "temperature_c": 36.0,
    "power_draw_w": 25.0
  },
  "usb_devices": [
    {
      "bus_path": "2-4.1",
      "vid_pid": "2b03:f880",
      "product": "ZED 2i",
      "power_control": "auto",
      "runtime_status": "suspended"
    }
  ]
}
```

### 4.4 `GET /v1/devices`

Enumerates attached ZED cameras inside an isolated one-shot child process (so the control plane still keeps 0 MiB GPU VRAM).

```json
{
  "sdk_version": "5.6.1",
  "devices": [
    {
      "id": 0,
      "serial": "12345678",
      "model_name": "ZED 2i",
      "camera_state": 0,
      "path": "/dev/video0"
    }
  ]
}
```

### 4.5 `POST /v1/wake`

Manually pre-warms the camera with a specified profile (remains awake until `POST /v1/sleep` or until a WebSocket session connects and later disconnects).

Request body (all fields optional):

```json
{
  "modalities": ["color", "body"],
  "mode": "single",
  "serial": null,
  "camera_views": "primary",
  "resolution": "hd720",
  "fps": 30,
  "depth_mode": "neural_light",
  "body_format": "38",
  "body_model": "accurate",
  "origin_mode": "primary",
  "rotate_180": false,
  "detection_confidence_threshold": 60.0,
  "depth_max_m": 6.5
}
```

Response (`200 OK`): `{"status": "running", "camera_meta": {...}}`.

### 4.6 `POST /v1/sleep`

Clears any manual wake request. If zero streaming sessions are connected, triggers immediate shutdown of the worker process without waiting for `ZED_IDLE_TIMEOUT_SEC`.

Response: `{"active_sessions": 0, "sleep_requested": true}`.

### 4.7 `GET /v1/snapshot`

On-demand single-frame capture (registers a temporary session, wakes the camera if sleeping, returns one frame, and unregisters so the camera sleeps again after cooldown).

Query parameters:

| Parameter | Default | Values |
| :--- | :--- | :--- |
| `modalities` | `color,body` | Comma-separated subset of `color`, `depth`, `body`, `imu` |
| `mode` | `single` | `single` or `fusion` |
| `serial` | *(empty)* | Optional camera serial (or primary camera serial in `fusion` mode) |
| `camera_views` | `primary` | `primary` (primary camera only) or `all` (all synchronized cameras in `fusion` mode) |
| `origin_mode` | `primary` | `primary` or `world` (used in `fusion` mode) |
| `resolution` | `hd720` | `vga`, `hd720`, `hd1080`, `hd2k` |
| `depth_mode` | `neural_light` | `none`, `performance`, `quality`, `ultra`, `neural_light`, `neural`, `neural_plus` |
| `body_format` | `38` | `18`, `34`, `38` |
| `body_model` | `accurate` | `fast`, `medium`, `accurate` |
| `color_encoding` | `jpeg` | `jpeg` or `raw_bgrx` |
| `depth_encoding` | `png16` | `png16` or `raw_u16` |
| `jpeg_quality` | `85` | `10`–`100` |
| `output` | `json` | `json` (frame metadata + `bodies` + `imu` + `camera_meta`), `jpeg` (primary rectified left RGB `image/jpeg`), or `binary` (full packed binary frame, including all synchronized cameras when `camera_views=all`) |

---

## 5. WebSocket Streaming Protocol (`WS /v1/stream`)

Endpoint: `ws://<host>:<port>/v1/stream` (or `ws://<host>:<port>/v1/stream?token=<token>` when `ZED_API_TOKEN` is set).

### 5.1 Connection Handshake & Subscription JSON

Immediately after opening the WebSocket (within 15 seconds), the client MUST send one JSON text message declaring its requested modalities and parameters:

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

| Field | Default | Allowed Values & Notes |
| :--- | :--- | :--- |
| `modalities` | `["body"]` | Non-empty list from `{"color", "depth", "body", "imu"}`. |
| `mode` | `"single"` | `"single"` or `"fusion"` (multi-camera `Zed2iFusionSensor`). |
| `serial` | `null` | Optional camera serial string (or primary camera serial in `"fusion"` mode). |
| `camera_views` | `"primary"` | `"primary"` (default, primary camera RGB/Depth only — wire-compatible with v1.0.x) or `"all"` (stream synchronized RGB and/or Depth from every camera in `"fusion"` mode, with per-camera byte offsets and live IMU-leveled `pose_4x4` in `header["camera_views"]`). |
| `resolution` | `"hd720"` | `"vga"`, `"hd720"`, `"hd1080"`, `"hd2k"`. |
| `fps` | `30` | Target camera frame rate (`1`–`100`). |
| `depth_mode` | `"neural_light"` | `"none"`, `"performance"`, `"quality"`, `"ultra"`, `"neural_light"`, `"neural"`, `"neural_plus"`. Automatically forced to `"none"` if no active client requests `depth` or `body`. |
| `body_format` | `"38"` | `"18"`, `"34"`, `"38"` (official `BODY_18` / `BODY_34` / `BODY_38`). |
| `body_model` | `"accurate"` | `"fast"`, `"medium"`, `"accurate"`. |
| `origin_mode` | `"primary"` | `"primary"` (origin at primary camera) or `"world"` (ZED360 world origin), used in `"fusion"` mode. |
| `rotate_180` | `false` | Native 180-degree camera flip (`sl::FLIP_MODE::ON`) in single mode. |
| `color_encoding` | `"jpeg"` | `"jpeg"` (compressed 3-channel BGR JPEG) or `"raw_bgrx"` (uncompressed `H x W x 4 uint8`). |
| `jpeg_quality` | `80` | `10`–`100` when `color_encoding == "jpeg"`. |
| `depth_encoding` | `"png16"` | `"png16"` (lossless 16-bit PNG in millimeters) or `"raw_u16"` (uncompressed `H x W uint16` in millimeters, lower CPU overhead). |
| `max_fps` | `30.0` | Per-client frame rate throttle (`0.5`–`100.0`). |

### 5.2 Server Control Messages

1. **`starting`** (text JSON): Sent immediately upon subscription while the worker opens the camera:
   ```json
   {"type": "starting", "session_id": "ws-a1b2c3d4e5", "modalities": ["body", "color", "imu"]}
   ```
2. **`hello`** (text JSON): Sent once the camera is streaming. Includes `camera_views` and `camera_meta` (serials, resolution `[W, H]`, `body_format`, `joint_names`, `bone_connections`, `color_intrinsics`, per-camera `camera_intrinsics` map keyed by serial, `baseline_m`, and `camera_poses` in fusion mode).
3. **`error`** (text JSON): Sent if subscription validation or camera startup fails, followed by WebSocket close.
4. **Mid-stream control & `ping`/`pong` clock probes**: The client may send `{"type": "ping", "client_tx_ns": <int>, "seq": <any>}` at **any** phase — before sending the subscription JSON (without waking the camera), during `starting` while the camera warms up, or at any time during active streaming. The server replies immediately with:
   ```json
   {
     "type": "pong",
     "client_tx_ns": 1797600000123456789,
     "seq": 1,
     "server_rx_ns": 1797600000125100000,
     "server_tx_ns": 1797600000125140000,
     "server_monotonic_ns": 84512345678901
   }
   ```
   (`client_tx_ns` and `seq` are optional; plain `{"type": "ping"}` remains supported.) The client may also send any subset of subscription fields (e.g. `{"modalities": ["body"], "max_fps": 15}`) after subscribing to update its subscription dynamically without reconnecting.

### 5.3 Client-Driven Clock Synchronization

The service never mutates raw frame timestamps (`exposure_end_timestamp_ns`, `image_timestamp_ns`, `skeleton_timestamp_ns`, `imu_timestamp_ns`, `host_receive_timestamp_ns`) and never pushes unsolicited offsets. All frame timestamps stay in the server's authentic `CLOCK_REALTIME` Unix epoch nanosecond domain, while each client decides when to probe (`GET /v1/time` or WebSocket `ping`) and how to convert timestamps locally:

1. Client records `t1` (`client_tx_ns`, using either `time.time_ns()` for client wall clock or `time.monotonic_ns()` for client monotonic clock) and sends `ping` (or `GET /v1/time?client_tx_ns=<t1>`).
2. Server records `t2 = server_rx_ns` immediately on receipt and `t3 = server_tx_ns` immediately before writing the response (inside the WebSocket send lock so any frame flush queueing is accounted for in `t3 - t2`).
3. Client records `t4` immediately upon receiving `pong` (or the HTTP response) and computes:
   ```text
   rtt_ns       = (t4 - t1) - (t3 - t2)
   offset_ns    = ((t2 - t1) + (t3 - t4)) // 2    # server_clock - client_clock
   client_ts_ns = server_ts_ns - offset_ns        # error bound <= rtt_ns / 2 (symmetric path)
   ```
4. For sub-millisecond accuracy on LAN/VPN links, send a short burst of 8–16 probes and take the integer median of the 3 lowest-RTT samples (rejecting asymmetric network jitter spikes). Use `ClockSync` and `sync_clock_http` in `docker/app/client_example.py` as a zero-dependency reference implementation; check `server_monotonic_ns` delta against `server_rx_ns` delta if you want to detect server wall-clock steps on long-running sessions.

### 5.4 Frame Wire Format (Text vs Binary)

- **Metadata-only clients** (`modalities` contains only `body` and/or `imu`, no `color` and no `depth`):
  Each frame arrives as a **WebSocket Text message** containing a single UTF-8 JSON object (`header`).
- **Image/Depth clients** (`modalities` includes `color` and/or `depth`):
  Each frame arrives as a **WebSocket Binary message** with the following packed layout:

```text
+--------------------+------------------------+------------------+------------------+
| uint32_le hdr_len  | UTF-8 JSON header      | color_bytes      | depth_bytes      |
| (4 bytes)          | (hdr_len bytes)        | (color_len B)    | (depth_len B)    |
+--------------------+------------------------+------------------+------------------+
```

`color_len` and `depth_len` are integer fields inside the JSON header (`0` if that modality was not requested by this client).

When `camera_views == "all"` (synchronized multi-camera RGB/Depth in `"fusion"` mode):
- The binary payload concatenates each camera's `(color_bytes, depth_bytes)` sequentially, placing the primary camera first so byte offset `0` still holds the primary camera's `color_len` and `depth_len`.
- The JSON header adds `"payload_len"` and `"camera_views": [...]`, where each entry carries `"serial"`, `"is_primary"`, `"is_present"`, `"width"`, `"height"`, `"exposure_end_timestamp_ns"`, `"image_timestamp_ns"`, `"delta_ts_ms"`, live IMU-leveled `"pose_4x4"` (`T_origin_cam` in ZED `LEFT_HANDED_Y_UP`), and byte-slice descriptors `"color_offset"`, `"color_len"`, `"color_encoding"`, `"depth_offset"`, `"depth_len"`, `"depth_encoding"` relative to `4 + hdr_len`.
- When `camera_views == "primary"` (the default), `"camera_views"` is omitted from frame headers and the binary layout is identical to v1.0.x.

### 5.5 Frame Header JSON Schema

```json
{
  "type": "frame",
  "frame_seq": 42,
  "width": 1280,
  "height": 720,
  "sensor_fps": 30.0,
  "skeleton_fps": 30.0,
  "skeleton_infer_ms": 4.2,
  "exposure_end_timestamp_ns": 1797549569864924636,
  "image_timestamp_ns": 1797549569871120000,
  "skeleton_timestamp_ns": 1797549569871120000,
  "imu_timestamp_ns": 1797549569858729272,
  "host_receive_timestamp_ns": 1797549569878500000,
  "image_sync_trigger": true,
  "modalities": ["body", "color", "imu"],
  "color_encoding": "jpeg",
  "color_len": 126660,
  "depth_len": 0,
  "bodies": [
    {
      "tracking_id": 0,
      "is_tracked": true,
      "confidence": 88.5,
      "action_state": 0,
      "root_pos": [0.1234, -0.0512, 2.3410],
      "root_vel": [0.0012, -0.0005, 0.0021],
      "global_root_orientation": [0.0, 0.0, 0.0, 1.0],
      "bbox_2d": [410.0, 120.0, 790.0, 690.0],
      "joint_positions": [[0.12, -0.05, 2.34], "..."],
      "joint_orientations": [[0.0, 0.0, 0.0, 1.0], "..."],
      "joint_confidences": [91.2, "..."],
      "joint_tracking_states": [2, "..."],
      "joint_color_uv": [[620.5, 365.0], "..."]
    }
  ],
  "imu": {
    "valid": true,
    "linear_accel": [0.02, 9.81, -0.05],
    "angular_vel": [0.0, 0.0, 0.0],
    "orientation": [0.0, 0.0, 0.0, 1.0],
    "up_vector": [0.0, 1.0, 0.0]
  }
}
```

- All timestamps are real per-frame hardware/host nanoseconds reported directly by `pyzedskel2` (see [Data Structures & Coordinate Reference](data_structures.en.md) for exact definitions of `exposure_end_timestamp_ns`, coordinate axes, and joint indices).
- In `"fusion"` mode, the header also includes `mean_camera_fused` and `mean_stdev_between_camera_ms`.

---

## 6. Client Examples

### 6.1 Built-in CLI Example

```bash
pip install websockets
python docker/app/client_example.py \
  --host 127.0.0.1 --port 8765 \
  --modalities body,color,imu \
  --mode fusion --origin-mode world \
  --resolution hd720 --fps 30 --frames 60 \
  --clock-sync-samples 8 --clock-sync-interval 0
```

- `--clock-sync-samples N` (default `8`): Runs a quiet pre-subscription `ping`/`pong` burst and prints both raw `exp_end_ns` and converted `client_exp_end_ns` (`0` disables clock sync).
- `--clock-sync-interval SEC` (default `0`): Optionally triggers periodic mid-stream refresh bursts every `SEC` seconds.
- `--clock-sync-clock wall|monotonic` (default `wall`): Chooses whether `client_exp_end_ns` aligns to client Unix wall time (`time.time_ns`) or monotonic time (`time.monotonic_ns`).
- Standalone Python scripts can also import `ClockSync` and `sync_clock_http` directly from `docker/app/client_example.py` (standard library only).

### 6.2 Custom Python Client (Decoding RGB + Depth + 3D Skeletons)

```python
import asyncio
import json
import struct
import cv2
import numpy as np
import websockets


async def consume(host: str = "127.0.0.1", port: int = 8765, token: str = "") -> None:
    url = f"ws://{host}:{port}/v1/stream"
    headers = {"X-Zed-Token": token} if token else None
    async with websockets.connect(url, max_size=32 * 1024 * 1024, compression=None, additional_headers=headers) as ws:
        await ws.send(json.dumps({
            "client_id": "custom-consumer",
            "modalities": ["body", "color", "depth"],
            "resolution": "hd720",
            "fps": 30,
            "depth_mode": "neural_light",
            "body_format": "38",
            "body_model": "accurate",
            "color_encoding": "jpeg",
            "depth_encoding": "raw_u16",
        }))
        while True:
            msg = await ws.recv()
            if isinstance(msg, str):
                obj = json.loads(msg)
                if obj.get("type") == "hello":
                    print("Connected:", obj["camera_meta"]["serial"], obj["camera_meta"]["resolution"])
                elif obj.get("type") == "error":
                    raise RuntimeError(obj["detail"])
                continue

            hdr_len = struct.unpack("<I", msg[:4])[0]
            hdr = json.loads(msg[4 : 4 + hdr_len].decode("utf-8"))
            offset = 4 + hdr_len
            c_len = hdr.get("color_len", 0)
            d_len = hdr.get("depth_len", 0)

            bgr = None
            if c_len > 0:
                buf = np.frombuffer(msg[offset : offset + c_len], dtype=np.uint8)
                bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            offset += c_len

            depth_mm = None
            if d_len > 0:
                if hdr.get("depth_encoding") == "raw_u16":
                    depth_mm = np.frombuffer(msg[offset : offset + d_len], dtype=np.uint16).reshape(
                        hdr["height"], hdr["width"]
                    )
                else:
                    buf = np.frombuffer(msg[offset : offset + d_len], dtype=np.uint8)
                    depth_mm = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)

            bodies = hdr.get("bodies", [])
            print(
                f"seq={hdr['frame_seq']} exp_end_ns={hdr['exposure_end_timestamp_ns']} "
                f"bodies={len(bodies)} rgb={None if bgr is None else bgr.shape} "
                f"depth={None if depth_mm is None else depth_mm.shape}"
            )


asyncio.run(consume())
```

---

## 7. Multi-Camera Fusion Setup

1. Attach additional ZED cameras via direct USB 3.0 root ports (or separate xHCI controllers when available) and uncomment/add their V4L2 device nodes (e.g. `/dev/video2:/dev/video2`, `/dev/video3:/dev/video3`) under `devices:` in `docker/docker-compose.yml`.
2. Export a calibrated ZED360 JSON configuration file (using `INTRA PROCESS` communication for cameras on the same host) and save it as `docker/config/zed360_config.json`.
3. Recreate the container (`docker compose up -d`), then connect clients with `"mode": "fusion"` (and `"origin_mode": "primary"` or `"world"`). Local multi-camera `INTRA_PROCESS` fusion uses producer-consumer grab barrier pacing plus the bundled Linux `libzedskel2_cond_fix.so` (`LD_PRELOAD`) guard against the ZED SDK 5.x `ReSynchronizedQueue` lost-wakeup stall, maintaining steady 30 FPS without periodic 100 ms frame-gap spikes.

---

## 8. Operations & Troubleshooting

- **Check service logs**: `cd docker && docker compose logs -f`
- **Verify GPU isolation inside container**: `docker exec pyzedskel2-service nvidia-smi -L` should list only the single GPU specified in `ZED_GPU_ID`.
- **Why `/dev/hidraw*` is not listed under `devices:`**: On Linux, the official ZED SDK opens the camera's HID/IMU interface via `libusb` (`/dev/bus/usb`), which detaches the kernel `usbhid` driver and removes `/dev/hidraw0`. Mounting `/dev/bus/usb` with cgroup rule `c 189:* rmw` provides stable IMU access across restarts.
- **High CPU when streaming `depth`**: Default `depth_encoding: "png16"` compresses 16-bit depth frames on CPU to save network bandwidth. On gigabit/local links, set `"depth_encoding": "raw_u16"` for full 30 FPS with minimal CPU overhead.
- **Network security**: Always set `ZED_API_TOKEN` or place TCP `ZED_PORT` behind a host firewall / VPN when running on shared networks.
