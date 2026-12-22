# Docker 按需 ZED 網路服務使用手冊 (繁體中文)

[English](docker_service.en.md) | [繁體中文](docker_service.zh-TW.md) | [简体中文](docker_service.zh-CN.md)

本手冊說明如何部署、設定並調用位於 `docker/` 目錄下的常駐低功耗 ZED Docker 網路服務（基於 `pyzedskel2` 與官方 Stereolabs ZED C++ SDK 建置）。

任何外部機器或應用程式皆可透過 HTTP REST 與 WebSocket 連線，按需聲明所需的數據模態（`color`、`depth`、`body`、`imu`）與單機／多機融合模式（`single` / `fusion`）。當沒有任何客戶端連線時，服務會自動關閉相機、結束隔離的 CUDA 子進程以 100% 釋放容器顯存，並讓 ZED USB 介面進入低功耗待機。

---

## 1. 架構與低功耗休眠設計

```text
外部網路客戶端 (Python / C++ / Web)
          |  HTTP REST + WebSocket (預設 TCP 8765)
          v
+-------------------------------------------------------------+
| Docker 容器 (非 privileged，透過 cgroup 嚴格綁定單卡 GPU)     |
|                                                             |
|  1. 控制面 (FastAPI / Uvicorn)                              |
|     - 永不匯入 pyzedskel2 或初始化 CUDA                      |
|     - 計算所有活躍客戶端的模態聯集，自動降級或升級管線        |
|     - 管理閒置冷卻計時器 (預設 15 秒)                        |
|                                                             |
|  2. 隔離採集推論子進程 (multiprocessing "spawn")             |
|     - 僅於有客戶端連線 (或 /v1/wake) 時啓動                  |
|     - 執行 pyzedskel2 (官方 ZED SDK + TensorRT)              |
|     - 休眠時正常退出 -> 作業系統徹底回收 100% 容器 GPU 顯存  |
|       並釋放 USB 句柄，使相機自動進入 USB autosuspend        |
+-------------------------------------------------------------+
```

核心設計特點：
- **真正的 0 MiB 顯存休眠**：由於主控制進程不觸碰 CUDA，閒置逾時後子進程退出即可讓容器顯存歸零（**0 MiB**）、GPU 回落至閒置省電檔位（`P8`），搭配可選的 Linux udev 規則後，ZED 相機 USB 介面同步進入 `suspended` 低功耗狀態。
- **最小管線按需排程**：
  - 僅請求 `["color"]` 時，會以 `DepthMode.NONE` 開啟相機，不載入深度或骨架神經網路。
  - 若同時有多個客戶端連線，服務會取解析度、幀率、深度模式與骨架模型的聯集開啟單一硬體管線，再分別只向各客戶端轉發其所請求的模態與編碼格式。
- **模型與校正檔持久化快取**：宿主目錄 `./cache/zed-resources`（官方模型與對應 GPU 的 TensorRT `.model2_optimized-*` 引擎）與 `./cache/zed-settings`（相機出廠校正檔 `SN<序號>.conf`）掛載入容器，首次編譯後冷喚醒通常只需約 3 秒。
- **相容無頭伺服器驅動**：`docker/Dockerfile` 內建輕量級 `libnvcuvid.so.1` / `libnvidia-encode.so.1` 後備 stub，且排在系統函式庫搜尋路徑之後。宿主已安裝完整驅動時自動優先使用宿主原生庫；在未安裝影片編解碼套件的無頭計算伺服器上，無需修改宿主驅動即可正常執行 USB 即時採集、神經深度與 3D 骨架推論。
- **嚴格容器隔離與最小權限**：容器不使用 `--privileged`，運行於獨立 bridge 網路命名空間（透過 `ports` 僅轉發 `8765`，無法連到宿主 `127.0.0.1` 服務），移除全部 Linux capabilities（`cap_drop: [ALL]`），開啟 `no-new-privileges:true` 與唯讀根檔案系統（`read_only: true`），限制 `mem_limit: 8g` 與 `pids_limit: 1024`，僅透過 NVIDIA Container Toolkit 的 `device_ids` 暴露單張指定 GPU，並以 cgroup 規則限制只存取 V4L2（`81:*`）與 USB（`189:*`）。

---

## 2. 環境需求與快速部署

### 2.1 宿主環境需求 (Linux x86_64)

1. NVIDIA 顯示卡及支援 CUDA 13.0 的 Linux 驅動（對應 `docker/Dockerfile` 內的 `stereolabs/zed:5.6-*-cuda13.0-ubuntu24.04` 基底映像；若宿主驅動版本較舊，可對應調整基底映像標籤）。
2. Docker Engine + Docker Compose v2 + NVIDIA Container Toolkit（已執行 `nvidia-ctk runtime configure --runtime=docker`）。
3. 透過 USB 3.0 連接的 Stereolabs ZED 2i（或相容 ZED 相機）。

### 2.2 可選：啓用 USB 自動休眠規則

若希望相機在休眠期間自動進入 Linux USB `suspended` 低功耗待機，可於宿主安裝附帶的 udev 規則：

```bash
sudo cp docker/99-zed-powersave.rules /etc/udev/rules.d/99-zed-powersave.rules
sudo udevadm control --reload-rules
sudo udevadm trigger --subsystem-match=usb
```

### 2.3 建置與啓動

```bash
cd docker
cp .env.example .env
# 編輯 .env 設定 ZED_GPU_ID（顯卡編號如 0，或 `nvidia-smi -L` 查到的完整 GPU UUID）、
# ZED_PORT、ZED_IDLE_TIMEOUT_SEC 與可選的 ZED_API_TOKEN。

mkdir -p cache/zed-resources cache/zed-settings config
docker compose up -d --build
```

檢查容器健康狀態與待機資訊：

```bash
docker compose ps
curl -s http://127.0.0.1:8765/v1/health
curl -s http://127.0.0.1:8765/v1/status
```

於運行中容器驗證 Linux C ABI 載入：

```bash
docker exec pyzedskel2-service /opt/pyzedskel2/bin/test_abi_layout
```

> **首次 TensorRT 最佳化說明**：在該型號 GPU 上第一次啓用神經深度（`neural_light` / `neural`）或骨架模型（`accurate`）時，官方 ZED SDK 會自動下載並編譯對應的 TensorRT 引擎至 `./cache/zed-resources/`（通常一次性耗時 45–120 秒），之後每次從完全休眠冷喚醒僅需約 3 秒。

---

## 3. 環境變數說明 (`docker/.env`)

| 變數名稱 | 預設值 | 說明 |
| :--- | :--- | :--- |
| `ZED_GPU_ID` | `0` | 分配給容器的專屬 GPU。可填數字編號（如 `0`、`1`）或完整 NVIDIA UUID（從 `nvidia-smi -L` 取得，多卡主機強烈建議使用 UUID）。 |
| `ZED_BIND_HOST` | `0.0.0.0` | 宿主埠轉發綁定位址（`${ZED_BIND_HOST}:${ZED_PORT}:8765`）。可改為 `127.0.0.1` 或特定 VPN／網卡 IP 以限制存取範圍。 |
| `ZED_PORT` | `8765` | HTTP REST 與 WebSocket（`/v1/stream`）共用 TCP 埠號。 |
| `ZED_IDLE_TIMEOUT_SEC` | `15` | 最後一個客戶端斷線後的冷卻秒數，期滿後關閉相機並結束工作子進程。 |
| `ZED_API_TOKEN` | *(空)* | 選用存取驗證 Token。設定後，HTTP 請求需帶入標頭 `X-Zed-Token: <token>`，WebSocket 需帶入查詢參數 `?token=<token>` 或標頭 `X-Zed-Token`。`/v1/health` 保持免驗證供 Docker 健康檢查使用。 |

---

## 4. HTTP REST API 介面說明

基礎位址：`http://<主機>:<埠號>`（預設埠 `8765`）。

### 4.1 `GET /v1/health`

存活檢查（免 Token，不會喚醒相機）。

```json
{"ok": true}
```

### 4.2 `GET /v1/time`

輕量級四時間戳（類 NTP）對時端點，供客戶端自行決定對時時機（**不會**喚醒休眠中的相機；若設定 `ZED_API_TOKEN`，需帶入標頭 `X-Zed-Token`）。回傳時間與每幀所有時間戳（`exposure_end_timestamp_ns`、`image_timestamp_ns` 等）完全共用同一個宿主 `CLOCK_REALTIME` Unix epoch 奈秒時鐘。

選填查詢參數：`client_tx_ns`（客戶端發送時間整數奈秒，會原樣回傳）。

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

回傳服務生命週期狀態、活躍連線清單、目前管線設定、GPU 遙測資訊（`nvidia-smi`）與 Stereolabs USB 電源狀態（`sysfs`），不會喚醒處於休眠中的相機。

`state` 狀態值說明：
- `"sleeping"`：工作子進程已退出；相機關閉、容器顯存為 0 MiB、USB 可進入 `suspended`。
- `"starting"`：工作子進程已啓動，正在打開相機或載入 TensorRT 引擎。
- `"running"`：相機正常串流中。
- `"cooldown"`：已無活躍客戶端，正倒數 `cooldown_remaining_sec` 準備進入休眠。
- `"error"`：啓動失敗，詳見 `last_error`。

### 4.4 `GET /v1/devices`

於短生命週期獨立子進程中枚舉已連接的 ZED 相機清單（不讓主進程佔用 GPU 顯存）。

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

手動依指定參數預熱並喚醒相機（會保持運作直到呼叫 `POST /v1/sleep`，或直到有 WebSocket 客戶端連線並於之後斷線）。

請求 JSON（欄位皆為選填）：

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

成功回應（`200 OK`）：`{"status": "running", "camera_meta": {...}}`。

### 4.6 `POST /v1/sleep`

清除手動喚醒狀態。若目前無活躍串流客戶端，會立即結束工作子進程進入休眠，無需等待 `ZED_IDLE_TIMEOUT_SEC`。

回應：`{"active_sessions": 0, "sleep_requested": true}`。

### 4.7 `GET /v1/snapshot`

按需抓取單幀（自動註冊臨時工作階段、若休眠則喚醒相機、回傳單幀後隨即註銷並於冷卻後自動休眠）。

查詢參數：

| 參數 | 預設值 | 可選值 |
| :--- | :--- | :--- |
| `modalities` | `color,body` | 逗號分隔之 `color`、`depth`、`body`、`imu` 子集 |
| `mode` | `single` | `single` 或 `fusion` |
| `serial` | *(空)* | 選填相機序號（`fusion` 模式為指定主相機序號） |
| `camera_views` | `primary` | `primary`（僅主相機）或 `all`（融合模式下所有同步相機） |
| `origin_mode` | `primary` | `primary` 或 `world`（僅 `fusion` 模式有效） |
| `resolution` | `hd720` | `vga`、`hd720`、`hd1080`、`hd2k` |
| `depth_mode` | `neural_light` | `none`、`performance`、`quality`、`ultra`、`neural_light`、`neural`、`neural_plus` |
| `body_format` | `38` | `18`、`34`、`38` |
| `body_model` | `accurate` | `fast`、`medium`、`accurate` |
| `color_encoding` | `jpeg` | `jpeg` 或 `raw_bgrx` |
| `depth_encoding` | `png16` | `png16` 或 `raw_u16` |
| `jpeg_quality` | `85` | `10`–`100` |
| `output` | `json` | `json`（回傳幀中繼資料 + `bodies` + `imu` + `camera_meta`）、`jpeg`（主相機左目 RGB `image/jpeg`）或 `binary`（完整二進位影格，於 `camera_views=all` 時包含全部同步相機） |

---

## 5. WebSocket 即時串流協定 (`WS /v1/stream`)

端點：`ws://<主機>:<埠號>/v1/stream`（若已設定 `ZED_API_TOKEN`，則使用 `ws://<主機>:<埠號>/v1/stream?token=<token>`）。

### 5.1 連線交握與訂閱 JSON

建立連線後的 15 秒內，客戶端**必須**先發送一條 JSON 文字訊息聲明所需模態與參數：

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

| 欄位 | 預設值 | 可選值與說明 |
| :--- | :--- | :--- |
| `modalities` | `["body"]` | 必填非空列表，取自 `{"color", "depth", "body", "imu"}`。 |
| `mode` | `"single"` | `"single"`（單機）或 `"fusion"`（多機融合 `Zed2iFusionSensor`）。 |
| `serial` | `null` | 選填相機序號字串（在 `"fusion"` 模式為指定主相機序號）。 |
| `camera_views` | `"primary"` | `"primary"`（預設，僅傳送主相機 RGB／深度，與 v1.0.x 完全相容）或 `"all"`（融合模式下同步傳送所有相機的 RGB 與／或深度，並於標頭 `camera_views` 附帶各視角位元組偏移量與即時 IMU 重力校平 `pose_4x4`）。 |
| `resolution` | `"hd720"` | `"vga"`、`"hd720"`、`"hd1080"`、`"hd2k"`。 |
| `fps` | `30` | 目標相機幀率（`1`–`100`）。 |
| `depth_mode` | `"neural_light"` | `"none"`、`"performance"`、`"quality"`、`"ultra"`、`"neural_light"`、`"neural"`、`"neural_plus"`。若所有客戶端皆未請求 `depth` 與 `body`，會自動降為 `"none"`。 |
| `body_format` | `"38"` | `"18"`、`"34"`、`"38"`（官方 `BODY_18` / `BODY_34` / `BODY_38`）。 |
| `body_model` | `"accurate"` | `"fast"`、`"medium"`、`"accurate"`。 |
| `origin_mode` | `"primary"` | `"primary"`（原點設於主相機）或 `"world"`（保留 ZED360 世界原點），僅 `"fusion"` 模式有效。 |
| `rotate_180` | `false` | 單機倒裝模式（原生 `sl::FLIP_MODE::ON`）。 |
| `color_encoding` | `"jpeg"` | `"jpeg"`（3 通道 BGR JPEG 壓縮）或 `"raw_bgrx"`（未壓縮 `H x W x 4 uint8`）。 |
| `jpeg_quality` | `80` | `color_encoding == "jpeg"` 時的畫質（`10`–`100`）。 |
| `depth_encoding` | `"png16"` | `"png16"`（無損 16 位元毫米深度 PNG）或 `"raw_u16"`（未壓縮 `H x W uint16` 毫米深度，CPU 開銷更低）。 |
| `max_fps` | `30.0` | 該客戶端獨立限流上限（`0.5`–`100.0`）。 |

### 5.2 伺服器控制訊息

1. **`starting`**（JSON 文字）：收到訂閱後立即回覆，表示工作子進程正在啓動相機。
2. **`hello`**（JSON 文字）：相機進入串流後發送，附帶 `camera_views` 與 `camera_meta`（序號、解析度 `[W, H]`、`body_format`、`joint_names`、`bone_connections`、`color_intrinsics`、按序號索引之全相機 `camera_intrinsics`、`baseline_m`，融合模式另含 `camera_poses`）。
3. **`error`**（JSON 文字）：訂閱參數錯誤或相機啓動失敗時回覆並關閉連線。
4. **動態更新與 `ping`/`pong` 對時探測**：客戶端可在**任意階段**發送 `{"type": "ping", "client_tx_ns": <int>, "seq": <any>}`——包含送出訂閱 JSON 之前（不會喚醒相機）、等待相機冷啓動的 `starting` 期間，或 30 FPS 串流進行中的任意時刻。伺服器會立即回覆：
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
   （`client_tx_ns` 與 `seq` 皆為選填，仍完全相容舊版 `{"type": "ping"}`。）訂閱後亦可隨時發送部分訂閱欄位（例如 `{"modalities": ["body"], "max_fps": 15}`）動態切換模態與幀率，無需重連。

### 5.3 客戶端主導的時鐘同步（統一客戶端時間戳）

伺服器**絕不改寫**每幀的原始時間戳（`exposure_end_timestamp_ns`、`image_timestamp_ns`、`skeleton_timestamp_ns`、`imu_timestamp_ns`、`host_receive_timestamp_ns` 始終保留服務端的真實 Unix 奈秒），也不會主動推送偏移量。客戶端可完全自主決定何時透過 `GET /v1/time` 或 WebSocket `ping` 更新時間差，並依以下四時間戳公式於本機換算：

1. 客戶端記錄發送時刻 `t1`（`client_tx_ns`，可用本機牆上時鐘 `time.time_ns()` 或本機單調時鐘 `time.monotonic_ns()`）並發出探測。
2. 伺服器於收到瞬間記錄 `t2 = server_rx_ns`，並在寫出回覆前（於 WebSocket 發送鎖內，確保影像幀排隊耗時被計入 `t3 - t2`）記錄 `t3 = server_tx_ns`。
3. 客戶端於收到回覆瞬間記錄 `t4`，計算：
   ```text
   rtt_ns       = (t4 - t1) - (t3 - t2)
   offset_ns    = ((t2 - t1) + (t3 - t4)) // 2    # 服務端時鐘 - 客戶端時鐘
   client_ts_ns = server_ts_ns - offset_ns        # 對稱路徑下誤差上界 <= rtt_ns / 2
   ```
4. 建議在開始接收前或需要刷新時連續探測 8–16 次，取其中往返延遲（`rtt_ns`）最小的 3 筆偏移量取整數中位數，以排除單次網路抖動。`docker/app/client_example.py` 內附零外部依賴的 `ClockSync` 與 `sync_clock_http` 參考實作；長時間連線亦可比對 `server_monotonic_ns` 與 `server_rx_ns` 的差值變化來偵測宿主校時跳變。

### 5.4 影格封包格式（文字幀 vs 二進位幀）

- **純結構化數據客戶端**（`modalities` 僅包含 `body` 與／或 `imu`，不含 `color` 與 `depth`）：
  每幀以 **WebSocket Text 訊息**傳送單一 UTF-8 JSON 物件（即標頭本身）。
- **含影像／深度客戶端**（`modalities` 包含 `color` 與／或 `depth`）：
  每幀以 **WebSocket Binary 訊息**封包，結構如下：

```text
+--------------------+------------------------+------------------+------------------+
| uint32_le hdr_len  | UTF-8 JSON 標頭        | color_bytes      | depth_bytes      |
| (4 bytes)          | (hdr_len bytes)        | (color_len B)    | (depth_len B)    |
+--------------------+------------------------+------------------+------------------+
```

JSON 標頭內含 `color_len` 與 `depth_len`（單位為位元組；未請求該模態時為 `0`）。

當 `camera_views == "all"`（融合模式下同時串流多台相機的 RGB／深度）時：
- 二進位載荷依相機順序串接各台相機的 `(color_bytes, depth_bytes)`，主相機固定排於第 0 位，因此起始偏移 `0` 仍對應主相機的 `color_len` 與 `depth_len`。
- JSON 標頭額外附帶 `payload_len` 與 `camera_views` 陣列，每筆包含 `serial`、`is_primary`、`is_present`、`width`、`height`、`exposure_end_timestamp_ns`、`image_timestamp_ns`、`delta_ts_ms`、即時 IMU 重力校平之 `pose_4x4`（ZED `LEFT_HANDED_Y_UP` 下的 `T_origin_cam`），以及相對於 `4 + hdr_len` 的位元組切片欄位 `color_offset`、`color_len`、`color_encoding`、`depth_offset`、`depth_len`、`depth_encoding`。
- 當 `camera_views == "primary"`（預設值）時，影格標頭不含 `camera_views`，格式與 v1.0.x 完全一致。

### 5.5 標頭主要欄位

- **真實硬體時間戳（奈秒）**：`exposure_end_timestamp_ns`（推薦曝光結束時間戳）、`image_timestamp_ns`、`skeleton_timestamp_ns`、`imu_timestamp_ns`、`host_receive_timestamp_ns`、`image_sync_trigger`。詳細定義、座標軸方向與關節索引請見 [數據結構與座標系說明](data_structures.zh-TW.md)。
- **效能與同步資訊**：`frame_seq`、`width`、`height`、`sensor_fps`、`skeleton_fps`、`skeleton_infer_ms`（融合模式另含 `mean_camera_fused`、`mean_stdev_between_camera_ms`）。
- **`bodies`**（請求 `body` 時附帶）：每個偵測人體含 `tracking_id`、`is_tracked`、`confidence`、`action_state`、`root_pos`、`root_vel`、`global_root_orientation`、`bbox_2d`、`joint_positions`、`joint_orientations`、`joint_confidences`、`joint_tracking_states`、`joint_color_uv`。
- **`imu`**（請求 `imu` 時附帶）：含 `valid`、`linear_accel`、`angular_vel`、`orientation`、`up_vector`。

---

## 6. 客戶端範例

### 6.1 內建命令列測試客戶端

```bash
pip install websockets
python docker/app/client_example.py \
  --host 127.0.0.1 --port 8765 \
  --modalities body,color,imu \
  --mode fusion --origin-mode world \
  --resolution hd720 --fps 30 --frames 60 \
  --clock-sync-samples 8 --clock-sync-interval 0
```

- `--clock-sync-samples N`（預設 `8`）：於送出訂閱前執行 `N` 次安靜的 `ping`/`pong` 探測，並同時印出原始 `exp_end_ns` 與換算後的 `client_exp_end_ns`（設為 `0` 可關閉）。
- `--clock-sync-interval SEC`（預設 `0`）：串流期間每隔 `SEC` 秒自動重新探測更新時間差（`0` 表示僅啓動時同步一次）。
- `--clock-sync-clock wall|monotonic`（預設 `wall`）：決定要對齊至客戶端 Unix 牆上時鐘（`time.time_ns`）或單調時鐘（`time.monotonic_ns`）。
- 其他 Python 程式亦可直接從 `docker/app/client_example.py` 匯入 `ClockSync` 與 `sync_clock_http`（僅依賴標準函式庫）。

### 6.2 自訂 Python 非同步接收程式（同時解碼 RGB、深度與 3D 骨架）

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

## 7. 多相機融合設定

1. 將多台 ZED 相機接於直連 USB 3.0 根連接埠（若主機板具備獨立控制器則優先分流），並在 `docker/docker-compose.yml` 的 `devices:` 下取消註解或補上對應節點（例如 `/dev/video2:/dev/video2`、`/dev/video3:/dev/video3`）。
2. 將 ZED360 標定完成的外參檔案（同機多相機使用 `INTRA PROCESS` 模式）放至 `docker/config/zed360_config.json`。
3. 執行 `docker compose up -d` 重新掛載設定，客戶端訂閱時指定 `"mode": "fusion"`（可選 `"origin_mode": "primary"` 或 `"world"`）即可啟用官方融合骨架。本機多相機 `INTRA_PROCESS` 融合採用生產者-消費者採集柵欄節拍，並於 Linux 容器內自動透過 `LD_PRELOAD` 載入 `libzedskel2_cond_fix.so` 以消除 ZED SDK 5.x `ReSynchronizedQueue` 的 lost-wakeup 100 ms 停頓，可穩定維持滿幀 30 FPS 與平滑幀間隔。

---

## 8. 維運與排錯

- **檢視日誌**：`cd docker && docker compose logs -f`
- **驗證容器內 GPU 隔離**：`docker exec pyzedskel2-service nvidia-smi -L` 應只列出 `ZED_GPU_ID` 指定的單張顯卡。
- **為何不掛載 `/dev/hidraw0`**：Linux 版官方 ZED SDK 透過 `libusb`（`/dev/bus/usb`）直接通訊 IMU，開啟時會卸載核心 `usbhid` 驅動並使 `/dev/hidraw0` 消失；因此只需掛載 `/dev/bus/usb` 並搭配 `c 189:* rmw` 即可穩定讀取 IMU。
- **深度串流 CPU 佔用優化**：預設 `depth_encoding: "png16"` 會以 CPU 壓縮 16 位元深度圖以節省頻寬；若於高速區網使用並追求完整 30 FPS，改傳 `"depth_encoding": "raw_u16"` 可大幅降低 CPU 負荷。
- **網路安全建議**：在共享網段部署時，請設定 `ZED_API_TOKEN` 或以防火牆／VPN 限制 `ZED_PORT` 的存取來源。
