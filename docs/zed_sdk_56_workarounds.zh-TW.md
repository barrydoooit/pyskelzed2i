# 官方 Stereolabs ZED SDK 5.6 相容性修補與繞過日誌

[English](zed_sdk_56_workarounds.en.md) | [繁體中文](zed_sdk_56_workarounds.zh-TW.md) | [简体中文](zed_sdk_56_workarounds.zh-CN.md)

本文件記錄 `pyzedskel2` 針對 **Stereolabs 官方 ZED SDK 5.x（實測版本為 Linux x86_64 / CUDA 13.0 上的 ZED SDK 5.6.1）** 上游缺陷或執行期行為所做的相容性修補與繞過措施。所有修補皆保持 100% 使用官方原版 `sl::Camera` 與 `sl::Fusion` 管線，未以自製演算法替代官方深度或骨架融合。

每條紀錄均列出故障現象、已驗證之官方根因、本倉庫的修補作法、實測數據，以及未來升級新版 ZED SDK 時評估移除該修補的條件。

---

## 1. `sl::Fusion` 同機 `INTRA_PROCESS` 100 ms 漏接喚醒與同步死鎖（`v1.0.1` / `v1.0.2`）

- **影響版本**：Stereolabs ZED SDK 5.6.1（Linux x86_64，`libsl_zed.so`），多相機 `COMM_TYPE::INTRA_PROCESS`（同機共享記憶體）模式。
- **相關檔案**：
  - `src/zedskel2_cond_fix.c`（編譯產物 `libzedskel2_cond_fix.so`）
  - `src/zedskel2_fusion.cpp`（`Zs2FusionDevice::fusion_loop`）
  - `CMakeLists.txt`、`docker/Dockerfile`、`scripts/build_linux_sdk.sh`

### 現象

1. 若以 1 kHz（每 1 ms）輪詢 `sl::Fusion::process()`，雙台本機 `INTRA_PROCESS` ZED 2i 的融合幀率會跌至約 10 FPS（每次呼叫約耗時 100 ms）。
2. 即使改為「等兩台相機都完成採集再呼叫一次 `fusion.process()`」的生產者-消費者節拍，長時間 30 FPS 串流下仍每隔數秒至數十秒出現一次 **130–160 ms** 的單幀間隔突刺。微秒級多執行緒追蹤顯示：在兩台相機皆維持穩定 33.3 ms `zed.grab()` 的情況下，`sl::Fusion::process()` 會突然阻塞 **100.1–100.3 ms** 並回傳 `NO_NEW_DATA_AVAILABLE`（或延遲回傳 `SUCCESS`）。

### 已驗證之官方 SDK 根因

透過全執行緒堆疊快照與 `libsl_zed.so`（ZED SDK 5.6.1）反組譯，確認官方內部 `ReSynchronizedQueue` 存在兩個疊加問題：

1. **條件變數等待誤用堆疊區域互斥鎖（stack-local mutex）導致漏接喚醒**：
   - `ReSynchronizedQueue::pop()`（`libsl_zed.so+0x119bf41`，逾時 100 ms）與 `SourceQueue::waitForTimestamp()`（`libsl_zed.so+0x11a2cdf`，逾時為 `data_source_timeout` = 1000 ms）兩處，皆在函式堆疊上臨時建立一把 `std::mutex` 並傳給 `pthread_cond_clockwait()`，而負責發送通知的執行緒持有的是物件內另一把成員鎖。
   - 由於等待端與通知端未共用同一把鎖，只要通知訊號剛好落在「檢查就緒旗標」與「進入核心休眠」之間的空窗，喚醒就會遺失，導致執行緒白白睡滿 100 ms（或 1000 ms）。
2. **`INTRA_PROCESS` 模式由 `fusion.process()` 同步拉取相機影格**：
   - `sl::Fusion::subscribe()` 僅在 `COMM_TYPE::LOCAL_NETWORK` 模式下啟動獨立背景接收執行緒；在 `INTRA_PROCESS` 模式下，`sl::Fusion::process()` 必須先在同一條執行緒同步讀取各相機的共享記憶體影格並推入 `ReSynchronizedQueue`，接著立刻呼叫 `ReSynchronizedQueue::pop()`。
   - 因此一旦 `ReSynchronizedQueue::pop()` 陷入 100 ms 等待（不論是漏接喚醒，還是只在單台相機有新畫面時提早呼叫 `process()`），這 100 ms 內沒有其他執行緒能把後續相機影格推入佇列，形成 100 ms 的自我死鎖。

### 本倉庫修補作法

1. **嚴格全相機採集柵欄（`src/zedskel2_fusion.cpp`）**：
   - 所有相機皆為本機 `INTRA_PROCESS` 時，`fusion_loop()` 先等待各相機完成 4 幀預熱，之後每幀均透過 `cv_grab` 確認所有本機相機皆有新畫面才呼叫 `fusion.process()`。
   - 將等待逾時調整為 `max(150, min(500, 6000 / fps))` ms（30 FPS 下為 200 ms），並加上 500 ms 斷線保護，避免單台相機偶發一次 ~66 ms USB 抖動時過早逾時並以缺幀狀態呼叫 `fusion.process()`。
2. **精準範圍的 POSIX 條件變數早醒保護（`src/zedskel2_cond_fix.c` -> `libzedskel2_cond_fix.so`）**：
   - 透過 Linux `LD_PRELOAD` 攔截 `pthread_cond_clockwait()`，但**僅在呼叫端傳入堆疊區域鎖（`|mutex - &stack_anchor| < 4096` 位元組）時介入**（正常跨執行緒條件變數等待不會使用堆疊區域鎖）。
   - 將單次核心休眠切分為 **1 ms**（剩餘逾時 `<= 150 ms`，對應 `ReSynchronizedQueue::pop`）或 **2 ms**（較長逾時，對應 `SourceQueue::waitForTimestamp`），於尚未到達真正 `abstime` 前回傳 `0`（符合 POSIX 標準的早醒通知）。
   - 官方 SDK 自身的 `while (!flag && now < deadline)` 迴圈會立刻重檢就緒旗標：若遇漏接喚醒可在 1–2 ms 內恢復；若確實尚無資料則會正常繼續等待至原本的 `abstime`。
   - 對所有正常使用堆積／成員／靜態鎖的呼叫（含 `nvidia-smi`、`curl`、`uvicorn`、Python 與 `pyzedskel2` 自身程式碼）完全直接透傳，無副作用。

### 使用方式

- **Docker 服務（`docker/Dockerfile`）**：建置時自動編譯並透過 `ENV LD_PRELOAD=/opt/pyzedskel2/lib/libzedskel2_cond_fix.so` 啟用。
- **Linux 原生部署（`scripts/build_linux_sdk.sh`）**：會一併建置 `lib/libzedskel2_cond_fix.so`（加上 `--stage-runtime` 時會同步複製至執行期目錄）。執行本機多相機 `INTRA_PROCESS` 融合時加上：
  ```bash
  LD_PRELOAD=/path/to/libzedskel2_cond_fix.so python3 your_fusion_app.py
  ```

### 實機驗證數據（雙 ZED 2i、`HD720@30`、`NEURAL_LIGHT` + `BODY_38 ACCURATE`）

- **90 秒原生 A/B 對照（`Zed2iFusionSensor`，2,690 幀）**：
  - 未載入 `libzedskel2_cond_fix.so`：`29.87 FPS`，`p50 = 33.3 ms`，`p99 = 37.8 ms`，`max = 134.6 ms`（發生 1 次 `100.23 ms` `process()` 阻塞）。
  - 載入 `libzedskel2_cond_fix.so`：`29.89 FPS`，`p50 = 33.4 ms`，`p99 = 37.4 ms`，`max = 46.9 ms`，`>50 ms` / `>80 ms` / `>100 ms` 皆為 **0 次**（期間成功攔截並於 2 ms 內救回 1 次漏接喚醒）。
- **Docker WebSocket 端對端驗證（`z6-zed-service`，共 3,274 幀，涵蓋 `body+color`、純 `body`、四模態 `raw_u16`，全程含真實人體追蹤）**：
  - `29.50–29.88 FPS`，`0` 掉幀、`0` 重啟，`>80 ms` 與 `>100 ms` 皆為 **0 次**。

### 未來退場條件

升級至新版官方 ZED SDK（例如 5.7+ / 6.x）後，可先在不設 `LD_PRELOAD` 下執行 90 秒雙相機 `INTRA_PROCESS` 基準測試（或檢查 `ReSynchronizedQueue::pop` 是否已改用成員鎖）。若官方已於上游修正該互斥鎖問題，即使保留預載，該保護庫也會因不再遇到堆疊區域鎖而自動退化為純透傳，屆時即可安全移除。

---

## 2. 無頭 Linux 環境的 `libnvcuvid.so.1` / `libnvidia-encode.so.1` 載入期依賴（`docker/Dockerfile`）

- **影響版本**：Stereolabs ZED SDK 5.6.x（Linux x86_64，`libsl_zed.so`）。
- **現象**：在未安裝或未掛載 NVIDIA Video Codec 使用者態函式庫的無頭 Linux 伺服器／容器中，即使僅使用本機 USB 相機與 CUDA/TensorRT 深度及骨架推論（不使用硬體編解碼），載入 `libsl_zed.so` 仍會因找不到 `libnvcuvid.so.1` / `libnvidia-encode.so.1` 而直接失敗。
- **修補作法**：`docker/Dockerfile` 建置最小回退存根（`libnvcuvid.so.1` 回傳 `CUDA_ERROR_NOT_SUPPORTED`、`libnvidia-encode.so.1` 回傳 `NV_ENC_ERR_UNSUPPORTED_DEVICE`），並將 `/opt/pyzedskel2/video-stubs` 置於 `LD_LIBRARY_PATH` **最末端**，確保主機有提供真實函式庫時優先使用真實版本，同時讓無頭伺服器可正常執行 USB 擷取與 CUDA/TensorRT 推論。
- **限制**：`LOCAL_NETWORK` RTP 串流與硬體 H.264/H.265 SVO 解碼仍需主機真實 NVENC/NVDEC 函式庫；同機多相機融合應始終使用 `INTRA_PROCESS`。

---

## 3. 本機多相機融合固定採用 `INTRA_PROCESS` 而非 `LOCAL_NETWORK` 迴環（`src/zedskel2_fusion.cpp`）

- **影響版本**：於 Windows 版 Stereolabs ZED SDK 5.7.0（`sl_zed64.dll`）實測長時間 `LOCAL_NETWORK` RTP 骨架融合時曾間歇觸發 `0xc0000005` 記憶體存取違規，且 RTP 編解碼會增加不必要的延遲與畫質損失。
- **修補作法**：`src/zedskel2_fusion.cpp` 將本機相機統一保持在 `COMM_TYPE::INTRA_PROCESS` 共享記憶體通道（`use_loopback_multi = false`），避免 RTP 壓縮開銷並繞過 Windows 端的 `LOCAL_NETWORK` 崩潰問題。

---

## 附註：`v1.0.2` 同步修正的非上游項目

為明確區分責任歸屬，`v1.0.2` 中以下變更屬於 `pyzedskel2` 自身封裝／服務端修補，非官方 ZED SDK 5.6 缺陷：

- 於 `python/zedskel2_sdk/sensor.py` 為 `BodyData` 補上 `is_tracked` 欄位並由 `FrameGuard` 填入。
- 修正 `docker/app/zed_worker.py` `_serialize_bodies()` 屬性名稱錯誤（改讀 `root_position` / `root_velocity`），並補齊執行期例外的堆疊輸出與 `capture_error` 上報機制。
