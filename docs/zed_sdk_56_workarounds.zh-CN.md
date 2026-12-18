# 官方 Stereolabs ZED SDK 5.6 兼容性修补与绕过日志

[English](zed_sdk_56_workarounds.en.md) | [繁體中文](zed_sdk_56_workarounds.zh-TW.md) | [简体中文](zed_sdk_56_workarounds.zh-CN.md)

本文档记录 `pyzedskel2` 针对 **Stereolabs 官方 ZED SDK 5.x（实测版本为 Linux x86_64 / CUDA 13.0 上的 ZED SDK 5.6.1）** 上游缺陷或运行时行为所做的兼容性修补与绕过措施。所有修补均保持 100% 使用官方原版 `sl::Camera` 与 `sl::Fusion` 管线，未以自制算法替代官方深度或骨架融合。

每条记录均列出故障现象、已验证的官方根因、本仓库的修补做法、实测数据，以及未来升级新版 ZED SDK 时评估移除该修补的条件。

---

## 1. `sl::Fusion` 同机 `INTRA_PROCESS` 100 ms 漏接唤醒与同步死锁（`v1.0.1` / `v1.0.2`）

- **影响版本**：Stereolabs ZED SDK 5.6.1（Linux x86_64，`libsl_zed.so`），多相机 `COMM_TYPE::INTRA_PROCESS`（同机共享内存）模式。
- **相关文件**：
  - `src/zedskel2_cond_fix.c`（编译产物 `libzedskel2_cond_fix.so`）
  - `src/zedskel2_fusion.cpp`（`Zs2FusionDevice::fusion_loop`）
  - `CMakeLists.txt`、`docker/Dockerfile`、`scripts/build_linux_sdk.sh`

### 现象

1. 若以 1 kHz（每 1 ms）轮询 `sl::Fusion::process()`，双台本机 `INTRA_PROCESS` ZED 2i 的融合帧率会跌至约 10 FPS（每次调用约耗时 100 ms）。
2. 即使改为“等两台相机都完成采集再调用一次 `fusion.process()`”的生产者-消费者节拍，长时间 30 FPS 推流下仍每隔数秒至数十秒出现一次 **130–160 ms** 的单帧间隔突刺。微秒级多线程追踪显示：在两台相机均维持稳定 33.3 ms `zed.grab()` 的情况下，`sl::Fusion::process()` 会突然阻塞 **100.1–100.3 ms** 并返回 `NO_NEW_DATA_AVAILABLE`（或延迟返回 `SUCCESS`）。

### 已验证的官方 SDK 根因

通过全线程堆栈快照与 `libsl_zed.so`（ZED SDK 5.6.1）反汇编，确认官方内部 `ReSynchronizedQueue` 存在两个叠加问题：

1. **条件变量等待误用栈局部互斥锁（stack-local mutex）导致漏接唤醒**：
   - `ReSynchronizedQueue::pop()`（`libsl_zed.so+0x119bf41`，超时 100 ms）与 `SourceQueue::waitForTimestamp()`（`libsl_zed.so+0x11a2cdf`，超时为 `data_source_timeout` = 1000 ms）两处，均在函数栈上临时创建一把 `std::mutex` 并传给 `pthread_cond_clockwait()`，而负责发送通知的线程持有的是对象内另一把成员锁。
   - 由于等待端与通知端未共用同一把锁，只要通知信号刚好落在“检查就绪标志”与“进入内核休眠”之间的空窗，唤醒就会丢失，导致线程白白睡满 100 ms（或 1000 ms）。
2. **`INTRA_PROCESS` 模式由 `fusion.process()` 同步拉取相机帧**：
   - `sl::Fusion::subscribe()` 仅在 `COMM_TYPE::LOCAL_NETWORK` 模式下启动独立后台接收线程；在 `INTRA_PROCESS` 模式下，`sl::Fusion::process()` 必须先在同一条线程同步读取各相机的共享内存帧并推入 `ReSynchronizedQueue`，紧接着立刻调用 `ReSynchronizedQueue::pop()`。
   - 因此一旦 `ReSynchronizedQueue::pop()` 陷入 100 ms 等待（无论是漏接唤醒，还是只在单台相机有新画面时过早调用 `process()`），这 100 ms 内没有其他线程能把后续相机帧推入队列，形成 100 ms 的自我死锁。

### 本仓库修补做法

1. **严格全相机采集栅栏（`src/zedskel2_fusion.cpp`）**：
   - 所有相机均为本机 `INTRA_PROCESS` 时，`fusion_loop()` 先等待各相机完成 4 帧预热，之后每帧均通过 `cv_grab` 确认所有本机相机均有新画面才调用 `fusion.process()`。
   - 将等待超时调整为 `max(150, min(500, 6000 / fps))` ms（30 FPS 下为 200 ms），并增加 500 ms 断线保护，避免单台相机偶发一次 ~66 ms USB 抖动时过早超时并以缺帧状态调用 `fusion.process()`。
2. **精准范围的 POSIX 条件变量早醒保护（`src/zedskel2_cond_fix.c` -> `libzedskel2_cond_fix.so`）**：
   - 通过 Linux `LD_PRELOAD` 拦截 `pthread_cond_clockwait()`，但**仅在调用端传入栈局部锁（`|mutex - &stack_anchor| < 4096` 字节）时介入**（正常跨线程条件变量等待不会使用栈局部锁）。
   - 将单次内核休眠切分为 **1 ms**（剩余超时 `<= 150 ms`，对应 `ReSynchronizedQueue::pop`）或 **2 ms**（较长超时，对应 `SourceQueue::waitForTimestamp`），在尚未到达真正 `abstime` 前返回 `0`（符合 POSIX 标准的早醒通知）。
   - 官方 SDK 自身的 `while (!flag && now < deadline)` 循环会立刻重检就绪标志：若遇漏接唤醒可在 1–2 ms 内恢复；若确实尚无数据则会正常继续等待至原本的 `abstime`。
   - 对所有正常使用堆／成员／静态锁的调用（含 `nvidia-smi`、`curl`、`uvicorn`、Python 与 `pyzedskel2` 自身代码）完全直接透传，无副作用。

### 使用方式

- **Docker 服务（`docker/Dockerfile`）**：构建时自动编译并通过 `ENV LD_PRELOAD=/opt/pyzedskel2/lib/libzedskel2_cond_fix.so` 启用。
- **Linux 原生部署（`scripts/build_linux_sdk.sh`）**：会一并构建 `lib/libzedskel2_cond_fix.so`（加上 `--stage-runtime` 时会同步复制至运行期目录）。运行本机多相机 `INTRA_PROCESS` 融合时加上：
  ```bash
  LD_PRELOAD=/path/to/libzedskel2_cond_fix.so python3 your_fusion_app.py
  ```

### 实机验证数据（双 ZED 2i、`HD720@30`、`NEURAL_LIGHT` + `BODY_38 ACCURATE`）

- **90 秒原生 A/B 对照（`Zed2iFusionSensor`，2,690 帧）**：
  - 未加载 `libzedskel2_cond_fix.so`：`29.87 FPS`，`p50 = 33.3 ms`，`p99 = 37.8 ms`，`max = 134.6 ms`（发生 1 次 `100.23 ms` `process()` 阻塞）。
  - 加载 `libzedskel2_cond_fix.so`：`29.89 FPS`，`p50 = 33.4 ms`，`p99 = 37.4 ms`，`max = 46.9 ms`，`>50 ms` / `>80 ms` / `>100 ms` 均为 **0 次**（期间成功拦截并在 2 ms 内救回 1 次漏接唤醒）。
- **Docker WebSocket 端到端验证（`z6-zed-service`，共 3,274 帧，涵盖 `body+color`、纯 `body`、四模态 `raw_u16`，全程含真实人体追踪）**：
  - `29.50–29.88 FPS`，`0` 丢帧、`0` 重启，`>80 ms` 与 `>100 ms` 均为 **0 次**。

### 未来退场条件

升级至新版官方 ZED SDK（例如 5.7+ / 6.x）后，可先在不设 `LD_PRELOAD` 下执行 90 秒双相机 `INTRA_PROCESS` 基准测试（或检查 `ReSynchronizedQueue::pop` 是否已改用成员锁）。若官方已在上游修复该互斥锁问题，即使保留预载，该保护库也会因不再遇到栈局部锁而自动退化为纯透传，届时即可安全移除。

---

## 2. 无头 Linux 环境的 `libnvcuvid.so.1` / `libnvidia-encode.so.1` 加载期依赖（`docker/Dockerfile`）

- **影响版本**：Stereolabs ZED SDK 5.6.x（Linux x86_64，`libsl_zed.so`）。
- **现象**：在未安装或未挂载 NVIDIA Video Codec 用户态动态库的无头 Linux 服务器／容器中，即使仅使用本机 USB 相机与 CUDA/TensorRT 深度及骨架推理（不使用硬件编解码），加载 `libsl_zed.so` 仍会因找不到 `libnvcuvid.so.1` / `libnvidia-encode.so.1` 而直接失败。
- **修补做法**：`docker/Dockerfile` 构建最小回退存根（`libnvcuvid.so.1` 返回 `CUDA_ERROR_NOT_SUPPORTED`、`libnvidia-encode.so.1` 返回 `NV_ENC_ERR_UNSUPPORTED_DEVICE`），并将 `/opt/pyzedskel2/video-stubs` 置于 `LD_LIBRARY_PATH` **最末端**，确保主机提供真实动态库时优先使用真实版本，同时让无头服务器可正常执行 USB 采集与 CUDA/TensorRT 推理。
- **限制**：`LOCAL_NETWORK` RTP 推流与硬件 H.264/H.265 SVO 解码仍需主机真实 NVENC/NVDEC 动态库；同机多相机融合应始终使用 `INTRA_PROCESS`。

---

## 3. 本机多相机融合固定采用 `INTRA_PROCESS` 而非 `LOCAL_NETWORK` 环回（`src/zedskel2_fusion.cpp`）

- **影响版本**：在 Windows 版 Stereolabs ZED SDK 5.7.0（`sl_zed64.dll`）实测长时间 `LOCAL_NETWORK` RTP 骨架融合时曾间歇触发 `0xc0000005` 内存访问违例，且 RTP 编解码会增加不必要的延迟与画质损失。
- **修补做法**：`src/zedskel2_fusion.cpp` 将本机相机统一保持在 `COMM_TYPE::INTRA_PROCESS` 共享内存通道（`use_loopback_multi = false`），避免 RTP 压缩开销并绕过 Windows 端的 `LOCAL_NETWORK` 崩溃问题。

---

## 附注：`v1.0.2` 同步修复的非上游项目

为明确区分责任归属，`v1.0.2` 中以下变更属于 `pyzedskel2` 自身封装／服务端修补，非官方 ZED SDK 5.6 缺陷：

- 在 `python/zedskel2_sdk/sensor.py` 为 `BodyData` 补上 `is_tracked` 字段并由 `FrameGuard` 填充。
- 修复 `docker/app/zed_worker.py` `_serialize_bodies()` 属性名称错误（改读 `root_position` / `root_velocity`），并补齐运行期异常的堆栈输出与 `capture_error` 上报机制。
