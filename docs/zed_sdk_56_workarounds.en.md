# Upstream Stereolabs ZED SDK 5.6 Patch & Workaround Log

[English](zed_sdk_56_workarounds.en.md) | [繁體中文](zed_sdk_56_workarounds.zh-TW.md) | [简体中文](zed_sdk_56_workarounds.zh-CN.md)

This document tracks **upstream Stereolabs ZED SDK 5.x (specifically verified on ZED SDK 5.6.1, Linux x86_64, CUDA 13.0)** defects and runtime behaviors that `pyzedskel2` explicitly works around while keeping 100% of depth, body tracking, and multi-camera fusion on the official Stereolabs `sl::Camera` / `sl::Fusion` pipeline.

Each entry records the symptom, verified root cause, implemented workaround, empirical verification data, and the condition under which the workaround can be retired in future ZED SDK releases.

---

## 1. `sl::Fusion` `INTRA_PROCESS` 100 ms Lost-Wakeup & Synchronous-Ingestion Stall (`v1.0.1` / `v1.0.2`)

- **Affected SDK**: Stereolabs ZED SDK 5.6.1 (`libsl_zed.so`, Linux x86_64) in multi-camera `COMM_TYPE::INTRA_PROCESS` mode.
- **Files in `pyzedskel2`**:
  - `src/zedskel2_cond_fix.c` (`libzedskel2_cond_fix.so`)
  - `src/zedskel2_fusion.cpp` (`Zs2FusionDevice::fusion_loop`)
  - `CMakeLists.txt`, `docker/Dockerfile`, `scripts/build_linux_sdk.sh`

### Symptom

1. Polling `sl::Fusion::process()` at 1 kHz (`sleep 1 ms`) with two local `INTRA_PROCESS` ZED 2i cameras collapses throughput to ~10 FPS (~100 ms per frame).
2. Even after replacing 1 kHz polling with an all-camera producer-consumer grab barrier, periodic **130–160 ms** single-frame interval spikes still occur every ~5–40 seconds during sustained 30 FPS streaming. Microsecond multi-thread traces show `sl::Fusion::process()` blocking for **100.1–100.3 ms** and returning `NO_NEW_DATA_AVAILABLE` (or delayed `SUCCESS`) even while both cameras continue completing steady 33.3 ms `zed.grab()` calls.

### Verified Upstream Root Cause

All-thread stack captures and disassembly of `libsl_zed.so` (ZED SDK 5.6.1) confirmed two interacting issues inside Stereolabs's internal `ReSynchronizedQueue`:

1. **Stack-local mutex passed to `std::condition_variable::wait_until`**:
   - Both `ReSynchronizedQueue::pop()` (`libsl_zed.so+0x119bf41`, 100 ms timeout) and `SourceQueue::waitForTimestamp()` (`libsl_zed.so+0x11a2cdf`, `data_source_timeout` = 1000 ms) construct a fresh **stack-local `std::mutex`** and pass it to `pthread_cond_clockwait()` on a member `std::condition_variable`, while the notifying thread holds a different member mutex.
   - Because the waiter does not hold the notifier's mutex, any `notify_one()` / `notify_all()` arriving in the window between the predicate flag check and entering kernel futex sleep is lost, causing the waiter to sleep for the full 100 ms (or 1000 ms) timeout.
2. **Synchronous camera ingestion in `INTRA_PROCESS` mode**:
   - In `sl::Fusion::subscribe()`, `libsl_zed.so` only spawns its asynchronous background receiver thread when `COMM_TYPE::LOCAL_NETWORK` is used. For `COMM_TYPE::INTRA_PROCESS` cameras, `sl::Fusion::process()` pulls frames from shared memory synchronously right before calling `ReSynchronizedQueue::pop()` on the same thread.
   - Consequently, whenever `ReSynchronizedQueue::pop()` blocks (either due to a lost wakeup or because `process()` was called while only one camera had published a new frame), no other thread can push new frames into `ReSynchronizedQueue` for the entire 100 ms timeout window.

### Workaround Implemented

1. **All-camera grab barrier pacing (`src/zedskel2_fusion.cpp`)**:
   - For all-local `INTRA_PROCESS` cameras, `fusion_loop()` primes all cameras for 4 grabs and waits on `cv_grab` until every local camera has advanced `grab_count` before invoking `fusion.process()`.
   - Wait timeout is set to `max(150, min(500, 6000 / fps))` ms (200 ms at 30 FPS) with a 500 ms disconnect guard, preventing a transient ~66 ms USB grab jitter on one camera from triggering a premature `fusion.process()` call with half the cameras missing.
2. **Scoped POSIX spurious-wakeup guard (`src/zedskel2_cond_fix.c` -> `libzedskel2_cond_fix.so`)**:
   - Interposes `pthread_cond_clockwait()` via `LD_PRELOAD` and activates **only** when the caller passes a stack-local mutex (`|mutex - &stack_anchor| < 4096` bytes, which cannot occur in valid cross-thread POSIX condition waits).
   - Caps each individual kernel sleep quantum to **1 ms** (for waits `<= 150 ms`, targeting `ReSynchronizedQueue::pop`) or **2 ms** (for longer waits, targeting `SourceQueue::waitForTimestamp`), returning `0` (a standard POSIX spurious wakeup) before the real `abstime`.
   - The caller's own `while (!flag && now < deadline)` loop immediately re-checks its ready flag: if a wakeup was lost, the call recovers within 1–2 ms instead of stalling 100 ms; if no data has genuinely arrived, it keeps waiting up to the exact original `abstime`.
   - Zero side effects on standard heap/member/static mutexes (`nvidia-smi`, `curl`, `uvicorn`, Python, and `pyzedskel2` internals pass straight through).

### Usage

- **Docker service (`docker/Dockerfile`)**: Automatically built and enabled via `ENV LD_PRELOAD=/opt/pyzedskel2/lib/libzedskel2_cond_fix.so`.
- **Bare-metal Linux (`scripts/build_linux_sdk.sh`)**: Built alongside `libzedskel2_sdk.so` into `lib/libzedskel2_cond_fix.so` (and staged by `--stage-runtime`). Preload when running multi-camera `INTRA_PROCESS` Fusion:
  ```bash
  LD_PRELOAD=/path/to/libzedskel2_cond_fix.so python3 your_fusion_app.py
  ```

### Empirical Verification (Dual ZED 2i, HD720@30, `NEURAL_LIGHT`, `BODY_38 ACCURATE`)

- **90 s controlled A/B (native C++/Python `Zed2iFusionSensor`, 2,690 frames)**:
  - Without `libzedskel2_cond_fix.so`: `29.87 FPS`, `p50 = 33.3 ms`, `p99 = 37.8 ms`, `max = 134.6 ms` (1 x `100.23 ms` `process()` stall).
  - With `libzedskel2_cond_fix.so`: `29.89 FPS`, `p50 = 33.4 ms`, `p99 = 37.4 ms`, `max = 46.9 ms`, `0` frames `>50 ms` / `>80 ms` / `>100 ms` (1 lost wakeup caught and recovered in <= 2 ms).
- **End-to-end Docker WebSocket (`z6-zed-service`, 3,274 frames total across `body+color`, `body`-only, and 4-modality `raw_u16` streams with live human tracking)**:
  - `29.50–29.88 FPS`, `0` drops, `0` restarts, `0` frame intervals `>80 ms` or `>100 ms`.

### Retirement Condition

When upgrading to a future ZED SDK release (e.g. 5.7+ / 6.x), re-run a 90 s dual-camera `INTRA_PROCESS` benchmark without `LD_PRELOAD` (or verify `ReSynchronizedQueue::pop` no longer passes a stack-local mutex to `pthread_cond_clockwait`). Even if left preloaded after Stereolabs fixes the bug upstream, the guard automatically becomes a transparent pass-through once no stack-local mutexes are passed.

---

## 2. Headless Linux `libnvcuvid.so.1` / `libnvidia-encode.so.1` Load-Time Dependency (`docker/Dockerfile`)

- **Affected SDK**: Stereolabs ZED SDK 5.6.x (`libsl_zed.so`, Linux x86_64).
- **Symptom**: On headless Linux servers/containers where NVIDIA Video Codec user-space libraries (`libnvcuvid.so.1`, `libnvidia-encode.so.1`) are not installed or mounted, dynamic loading of `libsl_zed.so` fails immediately even though live USB ZED capture and CUDA/TensorRT depth + skeleton inference do not use NVDEC/NVENC.
- **Workaround**: `docker/Dockerfile` compiles minimal fallback stub shared libraries (`libnvcuvid.so.1` returning `CUDA_ERROR_NOT_SUPPORTED` and `libnvidia-encode.so.1` returning `NV_ENC_ERR_UNSUPPORTED_DEVICE`) and places `/opt/pyzedskel2/video-stubs` **at the end of `LD_LIBRARY_PATH`**, so real host video codec libraries always take precedence when present.
- **Limitation**: `LOCAL_NETWORK` RTP streaming and hardware-accelerated H.264/H.265 SVO decode still require real host NVENC/NVDEC libraries. Same-host multi-camera Fusion should always use `INTRA_PROCESS`.

---

## 3. Local-Host Fusion Uses `INTRA_PROCESS` Instead of `LOCAL_NETWORK` Loopback (`src/zedskel2_fusion.cpp`)

- **Affected SDK**: Observed on Stereolabs ZED SDK 5.7.0 Windows (`sl_zed64.dll`) as intermittent `0xc0000005` access violations under sustained `LOCAL_NETWORK` RTP multi-camera body tracking, in addition to unnecessary H.264 compression latency.
- **Workaround**: `src/zedskel2_fusion.cpp` keeps all local cameras on `COMM_TYPE::INTRA_PROCESS` shared memory (`use_loopback_multi = false`), which avoids RTP encode/decode overhead and eliminates the Windows `LOCAL_NETWORK` crash.

---

## Note on Non-Upstream Fixes Shipped in `v1.0.2`

For clear attribution, the following fixes in `v1.0.2` were bugs inside `pyzedskel2` itself rather than Stereolabs ZED SDK 5.6:

- Added `BodyData.is_tracked` to `python/zedskel2_sdk/sensor.py` (`FrameGuard`).
- Fixed `docker/app/zed_worker.py` `_serialize_bodies()` attribute names (`root_position` / `root_velocity`) and added traceback + `capture_error` reporting on unexpected worker loop exceptions.
