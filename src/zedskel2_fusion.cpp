#ifdef _WIN32
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#  include <psapi.h>
#  ifdef interface
#    undef interface
#  endif
#else
#  include <unistd.h>
#endif

#include "zedskel2_sdk.h"

#include <cuda_runtime.h>
#include <sl/Camera.hpp>
#include <sl/Fusion.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#if INTPTR_MAX == INT64_MAX
static_assert(sizeof(Zs2FusionCameraSpec) == 104, "Zs2FusionCameraSpec 64-bit ABI size mismatch");
static_assert(offsetof(Zs2FusionCameraSpec, pose_4x4) == 40, "Zs2FusionCameraSpec pose_4x4 offset mismatch");
static_assert(sizeof(Zs2FusionConfig) == 112, "Zs2FusionConfig 64-bit ABI size mismatch");
static_assert(offsetof(Zs2FusionConfig, max_lateness_ms) == 108, "Zs2FusionConfig offset mismatch");
static_assert(sizeof(Zs2FusionCameraMetrics) == 80, "Zs2FusionCameraMetrics ABI size mismatch");
static_assert(sizeof(Zs2FusionCameraFrame) == 104, "Zs2FusionCameraFrame 64-bit ABI size mismatch");
static_assert(sizeof(Zs2FusionFrameView) == 36400, "Zs2FusionFrameView 64-bit ABI size mismatch");
static_assert(offsetof(Zs2FusionFrameView, base) == 0, "Zs2FusionFrameView base offset mismatch");
static_assert(offsetof(Zs2FusionFrameView, mean_camera_fused) == 35552, "Zs2FusionFrameView metrics offset mismatch");
static_assert(offsetof(Zs2FusionFrameView, cameras) == 35568, "Zs2FusionFrameView cameras offset mismatch");
#endif

namespace {

constexpr int kFusionNumSlots = 4;
constexpr size_t kTimestampRingCap = 64;
constexpr size_t kPlaneRingCap = 8;
constexpr float kInvalidUv = -1e6f;

std::atomic<uint32_t> g_next_loopback_port{32000u};

uint16_t allocate_loopback_port() {
    uint32_t p = g_next_loopback_port.fetch_add(100u, std::memory_order_relaxed);
    if (p >= 48000u) {
        g_next_loopback_port.store(32000u, std::memory_order_relaxed);
        p = 32000u + (p % 16000u);
    }
    return static_cast<uint16_t>(p);
}

void set_err(char* buf, size_t cap, const std::string& msg) {
    if (buf && cap > 0) {
        std::snprintf(buf, cap, "%s", msg.c_str());
    }
}

double now_monotonic_sec() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}

uint64_t now_host_unix_ns() {
#ifdef _WIN32
    using GetPreciseFtFn = void (WINAPI *)(LPFILETIME);
    static const GetPreciseFtFn kPreciseFt = []() -> GetPreciseFtFn {
        HMODULE k32 = GetModuleHandleW(L"kernel32.dll");
        return k32 ? reinterpret_cast<GetPreciseFtFn>(
            GetProcAddress(k32, "GetSystemTimePreciseAsFileTime")) : nullptr;
    }();
    FILETIME ft{};
    if (kPreciseFt) {
        kPreciseFt(&ft);
    } else {
        GetSystemTimeAsFileTime(&ft);
    }
    constexpr uint64_t kWinToUnixEpoch100ns = 116444736000000000ULL;
    const uint64_t ft100ns = (static_cast<uint64_t>(ft.dwHighDateTime) << 32) |
                             static_cast<uint64_t>(ft.dwLowDateTime);
    return (ft100ns >= kWinToUnixEpoch100ns) ? ((ft100ns - kWinToUnixEpoch100ns) * 100ULL) : 0ULL;
#else
    using clock = std::chrono::system_clock;
    const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(clock::now().time_since_epoch()).count();
    return (ns > 0) ? static_cast<uint64_t>(ns) : 0ULL;
#endif
}

float read_current_rss_mb() {
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS pmc{};
    pmc.cb = sizeof(pmc);
    if (!GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc))) {
        return 0.0f;
    }
    return static_cast<float>(static_cast<double>(pmc.WorkingSetSize) / (1024.0 * 1024.0));
#else
    FILE* f = std::fopen("/proc/self/statm", "r");
    if (!f) return 0.0f;
    long size_pages = 0, rss_pages = 0;
    int ok = std::fscanf(f, "%ld %ld", &size_pages, &rss_pages);
    std::fclose(f);
    if (ok != 2) return 0.0f;
    long page_size = sysconf(_SC_PAGESIZE);
    if (page_size <= 0) page_size = 4096;
    return static_cast<float>(static_cast<double>(rss_pages) * static_cast<double>(page_size) / (1024.0 * 1024.0));
#endif
}

sl::RESOLUTION map_resolution(int32_t res) {
    switch (res) {
        case ZS2_RESOLUTION_HD2K:   return sl::RESOLUTION::HD2K;
        case ZS2_RESOLUTION_HD1080: return sl::RESOLUTION::HD1080;
        case ZS2_RESOLUTION_HD720:  return sl::RESOLUTION::HD720;
        case ZS2_RESOLUTION_VGA:    return sl::RESOLUTION::VGA;
        default:                    return sl::RESOLUTION::HD1080;
    }
}

sl::DEPTH_MODE map_depth_mode(int32_t mode) {
    switch (mode) {
        case ZS2_DEPTH_NONE:         return sl::DEPTH_MODE::NONE;
        case ZS2_DEPTH_NEURAL_LIGHT: return sl::DEPTH_MODE::NEURAL_LIGHT;
        case ZS2_DEPTH_NEURAL:       return sl::DEPTH_MODE::NEURAL;
        case ZS2_DEPTH_NEURAL_PLUS:  return sl::DEPTH_MODE::NEURAL_PLUS;
#if defined(ZED_SDK_MAJOR_VERSION) && (ZED_SDK_MAJOR_VERSION > 5 || (ZED_SDK_MAJOR_VERSION == 5 && ZED_SDK_MINOR_VERSION >= 6))
        case ZS2_DEPTH_NEURAL_MAX:   return sl::DEPTH_MODE::NEURAL_MAX;
#else
        case ZS2_DEPTH_NEURAL_MAX:   return sl::DEPTH_MODE::NEURAL_PLUS;
#endif
        case ZS2_DEPTH_PERFORMANCE:  return sl::DEPTH_MODE::PERFORMANCE;
        case ZS2_DEPTH_QUALITY:      return sl::DEPTH_MODE::QUALITY;
        case ZS2_DEPTH_ULTRA:        return sl::DEPTH_MODE::ULTRA;
        default:                     return sl::DEPTH_MODE::NEURAL;
    }
}

const char* depth_mode_name(int32_t mode) {
    switch (mode) {
        case ZS2_DEPTH_NONE:         return "NONE";
        case ZS2_DEPTH_NEURAL_LIGHT: return "NEURAL_LIGHT";
        case ZS2_DEPTH_NEURAL:       return "NEURAL";
        case ZS2_DEPTH_NEURAL_PLUS:  return "NEURAL_PLUS";
        case ZS2_DEPTH_NEURAL_MAX:   return "NEURAL_MAX";
        case ZS2_DEPTH_PERFORMANCE:  return "PERFORMANCE";
        case ZS2_DEPTH_QUALITY:      return "QUALITY";
        case ZS2_DEPTH_ULTRA:        return "ULTRA";
        default:                     return "NEURAL";
    }
}

sl::BODY_FORMAT map_body_format(int32_t fmt) {
    switch (fmt) {
        case ZS2_BODY_FORMAT_18: return sl::BODY_FORMAT::BODY_18;
        case ZS2_BODY_FORMAT_34: return sl::BODY_FORMAT::BODY_34;
        case ZS2_BODY_FORMAT_38: return sl::BODY_FORMAT::BODY_38;
        default:                 return sl::BODY_FORMAT::BODY_38;
    }
}

int32_t unmap_body_format(sl::BODY_FORMAT fmt) {
    switch (fmt) {
        case sl::BODY_FORMAT::BODY_18: return ZS2_BODY_FORMAT_18;
        case sl::BODY_FORMAT::BODY_34: return ZS2_BODY_FORMAT_34;
        case sl::BODY_FORMAT::BODY_38:
        default:                       return ZS2_BODY_FORMAT_38;
    }
}

const char* body_format_name(int32_t fmt) {
    switch (fmt) {
        case ZS2_BODY_FORMAT_18: return "BODY_18";
        case ZS2_BODY_FORMAT_34: return "BODY_34";
        case ZS2_BODY_FORMAT_38: return "BODY_38";
        default:                 return "BODY_38";
    }
}

sl::BODY_TRACKING_MODEL map_body_model(int32_t model) {
    switch (model) {
        case ZS2_BODY_MODEL_FAST:     return sl::BODY_TRACKING_MODEL::HUMAN_BODY_FAST;
        case ZS2_BODY_MODEL_MEDIUM:   return sl::BODY_TRACKING_MODEL::HUMAN_BODY_MEDIUM;
        case ZS2_BODY_MODEL_ACCURATE: return sl::BODY_TRACKING_MODEL::HUMAN_BODY_ACCURATE;
        default:                      return sl::BODY_TRACKING_MODEL::HUMAN_BODY_ACCURATE;
    }
}

const char* body_model_name(int32_t model) {
    switch (model) {
        case ZS2_BODY_MODEL_FAST:     return "HUMAN_BODY_FAST";
        case ZS2_BODY_MODEL_MEDIUM:   return "HUMAN_BODY_MEDIUM";
        case ZS2_BODY_MODEL_ACCURATE: return "HUMAN_BODY_ACCURATE";
        default:                      return "HUMAN_BODY_ACCURATE";
    }
}

sl::COORDINATE_SYSTEM map_coordinate_system(int32_t cs) {
    switch (cs) {
        case ZS2_COORD_LEFT_HANDED_Y_UP:  return sl::COORDINATE_SYSTEM::LEFT_HANDED_Y_UP;
        case ZS2_COORD_IMAGE:             return sl::COORDINATE_SYSTEM::IMAGE;
        case ZS2_COORD_RIGHT_HANDED_Y_UP: return sl::COORDINATE_SYSTEM::RIGHT_HANDED_Y_UP;
        case ZS2_COORD_RIGHT_HANDED_Z_UP: return sl::COORDINATE_SYSTEM::RIGHT_HANDED_Z_UP;
        default:                          return sl::COORDINATE_SYSTEM::LEFT_HANDED_Y_UP;
    }
}

void fill_intrinsics(const sl::CameraParameters& src, Zs2CameraIntrinsics& dst) {
    dst.fx = src.fx;
    dst.fy = src.fy;
    dst.cx = src.cx;
    dst.cy = src.cy;
    dst.k1 = static_cast<float>(src.disto[0]);
    dst.k2 = static_cast<float>(src.disto[1]);
    dst.p1 = static_cast<float>(src.disto[2]);
    dst.p2 = static_cast<float>(src.disto[3]);
    dst.k3 = static_cast<float>(src.disto[4]);
    dst.v_fov = src.v_fov;
    dst.h_fov = src.h_fov;
    dst.d_fov = src.d_fov;
    dst.width = static_cast<uint32_t>(src.image_size.width);
    dst.height = static_cast<uint32_t>(src.image_size.height);
}

void transform_point(const sl::Matrix4f& T, const float in_xyz[3], float out_xyz[3]) {
    const float x = in_xyz[0];
    const float y = in_xyz[1];
    const float z = in_xyz[2];
    out_xyz[0] = T.m[0] * x + T.m[1] * y + T.m[2] * z + T.m[3];
    out_xyz[1] = T.m[4] * x + T.m[5] * y + T.m[6] * z + T.m[7];
    out_xyz[2] = T.m[8] * x + T.m[9] * y + T.m[10] * z + T.m[11];
}

void project_local_camera_point(
    const Zs2CameraIntrinsics& intr,
    int32_t coord_sys,
    const float pos_xyz[3],
    float out_uv[2]
) {
    out_uv[0] = kInvalidUv;
    out_uv[1] = kInvalidUv;
    if (!pos_xyz || !std::isfinite(pos_xyz[0]) || !std::isfinite(pos_xyz[1]) || !std::isfinite(pos_xyz[2])) {
        return;
    }
    float x_img = 0.0f, y_img = 0.0f, z_img = 0.0f;
    switch (coord_sys) {
        case ZS2_COORD_IMAGE:
            x_img = pos_xyz[0]; y_img = pos_xyz[1]; z_img = pos_xyz[2];
            break;
        case ZS2_COORD_RIGHT_HANDED_Y_UP:
            x_img = pos_xyz[0]; y_img = -pos_xyz[1]; z_img = -pos_xyz[2];
            break;
        case ZS2_COORD_RIGHT_HANDED_Z_UP:
            x_img = pos_xyz[0]; y_img = -pos_xyz[2]; z_img = pos_xyz[1];
            break;
        case ZS2_COORD_LEFT_HANDED_Y_UP:
        default:
            x_img = pos_xyz[0]; y_img = -pos_xyz[1]; z_img = pos_xyz[2];
            break;
    }
    if (z_img <= 1e-6f || intr.fx <= 0.0f || intr.fy <= 0.0f) {
        return;
    }
    out_uv[0] = intr.cx + intr.fx * (x_img / z_img);
    out_uv[1] = intr.cy + intr.fy * (y_img / z_img);
}

int deproject_local_camera_pixel(
    const Zs2CameraIntrinsics& intr,
    int32_t coord_sys,
    int dx,
    int dy,
    float depth_mm,
    float out_xyz[3]
) {
    if (!out_xyz || !std::isfinite(depth_mm) || depth_mm <= 0.0f || intr.fx <= 0.0f || intr.fy <= 0.0f) {
        return -1;
    }
    if (dx < 0 || dy < 0 || static_cast<uint32_t>(dx) >= intr.width || static_cast<uint32_t>(dy) >= intr.height) {
        return -1;
    }
    const float z_img = depth_mm * 0.001f;
    const float x_img = (static_cast<float>(dx) - intr.cx) * z_img / intr.fx;
    const float y_img = (static_cast<float>(dy) - intr.cy) * z_img / intr.fy;
    switch (coord_sys) {
        case ZS2_COORD_IMAGE:
            out_xyz[0] = x_img; out_xyz[1] = y_img; out_xyz[2] = z_img;
            break;
        case ZS2_COORD_RIGHT_HANDED_Y_UP:
            out_xyz[0] = x_img; out_xyz[1] = -y_img; out_xyz[2] = -z_img;
            break;
        case ZS2_COORD_RIGHT_HANDED_Z_UP:
            out_xyz[0] = x_img; out_xyz[1] = z_img; out_xyz[2] = -y_img;
            break;
        case ZS2_COORD_LEFT_HANDED_Y_UP:
        default:
            out_xyz[0] = x_img; out_xyz[1] = -y_img; out_xyz[2] = z_img;
            break;
    }
    return 0;
}

template <typename T>
const T* ensure_contiguous_mat(
    const sl::Mat& mat,
    uint32_t width,
    uint32_t height,
    uint32_t channels,
    std::vector<T>& scratch
) {
    const size_t row_bytes = static_cast<size_t>(width) * channels * sizeof(T);
    const size_t step_bytes = mat.getStepBytes(sl::MEM::CPU);
    const uint8_t* src = mat.getPtr<uint8_t>(sl::MEM::CPU);
    if (!src) return nullptr;
    if (step_bytes == row_bytes) {
        return reinterpret_cast<const T*>(src);
    }
    scratch.resize(static_cast<size_t>(width) * height * channels);
    uint8_t* dst = reinterpret_cast<uint8_t*>(scratch.data());
    for (uint32_t y = 0; y < height; ++y) {
        std::memcpy(dst + static_cast<size_t>(y) * row_bytes,
                    src + static_cast<size_t>(y) * step_bytes,
                    row_bytes);
    }
    return scratch.data();
}

struct CamTimestampSample {
    uint64_t image_timestamp_ns = 0ULL;
    uint64_t imu_timestamp_ns = 0ULL;
    uint64_t exposure_end_timestamp_ns = 0ULL;
    uint64_t host_receive_timestamp_ns = 0ULL;
    uint32_t image_sync_trigger = 0u;
    uint32_t imu_valid = 0u;
    float    imu_linear_accel[3] = {0.0f, 0.0f, 0.0f};
    float    imu_angular_vel[3] = {0.0f, 0.0f, 0.0f};
    float    imu_orientation[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float    up_vector[4] = {0.0f, 0.0f, 0.0f, 0.0f};
};

struct CamPlaneFrame {
    CamTimestampSample ts{};
    sl::Mat color_mat;
    sl::Mat depth_m_mat;
    std::vector<uint8_t>  color_packed;
    std::vector<float>    depth_m_packed;
    std::vector<uint16_t> depth_mm_buf;
    const uint8_t*  color_ptr = nullptr;
    const uint16_t* depth_mm_ptr = nullptr;
    const float*    depth_m_ptr = nullptr;
    uint32_t width = 0;
    uint32_t height = 0;
};

struct CameraNode {
    sl::FusionConfiguration fcfg;
    sl::CameraIdentifier uuid;
    std::string serial_str;
    bool is_local = true;
    bool use_loopback_lan = false;
    bool capture_color = false;
    bool capture_depth = false;
    bool want_depth_grab = true;
    int32_t rotate_180 = 0;
    int32_t sdk_gpu_id = -1;

    sl::Camera zed;
    bool camera_opened = false;
    bool publishing = false;
    bool positional_enabled = false;
    bool body_enabled = false;
    bool has_imu = false;

    uint32_t width = 0;
    uint32_t height = 0;
    Zs2StereoCalibration calib{};

    sl::Matrix4f world_pose = sl::Matrix4f::identity();
    sl::Matrix4f world_pose_inv = sl::Matrix4f::identity();
    mutable std::mutex pose_mtx;

    std::mutex ts_mtx;
    std::deque<CamTimestampSample> ts_ring;
    CamTimestampSample latest_sample{};

    std::mutex plane_mtx;
    std::deque<std::shared_ptr<CamPlaneFrame>> plane_ring;
    std::vector<std::shared_ptr<CamPlaneFrame>> plane_pool;

    std::atomic<uint64_t> grab_count{0};
    std::mutex* grab_notify_mtx = nullptr;
    std::condition_variable* grab_notify_cv = nullptr;
    std::atomic<bool> stop_flag{false};
    std::thread grab_thread;

    std::shared_ptr<CamPlaneFrame> acquire_free_plane() {
        std::lock_guard<std::mutex> lk(plane_mtx);
        for (auto& buf : plane_pool) {
            if (buf.use_count() == 1) {
                return buf;
            }
        }
        auto fresh = std::make_shared<CamPlaneFrame>();
        plane_pool.push_back(fresh);
        return fresh;
    }

    void record_plane(const std::shared_ptr<CamPlaneFrame>& pf) {
        std::lock_guard<std::mutex> lk(plane_mtx);
        plane_ring.push_back(pf);
        while (plane_ring.size() > kPlaneRingCap) {
            plane_ring.pop_front();
        }
    }

    std::shared_ptr<CamPlaneFrame> lookup_plane(uint64_t target_ts_ns) {
        std::lock_guard<std::mutex> lk(plane_mtx);
        if (plane_ring.empty()) {
            return nullptr;
        }
        if (target_ts_ns == 0ULL) {
            return plane_ring.back();
        }
        uint64_t best_diff = std::numeric_limits<uint64_t>::max();
        std::shared_ptr<CamPlaneFrame> best;
        for (auto it = plane_ring.rbegin(); it != plane_ring.rend(); ++it) {
            const uint64_t ts = (*it)->ts.image_timestamp_ns;
            const uint64_t diff = (ts >= target_ts_ns) ? (ts - target_ts_ns) : (target_ts_ns - ts);
            if (diff == 0ULL) {
                return *it;
            }
            if (diff < best_diff) {
                best_diff = diff;
                best = *it;
            }
        }
        if (best && best_diff <= 150000000ULL) {
            return best;
        }
        return plane_ring.back();
    }

    void clear_planes() {
        std::lock_guard<std::mutex> lk(plane_mtx);
        plane_ring.clear();
        plane_pool.clear();
    }

    void record_sample(const CamTimestampSample& s) {
        std::lock_guard<std::mutex> lk(ts_mtx);
        latest_sample = s;
        ts_ring.push_back(s);
        while (ts_ring.size() > kTimestampRingCap) {
            ts_ring.pop_front();
        }
    }

    bool lookup_sample(uint64_t target_ts_ns, CamTimestampSample& out) {
        std::lock_guard<std::mutex> lk(ts_mtx);
        if (ts_ring.empty()) {
            return false;
        }
        if (target_ts_ns == 0ULL) {
            out = latest_sample;
            return true;
        }
        uint64_t best_diff = std::numeric_limits<uint64_t>::max();
        const CamTimestampSample* best = nullptr;
        for (auto it = ts_ring.rbegin(); it != ts_ring.rend(); ++it) {
            const uint64_t diff = (it->image_timestamp_ns >= target_ts_ns)
                ? (it->image_timestamp_ns - target_ts_ns)
                : (target_ts_ns - it->image_timestamp_ns);
            if (diff == 0ULL) {
                out = *it;
                return true;
            }
            if (diff < best_diff) {
                best_diff = diff;
                best = &(*it);
            }
        }
        if (best && best_diff <= 150000000ULL) {
            out = *best;
            return true;
        }
        out = latest_sample;
        return true;
    }

    void publisher_loop() {
        sl::RuntimeParameters rt;
        rt.enable_depth = want_depth_grab;
        rt.measure3D_reference_frame = sl::REFERENCE_FRAME::CAMERA;
        sl::SensorsData sd;
        const bool is_svo = (fcfg.input_type.getType() == sl::InputType::INPUT_TYPE::SVO_FILE);

        while (!stop_flag.load(std::memory_order_acquire)) {
            sl::ERROR_CODE rc = zed.grab(rt);
            if (rc != sl::ERROR_CODE::SUCCESS) {
                if (rc == sl::ERROR_CODE::END_OF_SVOFILE_REACHED && is_svo) {
                    break;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
                continue;
            }
            CamTimestampSample s{};
            s.host_receive_timestamp_ns = now_host_unix_ns();
            s.image_timestamp_ns = zed.getTimestamp(sl::TIME_REFERENCE::IMAGE).getNanoseconds();
            s.exposure_end_timestamp_ns = s.image_timestamp_ns;
            if (has_imu &&
                zed.getSensorsData(sd, sl::TIME_REFERENCE::IMAGE) == sl::ERROR_CODE::SUCCESS &&
                sd.imu.is_available) {
                s.imu_valid = 1u;
                s.imu_timestamp_ns = sd.imu.timestamp.getNanoseconds();
                s.image_sync_trigger = (sd.image_sync_trigger != 0) ? 1u : 0u;
                if (s.image_sync_trigger != 0u &&
                    s.imu_timestamp_ns > 0ULL &&
                    s.image_timestamp_ns >= s.imu_timestamp_ns) {
                    s.exposure_end_timestamp_ns =
                        s.imu_timestamp_ns + ((s.image_timestamp_ns - s.imu_timestamp_ns) / 2ULL);
                }
                s.imu_linear_accel[0] = sd.imu.linear_acceleration.x;
                s.imu_linear_accel[1] = sd.imu.linear_acceleration.y;
                s.imu_linear_accel[2] = sd.imu.linear_acceleration.z;
                s.imu_angular_vel[0] = sd.imu.angular_velocity.x;
                s.imu_angular_vel[1] = sd.imu.angular_velocity.y;
                s.imu_angular_vel[2] = sd.imu.angular_velocity.z;
                const sl::Orientation q = sd.imu.pose.getOrientation();
                s.imu_orientation[0] = q.ox;
                s.imu_orientation[1] = q.oy;
                s.imu_orientation[2] = q.oz;
                s.imu_orientation[3] = q.ow;
                const float ax = sd.imu.linear_acceleration.x;
                const float ay = sd.imu.linear_acceleration.y;
                const float az = sd.imu.linear_acceleration.z;
                const float norm = std::sqrt(ax * ax + ay * ay + az * az);
                if (norm > 1e-4f) {
                    s.up_vector[0] = ax / norm;
                    s.up_vector[1] = ay / norm;
                    s.up_vector[2] = az / norm;
                    s.up_vector[3] = 0.0f;
                }
            }
            record_sample(s);

            if (use_loopback_lan && (capture_color || capture_depth)) {
                auto pf = acquire_free_plane();
                pf->ts = s;
                pf->color_ptr = nullptr;
                pf->depth_mm_ptr = nullptr;
                pf->depth_m_ptr = nullptr;
                pf->width = width;
                pf->height = height;

                if (capture_color &&
                    zed.retrieveImage(pf->color_mat, sl::VIEW::LEFT, sl::MEM::CPU) == sl::ERROR_CODE::SUCCESS &&
                    pf->color_mat.isInit() && pf->color_mat.getWidth() > 0 && pf->color_mat.getHeight() > 0) {
                    const uint32_t w = static_cast<uint32_t>(pf->color_mat.getWidth());
                    const uint32_t h = static_cast<uint32_t>(pf->color_mat.getHeight());
                    pf->width = w;
                    pf->height = h;
                    pf->color_ptr = ensure_contiguous_mat<uint8_t>(pf->color_mat, w, h, 4, pf->color_packed);
                }
                if (capture_depth && want_depth_grab &&
                    zed.retrieveMeasure(pf->depth_m_mat, sl::MEASURE::DEPTH, sl::MEM::CPU) == sl::ERROR_CODE::SUCCESS &&
                    pf->depth_m_mat.isInit() && pf->depth_m_mat.getWidth() > 0 && pf->depth_m_mat.getHeight() > 0) {
                    const uint32_t dw = static_cast<uint32_t>(pf->depth_m_mat.getWidth());
                    const uint32_t dh = static_cast<uint32_t>(pf->depth_m_mat.getHeight());
                    if (pf->width == 0 || pf->height == 0) {
                        pf->width = dw;
                        pf->height = dh;
                    }
                    const float* dptr = ensure_contiguous_mat<float>(pf->depth_m_mat, dw, dh, 1, pf->depth_m_packed);
                    pf->depth_m_ptr = dptr;
                    if (dptr) {
                        const size_t n_px = static_cast<size_t>(dw) * dh;
                        pf->depth_mm_buf.resize(n_px);
                        uint16_t* dst = pf->depth_mm_buf.data();
                        for (size_t i = 0; i < n_px; ++i) {
                            const float d = dptr[i];
                            if (std::isfinite(d) && d > 0.0f) {
                                const float mm = d * 1000.0f + 0.5f;
                                dst[i] = (mm >= 65535.0f) ? 65535u : static_cast<uint16_t>(mm);
                            } else {
                                dst[i] = 0u;
                            }
                        }
                        pf->depth_mm_ptr = pf->depth_mm_buf.data();
                    }
                }
                record_plane(pf);
            }
            if (grab_notify_mtx && grab_notify_cv) {
                {
                    std::lock_guard<std::mutex> lk(*grab_notify_mtx);
                    grab_count.fetch_add(1ULL, std::memory_order_release);
                }
                grab_notify_cv->notify_all();
            } else {
                grab_count.fetch_add(1ULL, std::memory_order_release);
            }
        }
    }
};

struct CamSlotBuffers {
    sl::Mat color_mat;
    sl::Mat depth_m_mat;
    std::vector<uint8_t>  color_packed;
    std::vector<float>    depth_m_packed;
    std::vector<uint16_t> depth_mm_buf;
};

struct FusionFrameSlot {
    CamSlotBuffers cam_bufs[ZS2_MAX_FUSION_CAMERAS];
    std::shared_ptr<CamPlaneFrame> held_planes[ZS2_MAX_FUSION_CAMERAS];
    Zs2FusionFrameView view{};
    int pin_count = 0;
};

} /* namespace */

struct Zs2FusionDevice {
    Zs2FusionConfig cfg{};
    int32_t effective_body_format = ZS2_BODY_FORMAT_38;
    std::string pipeline_name_str;

    std::vector<std::unique_ptr<CameraNode>> nodes;
    uint32_t primary_index = 0;

    sl::Fusion fusion;
    bool fusion_initialized = false;
    bool fusion_body_enabled = false;
    sl::BodyTrackingFusionParameters bt_fusion_params{};
    sl::BodyTrackingFusionRuntimeParameters bt_fusion_rt{};

    FusionFrameSlot slots[kFusionNumSlots];
    std::mutex mtx;
    std::condition_variable cv_frame;
    std::mutex grab_mtx;
    std::condition_variable cv_grab;
    int latest_slot = -1;
    uint64_t frame_seq = 0;

    std::atomic<bool> running{false};
    std::atomic<bool> stop_requested{false};
    std::atomic<bool> reset_requested{false};
    std::thread fusion_thread;

    int acquire_write_slot_locked() {
        for (int i = 0; i < kFusionNumSlots; ++i) {
            if (i != latest_slot && slots[i].pin_count == 0) return i;
        }
        for (int i = 0; i < kFusionNumSlots; ++i) {
            if (slots[i].pin_count == 0) return i;
        }
        return -1;
    }

    void update_live_camera_poses() {
        for (auto& node : nodes) {
            sl::Pose live_pos;
            sl::Transform live_pose;
            bool ok = false;
            if (fusion.getPosition(live_pos, sl::REFERENCE_FRAME::WORLD, node->uuid, sl::POSITION_TYPE::RAW)
                    == sl::POSITIONAL_TRACKING_STATE::OK) {
                live_pose = live_pos.pose_data;
                ok = true;
            } else if (fusion.getPose(node->uuid, live_pose) == sl::FUSION_ERROR_CODE::SUCCESS) {
                ok = true;
            }
            if (ok) {
                sl::Matrix4f m_inv = sl::Matrix4f::inverse(live_pose);
                std::lock_guard<std::mutex> lk(node->pose_mtx);
                node->world_pose = live_pose;
                node->world_pose_inv = m_inv;
            }
        }
    }

    void retrieve_camera_planes(
        size_t cam_idx,
        CamSlotBuffers& cbuf,
        bool want_color,
        bool want_depth,
        const uint8_t*& out_color,
        const uint16_t*& out_depth_mm,
        const float*& out_depth_m,
        uint64_t& out_mat_ts_ns,
        uint32_t& out_w,
        uint32_t& out_h
    ) {
        out_color = nullptr;
        out_depth_mm = nullptr;
        out_depth_m = nullptr;
        out_mat_ts_ns = 0ULL;
        const auto& node = nodes[cam_idx];
        out_w = node->width;
        out_h = node->height;
        if (!node->is_local) {
            return;
        }

        const sl::Resolution req_res(0, 0);
        if (want_color) {
            if (fusion.retrieveImage(cbuf.color_mat, node->uuid, req_res) == sl::FUSION_ERROR_CODE::SUCCESS &&
                cbuf.color_mat.isInit() && cbuf.color_mat.getWidth() > 0 && cbuf.color_mat.getHeight() > 0) {
                const uint32_t w = static_cast<uint32_t>(cbuf.color_mat.getWidth());
                const uint32_t h = static_cast<uint32_t>(cbuf.color_mat.getHeight());
                out_w = w;
                out_h = h;
                out_mat_ts_ns = cbuf.color_mat.timestamp.getNanoseconds();
                out_color = ensure_contiguous_mat<uint8_t>(cbuf.color_mat, w, h, 4, cbuf.color_packed);
            }
        }
        if (want_depth) {
            const sl::Resolution depth_req = (out_w > 0 && out_h > 0) ? sl::Resolution(out_w, out_h) : req_res;
            if (fusion.retrieveMeasure(cbuf.depth_m_mat, node->uuid, sl::MEASURE::DEPTH, depth_req) == sl::FUSION_ERROR_CODE::SUCCESS &&
                cbuf.depth_m_mat.isInit() && cbuf.depth_m_mat.getWidth() > 0 && cbuf.depth_m_mat.getHeight() > 0) {
                const uint32_t dw = static_cast<uint32_t>(cbuf.depth_m_mat.getWidth());
                const uint32_t dh = static_cast<uint32_t>(cbuf.depth_m_mat.getHeight());
                if (out_w == 0 || out_h == 0) {
                    out_w = dw;
                    out_h = dh;
                }
                if (out_mat_ts_ns == 0ULL) {
                    out_mat_ts_ns = cbuf.depth_m_mat.timestamp.getNanoseconds();
                }
                const float* dptr = ensure_contiguous_mat<float>(cbuf.depth_m_mat, dw, dh, 1, cbuf.depth_m_packed);
                out_depth_m = dptr;
                if (dptr) {
                    const size_t n_px = static_cast<size_t>(dw) * dh;
                    cbuf.depth_mm_buf.resize(n_px);
                    uint16_t* dst = cbuf.depth_mm_buf.data();
                    for (size_t i = 0; i < n_px; ++i) {
                        const float d = dptr[i];
                        if (std::isfinite(d) && d > 0.0f) {
                            const float mm = d * 1000.0f + 0.5f;
                            dst[i] = (mm >= 65535.0f) ? 65535u : static_cast<uint16_t>(mm);
                        } else {
                            dst[i] = 0u;
                        }
                    }
                    out_depth_mm = cbuf.depth_mm_buf.data();
                }
            }
        }
    }

    void fusion_loop() {
        std::deque<double> sensor_ts_hist;
        std::deque<double> skel_ts_hist;
        sl::Bodies fused_bodies;
        sl::Bodies raw_cam_bodies;
        sl::FusionMetrics metrics;

        const bool want_depth = (cfg.stream_flags & ZS2_STREAM_DEPTH) != 0;
        const bool want_color = (cfg.stream_flags & ZS2_STREAM_COLOR) != 0;
        const bool want_body = (cfg.stream_flags & ZS2_STREAM_BODY) != 0;
        const bool want_secondary = (cfg.stream_flags & ZS2_STREAM_SECONDARY_VIEWS) != 0;
        uint64_t pose_refresh_counter = 0;
        uint64_t last_fts_ns = 0ULL;

        std::vector<size_t> local_indices;
        for (size_t i = 0; i < nodes.size(); ++i) {
            if (nodes[i]->is_local && nodes[i]->camera_opened) {
                local_indices.push_back(i);
            }
        }
        /* When every subscribed camera runs locally in INTRA_PROCESS shared memory,
         * pace sl::Fusion::process() strictly once per all-camera grab barrier
         * instead of 1 kHz polling. Calling process() when only a subset of local
         * cameras has grabbed causes ReSynchronizedQueue::pop() to block for its
         * full 100 ms timeout because INTRA_PROCESS ingestion runs synchronously
         * inside process(). Wait generously across transient 66 ms USB grabs and
         * only fall back to process() after a multi-frame disconnect timeout. */
        const bool pace_on_all_local = (!local_indices.empty() && local_indices.size() == nodes.size());
        const int pace_timeout_ms = std::max(150, std::min(500, (cfg.fps > 0) ? (6000 / cfg.fps) : 200));

        if (pace_on_all_local) {
            const double t_prime = now_monotonic_sec();
            while (!stop_requested.load(std::memory_order_acquire) && (now_monotonic_sec() - t_prime) < 3.0) {
                std::unique_lock<std::mutex> glk(grab_mtx);
                const bool ready = cv_grab.wait_for(glk, std::chrono::milliseconds(20), [&]() {
                    if (stop_requested.load(std::memory_order_acquire)) return true;
                    for (size_t idx : local_indices) {
                        if (nodes[idx]->grab_count.load(std::memory_order_acquire) < 4ULL) {
                            return false;
                        }
                    }
                    return true;
                });
                if (ready) break;
            }
        }

        std::vector<uint64_t> last_grabs(nodes.size(), 0ULL);
        {
            std::lock_guard<std::mutex> glk(grab_mtx);
            for (size_t idx : local_indices) {
                last_grabs[idx] = nodes[idx]->grab_count.load(std::memory_order_acquire);
            }
        }

        double last_all_grab_mono = now_monotonic_sec();
        while (!stop_requested.load(std::memory_order_acquire)) {
            if (pace_on_all_local) {
                bool all_ready = false;
                {
                    std::unique_lock<std::mutex> glk(grab_mtx);
                    all_ready = cv_grab.wait_for(glk, std::chrono::milliseconds(pace_timeout_ms), [&]() {
                        if (stop_requested.load(std::memory_order_acquire)) return true;
                        for (size_t idx : local_indices) {
                            if (nodes[idx]->grab_count.load(std::memory_order_acquire) <= last_grabs[idx]) {
                                return false;
                            }
                        }
                        return true;
                    });
                    if (stop_requested.load(std::memory_order_acquire)) break;
                    if (all_ready) {
                        for (size_t idx : local_indices) {
                            last_grabs[idx] = nodes[idx]->grab_count.load(std::memory_order_acquire);
                        }
                        last_all_grab_mono = now_monotonic_sec();
                    }
                }
                if (!all_ready) {
                    /* Avoid invoking fusion.process() with only half the cameras ready during
                     * a transient USB hiccup; only fall through if a camera appears disconnected
                     * (>500 ms stalled) so sl::Fusion's data_source_timeout can recover. */
                    if ((now_monotonic_sec() - last_all_grab_mono) < 0.5) {
                        continue;
                    }
                    std::lock_guard<std::mutex> glk(grab_mtx);
                    for (size_t idx : local_indices) {
                        last_grabs[idx] = nodes[idx]->grab_count.load(std::memory_order_acquire);
                    }
                }
            }

            if (reset_requested.exchange(false, std::memory_order_acq_rel)) {
                if (fusion_body_enabled) {
                    fusion.disableBodyTracking();
                    fusion_body_enabled = false;
                }
                if (want_body &&
                    fusion.enableBodyTracking(bt_fusion_params) == sl::FUSION_ERROR_CODE::SUCCESS) {
                    fusion_body_enabled = true;
                }
            }

            const double t_proc_start = now_monotonic_sec();
            sl::FUSION_ERROR_CODE proc_rc = fusion.process();
            const bool proc_ok = (proc_rc == sl::FUSION_ERROR_CODE::SUCCESS ||
                                  proc_rc == sl::FUSION_ERROR_CODE::FUSION_INCONSISTENT_FPS ||
                                  proc_rc == sl::FUSION_ERROR_CODE::FUSION_FPS_TOO_LOW);
            if (!proc_ok) {
                if (!pace_on_all_local) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                }
                continue;
            }
            const uint64_t fts_ns = fusion.getCurrentTimeStamp().getNanoseconds();
            if (fts_ns > 0ULL && fts_ns == last_fts_ns) {
                if (!pace_on_all_local) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                }
                continue;
            }
            if (fts_ns > 0ULL) {
                last_fts_ns = fts_ns;
            }

            const double t_host_mono = now_monotonic_sec();
            const uint64_t host_rx_ns = now_host_unix_ns();

            if ((pose_refresh_counter % 30) == 0) {
                update_live_camera_poses();
            }
            pose_refresh_counter++;

            bool got_bodies = false;
            uint64_t skel_ts_ns = 0ULL;
            if (want_body && fusion_body_enabled) {
                if (fusion.retrieveBodies(
                        fused_bodies,
                        bt_fusion_rt,
                        sl::CameraIdentifier(),
                        sl::FUSION_REFERENCE_FRAME::BASELINK) == sl::FUSION_ERROR_CODE::SUCCESS) {
                    got_bodies = true;
                    skel_ts_ns = fused_bodies.timestamp.getNanoseconds();
                }
            }
            const double t_infer_end = now_monotonic_sec();
            const float infer_ms = static_cast<float>((t_infer_end - t_proc_start) * 1000.0);

            fusion.getProcessMetrics(metrics);
            const auto sender_states = fusion.getSenderState();

            int slot_idx = -1;
            {
                std::lock_guard<std::mutex> lk(mtx);
                slot_idx = acquire_write_slot_locked();
            }
            if (slot_idx < 0) {
                continue;
            }

            FusionFrameSlot& slot = slots[slot_idx];
            for (size_t i = 0; i < ZS2_MAX_FUSION_CAMERAS; ++i) {
                slot.held_planes[i].reset();
            }
            Zs2FusionFrameView& fv = slot.view;
            std::memset(&fv, 0, sizeof(fv));

            fv.mean_camera_fused = std::isfinite(metrics.mean_camera_fused) ? metrics.mean_camera_fused : 0.0f;
            fv.mean_stdev_between_camera_ms = std::isfinite(metrics.mean_stdev_between_camera)
                ? (metrics.mean_stdev_between_camera * 1000.0f)
                : 0.0f;
            fv.camera_count = static_cast<uint32_t>(nodes.size());
            fv.primary_camera_index = primary_index;

            Zs2FrameView& v = fv.base;
            v.timestamp_sec = t_host_mono;
            v.skeleton_timestamp_ns = skel_ts_ns;
            v.host_receive_timestamp_ns = host_rx_ns;
            v.stream_flags = cfg.stream_flags;
            v.body_format = static_cast<uint32_t>(effective_body_format);
            v.skeleton_infer_ms = infer_ms;
            v._slot_id = slot_idx;

            /* Retrieve primary (and optional secondary) synchronized camera frames & raw hardware timestamps */
            for (size_t i = 0; i < nodes.size(); ++i) {
                const bool is_prim = (i == primary_index);
                const bool fetch_planes = is_prim || want_secondary;
                auto& node = nodes[i];
                Zs2FusionCameraFrame& cf = fv.cameras[i];

                const uint8_t* cptr = nullptr;
                const uint16_t* dmm_ptr = nullptr;
                const float* dm_ptr = nullptr;
                uint64_t mat_ts_ns = 0ULL;
                uint32_t cw = node->width;
                uint32_t ch = node->height;
                CamTimestampSample ts_sample{};
                bool have_sample = false;

                if (node->use_loopback_lan) {
                    uint64_t query_ts = (fts_ns > 0ULL) ? fts_ns : skel_ts_ns;
                    if (want_body && fusion_body_enabled &&
                        fusion.retrieveBodies(raw_cam_bodies, bt_fusion_rt, node->uuid) == sl::FUSION_ERROR_CODE::SUCCESS) {
                        const uint64_t raw_ts = raw_cam_bodies.timestamp.getNanoseconds();
                        if (raw_ts > 0ULL) {
                            query_ts = raw_ts;
                        }
                    }
                    if (fetch_planes) {
                        auto pf = node->lookup_plane(query_ts);
                        if (pf) {
                            slot.held_planes[i] = pf;
                            cptr = pf->color_ptr;
                            dmm_ptr = pf->depth_mm_ptr;
                            dm_ptr = pf->depth_m_ptr;
                            cw = (pf->width > 0) ? pf->width : node->width;
                            ch = (pf->height > 0) ? pf->height : node->height;
                            ts_sample = pf->ts;
                            mat_ts_ns = pf->ts.image_timestamp_ns;
                            have_sample = true;
                        }
                    }
                    if (!have_sample) {
                        have_sample = node->lookup_sample(query_ts, ts_sample);
                    }
                } else {
                    if (fetch_planes) {
                        retrieve_camera_planes(
                            i, slot.cam_bufs[i], want_color, want_depth,
                            cptr, dmm_ptr, dm_ptr, mat_ts_ns, cw, ch
                        );
                    }
                    const uint64_t query_ts = (mat_ts_ns > 0ULL) ? mat_ts_ns : ((fts_ns > 0ULL) ? fts_ns : skel_ts_ns);
                    have_sample = node->lookup_sample(query_ts, ts_sample);
                }

                cf.color_bgrx = cptr;
                cf.depth_mm = dmm_ptr;
                cf.depth_m = dm_ptr;

                Zs2FusionCameraMetrics& cm = cf.metrics;
                cm.serial_number = static_cast<uint32_t>(node->uuid.sn);
                cm.width = cw;
                cm.height = ch;
                cm.is_primary = is_prim ? 1u : 0u;

                auto st_it = sender_states.find(node->uuid);
                cm.sender_state = (st_it != sender_states.end()) ? static_cast<int32_t>(st_it->second) : -1;

                auto m_it = metrics.camera_individual_stats.find(node->uuid);
                if (m_it != metrics.camera_individual_stats.end()) {
                    const auto& cs = m_it->second;
                    cm.is_present = cs.is_present ? 1u : 0u;
                    cm.received_fps = std::isfinite(cs.received_fps) ? cs.received_fps : 0.0f;
                    cm.received_latency_ms = std::isfinite(cs.received_latency) ? (cs.received_latency * 1000.0f) : 0.0f;
                    cm.synced_latency_ms = std::isfinite(cs.synced_latency) ? (cs.synced_latency * 1000.0f) : 0.0f;
                    cm.ratio_detection = std::isfinite(cs.ratio_detection) ? cs.ratio_detection : 0.0f;
                    cm.delta_ts_ms = std::isfinite(cs.delta_ts) ? (cs.delta_ts * 1000.0f) : 0.0f;
                }

                if (have_sample) {
                    cm.image_timestamp_ns = ts_sample.image_timestamp_ns;
                    cm.imu_timestamp_ns = ts_sample.imu_timestamp_ns;
                    cm.exposure_end_timestamp_ns = ts_sample.exposure_end_timestamp_ns;
                    cm.image_sync_trigger = ts_sample.image_sync_trigger;
                } else {
                    cm.image_timestamp_ns = mat_ts_ns;
                    cm.exposure_end_timestamp_ns = mat_ts_ns;
                }

                if (is_prim) {
                    v.width = cw;
                    v.height = ch;
                    v.color_bgrx = cptr;
                    v.depth_mm = dmm_ptr;
                    v.depth_m = dm_ptr;
                    v.image_timestamp_ns = (cm.image_timestamp_ns > 0ULL) ? cm.image_timestamp_ns : skel_ts_ns;
                    v.imu_timestamp_ns = cm.imu_timestamp_ns;
                    v.image_sync_trigger = cm.image_sync_trigger;
                    v.exposure_end_timestamp_ns = zs2_get_exposure_end_timestamp_ns(&v);
                    if (have_sample && ts_sample.imu_valid) {
                        v.imu_valid = 1u;
                        std::memcpy(v.imu_linear_accel, ts_sample.imu_linear_accel, sizeof(v.imu_linear_accel));
                        std::memcpy(v.imu_angular_vel, ts_sample.imu_angular_vel, sizeof(v.imu_angular_vel));
                        std::memcpy(v.imu_orientation, ts_sample.imu_orientation, sizeof(v.imu_orientation));
                        std::memcpy(v.up_vector, ts_sample.up_vector, sizeof(v.up_vector));
                    }
                }
            }

            /* Primary camera pose inverse & intrinsics for projecting fused 3D joints onto primary RGB/Depth */
            const auto& prim_node = nodes[primary_index];
            sl::Matrix4f prim_pose_inv;
            {
                std::lock_guard<std::mutex> lk(prim_node->pose_mtx);
                prim_pose_inv = prim_node->world_pose_inv;
            }
            const Zs2CameraIntrinsics prim_intr = prim_node->calib.left;
            const uint32_t prim_w = (v.width > 0) ? v.width : prim_intr.width;
            const uint32_t prim_h = (v.height > 0) ? v.height : prim_intr.height;
            const float sx = (prim_intr.width > 0) ? (static_cast<float>(prim_w) / static_cast<float>(prim_intr.width)) : 1.0f;
            const float sy = (prim_intr.height > 0) ? (static_cast<float>(prim_h) / static_cast<float>(prim_intr.height)) : 1.0f;

            /* Populate fused bodies */
            uint32_t out_body_count = 0;
            if (got_bodies) {
                const int32_t actual_fmt = unmap_body_format(fused_bodies.body_format);
                if (!fused_bodies.body_list.empty()) {
                    v.body_format = static_cast<uint32_t>(actual_fmt);
                }
                const int expected_joints = zs2_joint_count_for_format(static_cast<int>(v.body_format));

                for (const auto& sb : fused_bodies.body_list) {
                    if (out_body_count >= ZS2_MAX_BODIES) break;
                    if (sb.tracking_state != sl::OBJECT_TRACKING_STATE::OK &&
                        sb.tracking_state != sl::OBJECT_TRACKING_STATE::SEARCHING) {
                        continue;
                    }
                    Zs2Body& db = v.bodies[out_body_count];
                    db.tracking_id = (sb.id >= 0) ? static_cast<uint64_t>(sb.id) : 0ULL;
                    db.is_tracked = (sb.tracking_state == sl::OBJECT_TRACKING_STATE::OK) ? 1u : 0u;
                    db.slot_index = static_cast<uint8_t>(out_body_count);
                    db.joint_count = static_cast<uint16_t>(expected_joints);
                    db.confidence = std::isfinite(sb.confidence) ? sb.confidence : 0.0f;
                    db.action_state = (sb.action_state == sl::OBJECT_ACTION_STATE::MOVING)
                        ? static_cast<uint32_t>(ZS2_ACTION_MOVING)
                        : static_cast<uint32_t>(ZS2_ACTION_IDLE);

                    db.root_pos[0] = std::isfinite(sb.position.x) ? sb.position.x : 0.0f;
                    db.root_pos[1] = std::isfinite(sb.position.y) ? sb.position.y : 0.0f;
                    db.root_pos[2] = std::isfinite(sb.position.z) ? sb.position.z : 0.0f;

                    db.root_vel[0] = std::isfinite(sb.velocity.x) ? sb.velocity.x : 0.0f;
                    db.root_vel[1] = std::isfinite(sb.velocity.y) ? sb.velocity.y : 0.0f;
                    db.root_vel[2] = std::isfinite(sb.velocity.z) ? sb.velocity.z : 0.0f;

                    db.global_root_orientation[0] = std::isfinite(sb.global_root_orientation.x) ? sb.global_root_orientation.x : 0.0f;
                    db.global_root_orientation[1] = std::isfinite(sb.global_root_orientation.y) ? sb.global_root_orientation.y : 0.0f;
                    db.global_root_orientation[2] = std::isfinite(sb.global_root_orientation.z) ? sb.global_root_orientation.z : 0.0f;
                    db.global_root_orientation[3] = std::isfinite(sb.global_root_orientation.w) ? sb.global_root_orientation.w : 0.0f;

                    float min_u = std::numeric_limits<float>::infinity();
                    float min_v = std::numeric_limits<float>::infinity();
                    float max_u = -std::numeric_limits<float>::infinity();
                    float max_v = -std::numeric_limits<float>::infinity();
                    bool any_uv = false;

                    const int n_kp = std::min<int>(expected_joints, static_cast<int>(sb.keypoint.size()));
                    const int n_conf = static_cast<int>(sb.keypoint_confidence.size());
                    const int n_ori = static_cast<int>(sb.local_orientation_per_joint.size());

                    for (int j = 0; j < expected_joints; ++j) {
                        Zs2Joint& dj = db.joints[j];
                        dj.depth_uv[0] = kInvalidUv;
                        dj.depth_uv[1] = kInvalidUv;
                        dj.color_uv[0] = kInvalidUv;
                        dj.color_uv[1] = kInvalidUv;
                        dj.tracking_state = ZS2_TRACKING_NOT_TRACKED;
                        dj.confidence = 0.0f;

                        if (j < n_kp) {
                            const auto& p = sb.keypoint[j];
                            const bool pos_ok = std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z);
                            const float conf = (j < n_conf && std::isfinite(sb.keypoint_confidence[j]))
                                ? sb.keypoint_confidence[j]
                                : (pos_ok ? 100.0f : 0.0f);
                            dj.confidence = std::max(0.0f, std::min(100.0f, conf));

                            if (pos_ok) {
                                dj.pos[0] = p.x;
                                dj.pos[1] = p.y;
                                dj.pos[2] = p.z;
                                if (dj.confidence >= 50.0f) {
                                    dj.tracking_state = ZS2_TRACKING_TRACKED;
                                } else if (dj.confidence > 0.0f) {
                                    dj.tracking_state = ZS2_TRACKING_INFERRED;
                                }

                                float p_cam[3] = {0.0f, 0.0f, 0.0f};
                                transform_point(prim_pose_inv, dj.pos, p_cam);
                                float uv[2] = {kInvalidUv, kInvalidUv};
                                project_local_camera_point(prim_intr, cfg.coordinate_system, p_cam, uv);
                                if (uv[0] > -1e5f && uv[1] > -1e5f) {
                                    uv[0] *= sx;
                                    uv[1] *= sy;
                                    dj.color_uv[0] = uv[0];
                                    dj.color_uv[1] = uv[1];
                                    dj.depth_uv[0] = uv[0];
                                    dj.depth_uv[1] = uv[1];
                                    min_u = std::min(min_u, uv[0]);
                                    min_v = std::min(min_v, uv[1]);
                                    max_u = std::max(max_u, uv[0]);
                                    max_v = std::max(max_v, uv[1]);
                                    any_uv = true;
                                }
                            }
                        }

                        if (j < n_ori) {
                            const auto& q = sb.local_orientation_per_joint[j];
                            if (std::isfinite(q.x) && std::isfinite(q.y) && std::isfinite(q.z) && std::isfinite(q.w)) {
                                dj.quat[0] = q.x;
                                dj.quat[1] = q.y;
                                dj.quat[2] = q.z;
                                dj.quat[3] = q.w;
                            }
                        }
                    }

                    uint32_t clipped = 0u;
                    if (any_uv && prim_w > 0 && prim_h > 0) {
                        db.bbox_2d[0] = std::max(0.0f, min_u);
                        db.bbox_2d[1] = std::max(0.0f, min_v);
                        db.bbox_2d[2] = std::min(static_cast<float>(prim_w - 1), max_u);
                        db.bbox_2d[3] = std::min(static_cast<float>(prim_h - 1), max_v);
                        if (max_u >= static_cast<float>(prim_w) - 2.0f) clipped |= 1u;
                        if (min_u <= 2.0f) clipped |= 2u;
                        if (min_v <= 2.0f) clipped |= 4u;
                        if (max_v >= static_cast<float>(prim_h) - 2.0f) clipped |= 8u;
                    }
                    db.clipped_edges = clipped;
                    out_body_count++;
                }
            }
            v.body_count = out_body_count;

            /* Rolling 30-frame FPS */
            sensor_ts_hist.push_back(t_host_mono);
            while (sensor_ts_hist.size() > 31) sensor_ts_hist.pop_front();
            if (sensor_ts_hist.size() >= 2) {
                const double dt = sensor_ts_hist.back() - sensor_ts_hist.front();
                if (dt > 1e-6) {
                    v.sensor_fps = static_cast<float>(static_cast<double>(sensor_ts_hist.size() - 1) / dt);
                }
            }
            if (got_bodies && fused_bodies.is_new) {
                skel_ts_hist.push_back(t_infer_end);
                while (skel_ts_hist.size() > 31) skel_ts_hist.pop_front();
            }
            if (skel_ts_hist.size() >= 2) {
                const double dt = skel_ts_hist.back() - skel_ts_hist.front();
                if (dt > 1e-6) {
                    v.skeleton_fps = static_cast<float>(static_cast<double>(skel_ts_hist.size() - 1) / dt);
                }
            } else {
                v.skeleton_fps = want_body ? v.sensor_fps : 0.0f;
            }

            {
                std::lock_guard<std::mutex> lk(mtx);
                frame_seq++;
                v.frame_seq = frame_seq;
                latest_slot = slot_idx;
            }
            cv_frame.notify_all();
        }

        running.store(false, std::memory_order_release);
        cv_frame.notify_all();
    }
};

extern "C" {

ZS2_API void zs2_fusion_default_config(Zs2FusionConfig* out_cfg) {
    if (!out_cfg) return;
    std::memset(out_cfg, 0, sizeof(*out_cfg));
    out_cfg->config_json_path = nullptr;
    out_cfg->primary_serial = nullptr;
    out_cfg->cameras = nullptr;
    out_cfg->camera_count = 0u;
    out_cfg->origin_mode = ZS2_FUSION_ORIGIN_PRIMARY_CAMERA;
    out_cfg->resolution = ZS2_RESOLUTION_HD1080;
    out_cfg->fps = 30;
    out_cfg->depth_mode = ZS2_DEPTH_NEURAL;
    out_cfg->body_format = ZS2_BODY_FORMAT_38;
    out_cfg->body_model = ZS2_BODY_MODEL_ACCURATE;
    out_cfg->coordinate_system = ZS2_COORD_LEFT_HANDED_Y_UP;
    out_cfg->stream_flags = ZS2_STREAM_DEFAULT;
    out_cfg->enable_body_fitting = 1;
    out_cfg->enable_body_tracking_id = 1;
    out_cfg->override_gravity = -1;
    out_cfg->minimum_keypoints_threshold = -1;
    out_cfg->minimum_cameras_threshold = -1;
    out_cfg->sdk_gpu_id = -1;
    out_cfg->sdk_verbose = 0;
    out_cfg->detection_confidence_threshold = 40.0f;
    out_cfg->skeleton_smoothing = 0.0f;
    out_cfg->depth_min_m = 0.3f;
    out_cfg->depth_max_m = 10.0f;
    out_cfg->sync_window_ms = 0.0f;
    out_cfg->max_lateness_ms = 50.0f;
}

ZS2_API Zs2FusionDevice* zs2_fusion_open(const Zs2FusionConfig* cfg_in, char* err_buf, size_t err_cap) {
    Zs2FusionConfig cfg{};
    zs2_fusion_default_config(&cfg);
    if (cfg_in) {
        cfg = *cfg_in;
    }

    const sl::COORDINATE_SYSTEM coord_sys = map_coordinate_system(cfg.coordinate_system);
    auto dev = std::make_unique<Zs2FusionDevice>();
    dev->cfg = cfg;
    dev->effective_body_format = (cfg.body_format == ZS2_BODY_FORMAT_18 && cfg.enable_body_fitting != 0)
        ? ZS2_BODY_FORMAT_34
        : cfg.body_format;

    /* 1. Build camera FusionConfiguration entries (ZED360 JSON, programmatic specs, or auto-discover) */
    if (cfg.config_json_path && cfg.config_json_path[0] != '\0') {
        auto json_cfgs = sl::readFusionConfigurationFile(cfg.config_json_path, coord_sys, sl::UNIT::METER);
        if (json_cfgs.empty()) {
            set_err(err_buf, err_cap, std::string("Failed to read ZED360 fusion config JSON: ") + cfg.config_json_path);
            return nullptr;
        }
        for (const auto& fc : json_cfgs) {
            if (dev->nodes.size() >= ZS2_MAX_FUSION_CAMERAS) break;
            auto node = std::make_unique<CameraNode>();
            node->fcfg = fc;
            if (cfg.override_gravity >= 0) {
                node->fcfg.override_gravity = (cfg.override_gravity != 0);
            }
            node->uuid = sl::CameraIdentifier(static_cast<uint64_t>(fc.serial_number));
            node->serial_str = std::to_string(fc.serial_number);
            node->is_local = (fc.communication_parameters.getType() == sl::CommunicationParameters::COMM_TYPE::INTRA_PROCESS);
            node->sdk_gpu_id = cfg.sdk_gpu_id;
            dev->nodes.push_back(std::move(node));
        }
    } else if (cfg.cameras && cfg.camera_count > 0) {
        const uint32_t n = std::min<uint32_t>(cfg.camera_count, ZS2_MAX_FUSION_CAMERAS);
        for (uint32_t i = 0; i < n; ++i) {
            const Zs2FusionCameraSpec& sp = cfg.cameras[i];
            if (!sp.serial || sp.serial[0] == '\0') {
                set_err(err_buf, err_cap, "Zs2FusionCameraSpec.serial must be non-empty");
                return nullptr;
            }
            char* endp = nullptr;
            unsigned long sn = std::strtoul(sp.serial, &endp, 10);
            if (!endp || *endp != '\0' || sn == 0) {
                set_err(err_buf, err_cap, std::string("Invalid camera serial in Zs2FusionCameraSpec: ") + sp.serial);
                return nullptr;
            }
            auto node = std::make_unique<CameraNode>();
            node->fcfg.serial_number = static_cast<int>(sn);
            if (sp.ip_address && sp.ip_address[0] != '\0' && sp.port > 0) {
                node->fcfg.communication_parameters.setForLocalNetwork(sp.ip_address, static_cast<int>(sp.port));
                node->is_local = false;
            } else {
                node->fcfg.communication_parameters.setForSharedMemory();
                node->is_local = true;
            }
            if (sp.svo_path && sp.svo_path[0] != '\0') {
                node->fcfg.input_type.setFromSVOFile(sp.svo_path);
            } else {
                node->fcfg.input_type.setFromSerialNumber(static_cast<unsigned int>(sn));
            }
            if (sp.has_pose) {
                sl::Transform t;
                std::memcpy(t.m, sp.pose_4x4, 16 * sizeof(float));
                node->fcfg.pose = t;
            } else {
                node->fcfg.pose.setIdentity();
            }
            if (cfg.override_gravity >= 0) {
                node->fcfg.override_gravity = (cfg.override_gravity != 0);
            } else {
                node->fcfg.override_gravity = (sp.override_gravity != 0);
            }
            node->uuid = sl::CameraIdentifier(static_cast<uint64_t>(sn));
            node->serial_str = std::to_string(sn);
            node->rotate_180 = sp.rotate_180;
            node->sdk_gpu_id = (sp.sdk_gpu_id >= 0) ? sp.sdk_gpu_id : cfg.sdk_gpu_id;
            dev->nodes.push_back(std::move(node));
        }
    } else {
        auto detected = sl::Camera::getDeviceList();
        for (const auto& prop : detected) {
            if (prop.serial_number == 0 || prop.id < 0) {
                continue;
            }
            if (prop.camera_state != sl::CAMERA_STATE::AVAILABLE) {
                continue;
            }
            if (dev->nodes.size() >= ZS2_MAX_FUSION_CAMERAS) break;
            auto node = std::make_unique<CameraNode>();
            node->fcfg.serial_number = static_cast<int>(prop.serial_number);
            node->fcfg.communication_parameters.setForSharedMemory();
            node->fcfg.input_type.setFromSerialNumber(prop.serial_number);
            node->fcfg.pose.setIdentity();
            node->fcfg.override_gravity = (cfg.override_gravity > 0);
            node->uuid = sl::CameraIdentifier(static_cast<uint64_t>(prop.serial_number));
            node->serial_str = std::to_string(prop.serial_number);
            node->is_local = true;
            node->sdk_gpu_id = cfg.sdk_gpu_id;
            dev->nodes.push_back(std::move(node));
        }
        if (dev->nodes.empty()) {
            set_err(err_buf, err_cap,
                    "No available ZED cameras with valid USB video stream detected for auto-discovery Fusion");
            return nullptr;
        }
    }

    if (dev->nodes.empty()) {
        set_err(err_buf, err_cap, "No cameras configured for Fusion");
        return nullptr;
    }

    /* 2. Locate primary camera & apply origin re-anchoring if PRIMARY_CAMERA mode */
    dev->primary_index = 0;
    if (cfg.primary_serial && cfg.primary_serial[0] != '\0') {
        bool found = false;
        for (size_t i = 0; i < dev->nodes.size(); ++i) {
            if (dev->nodes[i]->serial_str == cfg.primary_serial) {
                dev->primary_index = static_cast<uint32_t>(i);
                found = true;
                break;
            }
        }
        if (!found) {
            set_err(err_buf, err_cap, std::string("primary_serial not found in Fusion cameras: ") + cfg.primary_serial);
            return nullptr;
        }
    }

    if (cfg.origin_mode == ZS2_FUSION_ORIGIN_PRIMARY_CAMERA) {
        const sl::Matrix4f T_inv_prim = sl::Matrix4f::inverse(dev->nodes[dev->primary_index]->fcfg.pose);
        for (size_t i = 0; i < dev->nodes.size(); ++i) {
            if (i == dev->primary_index) {
                dev->nodes[i]->fcfg.pose.setIdentity();
            } else {
                dev->nodes[i]->fcfg.pose = sl::Transform(T_inv_prim * dev->nodes[i]->fcfg.pose);
            }
        }
    }

    for (auto& node : dev->nodes) {
        node->world_pose = node->fcfg.pose;
        node->world_pose_inv = sl::Matrix4f::inverse(node->fcfg.pose);
    }

    auto cleanup_on_fail = [&]() {
        for (auto& node : dev->nodes) {
            node->stop_flag.store(true, std::memory_order_release);
        }
        for (auto& node : dev->nodes) {
            if (node->grab_thread.joinable()) {
                node->grab_thread.join();
            }
        }
        if (dev->fusion_body_enabled) {
            dev->fusion.disableBodyTracking();
            dev->fusion_body_enabled = false;
        }
        if (dev->fusion_initialized) {
            dev->fusion.close();
            dev->fusion_initialized = false;
        }
        for (int s = 0; s < kFusionNumSlots; ++s) {
            for (size_t i = 0; i < ZS2_MAX_FUSION_CAMERAS; ++i) {
                dev->slots[s].held_planes[i].reset();
            }
        }
        for (auto& node : dev->nodes) {
            node->clear_planes();
            if (node->publishing) {
                node->zed.stopPublishing();
                node->publishing = false;
            }
            if (node->body_enabled) {
                node->zed.disableBodyTracking();
                node->body_enabled = false;
            }
            if (node->positional_enabled) {
                node->zed.disablePositionalTracking();
                node->positional_enabled = false;
            }
            if (node->camera_opened) {
                node->zed.close();
                node->camera_opened = false;
            }
        }
    };

    /* 3. Sequentially open all local cameras (sharing CUDA context on same GPU) & start publishing.
     *    Keep local cameras on INTRA_PROCESS (shared memory): empirically verified in ZED SDK 5.7.0
     *    Windows that LOCAL_NETWORK RTP publishers hit intermittent 0xc0000005 crashes inside
     *    sl_zed64.dll under sustained body tracking, whereas INTRA_PROCESS is crash-free. */
    const bool want_color = (cfg.stream_flags & ZS2_STREAM_COLOR) != 0;
    const bool want_depth = (cfg.stream_flags & ZS2_STREAM_DEPTH) != 0;
    const bool want_body = (cfg.stream_flags & ZS2_STREAM_BODY) != 0;
    const bool want_secondary = (cfg.stream_flags & ZS2_STREAM_SECONDARY_VIEWS) != 0;

    const bool use_loopback_multi = false;

    CUcontext shared_cuda_ctx = nullptr;
    int shared_gpu_id = -1;

    for (size_t idx = 0; idx < dev->nodes.size(); ++idx) {
        auto& node = dev->nodes[idx];
        if (!node->is_local) continue;

        const bool is_prim = (idx == dev->primary_index);
        node->use_loopback_lan = use_loopback_multi;
        node->capture_color = want_color && (is_prim || want_secondary);
        node->capture_depth = want_depth && (is_prim || want_secondary);
        node->want_depth_grab = (cfg.depth_mode != ZS2_DEPTH_NONE) && (want_depth || want_body);

        if (node->use_loopback_lan) {
            node->fcfg.communication_parameters.setForLocalNetwork("127.0.0.1", static_cast<int>(allocate_loopback_port()));
        }

        sl::InitParameters init_p;
        init_p.camera_resolution = map_resolution(cfg.resolution);
        init_p.camera_fps = cfg.fps;
        init_p.depth_mode = map_depth_mode(cfg.depth_mode);
        init_p.coordinate_units = sl::UNIT::METER;
        init_p.coordinate_system = coord_sys;
        init_p.depth_stabilization = 30;
        init_p.depth_minimum_distance = cfg.depth_min_m;
        init_p.depth_maximum_distance = cfg.depth_max_m;
        init_p.camera_image_flip = (node->rotate_180 != 0) ? sl::FLIP_MODE::ON : sl::FLIP_MODE::OFF;
        init_p.input = node->fcfg.input_type;
        init_p.sdk_gpu_id = node->sdk_gpu_id;
        init_p.sdk_verbose = cfg.sdk_verbose;
        if (shared_cuda_ctx != nullptr && shared_gpu_id >= 0 &&
            (node->sdk_gpu_id < 0 || node->sdk_gpu_id == shared_gpu_id)) {
            init_p.sdk_gpu_id = shared_gpu_id;
            init_p.sdk_cuda_ctx = shared_cuda_ctx;
        }
        if (node->fcfg.input_type.getType() == sl::InputType::INPUT_TYPE::SVO_FILE) {
            init_p.svo_real_time_mode = false;
        }

        sl::ERROR_CODE open_rc = node->zed.open(init_p);
        if (open_rc != sl::ERROR_CODE::SUCCESS) {
            set_err(err_buf, err_cap,
                    "Failed to open camera " + node->serial_str + ": " + sl::toString(open_rc).c_str());
            cleanup_on_fail();
            return nullptr;
        }
        node->camera_opened = true;

        if (shared_cuda_ctx == nullptr) {
            shared_cuda_ctx = node->zed.getCUDAContext();
            if (node->sdk_gpu_id >= 0) {
                shared_gpu_id = node->sdk_gpu_id;
            } else {
                int cuda_dev = 0;
                if (cudaGetDevice(&cuda_dev) == cudaSuccess && cuda_dev >= 0) {
                    shared_gpu_id = cuda_dev;
                } else {
                    shared_gpu_id = 0;
                }
            }
        }

        auto info = node->zed.getCameraInformation();
        node->width = static_cast<uint32_t>(info.camera_configuration.resolution.width);
        node->height = static_cast<uint32_t>(info.camera_configuration.resolution.height);
        node->has_imu = info.sensors_configuration.isSensorAvailable(sl::SENSOR_TYPE::ACCELEROMETER);
        const auto& cal = info.camera_configuration.calibration_parameters;
        fill_intrinsics(cal.left_cam, node->calib.left);
        fill_intrinsics(cal.right_cam, node->calib.right);
        node->calib.baseline_m = cal.getCameraBaseline();
        node->calib.translation_m[0] = cal.stereo_transform.getTranslation().x;
        node->calib.translation_m[1] = cal.stereo_transform.getTranslation().y;
        node->calib.translation_m[2] = cal.stereo_transform.getTranslation().z;
        const sl::float3 rvec = cal.stereo_transform.getRotationVector();
        node->calib.rotation_vec[0] = rvec.x;
        node->calib.rotation_vec[1] = rvec.y;
        node->calib.rotation_vec[2] = rvec.z;

        sl::PositionalTrackingParameters pt_p;
        pt_p.set_as_static = true;
        sl::ERROR_CODE pt_rc = node->zed.enablePositionalTracking(pt_p);
        if (pt_rc != sl::ERROR_CODE::SUCCESS) {
            set_err(err_buf, err_cap,
                    "enablePositionalTracking failed on camera " + node->serial_str + ": " + sl::toString(pt_rc).c_str());
            cleanup_on_fail();
            return nullptr;
        }
        node->positional_enabled = true;

        if (want_body) {
            if (cfg.depth_mode == ZS2_DEPTH_NONE) {
                set_err(err_buf, err_cap, "Fusion body tracking requires depth_mode != NONE");
                cleanup_on_fail();
                return nullptr;
            }
            sl::BodyTrackingParameters bt_p;
            bt_p.detection_model = map_body_model(cfg.body_model);
            bt_p.body_format = map_body_format(cfg.body_format);
            bt_p.enable_tracking = false;
            bt_p.enable_body_fitting = false;
            sl::ERROR_CODE bt_rc = node->zed.enableBodyTracking(bt_p);
            if (bt_rc != sl::ERROR_CODE::SUCCESS) {
                set_err(err_buf, err_cap,
                        "enableBodyTracking failed on camera " + node->serial_str + ": " + sl::toString(bt_rc).c_str());
                cleanup_on_fail();
                return nullptr;
            }
            node->body_enabled = true;

            sl::BodyTrackingRuntimeParameters cam_bt_rt;
            cam_bt_rt.detection_confidence_threshold = cfg.detection_confidence_threshold;
            node->zed.setBodyTrackingRuntimeParameters(cam_bt_rt);
        }

        sl::ERROR_CODE pub_rc = node->zed.startPublishing(node->fcfg.communication_parameters);
        if (pub_rc != sl::ERROR_CODE::SUCCESS) {
            set_err(err_buf, err_cap,
                    "startPublishing failed on camera " + node->serial_str + ": " + sl::toString(pub_rc).c_str());
            cleanup_on_fail();
            return nullptr;
        }
        node->publishing = true;
    }

    /* For loopback LOCAL_NETWORK publishers, launch grab threads and wait for initial frames before subscribe() */
    if (use_loopback_multi) {
        for (auto& node : dev->nodes) {
            if (!node->is_local || !node->camera_opened) continue;
            node->grab_notify_mtx = &dev->grab_mtx;
            node->grab_notify_cv = &dev->cv_grab;
            node->grab_count.store(0ULL, std::memory_order_release);
            node->stop_flag.store(false, std::memory_order_release);
            node->grab_thread = std::thread(&CameraNode::publisher_loop, node.get());
        }
        const double t_prime_start = now_monotonic_sec();
        while ((now_monotonic_sec() - t_prime_start) < 6.0) {
            bool all_primed = true;
            for (const auto& node : dev->nodes) {
                if (node->is_local && node->camera_opened && node->grab_count.load(std::memory_order_acquire) < 3ULL) {
                    all_primed = false;
                    break;
                }
            }
            if (all_primed) break;
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
    }

    /* 4. Initialize official sl::Fusion and subscribe all cameras */
    sl::InitFusionParameters init_fp;
    init_fp.coordinate_units = sl::UNIT::METER;
    init_fp.coordinate_system = coord_sys;
    init_fp.output_performance_metrics = true;
    init_fp.verbose = cfg.sdk_verbose;
    init_fp.sdk_gpu_id = cfg.sdk_gpu_id;
    if (shared_cuda_ctx != nullptr && shared_gpu_id >= 0 &&
        (cfg.sdk_gpu_id < 0 || cfg.sdk_gpu_id == shared_gpu_id)) {
        init_fp.sdk_gpu_id = shared_gpu_id;
        init_fp.sdk_cuda_ctx = shared_cuda_ctx;
    }
    init_fp.synchronization_parameters.windows_size = static_cast<double>(cfg.sync_window_ms);
    init_fp.synchronization_parameters.keep_last_data = (cfg.max_lateness_ms > 0.0f);
    init_fp.synchronization_parameters.maximum_lateness = static_cast<double>(cfg.max_lateness_ms);
    init_fp.synchronization_parameters.data_source_timeout = 1000.0;
    const auto& prim = dev->nodes[dev->primary_index];
    if (!use_loopback_multi && prim->width > 0 && prim->height > 0) {
        init_fp.maximum_working_resolution = sl::Resolution(prim->width, prim->height);
    }

    sl::FUSION_ERROR_CODE f_rc = dev->fusion.init(init_fp);
    if (f_rc != sl::FUSION_ERROR_CODE::SUCCESS) {
        set_err(err_buf, err_cap, std::string("sl::Fusion::init failed: ") + sl::toString(f_rc).c_str());
        cleanup_on_fail();
        return nullptr;
    }
    dev->fusion_initialized = true;

    for (auto& node : dev->nodes) {
        sl::FUSION_ERROR_CODE sub_rc = dev->fusion.subscribe(node->fcfg);
        if (sub_rc != sl::FUSION_ERROR_CODE::SUCCESS) {
            set_err(err_buf, err_cap,
                    "sl::Fusion::subscribe failed for camera " + node->serial_str + ": " + sl::toString(sub_rc).c_str());
            cleanup_on_fail();
            return nullptr;
        }
    }

    if (want_body) {
        dev->bt_fusion_params = sl::BodyTrackingFusionParameters();
        dev->bt_fusion_params.enable_tracking = (cfg.enable_body_tracking_id != 0);
        dev->bt_fusion_params.enable_body_fitting = (cfg.enable_body_fitting != 0);

        sl::FUSION_ERROR_CODE fbt_rc = dev->fusion.enableBodyTracking(dev->bt_fusion_params);
        if (fbt_rc != sl::FUSION_ERROR_CODE::SUCCESS) {
            set_err(err_buf, err_cap, std::string("sl::Fusion::enableBodyTracking failed: ") + sl::toString(fbt_rc).c_str());
            cleanup_on_fail();
            return nullptr;
        }
        dev->fusion_body_enabled = true;

        dev->bt_fusion_rt = sl::BodyTrackingFusionRuntimeParameters();
        dev->bt_fusion_rt.skeleton_minimum_allowed_keypoints = cfg.minimum_keypoints_threshold;
        dev->bt_fusion_rt.skeleton_minimum_allowed_camera = cfg.minimum_cameras_threshold;
        dev->bt_fusion_rt.skeleton_smoothing = cfg.skeleton_smoothing;
    }

    dev->update_live_camera_poses();

    dev->pipeline_name_str =
        std::string("ZED_FUSION_") + zs2_get_sdk_version() +
        "_" + std::to_string(dev->nodes.size()) + "CAM_" +
        depth_mode_name(cfg.depth_mode) + "_" +
        body_format_name(dev->effective_body_format) + "_" +
        body_model_name(cfg.body_model);

    return dev.release();
}

ZS2_API void zs2_fusion_close(Zs2FusionDevice* dev) {
    if (!dev) return;
    zs2_fusion_stop(dev);
    if (dev->fusion_body_enabled) {
        dev->fusion.disableBodyTracking();
        dev->fusion_body_enabled = false;
    }
    if (dev->fusion_initialized) {
        dev->fusion.close();
        dev->fusion_initialized = false;
    }
    for (int s = 0; s < kFusionNumSlots; ++s) {
        for (size_t i = 0; i < ZS2_MAX_FUSION_CAMERAS; ++i) {
            dev->slots[s].held_planes[i].reset();
        }
    }
    for (auto& node : dev->nodes) {
        node->clear_planes();
        if (node->publishing) {
            node->zed.stopPublishing();
            node->publishing = false;
        }
        if (node->body_enabled) {
            node->zed.disableBodyTracking();
            node->body_enabled = false;
        }
        if (node->positional_enabled) {
            node->zed.disablePositionalTracking();
            node->positional_enabled = false;
        }
        if (node->camera_opened) {
            node->zed.close();
            node->camera_opened = false;
        }
    }
    delete dev;
}

ZS2_API int zs2_fusion_start(Zs2FusionDevice* dev, char* err_buf, size_t err_cap) {
    if (!dev || !dev->fusion_initialized) {
        set_err(err_buf, err_cap, "Fusion device not opened");
        return -1;
    }
    if (dev->running.load(std::memory_order_acquire)) {
        return 0;
    }
    if (dev->fusion_thread.joinable()) {
        {
            std::lock_guard<std::mutex> lk(dev->grab_mtx);
            dev->stop_requested.store(true, std::memory_order_release);
        }
        dev->cv_grab.notify_all();
        {
            std::lock_guard<std::mutex> lk(dev->mtx);
        }
        dev->cv_frame.notify_all();
        dev->fusion_thread.join();
    }

    dev->stop_requested.store(false, std::memory_order_release);
    dev->running.store(true, std::memory_order_release);

    for (auto& node : dev->nodes) {
        if (!node->is_local || !node->camera_opened) continue;
        node->grab_notify_mtx = &dev->grab_mtx;
        node->grab_notify_cv = &dev->cv_grab;
        if (!node->grab_thread.joinable()) {
            node->grab_count.store(0ULL, std::memory_order_release);
            node->stop_flag.store(false, std::memory_order_release);
            node->grab_thread = std::thread(&CameraNode::publisher_loop, node.get());
        }
    }
    dev->fusion_thread = std::thread(&Zs2FusionDevice::fusion_loop, dev);
    return 0;
}

ZS2_API void zs2_fusion_stop(Zs2FusionDevice* dev) {
    if (!dev) return;
    {
        std::lock_guard<std::mutex> lk(dev->grab_mtx);
        dev->stop_requested.store(true, std::memory_order_release);
    }
    dev->cv_grab.notify_all();
    {
        std::lock_guard<std::mutex> lk(dev->mtx);
    }
    dev->cv_frame.notify_all();
    if (dev->fusion_thread.joinable()) {
        dev->fusion_thread.join();
    }
    for (auto& node : dev->nodes) {
        node->stop_flag.store(true, std::memory_order_release);
    }
    for (auto& node : dev->nodes) {
        if (node->grab_thread.joinable()) {
            node->grab_thread.join();
        }
    }
    dev->running.store(false, std::memory_order_release);
}

ZS2_API int zs2_fusion_wait_frame(Zs2FusionDevice* dev, uint64_t last_seq, int32_t timeout_ms, Zs2FusionFrameView* out_frame) {
    if (!dev || !out_frame) return -1;
    std::unique_lock<std::mutex> lk(dev->mtx);
    auto pred = [&]() {
        return (dev->latest_slot >= 0 && dev->frame_seq > last_seq) ||
               dev->stop_requested.load(std::memory_order_acquire) ||
               !dev->running.load(std::memory_order_acquire);
    };
    if (timeout_ms < 0) {
        dev->cv_frame.wait(lk, pred);
    } else if (!dev->cv_frame.wait_for(lk, std::chrono::milliseconds(timeout_ms), pred)) {
        return 0;
    }
    if (dev->latest_slot >= 0 && dev->frame_seq > last_seq) {
        FusionFrameSlot& slot = dev->slots[dev->latest_slot];
        slot.pin_count++;
        *out_frame = slot.view;
        return 1;
    }
    if (!dev->running.load(std::memory_order_acquire)) {
        return -1;
    }
    return 0;
}

ZS2_API int zs2_fusion_get_latest_frame(Zs2FusionDevice* dev, Zs2FusionFrameView* out_frame) {
    if (!dev || !out_frame) return -1;
    std::lock_guard<std::mutex> lk(dev->mtx);
    if (dev->latest_slot < 0) return 0;
    FusionFrameSlot& slot = dev->slots[dev->latest_slot];
    slot.pin_count++;
    *out_frame = slot.view;
    return 1;
}

ZS2_API void zs2_fusion_release_frame(Zs2FusionDevice* dev, Zs2FusionFrameView* frame) {
    if (!dev || !frame) return;
    const int sid = frame->base._slot_id;
    frame->base._slot_id = -1;
    if (sid < 0 || sid >= kFusionNumSlots) return;
    std::lock_guard<std::mutex> lk(dev->mtx);
    if (dev->slots[sid].pin_count > 0) {
        dev->slots[sid].pin_count--;
    }
}

ZS2_API int zs2_fusion_reset_skeleton(Zs2FusionDevice* dev) {
    if (!dev || !dev->fusion_initialized) return -1;
    dev->reset_requested.store(true, std::memory_order_release);
    return 0;
}

ZS2_API void zs2_fusion_get_memory_rss_mb(const Zs2FusionDevice* dev, float* out_host_rss_mb, float* out_worker_rss_mb) {
    (void)dev;
    if (out_host_rss_mb) *out_host_rss_mb = read_current_rss_mb();
    if (out_worker_rss_mb) *out_worker_rss_mb = 0.0f;
}

ZS2_API const char* zs2_fusion_get_primary_serial(const Zs2FusionDevice* dev) {
    if (!dev || dev->nodes.empty()) return "";
    return dev->nodes[dev->primary_index]->serial_str.c_str();
}

ZS2_API const char* zs2_fusion_get_pipeline_name(const Zs2FusionDevice* dev) {
    return dev ? dev->pipeline_name_str.c_str() : "";
}

ZS2_API int zs2_fusion_get_camera_count(const Zs2FusionDevice* dev) {
    return dev ? static_cast<int>(dev->nodes.size()) : 0;
}

ZS2_API const char* zs2_fusion_get_camera_serial(const Zs2FusionDevice* dev, int camera_index) {
    if (!dev || camera_index < 0 || static_cast<size_t>(camera_index) >= dev->nodes.size()) return "";
    return dev->nodes[static_cast<size_t>(camera_index)]->serial_str.c_str();
}

ZS2_API int zs2_fusion_get_camera_pose(const Zs2FusionDevice* dev, int camera_index, float out_pose_4x4[16]) {
    if (!dev || !out_pose_4x4 || camera_index < 0 || static_cast<size_t>(camera_index) >= dev->nodes.size()) {
        return -1;
    }
    const auto& node = dev->nodes[static_cast<size_t>(camera_index)];
    std::lock_guard<std::mutex> lk(node->pose_mtx);
    std::memcpy(out_pose_4x4, node->world_pose.m, 16 * sizeof(float));
    return 0;
}

ZS2_API void zs2_fusion_get_resolution(const Zs2FusionDevice* dev, uint32_t* out_width, uint32_t* out_height) {
    if (!dev || dev->nodes.empty()) {
        if (out_width) *out_width = 0u;
        if (out_height) *out_height = 0u;
        return;
    }
    const auto& prim = dev->nodes[dev->primary_index];
    if (out_width) *out_width = prim->width;
    if (out_height) *out_height = prim->height;
}

ZS2_API int zs2_fusion_get_body_format(const Zs2FusionDevice* dev) {
    return dev ? dev->effective_body_format : ZS2_BODY_FORMAT_38;
}

ZS2_API void zs2_fusion_get_intrinsics(const Zs2FusionDevice* dev, Zs2CameraIntrinsics* out_depth, Zs2CameraIntrinsics* out_color) {
    if (!dev || dev->nodes.empty()) return;
    const auto& prim = dev->nodes[dev->primary_index];
    if (out_depth) *out_depth = prim->calib.left;
    if (out_color) *out_color = prim->calib.left;
}

ZS2_API int zs2_fusion_get_camera_intrinsics(const Zs2FusionDevice* dev, int camera_index, Zs2CameraIntrinsics* out_intr) {
    if (!dev || !out_intr || camera_index < 0 || static_cast<size_t>(camera_index) >= dev->nodes.size()) {
        return -1;
    }
    *out_intr = dev->nodes[static_cast<size_t>(camera_index)]->calib.left;
    return 0;
}

ZS2_API void zs2_fusion_get_stereo_calibration(const Zs2FusionDevice* dev, Zs2StereoCalibration* out_calib) {
    if (!dev || !out_calib || dev->nodes.empty()) return;
    *out_calib = dev->nodes[dev->primary_index]->calib;
}

ZS2_API void zs2_fusion_project_camera_to_depth(const Zs2FusionDevice* dev, const float pos_xyz[3], float out_uv[2]) {
    if (!dev || !out_uv || dev->nodes.empty()) return;
    const auto& prim = dev->nodes[dev->primary_index];
    sl::Matrix4f inv_pose;
    {
        std::lock_guard<std::mutex> lk(prim->pose_mtx);
        inv_pose = prim->world_pose_inv;
    }
    float p_cam[3] = {0.0f, 0.0f, 0.0f};
    transform_point(inv_pose, pos_xyz, p_cam);
    project_local_camera_point(prim->calib.left, dev->cfg.coordinate_system, p_cam, out_uv);
}

ZS2_API void zs2_fusion_project_camera_to_color(const Zs2FusionDevice* dev, const float pos_xyz[3], float out_uv[2]) {
    zs2_fusion_project_camera_to_depth(dev, pos_xyz, out_uv);
}

ZS2_API int zs2_fusion_map_depth_to_color(const Zs2FusionDevice* dev, int dx, int dy, float depth_mm, float out_color_uv[2]) {
    if (!dev || !out_color_uv || dev->nodes.empty() || !std::isfinite(depth_mm) || depth_mm <= 0.0f) return -1;
    const auto& prim = dev->nodes[dev->primary_index];
    if (dx < 0 || dy < 0 || static_cast<uint32_t>(dx) >= prim->width || static_cast<uint32_t>(dy) >= prim->height) {
        return -1;
    }
    out_color_uv[0] = static_cast<float>(dx);
    out_color_uv[1] = static_cast<float>(dy);
    return 0;
}

ZS2_API int zs2_fusion_deproject_depth_to_camera(const Zs2FusionDevice* dev, int dx, int dy, float depth_mm, float out_xyz[3]) {
    if (!dev || !out_xyz || dev->nodes.empty()) return -1;
    const auto& prim = dev->nodes[dev->primary_index];
    float p_cam[3] = {0.0f, 0.0f, 0.0f};
    if (deproject_local_camera_pixel(prim->calib.left, dev->cfg.coordinate_system, dx, dy, depth_mm, p_cam) != 0) {
        return -1;
    }
    sl::Matrix4f pose;
    {
        std::lock_guard<std::mutex> lk(prim->pose_mtx);
        pose = prim->world_pose;
    }
    transform_point(pose, p_cam, out_xyz);
    return 0;
}

} /* extern "C" */
