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

#include <sl/Camera.hpp>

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

static_assert(sizeof(Zs2CameraIntrinsics) == 56, "Zs2CameraIntrinsics ABI size mismatch");
static_assert(sizeof(Zs2StereoCalibration) == 144, "Zs2StereoCalibration ABI size mismatch");
static_assert(sizeof(Zs2DeviceInfo) == 248, "Zs2DeviceInfo ABI size mismatch");
static_assert(sizeof(Zs2Joint) == 56, "Zs2Joint ABI size mismatch");
static_assert(sizeof(Zs2Body) == 2208, "Zs2Body ABI size mismatch");
#if INTPTR_MAX == INT64_MAX
static_assert(sizeof(Zs2Config) == 96, "Zs2Config 64-bit ABI size mismatch");
static_assert(offsetof(Zs2Config, depth_max_m) == 92, "Zs2Config offset mismatch");
static_assert(sizeof(Zs2FrameView) == 35552, "Zs2FrameView 64-bit ABI size mismatch");
static_assert(offsetof(Zs2FrameView, image_timestamp_ns) == 16, "Zs2FrameView image_timestamp_ns offset mismatch");
static_assert(offsetof(Zs2FrameView, skeleton_timestamp_ns) == 24, "Zs2FrameView skeleton_timestamp_ns offset mismatch");
static_assert(offsetof(Zs2FrameView, imu_timestamp_ns) == 32, "Zs2FrameView imu_timestamp_ns offset mismatch");
static_assert(offsetof(Zs2FrameView, exposure_end_timestamp_ns) == 40, "Zs2FrameView exposure_end_timestamp_ns offset mismatch");
static_assert(offsetof(Zs2FrameView, host_receive_timestamp_ns) == 48, "Zs2FrameView host_receive_timestamp_ns offset mismatch");
static_assert(offsetof(Zs2FrameView, color_bgrx) == 88, "Zs2FrameView color_bgrx offset mismatch");
static_assert(offsetof(Zs2FrameView, image_sync_trigger) == 212, "Zs2FrameView image_sync_trigger offset mismatch");
static_assert(offsetof(Zs2FrameView, bodies) == 216, "Zs2FrameView bodies offset mismatch");
static_assert(offsetof(Zs2FrameView, _slot_id) == 35544, "Zs2FrameView _slot_id offset mismatch");
#endif

namespace {

constexpr int kNumSlots = 4;
constexpr float kInvalidUv = -1e6f;

const char* kBody38Names[ZS2_BODY_38_COUNT] = {
    "Pelvis",
    "Spine1",
    "Spine2",
    "Spine3",
    "Neck",
    "Nose",
    "LeftEye",
    "RightEye",
    "LeftEar",
    "RightEar",
    "LeftClavicle",
    "RightClavicle",
    "LeftShoulder",
    "RightShoulder",
    "LeftElbow",
    "RightElbow",
    "LeftWrist",
    "RightWrist",
    "LeftHip",
    "RightHip",
    "LeftKnee",
    "RightKnee",
    "LeftAnkle",
    "RightAnkle",
    "LeftBigToe",
    "RightBigToe",
    "LeftSmallToe",
    "RightSmallToe",
    "LeftHeel",
    "RightHeel",
    "LeftHandThumb4",
    "RightHandThumb4",
    "LeftHandIndex1",
    "RightHandIndex1",
    "LeftHandMiddle4",
    "RightHandMiddle4",
    "LeftHandPinky1",
    "RightHandPinky1",
};

const char* kBody34Names[ZS2_BODY_34_COUNT] = {
    "Pelvis",
    "NavalSpine",
    "ChestSpine",
    "Neck",
    "LeftClavicle",
    "LeftShoulder",
    "LeftElbow",
    "LeftWrist",
    "LeftHand",
    "LeftHandtip",
    "LeftThumb",
    "RightClavicle",
    "RightShoulder",
    "RightElbow",
    "RightWrist",
    "RightHand",
    "RightHandtip",
    "RightThumb",
    "LeftHip",
    "LeftKnee",
    "LeftAnkle",
    "LeftFoot",
    "RightHip",
    "RightKnee",
    "RightAnkle",
    "RightFoot",
    "Head",
    "Nose",
    "LeftEye",
    "LeftEar",
    "RightEye",
    "RightEar",
    "LeftHeel",
    "RightHeel",
};

const char* kBody18Names[ZS2_BODY_18_COUNT] = {
    "Nose",
    "Neck",
    "RightShoulder",
    "RightElbow",
    "RightWrist",
    "LeftShoulder",
    "LeftElbow",
    "LeftWrist",
    "RightHip",
    "RightKnee",
    "RightAnkle",
    "LeftHip",
    "LeftKnee",
    "LeftAnkle",
    "RightEye",
    "LeftEye",
    "RightEar",
    "LeftEar",
};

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
    if (!f) {
        return 0.0f;
    }
    long size_pages = 0;
    long rss_pages = 0;
    int ok = std::fscanf(f, "%ld %ld", &size_pages, &rss_pages);
    std::fclose(f);
    if (ok != 2) {
        return 0.0f;
    }
    long page_size = sysconf(_SC_PAGESIZE);
    if (page_size <= 0) {
        page_size = 4096;
    }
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

void project_point_impl(
    const Zs2CameraIntrinsics& intr,
    int32_t coord_sys,
    bool mirror,
    const float pos_xyz[3],
    float out_uv[2]
) {
    out_uv[0] = kInvalidUv;
    out_uv[1] = kInvalidUv;
    if (!pos_xyz || !std::isfinite(pos_xyz[0]) || !std::isfinite(pos_xyz[1]) || !std::isfinite(pos_xyz[2])) {
        return;
    }
    const float x_in = mirror ? -pos_xyz[0] : pos_xyz[0];
    float x_img = 0.0f;
    float y_img = 0.0f;
    float z_img = 0.0f;

    switch (coord_sys) {
        case ZS2_COORD_IMAGE:
            x_img = x_in;
            y_img = pos_xyz[1];
            z_img = pos_xyz[2];
            break;
        case ZS2_COORD_RIGHT_HANDED_Y_UP:
            x_img = x_in;
            y_img = -pos_xyz[1];
            z_img = -pos_xyz[2];
            break;
        case ZS2_COORD_RIGHT_HANDED_Z_UP:
            x_img = x_in;
            y_img = -pos_xyz[2];
            z_img = pos_xyz[1];
            break;
        case ZS2_COORD_LEFT_HANDED_Y_UP:
        default:
            x_img = x_in;
            y_img = -pos_xyz[1];
            z_img = pos_xyz[2];
            break;
    }

    if (z_img <= 1e-6f) {
        return;
    }
    out_uv[0] = intr.cx + intr.fx * (x_img / z_img);
    out_uv[1] = intr.cy + intr.fy * (y_img / z_img);
}

int deproject_pixel_impl(
    const Zs2CameraIntrinsics& intr,
    int32_t coord_sys,
    bool mirror,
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
    const float x_out = mirror ? -x_img : x_img;

    switch (coord_sys) {
        case ZS2_COORD_IMAGE:
            out_xyz[0] = x_out;
            out_xyz[1] = y_img;
            out_xyz[2] = z_img;
            break;
        case ZS2_COORD_RIGHT_HANDED_Y_UP:
            out_xyz[0] = x_out;
            out_xyz[1] = -y_img;
            out_xyz[2] = -z_img;
            break;
        case ZS2_COORD_RIGHT_HANDED_Z_UP:
            out_xyz[0] = x_out;
            out_xyz[1] = z_img;
            out_xyz[2] = -y_img;
            break;
        case ZS2_COORD_LEFT_HANDED_Y_UP:
        default:
            out_xyz[0] = x_out;
            out_xyz[1] = -y_img;
            out_xyz[2] = z_img;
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
    if (!src) {
        return nullptr;
    }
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

struct FrameSlot {
    sl::Mat color_left;
    sl::Mat color_right;
    sl::Mat depth_m_mat;
    sl::Mat confidence_mat;

    std::vector<uint8_t>  color_left_packed;
    std::vector<uint8_t>  color_right_packed;
    std::vector<float>    depth_m_packed;
    std::vector<float>    confidence_packed;
    std::vector<uint16_t> depth_mm_buf;
    std::vector<uint8_t>  body_index_buf;

    Zs2FrameView view{};
    int pin_count = 0;
};

} /* namespace */

struct Zs2Device {
    sl::Camera zed;
    bool camera_opened = false;
    bool positional_enabled = false;
    bool body_enabled = false;

    Zs2Config cfg{};
    std::string serial_cfg;
    std::string svo_path_cfg;

    std::string serial_str;
    std::string model_name_str;
    std::string pipeline_name_str;
    uint32_t width = 0;
    uint32_t height = 0;
    bool has_imu = false;
    Zs2StereoCalibration calib{};

    sl::BodyTrackingParameters bt_params{};
    sl::BodyTrackingRuntimeParameters bt_rt_params{};
    sl::RuntimeParameters grab_rt_params{};

    FrameSlot slots[kNumSlots];
    std::mutex mtx;
    std::condition_variable cv_frame;
    int latest_slot = -1;
    uint64_t frame_seq = 0;

    std::atomic<bool> running{false};
    std::atomic<bool> stop_requested{false};
    std::atomic<bool> reset_requested{false};
    std::atomic<bool> fatal_error{false};
    std::string last_error;
    std::thread capture_thread;

    float floor_plane[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    bool floor_valid = false;
    uint64_t floor_retry_counter = 0;

    bool enable_body_tracking_locked(std::string& err_out) {
        if (body_enabled) {
            zed.disableBodyTracking();
            body_enabled = false;
        }
        if (positional_enabled) {
            zed.disablePositionalTracking();
            positional_enabled = false;
        }

        sl::PositionalTrackingParameters pt_params;
        pt_params.set_as_static = true;
        sl::ERROR_CODE pt_rc = zed.enablePositionalTracking(pt_params);
        if (pt_rc != sl::ERROR_CODE::SUCCESS) {
            err_out = std::string("enablePositionalTracking failed: ") + sl::toString(pt_rc).c_str();
            return false;
        }
        positional_enabled = true;

        bt_params = sl::BodyTrackingParameters();
        bt_params.detection_model = map_body_model(cfg.body_model);
        bt_params.body_format = map_body_format(cfg.body_format);
        bt_params.enable_tracking = (cfg.enable_body_tracking_id != 0);
        bt_params.enable_body_fitting = (cfg.enable_body_fitting != 0) && (cfg.body_format != ZS2_BODY_FORMAT_18);
        bt_params.enable_segmentation = (cfg.stream_flags & ZS2_STREAM_BODY_INDEX) != 0;
        if (cfg.max_range_m > 0.0f) {
            bt_params.max_range = cfg.max_range_m;
        }

        sl::ERROR_CODE bt_rc = zed.enableBodyTracking(bt_params);
        if (bt_rc != sl::ERROR_CODE::SUCCESS) {
            zed.disablePositionalTracking();
            positional_enabled = false;
            err_out = std::string("enableBodyTracking failed: ") + sl::toString(bt_rc).c_str();
            return false;
        }
        body_enabled = true;

        bt_rt_params = sl::BodyTrackingRuntimeParameters();
        bt_rt_params.detection_confidence_threshold = cfg.detection_confidence_threshold;
        bt_rt_params.minimum_keypoints_threshold =
            (cfg.minimum_keypoints_threshold >= 0) ? cfg.minimum_keypoints_threshold : 0;
        bt_rt_params.skeleton_smoothing = cfg.skeleton_smoothing;
        return true;
    }

    int acquire_write_slot_locked() {
        for (int i = 0; i < kNumSlots; ++i) {
            if (i != latest_slot && slots[i].pin_count == 0) {
                return i;
            }
        }
        for (int i = 0; i < kNumSlots; ++i) {
            if (slots[i].pin_count == 0) {
                return i;
            }
        }
        return -1;
    }

    void capture_loop() {
        std::deque<double> sensor_ts_hist;
        std::deque<double> skel_ts_hist;
        sl::Bodies zed_bodies;
        sl::SensorsData sensors_data;
        const bool want_depth = (cfg.stream_flags & ZS2_STREAM_DEPTH) != 0;
        const bool want_color = (cfg.stream_flags & ZS2_STREAM_COLOR) != 0;
        const bool want_right = (cfg.stream_flags & ZS2_STREAM_COLOR_RIGHT) != 0;
        const bool want_body = (cfg.stream_flags & (ZS2_STREAM_BODY | ZS2_STREAM_BODY_INDEX)) != 0;
        const bool want_body_index = (cfg.stream_flags & ZS2_STREAM_BODY_INDEX) != 0;
        const bool want_conf = (cfg.stream_flags & ZS2_STREAM_CONFIDENCE) != 0;
        const bool mirror = (cfg.mirror_skeleton != 0);
        const int expected_joints = zs2_joint_count_for_format(cfg.body_format);
        const bool is_svo = !svo_path_cfg.empty();

        while (!stop_requested.load(std::memory_order_acquire)) {
            if (reset_requested.exchange(false, std::memory_order_acq_rel)) {
                floor_valid = false;
                floor_retry_counter = 0;
                std::memset(floor_plane, 0, sizeof(floor_plane));
                if (want_body) {
                    std::string reset_err;
                    enable_body_tracking_locked(reset_err);
                }
            }

            const double t_grab_start = now_monotonic_sec();
            sl::ERROR_CODE grab_rc = zed.grab(grab_rt_params);
            if (grab_rc != sl::ERROR_CODE::SUCCESS) {
                if (grab_rc == sl::ERROR_CODE::END_OF_SVOFILE_REACHED && is_svo) {
                    break;
                }
                if (grab_rc == sl::ERROR_CODE::CAMERA_NOT_DETECTED ||
                    grab_rc == sl::ERROR_CODE::CAMERA_REBOOTING) {
                    {
                        std::lock_guard<std::mutex> lk(mtx);
                        last_error = std::string("zed.grab failed: ") + sl::toString(grab_rc).c_str();
                        fatal_error.store(true, std::memory_order_release);
                    }
                    cv_frame.notify_all();
                    break;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
                continue;
            }

            const double t_host_mono = now_monotonic_sec();
            const uint64_t host_rx_ns = now_host_unix_ns();
            const uint64_t image_ts_ns = zed.getTimestamp(sl::TIME_REFERENCE::IMAGE).getNanoseconds();

            if (cfg.enable_floor_detection && !floor_valid &&
                floor_retry_counter <= 30 && (floor_retry_counter % 15 == 0)) {
                sl::Plane plane;
                sl::Transform reset_tf;
                if (zed.findFloorPlane(plane, reset_tf) == sl::ERROR_CODE::SUCCESS) {
                    sl::float4 eq = plane.getPlaneEquation();
                    floor_plane[0] = eq.x;
                    floor_plane[1] = eq.y;
                    floor_plane[2] = eq.z;
                    floor_plane[3] = eq.w;
                    floor_valid = true;
                }
            }
            floor_retry_counter++;

            bool got_bodies = false;
            uint64_t skel_ts_ns = 0ULL;
            if (want_body && body_enabled) {
                if (zed.retrieveBodies(zed_bodies, bt_rt_params) == sl::ERROR_CODE::SUCCESS) {
                    got_bodies = true;
                    skel_ts_ns = zed_bodies.timestamp.getNanoseconds();
                }
            }
            const double t_infer_end = now_monotonic_sec();
            const float infer_ms = static_cast<float>((t_infer_end - t_grab_start) * 1000.0);

            int slot_idx = -1;
            {
                std::lock_guard<std::mutex> lk(mtx);
                slot_idx = acquire_write_slot_locked();
            }
            if (slot_idx < 0) {
                continue;
            }

            FrameSlot& slot = slots[slot_idx];
            Zs2FrameView& v = slot.view;
            std::memset(&v, 0, sizeof(v));

            v.timestamp_sec = t_host_mono;
            v.image_timestamp_ns = image_ts_ns;
            v.skeleton_timestamp_ns = skel_ts_ns;
            v.imu_timestamp_ns = 0ULL;
            v.exposure_end_timestamp_ns = image_ts_ns;
            v.host_receive_timestamp_ns = host_rx_ns;
            v.stream_flags = cfg.stream_flags;
            v.width = width;
            v.height = height;
            v.body_format = static_cast<uint32_t>(cfg.body_format);
            v.skeleton_infer_ms = infer_ms;
            v._slot_id = slot_idx;

            /* Retrieve requested image / depth / confidence planes into pinned slot buffers */
            if (want_color) {
                if (zed.retrieveImage(slot.color_left, sl::VIEW::LEFT, sl::MEM::CPU) == sl::ERROR_CODE::SUCCESS) {
                    v.color_bgrx = ensure_contiguous_mat<uint8_t>(
                        slot.color_left, width, height, 4, slot.color_left_packed
                    );
                }
            }
            if (want_right) {
                if (zed.retrieveImage(slot.color_right, sl::VIEW::RIGHT, sl::MEM::CPU) == sl::ERROR_CODE::SUCCESS) {
                    v.color_right_bgrx = ensure_contiguous_mat<uint8_t>(
                        slot.color_right, width, height, 4, slot.color_right_packed
                    );
                }
            }
            if (want_depth) {
                if (zed.retrieveMeasure(slot.depth_m_mat, sl::MEASURE::DEPTH, sl::MEM::CPU) == sl::ERROR_CODE::SUCCESS) {
                    const float* depth_ptr = ensure_contiguous_mat<float>(
                        slot.depth_m_mat, width, height, 1, slot.depth_m_packed
                    );
                    v.depth_m = depth_ptr;
                    if (depth_ptr) {
                        const size_t n_px = static_cast<size_t>(width) * height;
                        slot.depth_mm_buf.resize(n_px);
                        uint16_t* dst_mm = slot.depth_mm_buf.data();
                        for (size_t i = 0; i < n_px; ++i) {
                            const float d = depth_ptr[i];
                            if (std::isfinite(d) && d > 0.0f) {
                                const float mm = d * 1000.0f + 0.5f;
                                dst_mm[i] = (mm >= 65535.0f) ? 65535u : static_cast<uint16_t>(mm);
                            } else {
                                dst_mm[i] = 0u;
                            }
                        }
                        v.depth_mm = slot.depth_mm_buf.data();
                    }
                }
            }
            if (want_conf) {
                if (zed.retrieveMeasure(slot.confidence_mat, sl::MEASURE::CONFIDENCE, sl::MEM::CPU) == sl::ERROR_CODE::SUCCESS) {
                    v.confidence = ensure_contiguous_mat<float>(
                        slot.confidence_mat, width, height, 1, slot.confidence_packed
                    );
                }
            }

            /* Floor plane & IMU */
            if (floor_valid) {
                std::memcpy(v.floor_clip_plane, floor_plane, sizeof(floor_plane));
            }
            if (has_imu &&
                zed.getSensorsData(sensors_data, sl::TIME_REFERENCE::IMAGE) == sl::ERROR_CODE::SUCCESS &&
                sensors_data.imu.is_available) {
                const auto& imu = sensors_data.imu;
                v.imu_timestamp_ns = imu.timestamp.getNanoseconds();
                v.image_sync_trigger = (sensors_data.image_sync_trigger != 0) ? 1u : 0u;
                v.exposure_end_timestamp_ns = zs2_get_exposure_end_timestamp_ns(&v);
                v.imu_linear_accel[0] = imu.linear_acceleration.x;
                v.imu_linear_accel[1] = imu.linear_acceleration.y;
                v.imu_linear_accel[2] = imu.linear_acceleration.z;
                v.imu_angular_vel[0] = imu.angular_velocity.x;
                v.imu_angular_vel[1] = imu.angular_velocity.y;
                v.imu_angular_vel[2] = imu.angular_velocity.z;
                const sl::Orientation q = imu.pose.getOrientation();
                v.imu_orientation[0] = q.ox;
                v.imu_orientation[1] = q.oy;
                v.imu_orientation[2] = q.oz;
                v.imu_orientation[3] = q.ow;
                v.imu_valid = 1u;

                const float ax = imu.linear_acceleration.x;
                const float ay = imu.linear_acceleration.y;
                const float az = imu.linear_acceleration.z;
                const float norm = std::sqrt(ax * ax + ay * ay + az * az);
                if (norm > 1e-4f) {
                    v.up_vector[0] = ax / norm;
                    v.up_vector[1] = ay / norm;
                    v.up_vector[2] = az / norm;
                    v.up_vector[3] = 0.0f;
                }
            }

            /* Body index buffer */
            if (want_body_index) {
                const size_t n_px = static_cast<size_t>(width) * height;
                slot.body_index_buf.assign(n_px, 255u);
                v.body_index = slot.body_index_buf.data();
            }

            /* Populate official tracked bodies */
            uint32_t out_body_count = 0;
            if (got_bodies) {
                for (const auto& sb : zed_bodies.body_list) {
                    if (out_body_count >= ZS2_MAX_BODIES) {
                        break;
                    }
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

                    db.root_pos[0] = std::isfinite(sb.position.x) ? (mirror ? -sb.position.x : sb.position.x) : 0.0f;
                    db.root_pos[1] = std::isfinite(sb.position.y) ? sb.position.y : 0.0f;
                    db.root_pos[2] = std::isfinite(sb.position.z) ? sb.position.z : 0.0f;

                    db.root_vel[0] = std::isfinite(sb.velocity.x) ? (mirror ? -sb.velocity.x : sb.velocity.x) : 0.0f;
                    db.root_vel[1] = std::isfinite(sb.velocity.y) ? sb.velocity.y : 0.0f;
                    db.root_vel[2] = std::isfinite(sb.velocity.z) ? sb.velocity.z : 0.0f;

                    db.global_root_orientation[0] = std::isfinite(sb.global_root_orientation.x) ? sb.global_root_orientation.x : 0.0f;
                    db.global_root_orientation[1] = std::isfinite(sb.global_root_orientation.y) ? sb.global_root_orientation.y : 0.0f;
                    db.global_root_orientation[2] = std::isfinite(sb.global_root_orientation.z) ? sb.global_root_orientation.z : 0.0f;
                    db.global_root_orientation[3] = std::isfinite(sb.global_root_orientation.w) ? sb.global_root_orientation.w : 0.0f;

                    uint32_t clipped = 0u;
                    if (sb.bounding_box_2d.size() >= 4) {
                        const float x0 = static_cast<float>(sb.bounding_box_2d[0].x);
                        const float y0 = static_cast<float>(sb.bounding_box_2d[0].y);
                        const float x1 = static_cast<float>(sb.bounding_box_2d[2].x);
                        const float y1 = static_cast<float>(sb.bounding_box_2d[2].y);
                        db.bbox_2d[0] = x0;
                        db.bbox_2d[1] = y0;
                        db.bbox_2d[2] = x1;
                        db.bbox_2d[3] = y1;
                        if (x1 >= static_cast<float>(width) - 2.0f) clipped |= 1u;  /* Right */
                        if (x0 <= 2.0f) clipped |= 2u;                              /* Left */
                        if (y0 <= 2.0f) clipped |= 4u;                              /* Top */
                        if (y1 >= static_cast<float>(height) - 2.0f) clipped |= 8u; /* Bottom */

                        if (want_body_index && sb.mask.isInit() && sb.mask.getWidth() > 0 && sb.mask.getHeight() > 0) {
                            const int bx0 = static_cast<int>(std::floor(x0));
                            const int by0 = static_cast<int>(std::floor(y0));
                            const int mw = static_cast<int>(sb.mask.getWidth());
                            const int mh = static_cast<int>(sb.mask.getHeight());
                            const size_t mstep = sb.mask.getStepBytes(sl::MEM::CPU);
                            const uint8_t* mptr = sb.mask.getPtr<uint8_t>(sl::MEM::CPU);
                            if (mptr) {
                                for (int my = 0; my < mh; ++my) {
                                    const int py = by0 + my;
                                    if (py < 0 || py >= static_cast<int>(height)) continue;
                                    const uint8_t* mrow = mptr + static_cast<size_t>(my) * mstep;
                                    uint8_t* drow = slot.body_index_buf.data() + static_cast<size_t>(py) * width;
                                    for (int mx = 0; mx < mw; ++mx) {
                                        if (mrow[mx] == 0) continue;
                                        const int px = bx0 + mx;
                                        if (px < 0 || px >= static_cast<int>(width)) continue;
                                        drow[px] = static_cast<uint8_t>(out_body_count);
                                    }
                                }
                            }
                        }
                    }
                    db.clipped_edges = clipped;

                    const int n_kp = std::min<int>(expected_joints, static_cast<int>(sb.keypoint.size()));
                    const int n_kp2d = static_cast<int>(sb.keypoint_2d.size());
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
                                dj.pos[0] = mirror ? -p.x : p.x;
                                dj.pos[1] = p.y;
                                dj.pos[2] = p.z;

                                if (dj.confidence >= 50.0f) {
                                    dj.tracking_state = ZS2_TRACKING_TRACKED;
                                } else if (dj.confidence > 0.0f) {
                                    dj.tracking_state = ZS2_TRACKING_INFERRED;
                                } else {
                                    dj.tracking_state = ZS2_TRACKING_NOT_TRACKED;
                                }

                                if (j < n_kp2d &&
                                    std::isfinite(sb.keypoint_2d[j].x) &&
                                    std::isfinite(sb.keypoint_2d[j].y)) {
                                    dj.color_uv[0] = sb.keypoint_2d[j].x;
                                    dj.color_uv[1] = sb.keypoint_2d[j].y;
                                    dj.depth_uv[0] = sb.keypoint_2d[j].x;
                                    dj.depth_uv[1] = sb.keypoint_2d[j].y;
                                } else {
                                    float uv[2] = {kInvalidUv, kInvalidUv};
                                    project_point_impl(calib.left, cfg.coordinate_system, mirror, dj.pos, uv);
                                    dj.color_uv[0] = uv[0];
                                    dj.color_uv[1] = uv[1];
                                    dj.depth_uv[0] = uv[0];
                                    dj.depth_uv[1] = uv[1];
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

                    out_body_count++;
                }
            }
            v.body_count = out_body_count;

            /* Rolling 30-frame FPS estimators */
            sensor_ts_hist.push_back(t_host_mono);
            while (sensor_ts_hist.size() > 31) {
                sensor_ts_hist.pop_front();
            }
            if (sensor_ts_hist.size() >= 2) {
                const double dt = sensor_ts_hist.back() - sensor_ts_hist.front();
                if (dt > 1e-6) {
                    v.sensor_fps = static_cast<float>(static_cast<double>(sensor_ts_hist.size() - 1) / dt);
                }
            }

            if (got_bodies && zed_bodies.is_new) {
                skel_ts_hist.push_back(t_infer_end);
                while (skel_ts_hist.size() > 31) {
                    skel_ts_hist.pop_front();
                }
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

ZS2_API void zs2_default_config(Zs2Config* out_cfg) {
    if (!out_cfg) return;
    std::memset(out_cfg, 0, sizeof(*out_cfg));
    out_cfg->serial = nullptr;
    out_cfg->svo_path = nullptr;
    out_cfg->resolution = ZS2_RESOLUTION_HD1080;
    out_cfg->fps = 30;
    out_cfg->depth_mode = ZS2_DEPTH_NEURAL;
    out_cfg->body_format = ZS2_BODY_FORMAT_38;
    out_cfg->body_model = ZS2_BODY_MODEL_ACCURATE;
    out_cfg->coordinate_system = ZS2_COORD_LEFT_HANDED_Y_UP;
    out_cfg->stream_flags = ZS2_STREAM_DEFAULT;
    out_cfg->enable_body_fitting = 1;
    out_cfg->enable_body_tracking_id = 1;
    out_cfg->enable_floor_detection = 1;
    out_cfg->rotate_180 = 0;
    out_cfg->mirror_skeleton = 0;
    out_cfg->minimum_keypoints_threshold = -1;
    out_cfg->sdk_gpu_id = -1;
    out_cfg->sdk_verbose = 0;
    out_cfg->detection_confidence_threshold = 40.0f;
    out_cfg->skeleton_smoothing = 0.0f;
    out_cfg->max_range_m = -1.0f;
    out_cfg->depth_min_m = 0.3f;
    out_cfg->depth_max_m = 10.0f;
}

ZS2_API int zs2_list_devices(Zs2DeviceInfo* out_devices, int max_devices) {
    auto list = sl::Camera::getDeviceList();
    if (!out_devices || max_devices <= 0) {
        return static_cast<int>(list.size());
    }
    const int n = std::min<int>(static_cast<int>(list.size()), max_devices);
    for (int i = 0; i < n; ++i) {
        const auto& prop = list[static_cast<size_t>(i)];
        Zs2DeviceInfo& dst = out_devices[i];
        std::memset(&dst, 0, sizeof(dst));
        dst.serial_number = prop.serial_number;
        dst.camera_model = static_cast<int32_t>(prop.camera_model);
        dst.camera_state = static_cast<int32_t>(prop.camera_state);
        dst.input_type = static_cast<int32_t>(prop.input_type);
        dst.device_id = static_cast<int32_t>(prop.id);
        std::snprintf(dst.serial_str, sizeof(dst.serial_str), "%u", prop.serial_number);
        std::snprintf(dst.model_name, sizeof(dst.model_name), "%s", sl::toString(prop.camera_model).c_str());
        std::snprintf(dst.path, sizeof(dst.path), "%s", prop.path.c_str());
    }
    return n;
}

ZS2_API const char* zs2_get_sdk_version(void) {
    static std::string ver = sl::Camera::getSDKVersion().c_str();
    return ver.c_str();
}

ZS2_API uint64_t zs2_get_current_timestamp_ns(void) {
    return sl::getCurrentTimeStamp().getNanoseconds();
}

ZS2_API uint64_t zs2_get_exposure_end_timestamp_ns(const Zs2FrameView* frame) {
    if (!frame) {
        return 0ULL;
    }
    if (frame->image_sync_trigger != 0u &&
        frame->imu_timestamp_ns > 0ULL &&
        frame->image_timestamp_ns >= frame->imu_timestamp_ns) {
        return frame->imu_timestamp_ns + ((frame->image_timestamp_ns - frame->imu_timestamp_ns) / 2ULL);
    }
    return frame->image_timestamp_ns;
}

ZS2_API int zs2_set_timestamp_clock(int clock_mode) {
#if defined(ZED_SDK_MAJOR_VERSION) && (ZED_SDK_MAJOR_VERSION > 5 || (ZED_SDK_MAJOR_VERSION == 5 && ZED_SDK_MINOR_VERSION >= 3))
    switch (clock_mode) {
        case ZS2_CLOCK_SYSTEM:
            sl::setTimestampClock(sl::TIMESTAMP_CLOCK::SYSTEM_CLOCK);
            return 0;
        case ZS2_CLOCK_MONOTONIC:
            sl::setTimestampClock(sl::TIMESTAMP_CLOCK::MONOTONIC_CLOCK);
            return 0;
        case ZS2_CLOCK_MONOTONIC_RAW:
            sl::setTimestampClock(sl::TIMESTAMP_CLOCK::MONOTONIC_RAW_CLOCK);
            return 0;
        default:
            return -1;
    }
#else
    return (clock_mode == ZS2_CLOCK_SYSTEM) ? 0 : -1;
#endif
}

ZS2_API int zs2_get_timestamp_clock(void) {
#if defined(ZED_SDK_MAJOR_VERSION) && (ZED_SDK_MAJOR_VERSION > 5 || (ZED_SDK_MAJOR_VERSION == 5 && ZED_SDK_MINOR_VERSION >= 3))
    switch (sl::getTimestampClock()) {
        case sl::TIMESTAMP_CLOCK::MONOTONIC_CLOCK:     return ZS2_CLOCK_MONOTONIC;
        case sl::TIMESTAMP_CLOCK::MONOTONIC_RAW_CLOCK: return ZS2_CLOCK_MONOTONIC_RAW;
        case sl::TIMESTAMP_CLOCK::SYSTEM_CLOCK:
        default:                                       return ZS2_CLOCK_SYSTEM;
    }
#else
    return ZS2_CLOCK_SYSTEM;
#endif
}

ZS2_API Zs2Device* zs2_open(const Zs2Config* cfg_in, char* err_buf, size_t err_cap) {
    Zs2Config cfg{};
    zs2_default_config(&cfg);
    if (cfg_in) {
        cfg = *cfg_in;
    }

    auto dev = std::make_unique<Zs2Device>();
    dev->cfg = cfg;
    if (cfg.serial && cfg.serial[0] != '\0') {
        dev->serial_cfg = cfg.serial;
        dev->cfg.serial = dev->serial_cfg.c_str();
    } else {
        dev->cfg.serial = nullptr;
    }
    if (cfg.svo_path && cfg.svo_path[0] != '\0') {
        dev->svo_path_cfg = cfg.svo_path;
        dev->cfg.svo_path = dev->svo_path_cfg.c_str();
    } else {
        dev->cfg.svo_path = nullptr;
    }

    sl::InitParameters init_params;
    init_params.camera_resolution = map_resolution(cfg.resolution);
    init_params.camera_fps = cfg.fps;
    init_params.depth_mode = map_depth_mode(cfg.depth_mode);
    init_params.coordinate_units = sl::UNIT::METER;
    init_params.coordinate_system = map_coordinate_system(cfg.coordinate_system);
    init_params.camera_image_flip = (cfg.rotate_180 != 0) ? sl::FLIP_MODE::ON : sl::FLIP_MODE::OFF;
    init_params.depth_minimum_distance = cfg.depth_min_m;
    init_params.depth_maximum_distance = cfg.depth_max_m;
    init_params.sdk_gpu_id = cfg.sdk_gpu_id;
    init_params.sdk_verbose = cfg.sdk_verbose;

    if (!dev->svo_path_cfg.empty()) {
        init_params.input.setFromSVOFile(dev->svo_path_cfg.c_str());
        init_params.svo_real_time_mode = false;
    } else if (!dev->serial_cfg.empty()) {
        char* endp = nullptr;
        unsigned long sn = std::strtoul(dev->serial_cfg.c_str(), &endp, 10);
        if (!endp || *endp != '\0' || sn == 0) {
            set_err(err_buf, err_cap, "Invalid ZED serial number: " + dev->serial_cfg);
            return nullptr;
        }
        init_params.input.setFromSerialNumber(static_cast<unsigned int>(sn));
    }

    sl::ERROR_CODE open_rc = dev->zed.open(init_params);
    if (open_rc != sl::ERROR_CODE::SUCCESS) {
        set_err(err_buf, err_cap, std::string("sl::Camera::open failed: ") + sl::toString(open_rc).c_str());
        return nullptr;
    }
    dev->camera_opened = true;

    auto info = dev->zed.getCameraInformation();
    dev->width = static_cast<uint32_t>(info.camera_configuration.resolution.width);
    dev->height = static_cast<uint32_t>(info.camera_configuration.resolution.height);
    dev->serial_str = std::to_string(info.serial_number);
    dev->model_name_str = sl::toString(info.camera_model).c_str();
    dev->has_imu = info.sensors_configuration.isSensorAvailable(sl::SENSOR_TYPE::ACCELEROMETER);

    const auto& cal = info.camera_configuration.calibration_parameters;
    fill_intrinsics(cal.left_cam, dev->calib.left);
    fill_intrinsics(cal.right_cam, dev->calib.right);
    dev->calib.baseline_m = cal.getCameraBaseline();
    dev->calib.translation_m[0] = cal.stereo_transform.getTranslation().x;
    dev->calib.translation_m[1] = cal.stereo_transform.getTranslation().y;
    dev->calib.translation_m[2] = cal.stereo_transform.getTranslation().z;
    const sl::float3 rvec = cal.stereo_transform.getRotationVector();
    dev->calib.rotation_vec[0] = rvec.x;
    dev->calib.rotation_vec[1] = rvec.y;
    dev->calib.rotation_vec[2] = rvec.z;

    dev->pipeline_name_str =
        std::string("ZED_SDK_") + zs2_get_sdk_version() +
        "_" + depth_mode_name(cfg.depth_mode) +
        "_" + body_format_name(cfg.body_format) +
        "_" + body_model_name(cfg.body_model);

    dev->grab_rt_params = sl::RuntimeParameters();
    dev->grab_rt_params.enable_depth = (cfg.stream_flags & (ZS2_STREAM_DEPTH | ZS2_STREAM_BODY | ZS2_STREAM_BODY_INDEX | ZS2_STREAM_CONFIDENCE)) != 0;
    dev->grab_rt_params.measure3D_reference_frame = sl::REFERENCE_FRAME::CAMERA;

    if ((cfg.stream_flags & (ZS2_STREAM_BODY | ZS2_STREAM_BODY_INDEX)) != 0) {
        if (cfg.depth_mode == ZS2_DEPTH_NONE) {
            dev->zed.close();
            set_err(err_buf, err_cap, "Body tracking requires depth_mode != NONE");
            return nullptr;
        }
        std::string bt_err;
        if (!dev->enable_body_tracking_locked(bt_err)) {
            dev->zed.close();
            set_err(err_buf, err_cap, bt_err);
            return nullptr;
        }
    }

    return dev.release();
}

ZS2_API void zs2_close(Zs2Device* dev) {
    if (!dev) return;
    zs2_stop(dev);
    if (dev->body_enabled) {
        dev->zed.disableBodyTracking();
        dev->body_enabled = false;
    }
    if (dev->positional_enabled) {
        dev->zed.disablePositionalTracking();
        dev->positional_enabled = false;
    }
    if (dev->camera_opened) {
        dev->zed.close();
        dev->camera_opened = false;
    }
    delete dev;
}

ZS2_API int zs2_start(Zs2Device* dev, char* err_buf, size_t err_cap) {
    if (!dev || !dev->camera_opened) {
        set_err(err_buf, err_cap, "Device not opened");
        return -1;
    }
    if (dev->running.load(std::memory_order_acquire)) {
        return 0;
    }
    if (dev->capture_thread.joinable()) {
        dev->capture_thread.join();
    }
    dev->stop_requested.store(false, std::memory_order_release);
    dev->fatal_error.store(false, std::memory_order_release);
    dev->running.store(true, std::memory_order_release);
    dev->capture_thread = std::thread(&Zs2Device::capture_loop, dev);
    return 0;
}

ZS2_API void zs2_stop(Zs2Device* dev) {
    if (!dev) return;
    dev->stop_requested.store(true, std::memory_order_release);
    dev->cv_frame.notify_all();
    if (dev->capture_thread.joinable()) {
        dev->capture_thread.join();
    }
    dev->running.store(false, std::memory_order_release);
}

ZS2_API int zs2_wait_frame(Zs2Device* dev, uint64_t last_seq, int32_t timeout_ms, Zs2FrameView* out_frame) {
    if (!dev || !out_frame) return -1;
    std::unique_lock<std::mutex> lk(dev->mtx);
    auto pred = [&]() {
        return (dev->latest_slot >= 0 && dev->frame_seq > last_seq) ||
               dev->stop_requested.load(std::memory_order_acquire) ||
               dev->fatal_error.load(std::memory_order_acquire) ||
               !dev->running.load(std::memory_order_acquire);
    };
    if (timeout_ms < 0) {
        dev->cv_frame.wait(lk, pred);
    } else if (!dev->cv_frame.wait_for(lk, std::chrono::milliseconds(timeout_ms), pred)) {
        return 0;
    }
    if (dev->latest_slot >= 0 && dev->frame_seq > last_seq) {
        FrameSlot& slot = dev->slots[dev->latest_slot];
        slot.pin_count++;
        *out_frame = slot.view;
        return 1;
    }
    if (dev->fatal_error.load(std::memory_order_acquire)) {
        return -2;
    }
    if (!dev->running.load(std::memory_order_acquire)) {
        return -1;
    }
    return 0;
}

ZS2_API int zs2_get_latest_frame(Zs2Device* dev, Zs2FrameView* out_frame) {
    if (!dev || !out_frame) return -1;
    std::lock_guard<std::mutex> lk(dev->mtx);
    if (dev->latest_slot < 0) {
        return 0;
    }
    FrameSlot& slot = dev->slots[dev->latest_slot];
    slot.pin_count++;
    *out_frame = slot.view;
    return 1;
}

ZS2_API void zs2_release_frame(Zs2Device* dev, Zs2FrameView* frame) {
    if (!dev || !frame) return;
    const int sid = frame->_slot_id;
    frame->_slot_id = -1;
    if (sid < 0 || sid >= kNumSlots) return;
    std::lock_guard<std::mutex> lk(dev->mtx);
    if (dev->slots[sid].pin_count > 0) {
        dev->slots[sid].pin_count--;
    }
}

ZS2_API int zs2_reset_skeleton(Zs2Device* dev) {
    if (!dev || !dev->camera_opened) return -1;
    dev->reset_requested.store(true, std::memory_order_release);
    return 0;
}

ZS2_API void zs2_get_memory_rss_mb(const Zs2Device* dev, float* out_host_rss_mb, float* out_worker_rss_mb) {
    (void)dev;
    if (out_host_rss_mb) *out_host_rss_mb = read_current_rss_mb();
    if (out_worker_rss_mb) *out_worker_rss_mb = 0.0f;
}

ZS2_API const char* zs2_get_serial(const Zs2Device* dev) {
    return dev ? dev->serial_str.c_str() : "";
}

ZS2_API const char* zs2_get_model_name(const Zs2Device* dev) {
    return dev ? dev->model_name_str.c_str() : "";
}

ZS2_API const char* zs2_get_pipeline_name(const Zs2Device* dev) {
    return dev ? dev->pipeline_name_str.c_str() : "";
}

ZS2_API void zs2_get_resolution(const Zs2Device* dev, uint32_t* out_width, uint32_t* out_height) {
    if (out_width) *out_width = dev ? dev->width : 0u;
    if (out_height) *out_height = dev ? dev->height : 0u;
}

ZS2_API int zs2_get_body_format(const Zs2Device* dev) {
    return dev ? dev->cfg.body_format : ZS2_BODY_FORMAT_38;
}

ZS2_API void zs2_get_intrinsics(const Zs2Device* dev, Zs2CameraIntrinsics* out_depth, Zs2CameraIntrinsics* out_color) {
    if (!dev) return;
    if (out_depth) *out_depth = dev->calib.left;
    if (out_color) *out_color = dev->calib.left;
}

ZS2_API void zs2_get_stereo_calibration(const Zs2Device* dev, Zs2StereoCalibration* out_calib) {
    if (!dev || !out_calib) return;
    *out_calib = dev->calib;
}

ZS2_API void zs2_project_camera_to_depth(const Zs2Device* dev, const float pos_xyz[3], float out_uv[2]) {
    if (!dev || !out_uv) return;
    project_point_impl(dev->calib.left, dev->cfg.coordinate_system, dev->cfg.mirror_skeleton != 0, pos_xyz, out_uv);
}

ZS2_API void zs2_project_camera_to_color(const Zs2Device* dev, const float pos_xyz[3], float out_uv[2]) {
    if (!dev || !out_uv) return;
    project_point_impl(dev->calib.left, dev->cfg.coordinate_system, dev->cfg.mirror_skeleton != 0, pos_xyz, out_uv);
}

ZS2_API int zs2_map_depth_to_color(const Zs2Device* dev, int dx, int dy, float depth_mm, float out_color_uv[2]) {
    if (!dev || !out_color_uv || !std::isfinite(depth_mm) || depth_mm <= 0.0f) return -1;
    if (dx < 0 || dy < 0 || static_cast<uint32_t>(dx) >= dev->width || static_cast<uint32_t>(dy) >= dev->height) {
        return -1;
    }
    /* On ZED cameras, rectified left RGB and Depth share the exact same pixel grid. */
    out_color_uv[0] = static_cast<float>(dx);
    out_color_uv[1] = static_cast<float>(dy);
    return 0;
}

ZS2_API int zs2_deproject_depth_to_camera(const Zs2Device* dev, int dx, int dy, float depth_mm, float out_xyz[3]) {
    if (!dev) return -1;
    return deproject_pixel_impl(
        dev->calib.left, dev->cfg.coordinate_system, dev->cfg.mirror_skeleton != 0, dx, dy, depth_mm, out_xyz
    );
}

ZS2_API int zs2_joint_count_for_format(int body_format) {
    switch (body_format) {
        case ZS2_BODY_FORMAT_18: return ZS2_BODY_18_COUNT;
        case ZS2_BODY_FORMAT_34: return ZS2_BODY_34_COUNT;
        case ZS2_BODY_FORMAT_38: return ZS2_BODY_38_COUNT;
        default:                 return ZS2_BODY_38_COUNT;
    }
}

ZS2_API const char* zs2_joint_name(int body_format, int joint_index) {
    switch (body_format) {
        case ZS2_BODY_FORMAT_18:
            if (joint_index >= 0 && joint_index < ZS2_BODY_18_COUNT) return kBody18Names[joint_index];
            return "";
        case ZS2_BODY_FORMAT_34:
            if (joint_index >= 0 && joint_index < ZS2_BODY_34_COUNT) return kBody34Names[joint_index];
            return "";
        case ZS2_BODY_FORMAT_38:
        default:
            if (joint_index >= 0 && joint_index < ZS2_BODY_38_COUNT) return kBody38Names[joint_index];
            return "";
    }
}

} /* extern "C" */
