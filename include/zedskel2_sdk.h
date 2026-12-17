#ifndef ZEDSKEL2_SDK_H_
#define ZEDSKEL2_SDK_H_

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32) || defined(__CYGWIN__)
#  if defined(ZS2_SDK_EXPORTS)
#    define ZS2_API __declspec(dllexport)
#  elif defined(ZS2_SDK_STATIC)
#    define ZS2_API
#  else
#    define ZS2_API __declspec(dllimport)
#  endif
#elif defined(__GNUC__) && __GNUC__ >= 4
#  define ZS2_API __attribute__((visibility("default")))
#else
#  define ZS2_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define ZS2_MAX_BODIES         16
#define ZS2_MAX_JOINTS         38
#define ZS2_MAX_FUSION_CAMERAS 8
#define ZS2_BODY_18_COUNT      18
#define ZS2_BODY_34_COUNT      34
#define ZS2_BODY_38_COUNT      38

typedef enum Zs2TimestampClock {
    ZS2_CLOCK_SYSTEM        = 0,  /* sl::TIMESTAMP_CLOCK::SYSTEM_CLOCK (Unix epoch ns, default) */
    ZS2_CLOCK_MONOTONIC     = 1,  /* sl::TIMESTAMP_CLOCK::MONOTONIC_CLOCK (CLOCK_MONOTONIC / steady_clock) */
    ZS2_CLOCK_MONOTONIC_RAW = 2   /* sl::TIMESTAMP_CLOCK::MONOTONIC_RAW_CLOCK (raw hardware oscillator) */
} Zs2TimestampClock;

typedef enum Zs2Resolution {
    ZS2_RESOLUTION_HD2K   = 0,  /* 2208 x 1242 (up to 15 FPS) */
    ZS2_RESOLUTION_HD1080 = 1,  /* 1920 x 1080 (up to 30 FPS, default) */
    ZS2_RESOLUTION_HD720  = 2,  /* 1280 x 720  (up to 60 FPS) */
    ZS2_RESOLUTION_VGA    = 3   /* 672  x 376  (up to 100 FPS) */
} Zs2Resolution;

typedef enum Zs2DepthMode {
    ZS2_DEPTH_NONE         = 0,
    ZS2_DEPTH_NEURAL_LIGHT = 1,
    ZS2_DEPTH_NEURAL       = 2,  /* Default balanced official neural depth */
    ZS2_DEPTH_NEURAL_PLUS  = 3,
    ZS2_DEPTH_NEURAL_MAX   = 4,
    ZS2_DEPTH_PERFORMANCE  = 5,  /* Legacy fallback alias */
    ZS2_DEPTH_QUALITY      = 6,  /* Legacy fallback alias */
    ZS2_DEPTH_ULTRA        = 7   /* Legacy fallback alias */
} Zs2DepthMode;

typedef enum Zs2BodyFormat {
    ZS2_BODY_FORMAT_18 = 0,  /* Official sl::BODY_FORMAT::BODY_18 */
    ZS2_BODY_FORMAT_34 = 1,  /* Official sl::BODY_FORMAT::BODY_34 */
    ZS2_BODY_FORMAT_38 = 2   /* Official sl::BODY_FORMAT::BODY_38 (default) */
} Zs2BodyFormat;

typedef enum Zs2BodyModel {
    ZS2_BODY_MODEL_FAST     = 0,  /* Official sl::BODY_TRACKING_MODEL::HUMAN_BODY_FAST */
    ZS2_BODY_MODEL_MEDIUM   = 1,  /* Official sl::BODY_TRACKING_MODEL::HUMAN_BODY_MEDIUM */
    ZS2_BODY_MODEL_ACCURATE = 2   /* Official sl::BODY_TRACKING_MODEL::HUMAN_BODY_ACCURATE (default) */
} Zs2BodyModel;

typedef enum Zs2CoordinateSystem {
    ZS2_COORD_LEFT_HANDED_Y_UP  = 0,  /* +X right, +Y up, +Z forward (default, matches pykinectskel2) */
    ZS2_COORD_IMAGE             = 1,  /* +X right, +Y down, +Z forward */
    ZS2_COORD_RIGHT_HANDED_Y_UP = 2,  /* +X right, +Y up, -Z forward (OpenGL) */
    ZS2_COORD_RIGHT_HANDED_Z_UP = 3   /* +X right, +Y forward, +Z up (ROS-like) */
} Zs2CoordinateSystem;

typedef enum Zs2StreamFlags {
    ZS2_STREAM_DEPTH           = 0x01,  /* depth_mm (uint16) + depth_m (float32) */
    ZS2_STREAM_COLOR           = 0x02,  /* color_bgrx (left rectified BGRA/BGRX uint8) */
    ZS2_STREAM_COLOR_RIGHT     = 0x04,  /* color_right_bgrx (right rectified BGRA/BGRX uint8) */
    ZS2_STREAM_BODY            = 0x08,  /* bodies (official ZED 3D skeletons) */
    ZS2_STREAM_BODY_INDEX      = 0x10,  /* body_index (uint8 per-pixel body slot mask, 255=bg) */
    ZS2_STREAM_CONFIDENCE      = 0x20,  /* confidence (float32 per-pixel depth confidence 0..100) */
    ZS2_STREAM_SECONDARY_VIEWS = 0x40,  /* Fusion only: retrieve synchronized RGB/Depth for non-primary cameras too */
    ZS2_STREAM_DEFAULT         = (0x01 | 0x02 | 0x08),
    ZS2_STREAM_ALL             = (0x01 | 0x02 | 0x04 | 0x08 | 0x10 | 0x20)
} Zs2StreamFlags;

typedef enum Zs2FusionOriginMode {
    ZS2_FUSION_ORIGIN_PRIMARY_CAMERA = 0,  /* Re-anchor poses by inv(T_world_primary) so primary camera is (0,0,0) */
    ZS2_FUSION_ORIGIN_WORLD          = 1   /* Keep ZED360 / supplied world coordinate origin verbatim */
} Zs2FusionOriginMode;

typedef enum Zs2TrackingState {
    ZS2_TRACKING_NOT_TRACKED = 0,
    ZS2_TRACKING_INFERRED    = 1,
    ZS2_TRACKING_TRACKED     = 2
} Zs2TrackingState;

typedef enum Zs2ActionState {
    ZS2_ACTION_IDLE   = 0,
    ZS2_ACTION_MOVING = 1
} Zs2ActionState;

/* Official sl::BODY_38_PARTS indices (0..37) */
typedef enum Zs2Body38Joint {
    ZS2_B38_PELVIS              = 0,
    ZS2_B38_SPINE_1             = 1,
    ZS2_B38_SPINE_2             = 2,
    ZS2_B38_SPINE_3             = 3,
    ZS2_B38_NECK                = 4,
    ZS2_B38_NOSE                = 5,
    ZS2_B38_LEFT_EYE            = 6,
    ZS2_B38_RIGHT_EYE           = 7,
    ZS2_B38_LEFT_EAR            = 8,
    ZS2_B38_RIGHT_EAR           = 9,
    ZS2_B38_LEFT_CLAVICLE       = 10,
    ZS2_B38_RIGHT_CLAVICLE      = 11,
    ZS2_B38_LEFT_SHOULDER       = 12,
    ZS2_B38_RIGHT_SHOULDER      = 13,
    ZS2_B38_LEFT_ELBOW          = 14,
    ZS2_B38_RIGHT_ELBOW         = 15,
    ZS2_B38_LEFT_WRIST          = 16,
    ZS2_B38_RIGHT_WRIST         = 17,
    ZS2_B38_LEFT_HIP            = 18,
    ZS2_B38_RIGHT_HIP           = 19,
    ZS2_B38_LEFT_KNEE           = 20,
    ZS2_B38_RIGHT_KNEE          = 21,
    ZS2_B38_LEFT_ANKLE          = 22,
    ZS2_B38_RIGHT_ANKLE         = 23,
    ZS2_B38_LEFT_BIG_TOE        = 24,
    ZS2_B38_RIGHT_BIG_TOE       = 25,
    ZS2_B38_LEFT_SMALL_TOE      = 26,
    ZS2_B38_RIGHT_SMALL_TOE     = 27,
    ZS2_B38_LEFT_HEEL           = 28,
    ZS2_B38_RIGHT_HEEL          = 29,
    ZS2_B38_LEFT_HAND_THUMB_4   = 30,
    ZS2_B38_RIGHT_HAND_THUMB_4  = 31,
    ZS2_B38_LEFT_HAND_INDEX_1   = 32,
    ZS2_B38_RIGHT_HAND_INDEX_1  = 33,
    ZS2_B38_LEFT_HAND_MIDDLE_4  = 34,
    ZS2_B38_RIGHT_HAND_MIDDLE_4 = 35,
    ZS2_B38_LEFT_HAND_PINKY_1   = 36,
    ZS2_B38_RIGHT_HAND_PINKY_1  = 37
} Zs2Body38Joint;

/* Official sl::BODY_34_PARTS indices (0..33) */
typedef enum Zs2Body34Joint {
    ZS2_B34_PELVIS         = 0,
    ZS2_B34_NAVAL_SPINE    = 1,
    ZS2_B34_CHEST_SPINE    = 2,
    ZS2_B34_NECK           = 3,
    ZS2_B34_LEFT_CLAVICLE  = 4,
    ZS2_B34_LEFT_SHOULDER  = 5,
    ZS2_B34_LEFT_ELBOW     = 6,
    ZS2_B34_LEFT_WRIST     = 7,
    ZS2_B34_LEFT_HAND      = 8,
    ZS2_B34_LEFT_HANDTIP   = 9,
    ZS2_B34_LEFT_THUMB     = 10,
    ZS2_B34_RIGHT_CLAVICLE = 11,
    ZS2_B34_RIGHT_SHOULDER = 12,
    ZS2_B34_RIGHT_ELBOW    = 13,
    ZS2_B34_RIGHT_WRIST    = 14,
    ZS2_B34_RIGHT_HAND     = 15,
    ZS2_B34_RIGHT_HANDTIP  = 16,
    ZS2_B34_RIGHT_THUMB    = 17,
    ZS2_B34_LEFT_HIP       = 18,
    ZS2_B34_LEFT_KNEE      = 19,
    ZS2_B34_LEFT_ANKLE     = 20,
    ZS2_B34_LEFT_FOOT      = 21,
    ZS2_B34_RIGHT_HIP      = 22,
    ZS2_B34_RIGHT_KNEE     = 23,
    ZS2_B34_RIGHT_ANKLE    = 24,
    ZS2_B34_RIGHT_FOOT     = 25,
    ZS2_B34_HEAD           = 26,
    ZS2_B34_NOSE           = 27,
    ZS2_B34_LEFT_EYE       = 28,
    ZS2_B34_LEFT_EAR       = 29,
    ZS2_B34_RIGHT_EYE      = 30,
    ZS2_B34_RIGHT_EAR      = 31,
    ZS2_B34_LEFT_HEEL      = 32,
    ZS2_B34_RIGHT_HEEL     = 33
} Zs2Body34Joint;

/* Official sl::BODY_18_PARTS indices (0..17) */
typedef enum Zs2Body18Joint {
    ZS2_B18_NOSE           = 0,
    ZS2_B18_NECK           = 1,
    ZS2_B18_RIGHT_SHOULDER = 2,
    ZS2_B18_RIGHT_ELBOW    = 3,
    ZS2_B18_RIGHT_WRIST    = 4,
    ZS2_B18_LEFT_SHOULDER  = 5,
    ZS2_B18_LEFT_ELBOW     = 6,
    ZS2_B18_LEFT_WRIST     = 7,
    ZS2_B18_RIGHT_HIP      = 8,
    ZS2_B18_RIGHT_KNEE     = 9,
    ZS2_B18_RIGHT_ANKLE    = 10,
    ZS2_B18_LEFT_HIP       = 11,
    ZS2_B18_LEFT_KNEE      = 12,
    ZS2_B18_LEFT_ANKLE     = 13,
    ZS2_B18_RIGHT_EYE      = 14,
    ZS2_B18_LEFT_EYE       = 15,
    ZS2_B18_RIGHT_EAR      = 16,
    ZS2_B18_LEFT_EAR       = 17
} Zs2Body18Joint;

typedef struct Zs2CameraIntrinsics {
    float    fx, fy;
    float    cx, cy;
    float    k1, k2, p1, p2, k3;
    float    v_fov, h_fov, d_fov;
    uint32_t width;
    uint32_t height;
} Zs2CameraIntrinsics;

typedef struct Zs2StereoCalibration {
    Zs2CameraIntrinsics left;
    Zs2CameraIntrinsics right;
    float baseline_m;
    float translation_m[3];
    float rotation_vec[3];
    float _reserved;
} Zs2StereoCalibration;

typedef struct Zs2DeviceInfo {
    uint32_t serial_number;
    int32_t  camera_model;
    int32_t  camera_state;
    int32_t  input_type;
    int32_t  device_id;
    int32_t  _reserved;
    char     serial_str[32];
    char     model_name[64];
    char     path[128];
} Zs2DeviceInfo;

typedef struct Zs2Joint {
    float    pos[3];          /* 3D position in meters (default: +X right, +Y up, +Z forward) */
    float    quat[4];         /* Local joint orientation quaternion (x, y, z, w) from official body fitting */
    float    depth_uv[2];     /* Projected pixel (u, v) on Depth image (rectified left grid) */
    float    color_uv[2];     /* Projected pixel (u, v) on Color image (rectified left grid) */
    float    confidence;      /* Official per-joint confidence [0..100], or 0.0f if unavailable */
    uint32_t tracking_state;  /* Zs2TrackingState: 0=NotTracked, 1=Inferred, 2=Tracked */
    float    _reserved;
} Zs2Joint;

typedef struct Zs2Body {
    uint64_t tracking_id;
    uint8_t  is_tracked;
    uint8_t  slot_index;
    uint16_t joint_count;
    uint32_t clipped_edges;            /* 1=Right, 2=Left, 4=Top, 8=Bottom */
    float    confidence;               /* Overall body detection confidence [0..100] */
    uint32_t action_state;             /* Zs2ActionState */
    float    root_pos[3];              /* Body root 3D position (meters) */
    float    root_vel[3];              /* Body root 3D velocity (m/s) */
    float    global_root_orientation[4]; /* Global root orientation quaternion (x, y, z, w) */
    float    bbox_2d[4];               /* [x_min, y_min, x_max, y_max] in left image pixels */
    Zs2Joint joints[ZS2_MAX_JOINTS];
} Zs2Body;

typedef struct Zs2FrameView {
    uint64_t        frame_seq;
    double          timestamp_sec;               /* Host monotonic clock at frame acquire (seconds) */
    uint64_t        image_timestamp_ns;          /* Raw official zed.getTimestamp(TIME_REFERENCE::IMAGE) (ns) */
    uint64_t        skeleton_timestamp_ns;       /* Raw official bodies.timestamp (ns, 0 if body tracking disabled) */
    uint64_t        imu_timestamp_ns;            /* Raw official sensors_data.imu.timestamp at IMAGE ref (ns, 0 if unavailable) */
    uint64_t        exposure_end_timestamp_ns;   /* Per-frame center-row exposure-end host timestamp: (imu_timestamp_ns + image_timestamp_ns) / 2 when image_sync_trigger==1, else image_timestamp_ns */
    uint64_t        host_receive_timestamp_ns;   /* Raw host Unix wall-clock timestamp immediately after grab() (ns) */
    float           sensor_fps;
    float           skeleton_fps;
    float           skeleton_infer_ms;           /* Per-frame grab + body retrieval duration (ms) */
    uint32_t        stream_flags;
    uint32_t        width;
    uint32_t        height;
    uint32_t        body_format;                 /* Zs2BodyFormat */
    uint32_t        body_count;

    /* Zero-copy pointers into pinned 4-slot C++ ring buffer (valid until zs2_release_frame) */
    const uint8_t*  color_bgrx;                  /* height * width * 4 uint8 (BGRA/BGRX), or NULL */
    const uint8_t*  color_right_bgrx;            /* height * width * 4 uint8 (BGRA/BGRX), or NULL */
    const uint16_t* depth_mm;                    /* height * width uint16 millimeters (0=invalid), or NULL */
    const float*    depth_m;                     /* height * width float32 meters (NaN/<=0=invalid), or NULL */
    const float*    confidence;                  /* height * width float32 [0..100], or NULL */
    const uint8_t*  body_index;                  /* height * width uint8 (0..15=slot, 255=bg), or NULL */

    float           floor_clip_plane[4];         /* (a, b, c, d) floor plane equation in camera space */
    float           up_vector[4];                /* Normalized up/gravity direction from IMU */
    float           imu_linear_accel[3];         /* Linear acceleration (m/s^2) */
    float           imu_angular_vel[3];          /* Angular velocity (deg/s) */
    float           imu_orientation[4];          /* Fused IMU quaternion (x, y, z, w) */
    uint32_t        imu_valid;                   /* 1 if IMU sample populated, 0 otherwise */
    uint32_t        image_sync_trigger;          /* Raw official sensors_data.image_sync_trigger (1 = hardware VSYNC strobe) */

    Zs2Body         bodies[ZS2_MAX_BODIES];

    /* Internal pin token — do not modify */
    int32_t         _slot_id;
    int32_t         _reserved;
} Zs2FrameView;

typedef struct Zs2Config {
    const char* serial;                          /* NULL = open first available ZED camera */
    const char* svo_path;                        /* Optional .svo/.svo2 file path for offline replay (NULL = live) */
    int32_t     resolution;                      /* Zs2Resolution (default: ZS2_RESOLUTION_HD1080) */
    int32_t     fps;                             /* Target FPS (default: 30; 0 = SDK default for resolution) */
    int32_t     depth_mode;                      /* Zs2DepthMode (default: ZS2_DEPTH_NEURAL) */
    int32_t     body_format;                     /* Zs2BodyFormat (default: ZS2_BODY_FORMAT_38) */
    int32_t     body_model;                      /* Zs2BodyModel (default: ZS2_BODY_MODEL_ACCURATE) */
    int32_t     coordinate_system;               /* Zs2CoordinateSystem (default: ZS2_COORD_LEFT_HANDED_Y_UP) */
    uint32_t    stream_flags;                    /* Bitmask of Zs2StreamFlags (default: ZS2_STREAM_DEFAULT) */
    int32_t     enable_body_fitting;             /* 1 = enable official body fitting & joint quaternions (default: 1) */
    int32_t     enable_body_tracking_id;         /* 1 = persistent cross-frame body IDs (default: 1) */
    int32_t     enable_floor_detection;          /* 1 = estimate floor_clip_plane on startup/reset (default: 1) */
    int32_t     rotate_180;                      /* 0 = upright (default), 1 = upside-down mount (FLIP_MODE::ON) */
    int32_t     mirror_skeleton;                 /* 0 = native optical alignment (default), 1 = horizontal flip */
    int32_t     minimum_keypoints_threshold;     /* -1 = SDK default (0) */
    int32_t     sdk_gpu_id;                      /* -1 = auto-select best NVIDIA GPU */
    int32_t     sdk_verbose;                     /* 0 = quiet (default), 1+ = SDK verbose logging */
    float       detection_confidence_threshold;  /* [0..100], default: 40.0f */
    float       skeleton_smoothing;              /* [0..1], default: 0.0f */
    float       max_range_m;                     /* Body tracking max range in meters (-1.0f = SDK default) */
    float       depth_min_m;                     /* Min depth distance in meters (default: 0.3f) */
    float       depth_max_m;                     /* Max depth distance in meters (default: 10.0f) */
} Zs2Config;

typedef struct Zs2Device Zs2Device;

ZS2_API void        zs2_default_config(Zs2Config* out_cfg);
ZS2_API int         zs2_list_devices(Zs2DeviceInfo* out_devices, int max_devices);
ZS2_API const char* zs2_get_sdk_version(void);
ZS2_API uint64_t    zs2_get_current_timestamp_ns(void);
ZS2_API uint64_t    zs2_get_exposure_end_timestamp_ns(const Zs2FrameView* frame);
ZS2_API int         zs2_set_timestamp_clock(int clock_mode);
ZS2_API int         zs2_get_timestamp_clock(void);

ZS2_API Zs2Device*  zs2_open(const Zs2Config* cfg, char* err_buf, size_t err_cap);
ZS2_API void        zs2_close(Zs2Device* dev);

ZS2_API int         zs2_start(Zs2Device* dev, char* err_buf, size_t err_cap);
ZS2_API void        zs2_stop(Zs2Device* dev);

/* Blocks up to timeout_ms for a newer frame than last_seq; returns 1 on success, 0 on timeout, <0 on error. */
ZS2_API int         zs2_wait_frame(Zs2Device* dev, uint64_t last_seq, int32_t timeout_ms, Zs2FrameView* out_frame);
/* Non-blocking grab of the most recent completed frame; returns 1 if available, 0 if none yet. */
ZS2_API int         zs2_get_latest_frame(Zs2Device* dev, Zs2FrameView* out_frame);
ZS2_API void        zs2_release_frame(Zs2Device* dev, Zs2FrameView* frame);

/* Request official body tracker reset (re-initializes tracking IDs and floor plane safely on capture thread). */
ZS2_API int         zs2_reset_skeleton(Zs2Device* dev);
ZS2_API void        zs2_get_memory_rss_mb(const Zs2Device* dev, float* out_host_rss_mb, float* out_worker_rss_mb);

/* Metadata & calibration (thread-safe after zs2_open). */
ZS2_API const char* zs2_get_serial(const Zs2Device* dev);
ZS2_API const char* zs2_get_model_name(const Zs2Device* dev);
ZS2_API const char* zs2_get_pipeline_name(const Zs2Device* dev);
ZS2_API void        zs2_get_resolution(const Zs2Device* dev, uint32_t* out_width, uint32_t* out_height);
ZS2_API int         zs2_get_body_format(const Zs2Device* dev);
ZS2_API void        zs2_get_intrinsics(const Zs2Device* dev, Zs2CameraIntrinsics* out_depth, Zs2CameraIntrinsics* out_color);
ZS2_API void        zs2_get_stereo_calibration(const Zs2Device* dev, Zs2StereoCalibration* out_calib);

/* Coordinate projection utilities (thread-safe after zs2_open). */
ZS2_API void        zs2_project_camera_to_depth(const Zs2Device* dev, const float pos_xyz[3], float out_uv[2]);
ZS2_API void        zs2_project_camera_to_color(const Zs2Device* dev, const float pos_xyz[3], float out_uv[2]);
ZS2_API int         zs2_map_depth_to_color(const Zs2Device* dev, int dx, int dy, float depth_mm, float out_color_uv[2]);
ZS2_API int         zs2_deproject_depth_to_camera(const Zs2Device* dev, int dx, int dy, float depth_mm, float out_xyz[3]);

ZS2_API int         zs2_joint_count_for_format(int body_format);
ZS2_API const char* zs2_joint_name(int body_format, int joint_index);

/* =========================================================================
 * Multi-Camera Fusion API (`sl::Fusion` official multi-camera body fusion)
 * ========================================================================= */

typedef struct Zs2FusionCameraSpec {
    const char* serial;            /* Camera serial string (e.g. "36643521") */
    const char* svo_path;          /* Optional .svo/.svo2 path (NULL = live USB camera) */
    const char* ip_address;        /* Optional LAN sender IP (NULL = local INTRA_PROCESS shared memory) */
    uint16_t    port;              /* Optional LAN sender port (0 = INTRA_PROCESS) */
    uint8_t     has_pose;          /* 1 = use pose_4x4 below, 0 = Identity */
    uint8_t     override_gravity;  /* 0 = IMU gravity leveled (default), 1 = strict rigid extrinsic matrix */
    int32_t     rotate_180;        /* 0 = upright, 1 = upside-down mount (FLIP_MODE::ON) */
    int32_t     sdk_gpu_id;        /* -1 = inherit Zs2FusionConfig.sdk_gpu_id */
    int32_t     _pad;
    float       pose_4x4[16];      /* Row-major 4x4 T_world_cam in meters (when has_pose == 1) */
} Zs2FusionCameraSpec;

typedef struct Zs2FusionConfig {
    const char*                config_json_path;               /* Optional official ZED360 JSON path (NULL = use cameras[] or auto-discover) */
    const char*                primary_serial;                 /* Optional primary camera serial (NULL = first camera) */
    const Zs2FusionCameraSpec* cameras;                        /* Programmatic camera specs when config_json_path == NULL */
    uint32_t                   camera_count;                   /* 0 with config_json_path == NULL => auto-discover all connected ZED cameras */
    int32_t                    origin_mode;                    /* Zs2FusionOriginMode (default: ZS2_FUSION_ORIGIN_PRIMARY_CAMERA) */
    int32_t                    resolution;                     /* Zs2Resolution (default: ZS2_RESOLUTION_HD1080) */
    int32_t                    fps;                            /* Target FPS (default: 30) */
    int32_t                    depth_mode;                     /* Zs2DepthMode (default: ZS2_DEPTH_NEURAL) */
    int32_t                    body_format;                    /* Zs2BodyFormat (default: ZS2_BODY_FORMAT_38) */
    int32_t                    body_model;                     /* Zs2BodyModel (default: ZS2_BODY_MODEL_ACCURATE) */
    int32_t                    coordinate_system;              /* Zs2CoordinateSystem (default: ZS2_COORD_LEFT_HANDED_Y_UP) */
    uint32_t                   stream_flags;                   /* Bitmask of Zs2StreamFlags (default: ZS2_STREAM_DEFAULT) */
    int32_t                    enable_body_fitting;            /* 1 = official fusion body fitting & orientations (default: 1) */
    int32_t                    enable_body_tracking_id;        /* 1 = persistent cross-camera body tracking IDs (default: 1) */
    int32_t                    override_gravity;               /* -1 = keep JSON/spec value (default), 0 = force false, 1 = force true */
    int32_t                    minimum_keypoints_threshold;    /* Fusion skeleton_minimum_allowed_keypoints (-1 = SDK default) */
    int32_t                    minimum_cameras_threshold;      /* Fusion skeleton_minimum_allowed_camera (-1 = SDK default) */
    int32_t                    sdk_gpu_id;                     /* -1 = auto-select best NVIDIA GPU */
    int32_t                    sdk_verbose;                    /* 0 = quiet */
    float                      detection_confidence_threshold; /* Per-camera detector threshold [0..100] (default: 40.0f) */
    float                      skeleton_smoothing;             /* Fusion skeleton_smoothing [0..1] (default: 0.0f) */
    float                      depth_min_m;                    /* Default: 0.3f */
    float                      depth_max_m;                    /* Default: 10.0f */
    float                      sync_window_ms;                 /* SynchronizationParameter::windows_size (0.0f = SDK auto) */
    float                      max_lateness_ms;                /* SynchronizationParameter::maximum_lateness (default: 50.0f) */
} Zs2FusionConfig;

typedef struct Zs2FusionCameraMetrics {
    uint64_t image_timestamp_ns;
    uint64_t imu_timestamp_ns;
    uint64_t exposure_end_timestamp_ns;
    uint32_t serial_number;
    uint32_t image_sync_trigger;
    int32_t  sender_state;          /* sl::SENDER_ERROR_CODE (0 = SUCCESS) */
    uint32_t is_present;
    float    received_fps;
    float    received_latency_ms;
    float    synced_latency_ms;
    float    ratio_detection;
    float    delta_ts_ms;
    uint32_t width;
    uint32_t height;
    uint32_t is_primary;
    uint32_t _pad0;
    uint32_t _pad1;
} Zs2FusionCameraMetrics;

typedef struct Zs2FusionCameraFrame {
    Zs2FusionCameraMetrics metrics;
    const uint8_t*         color_bgrx;  /* Synchronized left BGRA (H*W*4) or NULL */
    const uint16_t*        depth_mm;    /* Synchronized depth mm (H*W) or NULL */
    const float*           depth_m;     /* Synchronized depth m (H*W) or NULL */
} Zs2FusionCameraFrame;

typedef struct Zs2FusionFrameView {
    Zs2FrameView         base;                          /* Standard single-device view (primary RGB/Depth/timestamps + fused 3D bodies) */
    float                mean_camera_fused;             /* Mean cameras contributing per second (sl::FusionMetrics) */
    float                mean_stdev_between_camera_ms;  /* Sync timestamp stdev across cameras (ms) */
    uint32_t             camera_count;
    uint32_t             primary_camera_index;
    Zs2FusionCameraFrame cameras[ZS2_MAX_FUSION_CAMERAS];
} Zs2FusionFrameView;

typedef struct Zs2FusionDevice Zs2FusionDevice;

ZS2_API void             zs2_fusion_default_config(Zs2FusionConfig* out_cfg);
ZS2_API Zs2FusionDevice* zs2_fusion_open(const Zs2FusionConfig* cfg, char* err_buf, size_t err_cap);
ZS2_API void             zs2_fusion_close(Zs2FusionDevice* dev);

ZS2_API int              zs2_fusion_start(Zs2FusionDevice* dev, char* err_buf, size_t err_cap);
ZS2_API void             zs2_fusion_stop(Zs2FusionDevice* dev);

ZS2_API int              zs2_fusion_wait_frame(Zs2FusionDevice* dev, uint64_t last_seq, int32_t timeout_ms, Zs2FusionFrameView* out_frame);
ZS2_API int              zs2_fusion_get_latest_frame(Zs2FusionDevice* dev, Zs2FusionFrameView* out_frame);
ZS2_API void             zs2_fusion_release_frame(Zs2FusionDevice* dev, Zs2FusionFrameView* frame);

ZS2_API int              zs2_fusion_reset_skeleton(Zs2FusionDevice* dev);
ZS2_API void             zs2_fusion_get_memory_rss_mb(const Zs2FusionDevice* dev, float* out_host_rss_mb, float* out_worker_rss_mb);

/* Metadata, calibration & poses (thread-safe after zs2_fusion_open). */
ZS2_API const char*      zs2_fusion_get_primary_serial(const Zs2FusionDevice* dev);
ZS2_API const char*      zs2_fusion_get_pipeline_name(const Zs2FusionDevice* dev);
ZS2_API int              zs2_fusion_get_camera_count(const Zs2FusionDevice* dev);
ZS2_API const char*      zs2_fusion_get_camera_serial(const Zs2FusionDevice* dev, int camera_index);
ZS2_API int              zs2_fusion_get_camera_pose(const Zs2FusionDevice* dev, int camera_index, float out_pose_4x4[16]);
ZS2_API void             zs2_fusion_get_resolution(const Zs2FusionDevice* dev, uint32_t* out_width, uint32_t* out_height);
ZS2_API int              zs2_fusion_get_body_format(const Zs2FusionDevice* dev);
ZS2_API void             zs2_fusion_get_intrinsics(const Zs2FusionDevice* dev, Zs2CameraIntrinsics* out_depth, Zs2CameraIntrinsics* out_color);
ZS2_API int              zs2_fusion_get_camera_intrinsics(const Zs2FusionDevice* dev, int camera_index, Zs2CameraIntrinsics* out_intr);
ZS2_API void             zs2_fusion_get_stereo_calibration(const Zs2FusionDevice* dev, Zs2StereoCalibration* out_calib);

/* Projection utilities (project 3D Fusion-frame point onto primary camera, or deproject primary depth into Fusion frame). */
ZS2_API void             zs2_fusion_project_camera_to_depth(const Zs2FusionDevice* dev, const float pos_xyz[3], float out_uv[2]);
ZS2_API void             zs2_fusion_project_camera_to_color(const Zs2FusionDevice* dev, const float pos_xyz[3], float out_uv[2]);
ZS2_API int              zs2_fusion_map_depth_to_color(const Zs2FusionDevice* dev, int dx, int dy, float depth_mm, float out_color_uv[2]);
ZS2_API int              zs2_fusion_deproject_depth_to_camera(const Zs2FusionDevice* dev, int dx, int dy, float depth_mm, float out_xyz[3]);

#ifdef __cplusplus
} /* extern "C" */

#include <stdexcept>
#include <string>

namespace zs2 {

class ScopedFrame {
public:
    ScopedFrame() : dev_(nullptr), valid_(false) { view_._slot_id = -1; }
    ScopedFrame(Zs2Device* dev, const Zs2FrameView& v) : dev_(dev), view_(v), valid_(true) {}
    ~ScopedFrame() { release(); }

    ScopedFrame(const ScopedFrame&) = delete;
    ScopedFrame& operator=(const ScopedFrame&) = delete;

    ScopedFrame(ScopedFrame&& other) noexcept : dev_(other.dev_), view_(other.view_), valid_(other.valid_) {
        other.dev_ = nullptr;
        other.valid_ = false;
        other.view_._slot_id = -1;
    }
    ScopedFrame& operator=(ScopedFrame&& other) noexcept {
        if (this != &other) {
            release();
            dev_ = other.dev_;
            view_ = other.view_;
            valid_ = other.valid_;
            other.dev_ = nullptr;
            other.valid_ = false;
            other.view_._slot_id = -1;
        }
        return *this;
    }

    void release() {
        if (valid_ && dev_ != nullptr) {
            zs2_release_frame(dev_, &view_);
        }
        dev_ = nullptr;
        valid_ = false;
        view_._slot_id = -1;
    }

    explicit operator bool() const { return valid_; }
    const Zs2FrameView& get() const { return view_; }
    const Zs2FrameView* operator->() const { return &view_; }

private:
    Zs2Device*   dev_;
    Zs2FrameView view_{};
    bool         valid_;
};

class Device {
public:
    explicit Device(const Zs2Config* cfg = nullptr) {
        char err[512] = {0};
        dev_ = zs2_open(cfg, err, sizeof(err));
        if (!dev_) {
            throw std::runtime_error(std::string("zs2_open failed: ") + err);
        }
    }
    ~Device() {
        if (dev_) {
            zs2_close(dev_);
            dev_ = nullptr;
        }
    }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;

    void start() {
        char err[512] = {0};
        if (zs2_start(dev_, err, sizeof(err)) != 0) {
            throw std::runtime_error(std::string("zs2_start failed: ") + err);
        }
    }
    void stop() { zs2_stop(dev_); }
    void reset_skeleton() { zs2_reset_skeleton(dev_); }

    ScopedFrame wait_frame(uint64_t last_seq = 0, int32_t timeout_ms = 1000) {
        Zs2FrameView v{};
        if (zs2_wait_frame(dev_, last_seq, timeout_ms, &v) == 1) {
            return ScopedFrame(dev_, v);
        }
        return ScopedFrame();
    }

    Zs2Device* raw() const { return dev_; }

private:
    Zs2Device* dev_{nullptr};
};

class ScopedFusionFrame {
public:
    ScopedFusionFrame() : dev_(nullptr), valid_(false) { view_.base._slot_id = -1; }
    ScopedFusionFrame(Zs2FusionDevice* dev, const Zs2FusionFrameView& v) : dev_(dev), view_(v), valid_(true) {}
    ~ScopedFusionFrame() { release(); }

    ScopedFusionFrame(const ScopedFusionFrame&) = delete;
    ScopedFusionFrame& operator=(const ScopedFusionFrame&) = delete;

    ScopedFusionFrame(ScopedFusionFrame&& other) noexcept
        : dev_(other.dev_), view_(other.view_), valid_(other.valid_) {
        other.dev_ = nullptr;
        other.valid_ = false;
        other.view_.base._slot_id = -1;
    }
    ScopedFusionFrame& operator=(ScopedFusionFrame&& other) noexcept {
        if (this != &other) {
            release();
            dev_ = other.dev_;
            view_ = other.view_;
            valid_ = other.valid_;
            other.dev_ = nullptr;
            other.valid_ = false;
            other.view_.base._slot_id = -1;
        }
        return *this;
    }

    void release() {
        if (valid_ && dev_ != nullptr) {
            zs2_fusion_release_frame(dev_, &view_);
        }
        dev_ = nullptr;
        valid_ = false;
        view_.base._slot_id = -1;
    }

    explicit operator bool() const { return valid_; }
    const Zs2FusionFrameView& get() const { return view_; }
    const Zs2FusionFrameView* operator->() const { return &view_; }

private:
    Zs2FusionDevice*   dev_;
    Zs2FusionFrameView view_{};
    bool               valid_;
};

class FusionDevice {
public:
    explicit FusionDevice(const Zs2FusionConfig* cfg = nullptr) {
        char err[512] = {0};
        dev_ = zs2_fusion_open(cfg, err, sizeof(err));
        if (!dev_) {
            throw std::runtime_error(std::string("zs2_fusion_open failed: ") + err);
        }
    }
    ~FusionDevice() {
        if (dev_) {
            zs2_fusion_close(dev_);
            dev_ = nullptr;
        }
    }
    FusionDevice(const FusionDevice&) = delete;
    FusionDevice& operator=(const FusionDevice&) = delete;

    void start() {
        char err[512] = {0};
        if (zs2_fusion_start(dev_, err, sizeof(err)) != 0) {
            throw std::runtime_error(std::string("zs2_fusion_start failed: ") + err);
        }
    }
    void stop() { zs2_fusion_stop(dev_); }
    void reset_skeleton() { zs2_fusion_reset_skeleton(dev_); }

    ScopedFusionFrame wait_frame(uint64_t last_seq = 0, int32_t timeout_ms = 1000) {
        Zs2FusionFrameView v{};
        if (zs2_fusion_wait_frame(dev_, last_seq, timeout_ms, &v) == 1) {
            return ScopedFusionFrame(dev_, v);
        }
        return ScopedFusionFrame();
    }

    Zs2FusionDevice* raw() const { return dev_; }

private:
    Zs2FusionDevice* dev_{nullptr};
};

} /* namespace zs2 */
#endif /* __cplusplus */

#endif /* ZEDSKEL2_SDK_H_ */
