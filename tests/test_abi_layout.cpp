#include "zedskel2_sdk.h"

#include <cassert>
#include <cstddef>
#include <cstdio>
#include <cstring>

int main() {
    assert(sizeof(Zs2CameraIntrinsics) == 56);
    assert(sizeof(Zs2StereoCalibration) == 144);
    assert(sizeof(Zs2DeviceInfo) == 248);
    assert(sizeof(Zs2Joint) == 56);
    assert(sizeof(Zs2Body) == 2208);

#if INTPTR_MAX == INT64_MAX
    assert(sizeof(Zs2Config) == 96);
    assert(offsetof(Zs2Config, depth_max_m) == 92);
    assert(sizeof(Zs2FrameView) == 35552);
    assert(offsetof(Zs2FrameView, image_timestamp_ns) == 16);
    assert(offsetof(Zs2FrameView, skeleton_timestamp_ns) == 24);
    assert(offsetof(Zs2FrameView, imu_timestamp_ns) == 32);
    assert(offsetof(Zs2FrameView, exposure_end_timestamp_ns) == 40);
    assert(offsetof(Zs2FrameView, host_receive_timestamp_ns) == 48);
    assert(offsetof(Zs2FrameView, color_bgrx) == 88);
    assert(offsetof(Zs2FrameView, image_sync_trigger) == 212);
    assert(offsetof(Zs2FrameView, bodies) == 216);
    assert(offsetof(Zs2FrameView, _slot_id) == 35544);

    assert(sizeof(Zs2FusionCameraSpec) == 104);
    assert(offsetof(Zs2FusionCameraSpec, pose_4x4) == 40);
    assert(sizeof(Zs2FusionConfig) == 112);
    assert(offsetof(Zs2FusionConfig, max_lateness_ms) == 108);
    assert(sizeof(Zs2FusionCameraMetrics) == 80);
    assert(sizeof(Zs2FusionCameraFrame) == 104);
    assert(sizeof(Zs2FusionFrameView) == 36400);
    assert(offsetof(Zs2FusionFrameView, base) == 0);
    assert(offsetof(Zs2FusionFrameView, mean_camera_fused) == 35552);
    assert(offsetof(Zs2FusionFrameView, cameras) == 35568);
#endif

    Zs2FrameView fv{};
    fv.image_timestamp_ns = 1797500000250000000ULL;
    fv.imu_timestamp_ns   = 1797500000218500000ULL;
    fv.image_sync_trigger = 1u;
    assert(zs2_get_exposure_end_timestamp_ns(&fv) == 1797500000234250000ULL);
    fv.image_sync_trigger = 0u;
    assert(zs2_get_exposure_end_timestamp_ns(&fv) == 1797500000250000000ULL);

    Zs2Config cfg{};
    cfg.resolution = 99;
    cfg.fps = 123;
    cfg.depth_mode = 99;
    cfg.body_format = 99;
    cfg.body_model = 99;
    cfg.stream_flags = 0;
    cfg.rotate_180 = 1;

    zs2_default_config(&cfg);
    assert(cfg.resolution == ZS2_RESOLUTION_HD1080);
    assert(cfg.fps == 30);
    assert(cfg.depth_mode == ZS2_DEPTH_NEURAL);
    assert(cfg.body_format == ZS2_BODY_FORMAT_38);
    assert(cfg.body_model == ZS2_BODY_MODEL_ACCURATE);
    assert(cfg.coordinate_system == ZS2_COORD_LEFT_HANDED_Y_UP);
    assert(cfg.stream_flags == ZS2_STREAM_DEFAULT);
    assert(cfg.enable_body_fitting == 1);
    assert(cfg.enable_body_tracking_id == 1);
    assert(cfg.enable_floor_detection == 1);
    assert(cfg.rotate_180 == 0);
    assert(cfg.mirror_skeleton == 0);

    Zs2FusionConfig fcfg{};
    fcfg.resolution = 99;
    fcfg.origin_mode = 99;
    fcfg.stream_flags = 0;
    zs2_fusion_default_config(&fcfg);
    assert(fcfg.origin_mode == ZS2_FUSION_ORIGIN_PRIMARY_CAMERA);
    assert(fcfg.resolution == ZS2_RESOLUTION_HD1080);
    assert(fcfg.fps == 30);
    assert(fcfg.depth_mode == ZS2_DEPTH_NEURAL);
    assert(fcfg.body_format == ZS2_BODY_FORMAT_38);
    assert(fcfg.body_model == ZS2_BODY_MODEL_ACCURATE);
    assert(fcfg.coordinate_system == ZS2_COORD_LEFT_HANDED_Y_UP);
    assert(fcfg.stream_flags == ZS2_STREAM_DEFAULT);
    assert(fcfg.enable_body_fitting == 1);
    assert(fcfg.enable_body_tracking_id == 1);
    assert(fcfg.override_gravity == -1);
    assert(fcfg.max_lateness_ms == 50.0f);

    assert(zs2_get_timestamp_clock() == ZS2_CLOCK_SYSTEM);
    assert(zs2_get_current_timestamp_ns() > 1000000000000000000ULL);

    assert(zs2_joint_count_for_format(ZS2_BODY_FORMAT_18) == 18);
    assert(zs2_joint_count_for_format(ZS2_BODY_FORMAT_34) == 34);
    assert(zs2_joint_count_for_format(ZS2_BODY_FORMAT_38) == 38);

    assert(std::strcmp(zs2_joint_name(ZS2_BODY_FORMAT_38, ZS2_B38_PELVIS), "Pelvis") == 0);
    assert(std::strcmp(zs2_joint_name(ZS2_BODY_FORMAT_38, ZS2_B38_RIGHT_HAND_PINKY_1), "RightHandPinky1") == 0);
    assert(std::strcmp(zs2_joint_name(ZS2_BODY_FORMAT_34, ZS2_B34_HEAD), "Head") == 0);
    assert(std::strcmp(zs2_joint_name(ZS2_BODY_FORMAT_18, ZS2_B18_NOSE), "Nose") == 0);

    const char* ver = zs2_get_sdk_version();
    assert(ver != nullptr && ver[0] != '\0');
    std::printf("RESULT: C ABI LAYOUT CHECK PASSED (ZED SDK %s).\n", ver);
    return 0;
}
