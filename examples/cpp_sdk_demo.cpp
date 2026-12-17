#include "zedskel2_sdk.h"

#include <cstdio>

int main() {
    Zs2Config cfg{};
    zs2_default_config(&cfg);
    cfg.resolution = ZS2_RESOLUTION_HD1080;
    cfg.fps = 30;
    cfg.depth_mode = ZS2_DEPTH_NEURAL;
    cfg.body_format = ZS2_BODY_FORMAT_38;
    cfg.body_model = ZS2_BODY_MODEL_ACCURATE;
    cfg.stream_flags = ZS2_STREAM_DEFAULT;

    zs2::Device dev(&cfg);
    dev.start();

    uint32_t w = 0, h = 0;
    zs2_get_resolution(dev.raw(), &w, &h);
    std::printf("Connected to %s (serial=%s, res=%ux%u, pipeline=%s)\n",
                zs2_get_model_name(dev.raw()),
                zs2_get_serial(dev.raw()),
                w, h,
                zs2_get_pipeline_name(dev.raw()));

    uint64_t last_seq = 0;
    for (int i = 0; i < 90; ++i) {
        zs2::ScopedFrame frame = dev.wait_frame(last_seq, 1000);
        if (!frame) continue;
        last_seq = frame->frame_seq;

        if (frame->body_count > 0) {
            const Zs2Body& b0 = frame->bodies[0];
            const Zs2Joint& pelvis = b0.joints[ZS2_B38_PELVIS];
            std::printf("[#%05llu] %.1f FPS | infer=%.2f ms | Bodies=%u | Pelvis=(%+.2f, %+.2f, %.2f m)\n",
                        static_cast<unsigned long long>(frame->frame_seq),
                        frame->sensor_fps, frame->skeleton_infer_ms, frame->body_count,
                        pelvis.pos[0], pelvis.pos[1], pelvis.pos[2]);
        } else if (i % 30 == 0) {
            std::printf("[#%05llu] %.1f FPS | infer=%.2f ms | Bodies=0\n",
                        static_cast<unsigned long long>(frame->frame_seq),
                        frame->sensor_fps, frame->skeleton_infer_ms);
        }
    }
    return 0;
}
