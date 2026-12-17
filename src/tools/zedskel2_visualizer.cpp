#include "zedskel2_sdk.h"

#include <opencv2/core.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <cmath>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

namespace {

std::vector<std::pair<int, int>> bones_for_format(int fmt) {
    if (fmt == ZS2_BODY_FORMAT_18) {
        return {
            {0,1},{1,2},{2,3},{3,4},{1,5},{5,6},{6,7},
            {2,8},{8,9},{9,10},{5,11},{11,12},{12,13},
            {2,5},{8,11},{0,14},{14,16},{0,15},{15,17}
        };
    }
    if (fmt == ZS2_BODY_FORMAT_34) {
        return {
            {0,1},{1,2},
            {2,4},{4,5},{5,6},{6,7},{7,8},{8,9},{7,10},
            {2,11},{11,12},{12,13},{13,14},{14,15},{15,16},{14,17},
            {0,18},{18,19},{19,20},{20,21},
            {0,22},{22,23},{23,24},{24,25},
            {2,3},{3,26},{26,27},{27,28},{28,29},{27,30},{30,31},
            {20,32},{24,33},{32,21},{33,25}
        };
    }
    return {
        {0,1},{1,2},{2,3},{3,4},
        {4,5},{5,6},{6,8},{5,7},{7,9},
        {3,10},{10,12},{12,14},{14,16},
        {16,30},{16,32},{16,34},{16,36},
        {3,11},{11,13},{13,15},{15,17},
        {17,31},{17,33},{17,35},{17,37},
        {0,18},{18,20},{20,22},{22,28},{22,24},{22,26},
        {0,19},{19,21},{21,23},{23,29},{23,25},{23,27}
    };
}

} /* namespace */

int main() {
    Zs2Config cfg{};
    zs2_default_config(&cfg);
    zs2::Device dev(&cfg);
    dev.start();

    const auto bones = bones_for_format(zs2_get_body_format(dev.raw()));
    const std::string win = std::string("pyzedskel2 - ") + zs2_get_model_name(dev.raw());
    uint64_t last_seq = 0;

    while (true) {
        auto frame = dev.wait_frame(last_seq, 1000);
        if (!frame) continue;
        last_seq = frame->frame_seq;

        const int w = static_cast<int>(frame->width);
        const int h = static_cast<int>(frame->height);
        cv::Mat bgr;
        if (frame->color_bgrx) {
            cv::Mat bgra(h, w, CV_8UC4, const_cast<uint8_t*>(frame->color_bgrx));
            cv::cvtColor(bgra, bgr, cv::COLOR_BGRA2BGR);
        } else {
            bgr = cv::Mat::zeros(h, w, CV_8UC3);
        }

        for (uint32_t i = 0; i < frame->body_count; ++i) {
            const Zs2Body& b = frame->bodies[i];
            for (const auto& edge : bones) {
                const Zs2Joint& ja = b.joints[edge.first];
                const Zs2Joint& jb = b.joints[edge.second];
                if (ja.tracking_state == ZS2_TRACKING_NOT_TRACKED ||
                    jb.tracking_state == ZS2_TRACKING_NOT_TRACKED) {
                    continue;
                }
                cv::Point pa(static_cast<int>(std::lround(ja.color_uv[0])), static_cast<int>(std::lround(ja.color_uv[1])));
                cv::Point pb(static_cast<int>(std::lround(jb.color_uv[0])), static_cast<int>(std::lround(jb.color_uv[1])));
                cv::line(bgr, pa, pb, cv::Scalar(0, 220, 255), 2, cv::LINE_AA);
            }
            for (uint16_t j = 0; j < b.joint_count; ++j) {
                const Zs2Joint& jt = b.joints[j];
                if (jt.tracking_state == ZS2_TRACKING_NOT_TRACKED) continue;
                cv::Point pt(static_cast<int>(std::lround(jt.color_uv[0])), static_cast<int>(std::lround(jt.color_uv[1])));
                cv::Scalar col = (jt.tracking_state == ZS2_TRACKING_TRACKED) ? cv::Scalar(0, 255, 80) : cv::Scalar(0, 165, 255);
                cv::circle(bgr, pt, 4, col, -1, cv::LINE_AA);
            }
        }

        cv::Mat depth_vis = cv::Mat::zeros(h, w, CV_8UC3);
        if (frame->depth_mm) {
            cv::Mat depth16(h, w, CV_16UC1, const_cast<uint16_t*>(frame->depth_mm));
            cv::Mat depth8;
            depth16.convertTo(depth8, CV_8UC1, 255.0 / 6000.0);
            cv::Mat inv8 = 255 - depth8;
            cv::applyColorMap(inv8, depth_vis, cv::COLORMAP_TURBO);
            depth_vis.setTo(cv::Scalar(0, 0, 0), depth16 == 0);
        }

        cv::Mat left_pane, right_pane, canvas;
        cv::resize(bgr, left_pane, cv::Size(960, 540), 0, 0, cv::INTER_AREA);
        cv::resize(depth_vis, right_pane, cv::Size(960, 540), 0, 0, cv::INTER_NEAREST);
        cv::hconcat(left_pane, right_pane, canvas);

        char hud[256];
        std::snprintf(hud, sizeof(hud), "%.1f FPS | infer=%.1f ms | bodies=%u | [R] Reset [S] Snap [Q] Quit",
                      frame->sensor_fps, frame->skeleton_infer_ms, frame->body_count);
        cv::putText(canvas, hud, cv::Point(16, 32), cv::FONT_HERSHEY_SIMPLEX, 0.75, cv::Scalar(255, 255, 255), 2, cv::LINE_AA);
        cv::imshow(win, canvas);

        int key = cv::waitKey(1) & 0xFF;
        if (key == 'q' || key == 'Q' || key == 27) break;
        if (key == 'r' || key == 'R') dev.reset_skeleton();
        if (key == 's' || key == 'S') cv::imwrite("zed2i_snapshot.png", canvas);
    }

    cv::destroyAllWindows();
    return 0;
}
