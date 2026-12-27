/*
 * SPDX-FileCopyrightText: 2026 frackground contributors
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

#pragma once

#include <array>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

class DepthWorker {
public:
    static constexpr int kDepthWidth = 392;
    static constexpr int kDepthHeight = 224;

    DepthWorker();
    ~DepthWorker();

    DepthWorker(const DepthWorker &) = delete;
    DepthWorker &operator=(const DepthWorker &) = delete;

    void start();
    void stop();
    void configure(std::string model_path, bool enabled);

    // Rate-limited (~30 Hz) non-blocking check so caller only downsamples when needed.
    [[nodiscard]] bool ready_for_frame() const;

    bool submit_rgb_u8(std::vector<uint8_t> rgb_u8, int width, int height, std::vector<uint8_t> matte_u8,
                       int matte_width, int matte_height);
    void acquire_buffers(std::vector<uint8_t> &rgb_u8, std::vector<uint8_t> &matte_u8);

    bool latest_normal_ao(int &width, int &height, std::vector<uint8_t> &rgba,
                          std::array<float, 4> &orig_light_sh, std::array<float, 4> &fg_tone_stats) const;
    [[nodiscard]] uint64_t latest_sequence() const;
    [[nodiscard]] bool active() const;

private:
    class SessionImpl;
    void run();

    std::unique_ptr<SessionImpl> session_;
    mutable std::mutex mutex_;
    std::condition_variable cv_;
    std::thread thread_;

    std::string model_path_;
    bool enabled_ = false;
    bool running_ = false;
    bool reconfigure_ = false;
    bool loaded_ = false;
    bool frame_pending_ = false;

    std::vector<uint8_t> pending_rgb_;
    int pending_w_ = 0;
    int pending_h_ = 0;
    std::vector<uint8_t> pending_matte_;
    int pending_matte_w_ = 0;
    int pending_matte_h_ = 0;
    std::vector<uint8_t> recycled_rgb_;
    std::vector<uint8_t> recycled_matte_;

    std::chrono::steady_clock::time_point last_submit_time_{};

    std::vector<uint8_t> latest_rgba_;
    int latest_w_ = 0;
    int latest_h_ = 0;
    std::array<float, 4> latest_orig_sh_{1.0f, 0.0f, 0.0f, 0.0f};
    std::array<float, 4> latest_fg_tone_{0.0f, 0.0f, 0.0f, 0.0f};
    uint64_t latest_sequence_ = 0;
};
