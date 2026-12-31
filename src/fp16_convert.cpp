#include "fp16_convert.hpp"

#include <algorithm>
#include <condition_variable>
#include <cstring>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
#define FRACKGROUND_USE_GNU_F16C 1
#include <immintrin.h>
#endif

namespace {

bool cpu_has_f16c()
{
#if defined(FRACKGROUND_USE_GNU_F16C)
    static const bool has = __builtin_cpu_supports("f16c") && __builtin_cpu_supports("avx");
    return has;
#else
    return false;
#endif
}

uint16_t f32_to_f16_soft(float v)
{
    union {
        float f;
        uint32_t u;
    } bits{v};
    const uint32_t sign = (bits.u >> 16) & 0x8000u;
    const int32_t exp = static_cast<int32_t>((bits.u >> 23) & 0xffu) - 127 + 15;
    const uint32_t mant = bits.u & 0x7fffffu;
    if (exp <= 0)
        return static_cast<uint16_t>(sign);
    if (exp >= 31)
        return static_cast<uint16_t>(sign | 0x7c00u);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13));
}

float f16_to_f32_soft(uint16_t h)
{
    const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1fu;
    const uint32_t mant = h & 0x3ffu;
    uint32_t u;
    if (exp == 0)
        u = sign;
    else if (exp == 31)
        u = sign | 0x7f800000u | (mant << 13);
    else
        u = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    union {
        uint32_t u;
        float f;
    } bits{u};
    return bits.f;
}

#if defined(FRACKGROUND_USE_GNU_F16C)
__attribute__((target("avx,f16c"))) void f32_to_f16_hw(const float *src, uint16_t *dst, size_t count)
{
    size_t i = 0;
    for (; i + 8 <= count; i += 8) {
        const __m256 v = _mm256_loadu_ps(src + i);
        _mm_storeu_si128(reinterpret_cast<__m128i *>(dst + i), _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT));
    }
    for (; i < count; ++i)
        dst[i] = f32_to_f16_soft(src[i]);
}

__attribute__((target("avx,f16c"))) void f16_to_f32_hw(const uint16_t *src, float *dst, size_t count)
{
    size_t i = 0;
    for (; i + 8 <= count; i += 8) {
        const __m128i h = _mm_loadu_si128(reinterpret_cast<const __m128i *>(src + i));
        _mm256_storeu_ps(dst + i, _mm256_cvtph_ps(h));
    }
    for (; i < count; ++i)
        dst[i] = f16_to_f32_soft(src[i]);
}
#endif

void convert_f32_to_f16_serial(const float *src, uint16_t *dst, size_t count)
{
#if defined(FRACKGROUND_USE_GNU_F16C)
    if (cpu_has_f16c()) {
        f32_to_f16_hw(src, dst, count);
        return;
    }
#endif
    for (size_t i = 0; i < count; ++i)
        dst[i] = f32_to_f16_soft(src[i]);
}

void convert_f16_to_f32_serial(const uint16_t *src, float *dst, size_t count)
{
#if defined(FRACKGROUND_USE_GNU_F16C)
    if (cpu_has_f16c()) {
        f16_to_f32_hw(src, dst, count);
        return;
    }
#endif
    for (size_t i = 0; i < count; ++i)
        dst[i] = f16_to_f32_soft(src[i]);
}

class ChunkPool {
public:
    ChunkPool()
    {
        const unsigned hw = std::thread::hardware_concurrency();
        const int total = static_cast<int>(hw == 0 ? 4 : std::min(hw, 8u));
        worker_count_ = std::max(0, total - 1);
        workers_.reserve(static_cast<size_t>(worker_count_));
        for (int i = 0; i < worker_count_; ++i)
            workers_.emplace_back(&ChunkPool::worker_loop, this, i + 1);
    }

    ~ChunkPool()
    {
        {
            std::lock_guard lock(mutex_);
            stop_ = true;
            ++generation_;
        }
        cv_.notify_all();
        for (auto &w : workers_) {
            if (w.joinable())
                w.join();
        }
    }

    int total_threads() const noexcept { return worker_count_ + 1; }

    void run(size_t count, const std::function<void(size_t, size_t)> &fn)
    {
        const int threads = worker_count_ + 1;
        const size_t chunk = (count + static_cast<size_t>(threads) - 1) / static_cast<size_t>(threads);

        {
            std::lock_guard lock(mutex_);
            current_fn_ = &fn;
            current_count_ = count;
            current_chunk_ = chunk;
            active_workers_ = worker_count_;
            ++generation_;
        }
        cv_.notify_all();

        const size_t end0 = std::min(count, chunk);
        if (end0 > 0)
            fn(0, end0);

        std::unique_lock lock(mutex_);
        done_cv_.wait(lock, [this] { return active_workers_ == 0; });
        current_fn_ = nullptr;
    }

private:
    void worker_loop(int index)
    {
        uint64_t seen_gen = 0;
        while (true) {
            const std::function<void(size_t, size_t)> *fn = nullptr;
            size_t count = 0;
            size_t chunk = 0;
            {
                std::unique_lock lock(mutex_);
                cv_.wait(lock, [this, seen_gen] { return stop_ || generation_ != seen_gen; });
                if (stop_)
                    return;
                seen_gen = generation_;
                fn = current_fn_;
                count = current_count_;
                chunk = current_chunk_;
            }

            const size_t begin = static_cast<size_t>(index) * chunk;
            if (fn && begin < count) {
                const size_t end = std::min(count, begin + chunk);
                (*fn)(begin, end);
            }

            {
                std::lock_guard lock(mutex_);
                if (--active_workers_ == 0)
                    done_cv_.notify_one();
            }
        }
    }

    int worker_count_ = 0;
    std::vector<std::thread> workers_;
    std::mutex mutex_;
    std::condition_variable cv_;
    std::condition_variable done_cv_;
    const std::function<void(size_t, size_t)> *current_fn_ = nullptr;
    size_t current_count_ = 0;
    size_t current_chunk_ = 0;
    uint64_t generation_ = 0;
    int active_workers_ = 0;
    bool stop_ = false;
};

template <typename Fn>
void parallel_for_chunks(size_t count, size_t min_chunk, Fn &&fn)
{
    static ChunkPool pool;
    static std::mutex call_mutex;
    if (count < min_chunk || pool.total_threads() <= 1) {
        fn(static_cast<size_t>(0), count);
        return;
    }
    std::lock_guard lock(call_mutex);
    std::function<void(size_t, size_t)> wrapped = std::ref(fn);
    pool.run(count, wrapped);
}

} // namespace

void convert_f32_to_f16(const float *src, uint16_t *dst, size_t count)
{
    parallel_for_chunks(count, 65536, [src, dst](size_t begin, size_t end) {
        convert_f32_to_f16_serial(src + begin, dst + begin, end - begin);
    });
}

void convert_f16_to_f32(const uint16_t *src, float *dst, size_t count)
{
    parallel_for_chunks(count, 65536, [src, dst](size_t begin, size_t end) {
        convert_f16_to_f32_serial(src + begin, dst + begin, end - begin);
    });
}

void convert_bgr3_to_fp16_chw(const uint8_t *src, uint32_t linesize, int width, int height, uint16_t *dst)
{
    const size_t plane = static_cast<size_t>(width) * static_cast<size_t>(height);
    constexpr float inv255 = 1.0f / 255.0f;

    parallel_for_chunks(static_cast<size_t>(height), 8, [&](size_t y0, size_t y1) {
        std::vector<float> row_r(static_cast<size_t>(width));
        std::vector<float> row_g(static_cast<size_t>(width));
        std::vector<float> row_b(static_cast<size_t>(width));

        for (size_t y = y0; y < y1; ++y) {
            const uint8_t *row = src + y * linesize;
            for (int x = 0; x < width; ++x) {
                const uint8_t *pixel = row + static_cast<size_t>(x) * 3;
                row_b[static_cast<size_t>(x)] = static_cast<float>(pixel[0]) * inv255;
                row_g[static_cast<size_t>(x)] = static_cast<float>(pixel[1]) * inv255;
                row_r[static_cast<size_t>(x)] = static_cast<float>(pixel[2]) * inv255;
            }
            const size_t row_off = y * static_cast<size_t>(width);
            convert_f32_to_f16_serial(row_r.data(), dst + row_off, static_cast<size_t>(width));
            convert_f32_to_f16_serial(row_g.data(), dst + plane + row_off, static_cast<size_t>(width));
            convert_f32_to_f16_serial(row_b.data(), dst + plane * 2 + row_off, static_cast<size_t>(width));
        }
    });
}

void downsample_bgr3_packed(const uint8_t *src, uint32_t linesize, int src_width, int src_height, uint8_t *dst,
                            int dst_width, int dst_height, bool flip)
{
    if (src_width == dst_width && src_height == dst_height) {
        for (int y = 0; y < dst_height; ++y) {
            const int sy = flip ? (src_height - 1 - y) : y;
            std::memcpy(dst + static_cast<size_t>(y) * static_cast<size_t>(dst_width) * 3,
                        src + static_cast<size_t>(sy) * linesize, static_cast<size_t>(dst_width) * 3);
        }
        return;
    }

    const float scale_x = static_cast<float>(src_width) / static_cast<float>(dst_width);
    const float scale_y = static_cast<float>(src_height) / static_cast<float>(dst_height);
    const int max_x = src_width - 1;
    const int max_y = src_height - 1;

    for (int y = 0; y < dst_height; ++y) {
        const float fy = (static_cast<float>(y) + 0.5f) * scale_y - 0.5f;
        int y0 = static_cast<int>(fy);
        if (y0 < 0)
            y0 = 0;
        const int y1 = std::min(y0 + 1, max_y);
        const float wy = fy - static_cast<float>(y0);
        const int sy0 = flip ? (max_y - y0) : y0;
        const int sy1 = flip ? (max_y - y1) : y1;
        const uint8_t *row0 = src + static_cast<size_t>(sy0) * linesize;
        const uint8_t *row1 = src + static_cast<size_t>(sy1) * linesize;
        uint8_t *drow = dst + static_cast<size_t>(y) * static_cast<size_t>(dst_width) * 3;

        for (int x = 0; x < dst_width; ++x) {
            const float fx = (static_cast<float>(x) + 0.5f) * scale_x - 0.5f;
            int x0 = static_cast<int>(fx);
            if (x0 < 0)
                x0 = 0;
            const int x1 = std::min(x0 + 1, max_x);
            const float wx = fx - static_cast<float>(x0);
            const uint8_t *p00 = row0 + static_cast<size_t>(x0) * 3;
            const uint8_t *p10 = row0 + static_cast<size_t>(x1) * 3;
            const uint8_t *p01 = row1 + static_cast<size_t>(x0) * 3;
            const uint8_t *p11 = row1 + static_cast<size_t>(x1) * 3;
            for (int c = 0; c < 3; ++c) {
                const float top = static_cast<float>(p00[c]) + (static_cast<float>(p10[c]) - static_cast<float>(p00[c])) * wx;
                const float bot = static_cast<float>(p01[c]) + (static_cast<float>(p11[c]) - static_cast<float>(p01[c])) * wx;
                drow[static_cast<size_t>(x) * 3 + c] = static_cast<uint8_t>(top + (bot - top) * wy + 0.5f);
            }
        }
    }
}

void convert_nv12_to_fp16_chw(const uint8_t *y_plane, uint32_t y_stride, const uint8_t *uv_plane, uint32_t uv_stride,
                              int src_width, int src_height, bool full_range, bool flip, int dst_width, int dst_height,
                              uint16_t *dst, bool bt601)
{
    const size_t plane = static_cast<size_t>(dst_width) * static_cast<size_t>(dst_height);
    const float scale_x = static_cast<float>(src_width) / static_cast<float>(dst_width);
    const float scale_y = static_cast<float>(src_height) / static_cast<float>(dst_height);
    const int max_x = src_width - 1;
    const int max_y = src_height - 1;

    std::vector<int> sx_lut(static_cast<size_t>(dst_width));
    std::vector<int> uvx_lut(static_cast<size_t>(dst_width));
    for (int x = 0; x < dst_width; ++x) {
        const int sx = std::min(static_cast<int>((static_cast<float>(x) + 0.5f) * scale_x), max_x);
        sx_lut[static_cast<size_t>(x)] = sx;
        uvx_lut[static_cast<size_t>(x)] = (sx >> 1) << 1;
    }

    const float y_scale = full_range ? (1.0f / 255.0f) : (1.0f / 219.0f);
    const float y_bias = full_range ? 0.0f : (-16.0f / 219.0f);
    const float uv_scale = full_range ? (1.0f / 255.0f) : (1.0f / 224.0f);
    const float k_rv = bt601 ? 1.4020f : 1.5748f;
    const float k_gu = bt601 ? 0.344136f : 0.1873f;
    const float k_gv = bt601 ? 0.714136f : 0.4681f;
    const float k_bu = bt601 ? 1.7720f : 1.8556f;

    parallel_for_chunks(static_cast<size_t>(dst_height), 16, [&](size_t y0, size_t y1) {
        std::vector<float> row_r(static_cast<size_t>(dst_width));
        std::vector<float> row_g(static_cast<size_t>(dst_width));
        std::vector<float> row_b(static_cast<size_t>(dst_width));

        for (size_t y = y0; y < y1; ++y) {
            int sy = std::min(static_cast<int>((static_cast<float>(y) + 0.5f) * scale_y), max_y);
            if (flip)
                sy = max_y - sy;
            const uint8_t *y_row = y_plane + static_cast<size_t>(sy) * y_stride;
            const uint8_t *uv_row = uv_plane + static_cast<size_t>(sy >> 1) * uv_stride;

            for (int x = 0; x < dst_width; ++x) {
                const float yv = std::max(0.0f, static_cast<float>(y_row[sx_lut[static_cast<size_t>(x)]]) * y_scale + y_bias);
                const int uvx = uvx_lut[static_cast<size_t>(x)];
                const float u = (static_cast<float>(uv_row[uvx]) - 128.0f) * uv_scale;
                const float v = (static_cast<float>(uv_row[uvx + 1]) - 128.0f) * uv_scale;

                row_r[static_cast<size_t>(x)] = std::clamp(yv + k_rv * v, 0.0f, 1.0f);
                row_g[static_cast<size_t>(x)] = std::clamp(yv - k_gu * u - k_gv * v, 0.0f, 1.0f);
                row_b[static_cast<size_t>(x)] = std::clamp(yv + k_bu * u, 0.0f, 1.0f);
            }

            const size_t row_off = y * static_cast<size_t>(dst_width);
            convert_f32_to_f16_serial(row_r.data(), dst + row_off, static_cast<size_t>(dst_width));
            convert_f32_to_f16_serial(row_g.data(), dst + plane + row_off, static_cast<size_t>(dst_width));
            convert_f32_to_f16_serial(row_b.data(), dst + plane * 2 + row_off, static_cast<size_t>(dst_width));
        }
    });
}

void convert_raw_to_fp16_chw(RawPixelFormat format, const uint8_t *p0, uint32_t s0, const uint8_t *p1, uint32_t s1,
                             const uint8_t *p2, uint32_t s2, int src_width, int src_height, bool full_range,
                             bool bt601, bool flip, int dst_width, int dst_height, uint16_t *dst)
{
    if (format == RawPixelFormat::Nv12) {
        convert_nv12_to_fp16_chw(p0, s0, p1, s1, src_width, src_height, full_range, flip, dst_width, dst_height, dst,
                                 bt601);
        return;
    }

    const size_t plane = static_cast<size_t>(dst_width) * static_cast<size_t>(dst_height);
    const float scale_x = static_cast<float>(src_width) / static_cast<float>(dst_width);
    const float scale_y = static_cast<float>(src_height) / static_cast<float>(dst_height);
    const int max_x = src_width - 1;
    const int max_y = src_height - 1;

    std::vector<int> sx_lut(static_cast<size_t>(dst_width));
    for (int x = 0; x < dst_width; ++x)
        sx_lut[static_cast<size_t>(x)] = std::min(static_cast<int>((static_cast<float>(x) + 0.5f) * scale_x), max_x);

    const float y_scale = full_range ? (1.0f / 255.0f) : (1.0f / 219.0f);
    const float y_bias = full_range ? 0.0f : (-16.0f / 219.0f);
    const float uv_scale = full_range ? (1.0f / 255.0f) : (1.0f / 224.0f);
    const float k_rv = bt601 ? 1.4020f : 1.5748f;
    const float k_gu = bt601 ? 0.344136f : 0.1873f;
    const float k_gv = bt601 ? 0.714136f : 0.4681f;
    const float k_bu = bt601 ? 1.7720f : 1.8556f;
    constexpr float inv255 = 1.0f / 255.0f;

    parallel_for_chunks(static_cast<size_t>(dst_height), 16, [&](size_t y0, size_t y1) {
        std::vector<float> row_r(static_cast<size_t>(dst_width));
        std::vector<float> row_g(static_cast<size_t>(dst_width));
        std::vector<float> row_b(static_cast<size_t>(dst_width));

        for (size_t y = y0; y < y1; ++y) {
            int sy = std::min(static_cast<int>((static_cast<float>(y) + 0.5f) * scale_y), max_y);
            if (flip)
                sy = max_y - sy;

            if (format == RawPixelFormat::Bgrx || format == RawPixelFormat::Rgba) {
                const uint8_t *row = p0 + static_cast<size_t>(sy) * s0;
                const bool is_rgba = (format == RawPixelFormat::Rgba);
                for (int x = 0; x < dst_width; ++x) {
                    const uint8_t *px = row + static_cast<size_t>(sx_lut[static_cast<size_t>(x)]) * 4;
                    row_r[static_cast<size_t>(x)] = static_cast<float>(is_rgba ? px[0] : px[2]) * inv255;
                    row_g[static_cast<size_t>(x)] = static_cast<float>(px[1]) * inv255;
                    row_b[static_cast<size_t>(x)] = static_cast<float>(is_rgba ? px[2] : px[0]) * inv255;
                }
            } else if (format == RawPixelFormat::I420 || format == RawPixelFormat::I422) {
                const int uv_y = (format == RawPixelFormat::I420) ? (sy >> 1) : sy;
                const uint8_t *y_row = p0 + static_cast<size_t>(sy) * s0;
                const uint8_t *u_row = p1 + static_cast<size_t>(uv_y) * s1;
                const uint8_t *v_row = p2 + static_cast<size_t>(uv_y) * s2;
                for (int x = 0; x < dst_width; ++x) {
                    const int sx = sx_lut[static_cast<size_t>(x)];
                    const float yv = std::max(0.0f, static_cast<float>(y_row[sx]) * y_scale + y_bias);
                    const float u = (static_cast<float>(u_row[sx >> 1]) - 128.0f) * uv_scale;
                    const float v = (static_cast<float>(v_row[sx >> 1]) - 128.0f) * uv_scale;
                    row_r[static_cast<size_t>(x)] = std::clamp(yv + k_rv * v, 0.0f, 1.0f);
                    row_g[static_cast<size_t>(x)] = std::clamp(yv - k_gu * u - k_gv * v, 0.0f, 1.0f);
                    row_b[static_cast<size_t>(x)] = std::clamp(yv + k_bu * u, 0.0f, 1.0f);
                }
            } else {
                // Packed 4:2:2: YUY2, UYVY, YVYU
                const uint8_t *row = p0 + static_cast<size_t>(sy) * s0;
                for (int x = 0; x < dst_width; ++x) {
                    const int sx = sx_lut[static_cast<size_t>(x)];
                    const uint8_t *pair = row + static_cast<size_t>(sx >> 1) * 4;
                    uint8_t yb, ub, vb;
                    if (format == RawPixelFormat::Yuy2) {
                        yb = pair[(sx & 1) == 0 ? 0 : 2];
                        ub = pair[1];
                        vb = pair[3];
                    } else if (format == RawPixelFormat::Uyvy) {
                        yb = pair[(sx & 1) == 0 ? 1 : 3];
                        ub = pair[0];
                        vb = pair[2];
                    } else {
                        yb = pair[(sx & 1) == 0 ? 0 : 2];
                        vb = pair[1];
                        ub = pair[3];
                    }
                    const float yv = std::max(0.0f, static_cast<float>(yb) * y_scale + y_bias);
                    const float u = (static_cast<float>(ub) - 128.0f) * uv_scale;
                    const float v = (static_cast<float>(vb) - 128.0f) * uv_scale;
                    row_r[static_cast<size_t>(x)] = std::clamp(yv + k_rv * v, 0.0f, 1.0f);
                    row_g[static_cast<size_t>(x)] = std::clamp(yv - k_gu * u - k_gv * v, 0.0f, 1.0f);
                    row_b[static_cast<size_t>(x)] = std::clamp(yv + k_bu * u, 0.0f, 1.0f);
                }
            }

            const size_t row_off = y * static_cast<size_t>(dst_width);
            convert_f32_to_f16_serial(row_r.data(), dst + row_off, static_cast<size_t>(dst_width));
            convert_f32_to_f16_serial(row_g.data(), dst + plane + row_off, static_cast<size_t>(dst_width));
            convert_f32_to_f16_serial(row_b.data(), dst + plane * 2 + row_off, static_cast<size_t>(dst_width));
        }
    });
}

namespace {

inline uint8_t to_u8_clamped(float v)
{
    if (v <= 0.0f)
        return 0;
    if (v >= 1.0f)
        return 255;
    return static_cast<uint8_t>(v * 255.0f + 0.5f);
}

// Clean matte floor/ceiling: suppresses faint background mist (< 0.05 -> 0) and
// locks solid foreground (> 0.90 -> 1) so hats/clothes never shimmer translucent.
inline uint8_t clean_alpha_to_u8(float a)
{
    constexpr float kFloor = 0.06f;
    constexpr float kCeil = 0.96f;
    constexpr float kInvRange = 1.0f / (kCeil - kFloor);
    if (a <= kFloor)
        return 0;
    if (a >= kCeil)
        return 255;
    return static_cast<uint8_t>((a - kFloor) * (kInvRange * 255.0f) + 0.5f);
}

} // namespace

void pack_rvm_f16_to_rgba8(const uint16_t *fgr_f16, const uint16_t *pha_f16, int width, int height, uint8_t *dst_rgba)
{
    const size_t plane = static_cast<size_t>(width) * static_cast<size_t>(height);

    parallel_for_chunks(static_cast<size_t>(height), 16, [&](size_t y0, size_t y1) {
        std::vector<float> row_r(static_cast<size_t>(width));
        std::vector<float> row_g(static_cast<size_t>(width));
        std::vector<float> row_b(static_cast<size_t>(width));
        std::vector<float> row_a(static_cast<size_t>(width));

        for (size_t y = y0; y < y1; ++y) {
            const size_t row_off = y * static_cast<size_t>(width);
            convert_f16_to_f32_serial(pha_f16 + row_off, row_a.data(), static_cast<size_t>(width));

            uint8_t *out = dst_rgba + row_off * 4;
            bool any_fg = false;
            for (int x = 0; x < width; ++x) {
                const uint8_t a8 = clean_alpha_to_u8(row_a[static_cast<size_t>(x)]);
                out[static_cast<size_t>(x) * 4 + 3] = a8;
                if (a8 != 0)
                    any_fg = true;
            }
            if (!any_fg) {
                std::memset(out, 0, static_cast<size_t>(width) * 4);
                continue;
            }

            convert_f16_to_f32_serial(fgr_f16 + row_off, row_r.data(), static_cast<size_t>(width));
            convert_f16_to_f32_serial(fgr_f16 + plane + row_off, row_g.data(), static_cast<size_t>(width));
            convert_f16_to_f32_serial(fgr_f16 + plane * 2 + row_off, row_b.data(), static_cast<size_t>(width));

            for (int x = 0; x < width; ++x) {
                const size_t xi = static_cast<size_t>(x);
                out[xi * 4 + 0] = to_u8_clamped(row_r[xi]);
                out[xi * 4 + 1] = to_u8_clamped(row_g[xi]);
                out[xi * 4 + 2] = to_u8_clamped(row_b[xi]);
            }
        }
    });
}

void pack_rvm_f32_to_rgba8(const float *fgr_f32, const float *pha_f32, int width, int height, uint8_t *dst_rgba)
{
    const size_t plane = static_cast<size_t>(width) * static_cast<size_t>(height);

    parallel_for_chunks(static_cast<size_t>(height), 16, [&](size_t y0, size_t y1) {
        for (size_t y = y0; y < y1; ++y) {
            const size_t row_off = y * static_cast<size_t>(width);
            uint8_t *out = dst_rgba + row_off * 4;
            for (int x = 0; x < width; ++x) {
                const size_t idx = row_off + static_cast<size_t>(x);
                out[static_cast<size_t>(x) * 4 + 0] = to_u8_clamped(fgr_f32[idx]);
                out[static_cast<size_t>(x) * 4 + 1] = to_u8_clamped(fgr_f32[plane + idx]);
                out[static_cast<size_t>(x) * 4 + 2] = to_u8_clamped(fgr_f32[plane * 2 + idx]);
                out[static_cast<size_t>(x) * 4 + 3] = clean_alpha_to_u8(pha_f32[idx]);
            }
        }
    });
}

void pack_pha_f16_to_u8(const uint16_t *pha_f16, int width, int height, uint8_t *dst_u8)
{
    parallel_for_chunks(static_cast<size_t>(height), 16, [&](size_t y0, size_t y1) {
        std::vector<float> row_a(static_cast<size_t>(width));
        for (size_t y = y0; y < y1; ++y) {
            const size_t row_off = y * static_cast<size_t>(width);
            convert_f16_to_f32_serial(pha_f16 + row_off, row_a.data(), static_cast<size_t>(width));
            uint8_t *out = dst_u8 + row_off;
            for (int x = 0; x < width; ++x)
                out[static_cast<size_t>(x)] = clean_alpha_to_u8(row_a[static_cast<size_t>(x)]);
        }
    });
}

void pack_pha_f32_to_u8(const float *pha_f32, int width, int height, uint8_t *dst_u8)
{
    const size_t count = static_cast<size_t>(width) * static_cast<size_t>(height);
    parallel_for_chunks(count, 65536, [&](size_t begin, size_t end) {
        for (size_t i = begin; i < end; ++i)
            dst_u8[i] = clean_alpha_to_u8(pha_f32[i]);
    });
}
