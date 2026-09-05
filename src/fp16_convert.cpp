#include "fp16_convert.hpp"

#include <algorithm>
#include <cstring>
#include <thread>
#include <vector>

#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif

namespace {

bool cpu_has_f16c()
{
#if defined(__x86_64__) || defined(__i386__)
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

#if defined(__x86_64__) || defined(__i386__)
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
#if defined(__x86_64__) || defined(__i386__)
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
#if defined(__x86_64__) || defined(__i386__)
    if (cpu_has_f16c()) {
        f16_to_f32_hw(src, dst, count);
        return;
    }
#endif
    for (size_t i = 0; i < count; ++i)
        dst[i] = f16_to_f32_soft(src[i]);
}

template <typename Fn>
void parallel_for_chunks(size_t count, size_t min_chunk, Fn &&fn)
{
    unsigned hw = std::thread::hardware_concurrency();
    int threads = static_cast<int>(hw == 0 ? 4 : std::min(hw, 8u));
    if (count < min_chunk || threads <= 1) {
        fn(static_cast<size_t>(0), count);
        return;
    }

    const size_t chunk = (count + static_cast<size_t>(threads) - 1) / static_cast<size_t>(threads);
    std::vector<std::thread> workers;
    workers.reserve(static_cast<size_t>(threads));
    for (int t = 0; t < threads; ++t) {
        const size_t begin = static_cast<size_t>(t) * chunk;
        if (begin >= count)
            break;
        const size_t end = std::min(count, begin + chunk);
        workers.emplace_back([begin, end, &fn] { fn(begin, end); });
    }
    for (auto &worker : workers)
        worker.join();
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
                            int dst_width, int dst_height)
{
    if (src_width == dst_width && src_height == dst_height) {
        for (int y = 0; y < dst_height; ++y)
            std::memcpy(dst + static_cast<size_t>(y) * static_cast<size_t>(dst_width) * 3,
                        src + static_cast<size_t>(y) * linesize, static_cast<size_t>(dst_width) * 3);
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
        const uint8_t *row0 = src + static_cast<size_t>(y0) * linesize;
        const uint8_t *row1 = src + static_cast<size_t>(y1) * linesize;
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
