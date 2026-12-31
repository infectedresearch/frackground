#pragma once

#include <cstddef>
#include <cstdint>

void convert_f32_to_f16(const float *src, uint16_t *dst, size_t count);
void convert_f16_to_f32(const uint16_t *src, float *dst, size_t count);
void convert_bgr3_to_fp16_chw(const uint8_t *src, uint32_t linesize, int width, int height, uint16_t *dst);
void downsample_bgr3_packed(const uint8_t *src, uint32_t linesize, int src_width, int src_height, uint8_t *dst,
                            int dst_width, int dst_height, bool flip = false);
enum class RawPixelFormat {
    None = 0,
    Nv12,
    I420,
    I422,
    Yuy2,
    Uyvy,
    Yvyu,
    Bgrx,
    Rgba,
};

void convert_nv12_to_fp16_chw(const uint8_t *y_plane, uint32_t y_stride, const uint8_t *uv_plane, uint32_t uv_stride,
                              int src_width, int src_height, bool full_range, bool flip, int dst_width, int dst_height,
                              uint16_t *dst, bool bt601 = false);
void convert_raw_to_fp16_chw(RawPixelFormat format, const uint8_t *p0, uint32_t s0, const uint8_t *p1, uint32_t s1,
                             const uint8_t *p2, uint32_t s2, int src_width, int src_height, bool full_range,
                             bool bt601, bool flip, int dst_width, int dst_height, uint16_t *dst);
void pack_rvm_f16_to_rgba8(const uint16_t *fgr_f16, const uint16_t *pha_f16, int width, int height, uint8_t *dst_rgba);
void pack_rvm_f32_to_rgba8(const float *fgr_f32, const float *pha_f32, int width, int height, uint8_t *dst_rgba);
void pack_pha_f16_to_u8(const uint16_t *pha_f16, int width, int height, uint8_t *dst_u8);
void pack_pha_f32_to_u8(const float *pha_f32, int width, int height, uint8_t *dst_u8);
