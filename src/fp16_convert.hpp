#pragma once

#include <cstddef>
#include <cstdint>

void convert_f32_to_f16(const float *src, uint16_t *dst, size_t count);
void convert_f16_to_f32(const uint16_t *src, float *dst, size_t count);
void convert_bgr3_to_fp16_chw(const uint8_t *src, uint32_t linesize, int width, int height, uint16_t *dst);
void downsample_bgr3_packed(const uint8_t *src, uint32_t linesize, int src_width, int src_height, uint8_t *dst,
                            int dst_width, int dst_height);
