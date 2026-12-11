/**
 *
 *  Copyright 2016-2026 Netflix, Inc.
 *
 *     Licensed under the BSD+Patent License (the "License");
 *     you may not use this file except in compliance with the License.
 *     You may obtain a copy of the License at
 *
 *         https://opensource.org/licenses/BSDplusPatent
 *
 *     Unless required by applicable law or agreed to in writing, software
 *     distributed under the License is distributed on an "AS IS" BASIS,
 *     WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 *     See the License for the specific language governing permissions and
 *     limitations under the License.
 *
 */

/*
 * libvmaf-fast's NEON code for CAMBI's kernels, each the scalar code of
 * cambi.c lane by lane (x86/cambi_avx2.c has the AVX2 ones).
 * All but the c-values and their sum are integer work. A c-value is the largest of a few
 * float products, each one IEEE multiply of the same two floats as the
 * scalar code's, so the same float; NEON has no gather, so the histogram
 * and reciprocal_lut entries are read one lane at a time.
 */

#include <arm_neon.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "libvmaf/picture.h"
#include "cambi_neon.h"
#include "cambi.h"

/* dst[i, j] = src[2i, 2j] in place: reads stay ahead of writes, within a
 * row and from row to row. vld2 splits 16 samples into the even and odd
 * ones. */
void decimate_neon(VmafPicture *image, unsigned width, unsigned height)
{
    uint16_t *data = image->data[0];
    const ptrdiff_t stride = image->stride[0] >> 1;
    for (unsigned i = 0; i < height; i++) {
        const uint16_t *src = &data[2 * i * stride];
        uint16_t *dst = &data[i * stride];
        unsigned j = 0;
        for (; j + 8 <= width; j += 8)
            vst1q_u16(&dst[j], vld2q_u16(&src[2 * j]).val[0]);
        for (; j < width; j++)
            dst[j] = src[2 * j];
    }
}

/* cambi.c's mode3: a if it equals b or c, else b if b equals c, else the
 * smallest */
static inline uint16x8_t mode3_neon(uint16x8_t a, uint16x8_t b, uint16x8_t c)
{
    const uint16x8_t a_dup = vorrq_u16(vceqq_u16(a, b), vceqq_u16(a, c));
    const uint16x8_t bc_eq = vceqq_u16(b, c);
    const uint16x8_t min_abc = vminq_u16(vminq_u16(a, b), c);
    return vbslq_u16(a_dup, a, vbslq_u16(bc_eq, b, min_abc));
}

static inline uint16_t mode3_scalar(uint16_t a, uint16_t b, uint16_t c)
{
    if (a == b || a == c) return a;
    if (b == c) return b;
    const uint16_t ab = a < b ? a : b;
    return ab < c ? ab : c;
}

void filter_mode_neon(const VmafPicture *image, int width, int height, uint16_t *buffer)
{
    uint16_t *data = image->data[0];
    const ptrdiff_t stride = image->stride[0] >> 1;
    int curr_line = 0;
    for (int i = 0; i < height; i++) {
        /* horizontal: buffer[curr_line] = mode3 of each sample and its two
         * neighbours, columns 1 .. width - 2; the first and last copied */
        const uint16_t *src = &data[i * stride];
        uint16_t *line = &buffer[curr_line * width];
        line[0] = src[0];
        int j = 1;
        for (; j + 8 < width; j += 8)  /* columns j .. j + 7 <= width - 2 */
            vst1q_u16(&line[j], mode3_neon(vld1q_u16(&src[j - 1]), vld1q_u16(&src[j]),
                                           vld1q_u16(&src[j + 1])));
        for (; j < width - 1; j++)
            line[j] = mode3_scalar(src[j - 1], src[j], src[j + 1]);
        line[width - 1] = src[width - 1];

        /* vertical: row i - 1 = mode3 of the three buffered lines */
        if (i > 1) {
            uint16_t *dst = &data[(i - 1) * stride];
            int k = 0;
            for (; k + 8 <= width; k += 8)
                vst1q_u16(&dst[k], mode3_neon(vld1q_u16(&buffer[k]), vld1q_u16(&buffer[width + k]),
                                              vld1q_u16(&buffer[2 * width + k])));
            for (; k < width; k++)
                dst[k] = mode3_scalar(buffer[k], buffer[width + k], buffer[2 * width + k]);
        }
        curr_line = (curr_line + 1 == 3 ? 0 : curr_line + 1);
    }
}

static const uint16_t lane_numbers[16] = { 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 };

static inline void add_8(uint16_t *counts, uint16x8_t added, uint16x8_t signs)
{
    vst1q_u16(counts, vmlaq_u16(vld1q_u16(counts), added, signs));
}

/* cambi.c's update_run, 16 windows at a time: a window has as many of the
 * run's columns as it reaches from the run's left end and from its right one,
 * but never more than the run or the window has. */
void cambi_update_run_neon(uint16_t *counts, int first, int last, int pad_size, int width, int sign)
{
    const uint16x8_t lanes_lo = vld1q_u16(lane_numbers), lanes_hi = vld1q_u16(lane_numbers + 8);
    const uint16x8_t step = vdupq_n_u16(16), signs = vdupq_n_u16((uint16_t)sign);
    const uint16x8_t most = vdupq_n_u16((uint16_t)MIN(last - first + 1, 2 * pad_size + 1));
    const int end = MIN(last + pad_size + 1, width);
    int col = MAX(first - pad_size, 0);
    const uint16x8_t left = vdupq_n_u16((uint16_t)(col - (first - pad_size) + 1));
    const uint16x8_t right = vdupq_n_u16((uint16_t)(last + pad_size + 1 - col));
    uint16x8_t left_lo = vaddq_u16(left, lanes_lo), left_hi = vaddq_u16(left, lanes_hi);
    uint16x8_t right_lo = vsubq_u16(right, lanes_lo), right_hi = vsubq_u16(right, lanes_hi);
    for (; end - col > 16; col += 16) {
        add_8(&counts[col], vminq_u16(vminq_u16(left_lo, right_lo), most), signs);
        add_8(&counts[col + 8], vminq_u16(vminq_u16(left_hi, right_hi), most), signs);
        left_lo = vaddq_u16(left_lo, step);
        left_hi = vaddq_u16(left_hi, step);
        right_lo = vsubq_u16(right_lo, step);
        right_hi = vsubq_u16(right_hi, step);
    }
    /* the last 1 to 16 windows, nothing from column `end` on */
    const uint16x8_t n = vdupq_n_u16((uint16_t)(end - col));
    const uint16x8_t lo = vminq_u16(vminq_u16(left_lo, right_lo), most);
    const uint16x8_t hi = vminq_u16(vminq_u16(left_hi, right_hi), most);
    add_8(&counts[col], vandq_u16(lo, vcltq_u16(lanes_lo, n)), signs);
    add_8(&counts[col + 8], vandq_u16(hi, vcltq_u16(lanes_hi, n)), signs);
}

/* cambi.c's histogram_row of 8 pixels: all ones is CAMBI_NO_VALUE */
static inline uint16x8_t histogram_rows(const uint16_t *image, const uint16_t *mask,
                                        uint16x8_t v_band_base, uint16x8_t v_band_size)
{
    const uint16x8_t rows = vsubq_u16(vld1q_u16(image), v_band_base);
    /* vornq_u16(a, b) = a | ~b */
    return vornq_u16(rows, vtstq_u16(vld1q_u16(mask), vcltq_u16(rows, v_band_size)));
}

/* A bit (of four) for each of 16 columns whose row is not the one before's;
 * `before` is the 8 columns before. */
static inline uint64_t run_starts(uint16x8x2_t rows, uint16x8_t before)
{
    const uint16x8_t same_lo = vceqq_u16(rows.val[0], vextq_u16(before, rows.val[0], 7));
    const uint16x8_t same_hi = vceqq_u16(rows.val[1], vextq_u16(rows.val[0], rows.val[1], 7));
    const uint8x16_t same = vuzp1q_u8(vreinterpretq_u8_u16(same_lo), vreinterpretq_u8_u16(same_hi));
    const uint8x8_t bits = vshrn_n_u16(vreinterpretq_u16_u8(same), 4);
    return ~vget_lane_u64(vreinterpret_u64_u8(bits), 0) & 0x1111111111111111;
}

/* Goes on with the run over 16 columns from j on, and updates the histograms
 * with those that end there. */
static inline void continue_runs(CambiRun *run, uint16x8x2_t rows, uint64_t starts, int j,
                                 uint16_t *histograms, int width, uint16_t pad_size, int sign)
{
    uint16_t row[16];
    vst1q_u16(row, rows.val[0]);
    vst1q_u16(row + 8, rows.val[1]);
    for (; starts; starts &= starts - 1) {
        const int k = __builtin_ctzll(starts) >> 2;
        cambi_continue_run(run, row[k], j + k, histograms, width, pad_size, sign, cambi_update_run_neon);
    }
}

/* cambi.c's update_histograms: it looks at 16 columns at once and stops only
 * where a run starts. */
void cambi_update_histograms_neon(uint16_t *histograms, const uint16_t *image, const uint16_t *mask,
                                  int leaving, int entering, int width, ptrdiff_t stride,
                                  uint16_t pad_size, uint16_t v_band_base, uint16_t v_band_size)
{
    const uint16x8_t base = vdupq_n_u16(v_band_base), size = vdupq_n_u16(v_band_size);
    const uint16x8_t no_values = vdupq_n_u16(CAMBI_NO_VALUE);
    CambiRun removed = { CAMBI_NO_VALUE, 0 }, added = { CAMBI_NO_VALUE, 0 };
    uint16x8_t removed_before = no_values, added_before = no_values;
    for (int j = 0; j < width; j += 16) {
        uint16x8x2_t old_rows = { { no_values, no_values } }, new_rows = old_rows;
        for (int i = 0; i < 2; i++) {
            const int col = j + 8 * i;
            if (leaving != CAMBI_NO_ROW)
                old_rows.val[i] = histogram_rows(&image[leaving * stride + col], &mask[leaving * stride + col], base, size);
            if (entering != CAMBI_NO_ROW)
                new_rows.val[i] = histogram_rows(&image[entering * stride + col], &mask[entering * stride + col], base, size);
            uint16x8_t unchanged = vceqq_u16(old_rows.val[i], new_rows.val[i]);
            if (width - j < 16)  /* nothing from column `width` on */
                unchanged = vorrq_u16(unchanged, vcgeq_u16(vld1q_u16(lane_numbers + 8 * i),
                                                           vdupq_n_u16((uint16_t)(width - j))));
            old_rows.val[i] = vorrq_u16(old_rows.val[i], unchanged);
            new_rows.val[i] = vorrq_u16(new_rows.val[i], unchanged);
        }
        const uint64_t removed_starts = run_starts(old_rows, removed_before);
        const uint64_t added_starts = run_starts(new_rows, added_before);
        removed_before = old_rows.val[1];
        added_before = new_rows.val[1];
        if (removed_starts)
            continue_runs(&removed, old_rows, removed_starts, j, histograms, width, pad_size, -1);
        if (added_starts)
            continue_runs(&added, new_rows, added_starts, j, histograms, width, pad_size, 1);
    }
    cambi_continue_run(&removed, CAMBI_NO_VALUE, width, histograms, width, pad_size, -1, cambi_update_run_neon);
    cambi_continue_run(&added, CAMBI_NO_VALUE, width, histograms, width, pad_size, 1, cambi_update_run_neon);
}

/* base[idx] of the 4 lanes, one lane at a time */
static inline uint32x4_t gather4_u16(const uint16_t *base, uint32x4_t idx)
{
    uint16x4_t v = vdup_n_u16(0);
    v = vld1_lane_u16(base + vgetq_lane_u32(idx, 0), v, 0);
    v = vld1_lane_u16(base + vgetq_lane_u32(idx, 1), v, 1);
    v = vld1_lane_u16(base + vgetq_lane_u32(idx, 2), v, 2);
    v = vld1_lane_u16(base + vgetq_lane_u32(idx, 3), v, 3);
    return vmovl_u16(v);
}

static inline float32x4_t gather4_f32(const float *base, uint32x4_t idx)
{
    float32x4_t v = vdupq_n_f32(0.0f);
    v = vld1q_lane_f32(base + vgetq_lane_u32(idx, 0), v, 0);
    v = vld1q_lane_f32(base + vgetq_lane_u32(idx, 1), v, 1);
    v = vld1q_lane_f32(base + vgetq_lane_u32(idx, 2), v, 2);
    v = vld1q_lane_f32(base + vgetq_lane_u32(idx, 3), v, 3);
    return v;
}

/* cambi.c's c_value_pixel for one pixel (the columns after the last whole
 * vector) */
static float c_value_scalar(const uint16_t *histograms, int col, int width, uint16_t raw,
                            uint16_t num_diffs, const uint16_t *tvi_thresholds, uint16_t vlt_luma,
                            const int *diff_weights, const int *all_diffs,
                            const float *reciprocal_lut, uint16_t v_band_base, uint16_t v_band_size)
{
    const uint16_t value = (uint16_t)(raw + num_diffs);
    const int compact = (int)raw - (int)v_band_base;
    if ((unsigned)compact >= v_band_size)
        return 0.0f;
    const uint16_t p_0 = histograms[compact * width + col];
    float c_v = 0.0f;
    for (int d = 0; d < num_diffs; d++) {
        if (value <= tvi_thresholds[d] && value + all_diffs[num_diffs + d + 1] > vlt_luma) {
            const int idx1 = compact + all_diffs[num_diffs + d + 1];
            const int idx2 = compact + all_diffs[num_diffs - d - 1];
            const uint16_t p_1 = histograms[idx1 * width + col];
            const uint16_t p_2 = idx2 >= 0 ? histograms[idx2 * width + col] : 0;
            const uint16_t p_max = p_1 > p_2 ? p_1 : p_2;
            const float val = (float)(diff_weights[d] * p_0 * p_max) * reciprocal_lut[p_max + p_0];
            if (val > c_v)
                c_v = val;
        }
    }
    return c_v;
}

void calculate_c_values_row_neon(
    float *c_values, const uint16_t *histograms, const uint16_t *image, const uint16_t *mask,
    int row, int width, ptrdiff_t stride,
    const uint16_t num_diffs, const uint16_t *tvi_thresholds, uint16_t vlt_luma,
    const int *diff_weights, const int *all_diffs,
    const float *reciprocal_lut)
{
    /* the band of values whose histogram cells are kept (see cambi.c) */
    const int v_lo_signed = (int)vlt_luma - 3 * (int)num_diffs + 1;
    const uint16_t v_band_base = v_lo_signed > 0 ? (uint16_t)v_lo_signed : 0;
    const uint16_t v_band_size = tvi_thresholds[num_diffs - 1] + 1 - v_band_base;

    const uint16_t *image_row = &image[row * stride];
    const uint16_t *mask_row = &mask[row * stride];
    float *c_row = &c_values[row * width];

    static const uint32_t lane_index[4] = { 0, 1, 2, 3 };
    const uint32x4_t width_v = vdupq_n_u32((uint32_t)width);
    const int32x4_t zero = vdupq_n_s32(0);

    int col = 0;
    for (; col + 4 <= width; col += 4) {
        const uint32x4_t active = vtstq_u32(vmovl_u16(vld1_u16(&mask_row[col])),
                                            vreinterpretq_u32_s32(vdupq_n_s32(-1)));
        /* the pixel's compact band index; lanes outside the band (or
         * masked) give 0, as the scalar code */
        const int32x4_t raw = vreinterpretq_s32_u32(vmovl_u16(vld1_u16(&image_row[col])));
        const int32x4_t compact = vsubq_s32(raw, vdupq_n_s32(v_band_base));
        const uint32x4_t in_band = vandq_u32(
            active, vcltq_u32(vreinterpretq_u32_s32(compact), vdupq_n_u32(v_band_size)));
        if (vmaxvq_u32(in_band) == 0) {
            vst1q_f32(&c_row[col], vdupq_n_f32(0.0f));
            continue;
        }
        const int32x4_t value = vaddq_s32(raw, vdupq_n_s32(num_diffs));
        /* the column of each lane, and the band index clamped into the band
         * so that the lanes left out still read inside the histograms */
        const uint32x4_t col_v = vaddq_u32(vdupq_n_u32((uint32_t)col), vld1q_u32(lane_index));
        const int32x4_t band_max = vdupq_n_s32((int)v_band_size - 1);
        const int32x4_t safe = vminq_s32(vmaxq_s32(compact, zero), band_max);
        const uint32x4_t p_0 = gather4_u16(histograms,
                                           vmlaq_u32(col_v, vreinterpretq_u32_s32(safe), width_v));

        float32x4_t c_v = vdupq_n_f32(0.0f);
        for (int d = 0; d < num_diffs; d++) {
            const int delta_plus = all_diffs[num_diffs + d + 1];
            const int delta_minus = all_diffs[num_diffs - d - 1];
            /* value <= tvi_thresholds[d] && value + delta_plus > vlt_luma */
            const uint32x4_t fires = vandq_u32(
                in_band, vandq_u32(vcleq_s32(value, vdupq_n_s32(tvi_thresholds[d])),
                                   vcgtq_s32(vaddq_s32(value, vdupq_n_s32(delta_plus)),
                                             vdupq_n_s32(vlt_luma))));
            if (vmaxvq_u32(fires) == 0)
                continue;
            /* p_1 and p_2 (0 where its index is below the band) */
            const int32x4_t idx1 = vminq_s32(vaddq_s32(safe, vdupq_n_s32(delta_plus)), band_max);
            const int32x4_t idx2_raw = vaddq_s32(safe, vdupq_n_s32(delta_minus));
            const int32x4_t idx2 = vmaxq_s32(idx2_raw, zero);
            const uint32x4_t p_1 = gather4_u16(histograms,
                                               vmlaq_u32(col_v, vreinterpretq_u32_s32(idx1), width_v));
            const uint32x4_t p_2 = vandq_u32(
                gather4_u16(histograms, vmlaq_u32(col_v, vreinterpretq_u32_s32(idx2), width_v)),
                vcgeq_s32(idx2_raw, zero));
            const uint32x4_t p_max = vmaxq_u32(p_1, p_2);
            /* (float)(weight * p_0 * p_max) * reciprocal_lut[p_max + p_0];
             * the products fit an int, as the scalar code's */
            const int32x4_t num = vmulq_n_s32(vreinterpretq_s32_u32(vmulq_u32(p_0, p_max)), diff_weights[d]);
            const float32x4_t val = vmulq_f32(vcvtq_f32_s32(num),
                                              gather4_f32(reciprocal_lut, vaddq_u32(p_max, p_0)));
            /* c_v = val where the step fires and val > c_v */
            c_v = vbslq_f32(vandq_u32(fires, vcgtq_f32(val, c_v)), val, c_v);
        }
        vst1q_f32(&c_row[col], c_v);
    }
    for (; col < width; col++)
        c_row[col] = mask_row[col]
            ? c_value_scalar(histograms, col, width, image_row[col], num_diffs, tvi_thresholds,
                             vlt_luma, diff_weights, all_diffs, reciprocal_lut, v_band_base,
                             v_band_size)
            : 0.0f;
}

/* cambi.c's preprocessing rows (the same-size conversions to 10 bits, the
 * validation's maximum, the anti-dithering filter), 8 samples at a time with
 * the scalar code's values (x86/cambi_avx2.c's rows). */

/* src << shift, 8-bit samples to 16. */
void cambi_u8_to_10b_row_neon(const uint8_t *src, uint16_t *dst, int width, int shift)
{
    const int16x8_t count = vdupq_n_s16((int16_t)shift);
    int j = 0;
    for (; j + 8 <= width; j += 8) {
        const uint8x8_t v = vld1_u8(src + j);
        vst1q_u16(dst + j, vshlq_u16(vmovl_u8(v), count));
    }
    for (; j < width; j++)
        dst[j] = src[j] << shift;
}

/* src << shift (9-bit samples, below 2^15). */
void cambi_u16_shl_row_neon(const uint16_t *src, uint16_t *dst, int width, int shift)
{
    const int16x8_t count = vdupq_n_s16((int16_t)shift);
    int j = 0;
    for (; j + 8 <= width; j += 8) {
        const uint16x8_t v = vld1q_u16(src + j);
        vst1q_u16(dst + j, vshlq_u16(v, count));
    }
    for (; j < width; j++)
        dst[j] = src[j] << shift;
}

/* (src + (1 << (shift - 1))) >> shift for shift >= 1: the rounding shift
 * right (a negative count), which adds the offset without the 16-bit
 * overflow a 16-bit sample plus the offset would have, as the scalar int. */
void cambi_u16_round_shr_row_neon(const uint16_t *src, uint16_t *dst, int width, int shift)
{
    const int16x8_t count = vdupq_n_s16((int16_t)-shift);
    int j = 0;
    for (; j + 8 <= width; j += 8) {
        const uint16x8_t v = vld1q_u16(src + j);
        vst1q_u16(dst + j, vrshlq_u16(v, count));
    }
    for (; j < width; j++)
        dst[j] = (src[j] + (1 << (shift - 1))) >> shift;
}

/* cambi_mask_row of 32 columns */
static inline void mask_32(uint16_t *mask, const uint8_t *counts, int filter_size, uint8x16_t mask_index)
{
    uint8x16_t sums[2] = { vld1q_u8(counts), vld1q_u8(&counts[16]) };
    for (int k = 1; k < filter_size; k++) {
        sums[0] = vaddq_u8(sums[0], vld1q_u8(&counts[k]));
        sums[1] = vaddq_u8(sums[1], vld1q_u8(&counts[k + 16]));
    }
    for (int i = 0; i < 2; i++) {
        const uint8x16_t bytes = vandq_u8(vcgtq_u8(sums[i], mask_index), vdupq_n_u8(1));
        vst1q_u16(&mask[16 * i], vmovl_u8(vget_low_u8(bytes)));
        vst1q_u16(&mask[16 * i + 8], vmovl_high_u8(bytes));
    }
}

/* CAMBI_MASK_COUNTS_STRIDE leaves room to read 32 counts from every column */
void cambi_mask_row_neon(uint16_t *mask, const uint8_t *counts, int width, int filter_size, int mask_index)
{
    const uint8x16_t index = vdupq_n_u8((uint8_t)mask_index);
    int j = 0;
    for (; j + 32 <= width; j += 32)
        mask_32(&mask[j], &counts[j], filter_size, index);
    if (j < width) {
        uint16_t last[32];
        mask_32(last, &counts[j], filter_size, index);
        memcpy(&mask[j], last, (width - j) * sizeof(*mask));
    }
}

/* The largest sample of a row, two running maxima for 16 samples a step. */
uint16_t cambi_max_row_neon(const uint16_t *row, int width)
{
    uint16x8_t max0 = vdupq_n_u16(0);
    uint16x8_t max1 = vdupq_n_u16(0);
    int j = 0;
    for (; j + 16 <= width; j += 16) {
        const uint16x8_t v0 = vld1q_u16(row + j);
        const uint16x8_t v1 = vld1q_u16(row + j + 8);
        max0 = vmaxq_u16(max0, v0);
        max1 = vmaxq_u16(max1, v1);
    }
    uint16_t best = vmaxvq_u16(vmaxq_u16(max0, max1));
    for (; j < width; j++)
        best = row[j] > best ? row[j] : best;
    return best;
}

/* The anti-dithering filter's outputs [0, width - 1) of a row, in place:
 * each is the mean of a 2x2 square, which reads row[j], row[j + 1] and the
 * row below, none of them written yet (the outputs before j wrote only
 * row[0..j)), so 8 at a time give the scalar loop's values. The samples are
 * 10-bit (at most 1023), so the 16-bit sums do not overflow. */
void cambi_anti_dither_row_neon(uint16_t *row, const uint16_t *below, int width)
{
    int j = 0;
    for (; j + 8 < width; j += 8) {  /* reads up to row[j + 8] */
        const uint16x8_t a = vld1q_u16(row + j);
        const uint16x8_t b = vld1q_u16(row + j + 1);
        const uint16x8_t c = vld1q_u16(below + j);
        const uint16x8_t d = vld1q_u16(below + j + 1);
        const uint16x8_t sum = vaddq_u16(vaddq_u16(a, b), vaddq_u16(c, d));
        vst1q_u16(row + j, vshrq_n_u16(sum, 2));
    }
    for (; j < width - 1; j++)
        row[j] = (row[j] + row[j + 1] + below[j] + below[j + 1]) >> 2;
}

/* How many values cambi_sum_sparse_neon() adds between two looks at the count:
 * a multiple of 8. */
#define SPARSE_SUM_BLOCK 4096

/* The sum of values[0..n) if none is negative or NaN and at most k are not 0,
 * else false: cambi.c's spatial_pooling_sparse(). Its eight accumulators are
 * the lanes of four vectors, so every double is added in the same order and the
 * sum has the same bits. It gives up after the first block with which more
 * than k values are not 0, as the count only grows. */
bool cambi_sum_sparse_neon(const float *values, int n, int k, double *sum)
{
    float64x2_t acc01 = vdupq_n_f64(0);
    float64x2_t acc23 = vdupq_n_f64(0);
    float64x2_t acc45 = vdupq_n_f64(0);
    float64x2_t acc67 = vdupq_n_f64(0);
    const int vector_end = n & ~7;
    int nonzero = 0;
    int i = 0;
    while (i < vector_end) {
        const int block_end = vector_end - i > SPARSE_SUM_BLOCK ? i + SPARSE_SUM_BLOCK : vector_end;
        nonzero += block_end - i;
        uint32x4_t zeros0 = vdupq_n_u32(0);  /* minus each lane's values that are 0 */
        uint32x4_t zeros1 = vdupq_n_u32(0);
        float32x4_t lowest = vdupq_n_f32(0);  /* NaN where one was: FMIN keeps it */
        for (; i < block_end; i += 8) {
            const float32x4_t v0 = vld1q_f32(values + i);
            const float32x4_t v1 = vld1q_f32(values + i + 4);
            acc01 = vaddq_f64(acc01, vcvt_f64_f32(vget_low_f32(v0)));
            acc23 = vaddq_f64(acc23, vcvt_high_f64_f32(v0));
            acc45 = vaddq_f64(acc45, vcvt_f64_f32(vget_low_f32(v1)));
            acc67 = vaddq_f64(acc67, vcvt_high_f64_f32(v1));
            zeros0 = vaddq_u32(zeros0, vceqzq_f32(v0));
            zeros1 = vaddq_u32(zeros1, vceqzq_f32(v1));
            lowest = vminq_f32(lowest, vminq_f32(v0, v1));
        }
        nonzero += vaddvq_s32(vreinterpretq_s32_u32(vaddq_u32(zeros0, zeros1)));
        if (!(vminvq_f32(lowest) >= 0.0f) || nonzero > k)
            return false;
    }

    double tail = vgetq_lane_f64(acc01, 0);
    for (; i < n; i++) {
        if (!(values[i] >= 0.0f))
            return false;
        tail += values[i];
        nonzero += values[i] != 0.0f;
    }
    if (nonzero > k)
        return false;
    acc01 = vsetq_lane_f64(tail, acc01, 0);
    *sum = (vaddvq_f64(acc01) + vaddvq_f64(acc23)) + (vaddvq_f64(acc45) + vaddvq_f64(acc67));
    return true;
}
