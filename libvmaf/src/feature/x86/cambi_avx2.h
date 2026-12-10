/**
 *
 *  Copyright 2016-2020 Netflix, Inc.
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

#ifndef X86_AVX2_CAMBI_H_
#define X86_AVX2_CAMBI_H_

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

struct VmafPicture;
void decimate_avx2(struct VmafPicture *image, unsigned width, unsigned height);
void filter_mode_avx2(const struct VmafPicture *image, int width, int height, uint16_t *buffer);

void compute_dp_row_avx2(uint32_t *dp_curr, const uint32_t *dp_prev,
                         const uint16_t *deriv, int width, int pad_size, bool deriv_valid);

void compute_mask_row_avx2(uint16_t *mask_row, const uint32_t *dp_bottom, const uint32_t *dp_top,
                           int width, int pad_size, uint32_t mask_index);

void cambi_update_run_avx2(uint16_t *counts, int first, int last, int pad_size, int width, int sign);

void cambi_update_histograms_avx2(uint16_t *histograms, const uint16_t *image, const uint16_t *mask,
                                  int leaving, int entering, int width, ptrdiff_t stride, uint16_t pad_size,
                                  uint16_t v_band_base, uint16_t v_band_size);

void get_derivative_data_for_row_avx2(const uint16_t *image_data, uint16_t *derivative_buffer, int width, int height, int row, int stride);

void calculate_c_values_row_avx2(
    float *c_values, const uint16_t *histograms, const uint16_t *image, const uint16_t *mask,
    int row, int width, ptrdiff_t stride,
    const uint16_t num_diffs, const uint16_t *tvi_thresholds, uint16_t vlt_luma,
    const int *diff_weights, const int *all_diffs,
    const float *reciprocal_lut);

void calculate_c_values_avx2(struct VmafPicture *pic, const struct VmafPicture *mask_pic,
                             float *c_values, uint16_t *histograms, uint16_t window_size,
                             const uint16_t num_diffs, const uint16_t *tvi_for_diff, uint16_t vlt_luma,
                             const int *diff_weights, const int *all_diffs, int width, int height);

/* libvmaf-fast: cambi.c's preprocessing rows and sparse pooling's sum */
void cambi_u8_to_10b_row_avx2(const uint8_t *src, uint16_t *dst, int width, int shift);
void cambi_u16_shl_row_avx2(const uint16_t *src, uint16_t *dst, int width, int shift);
void cambi_u16_round_shr_row_avx2(const uint16_t *src, uint16_t *dst, int width, int shift);
uint16_t cambi_max_row_avx2(const uint16_t *row, int width);
void cambi_anti_dither_row_avx2(uint16_t *row, const uint16_t *below, int width);
bool cambi_sum_sparse_avx2(const float *values, int n, int k, double *sum);

#endif /* X86_AVX2_CAMBI_H_ */
