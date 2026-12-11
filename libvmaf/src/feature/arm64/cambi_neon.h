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

#ifndef ARM64_NEON_CAMBI_H_
#define ARM64_NEON_CAMBI_H_

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/* cambi.c's kernels (see there and x86/cambi_avx2.h), for NEON. The pass
 * over the rows that calls the c-values row and the histograms' updates is
 * cambi.c's own (c_values_pass). */
struct VmafPicture;
void decimate_neon(struct VmafPicture *image, unsigned width, unsigned height);
void filter_mode_neon(const struct VmafPicture *image, int width, int height, uint16_t *buffer);

void cambi_mask_row_neon(uint16_t *mask, const uint8_t *counts, int width, int filter_size, int mask_index);
void cambi_update_run_neon(uint16_t *counts, int first, int last, int pad_size, int width, int sign);
void cambi_update_histograms_neon(uint16_t *histograms, const uint16_t *image, const uint16_t *mask,
                                  int leaving, int entering, int width, ptrdiff_t stride,
                                  uint16_t pad_size, uint16_t v_band_base, uint16_t v_band_size);

void calculate_c_values_row_neon(
    float *c_values, const uint16_t *histograms, const uint16_t *image, const uint16_t *mask,
    int row, int width, ptrdiff_t stride,
    const uint16_t num_diffs, const uint16_t *tvi_thresholds, uint16_t vlt_luma,
    const int *diff_weights, const int *all_diffs,
    const float *reciprocal_lut);

/* cambi.c's preprocessing rows and sparse pooling's sum. */
void cambi_u8_to_10b_row_neon(const uint8_t *src, uint16_t *dst, int width, int shift);
void cambi_u16_shl_row_neon(const uint16_t *src, uint16_t *dst, int width, int shift);
void cambi_u16_round_shr_row_neon(const uint16_t *src, uint16_t *dst, int width, int shift);
uint16_t cambi_max_row_neon(const uint16_t *row, int width);
void cambi_anti_dither_row_neon(uint16_t *row, const uint16_t *below, int width);
bool cambi_sum_sparse_neon(const float *values, int n, int k, double *sum);

#endif /* ARM64_NEON_CAMBI_H_ */
