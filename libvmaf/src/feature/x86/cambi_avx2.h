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

void cambi_count_equal_row_avx2(uint8_t *counts, uint8_t *equal, const uint16_t *row, const uint16_t *below, int width);

void cambi_mask_row_avx2(uint16_t *mask, const uint8_t *counts, int width, int filter_size, int mask_index);

void cambi_update_run_avx2(uint16_t *counts, int first, int last, int pad_size, int width, int sign);

void calculate_c_values_avx2(struct VmafPicture *pic, const struct VmafPicture *mask_pic,
                             float *c_values, uint16_t *histograms, uint16_t window_size,
                             const uint16_t num_diffs, const uint16_t *tvi_for_diff, uint16_t vlt_luma,
                             const int *diff_weights, const int *all_diffs, int width, int height, uint64_t *groups);

bool cambi_sum_groups_avx2(const float *c_values, const uint64_t *groups, int width, int height, int k, double *sum);

/* libvmaf-fast: cambi.c's preprocessing rows */
void cambi_u8_to_10b_row_avx2(const uint8_t *src, uint16_t *dst, int width, int shift);
void cambi_u16_shl_row_avx2(const uint16_t *src, uint16_t *dst, int width, int shift);
void cambi_u16_round_shr_row_avx2(const uint16_t *src, uint16_t *dst, int width, int shift);
uint16_t cambi_max_row_avx2(const uint16_t *row, int width);
void cambi_anti_dither_row_avx2(uint16_t *row, const uint16_t *below, int width);

#endif /* X86_AVX2_CAMBI_H_ */
