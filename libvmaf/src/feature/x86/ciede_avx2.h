/**
 *
 *  Copyright 2016-2020 Netflix, Inc.
 *  SPDX-License-Identifier: BSD-2-Clause-Patent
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

#ifndef X86_AVX2_CIEDE_H_
#define X86_AVX2_CIEDE_H_

#include <stdint.h>

/* dE00 of n pixels, a multiple of 4: lab[0..2] the first colours' L, a and b,
 * lab[3..5] the second's, each with room up to a multiple of 8. k25_7 is
 * ciede.c's powf(25., 7). */
void ciede2000_avx2(const float *const lab[6], unsigned n, float k25_7, float *de00);

/* get_lab_color() of n colours, 1 <= n <= 64, with room up to a multiple of 4:
 * yuv and lab as there. A NaN in lab[0] marks a colour whose rounding to float is
 * in doubt. Samples within the bit depth only. */
void lab_colors_avx2(const uint16_t *const yuv[3], unsigned n, unsigned bpc, float *const lab[3]);

/* Writes the samples of the pixels that differ, one after the other, into packed
 * (room for w) and returns their number. row: the rows of the reference's y, u and
 * v and the distorted picture's; w is a multiple of 8; halved: u and v are half as
 * wide as y. */
unsigned ciede_pack_differing_avx2(uint16_t *const packed[6], const uint8_t *const row[6], unsigned w, unsigned bpc,
                                   int halved);

#endif /* X86_AVX2_CIEDE_H_ */
