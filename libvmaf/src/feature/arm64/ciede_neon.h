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

#ifndef ARM64_NEON_CIEDE_H_
#define ARM64_NEON_CIEDE_H_

#include <stdint.h>

/* dE00 of n pixels (the whole fours of them; the caller does the rest):
 * lab[0..2] the first colours' L, a and b, lab[3..5] the second's. k25_7 is
 * ciede.c's powf(25., 7). Keeps ciede2000()'s order of operations and types. */
void ciede2000_neon(const float *const lab[6], unsigned n, float k25_7, float *de00);

/* Lab colours of n triplets of samples (yuv[0..2], at most 2^bpc - 1) to
 * lab[0..2], the same floats as ciede.c's get_lab_color(), or NaN in lab[0] for a
 * colour it cannot be sure of: so the order of operations is free. All six have
 * room for n rounded up to a multiple of 4. */
void lab_colors_neon(const uint16_t *const yuv[3], unsigned n, unsigned bpc, float *const lab[3]);

#endif /* ARM64_NEON_CIEDE_H_ */
