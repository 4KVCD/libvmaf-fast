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

#ifndef X86_AVX512_CIEDE_H_
#define X86_AVX512_CIEDE_H_

#include <stdint.h>

/* ciede2000_avx2(), and lab_colors_avx2() for 1 <= n <= 64: the same floats. Every
 * array has room up to a multiple of 8. */
void ciede2000_avx512(const float *const lab[6], unsigned n, float k25_7, float *de00);
void lab_colors_avx512(const uint16_t *const yuv[3], unsigned n, unsigned bpc, float *const lab[3]);

#endif /* X86_AVX512_CIEDE_H_ */
