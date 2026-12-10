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

#ifndef X86_AVX512ICL_VIF_H_
#define X86_AVX512ICL_VIF_H_

#include "feature/integer_vif.h"

void vif_subsample_rd_8_avx512icl(VifBuffer buf, unsigned w, unsigned h);

void vif_subsample_rd_16_avx512icl(VifBuffer buf, unsigned w, unsigned h, int scale,
                                   int bpc);

void vif_statistic_8_avx512icl(struct VifPublicState *s, float *num, float *den, unsigned w, unsigned h);

void vif_statistic_16_avx512icl(struct VifPublicState *s, float *num, float *den, unsigned w, unsigned h, int bpc, int scale);

/* The same with two gain limits, `gain_limits` in place of the state's */
void vif_statistic_8_two_limits_avx512icl(struct VifPublicState *s, const double gain_limits[2], float num[2], float *den, unsigned w, unsigned h);

void vif_statistic_16_two_limits_avx512icl(struct VifPublicState *s, const double gain_limits[2], float num[2], float *den, unsigned w, unsigned h, int bpc, int scale);

/* The statistic's log2_32 of numbers from 2^17 to 2^31 - 1, n a multiple of 16; for checkasm */
void vif_log2_avx512icl(uint32_t *dst, const uint32_t *x, unsigned n);

#endif /* X86_AVX512ICL_VIF_H_ */
