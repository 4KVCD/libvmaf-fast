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

#ifndef LIBVMAF_FEATURE_X86_CONVOLVE_AVX512ICL_H
#define LIBVMAF_FEATURE_X86_CONVOLVE_AVX512ICL_H

/*
 * iqa/convolve.c's 1D separable filter with AVX-512, for normalized windows that
 * iqa_window_fits_avx512icl takes each way: SSIM's of 11 taps. Outputs only where
 * the window is all inside the picture, the same ones as plain C's. cache is the
 * caller's, w x h floats; result may be img.
 */
#define CONVOLVE_AVX512ICL_TAPS 11
int iqa_window_fits_avx512icl(const float *window, int taps);
void iqa_convolve_avx512icl(const float *img, int w, int h, const float *window_h, const float *window_v,
                            float *cache, float *result);

#endif /* LIBVMAF_FEATURE_X86_CONVOLVE_AVX512ICL_H */
