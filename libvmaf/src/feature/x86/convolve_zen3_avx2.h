/**
 *
 *  Copyright 2026 4KVCD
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

#ifndef LIBVMAF_FEATURE_X86_CONVOLVE_ZEN3_AVX2_H
#define LIBVMAF_FEATURE_X86_CONVOLVE_ZEN3_AVX2_H

/*
 * iqa/convolve.c's 1D separable filter with AVX2, the faster one on AMD's Zen 3
 * and Zen 4: normalized windows of at most CONVOLVE_ZEN3_MAX_TAPS taps each way.
 * Outputs only where the window is all inside the picture, the same ones as plain
 * C's. cache is the caller's, w x h floats; result may be img.
 */
#define CONVOLVE_ZEN3_MAX_TAPS 15
void iqa_convolve_zen3_avx2(const float *img, int w, int h, const float *window_h, const float *window_v,
                            int taps_h, int taps_v, float *cache, float *result);

#endif /* LIBVMAF_FEATURE_X86_CONVOLVE_ZEN3_AVX2_H */
