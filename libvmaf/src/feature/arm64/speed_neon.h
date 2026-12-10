/**
 * Copyright 2026 Dan Trapp.
 *
 * Licensed under the BSD+Patent License (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     https://opensource.org/licenses/BSDplusPatent
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#ifndef ARM64_SPEED_NEON_H_
#define ARM64_SPEED_NEON_H_

#include <stddef.h>

double compute_cov_kernel_neon(const float *data_x, const float *data_y,
                               size_t stride_px, size_t height, size_t width,
                               double mean_x, double mean_y);

/* vif_filter1d_dec16_s needs arithmetic on vector types, which MSVC lacks. */
#if !defined(_MSC_VER) || defined(__clang__)
#define HAVE_FILTER1D_DEC16_NEON 1

/* vif_filter1d_dec16_scalar_s (vif_tools.c), bit for bit; strides in floats. */
void filter1d_dec16_neon(const float *f, const float *src, float *dst,
                         float *tmp, int w, int h, ptrdiff_t src_stride,
                         ptrdiff_t dst_stride, int fwidth);
#else
#define HAVE_FILTER1D_DEC16_NEON 0
#endif

#endif /* ARM64_SPEED_NEON_H_ */
