/**
 *
 *  Copyright (c) 2011, Tom Distler (http://tdistler.com)
 *  Copyright 2026 Lusoris
 *
 * SPDX-License-Identifier: BSD-2-Clause-Patent AND BSD-3-Clause
 */

#ifndef LIBVMAF_FEATURE_X86_CONVOLVE_AVX2_H
#define LIBVMAF_FEATURE_X86_CONVOLVE_AVX2_H

/*
 * iqa/convolve.c's 1D separable filter for AVX2: normalized kernels of at most
 * CONVOLVE_AVX2_MAX_TAPS taps each way, outputs only where the kernel is all
 * inside the picture. The same outputs as plain C's. workspace (w x h floats)
 * and result may be NULL: the function then has its own, and works in place.
 */
#define CONVOLVE_AVX2_MAX_TAPS 15
void iqa_convolve_avx2(float *img, int w, int h, const float *kernel_h, const float *kernel_v,
                       int kw, int kh, int normalized, float *workspace, float *result, int *rw,
                       int *rh);

#endif /* LIBVMAF_FEATURE_X86_CONVOLVE_AVX2_H */
