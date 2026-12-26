/*
 * Copyright 2001-2012 Xiph.Org and contributors.
 *
 * SPDX-License-Identifier: BSD-2-Clause
 */

#ifndef LIBVMAF_FEATURE_X86_PSNR_HVS_AVX512_H
#define LIBVMAF_FEATURE_X86_PSNR_HVS_AVX512_H

/* From one block to the next: the only step that psnr_hvs_blocks_avx512() has */
#define PSNR_HVS_AVX512_STEP 7

/* psnr_hvs_blocks_avx2() (psnr_hvs_avx2.h), 16 blocks at a time, for VMAF_X86_CPU_FLAG_AVX512 */
int psnr_hvs_blocks_avx512(const unsigned char *src, int src_stride, const unsigned char *dst, int dst_stride,
                           int depth, int y, int w, const float *mask, const float *csf, double *ret, int *pixels);

#endif /* LIBVMAF_FEATURE_X86_PSNR_HVS_AVX512_H */
