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

// This is in large part a port of the ciede2000 implementation from av-metrics
// (https://github.com/rust-av/av-metrics) which has the following license:

/*
The MIT License (MIT)
Copyright (c) 2019 Joshua Holmer

Permission is hereby granted, free of charge, to any person obtaining a copy of
this software and associated documentation files (the "Software"), to deal in
the Software without restriction, including without limitation the rights to
use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies
of the Software, and to permit persons to whom the Software is furnished to do
so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
*/

#include <errno.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "cpu.h"
#include "feature_collector.h"
#include "feature_extractor.h"
#include "mem.h"
#include "opt.h"
#if ARCH_X86
#include "x86/ciede_avx2.h"
#if HAVE_AVX512
#include "x86/ciede_avx512.h"
#endif
#elif ARCH_AARCH64
#include "arm64/ciede_neon.h"
#endif

// The Lab colours of recently seen (y, u, v) triplets, direct-mapped: on real
// video 45 to 80 % of the conversions repeat (4K 10-bit encodes), and
// looking a colour up takes a fraction of the time of get_lab_color.
// 2^16 entries (1 MB) per extractor context, one per libvmaf thread: twice as
// many gain 2 to 5 % of CIEDE2000's time. With AVX2 a colour is calculated about
// as fast as it is looked up, and there is no cache.
enum { LAB_CACHE_BITS = 16 };

// A triplet's 48 bits are hashed to 48 bits without loss: 16 are the entry's
// place in the cache and the other 32 its tag, so an entry with a triplet's tag
// in the triplet's place is that triplet's.
typedef struct LabCacheEntry {
    uint32_t tag;
    float l, a, b;  // l is NaN in an empty entry
} LabCacheEntry;

// Colours looked up, and the missing ones calculated, at a time
enum { LAB_BATCH = 64 };

typedef struct CiedeState {
    // 4:2:2 pictures, upscaled to 4:4:4 (scale_chroma_planes); 4:2:0 and
    // 4:4:4 are read in place.
    VmafPicture ref;
    VmafPicture dist;
    void (*scale_chroma_planes)(VmafPicture *in, VmafPicture *out);
    LabCacheEntry *lab_cache;  // NULL: every colour is calculated
    // A row's pixels that differ, w numbers each and room up to whole batches:
    // their samples (the reference's y, u, v, then the distorted video's), Lab
    // colours (L, a, b of both) and dE00 values.
    uint16_t *row_yuv[6];
    float *row_lab[6];
    float *row_de00;
    // get_lab_color of n colours, 1 <= n <= LAB_BATCH. yuv and lab have room
    // for LAB_BATCH: SIMD reads and writes whole vectors. SIMD calculates
    // without pow, and marks with a NaN in lab[0] a colour whose rounding to
    // float may depend on the last bits of the C library's pow. So the colours
    // are get_lab_color's on every system whose pow is good to about an ulp.
    void (*lab_colors)(const uint16_t *const yuv[3], unsigned n, unsigned bpc, float *const lab[3]);
    // pack_differing for the first w columns, a multiple of 8, of the rows `row`
    // of the planes (the reference's y, u, v, then the distorted video's), u and v
    // half as wide if `halved`; NULL where the CPU has no SIMD for it
    unsigned (*pack_differing_simd)(uint16_t *const packed[6], const uint8_t *const row[6], unsigned w,
                                    unsigned bpc, int halved);
    // dE00 of a row's n pixels, filled up to a whole eight, where the CPU has SIMD
    // (x86/ciede_avx2.c, x86/ciede_avx512.c, arm64/ciede_neon.c), else NULL:
    // the scalar ciede2000. Both have room for whole batches.
    void (*ciede2000_simd)(const float *const lab[6], unsigned n, float k25_7, float *de00);
} CiedeState;

static void scale_chroma_planes_hbd(VmafPicture *in, VmafPicture *out)
{
    const int ss_hor = in->pix_fmt != VMAF_PIX_FMT_YUV444P;
    const int ss_ver = in->pix_fmt == VMAF_PIX_FMT_YUV420P;

    for (unsigned p = 0; p < 3; p++) {
        uint16_t *in_buf = in->data[p];
        uint16_t *out_buf = out->data[p];
        for (unsigned i = 0; i < out->h[p]; i++) {
            for (unsigned j = 0; j < out->w[p]; j++) {
                out_buf[j] = in_buf[(j / ((p && ss_ver) ? 2 : 1))];
            }
            in_buf += (((p && ss_hor) ? i % 2 : 1) * in->stride[p]) / 2;
            out_buf += out->stride[p] / 2;
        }
    }
}

static void scale_chroma_planes(VmafPicture *in, VmafPicture *out)
{
    const int ss_hor = in->pix_fmt != VMAF_PIX_FMT_YUV444P;
    const int ss_ver = in->pix_fmt == VMAF_PIX_FMT_YUV420P;

    for (unsigned p = 0; p < 3; p++) {
        uint8_t *in_buf = in->data[p];
        uint8_t *out_buf = out->data[p];
        for (unsigned i = 0; i < out->h[p]; i++) {
            for (unsigned j = 0; j < out->w[p]; j++) {
                out_buf[j] = in_buf[(j / ((p && ss_ver) ? 2 : 1))];
            }
            in_buf += ((p && ss_hor) ? i % 2 : 1) * in->stride[p];
            out_buf += out->stride[p];
        }
    }
}

static void lab_colors_c(const uint16_t *const yuv[3], unsigned n, unsigned bpc, float *const lab[3]);

static int init(VmafFeatureExtractor *fex, enum VmafPixelFormat pix_fmt,
                unsigned bpc, unsigned w, unsigned h)
{
    CiedeState *s = fex->priv;
    int err = 0;

    if (pix_fmt == VMAF_PIX_FMT_YUV400P)
        return -EINVAL;

    if (pix_fmt != VMAF_PIX_FMT_YUV444P) {
        switch (bpc) {
        case 8:
            s->scale_chroma_planes = scale_chroma_planes;
            break;
        case 10:
        case 12:
        case 16:
            s->scale_chroma_planes = scale_chroma_planes_hbd;
            break;
        default:
            return -EINVAL;
        }
    }

    int use_lab_cache = 1;
    s->lab_colors = lab_colors_c;
    s->ciede2000_simd = NULL;
    s->pack_differing_simd = NULL;
#if ARCH_X86
    if (vmaf_get_cpu_flags() & VMAF_X86_CPU_FLAG_AVX2) {
        use_lab_cache = 0;
        s->lab_colors = lab_colors_avx2;
        s->ciede2000_simd = ciede2000_avx2;
        s->pack_differing_simd = ciede_pack_differing_avx2;
    }
#if HAVE_AVX512
    if (vmaf_get_cpu_flags() & VMAF_X86_CPU_FLAG_AVX512) {
        /* libvmaf-fast: on Zen 4 (Ryzen 7 8845HS) the whole metric takes 0.88 of
         * the CPU time with AVX2 at 1080p, 8 bits, and 0.89 at 4K, 10 bits. */
        s->lab_colors = lab_colors_avx512;
        s->ciede2000_simd = ciede2000_avx512;
    }
#endif
#elif ARCH_AARCH64
    if (vmaf_get_cpu_flags() & VMAF_ARM_CPU_FLAG_NEON) {
        s->lab_colors = lab_colors_neon;
        s->ciede2000_simd = ciede2000_neon;
    }
#endif

    s->lab_cache = use_lab_cache ? malloc(sizeof(*s->lab_cache) << LAB_CACHE_BITS) : NULL;
    // one block for the thirteen rows
    const size_t room = ((size_t)w + LAB_BATCH - 1) / LAB_BATCH * LAB_BATCH;
    s->row_lab[0] = malloc((7 * sizeof(float) + 6 * sizeof(uint16_t)) * room);
    if ((use_lab_cache && !s->lab_cache) || !s->row_lab[0]) {
        // close() does not run after a failed init
        free(s->lab_cache);
        free(s->row_lab[0]);
        s->lab_cache = NULL;
        s->row_lab[0] = NULL;
        return -ENOMEM;
    }
    for (unsigned k = 0; use_lab_cache && k < 1u << LAB_CACHE_BITS; k++)
        s->lab_cache[k] = (LabCacheEntry) { .l = NAN };
    for (unsigned k = 1; k < 6; k++)
        s->row_lab[k] = s->row_lab[k - 1] + room;
    s->row_de00 = s->row_lab[5] + room;
    s->row_yuv[0] = (uint16_t *)(s->row_de00 + room);
    for (unsigned k = 1; k < 6; k++)
        s->row_yuv[k] = s->row_yuv[k - 1] + room;

    if (pix_fmt != VMAF_PIX_FMT_YUV422P)
        return 0;

    err |= vmaf_picture_alloc(&s->ref, VMAF_PIX_FMT_YUV444P, bpc, w, h);
    err |= vmaf_picture_alloc(&s->dist, VMAF_PIX_FMT_YUV444P, bpc, w, h);
    if (err) {
        if (s->ref.data[0])
            vmaf_picture_unref(&s->ref);
        if (s->dist.data[0])
            vmaf_picture_unref(&s->dist);
        free(s->lab_cache);
        free(s->row_lab[0]);
        s->lab_cache = NULL;
        s->row_lab[0] = NULL;
    }
    return err;
}

static float get_h_prime(const float x, const float y)
{
    if ((x == 0.0) && (y == 0.0))
        return 0.0;
    float hue_angle = atan2(x, y);
    if (hue_angle < 0.0)
        hue_angle += 2. * M_PI;
    return hue_angle;
}

static float get_delta_h_prime(const float c1, const float c2,
                               const float h_prime_1, const float h_prime_2)
{
    if ((c1 == 0.0) || (c2 == 0.0))
        return 0.0;
    if (fabsf(h_prime_1 - h_prime_2) <= M_PI)
        return h_prime_2 - h_prime_1;
    if (h_prime_2 <= h_prime_1)
        return h_prime_2 - h_prime_1 + 2. * M_PI;
    else
        return h_prime_2 - h_prime_1 - 2. * M_PI;

}

static float get_upcase_h_bar_prime(const float h_prime_1,
                                    const float h_prime_2)
{
    return fabs((h_prime_1 - h_prime_2)) > M_PI ?
        (h_prime_1 + h_prime_2 + 2.0 * M_PI) / 2.0 :
        (h_prime_1 + h_prime_2) / 2.0;
}

static float get_upcase_t(const float upcase_h_bar_prime)
{
    return 1.0 -
           0.17 * cos(upcase_h_bar_prime - M_PI / 6.0) +
           0.24 * cos(2.0 * upcase_h_bar_prime) +
           0.32 * cos(3.0 * upcase_h_bar_prime + M_PI / 30.0) -
           0.20 * cos(4.0 * upcase_h_bar_prime - 7.0 * M_PI / 20.0);
}

static float radians_to_degrees(const float radians)
{
    return radians * (180.0 / M_PI);
}

static float degrees_to_radians(const float degrees)
{
    return degrees * (M_PI / 180.0);
}

static float get_r_sub_t(const float c_bar_prime,
                         const float upcase_h_bar_prime)
{
    const float degrees =
        (radians_to_degrees(upcase_h_bar_prime) - 275.0) * (1.0 / 25.0);

    return -2.0 *
          sqrt(powf(c_bar_prime, 7) / (powf(c_bar_prime, 7) + powf(25., 7))) *
          sin(degrees_to_radians(60.0 * exp(-(powf(degrees, 2)))));
}

typedef struct LABColor {
    const float l;
    const float a;
    const float b;
} LABColor;

typedef struct KSubArgs {
    const float l;
    const float c;
    const float h;
} KSubArgs;

// The squares below were pow(x, 2) of floats: a float's square fits a
// double's 53-bit mantissa exactly, and pow (faithful in every C library)
// returns an exactly representable result exactly, so each product is the
// same double as the pow call, at a fraction of its time (ciede2000 1.9x
// faster, identical on 6 million colour pairs). Contraction is off in them:
// clang would otherwise fuse x * x + y * y into an FMA where FMA is native
// (Arm), and the sum would no longer be the two pow results added.
static double square_sum_2(double x, double y)
{
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    return x * x + y * y;
}

static double square_sum_3(double x, double y, double z)
{
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    return x * x + y * y + z * z;
}

static float ciede2000(LABColor color_1, LABColor color_2, KSubArgs ksub)
{
    const float delta_l_prime = color_2.l - color_1.l;
    const float l_bar = (color_1.l + color_2.l) / 2;
    const float c1 = sqrt(square_sum_2(color_1.a, color_1.b));
    const float c2 = sqrt(square_sum_2(color_2.a, color_2.b));
    const float c_bar = (c1 + c2) / 2;
    const double c_bar_7 = pow(c_bar, 7);
    const double g = 1 - sqrt(c_bar_7 / (c_bar_7 + pow(25, 7)));
    const float a_prime_1 = color_1.a + (color_1.a / 2) * g;
    const float a_prime_2 = color_2.a + (color_2.a / 2) * g;
    const float c_prime_1 = sqrt(square_sum_2(a_prime_1, color_1.b));
    const float c_prime_2 = sqrt(square_sum_2(a_prime_2, color_2.b));
    const float c_bar_prime = (c_prime_1 + c_prime_2) / 2;
    const float delta_c_prime = c_prime_2 - c_prime_1;
    const float l_offset = l_bar - 50;
    const double l_offset_2 = (double)l_offset * l_offset;
    const float s_sub_l = 1. + ((0.015 * l_offset_2) / sqrt(20 + l_offset_2));
    const float s_sub_c = 1. + 0.045 * c_bar_prime;
    const float h_prime_1 = get_h_prime(color_1.b, a_prime_1);
    const float h_prime_2 = get_h_prime(color_2.b, a_prime_2);
    const float delta_h_prime = get_delta_h_prime(c1, c2, h_prime_1, h_prime_2);
    const float delta_upcase_h_prime =
            2.0 * sqrt(c_prime_1 * c_prime_2) * sin(delta_h_prime / 2.0);
    const float upcase_h_bar_prime =
        get_upcase_h_bar_prime(h_prime_1, h_prime_2);
    const float upcase_t = get_upcase_t(upcase_h_bar_prime);
    const float s_sub_upcase_h = 1.0 + 0.015 * c_bar_prime * upcase_t;
    const float r_sub_t = get_r_sub_t(c_bar_prime, upcase_h_bar_prime);
    const float lightness = delta_l_prime / (ksub.l * s_sub_l);
    const float chroma  = delta_c_prime / (ksub.c * s_sub_c);
    const float hue = delta_upcase_h_prime / (ksub.h * s_sub_upcase_h);

    return sqrt(square_sum_3(lightness, chroma, hue) + r_sub_t * chroma * hue);
}

static double pow_2_4(double x)
{
    return pow(x, 2.4);
}

static double rgb_to_xyz_map(double c)
{
    if (c > 10. / 255.) {
        const double A = 0.055;
        const double D = 1.0 / 1.055;
        return pow_2_4((c + A) * D);
    } else {
        const double D = 1.0 / 12.92;
        return (c * D);
    }
}

static double cbrt_approx(double c)
{
    return pow(c, 1.0 / 3.0);
}

static float xyz_to_lab_map(double c)
{
    const double KAPPA = 24389.0 / 27.0;
    const double EPSILON = 216.0 / 24389.0;

    if (c > EPSILON) {
        return cbrt_approx(c);
    } else {
        return (KAPPA * c + 16.0) * (1.0 / 116.0);
    }
}

static LABColor get_lab_color(double y, double u, double v, unsigned bpc)
{
    const double scale = 1 << (bpc - 8);

    y = (y - 16.  * scale) * (1. / (219. * scale));
    u = (u - 128. * scale) * (1. / (224. * scale));
    v = (v - 128. * scale) * (1. / (224. * scale));

    // Assumes BT.709
    double r = y + 1.28033 * v;
    double g = y - 0.21482 * u - 0.38059 * v;
    double b = y + 2.12798 * u;

    r = rgb_to_xyz_map(r);
    g = rgb_to_xyz_map(g);
    b = rgb_to_xyz_map(b);

    double x = r * 0.4124564390896921 + g * 0.357576077643909 +
              b * 0.18043748326639894;
          y = r * 0.21267285140562248 + g * 0.715152155287818 +
              b * 0.07217499330655958;
    double z = r * 0.019333895582329317 + g * 0.119192025881303 +
              b * 0.9503040785363677;

    x = xyz_to_lab_map(x * (1.0 / 0.95047));
    y = xyz_to_lab_map(y);
    z = xyz_to_lab_map(z * (1.0 / 1.08883));

    LABColor lab_color = {
        .l = (116.0 * y) - 16.0,
        .a = 500.0 * (x - y),
        .b = 200.0 * (y - z),
    };

    return lab_color;
}

static void lab_colors_c(const uint16_t *const yuv[3], unsigned n, unsigned bpc, float *const lab[3])
{
    for (unsigned k = 0; k < n; k++) {
        const LABColor color = get_lab_color(yuv[0][k], yuv[1][k], yuv[2][k], bpc);
        lab[0][k] = color.l;
        lab[1][k] = color.a;
        lab[2][k] = color.b;
    }
}

// get_lab_color of n colours, 1 <= n <= LAB_BATCH, as s->lab_colors, but with no
// doubt
static void calculate_lab(const CiedeState *s, const uint16_t *const yuv[3], unsigned n, unsigned bpc,
                          float *const lab[3])
{
    // samples above the depth's maximum are converted as they are, but only
    // by lab_colors_c: the SIMD colours are not proved there
    unsigned bits = 0;
    for (unsigned k = 0; k < n; k++)
        bits |= yuv[0][k] | yuv[1][k] | yuv[2][k];
    (bits >> bpc ? lab_colors_c : s->lab_colors)(yuv, n, bpc, lab);
    for (unsigned k = 0; k < n; k++)
        if (lab[0][k] != lab[0][k])  // a NaN: isnan is slow with MSVC
            lab_colors_c((const uint16_t *const[3]) { yuv[0] + k, yuv[1] + k, yuv[2] + k }, 1, bpc,
                         (float *const[3]) { lab[0] + k, lab[1] + k, lab[2] + k });
}

// get_lab_color of n colours, through the cache
static void lab_colors_cached(const CiedeState *s, uint16_t *const yuv[3], unsigned n, unsigned bpc,
                              float *const lab[3])
{
    for (unsigned start = 0; start < n; start += LAB_BATCH) {
        const unsigned end = n - start < LAB_BATCH ? n : start + LAB_BATCH;
        // the missing colours: samples, column in yuv and lab, place in the cache, tag
        uint16_t samples[3][LAB_BATCH] = { { 0 } };
        unsigned column[LAB_BATCH];
        uint32_t place[LAB_BATCH], tag[LAB_BATCH];
        unsigned missing = 0;
        for (unsigned j = start; j < end; j++) {
            // No branch on what is found: it is hard to predict. A colour that
            // is there overwrites the list's end.
            const uint64_t key = yuv[0][j] | (uint64_t)yuv[1][j] << 16 | (uint64_t)yuv[2][j] << 32;
            const uint64_t hash = (key * 0x9E3779B97F4A7C15ull) << 16;  // 48 bits, at the top
            const LabCacheEntry *entry = &s->lab_cache[hash >> (64 - LAB_CACHE_BITS)];
            lab[0][j] = entry->l;
            lab[1][j] = entry->a;
            lab[2][j] = entry->b;
            for (unsigned k = 0; k < 3; k++)
                samples[k][missing] = yuv[k][j];
            column[missing] = j;
            place[missing] = (uint32_t)(hash >> (64 - LAB_CACHE_BITS));
            tag[missing] = (uint32_t)(hash >> 16);
            missing += (entry->tag != (uint32_t)(hash >> 16)) | !!isnan(entry->l);
        }
        if (!missing)
            continue;

        float color[3][LAB_BATCH];
        calculate_lab(s, (const uint16_t *const[3]) { samples[0], samples[1], samples[2] }, missing, bpc,
                      (float *const[3]) { color[0], color[1], color[2] });
        for (unsigned m = 0; m < missing; m++) {
            s->lab_cache[place[m]] = (LabCacheEntry) { tag[m], color[0][m], color[1][m], color[2][m] };
            for (unsigned k = 0; k < 3; k++)
                lab[k][column[m]] = color[k][m];
        }
    }
}

static unsigned min_unsigned(unsigned a, unsigned b) { return a < b ? a : b; }

// get_lab_color of a row's n colours
static void lab_colors_of_row(const CiedeState *s, uint16_t *const yuv[3], unsigned n, unsigned bpc,
                              float *const lab[3])
{
    if (s->lab_cache) {
        lab_colors_cached(s, yuv, n, bpc, lab);
        return;
    }
    for (unsigned start = 0; start < n; start += LAB_BATCH)
        calculate_lab(s, (const uint16_t *const[3]) { yuv[0] + start, yuv[1] + start, yuv[2] + start },
                      min_unsigned(n - start, LAB_BATCH), bpc,
                      (float *const[3]) { lab[0] + start, lab[1] + start, lab[2] + start });
}

static unsigned sample(const VmafPicture *pic, unsigned plane, unsigned i, unsigned j)
{
    if (pic->bpc == 8)
        return ((const uint8_t *)pic->data[plane])[i * pic->stride[plane] + j];
    return ((const uint16_t *)pic->data[plane])[i * (pic->stride[plane] / 2) + j];
}

// Packs the samples of row i's columns from `first` to `end` whose pixels differ,
// in raster order, into s->row_yuv. Returns how many do. The chroma planes are
// halved by `shift`.
static unsigned pack_differing(const CiedeState *s, const VmafPicture *ref, const VmafPicture *dist,
                               unsigned shift, unsigned i, unsigned first, unsigned end)
{
    // An odd size's last luma row and column read the last chroma row and
    // column (the chroma planes are half the size rounded down); the upscale
    // read past the planes there.
    const unsigned ci = min_unsigned(i >> shift, ref->h[1] - 1);
    unsigned n = 0, j = first;
    if (s->pack_differing_simd && !first) {
        const uint8_t *row[6];
        for (unsigned k = 0; k < 3; k++) {
            row[k] = (const uint8_t *)ref->data[k] + (k ? ci : i) * ref->stride[k];
            row[k + 3] = (const uint8_t *)dist->data[k] + (k ? ci : i) * dist->stride[k];
        }
        j = end & ~7u;
        n = s->pack_differing_simd(s->row_yuv, row, j, ref->bpc, shift);
    }
    for (; j < end; j++) {
        const unsigned cj = min_unsigned(j >> shift, ref->w[1] - 1);
        unsigned differs = 0;
        for (unsigned k = 0; k < 3; k++) {
            const unsigned a = sample(ref, k, k ? ci : i, k ? cj : j);
            const unsigned b = sample(dist, k, k ? ci : i, k ? cj : j);
            s->row_yuv[k][n] = a;
            s->row_yuv[k + 3][n] = b;
            differs |= a ^ b;
        }
        n += differs != 0;  // else the next pixel overwrites it
    }
    return n;
}

// Adds the dE00 of row i's columns from `first` to `end` to `sum`, in raster
// order, as one pixel at a time did. Pixels that are the same in both videos are
// left out: their dE00 is exactly 0, scalar and SIMD, which changes no sum.
static double add_de00(double sum, const CiedeState *s, const VmafPicture *ref, const VmafPicture *dist,
                       unsigned shift, unsigned i, unsigned first, unsigned end, int simd)
{
    const unsigned n = pack_differing(s, ref, dist, shift, i, first, end);
    if (!n)
        return sum;

    // SIMD's last eight filled up with its last pixel, whose copies' dE00 are not
    // added
    unsigned filled = n;
    for (; filled & 7; filled++)
        for (unsigned k = 0; k < 6; k++)
            s->row_yuv[k][filled] = s->row_yuv[k][n - 1];
    lab_colors_of_row(s, s->row_yuv, filled, ref->bpc, s->row_lab);
    lab_colors_of_row(s, s->row_yuv + 3, filled, dist->bpc, s->row_lab + 3);
    float *const *lab = s->row_lab;
    if (simd) {
        s->ciede2000_simd((const float *const *)lab, filled, powf(25., 7), s->row_de00);
    } else {
        const KSubArgs default_ksub = { .l = 0.65, .c = 1.0, .h = 4.0 };
        for (unsigned k = 0; k < n; k++) {
            const LABColor color_1 = { .l = lab[0][k], .a = lab[1][k], .b = lab[2][k] };
            const LABColor color_2 = { .l = lab[3][k], .a = lab[4][k], .b = lab[5][k] };
            s->row_de00[k] = ciede2000(color_1, color_2, default_ksub);
        }
    }
    for (unsigned k = 0; k < n; k++)
        sum += s->row_de00[k];
    return sum;
}

static int extract(VmafFeatureExtractor *fex,
                   VmafPicture *ref_pic, VmafPicture *ref_pic_90,
                   VmafPicture *dist_pic, VmafPicture *dist_pic_90,
                   unsigned index, VmafFeatureCollector *feature_collector)
{
    CiedeState *s = fex->priv;
    (void) ref_pic_90;
    (void) dist_pic_90;

    VmafPicture *ref = ref_pic;
    VmafPicture *dist = dist_pic;
    // 4:2:0's chroma is read where it is, a sample for each 2x2 block of luma
    // (as the 4:4:4 copy the extractor made before held it); 4:2:2's is
    // still upscaled first, which reads its rows as 4:2:0's.
    unsigned shift = ref_pic->pix_fmt == VMAF_PIX_FMT_YUV420P;
    if (ref_pic->pix_fmt == VMAF_PIX_FMT_YUV422P) {
        ref = &s->ref;
        dist = &s->dist;
        s->scale_chroma_planes(ref_pic, ref);
        s->scale_chroma_planes(dist_pic, dist);
    }
    if (ref->bpc != 8 && ref->bpc != 10 && ref->bpc != 12 && ref->bpc != 16)
        return -EINVAL;

    const unsigned w = ref->w[0];
    const unsigned simd_end = s->ciede2000_simd ? w & ~3u : 0;
    double de00_sum = 0.;
    for (unsigned i = 0; i < ref->h[0]; i++) {
        de00_sum = add_de00(de00_sum, s, ref, dist, shift, i, 0, simd_end, 1);
        de00_sum = add_de00(de00_sum, s, ref, dist, shift, i, simd_end, w, 0);
    }

    const double score = 45. - 20. *
                         log10(de00_sum / (ref_pic->w[0] * ref_pic->h[0]));
    return vmaf_feature_collector_append(feature_collector, "ciede2000", score,
                                         index);
}

static int close(VmafFeatureExtractor *fex)
{
    CiedeState *s = fex->priv;
    if (s->ref.data[0] && s->dist.data[0]) {
        vmaf_picture_unref(&s->ref);
        vmaf_picture_unref(&s->dist);
    }
    free(s->lab_cache);
    s->lab_cache = NULL;
    free(s->row_lab[0]);
    s->row_lab[0] = NULL;
    return 0;
}

static const char *provided_features[] = {
    "ciede2000",
    NULL
};

VmafFeatureExtractor vmaf_fex_ciede = {
    .name = "ciede",
    .init = init,
    .extract = extract,
    .close = close,
    .priv_size = sizeof(CiedeState),
    .provided_features = provided_features,
};
