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

#include "test.h"
#include "feature/ciede.c"

static int close_enough(float a, float b)
{
    const float epsilon = 1e-9f;
    return fabs(a - b) < epsilon;
}

static const KSubArgs default_ksub = { .l = 0.65, .c = 1.0, .h = 4.0 };

static char *test_ciede()
{
    const LABColor color_1 = { .l = 0.052488625, .a = -0.587470829, .b = -8.98771572 };
    const LABColor color_2 = { .l = 0.465437293, .a = 0.386364758, .b = -12.7648535 };

    const float de00 = ciede2000(color_1, color_2, default_ksub);
    mu_assert("de00 for this input should be 2.54780269",
              close_enough(de00, 2.54780269));

    return NULL;
}

static char *test_ciede2()
{
    const LABColor color_1 = { .l = 87.156334, .a = -12.049645, .b = -1.205325 };
    const LABColor color_2 = { .l = 83.455727, .a = -9.040445, .b = -8.894289 };

    const float de00 = ciede2000(color_1, color_2, default_ksub);
    mu_assert("de00 for this input should be 4.22714281",
              close_enough(de00, 4.22714281));

    return NULL;
}

static char *test_ciede3()
{
    const LABColor color_1 = { .l = 79.718491, .a = 9.109915, .b = 13.727915 };
    const LABColor color_2 = { .l = 78.717224, .a = 7.526546, .b = 5.597448 };

    const float de00 = ciede2000(color_1, color_2, default_ksub);
    mu_assert("de00 for this input should be 4.26012468",
              close_enough(de00, 4.26012468));

    return NULL;
}

static char *test_ciede4()
{
    const LABColor color_1 = { .l = 99.205299, .a = -3.339410, .b = 1.205873 };
    const LABColor color_2 = { .l = 97.991730, .a = -2.497345, .b = 2.473533 };

    const float de00 = ciede2000(color_1, color_2, default_ksub);
    mu_assert("de00 for this input should be 1.26915979",
              close_enough(de00, 1.26915979));

    return NULL;
}

static unsigned next_random(unsigned *seed)
{
    *seed = *seed * 1103515245u + 12345u;
    return *seed >> 8;
}

/* libvmaf-fast: the SIMD dE00 (x86/ciede_avx2.c, x86/ciede_avx512.c or
 * arm64/ciede_neon.c, where the CPU has AVX2, AVX-512 or NEON) is the scalar one
 * but for rare last-bit differences of its own atan2, sin, cos, exp and powers:
 * colours near each other (a lossy video's error), far apart, next to grey, greys
 * and identical pairs, 10-bit. An identical pair's is exactly 0 in both: extract()
 * leaves those pixels out. AVX2 and AVX-512 give the same floats. */
static char *check_simd_matches_scalar()
{
    CiedeState s = { 0 };
    VmafFeatureExtractor fex = { .priv = &s };
    enum { N = 20000 };
    vmaf_init_cpu();
    mu_assert("init failed", !init(&fex, VMAF_PIX_FMT_YUV444P, 10, N, 1));
    if (!s.ciede2000_simd) {  // no SIMD on this CPU
        close(&fex);
        return NULL;
    }
    unsigned seed = 1;
    for (unsigned i = 0; i < N; i++) {
        const unsigned kind = i % 8;  // 0-3 near, 4 far, 5 next to grey, 6 grey, 7 identical
        unsigned yuv[2][3];
        for (unsigned p = 0; p < 3; p++) {
            int x = next_random(&seed) % 1024;
            int y = kind == 4 ? (int)(next_random(&seed) % 1024) : x + (int)(next_random(&seed) % 33) - 16;
            if (kind == 5 && p) x = 511 + next_random(&seed) % 3, y = 511 + next_random(&seed) % 3;
            if (kind == 6 && p) x = y = 512;
            if (kind == 7) y = x;
            yuv[0][p] = x;
            yuv[1][p] = y < 0 ? 0 : y > 1023 ? 1023 : y;
        }
        for (unsigned k = 0; k < 2; k++) {
            const LABColor lab = get_lab_color(yuv[k][0], yuv[k][1], yuv[k][2], 10);
            s.row_lab[3 * k][i] = lab.l;
            s.row_lab[3 * k + 1][i] = lab.a;
            s.row_lab[3 * k + 2][i] = lab.b;
        }
    }
    s.ciede2000_simd((const float *const *)s.row_lab, N, powf(25., 7), s.row_de00);
    unsigned differ = 0;
    for (unsigned i = 0; i < N; i++) {
        const LABColor color_1 = { .l = s.row_lab[0][i], .a = s.row_lab[1][i], .b = s.row_lab[2][i] };
        const LABColor color_2 = { .l = s.row_lab[3][i], .a = s.row_lab[4][i], .b = s.row_lab[5][i] };
        const float de00 = ciede2000(color_1, color_2, default_ksub);
        mu_assert("the dE00 of an identical pair is not 0", i % 8 != 7 || (de00 == 0 && s.row_de00[i] == 0));
        if (de00 == s.row_de00[i])
            continue;
        differ++;
        mu_assert("a SIMD dE00 is more than its last bit off the scalar one",
                  fabsf(de00 - s.row_de00[i]) <= fabsf(nextafterf(de00, 2 * de00) - de00));
    }
    mu_assert("more than a few SIMD dE00 values differ from the scalar ones", differ <= 4);
#if ARCH_X86
    float *avx2 = malloc(N * sizeof(*avx2));
    mu_assert("no memory", avx2);
    ciede2000_avx2((const float *const *)s.row_lab, N, powf(25., 7), avx2);
    mu_assert("the dE00 is not ciede2000_avx2's", !memcmp(avx2, s.row_de00, N * sizeof(*avx2)));
    free(avx2);
#endif
    close(&fex);
    return NULL;
}

/* libvmaf-fast: the SIMD Lab colours are get_lab_color's, or marked as in
 * doubt with a NaN, which is rare (check_ciede_colors.c compares all colours of
 * a bit depth). Every number of colours at a time; the first five bring the
 * ends of each channel's range. */
static char *check_lab_colors()
{
    static const unsigned depths[] = { 8, 10, 12, 16 };
    CiedeState s = { 0 };
    VmafFeatureExtractor fex = { .priv = &s };
    vmaf_init_cpu();
    mu_assert("init failed", !init(&fex, VMAF_PIX_FMT_YUV444P, 10, 16, 1));
    unsigned seed = 3, in_doubt = 0;
    for (unsigned d = 0; d < 4; d++) {
        const unsigned bpc = depths[d], peak = (1u << bpc) - 1;
        for (unsigned round = 0; round < 40 * LAB_BATCH; round++) {
            uint16_t yuv[3][LAB_BATCH] = { { 0 } };
            float lab[3][LAB_BATCH];
            const unsigned n = round % LAB_BATCH + 1;
            for (unsigned p = 0; p < 3; p++)
                for (unsigned k = 0; k < n; k++)
                    yuv[p][k] = k < 5 ? (k >> p & 1 ? peak : 0) : (next_random(&seed) >> 4) & peak;
            s.lab_colors((const uint16_t *const[3]) { yuv[0], yuv[1], yuv[2] }, n, bpc,
                         (float *const[3]) { lab[0], lab[1], lab[2] });
            for (unsigned k = 0; k < n; k++) {
                if (isnan(lab[0][k])) {
                    in_doubt++;
                    continue;
                }
                const LABColor color = get_lab_color(yuv[0][k], yuv[1][k], yuv[2][k], bpc);
                mu_assert("a SIMD Lab colour differs from get_lab_color's",
                          lab[0][k] == color.l && lab[1][k] == color.a && lab[2][k] == color.b);
            }
        }
    }
    mu_assert("more than a few colours are in doubt", in_doubt < 100);
    close(&fex);
    return NULL;
}

/* libvmaf-fast: a row's colours are get_lab_color's, with SIMD and in plain C
 * (through the cache, which AVX2 does without): 1000 at a time, by turns of a few
 * colours (found, or several times in a batch), of random ones (100,000, which
 * take each other's places) and of samples above 10 bits' maximum. The first are
 * all (0, 0, 0), whose place and tag are 0, as an empty entry's. */
static char *check_lab_colors_of_row()
{
    enum { N = 1000 };
    CiedeState s = { 0 };
    VmafFeatureExtractor fex = { .priv = &s };
    vmaf_init_cpu();
    mu_assert("init failed", !init(&fex, VMAF_PIX_FMT_YUV444P, 10, N, 1));
    unsigned seed = 5;
    for (unsigned round = 0; round < 200; round++) {
        const unsigned range = round % 2 ? 1024 : round % 4 ? 65536 : 6;
        for (unsigned p = 0; p < 3; p++)
            for (unsigned k = 0; k < N; k++)
                s.row_yuv[p][k] = round ? (next_random(&seed) >> 4) % range : 0;
        if (range == 65536) { /* lab_colors_neon's b of this one would differ */
            s.row_yuv[0][0] = 48979;
            s.row_yuv[1][0] = 58754;
            s.row_yuv[2][0] = 53985;
        }
        lab_colors_of_row(&s, s.row_yuv, N, 10, s.row_lab);
        for (unsigned k = 0; k < N; k++) {
            const LABColor color = get_lab_color(s.row_yuv[0][k], s.row_yuv[1][k], s.row_yuv[2][k], 10);
            mu_assert("a colour of the row is wrong", s.row_lab[0][k] == color.l && s.row_lab[1][k] == color.a &&
                                                          s.row_lab[2][k] == color.b);
        }
    }
    close(&fex);
    return NULL;
}

/* libvmaf-fast: a picture of odd size (29x5: SIMD eights and fours, their scalar
 * remainder) scores the mean of the scalar dE00 of every pixel; with 4:2:0
 * (chroma 14x2) the last row and column read the last chroma row and column.
 * Some pixels are the same in both pictures, the last row's all. With 10 bits one
 * sample is above the depth's maximum: it counts as it is. */
static char *check_odd_size(enum VmafPixelFormat pix_fmt, unsigned bpc)
{
    enum { W = 29, H = 5 };
    const unsigned shift = pix_fmt == VMAF_PIX_FMT_YUV420P, peak = (1u << bpc) - 1;
    VmafPicture pic[2];
    unsigned seed = 7;
    for (unsigned k = 0; k < 2; k++) {
        mu_assert("alloc failed", !vmaf_picture_alloc(&pic[k], pix_fmt, bpc, W, H));
        for (unsigned p = 0; p < 3; p++) {
            for (unsigned i = 0; i < pic[k].h[p]; i++) {
                for (unsigned j = 0; j < pic[k].w[p]; j++) {
                    const int same = k && (i + 1 == pic[k].h[p] || (p ? j % 2 : j % 3) == 0);
                    unsigned x = same ? sample(&pic[0], p, i, j) : next_random(&seed) & peak;
                    if (bpc == 10 && k && p == 1 && i == 0 && j == 1) x = 65535;
                    uint8_t *row = (uint8_t *)pic[k].data[p] + i * pic[k].stride[p];
                    if (bpc == 8) row[j] = x;
                    else ((uint16_t *)row)[j] = x;
                }
            }
        }
    }
    double sum = 0.;
    for (unsigned i = 0; i < H; i++) {
        for (unsigned j = 0; j < W; j++) {
            const unsigned ci = min_unsigned(i >> shift, pic[0].h[1] - 1);
            const unsigned cj = min_unsigned(j >> shift, pic[0].w[1] - 1);
            const LABColor lab_1 = get_lab_color(sample(&pic[0], 0, i, j), sample(&pic[0], 1, ci, cj),
                                                 sample(&pic[0], 2, ci, cj), bpc);
            const LABColor lab_2 = get_lab_color(sample(&pic[1], 0, i, j), sample(&pic[1], 1, ci, cj),
                                                 sample(&pic[1], 2, ci, cj), bpc);
            sum += ciede2000(lab_1, lab_2, default_ksub);
        }
    }
    const double expected = 45. - 20. * log10(sum / (W * H));

    CiedeState s = { 0 };
    VmafFeatureExtractor fex = { .priv = &s };
    VmafFeatureCollector *fc;
    mu_assert("collector failed", !vmaf_feature_collector_init(&fc));
    mu_assert("init failed", !init(&fex, pix_fmt, bpc, W, H));
    mu_assert("extract failed", !extract(&fex, &pic[0], NULL, &pic[1], NULL, 0, fc));
    double score;
    mu_assert("no score", !vmaf_feature_collector_get_score(fc, "ciede2000", &score, 0));
    mu_assert("wrong score", fabs(score - expected) < 1e-9);
    close(&fex);
    vmaf_feature_collector_destroy(fc);
    vmaf_picture_unref(&pic[0]);
    vmaf_picture_unref(&pic[1]);
    return NULL;
}

static char *check_odd_sizes()
{
    for (unsigned bpc = 8; bpc <= 10; bpc += 2) {
        char *error = check_odd_size(VMAF_PIX_FMT_YUV420P, bpc);
        if (!error) error = check_odd_size(VMAF_PIX_FMT_YUV444P, bpc);
        if (error) return error;
    }
    return NULL;
}

/* With the CPU's best SIMD, on x86 without AVX-512 too, and in plain C */
static char *with_each_simd(char *(*check)())
{
#if ARCH_X86
    const unsigned masks[] = { ~0u, ~(VMAF_X86_CPU_FLAG_AVX512 | VMAF_X86_CPU_FLAG_AVX512ICL), 0 };
#else
    const unsigned masks[] = { ~0u, 0 };
#endif
    char *error = NULL;
    for (unsigned m = 0; !error && m < sizeof(masks) / sizeof(masks[0]); m++) {
        vmaf_set_cpu_flags_mask(masks[m]);
        error = check();
    }
    vmaf_set_cpu_flags_mask(~0u);
    return error;
}

static char *test_simd_matches_scalar() { return with_each_simd(check_simd_matches_scalar); }
static char *test_lab_colors() { return with_each_simd(check_lab_colors); }
static char *test_lab_colors_of_row() { return with_each_simd(check_lab_colors_of_row); }
static char *test_extract_odd_size() { return with_each_simd(check_odd_sizes); }

char *run_tests()
{
    mu_run_test(test_ciede);
    mu_run_test(test_ciede2);
    mu_run_test(test_ciede3);
    mu_run_test(test_ciede4);
    mu_run_test(test_simd_matches_scalar);
    mu_run_test(test_lab_colors);
    mu_run_test(test_lab_colors_of_row);
    mu_run_test(test_extract_odd_size);
    return NULL;
}
