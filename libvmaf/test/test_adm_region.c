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

#include <stdint.h>
#include <string.h>

#include "test.h"
#include "cpu.h"
#include "feature/integer_adm.c"

/* Noise, the same with any libc */
static unsigned noise(void)
{
    static uint32_t x = 2463534242u;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    return x;
}

static void fill(VmafPicture *ref, VmafPicture *dis)
{
    const unsigned top = (1 << ref->bpc) - 1;
    for (unsigned i = 0; i < ref->h[0]; i++) {
        uint8_t *r = (uint8_t *) ref->data[0] + i * ref->stride[0];
        uint8_t *d = (uint8_t *) dis->data[0] + i * dis->stride[0];
        for (unsigned j = 0; j < ref->w[0]; j++) {
            const unsigned x = noise() & top, y = (x + noise() % 64) & top;
            if (ref->bpc == 8) {
                r[j] = x;
                d[j] = y;
            } else {
                ((uint16_t *) r)[j] = x;
                ((uint16_t *) d)[j] = y;
            }
        }
    }
}

/* The scores of one frame, with bands that start out full of nonsense */
static int scores(const AdmRegion region[4], bool skip_scale0,
                  VmafPicture *ref, VmafPicture *dis, AdmScore out[2])
{
    VmafFeatureExtractor fex = vmaf_fex_integer_adm;
    AdmState s = {
        .adm_csf_diag_scale = DEFAULT_ADM_CSF_DIAG_SCALE,
        .adm_csf_scale = DEFAULT_ADM_CSF_SCALE,
        .adm_enhn_gain_limit = 1.2,
        .adm_norm_view_dist = DEFAULT_ADM_NORM_VIEW_DIST,
        .adm_ref_display_height = DEFAULT_ADM_REF_DISPLAY_HEIGHT,
        .adm_noise_weight = DEFAULT_ADM_NOISE_WEIGHT,
        .adm_skip_scale0 = skip_scale0,
    };
    fex.priv = &s;
    if (init(&fex, ref->pix_fmt, ref->bpc, ref->w[0], ref->h[0])) return -1;
    if (region) memcpy(s.region, region, sizeof(s.region));

    /* the nonsense: all bands but the last one, which lies at the end */
    char *const bands = s.buf.data_buf;
    memset(bands, 0x7f, (char *) s.buf.i4_csf_f.band_d - bands);

    memset(out, 0, 2 * sizeof(*out));
    integer_compute_adm(&s, ref, dis, &s.buf, out);
    close(&fex);
    return 0;
}

static char *compare(unsigned w, unsigned h, unsigned bpc, bool skip_scale0)
{
    VmafPicture ref, dis;
    int err = vmaf_picture_alloc(&ref, VMAF_PIX_FMT_YUV400P, bpc, w, h);
    err |= vmaf_picture_alloc(&dis, VMAF_PIX_FMT_YUV400P, bpc, w, h);
    mu_assert("no pictures", !err);
    fill(&ref, &dis);

    /* every scale's whole input */
    AdmRegion whole[4];
    for (unsigned scale = 0, sw = w, sh = h; scale < 4; scale++) {
        whole[scale] = (AdmRegion) { 0, 0, sw, sh };
        sw = (sw + 1) / 2;
        sh = (sh + 1) / 2;
    }

    AdmScore expected[2], got[2];
    err = scores(whole, skip_scale0, &ref, &dis, expected);
    err |= scores(NULL, skip_scale0, &ref, &dis, got);
    vmaf_picture_unref(&ref);
    vmaf_picture_unref(&dis);
    mu_assert("no scores", !err);
    mu_assert("ADM of the scored region differs from the whole picture's",
              !memcmp(expected, got, sizeof(expected)));
    return NULL;
}

/*
 * At 1401 both ends are left out, of columns and of rows; below 545 nothing is.
 */
static char *test_adm_region_wide(void)
{
    AdmRegion region[4];
    adm_regions_init(region, 1401, 37);
    mu_assert("nothing is left out at the sides",
              region[0].x > 0 && region[0].x + region[0].w < 1401);
    mu_assert("rows are left out", region[0].y == 0 && region[0].h == 37);

    char *msg = compare(1401, 37, 8, false);
    return msg ? msg : compare(1401, 37, 10, true);
}

static char *test_adm_region_tall(void)
{
    AdmRegion region[4];
    adm_regions_init(region, 37, 1401);
    mu_assert("nothing is left out at the top and the bottom",
              region[0].y > 0 && region[0].y + region[0].h < 1401);
    mu_assert("columns are left out", region[0].x == 0 && region[0].w == 37);

    char *msg = compare(37, 1401, 8, true);
    return msg ? msg : compare(37, 1401, 10, false);
}

static char *test_adm_region_both(void)
{
    return compare(1400, 1030, 10, false);
}

/*
 * A transform reads the samples 2 * i - 1 to 2 * i + 2 for coefficient i, at the
 * start mirrored at the first sample (-1 is 1), at the end behind the last one
 * (size is size - 1). 3 samples are the least: the last scale's of 17 pixels.
 */
static char *test_indices_of_small_inputs(void)
{
    for (int size = 3; size <= 40; size++) {
        int rows[4][20], columns[4][20];
        int *ind_y[4] = { rows[0], rows[1], rows[2], rows[3] };
        int *ind_x[4] = { columns[0], columns[1], columns[2], columns[3] };
        dwt2_src_indices_filt(ind_y, ind_x, size, size);

        for (int i = 0; i < (size + 1) / 2; i++) {
            for (int tap = 0; tap < 4; tap++) {
                int sample = 2 * i - 1 + tap;
                if (sample < 0) sample = -sample;
                if (sample >= size) sample = 2 * size - sample - 1;
                mu_assert("wrong row", rows[tap][i] == sample);
                mu_assert("wrong column", columns[tap][i] == sample);
            }
        }
    }
    return NULL;
}

/* With less than 17 rows or columns the last scale has one: no score */
static char *test_too_small_pictures(void)
{
    static const struct { unsigned w, h; int err; } cases[] = {
        { 17, 17, 0 }, { 16, 64, -EINVAL }, { 64, 16, -EINVAL }, { 1, 1, -EINVAL },
    };
    for (unsigned i = 0; i < sizeof(cases) / sizeof(*cases); i++) {
        VmafFeatureExtractor fex = vmaf_fex_integer_adm;
        AdmState s = { 0 };
        fex.priv = &s;
        const int err = init(&fex, VMAF_PIX_FMT_YUV400P, 8, cases[i].w, cases[i].h);
        mu_assert("a picture of this size is taken, or refused", err == cases[i].err);
        if (!err) close(&fex);
    }
    return NULL;
}

char *run_tests(void)
{
    vmaf_init_cpu();
    mu_run_test(test_adm_region_wide);
    mu_run_test(test_adm_region_tall);
    mu_run_test(test_adm_region_both);
    mu_run_test(test_indices_of_small_inputs);
    mu_run_test(test_too_small_pictures);
    return NULL;
}
