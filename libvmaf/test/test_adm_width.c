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

#include <stdint.h>

#include "test.h"
#include "libvmaf/libvmaf.h"

// 8-bit ADM with the CPU's SIMD code is the plain C code's at every width.
// Narrow pictures: at a wide one the columns at the edge are in the border
// that ADM leaves out.

static int fill(VmafPicture *pic, unsigned w, unsigned h, unsigned seed)
{
    if (vmaf_picture_alloc(pic, VMAF_PIX_FMT_YUV400P, 8, w, h)) return -1;
    uint8_t *row = pic->data[0];
    uint32_t state = seed;
    for (unsigned i = 0; i < h; i++, row += pic->stride[0]) {
        for (unsigned j = 0; j < w; j++) {
            state = state * 1664525u + 1013904223u;
            row[j] = (uint8_t)(64 + ((i * 5 + j * 3) & 63) + (state >> 26));
        }
    }
    return 0;
}

static int adm2(unsigned w, unsigned h, uint64_t cpumask, double *score)
{
    VmafConfiguration cfg = { .log_level = VMAF_LOG_LEVEL_NONE, .cpumask = cpumask };
    VmafContext *vmaf;
    VmafPicture ref, dist;
    int err = vmaf_init(&vmaf, cfg);
    if (err) return err;
    err = vmaf_use_feature(vmaf, "adm", NULL);
    err |= fill(&ref, w, h, 1);
    err |= fill(&dist, w, h, 2);
    err |= vmaf_read_pictures(vmaf, &ref, &dist, 0);
    err |= vmaf_read_pictures(vmaf, NULL, NULL, 0);
    err |= vmaf_feature_score_at_index(vmaf, "VMAF_integer_feature_adm2_score", score, 0);
    vmaf_close(vmaf);
    return err;
}

static char *test_adm_simd_widths()
{
    // Multiples of 8 and of 16, and neither.
    static const unsigned widths[] = { 344, 352, 354, 360, 376, 384, 392, 424 };
    for (unsigned i = 0; i < sizeof(widths) / sizeof(widths[0]); i++) {
        double simd, plain;
        mu_assert("ADM failed", !adm2(widths[i], 240, 0, &simd));
        mu_assert("ADM without SIMD failed", !adm2(widths[i], 240, (uint64_t)-1, &plain));
        mu_assert("ADM with SIMD differs from plain C", simd == plain);
    }
    return NULL;
}

char *run_tests()
{
    mu_run_test(test_adm_simd_widths);
    return NULL;
}
