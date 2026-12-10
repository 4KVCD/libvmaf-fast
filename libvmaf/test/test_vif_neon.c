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
#include <stdio.h>

#include "test.h"
#include "libvmaf/libvmaf.h"

// VIF with NEON is the plain C code's at narrow widths: the last scale of a
// picture 8 to 15 wide is a single column, where the C code reads what another
// scale left in its buffer.

static int fill(VmafPicture *pic, unsigned size, unsigned bpc, unsigned seed)
{
    if (vmaf_picture_alloc(pic, VMAF_PIX_FMT_YUV400P, bpc, size, size)) return -1;
    uint8_t *row = pic->data[0];
    uint32_t state = seed;
    for (unsigned i = 0; i < size; i++, row += pic->stride[0]) {
        for (unsigned j = 0; j < size; j++) {
            state = state * 1664525u + 1013904223u;
            const unsigned sample = 64 + ((i * 5 + j * 3) & 63) + (state >> 26);
            if (bpc == 8) row[j] = (uint8_t)sample;
            else ((uint16_t *)row)[j] = (uint16_t)(sample << (bpc - 8) | state >> (40 - bpc));
        }
    }
    return 0;
}

static int vif(unsigned size, unsigned bpc, uint64_t cpumask, double score[4])
{
    VmafConfiguration cfg = { .log_level = VMAF_LOG_LEVEL_NONE, .cpumask = cpumask };
    VmafContext *vmaf;
    VmafPicture ref, dist;
    int err = vmaf_init(&vmaf, cfg);
    if (err) return err;
    err = vmaf_use_feature(vmaf, "vif", NULL);
    err |= fill(&ref, size, bpc, 1);
    err |= fill(&dist, size, bpc, 2);
    err |= vmaf_read_pictures(vmaf, &ref, &dist, 0);
    err |= vmaf_read_pictures(vmaf, NULL, NULL, 0);
    for (unsigned scale = 0; scale < 4; scale++) {
        char name[64];
        snprintf(name, sizeof(name), "VMAF_integer_feature_vif_scale%u_score", scale);
        err |= vmaf_feature_score_at_index(vmaf, name, &score[scale], 0);
    }
    vmaf_close(vmaf);
    return err;
}

static char *test_vif_narrow_widths()
{
    static const unsigned bpcs[] = { 8, 10, 12, 16 };
    for (unsigned size = 8; size <= 40; size++) {
        for (unsigned b = 0; b < 4; b++) {
            double simd[4], plain[4];
            mu_assert("VIF failed", !vif(size, bpcs[b], 0, simd));
            mu_assert("VIF without SIMD failed", !vif(size, bpcs[b], (uint64_t)-1, plain));
            for (unsigned scale = 0; scale < 4; scale++)
                mu_assert("VIF with NEON differs from plain C", simd[scale] == plain[scale]);
        }
    }
    return NULL;
}

char *run_tests()
{
    mu_run_test(test_vif_narrow_widths);
    return NULL;
}
