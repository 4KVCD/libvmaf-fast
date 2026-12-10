/**
 *
 *  Copyright 2016-2020 Netflix, Inc.
 *  SPDX-License-Identifier: BSD-2-Clause-Patent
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

/*
 * check_ciede_colors BPC [STEP]
 *
 * Compares CIEDE2000's SIMD Lab colours with get_lab_color() for every colour of
 * a bit depth (with STEP: every y, and every STEPth u and v), on all CPU threads.
 * To be run by hand on a system with another C library (its pow decides what
 * get_lab_color() gives) and after a change of the SIMD code: 10 bits take
 * seconds, 12 bits minutes to an hour. Exits with 1 if a colour differs.
 */

#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>

#include "feature/ciede.c"

enum { THREADS = 16 };

static unsigned bpc, step = 1;
static atomic_uint next_v;
static CiedeState s;
static struct { unsigned long long colors, differ, in_doubt; } count[THREADS];

static void *check(void *arg)
{
    const unsigned t = (unsigned)(uintptr_t)arg, size = 1u << bpc;
    for (unsigned v; (v = atomic_fetch_add(&next_v, step)) < size;) {
        for (unsigned u = 0; u < size; u += step) {
            for (unsigned y = 0; y < size; y += LAB_BATCH) {
                uint16_t yuv[3][LAB_BATCH];
                float lab[3][LAB_BATCH];
                for (unsigned k = 0; k < LAB_BATCH; k++) {
                    yuv[0][k] = (uint16_t)(y + k);
                    yuv[1][k] = (uint16_t)u;
                    yuv[2][k] = (uint16_t)v;
                }
                s.lab_colors((const uint16_t *const[3]) { yuv[0], yuv[1], yuv[2] }, LAB_BATCH, bpc,
                             (float *const[3]) { lab[0], lab[1], lab[2] });
                count[t].colors += LAB_BATCH;
                for (unsigned k = 0; k < LAB_BATCH; k++) {
                    if (isnan(lab[0][k])) {
                        count[t].in_doubt++;
                        continue;
                    }
                    const LABColor color = get_lab_color(yuv[0][k], u, v, bpc);
                    if (lab[0][k] != color.l || lab[1][k] != color.a || lab[2][k] != color.b)
                        count[t].differ++;
                }
            }
        }
    }
    return NULL;
}

int main(int argc, char **argv)
{
    bpc = argc > 1 ? (unsigned)atoi(argv[1]) : 0;
    if (argc > 2) step = (unsigned)atoi(argv[2]);
    if ((bpc != 8 && bpc != 10 && bpc != 12 && bpc != 16) || !step) {
        fprintf(stderr, "usage: check_ciede_colors 8|10|12|16 [STEP]\n");
        return 2;
    }
    VmafFeatureExtractor fex = { .priv = &s };
    vmaf_init_cpu();
    if (init(&fex, VMAF_PIX_FMT_YUV444P, bpc, 16, 1)) return 2;
    if (s.lab_colors == lab_colors_c) {
        printf("no SIMD version for this CPU\n");
        close(&fex);
        return 0;
    }
    pthread_t thread[THREADS];
    for (unsigned t = 0; t < THREADS; t++)
        if (pthread_create(&thread[t], NULL, check, (void *)(uintptr_t)t)) return 2;
    for (unsigned t = 0; t < THREADS; t++)
        pthread_join(thread[t], NULL);
    for (unsigned t = 1; t < THREADS; t++) {
        count[0].colors += count[t].colors;
        count[0].differ += count[t].differ;
        count[0].in_doubt += count[t].in_doubt;
    }
    printf("%u bit: %llu colours, %llu differ, %llu in doubt (left to get_lab_color)\n", bpc, count[0].colors,
           count[0].differ, count[0].in_doubt);
    close(&fex);
    return count[0].differ != 0;
}
