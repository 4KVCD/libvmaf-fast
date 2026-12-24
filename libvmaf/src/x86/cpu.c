/*
 * Copyright © 2018, VideoLAN and dav1d authors
 * Copyright © 2018, Two Orioles, LLC
 * All rights reserved.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice, this
 *    list of conditions and the following disclaimer.
 *
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 *    this list of conditions and the following disclaimer in the documentation
 *    and/or other materials provided with the distribution.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
 * ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
 * WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE LIABLE FOR
 * ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
 * (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
 * LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND
 * ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
 * (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
 * SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */

#include "config.h"

#include <stdint.h>

#include "x86/cpu.h"

typedef struct {
    uint32_t eax, ebx, ecx, edx;
} CpuidRegisters;

void vmaf_cpu_cpuid(CpuidRegisters *regs, unsigned leaf, unsigned subleaf);
uint64_t vmaf_cpu_xgetbv(unsigned xcr);

#define X(reg, mask) (((reg) & (mask)) == (mask))

/* libvmaf-fast: AMD's family 19h, Zen 3 and Zen 4, from cpuid's leaves 0 and 1 */
static int is_zen3_or_4(const CpuidRegisters *maker, const CpuidRegisters *version)
{
    const int amd = maker->ebx == 0x68747541 && maker->edx == 0x69746e65 &&
                    maker->ecx == 0x444d4163; /* "AuthenticAMD" */
    const unsigned family = (version->eax >> 8 & 0xf) + (version->eax >> 20 & 0xff);
    return amd && family == 0x19;
}

unsigned vmaf_get_cpu_flags_x86(void) {
    CpuidRegisters r = { 0 };
    vmaf_cpu_cpuid(&r, 0, 0);
    const CpuidRegisters maker = r;
    const unsigned max_leaf = r.eax;
    unsigned flags = 0;

    if (max_leaf >= 1) {
        vmaf_cpu_cpuid(&r, 1, 0);
        const int zen3 = is_zen3_or_4(&maker, &r);
        if (X(r.edx, 0x06008000)) /* CMOV/SSE/SSE2 */ {
            flags |= VMAF_X86_CPU_FLAG_SSE2;
            if (X(r.ecx, 0x00000201)) /* SSE3/SSSE3 */ {
                flags |= VMAF_X86_CPU_FLAG_SSSE3;
                if (X(r.ecx, 0x00080000)) /* SSE4.1 */
                    flags |= VMAF_X86_CPU_FLAG_SSE41;
            }
        }

        /* We only support >128-bit SIMD on x86-64. */
        if (X(r.ecx, 0x18001000)) /* OSXSAVE/AVX/FMA: the AVX2 code has FMA in it */ {
            const uint64_t xcr0 = vmaf_cpu_xgetbv(0);
            if (X(xcr0, 0x00000006)) /* XMM/YMM */ {
                if (max_leaf >= 7) {
                    vmaf_cpu_cpuid(&r, 7, 0);
                    if (X(r.ebx, 0x00000128)) /* BMI1/BMI2/AVX2 */ {
                        flags |= VMAF_X86_CPU_FLAG_AVX2;
                        if (zen3)
                            flags |= VMAF_X86_CPU_FLAG_ZEN3;
                        if (X(xcr0, 0x000000e0)) /* ZMM/OPMASK */ {
                            if (X(r.ebx, 0xd0030000))
                                flags |= VMAF_X86_CPU_FLAG_AVX512;
                            if (X(r.ebx, 0xd0230000) && X(r.ecx, 0x00005f42))
                                flags |= VMAF_X86_CPU_FLAG_AVX512ICL;
                        }
                    }
                }
            }
        }

    }

    return flags;
}
