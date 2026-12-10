#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "test.h"
#include "feature/arm64/adm_neon.h"
#include "feature/integer_adm.h"

// Noise, or its two ends only.
static unsigned sample(unsigned max, int extremes)
{
    if (extremes)
        return rand() & 1 ? max : 0;
    return (unsigned) rand() % (max + 1);
}

// What the pictures of the wavelets hold: noise, its ends, or (the last four)
// the largest sums of the low- or high-pass filter down and then across, with
// the ends where the taps of an output four samples apart are positive.
enum { NOISE, ENDS, LARGEST, CONTENTS = LARGEST + 4 };

static unsigned wavelet_sample(unsigned max, int content, int x, int y)
{
    if (content < LARGEST)
        return sample(max, content == ENDS);
    const int16_t *const down = (content - LARGEST) & 1 ? dwt2_db2_coeffs_hi : dwt2_db2_coeffs_lo;
    const int16_t *const across = (content - LARGEST) & 2 ? dwt2_db2_coeffs_hi : dwt2_db2_coeffs_lo;
    return (down[(y + 1) % 4] > 0) == (across[(x + 1) % 4] > 0) ? max : 0;
}

// Whole rows, their padding included.
static int same_band(const int16_t *a, const int16_t *b, int h, int stride)
{
    return !memcmp(a, b, (size_t) stride * ((h + 1) / 2) * sizeof *a);
}

static int same_bands(const AdmBuffer *a, const AdmBuffer *b, int h, int stride)
{
    return same_band(a->ref_dwt2.band_a, b->ref_dwt2.band_a, h, stride) &&
        same_band(a->ref_dwt2.band_v, b->ref_dwt2.band_v, h, stride) &&
        same_band(a->ref_dwt2.band_h, b->ref_dwt2.band_h, h, stride) &&
        same_band(a->ref_dwt2.band_d, b->ref_dwt2.band_d, h, stride);
}

// A buffer whose reference bands hold a pattern, which the bytes a wavelet
// must not touch keep.
static int wavelet_buffer(AdmBuffer *buf, int w, int h)
{
    if (adm_buffer_alloc(buf, w, h))
        return 0;
    dwt2_src_indices_filt(buf->ind_y, buf->ind_x, w, h);
    memset(buf->ref_dwt2.band_a, 0x5a, 4 * (buf->ind_size_x / 2) * ((h + 1) / 2));
    return 1;
}

static int wavelets_match(int w, int h, int bits, int content)
{
    enum { C, NEON, C_LOW, NEON_LOW, BUFFERS };
    AdmBuffer buf[BUFFERS];
    for (int k = 0; k < BUFFERS; ++k)
        if (!wavelet_buffer(&buf[k], w, h))
            return 0;
    const int stride = (int) (buf[0].ind_size_x >> 2), src_stride = w + 3;
    // As large as the picture exactly, so a sanitizer sees a read past its end.
    const size_t samples = (size_t) src_stride * (h - 1) + w;
    uint16_t *src16 = malloc(samples * sizeof *src16);
    uint8_t *src8 = malloc(samples);
    for (size_t k = 0; k < samples; ++k) {
        src16[k] = (uint16_t) wavelet_sample((1u << bits) - 1, content, (int) (k % src_stride), (int) (k / src_stride));
        src8[k] = (uint8_t) src16[k];
    }
    if (bits == 8) {
        adm_dwt2_8(src8, &buf[C].ref_dwt2, &buf[C], w, h, src_stride, stride);
        adm_dwt2_8_neon(src8, &buf[NEON].ref_dwt2, &buf[NEON], w, h, src_stride, stride);
        adm_dwt2_8_lo(src8, &buf[C_LOW].ref_dwt2, &buf[C_LOW], w, h, src_stride, stride);
        adm_dwt2_8_lo_neon(src8, &buf[NEON_LOW].ref_dwt2, &buf[NEON_LOW], w, h, src_stride, stride);
    } else {
        adm_dwt2_16(src16, &buf[C].ref_dwt2, &buf[C], w, h, src_stride, stride, bits);
        adm_dwt2_16_neon(src16, &buf[NEON].ref_dwt2, &buf[NEON], w, h, src_stride, stride, bits);
        adm_dwt2_16_lo(src16, &buf[C_LOW].ref_dwt2, &buf[C_LOW], w, h, src_stride, stride, bits);
        adm_dwt2_16_lo_neon(src16, &buf[NEON_LOW].ref_dwt2, &buf[NEON_LOW], w, h, src_stride, stride, bits);
    }
    const int same = same_bands(&buf[C], &buf[NEON], h, stride) &&
        same_bands(&buf[C_LOW], &buf[NEON_LOW], h, stride);
    free(src16);
    free(src8);
    for (int k = 0; k < BUFFERS; ++k)
        adm_buffer_free(&buf[k]);
    return same;
}

static char *test_wavelet_matches_c()
{
    static const int depths[] = { 8, 9, 10, 12, 14, 16 };
    srand(1);
    // (Below 5 columns or rows the C code's indices leave the picture.)
    for (int w = 5; w <= 66; ++w)
        for (unsigned d = 0; d < sizeof depths / sizeof *depths; ++d)
            for (int content = 0; content < CONTENTS; ++content) {
                mu_assert("the NEON wavelet differs from the C one",
                          wavelets_match(w, 5 + w % 12, depths[d], content));
            }
    return NULL;
}

char *run_tests()
{
    mu_run_test(test_wavelet_matches_c);
    return NULL;
}
