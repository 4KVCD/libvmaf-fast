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

static int denominators_match(int w, int h, int extremes)
{
    const int stride = w + 3;
    const size_t samples = (size_t) stride * (h - 1) + w;
    int16_t *bands[3];
    for (int b = 0; b < 3; ++b) {
        bands[b] = malloc(samples * sizeof **bands);
        for (size_t k = 0; k < samples; ++k)
            bands[b][k] = (int16_t) ((int) sample(65535, extremes) - 32768);
    }
    const adm_dwt_band_t src = { .band_h = bands[0], .band_v = bands[1], .band_d = bands[2] };
    const float c = adm_csf_den_scale(&src, w, h, stride, 3.0, 1080, 0, 1.0, 1.0, 0.03125);
    const float neon = adm_csf_den_scale_neon(&src, w, h, stride, 3.0, 1080, 0, 1.0, 1.0, 0.03125);
    for (int b = 0; b < 3; ++b)
        free(bands[b]);
    return !memcmp(&c, &neon, sizeof c);
}

static char *test_csf_den_scale_matches_c()
{
    srand(2);
    for (int extremes = 0; extremes < 2; ++extremes) {
        for (int w = 16; w <= 66; ++w)
            mu_assert("the NEON denominator differs from the C one", denominators_match(w, 16 + w % 5, extremes));
        // A 4K picture's bands: large enough for each row's sum to be shifted.
        mu_assert("the NEON denominator of a large picture differs from the C one",
                  denominators_match(1920, 1080, extremes));
    }
    return NULL;
}

// The bands that the functions between the wavelet and the masking read and
// write, all of them full.
enum { SHORT_BANDS = 18, INT_BANDS = 18 };

static void all_bands(const AdmBuffer *buf, int16_t *bands[SHORT_BANDS], int32_t *i4_bands[INT_BANDS])
{
    const adm_dwt_band_t *const s[6] = { &buf->ref_dwt2, &buf->dis_dwt2, &buf->decouple_r,
                                         &buf->decouple_a, &buf->csf_a, &buf->csf_f };
    const i4_adm_dwt_band_t *const i[6] = { &buf->i4_ref_dwt2, &buf->i4_dis_dwt2, &buf->i4_decouple_r,
                                            &buf->i4_decouple_a, &buf->i4_csf_a, &buf->i4_csf_f };
    for (int k = 0; k < 6; ++k) {
        bands[3 * k] = s[k]->band_h;
        bands[3 * k + 1] = s[k]->band_v;
        bands[3 * k + 2] = s[k]->band_d;
        i4_bands[3 * k] = i[k]->band_h;
        i4_bands[3 * k + 1] = i[k]->band_v;
        i4_bands[3 * k + 2] = i[k]->band_d;
    }
}

// Signed noise of a number of bits, or the two ends of that range.
static int32_t coefficient(int bits, int extremes)
{
    const int32_t max = (int32_t) ((1u << (bits - 1)) - 1);
    // (xorshift32: rand() took most of the test's time.)
    static uint32_t noise = 1;
    noise ^= noise << 13;
    noise ^= noise >> 17;
    noise ^= noise << 5;
    if (extremes)
        return noise & 1 ? max : -max;
    return (int32_t) (noise << (32 - bits)) >> (32 - bits);
}

// Two buffers with the same noise in every band of w x h coefficients.
static int same_noise(AdmBuffer buf[2], int w, int h, int i4_bits, int extremes)
{
    if (adm_buffer_alloc(&buf[0], 2 * w, 2 * h) || adm_buffer_alloc(&buf[1], 2 * w, 2 * h))
        return 0;
    int16_t *bands[2][SHORT_BANDS];
    int32_t *i4_bands[2][INT_BANDS];
    for (int k = 0; k < 2; ++k)
        all_bands(&buf[k], bands[k], i4_bands[k]);
    const int stride = (int) (buf[0].ind_size_x >> 2);
    for (int band = 0; band < SHORT_BANDS; ++band)
        for (int k = 0; k < stride * h; ++k)
            bands[0][band][k] = bands[1][band][k] = (int16_t) coefficient(16, extremes);
    // (Those of scales 1 to 3 have rows for half the height.)
    for (int band = 0; band < INT_BANDS; ++band)
        for (int k = 0; k < stride * ((h + 1) / 2); ++k)
            i4_bands[0][band][k] = i4_bands[1][band][k] = coefficient(i4_bits, extremes);
    return 1;
}

// Compares everything, what the functions must leave alone included, and frees.
static int same_bands_then_free(AdmBuffer buf[2], int h)
{
    int16_t *bands[2][SHORT_BANDS];
    int32_t *i4_bands[2][INT_BANDS];
    for (int k = 0; k < 2; ++k)
        all_bands(&buf[k], bands[k], i4_bands[k]);
    const int stride = (int) (buf[0].ind_size_x >> 2);
    int same = 1;
    for (int band = 0; band < SHORT_BANDS; ++band)
        same &= !memcmp(bands[0][band], bands[1][band], (size_t) stride * h * sizeof(int16_t));
    for (int band = 0; band < INT_BANDS; ++band)
        same &= !memcmp(i4_bands[0][band], i4_bands[1][band], (size_t) stride * ((h + 1) / 2) * sizeof(int32_t));
    adm_buffer_free(&buf[0]);
    adm_buffer_free(&buf[1]);
    return same;
}

static char *test_csf_matches_c()
{
    for (int run = 0; run < 2 * 2 * 4 * 2; ++run) {
        const int extremes = run & 1;
        const bool aim = run & 2;
        const int mode = (run >> 2) & 3, height = run & 16 ? 2160 : 1080;
        // BARTEN's own factors are beyond 16 bits: once as they are, once small.
        const double scale = mode == ADM_CSF_MODE_BARTEN && height == 1080 ? 0.001 : 1.0;
        // The blended modes have no factor for this distance, but a negative error code.
        const double distance = aim && height == 2160 ? 6.0 : 3.0;
        for (int w = 1; w <= 50; ++w) {
            const int h = 2 + w % 9;
            AdmBuffer buf[2];
            mu_assert("no memory", same_noise(buf, w, h, 28, extremes));
            const int pitch = (int) (buf[0].ind_size_x >> 2);
            adm_csf(&buf[0], w, h, pitch, distance, height, mode, scale, scale, aim);
            adm_csf_neon(&buf[1], w, h, pitch, distance, height, mode, scale, scale, aim);
            for (int s = 1; s <= 3; ++s) {
                // Each scale from its own weights of the same coefficients.
                i4_adm_csf(&buf[0], s, w, (h + 1) / 2, pitch, 3.0, height, mode, scale, scale, aim);
                i4_adm_csf_neon(&buf[1], s, w, (h + 1) / 2, pitch, 3.0, height, mode, scale, scale, aim);
                mu_assert("the NEON weights of scales 1 to 3 differ from the C ones",
                          !memcmp(buf[0].i4_csf_a.band_h, buf[1].i4_csf_a.band_h, (size_t) pitch * ((h + 1) / 2) * 4) &&
                          !memcmp(buf[0].i4_csf_f.band_d, buf[1].i4_csf_f.band_d, (size_t) pitch * ((h + 1) / 2) * 4));
            }
            mu_assert("the NEON weights differ from the C ones", same_bands_then_free(buf, h));
        }
    }
    return NULL;
}

static char *test_decouple_s123_matches_c()
{
    div_lookup_generator();
    static const double gains[] = { 1.0, 1.2, 2.0, 7.0, 100.0 };
    for (unsigned run = 0; run < 5 * 29; ++run)
        for (int w = 1; w <= 40; ++w) {
            const int h = 2 + w % 9, bits = 3 + run / 5;
            AdmBuffer buf[2];
            mu_assert("no memory", same_noise(buf, w, h, bits, 0));
            const int pitch = (int) (buf[0].ind_size_x >> 2);
            // Distorted as the reference times one factor, near which the angle
            // is small, and a little noise.
            for (int k = 0; k < 2; ++k) {
                int16_t *bands[SHORT_BANDS];
                int32_t *i4_bands[INT_BANDS];
                all_bands(&buf[k], bands, i4_bands);
                for (int band = 0; band < 3; ++band)
                    for (int j = 0; j < pitch * ((h + 1) / 2); ++j) {
                        const int32_t ref = i4_bands[band][j] >> (j % 8);
                        i4_bands[band][j] = ref;
                        i4_bands[3 + band][j] = ref / 4 * (j / 4 % 5) + i4_bands[3 + band][j] / 128;
                    }
            }
            adm_decouple_s123(&buf[0], w, (h + 1) / 2, pitch, gains[run % 5], div_lookup);
            adm_decouple_s123_neon(&buf[1], w, (h + 1) / 2, pitch, gains[run % 5], div_lookup);
            mu_assert("the NEON decoupling of scales 1 to 3 differs from the C one", same_bands_then_free(buf, h));
        }
    return NULL;
}

static char *test_csf_den_s123_matches_c()
{
    for (int run = 0; run < 4 * 60; ++run) {
        const int bits = 3 + run / 4 % 30, extremes = run >= 4 * 30;
        // The last size is one of a 4K picture's.
        for (int w = 2; w <= 35; ++w) {
            const int large = w == 35 && run % 20 == 0, width = large ? 960 : w, height = large ? 540 : 4 + w % 9;
            AdmBuffer buf[2];
            mu_assert("no memory", same_noise(buf, width, height, bits > 31 ? 31 : bits, extremes));
            const int pitch = (int) (buf[0].ind_size_x >> 2), rows = (height + 1) / 2;
            int same = 1;
            for (int scale = 1; scale <= 3; ++scale) {
                const double weight = (run & 3) == ADM_CSF_MODE_BARTEN ? 0.001 : 1.0;
                const float c = adm_csf_den_s123(&buf[0].i4_ref_dwt2, scale, width, rows, pitch, 3.0, 1080, run & 3, weight, weight, 0.03125);
                const float neon = adm_csf_den_s123_neon(&buf[0].i4_ref_dwt2, scale, width, rows, pitch, 3.0, 1080, run & 3, weight, weight, 0.03125);
                same &= !memcmp(&c, &neon, sizeof c);
            }
            mu_assert("the NEON denominator of scales 1 to 3 differs from the C one", same_bands_then_free(buf, height) && same);
        }
    }
    return NULL;
}

char *run_tests()
{
    mu_run_test(test_wavelet_matches_c);
    mu_run_test(test_csf_den_scale_matches_c);
    mu_run_test(test_csf_matches_c);
    mu_run_test(test_decouple_s123_matches_c);
    mu_run_test(test_csf_den_s123_matches_c);
    return NULL;
}
