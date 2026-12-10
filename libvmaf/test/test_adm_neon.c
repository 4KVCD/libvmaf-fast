#include <math.h>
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

// The same buffer with every band starting some columns later, as a caller that
// takes a picture region by region has them.
static AdmBuffer from_column(const AdmBuffer *buf, int start)
{
    AdmBuffer part = *buf;
    adm_dwt_band_t *const s[6] = { &part.ref_dwt2, &part.dis_dwt2, &part.decouple_r,
                                   &part.decouple_a, &part.csf_a, &part.csf_f };
    i4_adm_dwt_band_t *const i[6] = { &part.i4_ref_dwt2, &part.i4_dis_dwt2, &part.i4_decouple_r,
                                      &part.i4_decouple_a, &part.i4_csf_a, &part.i4_csf_f };
    for (int k = 0; k < 6; ++k) {
        // (Only the wavelets have a band_a.)
        if (k < 2) {
            s[k]->band_a += start;
            i[k]->band_a += start;
        }
        s[k]->band_h += start;
        s[k]->band_v += start;
        s[k]->band_d += start;
        i[k]->band_h += start;
        i[k]->band_v += start;
        i[k]->band_d += start;
    }
    return part;
}

// A buffer whose reference bands hold a pattern, which the bytes a wavelet
// must not touch keep.
static int wavelet_buffer(AdmBuffer *buf, int w, int h, int start)
{
    if (adm_buffer_alloc(buf, w + 2 * start, h))
        return 0;
    dwt2_src_indices_filt(buf->ind_y, buf->ind_x, w, h);
    memset(buf->ref_dwt2.band_a, 0x5a, 4 * (buf->ind_size_x / 2) * ((h + 1) / 2));
    return 1;
}

static int wavelets_match(int w, int h, int bits, int content, int start)
{
    enum { C, NEON, C_LOW, NEON_LOW, BUFFERS };
    AdmBuffer buf[BUFFERS], part[BUFFERS];
    for (int k = 0; k < BUFFERS; ++k) {
        if (!wavelet_buffer(&buf[k], w, h, start))
            return 0;
        part[k] = from_column(&buf[k], start);
    }
    const int stride = (int) (buf[0].ind_size_x >> 2), src_stride = w + 3;
    // As large as the picture exactly, so a sanitizer sees a read past its end.
    const size_t samples = (size_t) src_stride * (h - 1) + w + start;
    uint16_t *src16 = malloc(samples * sizeof *src16);
    uint8_t *src8 = malloc(samples);
    for (size_t k = 0; k < samples; ++k) {
        src16[k] = (uint16_t) wavelet_sample((1u << bits) - 1, content, (int) (k % src_stride), (int) (k / src_stride));
        src8[k] = (uint8_t) src16[k];
    }
    if (bits == 8) {
        adm_dwt2_8(src8 + start, &part[C].ref_dwt2, &part[C], w, h, src_stride, stride);
        adm_dwt2_8_neon(src8 + start, &part[NEON].ref_dwt2, &part[NEON], w, h, src_stride, stride);
        adm_dwt2_8_lo(src8 + start, &part[C_LOW].ref_dwt2, &part[C_LOW], w, h, src_stride, stride);
        adm_dwt2_8_lo_neon(src8 + start, &part[NEON_LOW].ref_dwt2, &part[NEON_LOW], w, h, src_stride, stride);
    } else {
        adm_dwt2_16(src16 + start, &part[C].ref_dwt2, &part[C], w, h, src_stride, stride, bits);
        adm_dwt2_16_neon(src16 + start, &part[NEON].ref_dwt2, &part[NEON], w, h, src_stride, stride, bits);
        adm_dwt2_16_lo(src16 + start, &part[C_LOW].ref_dwt2, &part[C_LOW], w, h, src_stride, stride, bits);
        adm_dwt2_16_lo_neon(src16 + start, &part[NEON_LOW].ref_dwt2, &part[NEON_LOW], w, h, src_stride, stride, bits);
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
                          wavelets_match(w, 5 + w % 12, depths[d], content, w * 3 % 11));
            }
    // Wide pictures, most of them no whole number of vectors.
    for (int w = 545; w <= 580; ++w)
        for (int content = 0; content < CONTENTS; ++content)
            mu_assert("the NEON wavelet of a wide picture differs from the C one",
                      wavelets_match(w, 5 + w % 4, 8, content, w % 9) &&
                      wavelets_match(2 * w + 1, 5 + w % 4, 8, content, 0) &&
                      wavelets_match(w, 5 + w % 4, 10, content, w % 9));
    return NULL;
}

static int denominators_match(int w, int h, int extremes, int start)
{
    const int stride = w + 3;
    const size_t samples = (size_t) stride * (h - 1) + w + start;
    int16_t *bands[3];
    for (int b = 0; b < 3; ++b) {
        bands[b] = malloc(samples * sizeof **bands);
        for (size_t k = 0; k < samples; ++k)
            bands[b][k] = (int16_t) ((int) sample(65535, extremes) - 32768);
    }
    const adm_dwt_band_t src = { .band_h = bands[0] + start, .band_v = bands[1] + start, .band_d = bands[2] + start };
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
        for (int w = 1; w <= 66; ++w)
            mu_assert("the NEON denominator differs from the C one", denominators_match(w, 1 + w % 21, extremes, w % 9));
        // A 4K picture's bands: large enough for each row's sum to be shifted.
        mu_assert("the NEON denominator of a large picture differs from the C one",
                  denominators_match(1920, 1080, extremes, 0));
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

// Two buffers with the same noise in every band of at least w x h coefficients,
// with room for a start of up to MARGIN columns.
enum { MARGIN = 9 };

static int same_noise(AdmBuffer buf[2], int w, int h, int i4_bits, int extremes)
{
    if (adm_buffer_alloc(&buf[0], 2 * (w + MARGIN), 2 * h) || adm_buffer_alloc(&buf[1], 2 * (w + MARGIN), 2 * h))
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
            const int start = (run + 5 * w) % (MARGIN + 1);
            AdmBuffer part[2] = { from_column(&buf[0], start), from_column(&buf[1], start) };
            const int pitch = (int) (buf[0].ind_size_x >> 2);
            adm_csf(&part[0], w, h, pitch, distance, height, mode, scale, scale, aim);
            adm_csf_neon(&part[1], w, h, pitch, distance, height, mode, scale, scale, aim);
            for (int s = 1; s <= 3; ++s) {
                // Each scale from its own weights of the same coefficients.
                i4_adm_csf(&part[0], s, w, (h + 1) / 2, pitch, 3.0, height, mode, scale, scale, aim);
                i4_adm_csf_neon(&part[1], s, w, (h + 1) / 2, pitch, 3.0, height, mode, scale, scale, aim);
                mu_assert("the NEON weights of scales 1 to 3 differ from the C ones",
                          !memcmp(buf[0].i4_csf_a.band_h, buf[1].i4_csf_a.band_h, (size_t) pitch * ((h + 1) / 2) * 4) &&
                          !memcmp(buf[0].i4_csf_f.band_d, buf[1].i4_csf_f.band_d, (size_t) pitch * ((h + 1) / 2) * 4));
            }
            mu_assert("the NEON weights differ from the C ones", same_bands_then_free(buf, h));
        }
    }
    return NULL;
}

// Makes three reference and three distorted coefficients (h, v, d), noise so far, what
// decoupling tells apart. The ends are the type's.
static void relate(int32_t ref[3], int32_t dis[3], int column, int32_t min, int32_t max)
{
    const int kind = column / 2 % 4;
    for (int band = 0; band < 3; ++band)
        if (kind == 0) {
            // Distorted as the reference times one factor, near which the angle is
            // small, and a little noise.
            ref[band] >>= column % 8;
            dis[band] = ref[band] / 4 * (column / 8 % 5) + dis[band] / 128;
        } else if (kind == 1) {
            // The ends, of which any gain is too much.
            ref[band] = ref[band] < 0 ? min : max;
            dis[band] = dis[band] < 0 ? min : max;
        }
    if (kind == 2) {
        // (h, v) turned by a degree, the limit of the angle, but for the rounding.
        const double angle = (column & 1 ? 1 : -1) * 3.14159265358979 / 180, size = 0.95 - column % 8 * 0.1;
        dis[0] = (int32_t) lrint(size * (ref[0] * cos(angle) - ref[1] * sin(angle)));
        dis[1] = (int32_t) lrint(size * (ref[1] * cos(angle) + ref[0] * sin(angle)));
    }
}

static char *test_decouple_matches_c()
{
    div_lookup_generator();
    // (At most 100 in an option; from 2^15 on the C code does it.)
    static const double gains[] = { 1.0, 1.2, 2.0, 7.0, 100.0, 32767.0, 32768.0 };
    for (int run = 0; run < 3 * 7; ++run)
        for (int w = 1; w <= 50; ++w) {
            const int h = 2 + w % 9;
            AdmBuffer buf[2];
            mu_assert("no memory", same_noise(buf, w, h, 25, 0));
            const int start = (run + 5 * w) % (MARGIN + 1), pitch = (int) (buf[0].ind_size_x >> 2);
            AdmBuffer part[2] = { from_column(&buf[0], start), from_column(&buf[1], start) };
            int16_t *bands[2][SHORT_BANDS];
            int32_t *i4_bands[INT_BANDS];
            all_bands(&buf[0], bands[0], i4_bands);
            all_bands(&buf[1], bands[1], i4_bands);
            for (int j = 0; j < pitch * h; ++j) {
                int32_t pair[6];
                for (int band = 0; band < 6; ++band)
                    pair[band] = bands[0][band][j];
                relate(pair, pair + 3, j, INT16_MIN, INT16_MAX);
                for (int band = 0; band < 6; ++band)
                    bands[0][band][j] = bands[1][band][j] = (int16_t) pair[band];
            }
            adm_decouple(&part[0], w, h, pitch, gains[run % 7], div_lookup);
            adm_decouple_neon(&part[1], w, h, pitch, gains[run % 7], div_lookup);
            mu_assert("the NEON decoupling differs from the C one", same_bands_then_free(buf, h));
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
            const int start = (run + 5 * w) % (MARGIN + 1);
            AdmBuffer part[2] = { from_column(&buf[0], start), from_column(&buf[1], start) };
            const int pitch = (int) (buf[0].ind_size_x >> 2);
            int16_t *bands[SHORT_BANDS];
            int32_t *i4_bands[2][INT_BANDS];
            all_bands(&buf[0], bands, i4_bands[0]);
            all_bands(&buf[1], bands, i4_bands[1]);
            for (int j = 0; j < pitch * ((h + 1) / 2); ++j) {
                int32_t pair[6];
                for (int band = 0; band < 6; ++band)
                    pair[band] = i4_bands[0][band][j];
                // (The C code takes abs() of a coefficient: undefined for INT32_MIN.)
                relate(pair, pair + 3, j, -INT32_MAX, INT32_MAX);
                for (int band = 0; band < 6; ++band)
                    i4_bands[0][band][j] = i4_bands[1][band][j] = pair[band];
            }
            adm_decouple_s123(&part[0], w, (h + 1) / 2, pitch, gains[run % 5], div_lookup);
            adm_decouple_s123_neon(&part[1], w, (h + 1) / 2, pitch, gains[run % 5], div_lookup);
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
            const AdmBuffer part = from_column(&buf[0], (run + 5 * w) % (MARGIN + 1));
            const int pitch = (int) (buf[0].ind_size_x >> 2), rows = (height + 1) / 2;
            int same = 1;
            for (int scale = 1; scale <= 3; ++scale) {
                const double weight = (run & 3) == ADM_CSF_MODE_BARTEN ? 0.001 : 1.0;
                const float c = adm_csf_den_s123(&part.i4_ref_dwt2, scale, width, rows, pitch, 3.0, 1080, run & 3, weight, weight, 0.03125);
                const float neon = adm_csf_den_s123_neon(&part.i4_ref_dwt2, scale, width, rows, pitch, 3.0, 1080, run & 3, weight, weight, 0.03125);
                same &= !memcmp(&c, &neon, sizeof c);
            }
            mu_assert("the NEON denominator of scales 1 to 3 differs from the C one", same_bands_then_free(buf, height) && same);
        }
    }
    return NULL;
}

// Scales 1 to 3's wavelets.
static char *test_combined_wavelets_match_c()
{
    for (int run = 0; run < 2 * 3 * 5; ++run)
        // (Below 5 columns or rows the C code's indices leave the picture.)
        for (int w = 5; w <= 130; ++w) {
            const int h = 5 + w % 8, scale = 1 + run / 2 % 3, extremes = run & 1, start = (run + 5 * w) % (MARGIN + 1);
            // Scale 1 reads the first one's output, of 16 bits.
            const int bits = scale == 1 ? 16 : 28;
            AdmBuffer buf[2];
            mu_assert("no memory", same_noise(buf, w, h, bits, extremes));
            AdmBuffer part[2] = { from_column(&buf[0], start), from_column(&buf[1], start) };
            for (int k = 0; k < 2; ++k)
                dwt2_src_indices_filt(buf[k].ind_y, buf[k].ind_x, w, h);
            const int pitch = (int) (buf[0].ind_size_x >> 2), ref_stride = w + 1, dis_stride = w + 4;
            // As large as the bands exactly, so a sanitizer sees a read past their ends.
            const size_t ref_size = (size_t) ref_stride * (h - 1) + w + start, dis_size = (size_t) dis_stride * (h - 1) + w + start;
            int32_t *ref = malloc(ref_size * sizeof *ref), *dis = malloc(dis_size * sizeof *dis);
            for (size_t k = 0; k < ref_size; ++k)
                ref[k] = coefficient(bits, extremes);
            for (size_t k = 0; k < dis_size; ++k)
                dis[k] = coefficient(bits, extremes);
            adm_dwt2_s123_combined(ref + start, dis + start, &part[0], w, h, ref_stride, dis_stride, pitch, scale);
            adm_dwt2_s123_combined_neon(ref + start, dis + start, &part[1], w, h, ref_stride, dis_stride, pitch, scale);
            free(ref);
            free(dis);
            const size_t size = (size_t) pitch * h * sizeof(int32_t);
            const int same = !memcmp(buf[0].i4_ref_dwt2.band_a, buf[1].i4_ref_dwt2.band_a, size) &&
                !memcmp(buf[0].i4_dis_dwt2.band_a, buf[1].i4_dis_dwt2.band_a, size);
            mu_assert("the NEON wavelets of scales 1 to 3 differ from the C ones", same_bands_then_free(buf, h) && same);
        }
    return NULL;
}

static char *test_masking_matches_c()
{
    for (int run = 0; run < 12; ++run)
        for (int w = 32; w <= 100; ++w) {
            const int h = 32 + w % 9, rows = (h + 1) / 2, start = (run + 5 * w) % (MARGIN + 1);
            const bool aim = run & 1;
            const int mode = run & 2; // Watson's weights, and the others
            AdmBuffer buf[2];
            mu_assert("no memory", same_noise(buf, w, h, 25, 0));
            AdmBuffer part[2] = { from_column(&buf[0], start), from_column(&buf[1], start) };
            const int pitch = (int) (buf[0].ind_size_x >> 2);
            // The weighted bands hold magnitudes far below their type's, and the rounding
            // of scales 1 to 3 makes zeros -1: thresholds below 0 once in three.
            const int below = run % 3 == 2 ? 1024 : 0;
            for (int k = 0; k < 2; ++k) {
                int16_t *bands[SHORT_BANDS];
                int32_t *i4_bands[INT_BANDS];
                all_bands(&buf[k], bands, i4_bands);
                for (int band = 12; band < 18; ++band) {
                    for (int j = 0; j < pitch * h; ++j)
                        bands[band][j] = (int16_t) ((bands[band][j] & 1023) - below);
                    for (int j = 0; j < pitch * rows; ++j)
                        i4_bands[band][j] = (i4_bands[band][j] & 4095) - below;
                }
                // (A fifteenth of -2^15 wraps in the C code.)
                for (int j = 0; j < pitch * h; j += 61)
                    bands[aim ? 15 : 12][j] = INT16_MIN;
            }
            const float c = adm_cm(&part[0], w, h, pitch, pitch, 3.0, 1080, mode, 1.0, 1.0, 0.02, aim);
            const float neon = adm_cm_neon(&part[1], w, h, pitch, pitch, 3.0, 1080, mode, 1.0, 1.0, 0.02, aim);
            int same = !memcmp(&c, &neon, sizeof c);
            for (int scale = 1; scale <= 3; ++scale) {
                const float i4_c = i4_adm_cm(&part[0], w, rows, pitch, pitch, scale, 3.0, 1080, mode, 1.0, 1.0, 0.02, aim);
                const float i4_neon = i4_adm_cm_neon(&part[1], w, rows, pitch, pitch, scale, 3.0, 1080, mode, 1.0, 1.0, 0.02, aim);
                same &= !memcmp(&i4_c, &i4_neon, sizeof i4_c);
            }
            mu_assert("the NEON masking differs from the C one", same_bands_then_free(buf, h) && same);
        }
    return NULL;
}

char *run_tests()
{
    mu_run_test(test_wavelet_matches_c);
    mu_run_test(test_csf_den_scale_matches_c);
    mu_run_test(test_csf_matches_c);
    mu_run_test(test_decouple_matches_c);
    mu_run_test(test_decouple_s123_matches_c);
    mu_run_test(test_csf_den_s123_matches_c);
    mu_run_test(test_combined_wavelets_match_c);
    mu_run_test(test_masking_matches_c);
    return NULL;
}
