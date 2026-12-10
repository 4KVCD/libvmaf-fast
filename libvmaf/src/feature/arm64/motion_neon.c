#include <arm_neon.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

#include "feature/integer_motion.h"

static inline int mirror(int idx, int size)
{
    if (idx < 0) return -idx;
    if (idx >= size) return 2 * size - idx - 2;
    return idx;
}

// Half the filter's sum, rounded down, for values of up to 16 bits and a sign:
// the taps add up to 2^16, so the whole sum would need 33 bits. outer and inner
// are the symmetric filter's pairs of values, added; only the outer tap is odd.
// Rounding shifts of the half by n - 1 and of the whole by n give the same bits.
static inline int32x4_t half_filter(int32x4_t outer, int32x4_t inner, int32x4_t middle)
{
    int32x4_t sum = vmulq_n_s32(outer, filter[0] / 2);
    sum = vmlaq_n_s32(sum, inner, filter[1] / 2);
    sum = vmlaq_n_s32(sum, middle, filter[2] / 2);
    return vsraq_n_s32(sum, outer, 1);
}

// Phase 2: x_conv + abs + SAD for one row of int32 y_row.
// Processes 4 int32 columns at a time.
static inline uint32_t
x_conv_row_sad_neon(const int32_t *y_row, unsigned w)
{
    uint32_t row_sad = 0;

    // Scalar left edge (columns 0, 1) — mirror boundary
    unsigned j;
    for (j = 0; j < 2 && j < w; j++) {
        int64_t accum = 0;
        for (int k = 0; k < 5; k++) {
            int col = mirror((int)j - 2 + k, (int)w);
            accum += (int64_t)filter[k] * y_row[col];
        }
        int32_t val = (int32_t)((accum + (1 << 15)) >> 16);
        row_sad += (uint32_t)abs(val);
    }

    // SIMD middle: need y_row[j-2]..y_row[j+5], so j+6 <= w
    int32x4_t sad_acc = vdupq_n_s32(0);
    for (; j + 6 <= w; j += 4) {
        int32x4_t y0 = vld1q_s32(y_row + j - 2);
        int32x4_t y1 = vld1q_s32(y_row + j - 1);
        int32x4_t y2 = vld1q_s32(y_row + j);
        int32x4_t y3 = vld1q_s32(y_row + j + 1);
        int32x4_t y4 = vld1q_s32(y_row + j + 2);

        // The filter is symmetric: its outer and its inner pair of samples are
        // added first (a row's values have 16 bits and a sign).
        const int32x4_t outer = vaddq_s32(y0, y4), inner = vaddq_s32(y1, y3);

        const int32x4_t result = vrshrq_n_s32(half_filter(outer, inner, y2), 15);

        sad_acc = vaddq_s32(sad_acc, vabsq_s32(result));
    }
    row_sad += vaddvq_s32(sad_acc);

    // Scalar right edge + tail
    for (; j < w; j++) {
        int64_t accum = 0;
        for (int k = 0; k < 5; k++) {
            int col = mirror((int)j - 2 + k, (int)w);
            accum += (int64_t)filter[k] * y_row[col];
        }
        int32_t val = (int32_t)((accum + (1 << 15)) >> 16);
        row_sad += (uint32_t)abs(val);
    }

    return row_sad;
}

// Eight columns of the vertical filter, from the pictures' differences in the
// five rows (small enough that two of them added fit an int16_t), rounded and
// shifted right by -shift, to out. Returns the results or'ed.
static inline int32x4_t y_conv_8_columns(const int16x8_t d[5], int32x4_t shift, int32_t *out)
{
    const int16x8_t outer = vaddq_s16(d[0], d[4]), inner = vaddq_s16(d[1], d[3]);

    int32x4_t lo = vmull_n_s16(vget_low_s16(outer), (int16_t)filter[0]);
    lo = vmlal_n_s16(lo, vget_low_s16(inner), (int16_t)filter[1]);
    lo = vmlal_n_s16(lo, vget_low_s16(d[2]), (int16_t)filter[2]);
    int32x4_t hi = vmull_high_n_s16(outer, (int16_t)filter[0]);
    hi = vmlal_high_n_s16(hi, inner, (int16_t)filter[1]);
    hi = vmlal_high_n_s16(hi, d[2], (int16_t)filter[2]);

    lo = vrshlq_s32(lo, shift);
    hi = vrshlq_s32(hi, shift);
    vst1q_s32(out, lo);
    vst1q_s32(out + 4, hi);
    return vorrq_s32(lo, hi);
}

// The same for samples of up to 16 bits, from the rows themselves.
static inline int32x4_t y_conv_8_wide_columns(const uint16_t *const p[5], const uint16_t *const c[5],
                                              unsigned j, int32x4_t shift, int32_t *out)
{
    shift = vaddq_s32(shift, vdupq_n_s32(1)); // of half the sum
    int32x4_t lo[5], hi[5];
    for (int k = 0; k < 5; k++) {
        const uint16x8_t a = vld1q_u16(p[k] + j);
        const uint16x8_t b = vld1q_u16(c[k] + j);
        lo[k] = vreinterpretq_s32_u32(vsubl_u16(vget_low_u16(a), vget_low_u16(b)));
        hi[k] = vreinterpretq_s32_u32(vsubl_high_u16(a, b));
    }
    const int32x4_t y_lo = vrshlq_s32(half_filter(vaddq_s32(lo[0], lo[4]), vaddq_s32(lo[1], lo[3]), lo[2]), shift);
    const int32x4_t y_hi = vrshlq_s32(half_filter(vaddq_s32(hi[0], hi[4]), vaddq_s32(hi[1], hi[3]), hi[2]), shift);
    vst1q_s32(out, y_lo);
    vst1q_s32(out + 4, y_hi);
    return vorrq_s32(y_lo, y_hi);
}

uint64_t motion_score_pipeline_8_neon(const uint8_t *prev, ptrdiff_t prev_stride,
                                      const uint8_t *cur, ptrdiff_t cur_stride,
                                      int32_t *y_row, unsigned w, unsigned h,
                                      unsigned bpc)
{
    (void)bpc;
    const int32x4_t shift = vdupq_n_s32(-8);
    uint64_t sad = 0;

    for (unsigned i = 0; i < h; i++) {
        const uint8_t *p[5], *c[5];
        for (int k = 0; k < 5; k++) {
            int r = mirror((int)i - 2 + k, (int)h);
            p[k] = prev + r * prev_stride;
            c[k] = cur + r * cur_stride;
        }

        // Phase 1: diff + y_conv -> y_row (16 columns at a time, shift >>8)
        unsigned j;
        int32x4_t nz_acc = vdupq_n_s32(0);
        for (j = 0; j + 16 <= w; j += 16) {
            int16x8_t d_lo[5], d_hi[5];
            for (int k = 0; k < 5; k++) {
                const uint8x16_t a = vld1q_u8(p[k] + j);
                const uint8x16_t b = vld1q_u8(c[k] + j);
                d_lo[k] = vreinterpretq_s16_u16(vsubl_u8(vget_low_u8(a), vget_low_u8(b)));
                d_hi[k] = vreinterpretq_s16_u16(vsubl_high_u8(a, b));
            }
            nz_acc = vorrq_s32(nz_acc, y_conv_8_columns(d_lo, shift, y_row + j));
            nz_acc = vorrq_s32(nz_acc, y_conv_8_columns(d_hi, shift, y_row + j + 8));
        }

        // Scalar tail for phase 1
        int32_t nz_tail = 0;
        for (; j < w; j++) {
            int32_t accum = 0;
            for (int k = 0; k < 5; k++) {
                int32_t diff = p[k][j] - c[k][j];
                accum += (int32_t)filter[k] * diff;
            }
            y_row[j] = (accum + (1 << 7)) >> 8;
            nz_tail |= y_row[j];
        }

        uint32_t nz_scalar = vmaxvq_u32(vreinterpretq_u32_s32(nz_acc));
        if (!nz_scalar && !nz_tail) continue;

        // Phase 2: SIMD x_conv + abs + accumulate
        sad += x_conv_row_sad_neon(y_row, w);
    }

    return sad;
}

// Up to 14 bits, the samples' differences stay below 2^14, as y_conv_8_columns
// asks, and a column's sum fits an int32_t. (Samples above what bpc allows, which
// no valid video has, can wrap in either pass and then do not score as in C.)
uint64_t motion_score_pipeline_16_neon(const uint8_t *prev, ptrdiff_t prev_stride,
                                       const uint8_t *cur, ptrdiff_t cur_stride,
                                       int32_t *y_row, unsigned w, unsigned h,
                                       unsigned bpc)
{
    const int32x4_t shift = vdupq_n_s32(-(int32_t)bpc);
    uint64_t sad = 0;

    for (unsigned i = 0; i < h; i++) {
        const uint16_t *p[5], *c[5];
        for (int k = 0; k < 5; k++) {
            const int r = mirror((int)i - 2 + k, (int)h);
            p[k] = (const uint16_t *)(prev + r * prev_stride);
            c[k] = (const uint16_t *)(cur + r * cur_stride);
        }

        // Phase 1: diff + y_conv -> y_row (8 columns at a time, rounding shift by bpc)
        unsigned j;
        int32x4_t nonzero = vdupq_n_s32(0);
        for (j = 0; bpc > 14 && j + 8 <= w; j += 8)
            nonzero = vorrq_s32(nonzero, y_conv_8_wide_columns(p, c, j, shift, y_row + j));
        for (; j + 8 <= w; j += 8) {
            int16x8_t d[5];
            for (int k = 0; k < 5; k++) {
                const uint16x8_t a = vld1q_u16(p[k] + j);
                const uint16x8_t b = vld1q_u16(c[k] + j);
                d[k] = vreinterpretq_s16_u16(vsubq_u16(a, b));
            }
            nonzero = vorrq_s32(nonzero, y_conv_8_columns(d, shift, y_row + j));
        }

        int32_t any_nonzero = vmaxvq_u32(vreinterpretq_u32_s32(nonzero)) != 0;
        for (; j < w; j++) {
            int64_t accum = 1 << (bpc - 1);
            for (int k = 0; k < 5; k++)
                accum += (int64_t)filter[k] * (p[k][j] - c[k][j]);
            y_row[j] = (int32_t)(accum >> bpc);
            any_nonzero |= y_row[j];
        }

        if (any_nonzero)
            sad += x_conv_row_sad_neon(y_row, w);
    }

    return sad;
}
