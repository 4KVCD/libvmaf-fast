#include <arm_neon.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include "feature/common/macros.h"
#include "feature/integer_vif.h"

#define MIN(x, y) (((x) < (y)) ? (x) : (y))

static FORCE_INLINE void
pad_top_and_bottom(VifBuffer buf, unsigned h, int fwidth)
{
    const unsigned fwidth_half = fwidth / 2;
    unsigned char *ref = buf.ref;
    unsigned char *dis = buf.dis;
    for (unsigned i = 1; i <= fwidth_half; ++i) {
        size_t offset = buf.stride * i;
        memcpy(ref - offset, ref + offset, buf.stride);
        memcpy(dis - offset, dis + offset, buf.stride);
        memcpy(ref + buf.stride * (h - 1) + buf.stride * i,
               ref + buf.stride * (h - 1) - buf.stride * i,
               buf.stride);
        memcpy(dis + buf.stride * (h - 1) + buf.stride * i,
               dis + buf.stride * (h - 1) - buf.stride * i,
               buf.stride);
    }
}

/* ------------------------ The next scale's pictures ------------------------ */

static FORCE_INLINE void add_tap_u16(uint32x4x4_t *sum, uint16x8_t lo, uint16x8_t hi, uint16_t tap)
{
    sum->val[0] = vmlal_n_u16(sum->val[0], vget_low_u16(lo), tap);
    sum->val[1] = vmlal_high_n_u16(sum->val[1], lo, tap);
    sum->val[2] = vmlal_n_u16(sum->val[2], vget_low_u16(hi), tap);
    sum->val[3] = vmlal_high_n_u16(sum->val[3], hi, tap);
}

/*
 * One picture filtered and halved, equal to subsample_rd_8 and _16
 * (integer_vif.c) for samples within the picture's bit depth. Only every second
 * row and column of the filtered picture is kept, so only those are calculated:
 * out[y][x] is its row 2 * y and column 2 * x.
 *
 * A row filtered down goes to `even` and `odd`, its columns 2 * k and 2 * k + 1.
 * What is read and written past a row's end stays in the stride of the picture
 * and in the spare numbers after each row of the buffers.
 */
static FORCE_INLINE void halve(const uint8_t *src, ptrdiff_t stride, uint16_t *out, ptrdiff_t out_stride,
                               uint16_t *even, uint16_t *odd, unsigned w, unsigned h, int bits, const uint16_t *taps,
                               int half)
{
    const uint32x4_t round = vdupq_n_u32(1u << (bits - 1)), round_16 = vdupq_n_u32(1u << 15);
    const int32x4_t down = vdupq_n_s32(-bits);

    for (unsigned y = 0; y < h / 2; y++, out += out_stride) {
        const uint8_t *row = src + 2 * y * stride;
        for (unsigned x = 0; x < w; x += 16) {
            uint32x4x4_t sum = { { round, round, round, round } };
            for (int t = 0; t <= half; t++) {
                const uint8_t *above = row + (t - half) * stride, *below = row + (half - t) * stride;
                if (bits == 8) {
                    const uint8x16_t a = vld1q_u8(above + x), b = t < half ? vld1q_u8(below + x) : vdupq_n_u8(0);
                    add_tap_u16(&sum, vaddl_u8(vget_low_u8(a), vget_low_u8(b)), vaddl_high_u8(a, b), taps[t]);
                    continue;
                }
                const uint16x8x2_t a = vld1q_u16_x2((const uint16_t *) above + x);
                const uint16x8x2_t b = vld1q_u16_x2((const uint16_t *) below + x);
                if (t == half) {
                    add_tap_u16(&sum, a.val[0], a.val[1], taps[t]);
                } else if (bits < 16) { /* the two rows' sum fits 16 bits */
                    add_tap_u16(&sum, vaddq_u16(a.val[0], b.val[0]), vaddq_u16(a.val[1], b.val[1]), taps[t]);
                } else {
                    add_tap_u16(&sum, a.val[0], a.val[1], taps[t]);
                    add_tap_u16(&sum, b.val[0], b.val[1], taps[t]);
                }
            }
            for (int k = 0; k < 4; k++)
                sum.val[k] = vshlq_u32(sum.val[k], down);
            const uint16x8_t lo = vuzp1q_u16(vreinterpretq_u16_u32(sum.val[0]), vreinterpretq_u16_u32(sum.val[1]));
            const uint16x8_t hi = vuzp1q_u16(vreinterpretq_u16_u32(sum.val[2]), vreinterpretq_u16_u32(sum.val[3]));
            vst1q_u16(even + x / 2, vuzp1q_u16(lo, hi));
            vst1q_u16(odd + x / 2, vuzp2q_u16(lo, hi));
        }

        /* mirrored at both ends, as PADDING_SQ_DATA_2 does */
        uint16_t *const columns[2] = { even, odd };
        for (int k = 1; k <= half; k++) {
            const int left = -k, right = (int) w - 1 + k, from = (int) w - 1 - k;
            columns[left & 1][left >> 1] = columns[k & 1][k >> 1];
            columns[right & 1][right >> 1] = columns[from & 1][from >> 1];
        }

        for (unsigned x = 0; x < w / 2; x += 8) {
            uint32x4_t lo = round_16, hi = round_16;
            for (int t = -half; t <= half; t++) {
                const uint16x8_t a = vld1q_u16(columns[t & 1] + (int) x + (t >> 1));
                lo = vmlal_n_u16(lo, vget_low_u16(a), taps[t + half]);
                hi = vmlal_high_n_u16(hi, a, taps[t + half]);
            }
            vst1q_u16(out + x, vuzp2q_u16(vreinterpretq_u16_u32(lo), vreinterpretq_u16_u32(hi)));
        }
    }
}

/* Both pictures. The halved ones are gathered in mu1 and mu2: the rows they
 * replace are still read. */
static FORCE_INLINE void subsample(VifBuffer buf, unsigned w, unsigned h, int bits, int scale)
{
    const uint16_t *taps = vif_filter1d_table[scale + 1];
    const int half = vif_filter1d_width[scale + 1] / 2;
    const ptrdiff_t stride = buf.stride_16 / sizeof(uint16_t);
    uint16_t *even = (uint16_t *) buf.tmp.ref_convol, *odd = (uint16_t *) buf.tmp.dis_convol;

    halve(buf.ref, buf.stride, buf.mu1, stride, even, odd, w, h, bits, taps, half);
    halve(buf.dis, buf.stride, buf.mu2, stride, even, odd, w, h, bits, taps, half);
    for (unsigned y = 0; y < h / 2; y++) {
        memcpy((char *) buf.ref + y * buf.stride, buf.mu1 + y * stride, w / 2 * sizeof(uint16_t));
        memcpy((char *) buf.dis + y * buf.stride, buf.mu2 + y * stride, w / 2 * sizeof(uint16_t));
    }
    pad_top_and_bottom(buf, h / 2, vif_filter1d_width[scale]);
}

void vif_subsample_rd_8_neon(VifBuffer buf, unsigned w, unsigned h)
{
    subsample(buf, w, h, 8, 0);
}

void vif_subsample_rd_16_neon(VifBuffer buf, unsigned w, unsigned h, int scale, int bpc)
{
    switch (scale) {
    case 0:
        if (bpc == 10) subsample(buf, w, h, 10, 0);
        else subsample(buf, w, h, bpc, 0);
        break;
    case 1: subsample(buf, w, h, 16, 1); break;
    default: subsample(buf, w, h, 16, 2); break;
    }
}

/*
 * VIF's statistic of one scale, equal to vif_statistic_8 and vif_statistic_16
 * (integer_vif.c) to the last bit, for samples within the picture's bit depth
 * and pictures at least 2 wide.
 *
 * Those filter x, y, x*x, y*y and x*y with up to 17 taps, down and then across,
 * in 32 and 64 bits. Three things make the numbers smaller here:
 *
 * - The taps of a filter add up to 65536. So a sum of taps * (x - c) is the sum
 *   of taps * x less 65536 * c, for any c: samples are centred before they are
 *   multiplied, and put right in the filtered sum.
 * - The taps t and n - 1 - t are equal, so the two rows or columns they belong
 *   to are added up before they are multiplied.
 * - A number v = 65536 * high + low is filtered as sum(taps * v) >> 16 =
 *   sum(taps * high) + (sum(taps * low) >> 16). If v is x*x filtered down and
 *   high the mean x filtered down, the first sum is known and the low part small
 *   enough for two of them to be added up (see store_columns).
 *
 * All arithmetic on the sums is modulo 2^32, as only their low 32 bits are kept
 * (in C: the conversions to uint32_t).
 *
 * A row's last columns take the same path as the others. What is read and
 * written past its end stays in the stride of the picture and in the spare
 * numbers after each row of buf.tmp, and the statistic masks it out.
 */

/* Bytes of a row filtered before the next row is: both pictures' 17 rows, 70 KB,
 * then stay in the 128 KB L1 cache of an Apple performance core */
#define STRIP 2048

/* Columns filtered across at a time */
#define TILE 64

/* --------------------------- Filtering down --------------------------- */

/* sum += tap * x, for 16 columns. Scale 0's taps fit an int16_t */
static FORCE_INLINE void add_tap(int32x4x4_t *sum, int16x8x2_t x, int16_t tap)
{
    sum->val[0] = vmlal_n_s16(sum->val[0], vget_low_s16(x.val[0]), tap);
    sum->val[1] = vmlal_high_n_s16(sum->val[1], x.val[0], tap);
    sum->val[2] = vmlal_n_s16(sum->val[2], vget_low_s16(x.val[1]), tap);
    sum->val[3] = vmlal_high_n_s16(sum->val[3], x.val[1], tap);
}

static FORCE_INLINE void add_tap_unsigned(uint32x4x4_t *sum, int16x8x2_t x, uint16_t tap)
{
    add_tap_u16(sum, vreinterpretq_u16_s16(x.val[0]), vreinterpretq_u16_s16(x.val[1]), tap);
}

/* sum -= tap * x, for 8 columns */
static FORCE_INLINE void subtract_tap_64(int64x2x4_t *sum, int32x4x2_t x, int32_t tap)
{
    sum->val[0] = vmlsl_n_s32(sum->val[0], vget_low_s32(x.val[0]), tap);
    sum->val[1] = vmlsl_high_n_s32(sum->val[1], x.val[0], tap);
    sum->val[2] = vmlsl_n_s32(sum->val[2], vget_low_s32(x.val[1]), tap);
    sum->val[3] = vmlsl_high_n_s32(sum->val[3], x.val[1], tap);
}

/* sum += tap * x, for 8 columns */
static FORCE_INLINE void add_tap_unsigned_64(uint64x2x4_t *sum, int32x4x2_t x, uint32_t tap)
{
    const uint32x4_t lo = vreinterpretq_u32_s32(x.val[0]);
    const uint32x4_t hi = vreinterpretq_u32_s32(x.val[1]);
    sum->val[0] = vmlal_n_u32(sum->val[0], vget_low_u32(lo), tap);
    sum->val[1] = vmlal_high_n_u32(sum->val[1], lo, tap);
    sum->val[2] = vmlal_n_u32(sum->val[2], vget_low_u32(hi), tap);
    sum->val[3] = vmlal_high_n_u32(sum->val[3], hi, tap);
}

/*
 * Columns j to j + 3 of buf.tmp, from x = sum(taps * x'), where x' = x - c and
 * c = 2^(bits - 1), xx = (sum(taps * x' * x') + round) >> (2 * bits - 16), the
 * same of y, and xy as C has it.
 *
 * The mean is (m = x + 65536 * c + c) >> bits. With x * x = x' * x' + 2 * c * x -
 * c * c, what C has for x * x is
 *   xx + (m << (16 - bits)) - 2^30 - 2^15.
 * The second term is 65536 * mean + the low bits of m, moved up to be a number of
 * 16 bits. buf.tmp.ref and dis get xx and those: at most 2^30 + 2^16. The mean's
 * part and the constants are left for filter_squares_across().
 */
static FORCE_INLINE void store_columns(const VifBuffer *buf, unsigned j, int bits, int32x4_t x, int32x4_t y,
                                       uint32x4_t xx, uint32x4_t yy, uint32x4_t xy)
{
    const uint32x4_t back = vdupq_n_u32(65537u << (bits - 1));
    const int32x4_t down = vdupq_n_s32(-bits), up = vdupq_n_s32(32 - bits);
    const uint32x4_t mx = vaddq_u32(vreinterpretq_u32_s32(x), back);
    const uint32x4_t my = vaddq_u32(vreinterpretq_u32_s32(y), back);
    vst1q_u32(buf->tmp.mu1 + j, vshlq_u32(mx, down));
    vst1q_u32(buf->tmp.mu2 + j, vshlq_u32(my, down));
    vst1q_u32(buf->tmp.ref + j, vsraq_n_u32(xx, vshlq_u32(mx, up), 16));
    vst1q_u32(buf->tmp.dis + j, vsraq_n_u32(yy, vshlq_u32(my, up), 16));
    vst1q_u32(buf->tmp.ref_dis + j, xy);
}

/* x * y = x' * y' + 128 * (x' + y') + 128 * 128, where x' = x - 128 */
static FORCE_INLINE void store_columns_8(const VifBuffer *buf, unsigned j, int32x4_t x, int32x4_t y,
                                         uint32x4_t xx, uint32x4_t yy, int32x4_t negated_xy)
{
    const int32x4_t means = vshlq_n_s32(vaddq_s32(x, y), 7);
    const int32x4_t xy = vaddq_s32(vsubq_s32(means, negated_xy), vdupq_n_s32(1 << 30));
    store_columns(buf, j, 8, x, y, xx, yy, vreinterpretq_u32_s32(xy));
}

/* 16 samples, less 128 */
static FORCE_INLINE int8x16_t load_centred_8(const uint8_t *src)
{
    return vreinterpretq_s8_u8(veorq_u8(vld1q_u8(src), vdupq_n_u8(0x80)));
}

/* a0 * b0 + a1 * b1: 2 * 128 * 128 = 32768 at most, which wraps to -32768 */
static FORCE_INLINE int16x8x2_t multiply_8(int8x16_t a0, int8x16_t b0, int8x16_t a1, int8x16_t b1)
{
    const int16x8_t lo = vmull_s8(vget_low_s8(a0), vget_low_s8(b0));
    const int16x8_t hi = vmull_high_s8(a0, b0);
    return (int16x8x2_t) { {
        vmlal_s8(lo, vget_low_s8(a1), vget_low_s8(b1)),
        vmlal_high_s8(hi, a1, b1),
    } };
}

static FORCE_INLINE int16x8x2_t add_8(int8x16_t a, int8x16_t b)
{
    return (int16x8x2_t) { { vaddl_s8(vget_low_s8(a), vget_low_s8(b)), vaddl_high_s8(a, b) } };
}

/* Columns j to j + 15 of row i of 8-bit pictures, at scale 0, into buf.tmp */
static FORCE_INLINE void filter_down_8(const VifBuffer *buf, unsigned i, unsigned j)
{
    enum { HALF = 8 };
    const uint16_t *taps = vif_filter1d_table[0];
    const ptrdiff_t stride = buf->stride;
    const uint8_t *ref = (const uint8_t *) buf->ref + i * stride + j;
    const uint8_t *dis = (const uint8_t *) buf->dis + i * stride + j;

    int32x4x4_t x = { { vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0) } }, y = x, xy = x;
    uint32x4x4_t xx = { { vdupq_n_u32(0), vdupq_n_u32(0), vdupq_n_u32(0), vdupq_n_u32(0) } }, yy = xx;
    for (int t = 0; t <= HALF; t++) {
        const ptrdiff_t above = (t - HALF) * stride, below = (HALF - t) * stride;
        const int8x16_t x0 = load_centred_8(ref + above);
        const int8x16_t y0 = load_centred_8(dis + above);
        const int8x16_t x1 = t < HALF ? load_centred_8(ref + below) : vdupq_n_s8(0);
        const int8x16_t y1 = t < HALF ? load_centred_8(dis + below) : vdupq_n_s8(0);
        add_tap(&x, add_8(x0, x1), taps[t]);
        add_tap(&y, add_8(y0, y1), taps[t]);
        add_tap_unsigned(&xx, multiply_8(x0, x0, x1, x1), taps[t]);
        add_tap_unsigned(&yy, multiply_8(y0, y0, y1, y1), taps[t]);
        /* -32768 is right for the product negated */
        int16x8x2_t negated = multiply_8(x0, y0, x1, y1);
        negated.val[0] = vnegq_s16(negated.val[0]);
        negated.val[1] = vnegq_s16(negated.val[1]);
        add_tap(&xy, negated, taps[t]);
    }
    store_columns_8(buf, j,      x.val[0], y.val[0], xx.val[0], yy.val[0], xy.val[0]);
    store_columns_8(buf, j + 4,  x.val[1], y.val[1], xx.val[1], yy.val[1], xy.val[1]);
    store_columns_8(buf, j + 8,  x.val[2], y.val[2], xx.val[2], yy.val[2], xy.val[2]);
    store_columns_8(buf, j + 12, x.val[3], y.val[3], xx.val[3], yy.val[3], xy.val[3]);
}

/* (sum + round) >> shift, for shift = 0 to 16 */
static FORCE_INLINE uint32x4_t shift_down(uint64x2_t lo, uint64x2_t hi, int shift)
{
    const int64x2_t down = vdupq_n_s64(-shift);
    return vuzp1q_u32(vreinterpretq_u32_u64(vrshlq_u64(lo, down)), vreinterpretq_u32_u64(vrshlq_u64(hi, down)));
}

/* x * y = x' * y' + c * (x' + y') + c * c, where x' = x - c and c = 2^(bits - 1) */
static FORCE_INLINE void store_columns_16(const VifBuffer *buf, unsigned j, int bits, int32x4_t x, int32x4_t y,
                                          uint64x2_t xxLo, uint64x2_t xxHi, uint64x2_t yyLo, uint64x2_t yyHi,
                                          int64x2_t xyLo, int64x2_t xyHi)
{
    const int shift = 2 * bits - 16;
    const int32_t c = 1 << (bits - 1);
    xyLo = vmlal_n_s32(vmlal_n_s32(xyLo, vget_low_s32(x), c), vget_low_s32(y), c);
    xyHi = vmlal_high_n_s32(vmlal_high_n_s32(xyHi, x, c), y, c);
    store_columns(buf, j, bits, x, y, shift_down(xxLo, xxHi, shift), shift_down(yyLo, yyHi, shift),
                  shift_down(vreinterpretq_u64_s64(xyLo), vreinterpretq_u64_s64(xyHi), shift));
}

/* 8 samples, less 2^(bits - 1) */
static FORCE_INLINE int16x8_t load_centred_16(const uint16_t *src, int bits)
{
    return vreinterpretq_s16_u16(vsubq_u16(vld1q_u16(src), vdupq_n_u16(1 << (bits - 1))));
}

/* a0 * b0 + a1 * b1: 2^31 at most, which wraps to -2^31 */
static FORCE_INLINE int32x4x2_t multiply_16(int16x8_t a0, int16x8_t b0, int16x8_t a1, int16x8_t b1)
{
    const int32x4_t lo = vmull_s16(vget_low_s16(a0), vget_low_s16(b0));
    const int32x4_t hi = vmull_high_s16(a0, b0);
    return (int32x4x2_t) { {
        vmlal_s16(lo, vget_low_s16(a1), vget_low_s16(b1)),
        vmlal_high_s16(hi, a1, b1),
    } };
}

/* Columns j to j + 7 of row i, samples of `bits` bits in 16, into buf.tmp */
static FORCE_INLINE void filter_down_16(const VifBuffer *buf, unsigned i, unsigned j, int bits,
                                        const uint16_t *taps, int half)
{
    const ptrdiff_t stride = buf->stride / (ptrdiff_t) sizeof(uint16_t);
    const uint16_t *ref = (const uint16_t *) buf->ref + i * stride + j;
    const uint16_t *dis = (const uint16_t *) buf->dis + i * stride + j;
    const uint64x2_t zero = vdupq_n_u64(0);
    const int64x2_t centre = vdupq_n_s64(1ll << (2 * bits + 14));  /* 65536 * c * c */

    int32x4x2_t x = { { vdupq_n_s32(0), vdupq_n_s32(0) } }, y = x;
    uint64x2x4_t xx = { { zero, zero, zero, zero } }, yy = xx;
    int64x2x4_t xy = { { centre, centre, centre, centre } };
    for (int t = 0; t <= half; t++) {
        const ptrdiff_t above = (t - half) * stride, below = (half - t) * stride;
        const int16x8_t x0 = load_centred_16(ref + above, bits);
        const int16x8_t y0 = load_centred_16(dis + above, bits);
        const int16x8_t x1 = t < half ? load_centred_16(ref + below, bits) : vdupq_n_s16(0);
        const int16x8_t y1 = t < half ? load_centred_16(dis + below, bits) : vdupq_n_s16(0);
        x.val[0] = vmlaq_n_s32(x.val[0], vaddl_s16(vget_low_s16(x0), vget_low_s16(x1)), taps[t]);
        x.val[1] = vmlaq_n_s32(x.val[1], vaddl_high_s16(x0, x1), taps[t]);
        y.val[0] = vmlaq_n_s32(y.val[0], vaddl_s16(vget_low_s16(y0), vget_low_s16(y1)), taps[t]);
        y.val[1] = vmlaq_n_s32(y.val[1], vaddl_high_s16(y0, y1), taps[t]);
        add_tap_unsigned_64(&xx, multiply_16(x0, x0, x1, x1), taps[t]);
        add_tap_unsigned_64(&yy, multiply_16(y0, y0, y1, y1), taps[t]);
        /* -2^31 is right for the product negated */
        int32x4x2_t negated = multiply_16(x0, y0, x1, y1);
        negated.val[0] = vnegq_s32(negated.val[0]);
        negated.val[1] = vnegq_s32(negated.val[1]);
        subtract_tap_64(&xy, negated, taps[t]);
    }
    store_columns_16(buf, j, bits, x.val[0], y.val[0],
                     xx.val[0], xx.val[1], yy.val[0], yy.val[1], xy.val[0], xy.val[1]);
    store_columns_16(buf, j + 4, bits, x.val[1], y.val[1],
                     xx.val[2], xx.val[3], yy.val[2], yy.val[3], xy.val[2], xy.val[3]);
}

/* -------------------------- Filtering across -------------------------- */

/* sum(taps * v) */
static FORCE_INLINE uint32x4_t filter_means_across(const uint32_t *v, const uint16_t *taps, int half)
{
    uint32x4_t sum = vmulq_n_u32(vld1q_u32(v), taps[half]);
    for (int t = 0; t < half; t++) {
        const uint32x4_t a = vld1q_u32(v - half + t);
        const uint32x4_t b = vld1q_u32(v + half - t);
        sum = vmlaq_n_u32(sum, vaddq_u32(a, b), taps[t]);
    }
    return sum;
}

/*
 * (sum(taps * v) + 32768) >> 16, where v is 65536 * the mean, whose filtered sum
 * is `means`, + rest[] - 2^30 - 2^15 (see store_columns)
 */
static FORCE_INLINE uint32x4_t filter_squares_across(const uint32_t *rest, uint32x4_t means, const uint16_t *taps, int half)
{
    const uint32x4_t middle = vld1q_u32(rest);
    uint64x2_t sumLo = vmull_n_u32(vget_low_u32(middle), taps[half]);
    uint64x2_t sumHi = vmull_high_n_u32(middle, taps[half]);
    for (int t = 0; t < half; t++) {
        const uint32x4_t a = vld1q_u32(rest - half + t);
        const uint32x4_t b = vld1q_u32(rest + half - t);
        const uint32x4_t both = vaddq_u32(a, b);
        sumLo = vmlal_n_u32(sumLo, vget_low_u32(both), taps[t]);
        sumHi = vmlal_high_n_u32(sumHi, both, taps[t]);
    }
    const uint32x4_t sum = vrshrn_high_n_u64(vrshrn_n_u64(sumLo, 16), sumHi, 16);
    return vsubq_u32(vaddq_u32(means, sum), vdupq_n_u32((1 << 30) + (1 << 15)));
}

/* (sum(taps * v) + 32768) >> 16 */
static FORCE_INLINE uint32x4_t filter_products_across(const uint32_t *v, const uint16_t *taps, int half)
{
    const uint32x4_t middle = vld1q_u32(v);
    uint64x2_t sumLo = vmull_n_u32(vget_low_u32(middle), taps[half]);
    uint64x2_t sumHi = vmull_high_n_u32(middle, taps[half]);
    for (int t = 0; t < half; t++) {
        const uint32x4_t a = vld1q_u32(v - half + t);
        const uint32x4_t b = vld1q_u32(v + half - t);
        sumLo = vmlal_n_u32(sumLo, vget_low_u32(a), taps[t]);
        sumHi = vmlal_high_n_u32(sumHi, a, taps[t]);
        sumLo = vmlal_n_u32(sumLo, vget_low_u32(b), taps[t]);
        sumHi = vmlal_high_n_u32(sumHi, b, taps[t]);
    }
    return vrshrn_high_n_u64(vrshrn_n_u64(sumLo, 16), sumHi, 16);
}

/* square - ((a * b + 2^31) >> 32) */
static FORCE_INLINE int32x4_t subtract_means(uint32x4_t square, uint32x4_t a, uint32x4_t b)
{
    const uint64x2_t lo = vmull_u32(vget_low_u32(a), vget_low_u32(b));
    const uint64x2_t hi = vmull_high_u32(a, b);
    return vreinterpretq_s32_u32(vsubq_u32(square, vrshrn_high_n_u64(vrshrn_n_u64(lo, 32), hi, 32)));
}

/* ---------------------------- The statistic ---------------------------- */

typedef struct {
    int64_t num_log[2], den_log, flat_dis, flat_count;
} Sums;

/* The sum of log2_32() (integer_vif.h) of four numbers */
static FORCE_INLINE int64_t sum_log2(const uint16_t *log2_table, uint32x4_t x)
{
    const int32x4_t zeros = vreinterpretq_s32_u32(vclzq_u32(x));
    const uint16x4_t top_bits = vshrn_n_u32(vshlq_u32(x, zeros), 16);
    const uint64_t i = vget_lane_u64(vreinterpret_u64_u16(top_bits), 0);
    const int found = log2_table[i & 0xffff] + log2_table[i >> 16 & 0xffff] +
                      log2_table[i >> 32 & 0xffff] + log2_table[i >> 48];
    return found + 2048 * (4 * 16 - vaddvq_s32(zeros));
}

static FORCE_INLINE float64x2_t low_to_double(int32x4_t x)
{
    return vcvtq_f64_s64(vmovl_s32(vget_low_s32(x)));
}

static FORCE_INLINE float64x2_t high_to_double(int32x4_t x)
{
    return vcvtq_f64_s64(vmovl_high_s32(x));
}

/* Towards 0; negative numbers to 0 */
static FORCE_INLINE uint32x4_t truncate(float64x2_t lo, float64x2_t hi)
{
    return vuzp1q_u32(vreinterpretq_u32_u64(vcvtq_u64_f64(lo)), vreinterpretq_u32_u64(vcvtq_u64_f64(hi)));
}

/*
 * Adds 4 pixels, those where `inside` is set, to the sums; the comments in
 * vif_statistic_8 explain the formulas. The numerator's logarithm is all that
 * depends on the gain limit. A pixel that a sum does not concern adds the
 * logarithm of sigma_nsq to it, less the same.
 *
 * The expressions with doubles are written with operators, not intrinsics, for
 * the compiler to fuse a multiplication and a subtraction here if, and only if,
 * it does so in vif_statistic_8.
 */
static FORCE_INLINE void add_pixels(Sums *sums, const uint16_t *log2_table, const double *gain_limits, int n_limits,
                                    uint32x4_t inside, int32x4_t sigma1_sq, int32x4_t sigma2_sq, int32x4_t sigma12)
{
    const int32x4_t zero = vdupq_n_s32(0);
    const uint32x4_t sigma_nsq = vdupq_n_u32(65536 << 1);
    sigma2_sq = vmaxq_s32(sigma2_sq, zero);

    const uint32x4_t textured = vandq_u32(inside, vcgeq_s32(sigma1_sq, vreinterpretq_s32_u32(sigma_nsq)));
    const uint32x4_t flat = vbicq_u32(inside, textured);
    sums->flat_count -= vaddvq_s32(vreinterpretq_s32_u32(flat));
    sums->flat_dis += vaddlvq_u32(vandq_u32(flat, vreinterpretq_u32_s32(sigma2_sq)));
    if (!vmaxvq_u32(textured)) return;

    const uint32x4_t den = vaddq_u32(sigma_nsq, vandq_u32(textured, vreinterpretq_u32_s32(sigma1_sq)));
    sums->den_log += sum_log2(log2_table, den) - 4 * 2048 * 17;

    const uint32x4_t related = vandq_u32(textured, vcgtq_s32(vminq_s32(sigma12, sigma2_sq), zero));
    const float64x2_t eps = vdupq_n_f64(65536 * 1.0e-10);
    const float64x2_t s1Lo = low_to_double(sigma1_sq), s12Lo = low_to_double(sigma12);
    const float64x2_t s1Hi = high_to_double(sigma1_sq), s12Hi = high_to_double(sigma12);
    const float64x2_t gLo = s12Lo / (s1Lo + eps);
    const float64x2_t gHi = s12Hi / (s1Hi + eps);
    const uint32x4_t sv_sq = truncate(low_to_double(sigma2_sq) - gLo * s12Lo, high_to_double(sigma2_sq) - gHi * s12Hi);
    const uint32x4_t noise = vaddq_u32(sigma_nsq, vandq_u32(related, sv_sq));
    const int64_t noise_log = sum_log2(log2_table, noise);

    for (int l = 0; l < n_limits; l++) {
        const float64x2_t limit = vdupq_n_f64(gain_limits[l]);
        const float64x2_t gainLo = vminq_f64(gLo, limit);
        const float64x2_t gainHi = vminq_f64(gHi, limit);
        const uint32x4_t signal = truncate(gainLo * gainLo * s1Lo, gainHi * gainHi * s1Hi);
        const uint32x4_t num = vaddq_u32(noise, vandq_u32(related, signal));
        sums->num_log[l] += sum_log2(log2_table, num) - noise_log;
    }
}

/* Adds n <= TILE columns, from column j on, of the row in buf.tmp */
static FORCE_INLINE void add_columns(Sums *sums, const VifPublicState *s, const double *gain_limits, int n_limits,
                                     unsigned j, unsigned n, const uint16_t *taps, int half)
{
    static const uint32_t ones_then_zeros[8] = { ~0u, ~0u, ~0u, ~0u, 0, 0, 0, 0 };
    const VifBuffer *buf = &s->buf;
    int32_t sigma1_sq[TILE], sigma2_sq[TILE], sigma12[TILE];

    for (unsigned k = 0; k < n; k += 4) {
        const uint32x4_t mu1 = filter_means_across(buf->tmp.mu1 + j + k, taps, half);
        const uint32x4_t mu2 = filter_means_across(buf->tmp.mu2 + j + k, taps, half);
        const uint32x4_t xx = filter_squares_across(buf->tmp.ref + j + k, mu1, taps, half);
        const uint32x4_t yy = filter_squares_across(buf->tmp.dis + j + k, mu2, taps, half);
        const uint32x4_t xy = filter_products_across(buf->tmp.ref_dis + j + k, taps, half);
        vst1q_s32(sigma1_sq + k, subtract_means(xx, mu1, mu1));
        vst1q_s32(sigma2_sq + k, subtract_means(yy, mu2, mu2));
        vst1q_s32(sigma12 + k, subtract_means(xy, mu1, mu2));
    }

    for (unsigned k = 0; k < n; k += 4) {
        const uint32x4_t inside = vld1q_u32(ones_then_zeros + 4 - MIN(n - k, 4));
        const int32x4_t s1 = vld1q_s32(sigma1_sq + k);
        const int32x4_t s2 = vld1q_s32(sigma2_sq + k);
        const int32x4_t s12 = vld1q_s32(sigma12 + k);
        add_pixels(sums, s->log2_table, gain_limits, n_limits, inside, s1, s2, s12);
    }
}

/*
 * n_limits numerators, for a gain limit each, and the denominator, of pictures
 * with `bits` bits a sample, in 8 if narrow, else 16. Inlined with a constant
 * scale: that of the filters' width.
 */
static FORCE_INLINE void statistic(VifPublicState *s, const double *gain_limits, int n_limits, float *num, float *den,
                                   unsigned w, unsigned h, int bits, bool narrow, int scale)
{
    const uint16_t *taps = vif_filter1d_table[scale];
    const int half = vif_filter1d_width[scale] / 2;
    const unsigned strip = narrow ? STRIP : STRIP / 2;
    const VifBuffer *buf = &s->buf;
    Sums sums = { 0 };

    for (unsigned left = 0; left < w; left += strip) {
        const unsigned right = MIN(left + strip, w);
        for (unsigned i = 0; i < h; i++) {
            /* across, 8 columns on either side are needed as well */
            for (unsigned j = left ? left - 16 : 0; j < MIN(right + 8, w); j += 16) {
                if (narrow) {
                    filter_down_8(buf, i, j);
                } else {
                    filter_down_16(buf, i, j, bits, taps, half);
                    filter_down_16(buf, i, j + 8, bits, taps, half);
                }
            }
            PADDING_SQ_DATA(*buf, w, half);
            for (unsigned j = left; j < right; j += TILE)
                add_columns(&sums, s, gain_limits, n_limits, j, MIN(right - j, TILE), taps, half);
        }
    }

    for (int l = 0; l < n_limits; l++)
        num[l] = (float) (sums.num_log[l] / 2048.0 + (sums.flat_count - (sums.flat_dis / 16384.0) / 65025.0));
    *den = (float) (sums.den_log / 2048.0 + sums.flat_count);
}

static FORCE_INLINE void statistic_16(VifPublicState *s, const double *gain_limits, int n_limits, float *num, float *den,
                                      unsigned w, unsigned h, int bpc, int scale)
{
    switch (scale) {
    case 0: statistic(s, gain_limits, n_limits, num, den, w, h, bpc, false, 0); break;
    case 1: statistic(s, gain_limits, n_limits, num, den, w, h, 16, false, 1); break;
    case 2: statistic(s, gain_limits, n_limits, num, den, w, h, 16, false, 2); break;
    default: statistic(s, gain_limits, n_limits, num, den, w, h, 16, false, 3); break;
    }
}

void vif_statistic_8_neon(VifPublicState *s, float *num, float *den, unsigned w, unsigned h)
{
    statistic(s, &s->vif_enhn_gain_limit, 1, num, den, w, h, 8, true, 0);
}

void vif_statistic_16_neon(VifPublicState *s, float *num, float *den, unsigned w, unsigned h, int bpc, int scale)
{
    statistic_16(s, &s->vif_enhn_gain_limit, 1, num, den, w, h, bpc, scale);
}

void vif_statistic_8_two_limits_neon(VifPublicState *s, const double gain_limits[2], float num[2], float *den,
                                     unsigned w, unsigned h)
{
    statistic(s, gain_limits, 2, num, den, w, h, 8, true, 0);
}

void vif_statistic_16_two_limits_neon(VifPublicState *s, const double gain_limits[2], float num[2], float *den,
                                      unsigned w, unsigned h, int bpc, int scale)
{
    statistic_16(s, gain_limits, 2, num, den, w, h, bpc, scale);
}
