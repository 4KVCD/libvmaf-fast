#include "feature/integer_adm.h"
#include "feature/barten_csf_tools.h"

#include <arm_neon.h>
#include <stdlib.h>

// Four taps over eight samples each, added to init (modulo 2^32, as the C code's
// sums), as two int32x4_t.
static inline int32x4x2_t adm_dwt_taps_s16(int32x4_t init, int16x8_t s0, int16x8_t s1,
                                          int16x8_t s2, int16x8_t s3, int16x4_t filter)
{
    int32x4x2_t sum;
    sum.val[0] = vmlal_lane_s16(init, vget_low_s16(s0), filter, 0);
    sum.val[1] = vmlal_high_lane_s16(init, s0, filter, 0);
    sum.val[0] = vmlal_lane_s16(sum.val[0], vget_low_s16(s1), filter, 1);
    sum.val[1] = vmlal_high_lane_s16(sum.val[1], s1, filter, 1);
    sum.val[0] = vmlal_lane_s16(sum.val[0], vget_low_s16(s2), filter, 2);
    sum.val[1] = vmlal_high_lane_s16(sum.val[1], s2, filter, 2);
    sum.val[0] = vmlal_lane_s16(sum.val[0], vget_low_s16(s3), filter, 3);
    sum.val[1] = vmlal_high_lane_s16(sum.val[1], s3, filter, 3);
    return sum;
}

// The high halves of the sums (a shift by 16).
static inline int16x8_t adm_high_halves(int32x4x2_t sum)
{
    return vuzp2q_s16(vreinterpretq_s16_s32(sum.val[0]), vreinterpretq_s16_s32(sum.val[1]));
}

// The magnitudes of dwt2_db2_coeffs_lo and dwt2_db2_coeffs_hi, whose signs are
// + + + - and - - + -: so they multiply unsigned samples of 16 bits.
static inline uint16x4_t adm_dwt2_magnitudes(const int16_t filter[4])
{
    return vreinterpret_u16_s16(vabs_s16(vld1_s16(filter)));
}

// a * taps[lane] added to the sum, or subtracted from it.
#define ADM_ADD_TAP(sum, a, taps, lane) do { \
    (sum).val[0] = vmlal_lane_u16((sum).val[0], vget_low_u16(a), taps, lane); \
    (sum).val[1] = vmlal_high_lane_u16((sum).val[1], a, taps, lane); \
} while (0)
#define ADM_SUB_TAP(sum, a, taps, lane) do { \
    (sum).val[0] = vmlsl_lane_u16((sum).val[0], vget_low_u16(a), taps, lane); \
    (sum).val[1] = vmlsl_high_lane_u16((sum).val[1], a, taps, lane); \
} while (0)

// The low halves of the sums shifted right by -shift, as signed ones.
static inline int16x8_t adm_shift_narrow(uint32x4x2_t sum, int32x4_t shift)
{
    const int32x4_t lo = vshlq_s32(vreinterpretq_s32_u32(sum.val[0]), shift);
    const int32x4_t hi = vshlq_s32(vreinterpretq_s32_u32(sum.val[1]), shift);
    return vuzp1q_s16(vreinterpretq_s16_s32(lo), vreinterpretq_s16_s32(hi));
}

// A row's w samples (of 9 to 16 bits) through the vertical low-pass filter and,
// unless hi is NULL, the high-pass filter. The sums start from half a unit, to
// round, less the filter's sum times half the samples' range, as the C code's.
static inline void adm_dwt2_16_vertical(const uint16_t *const src[4], int16_t *lo, int16_t *hi,
                                        int w, int bits)
{
    const uint16x4_t taps_lo = adm_dwt2_magnitudes(dwt2_db2_coeffs_lo);
    const uint16x4_t taps_hi = adm_dwt2_magnitudes(dwt2_db2_coeffs_hi);
    const uint32_t half = 1u << (bits - 1);
    const uint32_t start_lo = half - half * (uint32_t) dwt2_db2_coeffs_lo_sum;
    const uint32_t start_hi = half - half * (uint32_t) dwt2_db2_coeffs_hi_sum;
    const int32x4_t shift = vdupq_n_s32(-bits);
    int j = 0;
    for (; j + 8 <= w; j += 8) {
        const uint16x8_t s0 = vld1q_u16(src[0] + j);
        const uint16x8_t s1 = vld1q_u16(src[1] + j);
        const uint16x8_t s2 = vld1q_u16(src[2] + j);
        const uint16x8_t s3 = vld1q_u16(src[3] + j);
        uint32x4x2_t sum_lo = { { vdupq_n_u32(start_lo), vdupq_n_u32(start_lo) } };
        ADM_ADD_TAP(sum_lo, s0, taps_lo, 0);
        ADM_ADD_TAP(sum_lo, s1, taps_lo, 1);
        ADM_ADD_TAP(sum_lo, s2, taps_lo, 2);
        ADM_SUB_TAP(sum_lo, s3, taps_lo, 3);
        vst1q_s16(lo + j, adm_shift_narrow(sum_lo, shift));
        if (hi) {
            uint32x4x2_t sum_hi = { { vdupq_n_u32(start_hi), vdupq_n_u32(start_hi) } };
            ADM_SUB_TAP(sum_hi, s0, taps_hi, 0);
            ADM_SUB_TAP(sum_hi, s1, taps_hi, 1);
            ADM_ADD_TAP(sum_hi, s2, taps_hi, 2);
            ADM_SUB_TAP(sum_hi, s3, taps_hi, 3);
            vst1q_s16(hi + j, adm_shift_narrow(sum_hi, shift));
        }
    }
    for (; j < w; ++j) {
        uint32_t sum_lo = start_lo, sum_hi = start_hi;
        for (int k = 0; k < 4; ++k) {
            sum_lo += (uint32_t) dwt2_db2_coeffs_lo[k] * src[k][j];
            sum_hi += (uint32_t) dwt2_db2_coeffs_hi[k] * src[k][j];
        }
        lo[j] = (int16_t) ((int32_t) sum_lo >> bits);
        if (hi)
            hi[j] = (int16_t) ((int32_t) sum_hi >> bits);
    }
}

// Output j of adm_dwt2_horizontal, from the samples ind_x names (mirrored at
// the row's ends).
static inline void adm_dwt2_column(const int16_t *in, int16_t *lo, int16_t *hi, int j,
                                   int *const ind_x[4])
{
    int32_t sum_lo = 32768, sum_hi = 32768;
    for (int k = 0; k < 4; ++k) {
        sum_lo += dwt2_db2_coeffs_lo[k] * in[ind_x[k][j]];
        sum_hi += dwt2_db2_coeffs_hi[k] * in[ind_x[k][j]];
    }
    lo[j] = (int16_t) (sum_lo >> 16);
    if (hi)
        hi[j] = (int16_t) (sum_hi >> 16);
}

// A filtered row of w samples through the horizontal low-pass filter and,
// unless hi is NULL, the high-pass filter: output j from samples 2 j - 1 to
// 2 j + 2.
static inline void adm_dwt2_horizontal(const int16_t *in, int16_t *lo, int16_t *hi, int w,
                                       int *const ind_x[4])
{
    const int16x4_t taps_lo = vld1_s16(dwt2_db2_coeffs_lo), taps_hi = vld1_s16(dwt2_db2_coeffs_hi);
    const int32x4_t round = vdupq_n_s32(32768);
    adm_dwt2_column(in, lo, hi, 0, ind_x);
    int j = 1;
    for (; 2 * j + 17 <= w; j += 8) {
        const int16x8x2_t s01 = vld2q_s16(in + 2 * j - 1);
        const int16x8x2_t s23 = vld2q_s16(in + 2 * j + 1);
        vst1q_s16(lo + j, adm_high_halves(adm_dwt_taps_s16(round, s01.val[0], s01.val[1],
                                                           s23.val[0], s23.val[1], taps_lo)));
        if (hi)
            vst1q_s16(hi + j, adm_high_halves(adm_dwt_taps_s16(round, s01.val[0], s01.val[1],
                                                               s23.val[0], s23.val[1], taps_hi)));
    }
    for (; j < (w + 1) / 2; ++j)
        adm_dwt2_column(in, lo, hi, j, ind_x);
}

static inline int16x8_t adm_samples_u8(const uint8_t *at)
{
    return vreinterpretq_s16_u16(vmovl_u8(vld1_u8(at)));
}

// As adm_dwt2_16_vertical, for samples of 8 bits.
static inline void adm_dwt2_8_vertical(const uint8_t *const src[4], int16_t *lo, int16_t *hi, int w)
{
    const int16x4_t taps_lo = vld1_s16(dwt2_db2_coeffs_lo), taps_hi = vld1_s16(dwt2_db2_coeffs_hi);
    const int32_t start_lo = 128 - 128 * dwt2_db2_coeffs_lo_sum, start_hi = 128 - 128 * dwt2_db2_coeffs_hi_sum;
    const int32x4_t from_lo = vdupq_n_s32(start_lo), from_hi = vdupq_n_s32(start_hi);
    int j = 0;
    for (; j + 8 <= w; j += 8) {
        const int16x8_t s0 = adm_samples_u8(src[0] + j);
        const int16x8_t s1 = adm_samples_u8(src[1] + j);
        const int16x8_t s2 = adm_samples_u8(src[2] + j);
        const int16x8_t s3 = adm_samples_u8(src[3] + j);
        const int32x4x2_t sum_lo = adm_dwt_taps_s16(from_lo, s0, s1, s2, s3, taps_lo);
        vst1q_s16(lo + j, vshrn_high_n_s32(vshrn_n_s32(sum_lo.val[0], 8), sum_lo.val[1], 8));
        if (hi) {
            const int32x4x2_t sum_hi = adm_dwt_taps_s16(from_hi, s0, s1, s2, s3, taps_hi);
            vst1q_s16(hi + j, vshrn_high_n_s32(vshrn_n_s32(sum_hi.val[0], 8), sum_hi.val[1], 8));
        }
    }
    for (; j < w; ++j) {
        int32_t sum_lo = start_lo, sum_hi = start_hi;
        for (int k = 0; k < 4; ++k) {
            sum_lo += dwt2_db2_coeffs_lo[k] * src[k][j];
            sum_hi += dwt2_db2_coeffs_hi[k] * src[k][j];
        }
        lo[j] = (int16_t) (sum_lo >> 8);
        if (hi)
            hi[j] = (int16_t) (sum_hi >> 8);
    }
}

static inline void adm_dwt2_8_rows(const uint8_t *src, AdmBuffer *buf, int row, int src_stride,
                                   const uint8_t *rows[4])
{
    for (int k = 0; k < 4; ++k)
        rows[k] = src + (ptrdiff_t) buf->ind_y[k][row] * src_stride;
}

static inline void adm_dwt2_16_rows(const uint16_t *src, AdmBuffer *buf, int row, int src_stride,
                                    const uint16_t *rows[4])
{
    for (int k = 0; k < 4; ++k)
        rows[k] = src + (ptrdiff_t) buf->ind_y[k][row] * src_stride;
}

// A row's two vertical results into its four bands.
static inline void adm_dwt2_bands(const int16_t *lo, const int16_t *hi, const adm_dwt_band_t *dst,
                                  ptrdiff_t at, int w, int *const ind_x[4])
{
    adm_dwt2_horizontal(lo, dst->band_a + at, dst->band_v + at, w, ind_x);
    adm_dwt2_horizontal(hi, dst->band_h + at, dst->band_d + at, w, ind_x);
}

void adm_dwt2_8_neon(const uint8_t *src, const adm_dwt_band_t *dst, AdmBuffer *buf,
                     int w, int h, int src_stride, int dst_stride)
{
    int16_t *const lo = (int16_t *) buf->tmp_ref, *const hi = lo + w;
    for (int i = 0; i < (h + 1) / 2; ++i) {
        const uint8_t *rows[4];
        adm_dwt2_8_rows(src, buf, i, src_stride, rows);
        adm_dwt2_8_vertical(rows, lo, hi, w);
        adm_dwt2_bands(lo, hi, dst, (ptrdiff_t) i * dst_stride, w, buf->ind_x);
    }
}

void adm_dwt2_16_neon(const uint16_t *src, const adm_dwt_band_t *dst, AdmBuffer *buf,
                      int w, int h, int src_stride, int dst_stride, int inp_size_bits)
{
    int16_t *const lo = (int16_t *) buf->tmp_ref, *const hi = lo + w;
    for (int i = 0; i < (h + 1) / 2; ++i) {
        const uint16_t *rows[4];
        adm_dwt2_16_rows(src, buf, i, src_stride, rows);
        adm_dwt2_16_vertical(rows, lo, hi, w, inp_size_bits);
        adm_dwt2_bands(lo, hi, dst, (ptrdiff_t) i * dst_stride, w, buf->ind_x);
    }
}

void adm_dwt2_8_lo_neon(const uint8_t *src, const adm_dwt_band_t *dst, AdmBuffer *buf,
                        int w, int h, int src_stride, int dst_stride)
{
    int16_t *const lo = (int16_t *) buf->tmp_ref;
    for (int i = 0; i < (h + 1) / 2; ++i) {
        const uint8_t *rows[4];
        adm_dwt2_8_rows(src, buf, i, src_stride, rows);
        adm_dwt2_8_vertical(rows, lo, NULL, w);
        adm_dwt2_horizontal(lo, dst->band_a + (ptrdiff_t) i * dst_stride, NULL, w, buf->ind_x);
    }
}

void adm_dwt2_16_lo_neon(const uint16_t *src, const adm_dwt_band_t *dst, AdmBuffer *buf,
                         int w, int h, int src_stride, int dst_stride, int inp_size_bits)
{
    int16_t *const lo = (int16_t *) buf->tmp_ref;
    for (int i = 0; i < (h + 1) / 2; ++i) {
        const uint16_t *rows[4];
        adm_dwt2_16_rows(src, buf, i, src_stride, rows);
        adm_dwt2_16_vertical(rows, lo, NULL, w, inp_size_bits);
        adm_dwt2_horizontal(lo, dst->band_a + (ptrdiff_t) i * dst_stride, NULL, w, buf->ind_x);
    }
}

// The part of a w x h band that the contrast masking reads: the columns and rows
// within the borders the score leaves out, and one more on each side for its filter.
static void adm_region(int w, int h, int *left, int *top, int *right, int *bottom)
{
    *left = w * ADM_BORDER_FACTOR - 0.5 - 1;
    *top = h * ADM_BORDER_FACTOR - 0.5 - 1;
    *right = w - *left + 2;
    *bottom = h - *top + 2;
    *left = *left < 0 ? 0 : *left;
    *top = *top < 0 ? 0 : *top;
    *right = *right > w ? w : *right;
    *bottom = *bottom > h ? h : *bottom;
}

// ah * bh + av * bv, rounded to float once, as the C code's. (The wavelet's filters keep
// the coefficients within 22930, and so the sum within 1.1 * 10^9.)
static inline float32x4_t adm_dot_lo_s16(int16x8_t ah, int16x8_t av, int16x8_t bh, int16x8_t bv)
{
    const int32x4_t h = vmull_s16(vget_low_s16(ah), vget_low_s16(bh));
    return vcvtq_f32_s32(vmlal_s16(h, vget_low_s16(av), vget_low_s16(bv)));
}

static inline float32x4_t adm_dot_hi_s16(int16x8_t ah, int16x8_t av, int16x8_t bh, int16x8_t bv)
{
    return vcvtq_f32_s32(vmlal_high_s16(vmull_high_s16(ah, bh), av, bv));
}

// Where two vectors are within a degree: dot >= 0 && dot^2 >= cos_sq * omag * tmag,
// in doubles, as the C code's. (It divides both sides by 2^24, which changes nothing.)
static uint32x4_t adm_exact_angle(float32x4_t dot, float32x4_t omag, float32x4_t tmag, float cos_sq)
{
    const float64x2_t dot_lo = vcvt_f64_f32(vget_low_f32(dot)), dot_hi = vcvt_high_f64_f32(dot);
    const float64x2_t omag_lo = vcvt_f64_f32(vget_low_f32(omag)), omag_hi = vcvt_high_f64_f32(omag);
    const float64x2_t tmag_lo = vcvt_f64_f32(vget_low_f32(tmag)), tmag_hi = vcvt_high_f64_f32(tmag);
    const float64x2_t limit_lo = vmulq_f64(vmulq_n_f64(omag_lo, cos_sq), tmag_lo);
    const float64x2_t limit_hi = vmulq_f64(vmulq_n_f64(omag_hi, cos_sq), tmag_hi);
    const uint64x2_t inside_lo = vcgeq_f64(vmulq_f64(dot_lo, dot_lo), limit_lo);
    const uint64x2_t inside_hi = vcgeq_f64(vmulq_f64(dot_hi, dot_hi), limit_hi);
    return vandq_u32(vcgezq_f32(dot), vuzp1q_u32(vreinterpretq_u32_u64(inside_lo), vreinterpretq_u32_u64(inside_hi)));
}

// The same in floats. close: where the two sides are within 2^-18 of each other, and
// rounding, here three times by up to 2^-24, could decide.
static inline uint32x4_t adm_angle(float32x4_t dot, float32x4_t omag, float32x4_t tmag, float cos_sq,
                                   uint32x4_t *close)
{
    const float32x4_t square = vmulq_f32(dot, dot);
    const float32x4_t limit = vmulq_f32(vmulq_n_f32(omag, cos_sq), tmag);
    *close = vcltq_f32(vabdq_f32(square, limit), vmulq_n_f32(limit, 0x1p-18f));
    return vandq_u32(vcgezq_f32(dot), vcgeq_f32(square, limit));
}

// Where (oh, ov) and (th, tv) are within a degree.
static inline uint16x8_t adm_angle_s16(int16x8_t oh, int16x8_t ov, int16x8_t th, int16x8_t tv, float cos_sq)
{
    const float32x4_t dot_lo = adm_dot_lo_s16(oh, ov, th, tv), dot_hi = adm_dot_hi_s16(oh, ov, th, tv);
    const float32x4_t omag_lo = adm_dot_lo_s16(oh, ov, oh, ov), omag_hi = adm_dot_hi_s16(oh, ov, oh, ov);
    const float32x4_t tmag_lo = adm_dot_lo_s16(th, tv, th, tv), tmag_hi = adm_dot_hi_s16(th, tv, th, tv);
    uint32x4_t close_lo, close_hi;
    uint32x4_t angle_lo = adm_angle(dot_lo, omag_lo, tmag_lo, cos_sq, &close_lo);
    uint32x4_t angle_hi = adm_angle(dot_hi, omag_hi, tmag_hi, cos_sq, &close_hi);
    if (vmaxvq_u32(vorrq_u32(close_lo, close_hi))) {
        angle_lo = adm_exact_angle(dot_lo, omag_lo, tmag_lo, cos_sq);
        angle_hi = adm_exact_angle(dot_hi, omag_hi, tmag_hi, cos_sq);
    }
    return vuzp1q_u16(vreinterpretq_u16_u32(angle_lo), vreinterpretq_u16_u32(angle_hi));
}

// The part of dis that orig (the eight from ref on) explains, times gain, but not
// beyond dis. most: the smallest magnitude whose product with the gain passes 2^15.
static inline int16x8_t adm_decouple_band(const int16_t *ref, int16x8_t orig, int16x8_t dis,
                                          int16x8_t gain, uint16x8_t most, const int32_t *lookup)
{
    // 2^30 / orig, or 0 where that is 0.
    const int32_t inverse[8] = { lookup[ref[0] + 32768], lookup[ref[1] + 32768],
                                 lookup[ref[2] + 32768], lookup[ref[3] + 32768],
                                 lookup[ref[4] + 32768], lookup[ref[5] + 32768],
                                 lookup[ref[6] + 32768], lookup[ref[7] + 32768] };
    // The quotient times 2^15, rounded, from 0 to 2^16 - 1: from 2^15 (the sign bit) on
    // orig explains it all.
    const int32x4_t lo = vqrdmulhq_s32(vld1q_s32(inverse), vshll_n_s16(vget_low_s16(dis), 16));
    const int32x4_t hi = vqrdmulhq_s32(vld1q_s32(inverse + 4), vshll_high_n_s16(dis, 16));
    const int16x8_t ratio = vreinterpretq_s16_u16(vqmovun_high_s32(vqmovun_s32(lo), hi));
    const int16x8_t rst = vbslq_s16(vcltzq_s16(ratio), orig, vqrdmulhq_s16(orig, ratio));
    // rst is 0 or has the sign of dis, and its magnitude is no larger: only a gain above
    // 1 passes dis. Stopped at most, the product fits 16 bits and still passes any dis.
    const uint16x8_t part = vminq_u16(vreinterpretq_u16_s16(vabsq_s16(rst)), most);
    const uint16x8_t product = vmulq_u16(part, vreinterpretq_u16_s16(gain));
    const uint16x8_t beyond = vcgtq_u16(product, vreinterpretq_u16_s16(vabsq_s16(dis)));
    return vbslq_s16(beyond, dis, vmulq_s16(rst, gain));
}

void adm_decouple_neon(AdmBuffer *buf, int w, int h, int stride,
                       double adm_enhn_gain_limit, int32_t *adm_div_lookup)
{
    int left, top, right, bottom;
    adm_region(w, h, &left, &top, &right, &bottom);
    // (Up to there the gain, and most times it, fit 16 bits.)
    if (right - left < 8 || !(adm_enhn_gain_limit >= 1 && adm_enhn_gain_limit <= INT16_MAX) ||
        adm_enhn_gain_limit != (int) adm_enhn_gain_limit) {
        adm_decouple(buf, w, h, stride, adm_enhn_gain_limit, adm_div_lookup);
        return;
    }
    const float cos_sq = cos(1.0 * M_PI / 180.0) * cos(1.0 * M_PI / 180.0);
    const int limit = (int) adm_enhn_gain_limit;
    const uint16x8_t most = vdupq_n_u16((uint16_t) (32768 / limit + 1));
    for (int i = top; i < bottom; i++) {
        for (int j = left; ; j += 8) {
            if (j > right - 8) j = right - 8;
            const ptrdiff_t off = (ptrdiff_t) i * stride + j;
            const int16x8_t oh = vld1q_s16(buf->ref_dwt2.band_h + off);
            const int16x8_t ov = vld1q_s16(buf->ref_dwt2.band_v + off);
            const int16x8_t od = vld1q_s16(buf->ref_dwt2.band_d + off);
            const int16x8_t th = vld1q_s16(buf->dis_dwt2.band_h + off);
            const int16x8_t tv = vld1q_s16(buf->dis_dwt2.band_v + off);
            const int16x8_t td = vld1q_s16(buf->dis_dwt2.band_d + off);
            int16x8_t gain = vdupq_n_s16(1);
            if (limit > 1)
                gain = vbslq_s16(adm_angle_s16(oh, ov, th, tv, cos_sq), vdupq_n_s16((int16_t) limit), gain);
            const int16x8_t rh = adm_decouple_band(buf->ref_dwt2.band_h + off, oh, th, gain, most, adm_div_lookup);
            const int16x8_t rv = adm_decouple_band(buf->ref_dwt2.band_v + off, ov, tv, gain, most, adm_div_lookup);
            const int16x8_t rd = adm_decouple_band(buf->ref_dwt2.band_d + off, od, td, gain, most, adm_div_lookup);
            vst1q_s16(buf->decouple_r.band_h + off, rh);
            vst1q_s16(buf->decouple_r.band_v + off, rv);
            vst1q_s16(buf->decouple_r.band_d + off, rd);
            vst1q_s16(buf->decouple_a.band_h + off, vsubq_s16(th, rh));
            vst1q_s16(buf->decouple_a.band_v + off, vsubq_s16(tv, rv));
            vst1q_s16(buf->decouple_a.band_d + off, vsubq_s16(td, rd));
            if (j == right - 8) break;
        }
    }
}

static inline float
dwt_quant_step(const struct dwt_model_params *params, int lambda, int theta,
        double adm_norm_view_dist, int adm_ref_display_height)
{
    float r = adm_norm_view_dist * adm_ref_display_height * M_PI / 180.0;

    float temp = log10(pow(2.0, lambda + 1)*params->f0*params->g[theta] / r);
    float Q = 2.0*params->a*pow(10.0, params->k*temp*temp) /
        dwt_7_9_basis_function_amplitudes[lambda][theta];

    return Q;
}

static void adm_csf_factors(int scale, double adm_norm_view_dist,
                            int adm_ref_display_height, int adm_csf_mode,
                            double adm_csf_scale, double adm_csf_diag_scale,
                            float factor[2])
{
    if (adm_csf_mode == ADM_CSF_MODE_BARTEN) {
        factor[0] = barten_csf(scale, adm_norm_view_dist, adm_ref_display_height, DEFAULT_ADM_CSF_LUM, adm_csf_scale);
        factor[1] = barten_csf(scale, adm_norm_view_dist, adm_ref_display_height, DEFAULT_ADM_CSF_LUM, adm_csf_diag_scale);
    } else if (adm_csf_mode == ADM_CSF_MODE_BARTEN_WATSON_BLEND) {
        factor[0] = barten_watson_blend_csf(scale, 0, adm_norm_view_dist, adm_ref_display_height);
        factor[1] = barten_watson_blend_csf(scale, 1, adm_norm_view_dist, adm_ref_display_height);
    } else if (adm_csf_mode == ADM_CSF_MODE_BARTEN_WATSON_BLEND_MAE) {
        factor[0] = barten_watson_blend_csf_mae(scale, 0, adm_norm_view_dist, adm_ref_display_height);
        factor[1] = barten_watson_blend_csf_mae(scale, 1, adm_norm_view_dist, adm_ref_display_height);
    } else {
        factor[0] = 1.0f / dwt_quant_step(&dwt_7_9_YCbCr_threshold[0], scale, 1, adm_norm_view_dist, adm_ref_display_height);
        factor[1] = 1.0f / dwt_quant_step(&dwt_7_9_YCbCr_threshold[0], scale, 2, adm_norm_view_dist, adm_ref_display_height);
    }
}

// |a|^3 of eight coefficients added to four sums.
static inline void adm_add_cubes(uint64x2_t sum[4], int16x8_t a)
{
    const int16x8_t zero = vdupq_n_s16(0);
    const uint32x4_t abs_lo = vreinterpretq_u32_s32(vabdl_s16(vget_low_s16(a), vget_low_s16(zero)));
    const uint32x4_t abs_hi = vreinterpretq_u32_s32(vabdl_high_s16(a, zero));
    const uint32x4_t square_lo = vreinterpretq_u32_s32(vmull_s16(vget_low_s16(a), vget_low_s16(a)));
    const uint32x4_t square_hi = vreinterpretq_u32_s32(vmull_high_s16(a, a));
    sum[0] = vmlal_u32(sum[0], vget_low_u32(square_lo), vget_low_u32(abs_lo));
    sum[1] = vmlal_high_u32(sum[1], square_lo, abs_lo);
    sum[2] = vmlal_u32(sum[2], vget_low_u32(square_hi), vget_low_u32(abs_hi));
    sum[3] = vmlal_high_u32(sum[3], square_hi, abs_hi);
}

// The sum of |row[j]|^3 for j from left to right - 1. Sixteen at a time into
// eight sums, so that no multiply-add waits for the one before it.
static inline uint64_t adm_cubes(const int16_t *row, int left, int right)
{
    uint64x2_t sum[8];
    for (int k = 0; k < 8; ++k)
        sum[k] = vdupq_n_u64(0);
    int j = left;
    for (; j + 16 <= right; j += 16) {
        adm_add_cubes(sum, vld1q_s16(row + j));
        adm_add_cubes(sum + 4, vld1q_s16(row + j + 8));
    }
    for (int k = 1; k < 8; ++k)
        sum[0] = vaddq_u64(sum[0], sum[k]);
    uint64_t total = vaddvq_u64(sum[0]);
    for (; j < right; ++j) {
        const uint64_t a = (uint64_t) abs(row[j]);
        total += a * a * a;
    }
    return total;
}

float adm_csf_den_scale_neon(const adm_dwt_band_t *src, int w, int h, int src_stride,
                             double adm_norm_view_dist, int adm_ref_display_height,
                             int adm_csf_mode, double adm_csf_scale, double adm_csf_diag_scale,
                             double adm_noise_weight)
{
    float factor[2];
    adm_csf_factors(0, adm_norm_view_dist, adm_ref_display_height, adm_csf_mode,
                    adm_csf_scale, adm_csf_diag_scale, factor);

    // Within the borders the score leaves out.
    const int left = w * ADM_BORDER_FACTOR - 0.5, top = h * ADM_BORDER_FACTOR - 0.5;
    const int right = w - left, bottom = h - top;

    // A row's sum is shifted as far as the picture's size asks for, to fit 64 bits.
    int shift = (int) ceil(log2((bottom - top) * (right - left)) - 20);
    shift = shift > 0 ? shift : 0;
    const uint64_t round = shift > 0 ? 1u << (shift - 1) : 0;

    const int16_t *const bands[3] = { src->band_h, src->band_v, src->band_d };
    const float noise = powf((bottom - top) * (right - left) * adm_noise_weight, 1.0f / 3.0f);
    float den = 0.0f;
    for (int band = 0; band < 3; ++band) {
        uint64_t sum = 0;
        for (int i = top; i < bottom; ++i)
            sum += (adm_cubes(bands[band] + (ptrdiff_t) i * src_stride, left, right) + round) >> shift;
        // The wavelet left 6 bits, 18 once cubed.
        const double cubes = (double) (sum / pow(2, 18 - shift)) * pow(factor[band / 2], 3);
        den += powf(cubes, 1.0f / 3.0f) + noise;
    }
    return den;
}

// src * factor / 2^15, rounded, for a factor of 16 bits. vqrdmulh takes those
// below 2^15, and 2^15 itself gives src.
static inline int16x8_t adm_csf_straight(int16x8_t x, uint16_t factor)
{
    const int16x8_t whole = vdupq_n_s16(factor >> 15 ? -1 : 0);
    return vaddq_s16(vandq_s16(x, whole), vqrdmulhq_n_s16(x, factor & 0x7fff));
}

// (src * factor + 65535) / 2^17: the diagonal band's, with the C code's rounding.
static inline int16x8_t adm_csf_diagonal(int16x8_t x, uint16_t factor)
{
    const int32x4_t round = vdupq_n_s32(65535);
    const int32x4x2_t sum = { {
        vshrq_n_s32(vmlaq_n_s32(round, vmovl_s16(vget_low_s16(x)), factor), 1),
        vshrq_n_s32(vmlaq_n_s32(round, vmovl_high_s16(x), factor), 1),
    } };
    return adm_high_halves(sum);
}

// dst = src weighted, flt = |dst| / 30 in its own fixed point: |dst| * 4369 / 2^12,
// rounded, which is |dst| + |dst| * 2184 / 2^15. (The absolute difference from 0
// is for |dst| = 2^15, negative as a signed number.)
static inline void adm_csf_row(const int16_t *src, int16_t *dst, int16_t *flt, int left, int right,
                               uint16_t factor, bool diagonal)
{
    for (int j = left; ; j += 8) {
        if (j > right - 8) j = right - 8;
        const int16x8_t x = vld1q_s16(src + j);
        const int16x8_t y = diagonal ? adm_csf_diagonal(x, factor) : adm_csf_straight(x, factor);
        vst1q_s16(dst + j, y);
        const int16x8_t a = vabsq_s16(y);
        vst1q_s16(flt + j, vabaq_s16(a, vqrdmulhq_n_s16(a, 2184), vdupq_n_s16(0)));
        if (j == right - 8) break;
    }
}

void adm_csf_neon(AdmBuffer *buf, int w, int h, int stride, double adm_norm_view_dist,
                  int adm_ref_display_height, int adm_csf_mode, double adm_csf_scale,
                  double adm_csf_diag_scale, bool measure_aim)
{
    int left, top, right, bottom;
    adm_region(w, h, &left, &top, &right, &bottom);
    // The factors times 2^21 and 2^23, and the C code's constants for the default ones.
    double fixed[2] = { 36453, 49417 };
    if (adm_csf_mode != ADM_CSF_MODE_WATSON97 ||
        fabs(adm_norm_view_dist * adm_ref_display_height - DEFAULT_ADM_NORM_VIEW_DIST * DEFAULT_ADM_REF_DISPLAY_HEIGHT) >= 1.0e-8) {
        float factor[2];
        adm_csf_factors(0, adm_norm_view_dist, adm_ref_display_height, adm_csf_mode,
                        adm_csf_scale, adm_csf_diag_scale, factor);
        fixed[0] = factor[0] * pow(2, 21);
        fixed[1] = factor[1] * pow(2, 23);
    }
    // To the C code: a region narrower than a vector, and factors it has no 16 bits
    // for either: too large (adm_csf_mode 1 without a small adm_csf_scale) or
    // negative (modes 2 and 3 at a distance they have no table for).
    if (right - left < 8 || !(fixed[0] >= 0 && fixed[0] < 65536 && fixed[1] >= 0 && fixed[1] < 65536)) {
        adm_csf(buf, w, h, stride, adm_norm_view_dist, adm_ref_display_height, adm_csf_mode,
                adm_csf_scale, adm_csf_diag_scale, measure_aim);
        return;
    }
    const uint16_t straight = fixed[0], diagonal = fixed[1];

    const adm_dwt_band_t *const src = measure_aim ? &buf->decouple_r : &buf->decouple_a;
    const adm_dwt_band_t *const dst = measure_aim ? &buf->csf_f : &buf->csf_a;
    const adm_dwt_band_t *const flt = measure_aim ? &buf->csf_a : &buf->csf_f;
    for (int i = top; i < bottom; ++i) {
        const ptrdiff_t row = (ptrdiff_t) i * stride;
        adm_csf_row(src->band_h + row, dst->band_h + row, flt->band_h + row, left, right, straight, false);
        adm_csf_row(src->band_v + row, dst->band_v + row, flt->band_v + row, left, right, straight, false);
        adm_csf_row(src->band_d + row, dst->band_d + row, flt->band_d + row, left, right, diagonal, true);
    }
}

// x * factor / 2^28, rounded: vqrdmulh takes the factor's lower 28 bits times 8, and
// each 2^28 gives x.
static inline int32x4_t adm_weighted(int32x4_t x, uint32_t factor)
{
    return vmlaq_n_s32(vqrdmulhq_n_s32(x, (factor << 3) & INT32_MAX), x, factor >> 28);
}

// |x| * factor / 2^32 with the C code's rounding term, which is -2^31: the doubled
// product's high half, less one, halved.
static inline int32x4_t i4_adm_fraction(int32x4_t x, int32_t factor)
{
    return vhsubq_s32(vqdmulhq_n_s32(vabsq_s32(x), factor), vdupq_n_s32(1));
}

// dst = src, weighted. flt = |dst| / 30 in its own fixed point.
static inline void i4_adm_csf_row(const int32_t *src, int32_t *dst, int32_t *flt,
                                  int left, int right, uint32_t factor)
{
    for (int j = left; ; j += 4) {
        if (j > right - 4) j = right - 4;
        const int32x4_t y = adm_weighted(vld1q_s32(src + j), factor);
        vst1q_s32(dst + j, y);
        vst1q_s32(flt + j, i4_adm_fraction(y, 143165577));
        if (j == right - 4) break;
    }
}

void i4_adm_csf_neon(AdmBuffer *buf, int scale, int w, int h, int stride, double adm_norm_view_dist,
                     int adm_ref_display_height, int adm_csf_mode, double adm_csf_scale,
                     double adm_csf_diag_scale, bool measure_aim)
{
    int left, top, right, bottom;
    adm_region(w, h, &left, &top, &right, &bottom);
    if (right - left < 4) {
        i4_adm_csf(buf, scale, w, h, stride, adm_norm_view_dist, adm_ref_display_height, adm_csf_mode,
                   adm_csf_scale, adm_csf_diag_scale, measure_aim);
        return;
    }
    float factor[2];
    adm_csf_factors(scale, adm_norm_view_dist, adm_ref_display_height, adm_csf_mode,
                    adm_csf_scale, adm_csf_diag_scale, factor);
    const uint32_t fixed[2] = { (uint32_t) (factor[0] * pow(2, 32)), (uint32_t) (factor[1] * pow(2, 32)) };

    const i4_adm_dwt_band_t *const src = measure_aim ? &buf->i4_decouple_r : &buf->i4_decouple_a;
    const i4_adm_dwt_band_t *const dst = measure_aim ? &buf->i4_csf_f : &buf->i4_csf_a;
    const i4_adm_dwt_band_t *const flt = measure_aim ? &buf->i4_csf_a : &buf->i4_csf_f;
    for (int i = top; i < bottom; ++i) {
        const ptrdiff_t row = (ptrdiff_t) i * stride;
        i4_adm_csf_row(src->band_h + row, dst->band_h + row, flt->band_h + row, left, right, fixed[0]);
        i4_adm_csf_row(src->band_v + row, dst->band_v + row, flt->band_v + row, left, right, fixed[0]);
        i4_adm_csf_row(src->band_d + row, dst->band_d + row, flt->band_d + row, left, right, fixed[1]);
    }
}

static void adm_cm_sum_row(const adm_dwt_band_t *f, int row, int stride,
                           int left, int right, int32_t *sum)
{
    const int16_t *h = f->band_h + row * stride;
    const int16_t *v = f->band_v + row * stride;
    const int16_t *d = f->band_d + row * stride;
    int j = left;
    for (; j + 4 <= right; j += 4) {
        const int32x4_t hv = vaddl_s16(vld1_s16(h + j), vld1_s16(v + j));
        vst1q_s32(sum + j, vaddw_s16(hv, vld1_s16(d + j)));
    }
    for (; j < right; j++)
        sum[j] = h[j] + v[j] + d[j];
}

// The sums of the eight neighbours of four columns, from those of their own row and of
// all three rows.
static inline int32x4_t adm_cm_neighbours(const int32_t *center, const int32_t *vertical)
{
    const int32x4_t sides = vaddq_s32(vld1q_s32(vertical - 1), vld1q_s32(vertical + 1));
    return vaddq_s32(sides, vsubq_s32(vld1q_s32(vertical), vld1q_s32(center)));
}

// The masking thresholds of eight columns: the neighbours, and a fifteenth of the
// coefficients at a.
static inline int32x4x2_t adm_cm_threshold_neon(const adm_dwt_band_t *a, ptrdiff_t at,
                                                const int32_t *center, const int32_t *vertical)
{
    int32x4_t lo = adm_cm_neighbours(center, vertical), hi = adm_cm_neighbours(center + 4, vertical + 4);
    const int16_t *const bands[3] = { a->band_h, a->band_v, a->band_d };
    for (int band = 0; band < 3; ++band) {
        // |a| * ONE_BY_15 / 2^12, rounded, within 16 bits as the C code's: 2 |a|, and the
        // rest, |a| * 4368 / 2^15. (A magnitude of 2^15 is negative here, and its rest
        // too: vaba adds the rest's magnitude.)
        const int16x8_t x = vabsq_s16(vld1q_s16(bands[band] + at));
        const int16x8_t part = vabaq_s16(vaddq_s16(x, x), vqrdmulhq_n_s16(x, 4368), vdupq_n_s16(0));
        lo = vaddw_s16(lo, vget_low_s16(part));
        hi = vaddw_high_s16(hi, part);
    }
    const int32x4x2_t threshold = { { lo, hi } };
    return threshold;
}

// Four numbers cubed, shifted right by 29 (30 if diagonal) after the square and by
// -shift after the cube, rounded both times, and added to the sum.
static inline int64x2_t adm_cm_cube_neon(int64x2_t sum, int32x4_t x, bool diagonal, int64x2_t shift)
{
    const int64x2_t lo = vmull_s32(vget_low_s32(x), vget_low_s32(x)), hi = vmull_high_s32(x, x);
    const int32x4_t square = diagonal ? vrshrn_high_n_s64(vrshrn_n_s64(lo, 30), hi, 30)
                                      : vrshrn_high_n_s64(vrshrn_n_s64(lo, 29), hi, 29);
    sum = vaddq_s64(sum, vrshlq_s64(vmull_s32(vget_low_s32(square), vget_low_s32(x)), shift));
    return vaddq_s64(sum, vrshlq_s64(vmull_high_s32(square, x), shift));
}

// What eight weighted coefficients have above the threshold, cubed and added to the sum,
// within the mask.
static inline int64x2_t adm_cm_accum_neon(int64x2_t sum, const int16_t *src, int32x4x2_t threshold, uint32x4x2_t mask,
                                          uint16_t factor, bool diagonal, int64x2_t shift)
{
    const uint16x8_t s = vreinterpretq_u16_s16(vabsq_s16(vld1q_s16(src)));
    // (At most 2^15 * (2^16 - 1), so signed.)
    const int32x4_t lo = vreinterpretq_s32_u32(vmull_n_u16(vget_low_u16(s), factor));
    const int32x4_t hi = vreinterpretq_s32_u32(vmull_high_n_u16(s, factor));
    const int32x4_t by = vdupq_n_s32(diagonal ? 12 : 10);
    const int32x4_t above_lo = vmaxq_s32(vsubq_s32(lo, vshlq_s32(threshold.val[0], by)), vdupq_n_s32(0));
    const int32x4_t above_hi = vmaxq_s32(vsubq_s32(hi, vshlq_s32(threshold.val[1], by)), vdupq_n_s32(0));
    sum = adm_cm_cube_neon(sum, vandq_s32(above_lo, vreinterpretq_s32_u32(mask.val[0])), diagonal, shift);
    return adm_cm_cube_neon(sum, vandq_s32(above_hi, vreinterpretq_s32_u32(mask.val[1])), diagonal, shift);
}

// Eight columns' coefficients within the mask, added to the sums of the bands.
static inline void adm_cm_block(int64x2_t sum[3], const adm_dwt_band_t *src, ptrdiff_t off, int32x4x2_t threshold,
                                uint32x4x2_t mask, const uint16_t factor[3], int64x2_t by_hv, int64x2_t by_d)
{
    sum[0] = adm_cm_accum_neon(sum[0], src->band_h + off, threshold, mask, factor[0], false, by_hv);
    sum[1] = adm_cm_accum_neon(sum[1], src->band_v + off, threshold, mask, factor[1], false, by_hv);
    sum[2] = adm_cm_accum_neon(sum[2], src->band_d + off, threshold, mask, factor[2], true, by_d);
}

float adm_cm_neon(AdmBuffer *buf, int w, int h, int src_stride, int csf_a_stride,
                  double adm_norm_view_dist, int adm_ref_display_height,
                  int adm_csf_mode, double adm_csf_scale, double adm_csf_diag_scale,
                  double adm_noise_weight, bool measure_aim)
{
    const int left = w * ADM_BORDER_FACTOR - 0.5;
    const int top = h * ADM_BORDER_FACTOR - 0.5;
    const int right = w - left, bottom = h - top;
    if (w < 32 || left < 1 || top < 1 || right >= w || bottom >= h)
        goto scalar;

    const adm_dwt_band_t *src = measure_aim ? &buf->decouple_a : &buf->decouple_r;
    const adm_dwt_band_t *a = measure_aim ? &buf->csf_f : &buf->csf_a;
    const adm_dwt_band_t *f = measure_aim ? &buf->csf_a : &buf->csf_f;
    float factor[2];
    adm_csf_factors(0, adm_norm_view_dist, adm_ref_display_height, adm_csf_mode,
                    adm_csf_scale, adm_csf_diag_scale, factor);
    const float rfactor1[3] = { factor[0], factor[0], factor[1] };

    uint16_t i_rfactor[3];
    if (fabs(adm_norm_view_dist * adm_ref_display_height - DEFAULT_ADM_NORM_VIEW_DIST * DEFAULT_ADM_REF_DISPLAY_HEIGHT) < 1.0e-8 &&
        adm_csf_mode == ADM_CSF_MODE_WATSON97) {
        i_rfactor[0] = 36453;
        i_rfactor[1] = 36453;
        i_rfactor[2] = 49417;
    }
    else {
        const double pow2_21 = pow(2, 21);
        const double pow2_23 = pow(2, 23);
        if (!(rfactor1[0] * pow2_21 >= 0 && rfactor1[0] * pow2_21 < 65536 &&
              rfactor1[2] * pow2_23 >= 0 && rfactor1[2] * pow2_23 < 65536))
            goto scalar;
        i_rfactor[0] = (uint16_t) (rfactor1[0] * pow2_21);
        i_rfactor[1] = (uint16_t) (rfactor1[1] * pow2_21);
        i_rfactor[2] = (uint16_t) (rfactor1[2] * pow2_23);
    }

    const int shift_hv = (int)ceil(log2(w) - 4);
    const int shift_d = (int)ceil(log2(w) - 3);
    const int shift_inner = (int)ceil(log2(h));
    const int64_t round_inner = (uint32_t)pow(2, shift_inner - 1);
    const int64x2_t by_hv = vdupq_n_s64(-shift_hv), by_d = vdupq_n_s64(-shift_d);
    // (More than eight columns, as w is 32 or more.) The last eight can overlap the ones
    // before, whose columns then do not count again.
    const int last = right - 8, counted = (left - right) & 7;
    const uint32x4x2_t all = { { vdupq_n_u32(UINT32_MAX), vdupq_n_u32(UINT32_MAX) } };
    const int32x4_t lanes_lo = { 0, 1, 2, 3 }, lanes_hi = { 4, 5, 6, 7 };
    const uint32x4x2_t rest = { { vcgeq_s32(lanes_lo, vdupq_n_s32(counted)), vcgeq_s32(lanes_hi, vdupq_n_s32(counted)) } };
    int64_t accum_h = 0, accum_v = 0, accum_d = 0;

    /* DWT scratch is free until the next scale. */
    int32_t *tmp = buf->tmp_ref;
    int32_t *rows[3] = { tmp, tmp + w, tmp + 2 * w };
    int32_t *vertical = tmp + 3 * w;
    adm_cm_sum_row(f, top - 1, csf_a_stride, left - 1, right + 1, rows[(top - 1) % 3]);
    adm_cm_sum_row(f, top, csf_a_stride, left - 1, right + 1, rows[top % 3]);
    for (int i = top; i < bottom; i++) {
        const int32_t *prev = rows[(i - 1) % 3];
        const int32_t *center = rows[i % 3];
        int32_t *next = rows[(i + 1) % 3];
        adm_cm_sum_row(f, i + 1, csf_a_stride, left - 1, right + 1, next);
        int j = left - 1;
        for (; j + 4 <= right + 1; j += 4) {
            int32x4_t sum = vaddq_s32(vld1q_s32(prev + j), vld1q_s32(center + j));
            vst1q_s32(vertical + j, vaddq_s32(sum, vld1q_s32(next + j)));
        }
        for (; j <= right; j++)
            vertical[j] = prev[j] + center[j] + next[j];
        const ptrdiff_t at = (ptrdiff_t) i * csf_a_stride, off = (ptrdiff_t) i * src_stride;
        int64x2_t inner[3] = { vdupq_n_s64(0), vdupq_n_s64(0), vdupq_n_s64(0) };
        for (int col = left; col < last; col += 8) {
            const int32x4x2_t threshold = adm_cm_threshold_neon(a, at + col, center + col, vertical + col);
            adm_cm_block(inner, src, off + col, threshold, all, i_rfactor, by_hv, by_d);
        }
        const int32x4x2_t threshold = adm_cm_threshold_neon(a, at + last, center + last, vertical + last);
        adm_cm_block(inner, src, off + last, threshold, rest, i_rfactor, by_hv, by_d);
        /* The scalar path rounds once per row. */
        accum_h += (vaddvq_s64(inner[0]) + round_inner) >> shift_inner;
        accum_v += (vaddvq_s64(inner[1]) + round_inner) >> shift_inner;
        accum_d += (vaddvq_s64(inner[2]) + round_inner) >> shift_inner;
    }
    const float fh = (float)(accum_h / pow(2, 52 - shift_hv - shift_inner));
    const float fv = (float)(accum_v / pow(2, 52 - shift_hv - shift_inner));
    const float fd = (float)(accum_d / pow(2, 57 - shift_d - shift_inner));
    const float noise = powf((bottom - top) * (right - left) * adm_noise_weight, 1.0f / 3.0f);
    const float nh = powf(fh, 1.0f / 3.0f) + noise;
    const float nv = powf(fv, 1.0f / 3.0f) + noise;
    const float nd = powf(fd, 1.0f / 3.0f) + noise;
    return nh + nv + nd;

scalar:
    return adm_cm(buf, w, h, src_stride, csf_a_stride, adm_norm_view_dist,
                  adm_ref_display_height, adm_csf_mode, adm_csf_scale,
                  adm_csf_diag_scale, adm_noise_weight, measure_aim);
}

static inline int32x4_t adm_dwt_filter_neon(int32x4_t s0, int32x4_t s1,
                                          int32x4_t s2, int32x4_t s3,
                                          const int16_t *filter, int shift)
{
    if (!shift) {
        int32x4_t sum = vmulq_n_s32(s0, filter[0]);
        sum = vmlaq_n_s32(sum, s1, filter[1]);
        sum = vmlaq_n_s32(sum, s2, filter[2]);
        return vmlaq_n_s32(sum, s3, filter[3]);
    }
    int64x2_t lo = vmull_n_s32(vget_low_s32(s0), filter[0]);
    int64x2_t hi = vmull_n_s32(vget_high_s32(s0), filter[0]);
    lo = vmlal_n_s32(lo, vget_low_s32(s1), filter[1]);
    hi = vmlal_n_s32(hi, vget_high_s32(s1), filter[1]);
    lo = vmlal_n_s32(lo, vget_low_s32(s2), filter[2]);
    hi = vmlal_n_s32(hi, vget_high_s32(s2), filter[2]);
    lo = vmlal_n_s32(lo, vget_low_s32(s3), filter[3]);
    hi = vmlal_n_s32(hi, vget_high_s32(s3), filter[3]);
    const int64x2_t shift_v = vdupq_n_s64(-shift);
    return vcombine_s32(vmovn_s64(vrshlq_s64(lo, shift_v)),
                        vmovn_s64(vrshlq_s64(hi, shift_v)));
}

static inline int32_t adm_dwt_filter_sample(const int32_t *src,
                                           int i0, int i1, int i2, int i3,
                                           const int16_t *filter, int shift)
{
    int64_t sum = (int64_t)src[i0] * filter[0] +
                  (int64_t)src[i1] * filter[1] +
                  (int64_t)src[i2] * filter[2] +
                  (int64_t)src[i3] * filter[3];
    return (sum + (shift ? 1 << (shift - 1) : 0)) >> shift;
}

static void adm_dwt2_s123_neon(const int32_t *src, const i4_adm_dwt_band_t *dst,
                              AdmBuffer *buf, int w, int h, int src_stride,
                              int dst_stride, int scale)
{
    const int shift_v = scale == 1 ? 0 : 16;
    const int shift_h = scale == 2 ? 16 : 15;
    int32_t *lo = buf->tmp_ref, *hi = lo + w;
    const int w_half = (w + 1) / 2;

    for (int i = 0; i < (h + 1) / 2; i++) {
        const int y0 = buf->ind_y[0][i] * src_stride;
        const int y1 = buf->ind_y[1][i] * src_stride;
        const int y2 = buf->ind_y[2][i] * src_stride;
        const int y3 = buf->ind_y[3][i] * src_stride;
        int j = 0;
        for (; j + 4 <= w; j += 4) {
            const int32x4_t s0 = vld1q_s32(src + y0 + j);
            const int32x4_t s1 = vld1q_s32(src + y1 + j);
            const int32x4_t s2 = vld1q_s32(src + y2 + j);
            const int32x4_t s3 = vld1q_s32(src + y3 + j);
            vst1q_s32(lo + j, adm_dwt_filter_neon(s0, s1, s2, s3,
                                                dwt2_db2_coeffs_lo, shift_v));
            vst1q_s32(hi + j, adm_dwt_filter_neon(s0, s1, s2, s3,
                                                dwt2_db2_coeffs_hi, shift_v));
        }
        for (; j < w; j++) {
            lo[j] = adm_dwt_filter_sample(src + j, y0, y1, y2, y3,
                                          dwt2_db2_coeffs_lo, shift_v);
            hi[j] = adm_dwt_filter_sample(src + j, y0, y1, y2, y3,
                                          dwt2_db2_coeffs_hi, shift_v);
        }

        j = 0;
        while (j < w_half) {
            const int off = i * dst_stride + j;
            if (j > 0 && 2 * j + 8 < w) {
                const int32x4x2_t l01 = vld2q_s32(lo + 2 * j - 1);
                const int32x4x2_t l23 = vld2q_s32(lo + 2 * j + 1);
                const int32x4x2_t h01 = vld2q_s32(hi + 2 * j - 1);
                const int32x4x2_t h23 = vld2q_s32(hi + 2 * j + 1);
                vst1q_s32(dst->band_a + off, adm_dwt_filter_neon(
                    l01.val[0], l01.val[1], l23.val[0], l23.val[1],
                    dwt2_db2_coeffs_lo, shift_h));
                vst1q_s32(dst->band_v + off, adm_dwt_filter_neon(
                    l01.val[0], l01.val[1], l23.val[0], l23.val[1],
                    dwt2_db2_coeffs_hi, shift_h));
                vst1q_s32(dst->band_h + off, adm_dwt_filter_neon(
                    h01.val[0], h01.val[1], h23.val[0], h23.val[1],
                    dwt2_db2_coeffs_lo, shift_h));
                vst1q_s32(dst->band_d + off, adm_dwt_filter_neon(
                    h01.val[0], h01.val[1], h23.val[0], h23.val[1],
                    dwt2_db2_coeffs_hi, shift_h));
                j += 4;
            } else {
                const int x0 = buf->ind_x[0][j], x1 = buf->ind_x[1][j];
                const int x2 = buf->ind_x[2][j], x3 = buf->ind_x[3][j];
                dst->band_a[off] = adm_dwt_filter_sample(lo, x0, x1, x2, x3,
                                                         dwt2_db2_coeffs_lo, shift_h);
                dst->band_v[off] = adm_dwt_filter_sample(lo, x0, x1, x2, x3,
                                                         dwt2_db2_coeffs_hi, shift_h);
                dst->band_h[off] = adm_dwt_filter_sample(hi, x0, x1, x2, x3,
                                                         dwt2_db2_coeffs_lo, shift_h);
                dst->band_d[off] = adm_dwt_filter_sample(hi, x0, x1, x2, x3,
                                                         dwt2_db2_coeffs_hi, shift_h);
                j++;
            }
        }
    }
}

void adm_dwt2_s123_combined_neon(const int32_t *ref, const int32_t *dis,
                                AdmBuffer *buf, int w, int h, int ref_stride,
                                int dis_stride, int dst_stride, int scale)
{
    adm_dwt2_s123_neon(ref, &buf->i4_ref_dwt2, buf, w, h,
                       ref_stride, dst_stride, scale);
    adm_dwt2_s123_neon(dis, &buf->i4_dis_dwt2, buf, w, h,
                       dis_stride, dst_stride, scale);
}

// dis / orig (magnitudes) times 2^15, rounded, with 0 where orig is 0. The table has
// 2^30 / index for the upper 15 bits of orig, rounded: orig * 2^(up - 17). dis goes up
// with it, and the doubled high half of the product is the quotient. (Where dis
// saturates it is above orig, and the quotient stays at 2^15 or more, as the table.)
static inline uint32x4_t adm_ratio_s123(uint32x4_t orig, uint32x4_t dis, const int32_t *lookup)
{
    const int32x4_t up = vminq_s32(vreinterpretq_s32_u32(vclzq_u32(orig)), vdupq_n_s32(17));
    uint32_t index[4];
    vst1q_u32(index, vrshlq_u32(orig, vsubq_s32(up, vdupq_n_s32(17))));
    const int32_t inverse[4] = { lookup[index[0] + 32768], lookup[index[1] + 32768],
                                 lookup[index[2] + 32768], lookup[index[3] + 32768] };
    const int32x4_t scaled = vqshlq_s32(vreinterpretq_s32_u32(dis), vsubq_s32(up, vdupq_n_s32(1)));
    return vreinterpretq_u32_s32(vqrdmulhq_s32(vld1q_s32(inverse), scaled));
}

// The part of dis that orig explains, and where gain times it passes dis. most: the
// smallest magnitude whose product with the gain passes 2^31 - 1, the largest dis.
static inline int32x4_t adm_decouple_band_s123(int32x4_t orig, int32x4_t dis, const int32_t *lookup,
                                              uint32_t gain, uint32x4_t most, uint32x4_t *clamp)
{
    const uint32x4_t dis_mag = vreinterpretq_u32_s32(vabsq_s32(dis));
    uint32x4_t ratio = adm_ratio_s123(vreinterpretq_u32_s32(vabsq_s32(orig)), dis_mag, lookup);
    // Nothing where the signs differ, all of orig from a quotient of 1 on.
    ratio = vbicq_u32(ratio, vcltzq_s32(veorq_s32(orig, dis)));
    const int32x4_t less = vqrdmulhq_s32(orig, vreinterpretq_s32_u32(vshlq_n_u32(ratio, 16)));
    const int32x4_t rst = vbslq_s32(vcgeq_u32(ratio, vdupq_n_u32(32768)), orig, less);
    // rst is 0 or has the sign of dis, so magnitudes compare. Stopped at most, the
    // product fits 32 bits and still passes any dis.
    const uint32x4_t part = vminq_u32(vreinterpretq_u32_s32(vabsq_s32(rst)), most);
    *clamp = vcgtq_u32(vmulq_n_u32(part, gain), dis_mag);
    return rst;
}

// ah * bh + av * bv, rounded to float once, as the C code's.
static inline float32x4_t adm_dot_s32(int32x4_t ah, int32x4_t av, int32x4_t bh, int32x4_t bv)
{
    const int64x2_t lo = vmlal_s32(vmull_s32(vget_low_s32(ah), vget_low_s32(bh)), vget_low_s32(av), vget_low_s32(bv));
    const int64x2_t hi = vmlal_high_s32(vmull_high_s32(ah, bh), av, bv);
    // (By way of doubles the sums above 2^53 would be rounded twice.)
    const float32x4_t dot = { (float) vgetq_lane_s64(lo, 0), (float) vgetq_lane_s64(lo, 1),
                              (float) vgetq_lane_s64(hi, 0), (float) vgetq_lane_s64(hi, 1) };
    return dot;
}

// (On its own, as it is rare, and inlined slows the loop that needs it.)
static __attribute__((noinline)) uint32x4_t adm_exact_angle_s32(int32x4_t oh, int32x4_t ov, int32x4_t th,
                                                                int32x4_t tv, float cos_sq)
{
    return adm_exact_angle(adm_dot_s32(oh, ov, th, tv), adm_dot_s32(oh, ov, oh, ov),
                           adm_dot_s32(th, tv, th, tv), cos_sq);
}

// Where (oh, ov) and (th, tv) are within a degree. The sums of float products are off by
// at most 4 * 2^-24 of the two vectors' lengths multiplied, whatever their size (a dot
// product whose terms cancel too, but that is far from the limit). All roundings, the C
// code's included, then make 23 * 2^-24 of the limit: less than the 2^-18 of close.
static inline uint32x4_t adm_angle_s32(int32x4_t oh, int32x4_t ov, int32x4_t th, int32x4_t tv, float cos_sq)
{
    const float32x4_t ref_h = vcvtq_f32_s32(oh), ref_v = vcvtq_f32_s32(ov);
    const float32x4_t dis_h = vcvtq_f32_s32(th), dis_v = vcvtq_f32_s32(tv);
    const float32x4_t dot = vfmaq_f32(vmulq_f32(ref_h, dis_h), ref_v, dis_v);
    const float32x4_t omag = vfmaq_f32(vmulq_f32(ref_h, ref_h), ref_v, ref_v);
    const float32x4_t tmag = vfmaq_f32(vmulq_f32(dis_h, dis_h), dis_v, dis_v);
    uint32x4_t close;
    const uint32x4_t angle = adm_angle(dot, omag, tmag, cos_sq, &close);
    return vmaxvq_u32(close) ? adm_exact_angle_s32(oh, ov, th, tv, cos_sq) : angle;
}

void adm_decouple_s123_neon(AdmBuffer *buf, int w, int h, int stride,
                            double adm_enhn_gain_limit, int32_t *adm_div_lookup)
{
    int left, top, right, bottom;
    adm_region(w, h, &left, &top, &right, &bottom);
    if (right - left < 4 || !(adm_enhn_gain_limit >= 1 && adm_enhn_gain_limit <= INT32_MAX) ||
        adm_enhn_gain_limit != (int) adm_enhn_gain_limit) {
        adm_decouple_s123(buf, w, h, stride, adm_enhn_gain_limit, adm_div_lookup);
        return;
    }
    const float cos_sq = cos(1.0 * M_PI / 180.0) * cos(1.0 * M_PI / 180.0);
    const int32_t limit = (int32_t) adm_enhn_gain_limit;
    const uint32x4_t most = vdupq_n_u32(INT32_MAX / (uint32_t) limit + 1);
    for (int i = top; i < bottom; i++) {
        for (int j = left; ; j += 4) {
            if (j > right - 4) j = right - 4;
            const ptrdiff_t off = (ptrdiff_t) i * stride + j;
            const int32x4_t oh = vld1q_s32(buf->i4_ref_dwt2.band_h + off);
            const int32x4_t ov = vld1q_s32(buf->i4_ref_dwt2.band_v + off);
            const int32x4_t od = vld1q_s32(buf->i4_ref_dwt2.band_d + off);
            const int32x4_t th = vld1q_s32(buf->i4_dis_dwt2.band_h + off);
            const int32x4_t tv = vld1q_s32(buf->i4_dis_dwt2.band_v + off);
            const int32x4_t td = vld1q_s32(buf->i4_dis_dwt2.band_d + off);
            uint32x4_t ch, cv, cd;
            int32x4_t rh = adm_decouple_band_s123(oh, th, adm_div_lookup, limit, most, &ch);
            int32x4_t rv = adm_decouple_band_s123(ov, tv, adm_div_lookup, limit, most, &cv);
            int32x4_t rd = adm_decouple_band_s123(od, td, adm_div_lookup, limit, most, &cd);
            // (At gain 1 too: orig's 15 bits can be rounded down, and rst be above dis.)
            const uint32x4_t angle = adm_angle_s32(oh, ov, th, tv, cos_sq);
            const int32x4_t gain = vbslq_s32(angle, vdupq_n_s32(limit), vdupq_n_s32(1));
            rh = vbslq_s32(vandq_u32(angle, ch), th, vmulq_s32(rh, gain));
            rv = vbslq_s32(vandq_u32(angle, cv), tv, vmulq_s32(rv, gain));
            rd = vbslq_s32(vandq_u32(angle, cd), td, vmulq_s32(rd, gain));
            vst1q_s32(buf->i4_decouple_r.band_h + off, rh);
            vst1q_s32(buf->i4_decouple_r.band_v + off, rv);
            vst1q_s32(buf->i4_decouple_r.band_d + off, rd);
            vst1q_s32(buf->i4_decouple_a.band_h + off, vsubq_s32(th, rh));
            vst1q_s32(buf->i4_decouple_a.band_v + off, vsubq_s32(tv, rv));
            vst1q_s32(buf->i4_decouple_a.band_d + off, vsubq_s32(td, rd));
            if (j == right - 4) break;
        }
    }
}

// The sum of |row[j]|^3 for j from left to right - 1, each of them shifted right
// by 31 (or 30 if quarter) after the square and by shift_cub after the cube.
static inline uint64_t i4_adm_cubes(const int32_t *row, int left, int right, bool quarter,
                                    int shift_cub)
{
    // The C code adds a whole unit, not half of one, to the squares. Doubled (or
    // times four), their high halves are the shifted ones.
    const uint64x2_t unit = vdupq_n_u64(1ull << 32);
    const uint64x2_t round = vdupq_n_u64(1ull << (shift_cub - 1));
    const int64x2_t shift = vdupq_n_s64(-shift_cub);
    uint64x2_t sum_lo = vdupq_n_u64(0), sum_hi = vdupq_n_u64(0);
    int j = left;
    for (; j + 4 <= right; j += 4) {
        const uint32x4_t a = vreinterpretq_u32_s32(vabsq_s32(vld1q_s32(row + j)));
        const uint32x4_t twice = vaddq_u32(a, a), b = quarter ? twice : a;
        const uint64x2_t square_lo = vmlal_u32(unit, vget_low_u32(twice), vget_low_u32(b));
        const uint64x2_t square_hi = vmlal_high_u32(unit, twice, b);
        const uint32x4_t square = vuzp2q_u32(vreinterpretq_u32_u64(square_lo), vreinterpretq_u32_u64(square_hi));
        const uint64x2_t cube_lo = vmlal_u32(round, vget_low_u32(square), vget_low_u32(a));
        const uint64x2_t cube_hi = vmlal_high_u32(round, square, a);
        sum_lo = vaddq_u64(sum_lo, vshlq_u64(cube_lo, shift));
        sum_hi = vaddq_u64(sum_hi, vshlq_u64(cube_hi, shift));
    }
    uint64_t sum = vaddvq_u64(vaddq_u64(sum_lo, sum_hi));
    for (; j < right; ++j) {
        const uint64_t a = (uint64_t) abs(row[j]);
        sum += (((a * a >> (quarter ? 30 : 31)) + 1) * a + (1ull << (shift_cub - 1))) >> shift_cub;
    }
    return sum;
}

float adm_csf_den_s123_neon(const i4_adm_dwt_band_t *src, int scale, int w, int h, int src_stride,
                            double adm_norm_view_dist, int adm_ref_display_height,
                            int adm_csf_mode, double adm_csf_scale, double adm_csf_diag_scale,
                            double adm_noise_weight)
{
    // Within the borders the score leaves out.
    const int left = w * ADM_BORDER_FACTOR - 0.5, top = h * ADM_BORDER_FACTOR - 0.5;
    const int right = w - left, bottom = h - top;
    // (The C code's rounding terms need two of each.)
    if (right - left < 2 || bottom - top < 2)
        return adm_csf_den_s123(src, scale, w, h, src_stride, adm_norm_view_dist, adm_ref_display_height,
                                adm_csf_mode, adm_csf_scale, adm_csf_diag_scale, adm_noise_weight);
    float factor[2];
    adm_csf_factors(scale, adm_norm_view_dist, adm_ref_display_height, adm_csf_mode,
                    adm_csf_scale, adm_csf_diag_scale, factor);

    const uint32_t shift_cub = (uint32_t) ceil(log2(right - left));
    const uint32_t shift_row = (uint32_t) ceil(log2(bottom - top));
    const uint64_t round = 1ull << (shift_row - 1);
    static const uint32_t bits[3] = { 32, 27, 23 };
    const double unit = pow(2, bits[scale - 1] - shift_row - shift_cub);

    const int32_t *const bands[3] = { src->band_h, src->band_v, src->band_d };
    const float noise = powf((bottom - top) * (right - left) * adm_noise_weight, 1.0f / 3.0f);
    float den = 0.0f;
    for (int band = 0; band < 3; ++band) {
        uint64_t sum = 0;
        for (int i = top; i < bottom; ++i)
            sum += (i4_adm_cubes(bands[band] + (ptrdiff_t) i * src_stride, left, right, scale == 2, shift_cub) + round) >> shift_row;
        const double cubes = (double) (sum / unit) * pow(factor[band / 2], 3);
        den += powf(cubes, 1.0f / 3.0f) + noise;
    }
    return den;
}

static void i4_adm_cm_sum_row(const i4_adm_dwt_band_t *f, int row, int stride,
                             int left, int right, int32_t *sum)
{
    const int32_t *h = f->band_h + row * stride;
    const int32_t *v = f->band_v + row * stride;
    const int32_t *d = f->band_d + row * stride;
    int j = left;
    for (; j + 4 <= right; j += 4) {
        const int32x4_t hv = vaddq_s32(vld1q_s32(h + j), vld1q_s32(v + j));
        vst1q_s32(sum + j, vaddq_s32(hv, vld1q_s32(d + j)));
    }
    for (; j < right; j++)
        sum[j] = h[j] + v[j] + d[j];
}

// The masking thresholds of four columns, as the first scale's.
static inline int32x4_t i4_adm_cm_threshold_neon(const i4_adm_dwt_band_t *a, ptrdiff_t at,
                                                 const int32_t *center, const int32_t *vertical)
{
    int32x4_t threshold = adm_cm_neighbours(center, vertical);
    const int32_t *const bands[3] = { a->band_h, a->band_v, a->band_d };
    for (int band = 0; band < 3; ++band)
        threshold = vaddq_s32(threshold, i4_adm_fraction(vld1q_s32(bands[band] + at), I4_ONE_BY_15));
    return threshold;
}

static inline int64x2_t i4_adm_cm_accum_neon(int64x2_t sum, const int32_t *src, int32x4_t threshold,
                                             uint32x4_t mask, uint32_t factor, int64x2_t shift)
{
    const int32x4_t x = vabsq_s32(adm_weighted(vld1q_s32(src), factor));
    const int32x4_t above = vmaxq_s32(vsubq_s32(x, threshold), vdupq_n_s32(0));
    return adm_cm_cube_neon(sum, vandq_s32(above, vreinterpretq_s32_u32(mask)), true, shift);
}

// Four columns' coefficients within the mask, added to the sums of the bands.
static inline void i4_adm_cm_block(int64x2_t sum[3], const i4_adm_dwt_band_t *src, ptrdiff_t off, int32x4_t threshold,
                                   uint32x4_t mask, const uint32_t factor[2], int64x2_t shift)
{
    sum[0] = i4_adm_cm_accum_neon(sum[0], src->band_h + off, threshold, mask, factor[0], shift);
    sum[1] = i4_adm_cm_accum_neon(sum[1], src->band_v + off, threshold, mask, factor[0], shift);
    sum[2] = i4_adm_cm_accum_neon(sum[2], src->band_d + off, threshold, mask, factor[1], shift);
}

float i4_adm_cm_neon(AdmBuffer *buf, int w, int h, int src_stride, int csf_a_stride,
                     int scale, double adm_norm_view_dist, int adm_ref_display_height,
                     int adm_csf_mode, double adm_csf_scale, double adm_csf_diag_scale,
                     double adm_noise_weight, bool measure_aim)
{
    const int left = w * ADM_BORDER_FACTOR - 0.5;
    const int top = h * ADM_BORDER_FACTOR - 0.5;
    const int right = w - left, bottom = h - top;
    if (left < 1 || top < 1 || right >= w || bottom >= h || right - left < 4)
        goto scalar;

    float factor[2];
    adm_csf_factors(scale, adm_norm_view_dist, adm_ref_display_height, adm_csf_mode,
                    adm_csf_scale, adm_csf_diag_scale, factor);
    if (!(factor[0] >= 0 && factor[0] < 1 && factor[1] >= 0 && factor[1] < 1))
        goto scalar;
    const uint32_t rf[2] = { (uint32_t) (factor[0] * pow(2, 32)), (uint32_t) (factor[1] * pow(2, 32)) };
    const i4_adm_dwt_band_t *src = measure_aim ? &buf->i4_decouple_a : &buf->i4_decouple_r;
    const i4_adm_dwt_band_t *a = measure_aim ? &buf->i4_csf_f : &buf->i4_csf_a;
    const i4_adm_dwt_band_t *f = measure_aim ? &buf->i4_csf_a : &buf->i4_csf_f;
    const int shift_cub = (int)ceil(log2(w));
    const int shift_inner = (int)ceil(log2(h));
    const int64_t round_inner = (uint32_t)pow(2, shift_inner - 1);
    const int64x2_t by = vdupq_n_s64(-shift_cub);
    // The last four columns can overlap the ones before, which then do not count again.
    const int last = right - 4, counted = (left - right) & 3;
    const int32x4_t lanes = { 0, 1, 2, 3 };
    const uint32x4_t all = vdupq_n_u32(UINT32_MAX), rest = vcgeq_s32(lanes, vdupq_n_s32(counted));
    int64_t accum_h = 0, accum_v = 0, accum_d = 0;
    int32_t *tmp = buf->tmp_ref;
    int32_t *rows[3] = { tmp, tmp + w, tmp + 2 * w };
    int32_t *vertical = tmp + 3 * w;
    i4_adm_cm_sum_row(f, top - 1, csf_a_stride, left - 1, right + 1, rows[(top - 1) % 3]);
    i4_adm_cm_sum_row(f, top, csf_a_stride, left - 1, right + 1, rows[top % 3]);
    for (int i = top; i < bottom; i++) {
        const int32_t *prev = rows[(i - 1) % 3];
        const int32_t *center = rows[i % 3];
        int32_t *next = rows[(i + 1) % 3];
        i4_adm_cm_sum_row(f, i + 1, csf_a_stride, left - 1, right + 1, next);
        int j = left - 1;
        for (; j + 4 <= right + 1; j += 4) {
            int32x4_t sum = vaddq_s32(vld1q_s32(prev + j), vld1q_s32(center + j));
            vst1q_s32(vertical + j, vaddq_s32(sum, vld1q_s32(next + j)));
        }
        for (; j <= right; j++)
            vertical[j] = prev[j] + center[j] + next[j];
        const ptrdiff_t at = (ptrdiff_t) i * csf_a_stride, off = (ptrdiff_t) i * src_stride;
        int64x2_t inner[3] = { vdupq_n_s64(0), vdupq_n_s64(0), vdupq_n_s64(0) };
        for (int col = left; col < last; col += 4) {
            const int32x4_t threshold = i4_adm_cm_threshold_neon(a, at + col, center + col, vertical + col);
            i4_adm_cm_block(inner, src, off + col, threshold, all, rf, by);
        }
        const int32x4_t threshold = i4_adm_cm_threshold_neon(a, at + last, center + last, vertical + last);
        i4_adm_cm_block(inner, src, off + last, threshold, rest, rf, by);
        accum_h += (vaddvq_s64(inner[0]) + round_inner) >> shift_inner;
        accum_v += (vaddvq_s64(inner[1]) + round_inner) >> shift_inner;
        accum_d += (vaddvq_s64(inner[2]) + round_inner) >> shift_inner;
    }
    const int shifts[3] = { 45, 39, 36 };
    const float final_shift = pow(2, shifts[scale - 1] - shift_cub - shift_inner);
    const float fh = (float)accum_h / final_shift;
    const float fv = (float)accum_v / final_shift;
    const float fd = (float)accum_d / final_shift;
    const float noise = powf((bottom - top) * (right - left) * adm_noise_weight, 1.0f / 3.0f);
    const float nh = powf(fh, 1.0f / 3.0f) + noise;
    const float nv = powf(fv, 1.0f / 3.0f) + noise;
    const float nd = powf(fd, 1.0f / 3.0f) + noise;
    return nh + nv + nd;

scalar:
    return i4_adm_cm(buf, w, h, src_stride, csf_a_stride, scale, adm_norm_view_dist,
                     adm_ref_display_height, adm_csf_mode, adm_csf_scale,
                     adm_csf_diag_scale, adm_noise_weight, measure_aim);
}
