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

#include <immintrin.h>
#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include <string.h>

#include "libvmaf/picture.h"
#include "cambi_avx2.h"
#include "cambi.h"
#include "common/macros.h"

// The helpers with vectors as arguments are FORCE_INLINE for GCC on Windows with an assembler older than binutils 2.38
// (libvmaf/meson.build): where it calls one, it saves the vectors with aligned stores on a stack that is aligned to 16
// bytes only.

// Picks every other uint16 in place: dst[i, j] = src[2i, 2j] for j in [0, width).
// Reads always stay ahead of writes both within a row and across rows, so
// in-place operation is safe. Vectorizes via uint32-mask + packus + permute.
void decimate_avx2(VmafPicture *image, unsigned width, unsigned height) {
    uint16_t *data = image->data[0];
    ptrdiff_t stride = image->stride[0] >> 1;
    const __m256i mask = _mm256_set1_epi32(0xFFFF);
    for (unsigned i = 0; i < height; i++) {
        const uint16_t *src = &data[2 * i * stride];
        uint16_t *dst = &data[i * stride];
        unsigned j = 0;
        for (; j + 16 <= width; j += 16) {
            __m256i v1 = _mm256_loadu_si256((const __m256i*)&src[2 * j]);
            __m256i v2 = _mm256_loadu_si256((const __m256i*)&src[2 * j + 16]);
            v1 = _mm256_and_si256(v1, mask);  // keep low uint16 of each uint32 pair
            v2 = _mm256_and_si256(v2, mask);
            __m256i packed = _mm256_packus_epi32(v1, v2);  // values <= 0xFFFF, no actual saturation
            packed = _mm256_permute4x64_epi64(packed, 0xD8);  // 0,2,1,3 to fix lane order
            _mm256_storeu_si256((__m256i*)&dst[j], packed);
        }
        for (; j < width; j++) {
            dst[j] = src[2 * j];
        }
    }
}

// mode3 returns the duplicate among (a, b, c) if any pair matches, otherwise
// the unsigned min. Vectorized over 16 uint16 lanes.
static FORCE_INLINE __m256i mode3_avx2(__m256i a, __m256i b, __m256i c) {
    // With a == b, it is their minimum; with c equal to one of two others, it is c: the larger of the two, or the minimum.
    __m256i min_ab = _mm256_min_epu16(a, b), max_ab = _mm256_max_epu16(a, b);
    __m256i min_abc = _mm256_min_epu16(min_ab, c);
    __m256i c_is_max = _mm256_cmpeq_epi16(c, max_ab);
    __m256i a_is_b = _mm256_cmpeq_epi16(a, b);
    return _mm256_blendv_epi8(_mm256_blendv_epi8(min_abc, c, c_is_max), min_ab, a_is_b);
}

static inline uint16_t mode3_scalar(uint16_t a, uint16_t b, uint16_t c) {
    if (a == b || a == c) return a;
    if (b == c) return b;
    uint16_t ab = a < b ? a : b;
    return ab < c ? ab : c;
}

void filter_mode_avx2(const VmafPicture *image, int width, int height, uint16_t *buffer) {
    uint16_t *data = image->data[0];
    ptrdiff_t stride = image->stride[0] >> 1;
    int curr_line = 0;
    for (int i = 0; i < height; i++) {
        // Horizontal pass: buffer[curr_line] = mode3(data[j-1], data[j], data[j+1])
        // for j in [1, width-2]; first and last column copied verbatim.
        buffer[curr_line * width + 0] = data[i * stride + 0];
        int j = 1;
        // Vector loop: each iter writes buffer[j..j+15], which requires
        // j+15 <= width-2 (the last valid mode3 column), i.e. j+16 < width-1.
        for (; j + 16 < width - 1; j += 16) {
            __m256i a = _mm256_loadu_si256((const __m256i*)&data[i * stride + j - 1]);
            __m256i b = _mm256_loadu_si256((const __m256i*)&data[i * stride + j]);
            __m256i c = _mm256_loadu_si256((const __m256i*)&data[i * stride + j + 1]);
            _mm256_storeu_si256((__m256i*)&buffer[curr_line * width + j], mode3_avx2(a, b, c));
        }
        for (; j < width - 1; j++) {
            buffer[curr_line * width + j] = mode3_scalar(
                data[i * stride + j - 1], data[i * stride + j], data[i * stride + j + 1]);
        }
        buffer[curr_line * width + width - 1] = data[i * stride + width - 1];

        // Vertical pass: data[i-1] = mode3(buffer[0], buffer[1], buffer[2])
        if (i > 1) {
            int j2 = 0;
            for (; j2 + 16 <= width; j2 += 16) {
                __m256i a = _mm256_loadu_si256((const __m256i*)&buffer[0 * width + j2]);
                __m256i b = _mm256_loadu_si256((const __m256i*)&buffer[1 * width + j2]);
                __m256i c = _mm256_loadu_si256((const __m256i*)&buffer[2 * width + j2]);
                _mm256_storeu_si256((__m256i*)&data[(i - 1) * stride + j2], mode3_avx2(a, b, c));
            }
            for (; j2 < width; j2++) {
                data[(i - 1) * stride + j2] = mode3_scalar(
                    buffer[0 * width + j2], buffer[1 * width + j2], buffer[2 * width + j2]);
            }
        }
        curr_line = (curr_line + 1 == 3 ? 0 : curr_line + 1);
    }
}

// The first n (1 to 16) of 16 lanes all ones, the others 0.
static FORCE_INLINE __m256i first_lanes(int n) {
    static const uint16_t lanes[32] = {
        0xFFFF, 0xFFFF, 0xFFFF, 0xFFFF, 0xFFFF, 0xFFFF, 0xFFFF, 0xFFFF,
        0xFFFF, 0xFFFF, 0xFFFF, 0xFFFF, 0xFFFF, 0xFFFF, 0xFFFF, 0xFFFF,
    };
    return _mm256_loadu_si256((const __m256i*)&lanes[16 - n]);
}

// libvmaf-fast: cambi.c's update_run, 16 windows at a time, in place of
// upstream's cambi_increment_range_avx2 and cambi_decrement_range_avx2.
void cambi_update_run_avx2(uint16_t *counts, int first, int last, int pad_size, int width, int sign) {
    const __m256i lanes = _mm256_setr_epi16(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    const __m256i step = _mm256_set1_epi16(16);
    const __m256i signs = _mm256_set1_epi16((short)sign);
    const __m256i most = _mm256_set1_epi16((short)MIN(last - first + 1, 2 * pad_size + 1));
    const int end = MIN(last + pad_size + 1, width);
    int col = MAX(first - pad_size, 0);
    __m256i from_left = _mm256_add_epi16(_mm256_set1_epi16((short)(col - (first - pad_size) + 1)), lanes);
    __m256i from_right = _mm256_sub_epi16(_mm256_set1_epi16((short)(last + pad_size + 1 - col)), lanes);
    for (; col < end; col += 16) {
        __m256i added = _mm256_min_epu16(_mm256_min_epu16(from_left, from_right), most);
        if (end - col < 16)  // nothing from column `end` on
            added = _mm256_and_si256(added, first_lanes(end - col));
        const __m256i data = _mm256_loadu_si256((const __m256i*)&counts[col]);
        _mm256_storeu_si256((__m256i*)&counts[col], _mm256_add_epi16(data, _mm256_sign_epi16(added, signs)));
        from_left = _mm256_add_epi16(from_left, step);
        from_right = _mm256_sub_epi16(from_right, step);
    }
}

/* ------------------------------ The c-values ------------------------------ */

// libvmaf-fast: from here to cambi_sum_groups_avx2, in place of upstream's calculate_c_values_row_avx2. Most of a
// picture does not count (it is masked), so groups[] says which groups of 16 columns do: only those are looked at.

static FORCE_INLINE __m256i no_values(void) {
    return _mm256_set1_epi16(-1);  // CAMBI_NO_VALUE
}

// The index of the lowest set bit of m (not 0).
static inline int lowest_bit(uint64_t m) {
#if defined(_MSC_VER) && !defined(__clang__)
    unsigned long index;
#if defined(_M_X64)
    _BitScanForward64(&index, m);
    return (int)index;
#else
    if (_BitScanForward(&index, (unsigned long)m))
        return (int)index;
    _BitScanForward(&index, (unsigned long)(m >> 32));
    return (int)index + 32;
#endif
#else
    return __builtin_ctzll(m);
#endif
}

// Two bits for each of 16 lanes: set where x is all ones.
static FORCE_INLINE uint32_t lane_bits(__m256i x) {
    return (uint32_t)_mm256_movemask_epi8(x);
}

// A picture row and its part of the mask and of groups[]
typedef struct {
    const uint16_t *image, *mask;  // NULL: no row
    uint64_t *groups;
} Row;

// What a pass over the picture needs to know
typedef struct {
    uint16_t *histograms;  // counts[row of the value * width + column]
    int width, words, pad_size, num_diffs;
    int band_size;                // the histograms' rows
    __m256i band_base_v, band_size_v;
    const int *weights;
    int highest[32], lowest[32];  // with difference d, rows from lowest[d] to highest[d] can band
} Pass;

// cambi.c's histogram_row of the group from column col on.
static FORCE_INLINE __m256i histogram_rows(const Pass *p, const Row *row, int col) {
    if (!row->image)
        return no_values();
    const __m256i rows = _mm256_sub_epi16(_mm256_loadu_si256((const __m256i*)&row->image[col]), p->band_base_v);
    const __m256i masked = _mm256_cmpeq_epi16(_mm256_loadu_si256((const __m256i*)&row->mask[col]), _mm256_setzero_si256());
    const __m256i outside = _mm256_cmpeq_epi16(_mm256_max_epu16(rows, p->band_size_v), rows);  // rows >= band_size
    const __m256i found = _mm256_or_si256(rows, _mm256_or_si256(masked, outside));
    if (p->width - col >= 16)
        return found;
    return _mm256_or_si256(found, _mm256_andnot_si256(first_lanes(p->width - col), no_values()));  // nothing from column `width` on
}

static void find_groups(const Pass *p, const Row *row) {
    for (int word = 0; word < p->words; word++) {
        const int first = word * 64 * CAMBI_GROUP, end = MIN(first + 64 * CAMBI_GROUP, p->width);
        uint64_t groups = 0;
        for (int col = first; col < end; col += CAMBI_GROUP) {
            const __m256i none = _mm256_cmpeq_epi16(histogram_rows(p, row, col), no_values());
            groups |= (uint64_t)(lane_bits(none) != 0xFFFFFFFF) << ((col - first) / CAMBI_GROUP);
        }
        row->groups[word] = groups;
    }
}

// A bit (of two) for each of 16 columns whose row is not the one before's;
// *before is the 16 columns before, and becomes these.
static FORCE_INLINE uint32_t run_starts(__m256i rows, __m256i *before) {
    const __m256i left = _mm256_alignr_epi8(rows, _mm256_permute2x128_si256(*before, rows, 0x21), 14);
    *before = rows;
    return ~lane_bits(_mm256_cmpeq_epi16(rows, left)) & 0x55555555;
}

// The runs of the values that go (sign -1) or come (sign 1)
typedef struct {
    CambiRun run;
    __m256i before;  // the 16 columns before
    int sign;
} Runs;

static FORCE_INLINE void continue_runs(const Pass *p, Runs *runs, __m256i rows, int col) {
    uint32_t starts = run_starts(rows, &runs->before);
    uint16_t row[16];
    _mm256_storeu_si256((__m256i*)row, rows);
    for (; starts; starts &= starts - 1) {
        const int k = lowest_bit(starts) >> 1;
        cambi_continue_run(&runs->run, row[k], col + k, p->histograms, p->width, p->pad_size, runs->sign, cambi_update_run_avx2);
    }
}

// The run, if there is one, goes up to the column before `end`.
static FORCE_INLINE void end_run(const Pass *p, Runs *runs, int end) {
    cambi_continue_run(&runs->run, CAMBI_NO_VALUE, end, p->histograms, p->width, p->pad_size, runs->sign, cambi_update_run_avx2);
    runs->before = no_values();
}

// cambi.c's update_histograms: it looks at 16 columns at once and stops only
// where a run starts.
static void update_histograms(const Pass *p, const Row *leaving, const Row *entering) {
    Runs removed = { { CAMBI_NO_VALUE, 0 }, no_values(), -1 }, added = { { CAMBI_NO_VALUE, 0 }, no_values(), 1 };
    int end = 0;  // of the group before
    for (int word = 0; word < p->words; word++) {
        uint64_t groups = (leaving->image ? leaving->groups[word] : 0) | (entering->image ? entering->groups[word] : 0);
        for (; groups; groups &= groups - 1) {
            const int col = (word * 64 + lowest_bit(groups)) * CAMBI_GROUP;
            if (col != end) {
                end_run(p, &removed, end);
                end_run(p, &added, end);
            }
            end = col + CAMBI_GROUP;
            const __m256i old_rows = histogram_rows(p, leaving, col), new_rows = histogram_rows(p, entering, col);
            const __m256i unchanged = _mm256_cmpeq_epi16(old_rows, new_rows);
            continue_runs(p, &removed, _mm256_or_si256(old_rows, unchanged), col);
            continue_runs(p, &added, _mm256_or_si256(new_rows, unchanged), col);
        }
    }
    end_run(p, &removed, end);
    end_run(p, &added, end);
}

// counts[p->num_diffs + k] = in every lane, how often its window has the value k above its own: 0 for a lane that does
// not count and for values outside the band. Returns whether another value than the lanes' own is there at all.
static FORCE_INLINE bool window_counts(__m256i counts[], const Pass *p, __m256i rows, int col) {
    const int n = p->num_diffs;
    for (int k = 0; k <= 2 * n; k++)
        counts[k] = _mm256_setzero_si256();
    uint16_t row[16];
    _mm256_storeu_si256((__m256i*)row, rows);
    // Neighbours mostly have the same value: one round for each value there is
    uint32_t left = ~lane_bits(_mm256_cmpeq_epi16(rows, no_values()));
    while (left) {
        const int value = row[lowest_bit(left) >> 1];
        const __m256i same = _mm256_cmpeq_epi16(rows, _mm256_set1_epi16((short)value));
        left &= ~lane_bits(same);
        for (int k = MAX(-n, -value); k <= MIN(n, p->band_size - 1 - value); k++) {
            const __m256i in_window = _mm256_loadu_si256((const __m256i*)&p->histograms[(value + k) * p->width + col]);
            counts[n + k] = _mm256_or_si256(counts[n + k], _mm256_and_si256(in_window, same));
        }
    }
    __m256i others = _mm256_setzero_si256();
    for (int k = 1; k <= n; k++)
        others = _mm256_or_si256(others, _mm256_or_si256(counts[n - k], counts[n + k]));
    return !_mm256_testz_si256(others, others);
}

// The larger of c and weight * p_0 * p_max / (p_0 + p_max), in 8 lanes. The product is exact before it is rounded, as
// the plain C code's int is.
static FORCE_INLINE __m256 larger_c_value(__m256 c, __m128i p_0, __m128i p_max, int weight) {
    if (_mm_testz_si128(p_max, p_max))
        return c;  // often; the product is 0
    const __m256i p0 = _mm256_cvtepu16_epi32(p_0), pm = _mm256_cvtepu16_epi32(p_max);
    const __m256 weighted = _mm256_mul_ps(_mm256_cvtepi32_ps(p0), _mm256_set1_ps((float)weight));
    const __m256 reciprocal = _mm256_i32gather_ps(reciprocal_lut, _mm256_add_epi32(p0, pm), 4);
    return _mm256_max_ps(c, _mm256_mul_ps(_mm256_mul_ps(weighted, _mm256_cvtepi32_ps(pm)), reciprocal));
}

// cambi.c's c_value_pixel of a group
static FORCE_INLINE void group_c_values(float c_values[CAMBI_GROUP], const Pass *p, __m256i rows, int col) {
    __m256 lo = _mm256_setzero_ps(), hi = lo;
    __m256i counts[2 * 32 + 1];
    const int n = p->num_diffs;
    if (window_counts(counts, p, rows, col)) {
        const __m256i own = counts[n];
        for (int d = 0; d < n; d++) {
            const __m256i too_high = _mm256_cmpgt_epi16(rows, _mm256_set1_epi16((short)p->highest[d]));
            const __m256i too_low = _mm256_cmpgt_epi16(_mm256_set1_epi16((short)p->lowest[d]), rows);
            const __m256i other = _mm256_andnot_si256(_mm256_or_si256(too_high, too_low),
                                                      _mm256_max_epu16(counts[n + d + 1], counts[n - d - 1]));
            lo = larger_c_value(lo, _mm256_castsi256_si128(own), _mm256_castsi256_si128(other), p->weights[d]);
            hi = larger_c_value(hi, _mm256_extracti128_si256(own, 1), _mm256_extracti128_si256(other, 1), p->weights[d]);
        }
    }
    _mm256_storeu_ps(c_values, lo);
    _mm256_storeu_ps(c_values + 8, hi);
}

static void c_values_row(float *c_values, const Pass *p, const Row *row) {
    for (int word = 0; word < p->words; word++) {
        for (uint64_t groups = row->groups[word]; groups; groups &= groups - 1) {
            const int col = (word * 64 + lowest_bit(groups)) * CAMBI_GROUP, left = p->width - col;
            const __m256i rows = histogram_rows(p, row, col);
            if (left >= CAMBI_GROUP) {
                group_c_values(&c_values[col], p, rows, col);
            } else {
                float last[CAMBI_GROUP];
                group_c_values(last, p, rows, col);
                memcpy(&c_values[col], last, left * sizeof(*last));
            }
        }
    }
}

// cambi.c's calculate_c_values, but only the c-values of the groups in groups[] are written: the others are 0.
void calculate_c_values_avx2(VmafPicture *pic, const VmafPicture *mask_pic,
                             float *c_values, uint16_t *histograms, uint16_t window_size,
                             const uint16_t num_diffs, const uint16_t *tvi_for_diff, uint16_t vlt_luma,
                             const int *diff_weights, const int *all_diffs, int width, int height, uint64_t *groups) {
    (void)all_diffs;  // -num_diffs to num_diffs
    const int band_base = MAX((int)vlt_luma - 3 * num_diffs + 1, 0);
    const int band_size = MAX(tvi_for_diff[num_diffs - 1] + 1 - band_base, 0);  // 0 with a high cambi_vis_lum_threshold
    Pass p = { .histograms = histograms, .width = width, .words = CAMBI_GROUP_WORDS(width), .pad_size = window_size >> 1,
               .num_diffs = num_diffs, .band_size = band_size, .weights = diff_weights };
    p.band_base_v = _mm256_set1_epi16((short)band_base);
    p.band_size_v = _mm256_set1_epi16((short)p.band_size);
    for (int d = 0; d < num_diffs; d++) {
        p.highest[d] = tvi_for_diff[d] - num_diffs - band_base;
        p.lowest[d] = vlt_luma - d - num_diffs - band_base;
    }
    memset(histograms, 0, width * p.band_size * sizeof(*histograms));

    const uint16_t *image = pic->data[0], *mask = mask_pic->data[0];
    const ptrdiff_t stride = pic->stride[0] >> 1;
#define ROW(i) (Row) { &image[(i) * stride], &mask[(i) * stride], &groups[(i) * p.words] }
    const Row none = { NULL, NULL, NULL };
    // As c_values_pass
    for (int i = 0; i < height + p.pad_size; i++) {
        Row entering = none, leaving = none;
        if (i < height) {
            entering = ROW(i);
            find_groups(&p, &entering);
        }
        if (i > 2 * p.pad_size)
            leaving = ROW(i - 2 * p.pad_size - 1);
        update_histograms(&p, &leaving, &entering);
        if (i >= p.pad_size) {
            const Row row = ROW(i - p.pad_size);
            c_values_row(&c_values[(i - p.pad_size) * width], &p, &row);
        }
    }
#undef ROW
}

// cambi.c's spatial_pooling_sparse for what calculate_c_values_avx2 leaves: the sum of all c-values if at most k are not
// 0, else false. Plain C adds up the values i, i + 8, i + 16, ... of the picture in its sum i of 8, the last ones that
// are no 8 in its sum 0. The order counts, as additions are rounded, so this does the same, but leaves out zeros.
bool cambi_sum_groups_avx2(const float *c_values, const uint64_t *groups, int width, int height, int k, double *sum) {
    const int words = CAMBI_GROUP_WORDS(width), n = width * height, whole = n & ~7;
    double acc[8] = { 0 };
    int nonzero = 0;
    for (int i = 0; i < height; i++) {
        const float *row = &c_values[i * width];
        const int end = MIN(width, whole - i * width);
        double lanes[8];  // the sums from the one of the row's first column on
        for (int lane = 0; lane < 8; lane++)
            lanes[lane] = acc[(i * width + lane) & 7];
        __m256d sum0123 = _mm256_loadu_pd(lanes), sum4567 = _mm256_loadu_pd(lanes + 4);
        for (int word = 0; word < words; word++) {
            for (uint64_t left = groups[i * words + word]; left; left &= left - 1) {
                const int col = (word * 64 + lowest_bit(left)) * CAMBI_GROUP;
                for (int j = col; j < MIN(col + CAMBI_GROUP, end); j += 8) {
                    const __m256i valid = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(first_lanes(MIN(end - j, 8))));
                    const __m256 v = _mm256_maskload_ps(&row[j], valid);
                    sum0123 = _mm256_add_pd(sum0123, _mm256_cvtps_pd(_mm256_castps256_ps128(v)));
                    sum4567 = _mm256_add_pd(sum4567, _mm256_cvtps_pd(_mm256_extractf128_ps(v, 1)));
                    nonzero += _mm_popcnt_u32(_mm256_movemask_ps(_mm256_cmp_ps(v, _mm256_setzero_ps(), _CMP_NEQ_UQ)));
                }
            }
        }
        _mm256_storeu_pd(lanes, sum0123);
        _mm256_storeu_pd(lanes + 4, sum4567);
        for (int lane = 0; lane < 8; lane++)
            acc[(i * width + lane) & 7] = lanes[lane];
        if (nonzero > k)
            return false;
    }
    for (int i = whole; i < n; i++) {
        const int col = i % width, group = col / CAMBI_GROUP;
        if (groups[i / width * words + group / 64] >> (group % 64) & 1) {
            acc[0] += c_values[i];
            nonzero += c_values[i] != 0.0f;
        }
    }
    if (nonzero > k)
        return false;
    *sum = ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
    return true;
}

// libvmaf-fast: cambi.c's spatial mask in bytes, in place of upstream's
// get_derivative_data_for_row_avx2, compute_dp_row_avx2 and compute_mask_row_avx2.
// cambi_count_equal_row of 32 columns.
static inline void count_equal_32(uint8_t *counts, uint8_t *equal, const uint16_t *row, const uint16_t *below) {
    __m256i words[2];
    for (int i = 0; i < 2; i++) {
        const __m256i v = _mm256_loadu_si256((const __m256i*)&row[16 * i]);
        words[i] = _mm256_and_si256(_mm256_cmpeq_epi16(v, _mm256_loadu_si256((const __m256i*)&row[16 * i + 1])),
                                    _mm256_cmpeq_epi16(v, _mm256_loadu_si256((const __m256i*)&below[16 * i])));
    }
    // -1 where equal, in the columns' order
    const __m256i bytes = _mm256_permute4x64_epi64(_mm256_packs_epi16(words[0], words[1]), _MM_SHUFFLE(3, 1, 2, 0));
    const __m256i before = _mm256_loadu_si256((const __m256i*)equal);
    const __m256i count = _mm256_loadu_si256((const __m256i*)counts);
    _mm256_storeu_si256((__m256i*)counts, _mm256_sub_epi8(_mm256_sub_epi8(count, before), bytes));
    _mm256_storeu_si256((__m256i*)equal, _mm256_and_si256(bytes, _mm256_set1_epi8(1)));
}

void cambi_count_equal_row_avx2(uint8_t *counts, uint8_t *equal, const uint16_t *row, const uint16_t *below, int width) {
    int j = 0;
    for (; j + 32 < width; j += 32)  // reads row[j + 32]
        count_equal_32(&counts[j], &equal[j], &row[j], &below[j]);
    // The last 1 to 32 columns, copied, the last one as its own right
    // neighbour; the columns after them are not equal to the row below.
    const int n = width - j;
    uint16_t last_row[33] = { 0 }, last_below[33];
    memset(last_below, 0xFF, sizeof(last_below));
    memcpy(last_row, &row[j], n * sizeof(*row));
    memcpy(last_below, &below[j], n * sizeof(*below));
    last_row[n] = last_row[n - 1];
    last_below[n] = ~last_row[n];
    count_equal_32(&counts[j], &equal[j], last_row, last_below);
}

// cambi_mask_row of 32 columns.
static inline void mask_32(uint16_t *mask, const uint8_t *counts, int filter_size, __m256i mask_index) {
    __m256i sum = _mm256_loadu_si256((const __m256i*)counts);
    for (int k = 1; k < filter_size; k++)
        sum = _mm256_add_epi8(sum, _mm256_loadu_si256((const __m256i*)&counts[k]));
    const __m256i bytes = _mm256_and_si256(_mm256_cmpgt_epi8(sum, mask_index), _mm256_set1_epi8(1));
    _mm256_storeu_si256((__m256i*)mask, _mm256_cvtepu8_epi16(_mm256_castsi256_si128(bytes)));
    _mm256_storeu_si256((__m256i*)&mask[16], _mm256_cvtepu8_epi16(_mm256_extracti128_si256(bytes, 1)));
}

void cambi_mask_row_avx2(uint16_t *mask, const uint8_t *counts, int width, int filter_size, int mask_index) {
    const __m256i index = _mm256_set1_epi8((char)mask_index);
    int j = 0;
    for (; j + 32 <= width; j += 32)
        mask_32(&mask[j], &counts[j], filter_size, index);
    if (j < width) {
        uint16_t last[32];
        mask_32(last, &counts[j], filter_size, index);
        memcpy(&mask[j], last, (width - j) * sizeof(*mask));
    }
}

/* libvmaf-fast: cambi.c's preprocessing rows (the same-size conversions to
 * 10 bits, the validation's maximum, the anti-dithering filter) and the
 * sparse pooling's sum, 16 samples (8 floats) at a time with the scalar
 * code's values. */

/* src << shift, 8-bit samples to 16. */
void cambi_u8_to_10b_row_avx2(const uint8_t *src, uint16_t *dst, int width, int shift)
{
    const __m128i count = _mm_cvtsi32_si128(shift);
    int j = 0;
    for (; j + 16 <= width; j += 16) {
        const __m256i v = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(src + j)));
        _mm256_storeu_si256((__m256i *)(dst + j), _mm256_sll_epi16(v, count));
    }
    for (; j < width; j++)
        dst[j] = src[j] << shift;
}

/* src << shift (9-bit samples, below 2^15). */
void cambi_u16_shl_row_avx2(const uint16_t *src, uint16_t *dst, int width, int shift)
{
    const __m128i count = _mm_cvtsi32_si128(shift);
    int j = 0;
    for (; j + 16 <= width; j += 16) {
        const __m256i v = _mm256_loadu_si256((const __m256i *)(src + j));
        _mm256_storeu_si256((__m256i *)(dst + j), _mm256_sll_epi16(v, count));
    }
    for (; j < width; j++)
        dst[j] = src[j] << shift;
}

/* (src + (1 << (shift - 1))) >> shift for shift >= 1, computed as
 * ((src >> (shift - 1)) + 1) >> 1: the same value, and avg_epu16 (a + b + 1)
 * >> 1 adds the 1 without the 16-bit overflow a 16-bit sample plus the
 * rounding offset would have. */
void cambi_u16_round_shr_row_avx2(const uint16_t *src, uint16_t *dst, int width, int shift)
{
    const __m128i count = _mm_cvtsi32_si128(shift - 1);
    const __m256i zero = _mm256_setzero_si256();
    int j = 0;
    for (; j + 16 <= width; j += 16) {
        const __m256i v = _mm256_loadu_si256((const __m256i *)(src + j));
        _mm256_storeu_si256((__m256i *)(dst + j), _mm256_avg_epu16(_mm256_srl_epi16(v, count), zero));
    }
    for (; j < width; j++)
        dst[j] = (src[j] + (1 << (shift - 1))) >> shift;
}

/* The largest sample of a row. */
uint16_t cambi_max_row_avx2(const uint16_t *row, int width)
{
    __m256i m = _mm256_setzero_si256();
    int j = 0;
    for (; j + 16 <= width; j += 16)
        m = _mm256_max_epu16(m, _mm256_loadu_si256((const __m256i *)(row + j)));
    __m128i r = _mm_max_epu16(_mm256_castsi256_si128(m), _mm256_extracti128_si256(m, 1));
    r = _mm_max_epu16(r, _mm_srli_si128(r, 8));
    r = _mm_max_epu16(r, _mm_srli_si128(r, 4));
    r = _mm_max_epu16(r, _mm_srli_si128(r, 2));
    uint16_t best = (uint16_t)_mm_extract_epi16(r, 0);
    for (; j < width; j++)
        best = row[j] > best ? row[j] : best;
    return best;
}

/* The anti-dithering filter's outputs [0, width - 1) of a row, in place:
 * each is the mean of a 2x2 square, which reads row[j], row[j + 1] and the
 * row below, none of them written yet (the outputs before j wrote only
 * row[0..j)), so 16 at a time give the scalar loop's values. The samples are
 * 10-bit (at most 1024), so the 16-bit sums do not overflow. */
void cambi_anti_dither_row_avx2(uint16_t *row, const uint16_t *below, int width)
{
    int j = 0;
    for (; j + 16 < width; j += 16) {  /* reads up to row[j + 16] */
        const __m256i a = _mm256_loadu_si256((const __m256i *)(row + j));
        const __m256i b = _mm256_loadu_si256((const __m256i *)(row + j + 1));
        const __m256i c = _mm256_loadu_si256((const __m256i *)(below + j));
        const __m256i d = _mm256_loadu_si256((const __m256i *)(below + j + 1));
        const __m256i sum = _mm256_add_epi16(_mm256_add_epi16(a, b), _mm256_add_epi16(c, d));
        _mm256_storeu_si256((__m256i *)(row + j), _mm256_srli_epi16(sum, 2));
    }
    for (; j < width - 1; j++)
        row[j] = (row[j] + row[j + 1] + below[j] + below[j + 1]) >> 2;
}
