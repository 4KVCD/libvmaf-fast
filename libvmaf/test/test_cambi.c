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

#include <math.h>
#include <string.h>

#include "test.h"
#include "ref.h"
#include "feature/cambi.c"

#define EPS 0.00001

/* Test support function */
static int almost_equal(double a, double b)
{
    double diff = a > b ? a - b : b - a;
    return diff < EPS;
}

static bool pic_data_equality(VmafPicture *pic, VmafPicture *pic2)
{
    uint16_t *data = pic->data[0];
    ptrdiff_t stride = pic->stride[0] >> 1;
    uint16_t *data2 = pic2->data[0];
    ptrdiff_t stride2 = pic2->stride[0] >> 1;

    for (unsigned i = 0; i < pic->h[0]; i++) {
        for (unsigned j = 0; j < pic->w[0]; j++) {
            if(data[i * stride + j] != data2[i * stride2 + j]) {
                return 0;
            }
        }
    }
    return 1;
}

static int data_pic_sum(VmafPicture *pic)
{
    int sum = 0;
    uint16_t *data = pic->data[0];
    ptrdiff_t stride = pic->stride[0] >> 1;
    for (unsigned i = 0; i < pic->h[0]; i++) {
        for (unsigned j = 0; j < pic->w[0]; j++) {
            sum += data[i * stride + j];
        }
    }
    return sum;
}

static int get_sample_image(VmafPicture *pic, int pic_index)
{
    int count = 0;
    uint16_t sample_pic[9][16] = {
        {1, 2, 0, 100, 0, 2, 0, 100, 0, 2, 0, 100, 4, 2, 0, 100},
        {1, 1, 50, 100, 1, 1, 50, 100, 2, 1, 50, 100, 3, 1, 50, 100},
        {4, 8, 0, 400, 0, 8, 0, 400, 0, 8, 0, 400, 16, 8, 0, 400},
        {0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1},
        {1, 1, 0, 1, 1, 0, 0, 1, 1, 1, 1, 0, 1, 1, 0, 1},
        {1, 2, 1, 1, 1, 0, 1, 5, 0, 0, 1, 0, 0, 0, 1, 1},
        {1, 2, 0, 1, 1, 0, 0, 5, 0, 0, 1, 0, 0, 0, 0, 1},
        {6, 7, 5, 1, 6, 5, 5, 5, 0, 0, 1, 0, 0, 0, 0, 1},
        {1, 1, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1}
    };

    int err = vmaf_picture_alloc(pic, VMAF_PIX_FMT_YUV400P, 10, 4, 4);
    if (err) return err;
    uint16_t *data = (uint16_t *) pic->data[0];
    int stride = pic->stride[0] >> 1;
    for (unsigned i = 0; i < pic->h[0]; i++) {
        for (unsigned j = 0; j < pic->w[0]; j++) {
            data[i * stride + j] = sample_pic[pic_index][count++];
        }
    }
    return 0;
}

static int get_sample_image_8b(VmafPicture *pic)
{
    int count = 0;
    uint16_t sample_pic[16] = {1, 2, 0, 100, 0, 2, 0, 100, 0, 2, 0, 100, 4, 2, 0, 100};
    int err = vmaf_picture_alloc(pic, VMAF_PIX_FMT_YUV400P, 8, 4, 4);
    if (err) return err;
    uint8_t *data = (uint8_t *) pic->data[0];
    int stride = pic->stride[0];
    for (unsigned i = 0; i < pic->h[0]; i++) {
        for (unsigned j = 0; j < pic->w[0]; j++) {
            data[i * stride + j] = sample_pic[count++];
        }
    }
    return 0;
}

static int get_sample_image_8x8(VmafPicture *pic, int pic_index)
{
    int count = 0;
    uint16_t sample_pic[2][64] = {
        {1, 2, 0, 100, 101, 100, 0, 1,
         0, 2, 0, 100, 101, 100, 1, 0,
         1, 2, 0, 100, 101, 100, 0, 1,
         0, 2, 0, 100, 101, 100, 1, 0,
         0, 2, 0, 100, 101, 100, 1, 0,
         4, 2, 0, 100, 101, 100, 0, 0,
         1, 2, 0, 100, 101, 100, 1, 0,
         0, 2, 0, 100, 101, 100, 0, 0},
        {1, 1, 0, 0, 0, 1, 0, 0,
         1, 1, 0, 0, 0, 1, 0, 0,
         1, 1, 0, 0, 0, 1, 1, 0,
         1, 1, 1, 1, 1, 1, 1, 1,
         1, 1, 1, 1, 1, 1, 1, 1,
         1, 1, 1, 1, 1, 1, 1, 1,
         1, 1, 1, 1, 1, 1, 1, 1,
         1, 1, 0, 0, 0, 1, 1, 1}};

    int err = vmaf_picture_alloc(pic, VMAF_PIX_FMT_YUV400P, 10, 8, 8);
    if (err) return err;
    uint16_t *data = (uint16_t *) pic->data[0];
    int stride = pic->stride[0] >> 1;
    for (unsigned i = 0; i < pic->h[0]; i++) {
        for (unsigned j = 0; j < pic->w[0]; j++) {
            data[i * stride + j] = sample_pic[pic_index][count++];
        }
    }
    return 0;
}


/* Preprocessing functions */
static char *test_anti_dithering_filter()
{
    VmafPicture pic, filtered_pic;

    int err = 0;
    err |= get_sample_image(&pic, 0);
    err |= get_sample_image(&filtered_pic, 1);
    mu_assert("test_anti_dithering_filter alloc error", !err);
    anti_dithering_filter(&pic, pic.w[0], pic.h[0]);
    bool equal = pic_data_equality(&pic, &filtered_pic);
    mu_assert("anti_dithering_filter output pic wrong", equal);

    vmaf_picture_unref(&pic);
    vmaf_picture_unref(&filtered_pic);

    return NULL;
}

/* Banding detection functions */
static char *test_decimate()
{
    VmafPicture pic;
    int err = get_sample_image(&pic, 0);
    mu_assert("test_decimate alloc error", !err);

    uint16_t *data = pic.data[0];
    ptrdiff_t stride = pic.stride[0] >> 1;
    uint16_t width = pic.w[0]>>1;
    uint16_t height = pic.h[0]>>1;

    decimate(&pic, width, height);

    mu_assert("decimate pic wrong pixel value (0,0)", data[0]==1);
    mu_assert("decimate pic wrong pixel value (1,0)", data[1]==0);
    mu_assert("decimate pic wrong pixel value (0,1)", data[stride]==0);
    mu_assert("decimate pic wrong pixel value (1,1)", data[1+stride]==0);

    vmaf_picture_unref(&pic);

    return NULL;
}

/* Banding detection functions */
static char *test_decimate_generic()
{
    VmafPicture pic;
    int err = 0;
    err |= get_sample_image(&pic, 0);
    mu_assert("test_decimate_generic alloc #1 error", !err);

    VmafPicture out_pic;
    err |= vmaf_picture_alloc(&out_pic, VMAF_PIX_FMT_YUV400P, 10, 2, 2);
    mu_assert("test_decimate_generic alloc #2 error", !err);

    pic.bpc = 10;
    decimate_generic_uint16_and_convert_to_10b(&pic, &out_pic, out_pic.w[0], out_pic.h[0]);

    uint16_t *data = out_pic.data[0];
    ptrdiff_t stride = out_pic.stride[0] >> 1;

    mu_assert("decimate generic 10b wrong pixel value (0,0)", data[0]==2);
    mu_assert("decimate generic 10b wrong pixel value (0,1)", data[1]==100);
    mu_assert("decimate generic 10b wrong pixel value (1,0)", data[stride]==2);
    mu_assert("decimate generic 10b wrong pixel value (1,1)", data[1+stride]==100);

    pic.bpc = 16;
    decimate_generic_uint16_and_convert_to_10b(&pic, &out_pic, out_pic.w[0], out_pic.h[0]);

    mu_assert("decimate generic 16b wrong pixel value (0,0)", data[0]==0);
    mu_assert("decimate generic 16b wrong pixel value (0,1)", data[1]==2);
    mu_assert("decimate generic 16b wrong pixel value (1,0)", data[stride]==0);
    mu_assert("decimate generic 16b wrong pixel value (1,1)", data[1+stride]==2);

    pic.bpc = 12;
    decimate_generic_uint16_and_convert_to_10b(&pic, &out_pic, out_pic.w[0], out_pic.h[0]);

    mu_assert("decimate generic 12b wrong pixel value (0,0)", data[0]==1);
    mu_assert("decimate generic 12b wrong pixel value (0,1)", data[1]==25);
    mu_assert("decimate generic 12b wrong pixel value (1,0)", data[stride]==1);
    mu_assert("decimate generic 12b wrong pixel value (1,1)", data[1+stride]==25);

    pic.bpc = 9;
    decimate_generic_9b_and_convert_to_10b(&pic, &out_pic, out_pic.w[0], out_pic.h[0]);

    mu_assert("decimate generic 9b to 10b wrong pixel value (0,0)", data[0]==4);
    mu_assert("decimate generic 9b to 10b wrong pixel value (0,1)", data[1]==200);
    mu_assert("decimate generic 9b to 10b wrong pixel value (1,0)", data[stride]==4);
    mu_assert("decimate generic 9b to 10b wrong pixel value (1,1)", data[1+stride]==200);

    VmafPicture out_pic_4x4;
    err |= vmaf_picture_alloc(&out_pic_4x4, VMAF_PIX_FMT_YUV400P, 10, 4, 4);
    mu_assert("test_decimate_generic alloc #3 error", !err);

    pic.bpc = 10;
    decimate_generic_uint16_and_convert_to_10b(&pic, &out_pic_4x4, out_pic_4x4.w[0], out_pic_4x4.h[0]);

    mu_assert("decimate generic 10b wrong for same dimensions", pic_data_equality(&pic, &out_pic_4x4));

    VmafPicture pic_8b;
    err |= get_sample_image_8b(&pic_8b);
    mu_assert("test_decimate_generic alloc #4 error", !err);

    pic_8b.bpc = 8;
    decimate_generic_uint8_and_convert_to_10b(&pic_8b, &out_pic, out_pic.w[0], out_pic.h[0]);

    mu_assert("decimate generic 8b to 10b wrong pixel value (0,0)", data[0]==8);
    mu_assert("decimate generic 8b to 10b wrong pixel value (0,1)", data[1]==400);
    mu_assert("decimate generic 8b to 10b wrong pixel value (1,0)", data[stride]==8);
    mu_assert("decimate generic 8b to 10b wrong pixel value (1,1)", data[1+stride]==400);

    vmaf_picture_unref(&pic);
    vmaf_picture_unref(&pic_8b);
    vmaf_picture_unref(&out_pic);
    vmaf_picture_unref(&out_pic_4x4);

    return NULL;
}

static char *test_filter_mode()
{
    VmafPicture filtered_image, image;
    enum { w = 5, h = 5 };
    uint16_t buffer[3 * w];

    int err = 0;
    err |= vmaf_picture_alloc(&filtered_image, VMAF_PIX_FMT_YUV400P, 10, w, h);
    err |= vmaf_picture_alloc(&image, VMAF_PIX_FMT_YUV400P, 10, w, h);
    mu_assert("test_filter_mode alloc error", !err);

    uint16_t *data = image.data[0];
    ptrdiff_t stride = image.stride[0]>>1;
    uint16_t *filtered_data = filtered_image.data[0];
    ptrdiff_t output_stride = filtered_image.stride[0]>>1;

    data[1 * stride + 2] = 1; data[2 * stride + 2] = 1;
    data[1 * stride + 3] = 1; data[3 * stride + 3] = 1;
    memcpy(filtered_data, data, stride * h * sizeof(uint16_t));
    filter_mode(&filtered_image, w, h, buffer);
    mu_assert("filter_mode: all zeros", data_pic_sum(&filtered_image)==0);

    data[3 * stride + 4] = 1;
    memcpy(filtered_data, data, stride * h * sizeof(uint16_t));
    filter_mode(&filtered_image, w, h, buffer);

    mu_assert("filter_mode: one one sum check", data_pic_sum(&filtered_image)==1);
    mu_assert("filter_mode: zero (3,3) check", filtered_data[3 * output_stride + 3]==0);
    mu_assert("filter_mode: one (2,3) check", filtered_data[2 * output_stride + 3]==1);

    data[0 * stride + 0] = 2;
    data[0 * stride + 1] = 1;
    memcpy(filtered_data, data, stride * h * sizeof(uint16_t));
    filter_mode(&filtered_image, w, h, buffer);
    mu_assert("filter_mode: two in the corner check", filtered_data[0 * output_stride + 0]==2);
    data[1 * stride + 0] = 1;
    memcpy(filtered_data, data, stride * h * sizeof(uint16_t));
    filter_mode(&filtered_image, w, h, buffer);
    mu_assert("filter_mode: two in the corner and adjacent one check", filtered_data[0 * output_stride + 1]==1);
    data[2 * stride + 0] = 2;
    memcpy(filtered_data, data, stride * h * sizeof(uint16_t));
    filter_mode(&filtered_image, w, h, buffer);
    mu_assert("filter_mode: two in corner and edge check", filtered_data[1 * output_stride + 0]==2);

    vmaf_picture_unref(&image);
    vmaf_picture_unref(&filtered_image);

    return NULL;
}

static char *test_get_mask_index()
{
    uint16_t index = get_mask_index(3840, 2160, 7);
    mu_assert("get_mask_index wrong index for (3840, 2160)", index==24);
    index = get_mask_index(2560, 1440, 7);
    mu_assert("get_mask_index wrong index for (2560, 1440)", index==22);
    index = get_mask_index(1980, 1080, 7);
    mu_assert("get_mask_index wrong index for (1980, 1080)", index==21);
    index = get_mask_index(1280, 720, 7);
    mu_assert("get_mask_index wrong index for (1280, 720)", index==19);
    index = get_mask_index(960, 540, 7);
    mu_assert("get_mask_index wrong index for (960, 540)", index==18);
    index = get_mask_index(640, 360, 7);
    mu_assert("get_mask_index wrong index for (640, 360)", index==16);
    index = get_mask_index(480, 270, 7);
    mu_assert("get_mask_index wrong index for (480, 270)", index==15);
    index = get_mask_index(320, 180, 7);
    mu_assert("get_mask_index wrong index for (320, 180)", index==13);
    index = get_mask_index(6000, 4000, 7);
    mu_assert("get_mask_index wrong index for (6000, 4000)", index==27);
    index = get_mask_index(960, 540, 5);
    mu_assert("get_mask_index wrong index for (960, 540)", index==6);
    return NULL;
}

static char *test_get_spatial_mask_for_index()
{
    VmafPicture image, mask;
    uint16_t filter_size = 3;
    unsigned width = 4, height = 4;
    uint8_t counts[(3 + 1) * CAMBI_MASK_COUNTS_STRIDE(4)];
    int err = 0;

    err |= get_sample_image(&image, 3);
    mu_assert("test_get_spatial_mask_for_index alloc #1 error", !err);

    err |= get_sample_image(&mask, 3);
    mu_assert("test_get_spatial_mask_for_index alloc #2 error", !err);

    get_spatial_mask_for_index(&image, &mask, counts, 2, filter_size, width, height, cambi_count_equal_row, cambi_mask_row);
    mu_assert("spatial_mask_for_index wrong mask for index=2, image=3", data_pic_sum(&mask)==14);
    get_spatial_mask_for_index(&image, &mask, counts, 1, filter_size, width, height, cambi_count_equal_row, cambi_mask_row);
    mu_assert("spatial_mask_for_index wrong mask for index=1, image=3", data_pic_sum(&mask)==16);
    get_spatial_mask_for_index(&image, &mask, counts, 0, filter_size, width, height, cambi_count_equal_row, cambi_mask_row);
    mu_assert("spatial_mask_for_index wrong mask for index=0, image=3", data_pic_sum(&mask)==16);

    vmaf_picture_unref(&image);

    err |= get_sample_image(&image, 4);
    mu_assert("test_get_spatial_mask_for_index alloc #3 error", !err);

    get_spatial_mask_for_index(&image, &mask, counts, 3, filter_size, width, height, cambi_count_equal_row, cambi_mask_row);
    mu_assert("spatial_mask_for_index wrong mask for index=3, image=4", data_pic_sum(&mask)==0);
    get_spatial_mask_for_index(&image, &mask, counts, 2, filter_size, width, height, cambi_count_equal_row, cambi_mask_row);
    mu_assert("spatial_mask_for_index wrong mask for index=2, image=4", data_pic_sum(&mask)==6);
    get_spatial_mask_for_index(&image, &mask, counts, 1, filter_size, width, height, cambi_count_equal_row, cambi_mask_row);
    mu_assert("spatial_mask_for_index wrong mask for index=1, image=4", data_pic_sum(&mask)==9);

    vmaf_picture_unref(&image);
    vmaf_picture_unref(&mask);

    return NULL;
}

static char *test_calculate_c_values()
{
    VmafPicture input, mask;
    float combined_c_values[16];
    float expected_values[16] = {0.6666667, 2.0, 0.0, 0.0, 2.4, 3.4285715, 2.4, 0.0,
                                 2.6666667, 3.75, 3.0, 0.0, 2.0, 2.4, 2.0, 0.0};
    unsigned width = 4, height = 4;
    uint16_t tvi_for_diff[4] = {178, 305, 432, 559};
    uint16_t vlt_luma = 0;
    uint16_t window_size = 3;
    const uint16_t num_diffs = 4;
    uint16_t histograms[4*1032 + CAMBI_HISTOGRAM_SPARE];

    uint16_t *diffs_to_consider = NULL;
    int *diff_weights = NULL;
    int *all_diffs = NULL;
    int err = 0;

    set_contrast_arrays(num_diffs, &diffs_to_consider, &diff_weights, &all_diffs);
    err |= get_sample_image(&input, 0);
    mu_assert("test_calculate_c_values alloc #1 error", !err);
    err |= get_sample_image(&mask, 8);
    mu_assert("test_calculate_c_values alloc #2 error", !err);

    calculate_c_values(&input, &mask, combined_c_values, histograms, window_size,
                       num_diffs, tvi_for_diff, vlt_luma, diff_weights, all_diffs, width, height, NULL);

    for (unsigned i=0; i<16; i++) {
        mu_assert("calculate_c_values error ws=3",
            almost_equal(combined_c_values[i], expected_values[i]));
    }

    VmafPicture input_8x8, mask_8x8;
    float combined_c_values_8x8[64];
    err |= get_sample_image_8x8(&input_8x8, 0);
    mu_assert("test_calculate_c_values alloc #3 error", !err);
    err |= get_sample_image_8x8(&mask_8x8, 1);
    mu_assert("test_calculate_c_values alloc #4 error", !err);
    window_size = 9;
    uint16_t histograms_8x8[8*1032 + CAMBI_HISTOGRAM_SPARE];
    calculate_c_values(&input_8x8, &mask_8x8, combined_c_values_8x8, histograms_8x8,
                       window_size, num_diffs, tvi_for_diff, vlt_luma, diff_weights, all_diffs, 8, 8, NULL);

    double sum = 0;
    for (unsigned i = 0; i < 64; i++) {
        sum += combined_c_values_8x8[i];
    }
    mu_assert("combined_c_values 8x8 error", almost_equal(sum, 195.382527));

    vmaf_picture_unref(&input);
    vmaf_picture_unref(&mask);
    vmaf_picture_unref(&input_8x8);
    vmaf_picture_unref(&mask_8x8);

    aligned_free(diffs_to_consider);
    aligned_free(diff_weights);
    aligned_free(all_diffs);

    return NULL;
}

static unsigned run_random(unsigned *state)
{
    *state = *state * 1103515245u + 12345u;
    return *state >> 8;
}

/* The SIMD search for runs counts what plain C does, with every row of the
 * windows: rows of runs of 1 to 40 columns, a third of them as in the first
 * row, with masked columns and values on both sides of the band. */
#if ARCH_AARCH64
static char *test_update_histograms()
{
    static const int widths[] = { 5, 16, 31, 48, 100, 127 };
    enum { STRIDE = 128, BAND_BASE = 100, BAND_SIZE = 6, SIZE = 127 * BAND_SIZE + CAMBI_HISTOGRAM_SPARE };
    uint16_t image[2 * STRIDE], mask[2 * STRIDE], expected[SIZE], counts[SIZE];
    unsigned state = 1;
    vmaf_init_cpu();
    if (!(vmaf_get_cpu_flags() & VMAF_ARM_CPU_FLAG_NEON)) return NULL;
    for (int n = 0; n < 3000; n++) {
        for (int row = 0; row < 2; row++) {
            for (int j = 0; j < STRIDE;) {
                const int length = 1 + run_random(&state) % 40, end = MIN(j + length, STRIDE);
                const int value = BAND_BASE - 2 + run_random(&state) % (BAND_SIZE + 4);
                const int masked = run_random(&state) % 4 == 0, as_above = row && run_random(&state) % 3 == 0;
                for (; j < end; j++) {
                    image[row * STRIDE + j] = as_above ? image[j] : value;
                    mask[row * STRIDE + j] = as_above ? mask[j] : !masked;
                }
            }
        }
        const int width = widths[n % 6], pad_size = n % 4 ? 16 : 32;
        const int leaving = n % 5 == 1 ? CAMBI_NO_ROW : 0, entering = n % 5 == 2 ? CAMBI_NO_ROW : 1;
        for (int i = 0; i < SIZE; i++)
            counts[i] = expected[i] = run_random(&state);
        update_histograms(expected, image, mask, leaving, entering, width, STRIDE, pad_size, BAND_BASE, BAND_SIZE);
        cambi_update_histograms_neon(counts, image, mask, leaving, entering, width, STRIDE, pad_size, BAND_BASE, BAND_SIZE);
        mu_assert("the SIMD update_histograms is not update_histograms", !memcmp(counts, expected, sizeof(counts)));
    }
    return NULL;
}
#endif

#if ARCH_X86
/* Rows of runs of 1 to 40 columns with values from `first` to first + n - 1, a
 * third of them as in the row above. Three quarters of the runs are masked, so
 * that many groups of 16 columns do not count. */
static void fill_runs(VmafPicture *image, VmafPicture *mask, int first, int n, unsigned *state)
{
    const ptrdiff_t stride = image->stride[0] / 2;
    const int width = image->w[0];
    uint16_t *values = image->data[0], *counts = mask->data[0];
    for (unsigned row = 0; row < image->h[0]; row++, values += stride, counts += stride) {
        for (int j = 0; j < width;) {
            const int length = 1 + run_random(state) % 40, end = MIN(j + length, width);
            const int value = first + run_random(state) % n, counted = run_random(state) % 4 == 0;
            const int as_above = row && run_random(state) % 3 == 0;
            for (; j < end; j++) {
                values[j] = as_above ? values[j - stride] : value;
                counts[j] = as_above ? counts[j - stride] : counted;
            }
        }
    }
}

/* The numbers of differences, and the values that count (max(vlt_luma - 3 *
 * num_diffs + 1, 0) to the last tvi) with pictures that go over both ends. */
static const struct {
    int num_diffs, vlt_luma, last_tvi, first_value, n_values;
} c_value_bands[] = {
    { 4, 0, 105, 98, 10 }, { 4, 100, 105, 86, 22 },
    { 32, 0, 60, 0, 70 },   /* the most differences; values below them */
    { 4, 200, 105, 98, 10 },  /* no value counts: a high cambi_vis_lum_threshold */
};

/* calculate_c_values_avx2 gives the groups it calculates and leaves the others
 * as they are, which have no pixel that counts: with those cleared, all
 * c-values are plain C's. Pictures of one word of groups a row and of two. */
static char *avx2_c_values_are_the_scalar_ones(int band, unsigned *state)
{
    static const int widths[] = { 1, 15, 16, 17, 100, 1023, 1024, 1025, 1100 };
    static const int window_sizes[] = { 3, 15, 31, 65 };
    enum { MAX_WIDTH = 1100, HEIGHT = 40, MAX_BAND = 106, SIZE = MAX_WIDTH * HEIGHT };
    static float expected[SIZE], c_values[SIZE];
    static uint16_t histograms[MAX_WIDTH * MAX_BAND + CAMBI_HISTOGRAM_SPARE];
    const int num_diffs = c_value_bands[band].num_diffs, vlt_luma = c_value_bands[band].vlt_luma;
    const bool none_counts = vlt_luma - 3 * num_diffs + 1 > c_value_bands[band].last_tvi;
    uint64_t groups[CAMBI_GROUP_WORDS(MAX_WIDTH) * HEIGHT];
    uint16_t tvi_for_diff[32], *diffs = NULL;
    int *weights = NULL, *all_diffs = NULL;
    unsigned skipped = 0, banding = 0;
    mu_assert("c-values alloc error", !set_contrast_arrays(num_diffs, &diffs, &weights, &all_diffs));
    for (int d = 0; d < num_diffs; d++)
        tvi_for_diff[d] = c_value_bands[band].last_tvi - (num_diffs - 1) + d;
    for (int n = 0; n < 36; n++) {
        const int width = widths[n % 9], window_size = window_sizes[n % 4], size = width * HEIGHT;
        VmafPicture image, mask;
        int err = vmaf_picture_alloc(&image, VMAF_PIX_FMT_YUV400P, 10, width, HEIGHT);
        err |= vmaf_picture_alloc(&mask, VMAF_PIX_FMT_YUV400P, 10, width, HEIGHT);
        mu_assert("c-values alloc error", !err);
        fill_runs(&image, &mask, c_value_bands[band].first_value, c_value_bands[band].n_values, state);
        for (int i = 0; i < size; i++) {
            c_values[i] = -1.0f;
            expected[i] = 0.0f;
        }
        if (!none_counts)  /* plain C's uint16_t band size would be nearly 65536, more than histograms has */
            calculate_c_values(&image, &mask, expected, histograms, window_size, num_diffs, tvi_for_diff, vlt_luma,
                               weights, all_diffs, width, HEIGHT, NULL);
        calculate_c_values_avx2(&image, &mask, c_values, histograms, window_size, num_diffs, tvi_for_diff, vlt_luma,
                                weights, all_diffs, width, HEIGHT, groups);
        for (int i = 0; i < size; i++) {
            skipped += c_values[i] == -1.0f;
            banding += expected[i] > 0.0f;
        }
        cambi_clear_other_groups(c_values, groups, width, HEIGHT);
        mu_assert("calculate_c_values_avx2 is not calculate_c_values", !memcmp(c_values, expected, size * sizeof(float)));
        vmaf_picture_unref(&image);
        vmaf_picture_unref(&mask);
    }
    mu_assert("no group was skipped", skipped > 0);
    mu_assert("no banding to compare", banding > 0 || none_counts);
    aligned_free(diffs);
    aligned_free(weights);
    aligned_free(all_diffs);
    return NULL;
}

static char *test_avx2_c_values_are_the_scalar_ones()
{
    unsigned state = 1;
    vmaf_init_cpu();
    if (!(vmaf_get_cpu_flags() & VMAF_X86_CPU_FLAG_AVX2)) return NULL;
    for (size_t band = 0; band < sizeof c_value_bands / sizeof c_value_bands[0]; band++) {
        char *message = avx2_c_values_are_the_scalar_ones((int)band, &state);
        if (message) return message;
    }
    return NULL;
}
#endif

/* A picture with fewer rows or columns than half the window, as a very wide or
 * narrow one has at the small scales (354x16's last scale has 1 row, the window
 * 3 pixels on each side): nothing is written outside its c-values, and they are
 * those of the same pixels in a larger picture that is masked around them. The
 * pixels below and right of the picture, left from the scale before, do not
 * count. */
static char *test_smaller_than_half_the_window()
{
    enum { LARGE = 24, SMALL = 9, GUARD = 8 * LARGE, NUM_DIFFS = 4 };
    const uint16_t tvi_for_diff[NUM_DIFFS] = { 178, 305, 432, 559 };
    uint16_t *diffs = NULL, *histograms = malloc((LARGE * 560 + CAMBI_HISTOGRAM_SPARE) * sizeof(uint16_t));
    int *weights = NULL, *all_diffs = NULL;
    float expected[LARGE * LARGE], buffer[GUARD + LARGE * LARGE + GUARD];
    uint64_t groups[CAMBI_GROUP_WORDS(LARGE) * LARGE];
    VmafPicture image, mask, large_mask;
    VmafCalcCValues passes[2] = { calculate_c_values };
    int err = set_contrast_arrays(NUM_DIFFS, &diffs, &weights, &all_diffs);
    err |= vmaf_picture_alloc(&image, VMAF_PIX_FMT_YUV400P, 10, LARGE, LARGE);
    err |= vmaf_picture_alloc(&mask, VMAF_PIX_FMT_YUV400P, 10, LARGE, LARGE);
    err |= vmaf_picture_alloc(&large_mask, VMAF_PIX_FMT_YUV400P, 10, LARGE, LARGE);
    mu_assert("test_smaller_than_half_the_window alloc error", !err && histograms);
    vmaf_init_cpu();
#if ARCH_X86
    if (vmaf_get_cpu_flags() & VMAF_X86_CPU_FLAG_AVX2) passes[1] = calculate_c_values_avx2;
#elif ARCH_AARCH64
    if (vmaf_get_cpu_flags() & VMAF_ARM_CPU_FLAG_NEON) passes[1] = calculate_c_values_neon;
#endif
    const ptrdiff_t stride = image.stride[0] / 2;
    for (int i = 0; i < LARGE * stride; i++) {
        ((uint16_t *) image.data[0])[i] = 100 + i % stride % 3;
        ((uint16_t *) mask.data[0])[i] = 1;
    }
    for (int n = 0; n < 2 * SMALL; n++) {
        const int width = n < SMALL ? LARGE : n - SMALL + 1, height = n < SMALL ? n + 1 : LARGE;
        memset(large_mask.data[0], 0, LARGE * large_mask.stride[0]);
        for (int i = 0; i < height; i++)
            memcpy((uint16_t *) large_mask.data[0] + i * stride, mask.data[0], width * sizeof(uint16_t));
        for (int window_size = 3; window_size <= 2 * SMALL + 7; window_size += 2) {
            calculate_c_values(&image, &large_mask, expected, histograms, window_size, NUM_DIFFS, tvi_for_diff, 0,
                               weights, all_diffs, LARGE, LARGE, NULL);
            mu_assert("no banding to compare", width == 1 || expected[0] > 0.0f);
            for (int p = 0; p < 2 && passes[p]; p++) {
                for (int i = 0; i < GUARD + LARGE * LARGE + GUARD; i++)
                    buffer[i] = -1.0f;
                passes[p](&image, &mask, &buffer[GUARD], histograms, window_size, NUM_DIFFS, tvi_for_diff, 0, weights,
                          all_diffs, width, height, groups);
#if ARCH_X86
                if (p) cambi_clear_other_groups(&buffer[GUARD], groups, width, height);
#endif
                for (int i = 0; i < height; i++)
                    mu_assert("c-values of a small picture",
                              !memcmp(&buffer[GUARD + i * width], &expected[i * LARGE], width * sizeof(float)));
                for (int i = 0; i < GUARD; i++)
                    mu_assert("c-values written outside the picture",
                              buffer[i] == -1.0f && buffer[GUARD + height * width + i] == -1.0f);
            }
        }
    }
    vmaf_picture_unref(&image);
    vmaf_picture_unref(&mask);
    vmaf_picture_unref(&large_mask);
    aligned_free(diffs);
    aligned_free(weights);
    aligned_free(all_diffs);
    free(histograms);
    return NULL;
}

static char *test_c_value_pixel()
{
    uint16_t histogram[10] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
    uint16_t value = 2;
    int diffs[5] = {-2, -1, 0, 1, 2};
    uint16_t tvi_thresholds[2] = {2, 3};
    uint16_t vlt_luma = 0;
    int diff_weights[2] = {1, 2};
    uint16_t num_diffs = 2;
    float c_value;

    c_value = c_value_pixel(histogram, value, diff_weights, diffs, num_diffs, tvi_thresholds, vlt_luma, 0, 10, 0, 1);
    mu_assert("c_value_all_diffs for value=2, weights=2,3", almost_equal(c_value, 2.6666667));

    diff_weights[0] = 4;
    diff_weights[1] = 5;
    c_value = c_value_pixel(histogram, value, diff_weights, diffs, num_diffs, tvi_thresholds, vlt_luma, 0, 10, 0, 1);
    mu_assert("c_value_all_diffs for value=2, weights=4,5", almost_equal(c_value, 6.6666667));

    value = 4;
    c_value = c_value_pixel(histogram, value, diff_weights, diffs, num_diffs, tvi_thresholds, vlt_luma, 0, 10, 0, 1);
    mu_assert("c_value_all_diffs for value=4, weights=4,5", almost_equal(c_value, 0));

    value = 2;
    vlt_luma = 5;
    c_value = c_value_pixel(histogram, value, diff_weights, diffs, num_diffs, tvi_thresholds, vlt_luma, 0, 10, 0, 1);
    mu_assert("c_value_all_diffs for value=2, weights=4,5", almost_equal(c_value, 0));
    return NULL;
}

/* A run's update is each of its columns counted alone in the windows that
 * reach it, at the picture's edges too, and nothing past the last of them:
 * runs of 1 to 200 columns, also longer than the window, in pictures also
 * narrower than it. */
static char *test_update_run()
{
    static const int widths[] = { 1, 7, 16, 17, 33, 64, 250, 333 };
    static const int pad_sizes[] = { 1, 4, 8, 16, 29, 32 };
    enum { MAX_WIDTH = 333 };
    uint16_t start[MAX_WIDTH + CAMBI_HISTOGRAM_SPARE], expected[MAX_WIDTH + CAMBI_HISTOGRAM_SPARE];
    uint16_t counts[MAX_WIDTH + CAMBI_HISTOGRAM_SPARE];
    unsigned state = 1;
    VmafRunUpdater simd = NULL;
    vmaf_init_cpu();
#if ARCH_X86
    if (vmaf_get_cpu_flags() & VMAF_X86_CPU_FLAG_AVX2) simd = cambi_update_run_avx2;
#elif ARCH_AARCH64
    if (vmaf_get_cpu_flags() & VMAF_ARM_CPU_FLAG_NEON) simd = cambi_update_run_neon;
#endif
    for (int n = 0; n < 4000; n++) {
        const int width = widths[run_random(&state) % 8], pad_size = pad_sizes[run_random(&state) % 6];
        const int cols = MAX(width, pad_size);
        const int first = run_random(&state) % cols, last = MIN(first + n % 200, cols - 1);
        const int sign = run_random(&state) % 2 ? 1 : -1;
        for (int i = 0; i < width + CAMBI_HISTOGRAM_SPARE; i++)
            expected[i] = start[i] = run_random(&state) % 4 ? run_random(&state) % 70 : run_random(&state);
        for (int j = first; j <= last; j++)
            for (int i = MAX(j - pad_size, 0); i < MIN(j + pad_size + 1, width); i++)
                expected[i] += sign;
        const size_t size = (width + CAMBI_HISTOGRAM_SPARE) * sizeof(*counts);
        memcpy(counts, start, size);
        update_run(counts, first, last, pad_size, width, sign);
        mu_assert("update_run is not its columns one by one", !memcmp(counts, expected, size));
        if (simd) {
            memcpy(counts, start, size);
            simd(counts, first, last, pad_size, width, sign);
            mu_assert("the SIMD update_run is not its columns one by one", !memcmp(counts, expected, size));
        }
    }
    return NULL;
}

static char *test_spatial_pooling()
{
    float arr[12] = {0, 1, 2, 3, 4, 5, 10, 7, 8, 9, 6, 11};

    double average = spatial_pooling(arr, 0, 4, 3);
    mu_assert("spatial_pooling for topk=0", average==11);

    average = spatial_pooling(arr, 0.1, 4, 3);
    mu_assert("spatial_pooling for topk=0.1", average==11);

    average = spatial_pooling(arr, 0.2, 4, 3);
    mu_assert("spatial_pooling for topk=0.2", average==10.5);

    average = spatial_pooling(arr, 1.0, 4, 3);
    mu_assert("spatial_pooling for topk=1.0", average==5.5);

    return NULL;
}

static char *test_quick_select()
{
    float arr[12] = {0, 1, 2, 3, 4, 5, 10, 7, 8, 9, 6, 11};
    int kth = 5;

    quick_select(arr, 12, 5);

    mu_assert("quick_select error value entry kth=5", arr[kth]==6);
    for (int i=0; i<kth; i++)
        mu_assert("quick_select larger values for index<kth", arr[i]>=arr[kth]);

    for (int i=kth+1; i<12; i++)
        mu_assert("quick_select smaller values for index>kth", arr[i]<=arr[kth]);


    return NULL;
}

/* upstream's quick_select, one value at a time */
static void plain_quick_select(float *arr, int n, int k)
{
    int left = 0, right = n - 1;
    while (n != k && left < right) {
        const float pivot = arr[k];
        int i = left, j = right;
        do {
            while (arr[i] > pivot) i++;
            while (arr[j] < pivot) j--;
            if (i <= j) {
                SWAP_FLOATS(arr[i], arr[j]);
                i++;
                j--;
            }
        } while (i <= j);
        if (j < k) left = i;
        if (k < i) right = j;
    }
}

static char *test_quick_select_in_blocks_orders_as_the_plain_one()
{
    /* the order decides the last bits of the sum: the whole arrays must be equal */
    static const int counts[] = { 1, 2, 255, 256, 257, 511, 640, 1000, 5003 };
    static const unsigned ranges[] = { 1, 2, 7, 1000, 1u << 22 };  /* few values: many equal to the pivot */
    static float got[5003], want[5003];
    uint32_t state = 3;
    for (size_t c = 0; c < sizeof counts / sizeof counts[0]; c++) {
        for (size_t r = 0; r < sizeof ranges / sizeof ranges[0]; r++) {
            const int n = counts[c];
            for (int tenth = 0; tenth <= 10; tenth++) {
                const int k = tenth == 10 ? n - 1 : n * tenth / 10;
                for (int i = 0; i < n; i++) {
                    state = state * 1664525u + 1013904223u;
                    got[i] = want[i] = (float)((state >> 10) % ranges[r]);
                }
                quick_select(got, n, k);
                plain_quick_select(want, n, k);
                mu_assert("quick_select orders the values differently", !memcmp(got, want, n * sizeof got[0]));
            }
        }
    }
    return NULL;
}

static char *test_average_topk_elements()
{
    float arr[12] = {11, 10, 9, 8, 7, 6, 1, 2, 3, 4, 5, 0};
    double average;

    average = average_topk_elements(arr, 1);
    mu_assert("average_topk_elements topk_elements=1", average==11);

    average = average_topk_elements(arr, 2);
    mu_assert("average_topk_elements topk_elements=2", average==10.5);

    average = average_topk_elements(arr, 12);
    mu_assert("average_topk_elements topk_elements=12", average==5.5);

    return NULL;
}

static char *test_get_pixels_in_window()
{
    uint16_t pixels_in_window;
    pixels_in_window = get_pixels_in_window(62);
    mu_assert("pixels_in_window for length 62", pixels_in_window==3969);
    pixels_in_window = get_pixels_in_window(63);
    mu_assert("pixels_in_window for length 63", pixels_in_window==3969);
    pixels_in_window = get_pixels_in_window(65);
    mu_assert("pixels_in_window for length 65", pixels_in_window==4225);
    return NULL;
}

static char *test_weight_scores_per_scale()
{
    double scores_per_scale[NUM_SCALES] = {10000, 1000, 100, 10, 1};
    double score = weight_scores_per_scale(scores_per_scale, (uint16_t) 10);
    mu_assert("weight_scores_per_scale cambi score", almost_equal(score, 16842.1));
    return NULL;
}

static char *test_adjust_window_size()
{
    bool cambi_high_res_speedup = false;
    uint16_t window_size = 63;
    adjust_window_size(&window_size, 3840, 2160, cambi_high_res_speedup);
    mu_assert("adjusted window size for input=(3840, 2160), ws=63", window_size==63);

    window_size = 63;
    adjust_window_size(&window_size, 2560, 1440, cambi_high_res_speedup);
    mu_assert("adjusted window size for input=(2560, 1440), ws=63", window_size==43);

    window_size = 63;
    adjust_window_size(&window_size, 1920, 1080, cambi_high_res_speedup);
    mu_assert("adjusted window size for input=(1920, 1080), ws=63", window_size==31);

    window_size = 63;
    adjust_window_size(&window_size, 1280, 720, cambi_high_res_speedup);
    mu_assert("adjusted window size for input=(1280, 720), ws=63", window_size==21);

    window_size = 63;
    adjust_window_size(&window_size, 960, 540, cambi_high_res_speedup);
    mu_assert("adjusted window size for input=(960, 540), ws=63", window_size==15);

    window_size = 63;
    adjust_window_size(&window_size, 640, 360, cambi_high_res_speedup);
    mu_assert("adjusted window size for input=(640, 360), ws=63", window_size==11);

    window_size = 63;
    adjust_window_size(&window_size, 480, 270, cambi_high_res_speedup);
    mu_assert("adjusted window size for input=(480, 270), ws=63", window_size==7);

    window_size = 63;
    adjust_window_size(&window_size, 320, 180, cambi_high_res_speedup);
    mu_assert("adjusted window size for input=(320, 180), ws=63", window_size==5);

    window_size = 63;
    adjust_window_size(&window_size, 6000, 4000, cambi_high_res_speedup);
    mu_assert("adjusted window size for input=(6000, 4000), ws=63", window_size==105);

    window_size = 60;
    adjust_window_size(&window_size, 1920, 1080, cambi_high_res_speedup);
    mu_assert("adjusted window size for input=(1920, 1080), ws=60", window_size==31);

    window_size = 31;
    adjust_window_size(&window_size, 1280, 720, cambi_high_res_speedup);
    mu_assert("adjusted window size for input=(1280, 720), ws=31", window_size==11);

    cambi_high_res_speedup = true;
    window_size = 63;
    adjust_window_size(&window_size, 3840, 2160, cambi_high_res_speedup);
    mu_assert("adjusted window size for (3840, 2160), ws=63, cambi_high_res_speedup", window_size==33);

    window_size = 63;
    adjust_window_size(&window_size, 2560, 1440, cambi_high_res_speedup);
    mu_assert("adjusted window size for (2560, 1440), ws=63, cambi_high_res_speedup", window_size==21);

    window_size = 63;
    adjust_window_size(&window_size, 6000, 4000, cambi_high_res_speedup);
    mu_assert("adjusted window size for (6000, 4000), ws=63, cambi_high_res_speedup", window_size==53);

    return NULL;
}


/* Visibility threshold functions */
static char *test_get_tvi_for_diff()
{
    VmafLumaRange range_10b_limited;
    vmaf_luminance_init_luma_range(&range_10b_limited, 10, VMAF_PIXEL_RANGE_LIMITED);

    int tvi = get_tvi_for_diff(1, 0.019, 10, range_10b_limited, vmaf_luminance_bt1886_eotf);
    mu_assert("tvi_for_diff 1 and bd=10", tvi==178);
    tvi = get_tvi_for_diff(2, 0.019, 10, range_10b_limited, vmaf_luminance_bt1886_eotf);
    mu_assert("tvi_for_diff 2 and bd=10", tvi==305);
    tvi = get_tvi_for_diff(3, 0.019, 10, range_10b_limited, vmaf_luminance_bt1886_eotf);
    mu_assert("tvi_for_diff 3 and bd=10", tvi==432);
    tvi = get_tvi_for_diff(4, 0.019, 10, range_10b_limited, vmaf_luminance_bt1886_eotf);
    mu_assert("tvi_for_diff 4 and bd=10", tvi==559);

    return NULL;
}


static char *test_tvi_condition()
{
    VmafLumaRange range_10b_limited;
    vmaf_luminance_init_luma_range(&range_10b_limited, 10, VMAF_PIXEL_RANGE_LIMITED);

    bool condition;
    condition = tvi_condition(177, 1, 0.019, range_10b_limited, vmaf_luminance_bt1886_eotf);
    mu_assert("tvi_condition for bitdepth 10 and diff 1", condition);
    condition = tvi_condition(178, 1, 0.019, range_10b_limited, vmaf_luminance_bt1886_eotf);
    mu_assert("tvi_condition for bitdepth 10 and diff 1", condition);
    condition = tvi_condition(179, 1, 0.019, range_10b_limited, vmaf_luminance_bt1886_eotf);
    mu_assert("tvi_condition for bitdepth 10 and diff 4", !condition);
    condition = tvi_condition(935, 4, 0.01, range_10b_limited, vmaf_luminance_bt1886_eotf);
    mu_assert("tvi_condition for bitdepth 10 and diff 4", condition);
    condition = tvi_condition(936, 4, 0.01, range_10b_limited, vmaf_luminance_bt1886_eotf);
    mu_assert("tvi_condition for bitdepth 10 and diff 4", condition);
    return NULL;
}

static char *test_set_contrast_arrays()
{
    uint16_t *diffs_to_consider = NULL;
    int *diffs_weights = NULL;
    int *all_diffs = NULL;

    int max_log_diff = 2;
    int expected_diffs_to_consider_4[4] = {1, 2, 3, 4};
    int expected_diffs_weights_4[4] = {1, 2, 3, 4};
    int expected_all_diffs_4[9] = {-4, -3, -2, -1, 0, 1, 2, 3, 4};

    int num_diffs = (1<<max_log_diff);
    set_contrast_arrays(num_diffs, &diffs_to_consider, &diffs_weights, &all_diffs);

    for (int i=0; i < num_diffs; i++) {
        mu_assert("set_contrast_arrays max_log_diff 2, error at diffs_to_consider",
                   expected_diffs_to_consider_4[i] == diffs_to_consider[i]);
        mu_assert("set_contrast_arrays max_log_diff 2, error at diffs_weights",
                   expected_diffs_weights_4[i] == diffs_weights[i]);
    }

    for (int i=0; i < 2*num_diffs + 1; i++) {
        mu_assert("set_contrast_arrays max_log_diff 2, error at all_diffs",
                   expected_all_diffs_4[i] == all_diffs[i]);
    }

    aligned_free(diffs_to_consider);
    aligned_free(diffs_weights);
    aligned_free(all_diffs);

    max_log_diff = 3;
    int expected_diffs_to_consider_8[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    int expected_diffs_weights_8[8] = {1, 2, 3, 4, 4, 5, 5, 6};
    int expected_all_diffs_8[17] = {-8, -7, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8};

    num_diffs = (1<<max_log_diff);
    set_contrast_arrays(num_diffs, &diffs_to_consider, &diffs_weights, &all_diffs);

    for (int i=0; i < num_diffs; i++) {
        mu_assert("set_contrast_arrays max_log_diff 3, error at diffs_to_consider",
                   expected_diffs_to_consider_8[i] == diffs_to_consider[i]);
        mu_assert("set_contrast_arrays max_log_diff 3, error at diffs_weights",
                   expected_diffs_weights_8[i] == diffs_weights[i]);
    }

    for (int i=0; i < 2*num_diffs + 1; i++) {
        mu_assert("set_contrast_arrays max_log_diff 3, error at all_diffs",
                   expected_all_diffs_8[i] == all_diffs[i]);
    }

    aligned_free(diffs_to_consider);
    aligned_free(diffs_weights);
    aligned_free(all_diffs);

    return NULL;
}

static char *test_tvi_hard_threshold_condition()
{
    VmafLumaRange range_10b_limited;
    vmaf_luminance_init_luma_range(&range_10b_limited, 10, VMAF_PIXEL_RANGE_LIMITED);

    enum CambiTVIBisectFlag result;
    result = tvi_hard_threshold_condition(177, 1, 0.019, range_10b_limited, vmaf_luminance_bt1886_eotf);
    mu_assert("hard threshold error for bd=10 and diff=1", result==CAMBI_TVI_BISECT_TOO_SMALL);
    result = tvi_hard_threshold_condition(178, 1, 0.019, range_10b_limited, vmaf_luminance_bt1886_eotf);
    mu_assert("hard threshold error for bd=10 and diff=1", result==CAMBI_TVI_BISECT_CORRECT);
    result = tvi_hard_threshold_condition(179, 1, 0.019, range_10b_limited, vmaf_luminance_bt1886_eotf);
    mu_assert("hard threshold error for bd=10 and diff=1", result==CAMBI_TVI_BISECT_TOO_BIG);
    result = tvi_hard_threshold_condition(305, 2, 0.019, range_10b_limited, vmaf_luminance_bt1886_eotf);
    mu_assert("hard threshold error for bd=10 and diff=2", result==CAMBI_TVI_BISECT_CORRECT);
    return NULL;
}

static char *test_get_vlt_luma()
{
    VmafLumaRange range_10b_limited;
    vmaf_luminance_init_luma_range(&range_10b_limited, 10, VMAF_PIXEL_RANGE_LIMITED);

    VmafEOTF eotf_bt1886;
    vmaf_luminance_init_eotf(&eotf_bt1886, "bt1886");

    mu_assert("vlt_luma for visibility_luminance_threshold 0", get_vlt_luma(0.0, range_10b_limited, eotf_bt1886) == 0);
    mu_assert("vlt_luma for visibility_luminance_threshold 0.06", get_vlt_luma(0.06, range_10b_limited, eotf_bt1886) == 78);
    return NULL;
}

/* libvmaf-fast: a w x h picture of random samples below 2^bpc, with flat
 * runs (equal neighbours) and the largest sample; 0 on success. */
static int random_picture(VmafPicture *pic, unsigned bpc, unsigned w, unsigned h, uint32_t seed)
{
    int err = vmaf_picture_alloc(pic, VMAF_PIX_FMT_YUV420P, bpc, w, h);
    if (err) return err;
    const unsigned peak = (1u << bpc) - 1;
    uint32_t state = seed * 2654435761u + 1;
    for (unsigned i = 0; i < h; i++) {
        for (unsigned j = 0; j < w; j++) {
            state = state * 1664525u + 1013904223u;
            unsigned v = (state >> 8) & peak;
            if ((j / 5) % 3 == 0) v = peak - (i % 7);   /* flat runs near the top */
            if (bpc > 8)
                ((uint16_t *)pic->data[0])[i * (pic->stride[0] >> 1) + j] = (uint16_t)v;
            else
                ((uint8_t *)pic->data[0])[i * pic->stride[0] + j] = (uint8_t)v;
        }
    }
    return 0;
}

/* cambi_preprocessing with the SIMD rows and with the scalar ones (CPU flags
 * masked): the same 10-bit picture or the same error. */
static int preprocessing_matches(VmafPicture *in, unsigned out_w, unsigned out_h, int enc_bitdepth)
{
    VmafPicture got, want;
    if (vmaf_picture_alloc(&got, VMAF_PIX_FMT_YUV420P, 10, out_w, out_h) ||
        vmaf_picture_alloc(&want, VMAF_PIX_FMT_YUV420P, 10, out_w, out_h))
        return 0;
    const int err_got = cambi_preprocessing(in, &got, out_w, out_h, enc_bitdepth);
    vmaf_set_cpu_flags_mask(0);
    const int err_want = cambi_preprocessing(in, &want, out_w, out_h, enc_bitdepth);
    vmaf_set_cpu_flags_mask(~0u);
    const int same = err_got == err_want && (err_got || pic_data_equality(&got, &want));
    vmaf_picture_unref(&got);
    vmaf_picture_unref(&want);
    return same;
}

static char *test_simd_preprocessing_is_the_scalar_preprocessing()
{
    /* every same-size conversion (8-, 9-, 10-bit, rounded 12- and 16-bit),
     * the anti-dithering filter after each (enc_bitdepth 8), an odd width
     * for the leftover samples, and the resizing route */
    static const unsigned depths[] = { 8, 9, 10, 12, 16 };
    const unsigned w = 203, h = 37;
    vmaf_init_cpu();
    for (size_t d = 0; d < sizeof depths / sizeof depths[0]; d++) {
        VmafPicture in;
        mu_assert("alloc", !random_picture(&in, depths[d], w, h, (uint32_t)d));
        mu_assert("preprocessing differs", preprocessing_matches(&in, w, h, depths[d]));
        mu_assert("anti-dithered preprocessing differs", preprocessing_matches(&in, w, h, 8));
        mu_assert("resized preprocessing differs", preprocessing_matches(&in, w / 2, h / 2, 8));
        vmaf_picture_unref(&in);
    }

    /* a sample above 10 bits fails both ways, in the vector part of a row
     * and in its leftover samples */
    const unsigned bad_columns[] = { 17, w - 1 };
    for (size_t c = 0; c < 2; c++) {
        VmafPicture in;
        mu_assert("alloc", !random_picture(&in, 10, w, h, 9));
        ((uint16_t *)in.data[0])[5 * (in.stride[0] >> 1) + bad_columns[c]] = 1024;
        VmafPicture out;
        mu_assert("alloc", !vmaf_picture_alloc(&out, VMAF_PIX_FMT_YUV420P, 10, w, h));
        mu_assert("a sample above 10 bits is accepted",
                  cambi_preprocessing(&in, &out, w, h, 10) == -EINVAL);
        mu_assert("validation differs", preprocessing_matches(&in, w, h, 10));
        vmaf_picture_unref(&out);
        vmaf_picture_unref(&in);
    }
    return NULL;
}

#if ARCH_X86
/* spatial_pooling_sparse's two versions on a picture of which `nonzero` values
 * are above 0, for the top k: the same decision, and the same bits of the mean.
 * The AVX2 one does not look at the groups that are not in groups[]. */
static int sparse_pooling_matches(const float *values, const float *groups_only, const uint64_t *groups,
                                  int width, int height, int nonzero, int k)
{
    const double topk = (k + 0.5) / (width * height);  /* k after the cut to an int */
    double got = -1.0, want = -1.0;
    const bool taken = spatial_pooling_sparse(values, NULL, topk, width, height, &want);
    return taken == (nonzero <= k) &&
           spatial_pooling_sparse_avx2(groups_only, groups, topk, width, height, &got) == taken &&
           !memcmp(&got, &want, sizeof got);
}

static char *test_avx2_sparse_pooling_is_the_scalar_pooling()
{
    vmaf_init_cpu();
    if (!(vmaf_get_cpu_flags() & VMAF_X86_CPU_FLAG_AVX2)) return NULL;
    /* fewer than 8 values, every width % 8 and size % 8, two words of groups, and rows shorter than the values
     * after the last 8 */
    static const struct { int w, h; } sizes[] = {
        { 1, 1 }, { 1, 5 }, { 3, 5 }, { 7, 1 }, { 8, 3 }, { 9, 9 }, { 18, 7 }, { 27, 5 }, { 36, 3 }, { 45, 11 },
        { 54, 7 }, { 63, 3 }, { 1024, 2 }, { 1031, 5 }, { 1100, 3 },
    };
    enum { MAX_SIZE = 1031 * 5 };
    static float values[MAX_SIZE], groups_only[MAX_SIZE];
    uint32_t state = 7;
    for (size_t s = 0; s < sizeof sizes / sizeof sizes[0]; s++) {
        const int width = sizes[s].w, height = sizes[s].h, n = width * height, words = CAMBI_GROUP_WORDS(width);
        for (int percent = 0; percent <= 100; percent += 20) {
            uint64_t groups[2 * 11] = { 0 };
            int nonzero = 0;
            for (int i = 0; i < n; i++) {
                const int col = i % width, group = col / CAMBI_GROUP;
                uint64_t *word = &groups[i / width * words + group / 64];
                state = state * 1664525u + 1013904223u;
                if (col % CAMBI_GROUP == 0 && (state >> 8) % 4)
                    *word |= (uint64_t) 1 << (group % 64);
                state = state * 1664525u + 1013904223u;
                const bool in_group = *word >> (group % 64) & 1;
                const bool above_0 = in_group && (int)((state >> 8) % 100) < percent;
                state = state * 1664525u + 1013904223u;
                /* 2^-30 to 2^16 with full mantissas: c-values are 0.5 to
                 * thousands, the small ones make the order of adding show */
                const float value = ldexpf(1.0f + (state >> 9) * 0x1p-23f, (int)(state % 46) - 30);
                values[i] = above_0 ? value : 0.0f;
                groups_only[i] = in_group ? values[i] : NAN;
                nonzero += above_0;
            }
            for (int k = nonzero - 1; k <= nonzero + 1; k++) {
                if (k >= 1 && k <= n)
                    mu_assert("AVX2 sparse pooling differs",
                              sparse_pooling_matches(values, groups_only, groups, width, height, nonzero, k));
            }
        }
    }
    return NULL;
}
#elif ARCH_AARCH64
/* spatial_pooling_sparse's two versions on n values of which `nonzero` are
 * above 0, for the top k: the same decision, and the same bits of the mean. */
static int sparse_pooling_matches(const float *values, int n, int nonzero, int k)
{
    const double topk = (k + 0.5) / n;  /* k after the cut to an int */
    double got = -1.0, want = -1.0;
    const bool taken = spatial_pooling_sparse(values, NULL, topk, n, 1, &want);
    return taken == (nonzero <= k) &&
           spatial_pooling_sparse_neon(values, NULL, topk, n, 1, &got) == taken &&
           !memcmp(&got, &want, sizeof got);
}

static char *test_neon_sparse_pooling_is_the_scalar_pooling()
{
    vmaf_init_cpu();
    if (!(vmaf_get_cpu_flags() & VMAF_ARM_CPU_FLAG_NEON)) return NULL;
    /* below 8, every n % 8, and more than the NEON code's blocks of 4096 */
    static const int counts[] = { 1, 2, 7, 8, 9, 18, 27, 36, 45, 54, 63, 4096, 4099, 12301 };
    static float values[12301];
    uint32_t state = 7;
    for (size_t c = 0; c < sizeof counts / sizeof counts[0]; c++) {
        const int n = counts[c];
        for (int percent = 0; percent <= 100; percent += 20) {
            int nonzero = 0;
            for (int i = 0; i < n; i++) {
                state = state * 1664525u + 1013904223u;
                const bool above_0 = (int)((state >> 8) % 100) < percent;
                state = state * 1664525u + 1013904223u;
                /* 2^-30 to 2^16 with full mantissas: c-values are 0.5 to
                 * thousands, the small ones make the order of adding show */
                const float value = ldexpf(1.0f + (state >> 9) * 0x1p-23f, (int)(state % 46) - 30);
                values[i] = above_0 ? value : i % 3 ? 0.0f : -0.0f;
                nonzero += above_0;
            }
            for (int k = nonzero - 1; k <= nonzero + 1; k++) {
                if (k >= 1 && k <= n)
                    mu_assert("NEON sparse pooling differs", sparse_pooling_matches(values, n, nonzero, k));
            }
        }
        /* a negative value and NaN, in the vectors (of the second block too) and in the tail */
        static const float bad[] = { -0.5f, -0x1p-149f, NAN };
        const int places[] = { 0, n / 2, n - 1 };
        for (int b = 0; b < 9; b++) {
            const float kept = values[places[b / 3]];
            double result;
            values[places[b / 3]] = bad[b % 3];
            mu_assert("NEON sparse pooling takes a negative value or NaN",
                      !spatial_pooling_sparse_neon(values, NULL, 1.0, n, 1, &result));
            values[places[b / 3]] = kept;
        }
        /* the smallest and the largest value above 0 */
        for (int i = 0; i < n; i++)
            values[i] = 0.0f;
        values[0] = values[n - 1] = 0x1p-149f;
        values[n / 2] = INFINITY;
        const int nonzero = n < 3 ? n : 3;
        for (int k = nonzero - 1; k <= nonzero; k++) {
            if (k >= 1)
                mu_assert("NEON sparse pooling differs at the limits", sparse_pooling_matches(values, n, nonzero, k));
        }
    }
    return NULL;
}
#endif

static char *test_validate_image_hbd()
{
    VmafPicture pic;
    int err = vmaf_picture_alloc(&pic, VMAF_PIX_FMT_YUV420P, 10, 67, 5);
    mu_assert("test_validate_image_hbd alloc error", !err);
    uint16_t *data = pic.data[0];
    ptrdiff_t stride = pic.stride[0] >> 1;
    for (unsigned i = 0; i < pic.h[0]; i++)
        for (unsigned j = 0; j < pic.w[0]; j++)
            data[i * stride + j] = (uint16_t)((i * 131 + j * 17) % 1024);
    mu_assert("validate_image_hbd accepts valid 10-bit", validate_image(&pic) == 0);

    data[2 * stride + 66] = 1023;
    mu_assert("validate_image_hbd accepts max value", validate_image(&pic) == 0);

    data[4 * stride + 66] = 1024;
    mu_assert("validate_image_hbd rejects value > max (last pixel)", validate_image(&pic) == -EINVAL);
    data[4 * stride + 66] = 5;
    data[0] = 1024;
    mu_assert("validate_image_hbd rejects value > max (first pixel)", validate_image(&pic) == -EINVAL);
    data[0] = 0;
    data[3 * stride + 31] = 0xFFFF;
    mu_assert("validate_image_hbd rejects 0xFFFF", validate_image(&pic) == -EINVAL);
    vmaf_picture_unref(&pic);

    err = vmaf_picture_alloc(&pic, VMAF_PIX_FMT_YUV420P, 16, 16, 2);
    mu_assert("test_validate_image_hbd alloc error 16-bit", !err);
    ((uint16_t *)pic.data[0])[0] = 0xFFFF;
    mu_assert("validate_image_hbd accepts any value at 16-bit", validate_image(&pic) == 0);
    vmaf_picture_unref(&pic);
    return NULL;
}

char *run_tests()
{
    /* Preprocessing functions */
    mu_run_test(test_anti_dithering_filter);
    mu_run_test(test_decimate_generic);

    /* Banding detection functions */
    mu_run_test(test_decimate);
    mu_run_test(test_filter_mode);

    mu_run_test(test_get_mask_index);
    mu_run_test(test_get_spatial_mask_for_index);

    mu_run_test(test_calculate_c_values);
    mu_run_test(test_smaller_than_half_the_window);
    mu_run_test(test_c_value_pixel);
    mu_run_test(test_update_run);
#if ARCH_AARCH64
    mu_run_test(test_update_histograms);
#elif ARCH_X86
    mu_run_test(test_avx2_c_values_are_the_scalar_ones);
#endif

    mu_run_test(test_spatial_pooling);
    mu_run_test(test_quick_select);
    mu_run_test(test_quick_select_in_blocks_orders_as_the_plain_one);
    mu_run_test(test_validate_image_hbd);
    mu_run_test(test_average_topk_elements);
#if ARCH_X86
    mu_run_test(test_avx2_sparse_pooling_is_the_scalar_pooling);
#elif ARCH_AARCH64
    mu_run_test(test_neon_sparse_pooling_is_the_scalar_pooling);
#endif
    mu_run_test(test_simd_preprocessing_is_the_scalar_preprocessing);

    mu_run_test(test_get_pixels_in_window);
    mu_run_test(test_weight_scores_per_scale);
    mu_run_test(test_adjust_window_size);

    /* Visibility threshold functions */
    mu_run_test(test_get_tvi_for_diff);
    mu_run_test(test_tvi_condition);
    mu_run_test(test_set_contrast_arrays);
    mu_run_test(test_tvi_hard_threshold_condition);
    mu_run_test(test_get_vlt_luma);

    return NULL;
}