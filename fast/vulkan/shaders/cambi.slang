// Derived from libvmaf (https://github.com/Netflix/vmaf): cambi.c and
// cambi.h, Copyright 2021-2026 Netflix, Inc., licensed under the BSD+Patent
// License (https://opensource.org/licenses/BSDplusPatent); see LICENSE at
// the root of this repository.
//
// CAMBI (VMAF v1's banding feature) of the distorted picture, as libvmaf's CPU
// code calculates it, bit for bit. One file, one step per STAGE:
//   FRONT     the picture to 10 bits (cambi_preprocessing; anti-dithering
//             below 10 bits) and the 9..15-bit validation; the zero
//             derivatives (equal to the right and lower neighbours); the
//             spatial mask (more than mask_index zero derivatives in the 7x7
//             square around, zeros outside the picture); scale 0's MODE
//   MODE      filter_mode: the mode of 3, across then down; the first and
//             last rows as they were -- of the scale before's filtered
//             picture decimated (every other row and column, its mask too)
//   CVALUES   calculate_c_values: each masked pixel's histogram of its
//             (window x window) square counted directly -- what the CPU's
//             sliding histograms hold for it -- and c_value_pixel, with the
//             CPU's reciprocal table (its entries as written, not 1.0f/i)
//   CVALUES_SLIDE  the same, the counts kept as the CPU keeps them
//   FRONT_LANES, CVALUES_LANES  FRONT and CVALUES_SLIDE for a GPU whose
//             subgroups have 32 lanes (Apple's): a tile of 32 columns is one
//             subgroup, which needs no shared memory, atomics or barriers
//   HIST      a level of the radix select of spatial_pooling's top k: the
//             c-values' bits are ordered as the floats are (all >= 0); the
//             five scales in one dispatch (as SELECT and SUM); level 0 adds
//             the values up too, by lane (LANES)
//   SELECT    the bin the k-th largest value is in, at that level (and the
//             level's bins back to 0 for the next frame)
//   SUM       the values above the k-th largest, exactly: each nonzero
//             c-value is at least 0.5, a multiple of 2^-24 -- an integer in
//             units of 2^-24 -- so their sum is exact in 64 bits, as the
//             CPU's double sum is while it is under 2^53 units (v1_host)
#include "common.slang"

[[vk::push_constant]] uniform uint pc[32];  // (FROM_IMAGE: the pictures' places in the last words, common.slang)

// The radix select's state (HIST, SELECT, SUM), in words: per scale the
// prefix and what is left of k (2 * scale); the zero c-values (10 +
// scale); whether a nonzero one was not a whole number of 2^-24 units (26 +
// scale); and whether the select is done (31 + scale): when level 0 finds the
// k-th largest among the zeros -- most c-values are 0 at high resolutions --
// it is 0, the sum above it all of them (level 0's lanes, LANES), and the
// other levels and SUM have nothing left to do.
#define STATE_INEXACT 26
#define STATE_DONE 31

// A scale's flags (its 4th slot in acc): a value not a whole number of units
// (HIST, SUM), pooled on the CPU (ARGS: KEEP copies its c-values), at most k
// values nonzero (SELECT), and scored from its lanes (ARGS).
//   LANES     the scale's c-values in units of 2^-24 summed by position, 8
//             slots a scale (HIST level 0): spatial_pooling_sparse's eight
//             accumulators, each exact in a double below 2^53 units
#define FLAG_INEXACT 1u
#define FLAG_KEEP 2u
#define FLAG_SPARSE 4u
#define FLAG_LANES 8u

// A scale's filtered image (FRONT, MODE; CVALUES read it) holds 16 bits a
// pixel, two pixels a word: its value (at most 1024; cut off at 15 bits, of
// invalid samples, whose frame fails) and, in bit 15, whether the pixel is masked. Its
// rows start on a multiple of 4 pixels, so that CVALUES_SLIDE loads four at once;
// what is past a row's last pixel is 0 or never written, nor counted.
#define MASKED 0x8000u

// The pixels from one row of a filtered image w pixels wide to the next.
int filtered_stride(int w)
{
    return (w + 3) & ~3;
}

// Pixel `at` (rows of filtered_stride) of a filtered image.
uint filtered_pixel(StructuredBuffer<uint> image, int at)
{
    return (image[at >> 1] >> ((at & 1) * 16)) & 0xFFFFu;
}

// Whether a pixel of the filtered image is counted (calculate_c_values: masked
// and in the band): its 16 bits less MASKED and the band's base, below the
// band's size (an unmasked one wraps to above it).
bool counted(uint pixel, uint bandBase, uint bandSize)
{
    return pixel - MASKED - bandBase < bandSize;
}

// filter_mode's mode of 3 (the smallest when all differ).
uint min3(uint a, uint b, uint c)
{
    if (a <= b && a <= c) return a;
    if (b <= c) return b;
    return c;
}

uint mode3(uint a, uint b, uint c)
{
    if (a == b || a == c) return a;
    if (b == c) return b;
    return min3(a, b, c);
}

#if STAGE == 14  // FRONT
// The pre-processing, the zero derivatives, the mask and scale 0's MODE in
// one pass, and DECIMATE's choice of pixels (STEP 2: every other row and
// column, for cambi_high_res_speedup; 1: all): a workgroup takes 32 x 32
// pixels of the picture and the outputs in them, and works in shared memory on
// those and the 3 + 1 + 1 pixels around them that the mask's window, the
// derivative and the anti-dithering read (40 x 40 read for 32 x 32; at STEP 1,
// tiles of 16 x 16 read 24 x 24 each, and took 1.6 times as long on an RTX
// 3070). Each picture pixel of the tile is checked against the bit depth once.
#if FROM_IMAGE
[[vk::binding(0, 0)]] Texture2D<uint> picture;  // the distorted picture
#else
[[vk::binding(0, 0)]] StructuredBuffer<uint> picture;
#endif
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> imageOut;  // scale 0's filtered image and mask (MASKED)
[[vk::binding(2, 0)]] RWStructuredBuffer<uint> acc;
// pc: w, h, strideWords, bpc, antiDither, errorSlot, maskIndex, step, outW, outH
#define CORE 32                    // a tile's pixels of the picture across and down
#define SPAN (CORE + 8)            // and with those around them it reads
#define TILE (CORE / STEP)         // its outputs across and down
#define OUTS (4 / STEP)            // a thread's outputs, side by side, whole words
#if BPC16
#define PER_WORD 2
#else
#define PER_WORD 4
#endif
#define ROW_WORDS ((SPAN + 1 + PER_WORD - 1) / PER_WORD)  // a row's words, from the sample before its first
#define LOADS ((ROW_WORDS * SPAN + 255) / 256)  // each thread's words

groupshared uint gTen[SPAN * SPAN];   // to10 of the picture; outside it, unused
groupshared uint gZeroWords[SPAN * 2];  // DERIV's flags, a bit per pixel, two words a row (0 outside the picture)

// PRE (anti_dithering_filter, if pc[4]) at local (lx, ly), picture (x, y):
// from its sample v and those right (r), below (d) and diagonally (rd).
// (Each case's value calculated and one chosen: no branches but the dispatch's.)
uint pre_of(uint v, uint r, uint d, uint rd, int lx, int ly, int x, int y)
{
    if (pc[4] == 0) return v;  // (no anti-dithering: the same for the whole dispatch)
    const int w = int(pc[0]), h = int(pc[1]);
    const bool on = lx + 1 < SPAN && ly + 1 < SPAN && uint(x) < uint(w) && uint(y) < uint(h);
    const bool right = x < w - 1, down = y < h - 1;
    const uint both = (v + r + d + rd) >> 2, onlyDown = (v + d) >> 1, onlyRight = (v + r) >> 1;
    const uint filtered = right ? (down ? both : onlyRight) : (down ? onlyDown : v);
    return on ? filtered : v;
}

uint to10_of(uint v)
{
    const uint bpc = pc[3];
    if (bpc <= 8) return v << (10 - bpc);
    if (bpc == 9) return v << 1;
    if (bpc == 10) return v;
    const uint shift = bpc - 10;
    return (v + (1u << (shift - 1))) >> shift;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 group : SV_GroupID, uint local : SV_GroupIndex)
{
    const int w = int(pc[0]), h = int(pc[1]), step = STEP;
    // The tile's picture pixels start at (u0, v0); shared memory at (u0 - 3, v0 - 3).
    const int u0 = int(group.x) * CORE, v0 = int(group.y) * CORE;
    const int ox = u0 - 3, oy = v0 - 3;
    const uint bpc = pc[3];
    // The samples a word (2 or 4) at a time, from ox - 1 (on a word: u0 is a
    // multiple of 32): every load first, then their conversion, so the loads
    // wait for memory together.
    if (local < SPAN * 2) gZeroWords[local] = 0;
#if FROM_IMAGE
    // A sample at a time from the texture.
    for (int i = int(local); i < SPAN * SPAN; i += 256) {
        const int lx = i % SPAN, ly = i / SPAN, x = ox + lx, y = oy + ly;
        uint ten = 0;
        if (x >= 0 && x < w && y >= 0 && y < h) {
            const uint raw = image_pixel(picture, x, y, int(pc[PICTURE_DISTORTED]), int(pc[PICTURE_DISTORTED + 1]));
            if (bpc > 8 && bpc < 16 && x >= u0 && x < u0 + CORE && y >= v0 && y < v0 + CORE && raw > (1u << bpc) - 1u)
                InterlockedOr(acc[2 * pc[5]], 1u);
            ten = to10_of(raw);
        }
        gTen[ly * SPAN + lx] = ten;
    }
#else
    const int firstWord = (ox - 1) / PER_WORD;  // (negative at the left edge: those words are not read)
    uint raws[LOADS];
    [unroll] for (int k = 0; k < LOADS; ++k) {
        const int i = int(local) + k * 256, lw = i % ROW_WORDS, ly = i / ROW_WORDS;
        const int x = ox - 1 + lw * PER_WORD, y = oy + ly;  // the word's first sample
        raws[k] = ly < SPAN && x + PER_WORD > 0 && x < w && y >= 0 && y < h
            ? picture[y * int(pc[2]) + firstWord + lw] : 0u;
    }
    [unroll] for (int k = 0; k < LOADS; ++k) {
        const int i = int(local) + k * 256, lw = i % ROW_WORDS, ly = i / ROW_WORDS;
        if (ly >= SPAN)
            break;
        const int y = oy + ly;
        [unroll] for (int b = 0; b < PER_WORD; ++b) {
            const int lx = lw * PER_WORD + b - 1, x = ox + lx;
            if (lx < 0 || lx >= SPAN)
                continue;
            uint ten = 0;
            if (x >= 0 && x < w && y >= 0 && y < h) {
#if BPC16
                const uint raw = (raws[k] >> (b * 16)) & 0xFFFFu;
#else
                const uint raw = (raws[k] >> (b * 8)) & 0xFFu;
#endif
                if (bpc > 8 && bpc < 16 && x >= u0 && x < u0 + CORE && y >= v0 && y < v0 + CORE && raw > (1u << bpc) - 1u)
                    InterlockedOr(acc[2 * pc[5]], 1u);
                ten = to10_of(raw);
            }
            gTen[ly * SPAN + lx] = ten;
        }
    }
#endif
    GroupMemoryBarrierWithGroupSync();
    // DERIV of PRE (anti_dithering_filter of the converted picture): equal to
    // its right and lower neighbours (the last column and row: always). A
    // thread takes 8 pixels of a row, their flags a byte of the row's bits, and
    // calculates the PRE values they compare from the 3 x 10 converted
    // samples they read.
    if (local < SPAN * (SPAN / 8)) {
        const int ly = int(local) / (SPAN / 8), lx0 = (int(local) % (SPAN / 8)) * 8, y = oy + ly;
        uint t[3][10];
        [unroll] for (int r = 0; r < 3; ++r)
            [unroll] for (int c = 0; c < 10; ++c)
                t[r][c] = lx0 + c < SPAN && ly + r < SPAN ? gTen[(ly + r) * SPAN + lx0 + c] : 0u;
        uint p[2][9];
        [unroll] for (int r = 0; r < 2; ++r)
            [unroll] for (int c = 0; c < 9; ++c)
                p[r][c] = pre_of(t[r][c], t[r][c + 1], t[r + 1][c], t[r + 1][c + 1], lx0 + c, ly + r, ox + lx0 + c, y + r);
        uint bits = 0;
        [unroll] for (int k = 0; k < 8; ++k) {
            const int lx = lx0 + k, x = ox + lx;
            if (x >= 0 && x < w && y >= 0 && y < h && lx + 1 < SPAN && ly + 1 < SPAN) {
                const bool across = x == w - 1 || p[0][k] == p[0][k + 1];
                const bool down = y == h - 1 || p[0][k] == p[1][k];
                if (across && down) bits |= 1u << uint(k);
            }
        }
        if (bits != 0)
            InterlockedOr(gZeroWords[ly * 2 + lx0 / 32], bits << uint(lx0 % 32));
    }
    GroupMemoryBarrierWithGroupSync();
    // MASK at the outputs' pixels: more than maskIndex zero derivatives in the
    // 7 x 7 square, its rows' 7 bits counted.
    const int tx = int(local) % (TILE / OUTS) * OUTS, ty = int(local) / (TILE / OUTS);
    const int outX = int(group.x) * TILE + tx, outY = int(group.y) * TILE + ty;
    const int outW = int(pc[8]), outH = int(pc[9]);
    if (ty >= TILE || outX >= outW || outY >= outH) return;
    const int lx = 3 + tx * step, ly = 3 + ty * step;  // the first output's picture pixel, in shared memory
    uint sum[OUTS];
    [unroll] for (int n = 0; n < OUTS; ++n) sum[n] = 0;
    [unroll] for (int r = -3; r <= 3; ++r) {
        // (the row's bits from lx - 3, at most 28, on)
        const uint shift = uint(lx - 3);
        const uint near = (gZeroWords[(ly + r) * 2] >> shift) | ((gZeroWords[(ly + r) * 2 + 1] << 1) << (31 - shift));
        [unroll] for (int n = 0; n < OUTS; ++n) sum[n] += countbits((near >> uint(n * STEP)) & 0x7Fu);
    }
    const int at = outY * filtered_stride(outW) + outX;
    // MODE of scale 0 too: filter_mode of the outputs' PRE values, the 3 x 3
    // around each STEP pixels apart (the outputs' picture pixels), across then
    // down; the first and last rows and columns of the outputs as they are.
    uint pre[3][OUTS + 2];
    [unroll] for (int dy = 0; dy < 3; ++dy) {
        [unroll] for (int dx = 0; dx < OUTS + 2; ++dx) {
            const int px = lx + (dx - 1) * step, py = ly + (dy - 1) * step, i = py * SPAN + px;
            pre[dy][dx] = pre_of(gTen[i], gTen[i + 1], gTen[i + SPAN], gTen[i + SPAN + 1], px, py, ox + px, oy + py);
        }
    }
    uint words[OUTS / 2];
    [unroll] for (int n = 0; n < OUTS; ++n) {
        const int x = outX + n;
        uint across[3];
        [unroll] for (int dy = 0; dy < 3; ++dy)
            across[dy] = x == 0 || x == outW - 1 ? pre[dy][n + 1] : mode3(pre[dy][n], pre[dy][n + 1], pre[dy][n + 2]);
        const uint filtered = outY == 0 || outY == outH - 1 ? pre[1][n + 1] : mode3(across[0], across[1], across[2]);
        const uint pixel = x < outW ? (filtered & (MASKED - 1)) | (sum[n] > pc[6] ? MASKED : 0u) : 0u;
        if ((n & 1) == 0) words[n / 2] = pixel;
        else words[n / 2] |= pixel << 16;
    }
    [unroll] for (int k = 0; k < OUTS / 2; ++k) imageOut[at / 2 + k] = words[k];
}

#elif STAGE == 5  // MODE, and DECIMATE
// A scale's image and mask are the scale before's filtered image and mask
// DECIMATEd (the pixel at twice its coordinates): read here every `step`-th
// pixel of every step-th row (step 2), the mode filter of its values, and
// its mask as it was.
[[vk::binding(0, 0)]] StructuredBuffer<uint> imageIn;   // the scale before's, filtered (MASKED)
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> imageOut;  // the scale's, filtered (MASKED)
// pc: w, h (the scale's), imageIn's width, step

// The scale's pixel (x, y): imageIn's at every step-th column and row (with its mask).
uint pixel_of(int x, int y)
{
    return filtered_pixel(imageIn, (y * int(pc[3])) * filtered_stride(int(pc[2])) + x * int(pc[3]));
}

uint at(int x, int y)
{
    return pixel_of(x, y) & ~MASKED;
}

uint across(int x, int y, int w)
{
    if (x == 0 || x == w - 1) return at(x, y);
    return mode3(at(x - 1, y), at(x, y), at(x + 1, y));
}

[shader("compute")]
[numthreads(16, 16, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    // (a thread two pixels side by side, a word)
    const int w = int(pc[0]), h = int(pc[1]), x0 = int(id.x) * 2, y = int(id.y);
    if (x0 >= w || y >= h) return;
    uint word = 0;
    [unroll] for (int n = 0; n < 2; ++n) {
        const int x = x0 + n;
        if (x >= w) break;
        const uint own = pixel_of(x, y);
        const uint filtered = y == 0 || y == h - 1
            ? own & ~MASKED : mode3(across(x, y - 1, w), across(x, y, w), across(x, y + 1, w));
        word |= (filtered | (own & MASKED)) << (n * 16);
    }
    imageOut[(y * filtered_stride(w) + x0) >> 1] = word;
}

#elif STAGE == 6  // CVALUES
[[vk::binding(0, 0)]] StructuredBuffer<uint> image;  // filtered (MASKED)
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> cValues;
[[vk::binding(2, 0)]] StructuredBuffer<float> reciprocal;
// pc: w, h, pad, vltLuma, bandBase, bandSize, tvi[0..3] (+ num_diffs), weights[0..3]
#define NUM_DIFFS 4

[shader("compute")]
[numthreads(16, 16, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    const int w = int(pc[0]), h = int(pc[1]), x = int(id.x), y = int(id.y);
    if (x >= w || y >= h) return;
    float c = 0.0;
    const uint word = filtered_pixel(image, y * filtered_stride(w) + x);
    const int I = int(word & ~MASKED);
    const int bandBase = int(pc[4]), bandSize = int(pc[5]);
    const int compact = I - bandBase;
    if (counted(word, pc[4], pc[5])) {
        // The counted (masked, in-band) pixels of the clipped square, by value - I.
        uint counts[2 * NUM_DIFFS + 1];
        for (int i = 0; i < 2 * NUM_DIFFS + 1; ++i) counts[i] = 0;
        const int pad = int(pc[2]);
        for (int r = max(y - pad, 0); r <= min(y + pad, h - 1); ++r) {
            for (int col = max(x - pad, 0); col <= min(x + pad, w - 1); ++col) {
                const uint other = filtered_pixel(image, r * filtered_stride(w) + col);
                const int delta = int(other & ~MASKED) - I;
                if (delta >= -NUM_DIFFS && delta <= NUM_DIFFS && counted(other, pc[4], pc[5]))
                    counts[delta + NUM_DIFFS] += 1;
            }
        }
        const uint p0 = counts[NUM_DIFFS];
        const int value = I + NUM_DIFFS;
        for (int d = 0; d < NUM_DIFFS; ++d) {
            if (value <= int(pc[6 + d]) && value + d + 1 > int(pc[3])) {
                const uint p1 = counts[NUM_DIFFS + d + 1];
                const uint p2 = compact - d - 1 >= 0 ? counts[NUM_DIFFS - d - 1] : 0u;
                const uint pm = p1 > p2 ? p1 : p2;
                // (float)(diff_weights[d] * p_0 * p_m) * reciprocal_lut[p_m + p_0]: an exact int, one rounding.
                const float val = float(int(pc[10 + d]) * int(p0) * int(pm)) * reciprocal[pm + p0];
                if (val > c) c = val;
            }
        }
    }
    cValues[y * w + x] = asuint(c);
}

#elif STAGE == 13  // CVALUES_SLIDE
// CVALUES, the same counts kept as calculate_c_values keeps them: as the
// window moves down a row, the row entering it is added and the row leaving
// it taken away. A workgroup takes a tile of S columns and a band of rows;
// in shared memory it keeps, per column its windows reach, how many masked,
// in-band pixels of each value the window's rows have there (a byte: at most
// 2 * pad + 1 <= 65). A pixel's count of a value is the sum over its window's
// 2 * pad + 1 columns. With EIGHTS_KEPT the same counts are kept of every eight
// columns too, and the sum is of the eights the window's columns are in, less the
// columns of the first and the last eight outside it. The bytes alone, up to 16
// words a count, make the pass 1.2 times as long with 1920x1080's windows of 33 on
// an RTX 5090 and 1.6 times with HDR VMAF's of 41; on the Core Ultra 9 285K's GPU the
// eights do, 1.9 and 1.5 times: they need more than 8 KB of shared memory, which
// Intel's GPUs hand out in powers of two, so fewer workgroups run at once. Windows
// of 59 need more either way, and the eights gain there too. (CambiFeature::bytesAlone)
// The values are taken VALUES at a time (window k: from 56k - 4 to 56k + 59 above
// the lowest of the tile's pixels, for those 56k .. 56k + 55 above it, which read
// their value +- 4), only the windows the tile's pixels are in: mostly one where
// the picture is flat, which is where pixels are masked. For pads up to 32
// (CVALUES otherwise).
// A thread loads and counts the four pixels of a row whose counts share a word:
// loading and counting them one by one was half of the pass on an RTX 3070. Of
// each window of values only the columns that its own pixels reach are counted:
// a second window is often a few pixels at one side of the tile.
[[vk::binding(0, 0)]] StructuredBuffer<uint2> image;  // filtered (MASKED), four pixels of a row
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> cValues;
[[vk::binding(2, 0)]] StructuredBuffer<float> reciprocal;
// pc: w, h, pad, vltLuma, bandBase, bandSize, tvi[0..3] (+ num_diffs), weights[0..3], rows per workgroup
#define NUM_DIFFS 4
#define S 64            // the tile's columns: a thread each
#ifndef MAX_PAD
#define MAX_PAD 32       // the pads (window_size / 2) this variant takes
#endif
#define COLS (S + 2 * MAX_PAD)  // the columns its windows reach: less shared memory, more workgroups at once
#define WORDS (COLS / 4)
#ifndef EIGHTS_KEPT
#define EIGHTS_KEPT 1
#endif
#define EIGHTS (COLS / 16)  // the words of a value's eights of columns, two a word
#define MAX_EIGHTS ((2 * MAX_PAD - 1) / 16 + 2)  // those that a window's 2 * pad + 1 columns are in, at most
#define VALUES 64        // a window of values
#define CORE 56          // VALUES - 2 * NUM_DIFFS
#define MAX_ROWS 32      // rows per workgroup, at most

// [value - the window's first][column], a byte each (+ 1: window_count)
groupshared uint gCounts[VALUES * WORDS + 1];
#if EIGHTS_KEPT
groupshared uint gEights[VALUES * EIGHTS + 1];  // [value - the window's first][eight columns], 16 bits each (+ 1: window_count)
#endif
groupshared uint gLowest;                  // the lowest value of the tile's pixels
groupshared uint gWindows;                 // the windows the tile's pixels are in (bits)
groupshared uint gRowWindows[MAX_ROWS];   // and each row's
groupshared uint gFirst[32], gLast[32];   // the first and last of the tile's columns with pixels in each window

// A pixel not counted (above every window's values: one compare tells).
#define NONE 0x10000

// Four pixels of row r, from column col (a multiple of 4): each one's value less
// the band's base if it is masked and in the band (counted) and left of column
// `right`, else NONE. Read ahead of their use: the loads are what a row's step
// waits for.
int4 pixels_at(int r, int col, int right)
{
    if (r < 0 || r >= int(pc[1]) || col < 0 || col >= right) return int4(NONE);
    const uint2 four = image[(r * filtered_stride(int(pc[0])) + col) >> 2];
    const uint4 compact = uint4(four.x & 0xFFFFu, four.x >> 16, four.y & 0xFFFFu, four.y >> 16) - (MASKED + pc[4]);  // (counted())
    return select(and(compact < uint4(pc[5]), col + int4(0, 1, 2, 3) < int4(right)), int4(compact), int4(NONE));
}

// The tile's pixel (x, y), as pixels_at's.
int pixel_at(int x, int y)
{
    if (x >= int(pc[0])) return NONE;
    const uint two = image[(y * filtered_stride(int(pc[0])) + x) >> 2][(x >> 1) & 1];
    const uint compact = ((two >> ((x & 1) * 16)) & 0xFFFFu) - (MASKED + pc[4]);
    return compact < pc[5] ? int(compact) : NONE;
}

// The counted pixels of word j's four columns added (or taken away), those
// whose values are in the window that starts at `first`.
void count_pixels(int4 compact, uint j, int first, bool remove)
{
    const uint4 local = uint4(compact - first);  // (NONE and values below the window: past VALUES too)
#if EIGHTS_KEPT
    const uint eight = 1u << ((j & 2u) * 8u);
#endif
    [unroll] for (uint i = 0; i < 4; ++i) {
        const uint one = 1u << (i * 8u);
        // (local below 64: masked so, the compiler multiplies in 24 bits)
        if (local[i] < VALUES) {
            InterlockedAdd(gCounts[(local[i] & 63u) * WORDS + j], remove ? 0u - one : one);
#if EIGHTS_KEPT
            InterlockedAdd(gEights[(local[i] & 63u) * EIGHTS + (j >> 2)], remove ? 0u - eight : eight);
#endif
        }
    }
}

// The pixels of value first + local in the window that starts at local column
// t: a fixed number of words read (those past the window's last, inside the array,
// left out), so that their reads are made together.
#if EIGHTS_KEPT
uint window_count(int local, uint t, int pad)
{
    const uint value = uint(local) & 63u, last = t + uint(2 * pad);  // (local 0 .. 63: in 24 bits)
    // The eights the window's columns are in (a half at most 5 * 8 * 65).
    const uint words = (last >> 4) - (t >> 4);  // the last's word, from the first's
    uint sum = 0;
    [unroll] for (uint k = 0; k < MAX_EIGHTS; ++k) {
        uint two = gEights[value * EIGHTS + (t >> 4) + k];  // (inside gEights also past the window: no branch)
        if (k > words) two = 0;
        if (k == 0 && (t & 8u) != 0) two &= 0xFFFF0000u;
        if (k == words && (last & 8u) == 0) two &= 0xFFFFu;
        sum += two;
    }
    // The columns of the first eight before the window, and of the last after it:
    // two words each, whose masked bytes (at most 65) add up without a carry.
    const uint before = t & 7u, after = 7u - (last & 7u);
    const uint before0 = before >= 4 ? ~0u : (1u << (before * 8u)) - 1u;
    const uint before1 = before >= 4 ? (1u << ((before - 4) * 8u)) - 1u : 0u;
    const uint after0 = after >= 4 ? ~(~0u >> ((after - 4) * 8u)) : 0u;
    const uint after1 = after >= 4 ? ~0u : ~(~0u >> (after * 8u));
    const uint first = value * WORDS + ((t >> 3) << 1), end = value * WORDS + ((last >> 3) << 1);
    const uint left = (gCounts[first] & before0) + (gCounts[first + 1] & before1);
    const uint right = (gCounts[end] & after0) + (gCounts[end + 1] & after1);
    const uint outside = (left & 0x00FF00FFu) + ((left >> 8) & 0x00FF00FFu)
                       + (right & 0x00FF00FFu) + ((right >> 8) & 0x00FF00FFu);
    return (sum & 0xFFFFu) + (sum >> 16) - (outside & 0xFFFFu) - (outside >> 16);
}
#else
#define MAX_WORDS ((2 * MAX_PAD + 3) / 4 + 1)  // the words a window's 2 * pad + 1 columns are in, at most

// (A byte is at most 49, 2 * pad + 1 rows, so three words add up bytewise without
// a carry before they are split into 16-bit halves.)
uint window_count(int local, uint t, int pad)
{
    const uint base = (uint(local) & 63u) * WORDS + (t >> 2), last = t + uint(2 * pad);  // (local 0 .. 63: in 24 bits)
    const uint words = (last >> 2) - (t >> 2);  // the last's, from the first
    uint sum = 0, bytewise = 0;
    [unroll] for (uint k = 0; k < MAX_WORDS; ++k) {
        uint bytes = gCounts[base + k];  // (inside gCounts also past the window: no branch)
        if (k > words) bytes = 0;
        if (k == 0) bytes &= 0xFFFFFFFFu << ((t & 3u) * 8u);
        if (k == words) bytes &= 0xFFFFFFFFu >> ((3u - (last & 3u)) * 8u);
        bytewise += bytes;
        if (k % 3u == 2u || k == MAX_WORDS - 1) {
            sum += (bytewise & 0x00FF00FFu) + ((bytewise >> 8) & 0x00FF00FFu);
            bytewise = 0;
        }
    }
    return (sum & 0xFFFFu) + (sum >> 16);
}
#endif

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 group : SV_GroupID, uint t : SV_GroupIndex)
{
    const int w = int(pc[0]), h = int(pc[1]), pad = int(pc[2]);
    const int bandBase = int(pc[4]);
    const int x0 = int(group.x) * S, y0 = int(group.y * pc[14]);
    const int y1 = min(y0 + int(pc[14]), h);
    const int x = x0 + int(t);
    const int rows = y1 - y0;
    if (t == 0) {
        gWindows = 0;
        gLowest = NONE;
    }
    for (int i = int(t); i < rows; i += 64) gRowWindows[i] = 0;
    if (t < 32) {
        gFirst[t] = S;
        gLast[t] = 0;
    }
    GroupMemoryBarrierWithGroupSync();
    // The lowest value of the tile's masked, in-band pixels: the windows of values
    // start there, so that a flat tile's pixels are seldom in two.
    uint lowest = NONE;
    for (int y = y0; y < y1 && x < w; ++y) lowest = min(lowest, uint(pixel_at(x, y)));
    InterlockedMin(gLowest, lowest);
    GroupMemoryBarrierWithGroupSync();
    const int low = int(gLowest);
    // The windows the pixels are in, in all and row by row; the other pixels'
    // c-values are 0.
    uint windows = 0;
    for (int y = y0; y < y1; ++y) {
        if (x >= w) break;
        const int compact = pixel_at(x, y);
        if (compact != NONE) {
            const uint bit = 1u << (uint(compact - low) / CORE);
            windows |= bit;
            InterlockedOr(gRowWindows[y - y0], bit);
        } else {
            cValues[y * w + x] = 0;
        }
    }
    InterlockedOr(gWindows, windows);
    for (uint own = windows; own != 0; own &= own - 1) {
        InterlockedMin(gFirst[firstbitlow(own)], t);
        InterlockedMax(gLast[firstbitlow(own)], t);
    }
    GroupMemoryBarrierWithGroupSync();
    // The local columns start at `left`, on a multiple of 4: up to 3 of them
    // are in no window, which window_count leaves out.
    const int margin = (pad + 3) & ~3, left = x0 - margin, right = min(x0 + S + pad, w);
    uint todo = gWindows;
    while (todo != 0) {
        const int k = int(firstbitlow(todo));
        const uint bit = 1u << uint(k);
        todo &= todo - 1;
        const int first = low + k * CORE - NUM_DIFFS;
        // The window slides from the first row with pixels in it to the last.
        int ys = rows, ye = -1;
        for (int i = 0; i < rows; ++i) {
            if (gRowWindows[i] & bit) {
                ys = min(ys, i);
                ye = i;
            }
        }
        ys += y0;
        ye += y0;
        // The words its pixels' windows reach: only those are counted.
        const int from = int(gFirst[k] + uint(margin - pad)) >> 2;
        const int across = (int(gLast[k] + uint(margin + pad)) >> 2) - from + 1;
        for (uint i = t; i < VALUES * WORDS; i += 64) gCounts[i] = 0;
#if EIGHTS_KEPT
        for (uint i = t; i < VALUES * EIGHTS; i += 64) gEights[i] = 0;
#endif
        GroupMemoryBarrierWithGroupSync();
        // The window of row ys, word by word, four loads at a time.
        const int words = 2 * pad * across;
        const uint perRow = (1u << 20) / uint(across) + 1;  // (i * perRow) >> 20: i / across, i < 2^12
        for (int i0 = int(t); i0 < words; i0 += 256) {
            int4 v[4], at;
            [unroll] for (int j = 0; j < 4; ++j) {
                const int i = i0 + 64 * j, row = int((uint(i) * perRow) >> 20);
                at[j] = from + i - row * across;
                v[j] = i < words ? pixels_at(ys - pad + row, left + 4 * at[j], right) : int4(NONE);
            }
            [unroll] for (int j = 0; j < 4; ++j) count_pixels(v[j], uint(at[j]), first, false);
        }
        // Each row's step: the entering row's words by the first `across` threads,
        // the leaving row's by the next, and each thread's own pixel (the
        // tile's column), read one step ahead.
        const bool remove = int(t) >= across, counts4 = int(t) < 2 * across;
        const uint word = uint(from) + (remove ? t - uint(across) : t);
        const int col = left + 4 * int(word);
        int4 next = remove ? int4(NONE) : pixels_at(ys + pad, col, right);
        int own = pixel_at(x, ys);
        for (int y = ys; y <= ye; ++y) {
            const int4 pixels = next;
            const int o = own;
            if (y < ye) {
                if (counts4) next = pixels_at(remove ? y - pad : y + 1 + pad, col, right);
                own = pixel_at(x, y + 1);
            }
            if (counts4) count_pixels(pixels, word, first, remove);
            if ((gRowWindows[y - y0] & bit) == 0) continue;  // nothing to read: no barrier
            GroupMemoryBarrierWithGroupSync();
            if (o != NONE && (o - low) / CORE == k) {
                const int compact = o, I = o + bandBase;
                float c = 0.0;
                const int local = compact - first;  // 4 .. 59: its value +- 4 are in the window
                // The counts of its value and its value +- 1 .. 4, all read together.
                uint counts[2 * NUM_DIFFS + 1];
                [unroll] for (int m = 0; m < 2 * NUM_DIFFS + 1; ++m)
                    counts[m] = window_count(local + m - NUM_DIFFS, t + uint(margin - pad), pad);
                const uint p0 = counts[NUM_DIFFS];
                const int value = I + NUM_DIFFS;
                [unroll] for (int d = 0; d < NUM_DIFFS; ++d) {
                    if (value <= int(pc[6 + d]) && value + d + 1 > int(pc[3])) {
                        // (Values outside the band have no counts.)
                        const uint p1 = counts[NUM_DIFFS + d + 1];
                        const uint p2 = counts[NUM_DIFFS - d - 1];
                        const uint pm = p1 > p2 ? p1 : p2;
                        const float val = float(int(pc[10 + d]) * int(p0) * int(pm)) * reciprocal[pm + p0];
                        if (val > c) c = val;
                    }
                }
                cValues[y * w + x] = asuint(c);
            }
            GroupMemoryBarrierWithGroupSync();  // (also after the last row, which has pixels in the window)
        }
    }
}

#elif STAGE == 15  // FRONT_LANES
// FRONT's outputs, a subgroup going down a tile of 32 columns and pc[10] rows
// of the picture: a row's zero derivatives are one ballot of the lanes, the
// mask's 7 x 7 sum is kept in each lane as the window moves down. FRONT, then
// with tiles of 16 x 16, took 5.8 ms of a 3840x1608 picture on an M1 Pro, this 0.4.
[[vk::binding(0, 0)]] StructuredBuffer<uint> picture;
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> imageOut;  // scale 0's filtered image and mask (MASKED)
[[vk::binding(2, 0)]] RWStructuredBuffer<uint> acc;
// pc: FRONT's (w, h, strideWords, bpc, antiDither, errorSlot, maskIndex, step, outW, outH), rows per workgroup
#define TILE 32

// The sample at (x, y), the picture's edges repeated; `seen` gathers the bits of those read.
uint sample_at(int x, int y, inout uint seen)
{
    const int col = clamp(x, 0, int(pc[0]) - 1), row = clamp(y, 0, int(pc[1]) - 1);
#if BPC16
    const uint raw = (picture[row * int(pc[2]) + (col >> 1)] >> ((col & 1) * 16)) & 0xFFFFu;
#else
    const uint raw = (picture[row * int(pc[2]) + (col >> 2)] >> ((col & 3) * 8)) & 0xFFu;
#endif
    seen |= raw;
    const uint bpc = pc[3];
    return bpc <= 10 ? raw << (10 - bpc) : (raw + (1u << (bpc - 11))) >> (bpc - 10);
}

// PRE (anti_dithering_filter, if pc[4]) at (x, y), beyond the edges that of
// the nearest pixel: the mean of the 2 x 2 samples, of which the last column
// and row have two alike (the CPU's means of the two or one there are).
uint pre_at(int x, int y, inout uint seen)
{
    x = clamp(x, 0, int(pc[0]) - 1);
    y = clamp(y, 0, int(pc[1]) - 1);
    const uint v = sample_at(x, y, seen);
    if (pc[4] == 0) return v;
    return (v + sample_at(x + 1, y, seen) + sample_at(x, y + 1, seen) + sample_at(x + 1, y + 1, seen)) >> 2;
}

// filter_mode across, at the outputs' column of picture column x.
uint across(int x, int y, bool edge, inout uint seen)
{
    const uint v = pre_at(x, y, seen);
    return edge ? v : mode3(pre_at(x - STEP, y, seen), v, pre_at(x + STEP, y, seen));
}

[shader("compute")]
[numthreads(TILE, 1, 1)]
void main(uint3 group : SV_GroupID)
{
    const uint lane = WaveGetLaneIndex();
    const int w = int(pc[0]), h = int(pc[1]), outW = int(pc[8]), outH = int(pc[9]);
    const int x = int(group.x) * TILE + int(lane), y0 = int(group.y * pc[10]), y1 = min(y0 + int(pc[10]), h);
    const bool output = x < w && x % STEP == 0;
    const bool edge = x == 0 || x / STEP == outW - 1;
    // The lanes' columns of derivatives: the tile's and the 3 + 3 around it,
    // from 3 to its left: 32, then 6 more by the first lanes.
    const int left = x - 3, right = left + TILE;
    const bool inLeft = left >= 0 && left < w, inRight = lane < 6 && right < w;
    uint seen = 0;
    uint ownLeft = pre_at(left, y0 - 3, seen), ownRight = inRight ? pre_at(right, y0 - 3, seen) : 0u;
    uint counts = 0, sum = 0;  // the last 7 rows' flags in the lane's window, 3 bits each, and their sum
    uint above = 0, middle = 0;
    if (output) {
        above = across(x, y0 - STEP, edge, seen);
        middle = across(x, y0, edge, seen);
    }
    for (int row = y0 - 3; row < y1 + 3; ++row) {
        // DERIV: equal to the right and lower neighbours (the last column and
        // row to themselves, so always).
        const uint belowLeft = pre_at(left, row + 1, seen);
        bool zeroLeft = inLeft && ownLeft == belowLeft;
        if (zeroLeft) zeroLeft = ownLeft == pre_at(left + 1, row, seen);
        bool zeroRight = false;
        if (inRight) {
            const uint belowRight = pre_at(right, row + 1, seen);
            zeroRight = ownRight == belowRight && ownRight == pre_at(right + 1, row, seen);
            ownRight = belowRight;
        }
        ownLeft = belowLeft;
        const bool inside = row >= 0 && row < h;
        const uint low = WaveActiveBallot(inside && zeroLeft).x, high = WaveActiveBallot(inside && zeroRight).x;
        const uint count = countbits(((low >> lane) | ((high << 1) << (31 - lane))) & 0x7Fu);
        sum += count - ((counts >> 18) & 7u);
        counts = (counts << 3) | count;
        // MASK and MODE at the outputs of the row the window is around.
        const int y = row - 3;
        uint pixel = 0;
        if (y >= y0 && output && y % STEP == 0) {  // (no `continue`: the lanes meet here for the next ballot)
            const uint below = across(x, y + STEP, edge, seen);
            const int outY = y / STEP;
            const uint filtered = outY == 0 || outY == outH - 1 ? pre_at(x, y, seen) : mode3(above, middle, below);
            pixel = (filtered & (MASKED - 1)) | (sum > pc[6] ? MASKED : 0u);
            above = middle;
            middle = below;
        }
        // Two lanes' outputs, side by side, are a word (0 past the row's last).
        if (y >= y0 && y % STEP == 0) {
            const uint next = WaveReadLaneAt(pixel, lane ^ STEP);
            if (x < w && x % (2 * STEP) == 0) imageOut[(y / STEP * filtered_stride(outW) + x / STEP) >> 1] = pixel | (next << 16);
        }
    }
    // A sample above the bit depth's: the frame fails.
    const uint bpc = pc[3];
    if (bpc > 8 && bpc < 16 && (WaveActiveBitOr(seen) >> bpc) != 0 && WaveIsFirstLane()) InterlockedOr(acc[2 * pc[5]], 1u);
}

#elif STAGE == 16  // CVALUES_LANES
// CVALUES_SLIDE by one subgroup of 32 lanes, a tile of 32 columns and a band
// of rows. Each lane keeps, in its own memory, the counts of the values in
// its columns of those the tile's windows reach (a byte a value, at most
// 2 * pad + 1 <= 65): the first of its own window, l, the last, l + 2 * pad,
// and l + 32, which lane 0's window has too when pad > 16. A window's count
// is then lane 0's, a sum of the lanes, plus a prefix sum of what each lane's
// window gains and loses against the one before, two values at a time in
// 16-bit halves (at most 65 * 65; a half below 0 on the way borrows from the
// other and gives it back). On an M1 Pro the shared counts, atomics and
// barriers of CVALUES_SLIDE took 4 to 6 times as long. For pads up to MAX_PAD.
[[vk::binding(0, 0)]] StructuredBuffer<uint> image;  // filtered (MASKED)
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> cValues;
[[vk::binding(2, 0)]] StructuredBuffer<float> reciprocal;
// pc: w, h, pad, vltLuma, bandBase, bandSize, tvi[0..3] (+ num_diffs), weights[0..3], rows per workgroup
#define NUM_DIFFS 4
#define TILE 32
#define VALUES 64         // the values counted at a time
#define WORDS (VALUES / 4)
#ifndef MAX_PAD
#define MAX_PAD 32
#endif
#if 2 * MAX_PAD > TILE
#define COLUMNS 3  // a lane's: l, l + 2 * pad and l + 32
#else
#define COLUMNS 2  // l and l + 2 * pad: no window reaches l + 32
#endif

// A pixel not counted (above every value: one compare tells).
#define NONE 0x10000

// The pixel's value less the band's base if it is masked and in the band (counted), else NONE.
int compact_at(int x, int y)
{
    if (x < 0 || x >= int(pc[0]) || y < 0 || y >= int(pc[1])) return NONE;
    const uint compact = filtered_pixel(image, y * filtered_stride(int(pc[0])) + x) - MASKED - pc[4];
    return compact < pc[5] ? int(compact) : NONE;
}

// `one` added to the count of a value, if it is among those from `first`, in a column's words.
void count_value(inout uint counts[COLUMNS * WORDS], uint column, int compact, int first, uint one)
{
    const uint local = uint(compact - first);
    if (local < VALUES) counts[column * WORDS + (local >> 2)] += one << ((local & 3u) * 8u);
}

// The lane's pixels of row y added to its columns' counts (one: 1), or taken away (-1).
void count_row(inout uint counts[COLUMNS * WORDS], int x, int y, int pad, bool has1, int first, uint one)
{
    const int leaving = compact_at(x - pad, y), joining = compact_at(x + pad, y);
    count_value(counts, 0, leaving, first, one);
    count_value(counts, 1, joining, first, one);
#if COLUMNS == 3
    if (has1) count_value(counts, 2, compact_at(x - pad + TILE, y), first, one);
#endif
}

// A word's four counts as 16-bit halves: the even values', the odd values'.
uint2 halves(uint word)
{
    return uint2(word, word >> 8) & 0x00FF00FFu;
}

[shader("compute")]
[numthreads(TILE, 1, 1)]
void main(uint3 group : SV_GroupID)
{
    const int lane = int(WaveGetLaneIndex());
    const int w = int(pc[0]), h = int(pc[1]), pad = int(pc[2]), bandBase = int(pc[4]);
    const int x = int(group.x) * TILE + lane, y0 = int(group.y * pc[14]), y1 = min(y0 + int(pc[14]), h);
    const bool has0 = lane < 2 * pad, has1 = lane + TILE < 2 * pad;  // lane 0's window has the lane's columns
    int least = NONE;  // the tile's least value still to do
    for (int y = y0; y < y1 && x < w; ++y) {
        const int own = compact_at(x, y);
        if (own == NONE) cValues[y * w + x] = 0;
        least = min(least, own);
    }
    least = WaveActiveMin(least);
    while (least != NONE) {
        // The values least .. last, counted with those 4 below and above, from a
        // whole word; the rows with pixels of them, which the window goes down.
        const int first = ((least - NUM_DIFFS) >> 2) * 4, last = first + VALUES - 1 - NUM_DIFFS;
        int next = NONE, ys = h, ye = -1;
        for (int y = y0; y < y1 && x < w; ++y) {
            const int own = compact_at(x, y);
            if (own > last) {
                next = min(next, own);
            } else if (own >= least) {
                ys = min(ys, y);
                ye = y;
            }
        }
        ys = WaveActiveMin(ys);
        ye = WaveActiveMax(ye);
        uint counts[COLUMNS * WORDS];
        for (int i = 0; i < COLUMNS * WORDS; ++i) counts[i] = 0;
        for (int y = ys - pad; y < ys + pad; ++y) count_row(counts, x, y, pad, has1, first, 1u);
        for (int y = ys; y <= ye; ++y) {
            count_row(counts, x, y + pad, pad, has1, first, 1u);
            if (y > ys) count_row(counts, x, y - pad - 1, pad, has1, first, 0u - 1u);
            const int own = x < w ? compact_at(x, y) : NONE;
            const bool ours = own >= least && own <= last;
            const int low = WaveActiveMin(ours ? own : NONE), high = WaveActiveMax(ours ? own : -1);
            if (high < 0) continue;  // none of the row's (all lanes alike)
            // The windows' counts, a word's four values at a time, of every
            // value the row's pixels read; each lane keeps the three words
            // with its own value's +- 4.
            const int from = (own - NUM_DIFFS - first) >> 2;
            uint2 kept[3] = { uint2(0, 0), uint2(0, 0), uint2(0, 0) };
            for (int k = (low - NUM_DIFFS - first) >> 2; k <= (high + NUM_DIFFS - first) >> 2; ++k) {
                const uint2 leaves = halves(counts[k]), joins = halves(counts[WORDS + k]);
                uint2 window0 = has0 ? leaves : uint2(0, 0);
#if COLUMNS == 3
                window0 += halves(counts[2 * WORDS + k]);
#endif
                const uint2 window = WaveActiveSum(window0) + WavePrefixSum(joins - leaves) + joins;
                const int at = k - from;
                if (at >= 0 && at < 3) kept[at] = window;
            }
            if (ours) {
                // The counts of its value + m, m from -4 to 4.
                const uint shift = uint(own - first) & 3u;
                uint near[2 * NUM_DIFFS + 1];
                [unroll] for (uint m = 0; m < 2 * NUM_DIFFS + 1; ++m) {
                    const uint at = m + shift;
                    near[m] = (kept[at >> 2][at & 1u] >> ((at & 2u) * 8u)) & 0xFFFFu;
                }
                const int p0 = int(near[NUM_DIFFS]), value = own + bandBase + NUM_DIFFS;
                float c = 0.0;
                [unroll] for (int d = 0; d < NUM_DIFFS; ++d) {
                    // (Values outside the band have no counts.)
                    if (value <= int(pc[6 + d]) && value + d + 1 > int(pc[3])) {
                        const int pm = int(max(near[NUM_DIFFS + d + 1], near[NUM_DIFFS - d - 1]));
                        const float val = float(int(pc[10 + d]) * p0 * pm) * reciprocal[pm + p0];
                        if (val > c) c = val;
                    }
                }
                cValues[y * w + x] = asuint(c);
            }
        }
        least = WaveActiveMin(next);
    }
}

#elif STAGE == 8 || STAGE == 10  // HIST, SUM
// The five scales at once: a row of workgroups each (group.y = the scale).
[[vk::binding(0, 0)]] StructuredBuffer<uint> cValues0;
[[vk::binding(1, 0)]] StructuredBuffer<uint> cValues1;
[[vk::binding(2, 0)]] StructuredBuffer<uint> cValues2;
[[vk::binding(3, 0)]] StructuredBuffer<uint> cValues3;
[[vk::binding(4, 0)]] StructuredBuffer<uint> cValues4;
#if STAGE == 8
[[vk::binding(5, 0)]] RWStructuredBuffer<uint> hist;    // every scale's and level's bins
[[vk::binding(6, 0)]] RWStructuredBuffer<uint> state;   // (above)
[[vk::binding(7, 0)]] RWStructuredBuffer<uint> acc;     // level 0: the lanes (LANES)
// pc: level, n[5], groups[5], the first scale's first lane's slot (8 a scale)
#else
[[vk::binding(5, 0)]] StructuredBuffer<uint> state;     // (above)
[[vk::binding(6, 0)]] RWStructuredBuffer<uint> acc;
// pc: (unused), n[5], groups[5], the first scale's slot (sum, threshold, remaining, inexact: 4 a scale)
#endif

uint c_value(uint scale, uint i)
{
    switch (scale) {
    case 0: return cValues0[i];
    case 1: return cValues1[i];
    case 2: return cValues2[i];
    case 3: return cValues3[i];
    default: return cValues4[i];
    }
}

#if STAGE == 8
groupshared uint gHist[4096];
groupshared uint2 gLane[256];

// The lanes' sums as two 32-bit words (low, high), whole numbers added modulo
// 2^64 in any order. (cambi_hist on a Core Ultra 9 285K's iGPU went 1.19 ->
// 2.27 ms at 4K with e029d4b2, and 2.22 with these words: the uint64_t sums
// were not the cause, as the HIST before e029d4b2 summed in uint64_t too, with
// a 64-bit WaveActiveSum; new since then are the lanes' shared-memory tree
// with its barriers and the last n % 8 values' acc_add64, which was inside
// the loop.)
// A c-value's units of 2^-24, (bits' mantissa) << (e - 126) for e in
// [126, 142): below 2^39, its low 32 bits and the rest.
uint2 units_words(uint bits, uint e)
{
    const uint mantissa = (bits & 0x7FFFFFu) | 0x800000u, shift = e - 126;
    return uint2(mantissa << shift, (mantissa >> 16) >> (16 - shift));
}

uint2 add_words(uint2 a, uint2 b)
{
    const uint low = a.x + b.x;
    return uint2(low, a.y + b.y + (low < b.x ? 1u : 0u));
}

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 group : SV_GroupID, uint local : SV_GroupIndex)
{
    const uint scale = group.y, level = pc[0];
    if (group.x >= pc[6 + scale]) return;  // the scale's workgroups
    if (level > 0 && state[STATE_DONE + scale] != 0) return;  // found at level 0
    const uint bins = level < 2 ? 4096u : 256u;
    for (uint b = local; b < bins; b += 256) gHist[b] = 0;
    GroupMemoryBarrierWithGroupSync();
    const uint prefix = state[scale * 2];
    const uint stride = pc[6 + scale] * 256, n = pc[1 + scale];
    // Level 0 also adds the values up in units of 2^-24 by lane, as upstream
    // cambi.c's spatial_pooling_sparse does in doubles: value i in lane i & 7,
    // but the last n % 8 in lane 0. The stride is a multiple of 8, so a
    // thread's values are all in lane local & 7 (its own sum), but those last
    // ones, added to lane 0 after the loop (a thread has at most one of them:
    // the stride is at least 256).
    const uint whole = n & ~7u;
    uint2 sum = uint2(0, 0), tail = uint2(0, 0);
    bool inexact = false;
    for (uint i = group.x * 256 + local; i < n; i += stride) {
        const uint bits = c_value(scale, i);
        // Most c-values are 0 (pixels not masked): not counted here, every
        // workgroup on one bin; SELECT adds them to bin 0 where they belong.
        if (bits == 0) continue;
        uint bin;
        if (level == 0) {
            bin = bits >> 20;
            const uint e = bits >> 23;
            if (e >= 126 && e < 142) {
                const uint2 units = units_words(bits, e);
                if (i < whole)
                    sum = add_words(sum, units);
                else
                    tail = units;
            } else {
                inexact = true;
            }
        } else if (level == 1) {
            if ((bits >> 20) != prefix) continue;
            bin = (bits >> 8) & 0xFFFu;
        } else {
            if ((bits >> 8) != prefix) continue;
            bin = bits & 0xFFu;
        }
        InterlockedAdd(gHist[bin], 1u);
    }
    if (level == 0 && any(tail != 0))
        acc_add64(acc, pc[11] + scale * 8, tail);
    if (level == 0) {  // the lanes: the threads' sums, those of lane l in gLane[l] after 128..8
        gLane[local] = sum;
        GroupMemoryBarrierWithGroupSync();
        for (uint step = 128; step >= 8; step >>= 1) {
            if (local < step) gLane[local] = add_words(gLane[local], gLane[local + step]);
            GroupMemoryBarrierWithGroupSync();
        }
        if (local < 8 && any(gLane[local] != 0)) acc_add64(acc, pc[11] + scale * 8 + local, gLane[local]);
        if (WaveActiveAnyTrue(inexact) && WaveIsFirstLane()) InterlockedOr(state[STATE_INEXACT + scale], 1u);
    }
    GroupMemoryBarrierWithGroupSync();
    const uint offset = (scale * 3 + level) * 4096;
    for (uint b = local; b < bins; b += 256)
        if (gHist[b] != 0) InterlockedAdd(hist[offset + b], gHist[b]);
}
#else
groupshared uint64_t gSum[256];
groupshared uint gInexact;

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 group : SV_GroupID, uint local : SV_GroupIndex)
{
    const uint scale = group.y;
    if (group.x >= pc[6 + scale]) return;
    if (state[STATE_DONE + scale] != 0) return;  // level 0 added it up
    if (local == 0) gInexact = 0;
    GroupMemoryBarrierWithGroupSync();
    const uint threshold = state[scale * 2];
    const uint stride = pc[6 + scale] * 256, n = pc[1 + scale];
    uint64_t sum = 0;
    for (uint i = group.x * 256 + local; i < n; i += stride) {
        const uint bits = c_value(scale, i);
        if (bits <= threshold) continue;
        // bits > threshold >= 0: a positive float, mantissa * 2^(e - 150), in units of 2^-24.
        const uint e = bits >> 23;
        const uint64_t mantissa = uint64_t((bits & 0x7FFFFFu) | 0x800000u);
        if (e >= 126 && e < 142) {  // [0.5, 32768): at most 2^39 units, 2^60 for 2^21 of them
            sum += mantissa << (e - 126);
        } else {
            gInexact = 1;  // below 0.5, or too large: v1_host pools it on the CPU
        }
    }
    gSum[local] = sum;
    GroupMemoryBarrierWithGroupSync();
    for (uint step = 128; step > 0; step >>= 1) {
        if (local < step) gSum[local] += gSum[local + step];
        GroupMemoryBarrierWithGroupSync();
    }
    if (local == 0) {
        const uint slot = pc[11] + scale * 4;
        if (gSum[0] != 0) acc_add64(acc, slot, gSum[0]);
        if (gInexact != 0) InterlockedOr(acc[2 * (slot + 3)], 1u);
    }
}
#endif

#elif STAGE == 9  // SELECT
// A level of the radix select, a workgroup per scale: the bin the k-th
// largest value is in, the first bin from the top at which the count from
// the top reaches what is left of k (as a loop from the top would find it;
// with none, the bottom bin and k less every count). 256 threads sum 16 bins
// each (1 at the last level), the sums are scanned, and the thread whose
// bins hold it finds the bin. Each thread then zeroes its bins for the next
// frame's HIST (a level SELECT skips, HIST skipped too: its bins are 0).
[[vk::binding(0, 0)]] RWStructuredBuffer<uint> hist;
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> state;   // prefix, remaining
[[vk::binding(2, 0)]] RWStructuredBuffer<uint> acc;
// pc: level, k[5], the first scale's slot (sum, threshold, remaining,
// inexact: 4 a scale), n[5] (the scales' c-values), the first scale's first
// lane's slot (8 a scale). The zero c-values, which HIST does not count, are
// n less the rest (level 0, kept in state[10 + scale]), and are bin 0's at
// every level whose prefix is 0. Level 0 also marks a scale sparse (FLAG_SPARSE)
// when at most k of its values are nonzero, as spatial_pooling_sparse asks.

groupshared uint gScan[256];

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 group : SV_GroupID, uint local : SV_GroupIndex)
{
    const uint scale = group.y, level = pc[0];
    if (level > 0 && state[STATE_DONE + scale] != 0) return;  // found at level 0
    const uint bins = level < 2 ? 4096u : 256u, per = bins / 256;
    const uint at = scale * 2, offset = (scale * 3 + level) * 4096;
    const uint remaining = level == 0 ? pc[1 + scale] : state[at + 1];
    const uint prefix = level == 0 ? 0u : state[at];
    const uint zerosAt = 10 + scale;
    // The thread's bins, from the top: bins - 1 - per * local down.
    const uint top = bins - 1 - per * local;
    uint own = 0;
    for (uint i = 0; i < per; ++i) own += hist[offset + top - i];
    gScan[local] = own;
    GroupMemoryBarrierWithGroupSync();
    for (uint step = 1; step < 256; step <<= 1) {  // inclusive scan: the count from the top to the thread's last bin
        const uint add = local >= step ? gScan[local - step] : 0u;
        GroupMemoryBarrierWithGroupSync();
        gScan[local] += add;
        GroupMemoryBarrierWithGroupSync();
    }
    const uint before = local == 0 ? 0u : gScan[local - 1];
    // The zeros, in bin 0: the last thread's (the bottom bins' from the top).
    uint zeros = 0;
    if (level == 0)
        zeros = pc[7 + scale] - gScan[255];
    else if (prefix == 0)
        zeros = state[zerosAt];
    const uint scanned = gScan[local] + (local == 255 ? zeros : 0u);
    bool write = false;
    uint chosen = 0, left = 0;
    if (remaining == 0) {  // the top bin's count reaches it at once
        if (local == 0) {
            chosen = bins - 1;
            left = 0;
            write = true;
        }
    } else if (scanned >= remaining && before < remaining) {
        uint counted = before;
        for (uint i = 0; i < per; ++i) {
            const uint count = hist[offset + top - i] + (top - i == 0 ? zeros : 0u);
            if (counted + count >= remaining) {
                chosen = top - i;
                left = remaining - counted;
                break;
            }
            counted += count;
        }
        write = true;
    } else if (local == 255 && scanned < remaining) {  // no bin reaches it
        chosen = 0;
        left = remaining - scanned;
        write = true;
    }
    if (level == 0 && local == 255) {
        state[zerosAt] = zeros;
        // Sparse (the nonzero values, HIST's count, at most k: all of them in
        // the top k, so one level 0 could not add up makes it inexact, as SUM
        // or the threshold would; the select done at level 0 is sparse too).
        if (gScan[255] <= pc[1 + scale])
            InterlockedOr(acc[2 * (pc[6] + scale * 4 + 3)],
                          FLAG_SPARSE | (state[STATE_INEXACT + scale] != 0 ? FLAG_INEXACT : 0u));
        state[STATE_INEXACT + scale] = 0;  // for the next frame
    }
    if (write) {
        const uint next = level == 0 ? chosen : (prefix << (level < 2 ? 12u : 8u)) | chosen;
        state[at] = next;
        state[at + 1] = left;
        const uint slot = pc[6] + scale * 4;
        if (level == 0) {
            // Among the zeros (bin 0 holds no other value: a nonzero c-value
            // is at least 0.5): the k-th largest is 0, and level 0 has added
            // up the values above it, as SUM would: its lanes' total (inexact
            // too when a lane is 2^53 units or more, whose total could wrap).
            const bool zero = chosen == 0;
            state[STATE_DONE + scale] = zero ? 1u : 0u;
            if (zero) {
                acc[2 * (slot + 1)] = 0;
                acc[2 * (slot + 2)] = left;
                uint64_t sum = 0;
                bool large = false;
                for (uint lane = 0; lane < 8; ++lane) {
                    const uint at = pc[12] + scale * 8 + lane;
                    const uint64_t units = uint64_t(acc[2 * at]) | (uint64_t(acc[2 * at + 1]) << 32);
                    sum += units;
                    large = large || units >= (1ull << 53);
                }
                if (sum != 0) acc_add64(acc, slot, sum);
                if (large) InterlockedOr(acc[2 * (slot + 3)], FLAG_INEXACT);
            }
        }
        if (level == 2) {
            acc[2 * (slot + 1)] = next;  // the k-th largest value's bits
            acc[2 * (slot + 2)] = left;  // how many of it are in the top k
        }
    }
    for (uint i = 0; i < per; ++i)  // (the thread's own bins: only it read them)
        hist[offset + top - i] = 0;
}
#endif

#if STAGE == 11  // ARGS
// How each scale is pooled. From its lanes, as spatial_pooling_sparse adds
// them (FLAG_LANES), where that applies and its eight sums are exact: at
// most k values nonzero, all whole numbers of 2^-24, each lane below 2^53
// units. Else from the top k's sum, where it is exact in a double (a whole
// number of units below 2^53). Else on the CPU (v1_host; FLAG_KEEP), as every
// scale with `force`, for the tests: their KEEP passes' dispatch sizes here,
// 0 for the others.
[[vk::binding(0, 0)]] RWStructuredBuffer<uint> acc;
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> args;
// pc: force, slotBase, groups[0..4], the first scale's first lane's slot

bool units(uint bits, out uint64_t value)
{
    value = 0;
    if (bits == 0) return true;
    const uint e = bits >> 23;
    if (e < 126 || e >= 142) return false;
    value = uint64_t((bits & 0x7FFFFFu) | 0x800000u) << (e - 126);
    return true;
}

[shader("compute")]
[numthreads(1, 1, 1)]
void main()
{
    for (uint scale = 0; scale < 5; ++scale) {
        const uint slot = pc[1] + scale * 4;
        const uint64_t sum = uint64_t(acc[2 * slot]) | (uint64_t(acc[2 * slot + 1]) << 32);
        const uint64_t remaining = uint64_t(acc[2 * (slot + 2)]);
        const uint flags = acc[2 * (slot + 3)];
        bool lanes = (flags & (FLAG_SPARSE | FLAG_INEXACT)) == FLAG_SPARSE;
        for (uint lane = 0; lane < 8 && lanes; ++lane)
            lanes = acc[2 * (pc[7] + scale * 8 + lane) + 1] < (1u << 21);  // (below 2^53)
        uint64_t threshold;
        bool exact = (flags & FLAG_INEXACT) == 0 && units(acc[2 * (slot + 1)], threshold);
        if (exact) exact = sum + remaining * threshold < (1ull << 53);
        const bool need = pc[0] != 0 || !(lanes || exact);
        args[3 * scale] = need ? pc[2 + scale] : 0u;
        args[3 * scale + 1] = 1;
        args[3 * scale + 2] = 1;
        acc[2 * (slot + 3)] = flags | (need ? FLAG_KEEP : lanes ? FLAG_LANES : 0u);
    }
}

#elif STAGE == 12  // KEEP
// A scale's c-values, into the frame's buffer for the CPU's pooling.
[[vk::binding(0, 0)]] StructuredBuffer<uint> cValues;
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> keep;
// pc: n, offset

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x < pc[0]) keep[pc[1] + id.x] = cValues[id.x];
}
#endif
