// Derived from libvmaf (https://github.com/Netflix/vmaf), whose CUDA feature
// extractors are Copyright 2016-2023 Netflix, Inc. and Copyright 2021 NVIDIA
// Corporation, licensed under the BSD+Patent License
// (https://opensource.org/licenses/BSDplusPatent); see
// LICENSE at the root of this repository.
//
// VIF's vertical and horizontal passes in one (vif_vert.slang then
// vif_hori.slang), for a tile of TW x TH pixels a group: the vertical
// pass's results for the columns the tile's horizontal filters read are made
// in group memory, not written to and read back from memory -- on an
// integrated GPU, which shares the memory's bandwidth with everything else,
// most of the two passes' time. The integers are the two passes', computed
// by the same code; only where they are kept differs.
#include "common.slang"
#include "vif_filter.slang"

struct Params {
    int w, h;
    int stride;          // words per picture row (scale 0), or samples per row
    uint shiftVP, addVP;
    uint shiftSq, addSq;
    int rdStride;        // samples per row of the next scale's images
    uint slot;           // this scale's first sum
    uint epsLo, epsHi;   // the kernel's eps as a double (not read: vif_stats.slang's kEps)
};
[[vk::push_constant]] Params pc;
#include "params.slang"
// (As constants, Core Ultra 9 285K's iGPU, 4K: scale 0 7.78 -> 7.64 ms, 1 1.47
// -> 1.44.)
[vk::constant_id(0)] const int kSpec_w = 1;
#define kW PARAM(w)
[vk::constant_id(1)] const int kSpec_h = 1;
#define kH PARAM(h)
[vk::constant_id(2)] const int kSpec_stride = 1;
#define kStride PARAM(stride)
[vk::constant_id(3)] const uint kSpec_shiftVP = 0;
#define kShiftVP PARAM(shiftVP)
[vk::constant_id(4)] const uint kSpec_addVP = 0;
#define kAddVP PARAM(addVP)
[vk::constant_id(5)] const uint kSpec_shiftSq = 0;
#define kShiftSq PARAM(shiftSq)
[vk::constant_id(6)] const uint kSpec_addSq = 0;
#define kAddSq PARAM(addSq)
[vk::constant_id(7)] const int kSpec_rdStride = 1;
#define kRdStride PARAM(rdStride)
[vk::constant_id(8)] const uint kSpec_slot = 0;
#define kSlot PARAM(slot)
#ifndef SAMPLES16
#define SAMPLES16 0
#endif
#ifndef SAMPLES8
#define SAMPLES8 0
#endif
#if SAMPLES16
// The pictures' 16-bit samples read one at a time, where the GPU has 16-bit
// storage access (the engine's choice): no shift or mask a sample.
[[vk::binding(0, 0)]] StructuredBuffer<uint16_t> refIn;
[[vk::binding(1, 0)]] StructuredBuffer<uint16_t> disIn;
#elif SAMPLES8
// And 8-bit samples, where it has 8-bit storage access.
[[vk::binding(0, 0)]] StructuredBuffer<uint8_t> refIn;
[[vk::binding(1, 0)]] StructuredBuffer<uint8_t> disIn;
#else
[[vk::binding(0, 0)]] StructuredBuffer<uint> refIn;
[[vk::binding(1, 0)]] StructuredBuffer<uint> disIn;
#endif
// The next scale's images, one word a position: the reference's sample in
// the low 16 bits, the distorted's in the high (scales 1-3 read refIn so;
// disIn and disRd are not used). Two words, one per picture, were twice the
// writes here and the loads there.
[[vk::binding(2, 0)]] RWStructuredBuffer<uint> refRd;
[[vk::binding(3, 0)]] RWStructuredBuffer<uint> disRd;
[[vk::binding(4, 0)]] RWStructuredBuffer<uint> acc;
[[vk::binding(5, 0)]] StructuredBuffer<uint> logTable;  // log_generate(32768 + i)

#define OFF ((FW - FW_RD) / 2)
#define SMALL (SRC_PICTURE && !BPC16)
#define SUMS 9
// The tile: TW pixels along a row, TH rows (the build's, per scale), THREADS
// threads. Timed on the Core Ultra 9 285K's iGPU: at 1080p scale 0, of 20
// shapes of a pixel a thread, one row of 160 was the fastest (2.85 ms, against
// 2.91 for 80 x 2, 2.90 for 192 x 1, 2.94 for 128 x 1, 2.98 for 64 x 2, 3.01
// for 112 x 2, 3.43 for 240 x 1). Then two rows of 160, two pixels a thread,
// each thread's sums added into the group's once (4K: scale 0 8.92 -> 8.13
// ms, 2 0.331 -> 0.293, 3 0.076 -> 0.070; scale 0 at 144 x 2 8.49, 176 x 2
// 8.65, 192 x 2 11.2, 160 x 3 10.7). Scale 1 was 1.50 -> 2.01 until main's
// loop over the pixels was kept a loop (below): 1.405 -> 1.293.
// Rows share no vertical work; a wider tile computes fewer columns beyond its
// pixels (16 of 176 here).
// WIDE, for Apple's GPUs: one row of 480, a column's four words read and
// written as one vector instead of one by one, and vertical adding a tap
// pair's products before it splits them. M1 Pro, 4K 10-bit, scale 0: 8.40 ms,
// 7.44 with the vector, 6.62 as one row of 480, 5.98 with the products added.
#ifndef WIDE
#define WIDE 0
#endif
#if WIDE
#define TW 480
#else
#define TW 160
#endif
#ifndef TH
#define TH 1
#endif
#define THREADS 160
#if TW * TH > 511
#error "group_words packs the sums of at most 511 pixels"
#endif
#define TCOLS (TW + FW - 1)    // the columns the tile's horizontal filters read
// The group's sums: the nine of statistics(), the fourth (num_non_log, 31
// bits a pixel) as its low and high 16 bits. 512 pixels' worth of each
// fits in 32 bits.
#define VALUES 10
// The vertical pass's results, row by row.
#if WIDE
groupshared uint4 gTile[TH * TCOLS];
groupshared uint gNext[TH * TCOLS];  // the fifth word: the next scale's samples
#define NEXT(at) gNext[at]
#else
groupshared uint gTile[VIF_TMP_WORDS * TH * TCOLS];  // word by word
#define NEXT(at) gTile[4 * plane + (at)]
#endif
// The group's sums, each subgroup's added in (the engine uses this shader
// only where the GPU has subgroup arithmetic). Integer sums: the same in
// any order.
// The ten values added up in seven words: the small ones packed, as
// group_words says.
#define WORDS 7
groupshared int gTotals[WORDS];

#include "vif_stats.slang"


// A tap's samples, the reference's and the distorted's, from the word at
// `at` (its row's first word plus the column's): `shift` and `mask` pick the
// column's sample out of it (pictures of 8 or 16 bits a sample).
uint2 samples_at(int at, uint shift, uint mask)
{
#if SAMPLES16 || SAMPLES8
    return uint2(uint(refIn[at]), uint(disIn[at]));
#elif SRC_PICTURE
    return uint2((refIn[at] >> shift) & mask, (disIn[at] >> shift) & mask);
#else
    const uint word = refIn[at];
    return uint2(word & 0xFFFFu, word >> 16);
#endif
}

// vif_vert.slang's main for one pixel, into the tile at `at`: the same
// integers made another way. The filter is symmetric: taps fi and FW - 1 - fi
// add their samples, or their products, before their one coefficient
// multiplies them (the next scale's filter too). The products p of two
// samples (r r, d d, r d): with 8-bit samples below 2^16, and their sums,
// at most 65025 times the coefficients' sum, 65536, below 2^32 (shiftSq 0:
// kept as they are); with 16-bit samples, any value, below 2^32, and split
// at bit 16: hi = sum c (p >> 16) and lo = sum c (p & 0xFFFF) are each at
// most 65535 * 65536, so hi 2^16 + lo is vif_vert's 48-bit sum exactly. The
// word kept, bits shiftSq.. of the sum + addSq (shiftSq <= 16), is
// hi 2^(16 - shiftSq) + ((lo + addSq) >> shiftSq) modulo 2^32, lo + addSq
// below 2^32.
void vertical(int x, int y, uint at)
{
    // Each tap's word: its row's first (rows inside the picture a stride
    // apart, the others mirrored) plus the column's.
#if SAMPLES16 || SAMPLES8
    const int column = x;  // in samples: rows 2 (4) stride apart
    const uint shift = 0, mask = 0xFFFFu;
#elif SRC_PICTURE && BPC16
    const int column = x >> 1;
    const uint shift = uint(x & 1) * 16, mask = 0xFFFFu;
#elif SRC_PICTURE
    const int column = x >> 2;
    const uint shift = uint(x & 3) * 8, mask = 0xFFu;
#else
    const int column = x;
    const uint shift = 0, mask = 0;
#endif
#if SAMPLES16
    const int stride = 2 * kStride;  // samples a row
#elif SAMPLES8
    const int stride = 4 * kStride;
#else
    const int stride = kStride;
#endif
    int words[FW];
    if (y >= FW / 2 && y + FW / 2 < kH) {
        int at = (y - FW / 2) * stride + column;
        for (int fi = 0; fi < FW; ++fi) {
            words[fi] = at;
            at += stride;
        }
    } else {
        for (int fi = 0; fi < FW; ++fi) {
            int row = abs(y - FW / 2 + fi);
            if (row >= kH)
                row = 2 * kH - row - 2;
            words[fi] = row * stride + column;
        }
    }
    const bool nextRow = (y & 1) == 0;  // the next scale's samples: even rows
    uint mu1 = 0, mu2 = 0, refRdSum = 0, disRdSum = 0;
    uint hi[3] = { 0, 0, 0 }, lo[3] = { 0, 0, 0 };
#if WIDE && !SMALL
    lo[0] = lo[1] = lo[2] = kAddSq;
#endif
    for (int fi = 0; fi <= FW / 2; ++fi) {
        const int fj = FW - 1 - fi;
        const bool pair = fi < fj;
        const uint2 a = samples_at(words[fi], shift, mask), b = pair ? samples_at(words[fj], shift, mask) : uint2(0, 0);
        const uint coefficient = kVifFilter[SCALE][fi];
        mu1 += coefficient * (a.x + b.x);
        mu2 += coefficient * (a.y + b.y);
        const uint pa[3] = { a.x * a.x, a.y * a.y, a.x * a.y }, pb[3] = { b.x * b.x, b.y * b.y, b.x * b.y };
        for (int k = 0; k < 3; ++k) {
#if SMALL
            lo[k] += coefficient * (pa[k] + pb[k]);
#elif WIDE
            // Apple: lo is the whole sum S + addSq modulo 2^32 (it starts at
            // addSq), hi as below; the word is made from them at the end.
            lo[k] += coefficient * (pa[k] + pb[k]);
            hi[k] += coefficient * ((pa[k] >> 16) + (pb[k] >> 16));
#elif defined(AMD_CARRY)
            // The sum of the two products, 33 bits: its carry goes to hi.
            // hi 2^16 + lo is the same as below.
            const uint both = pa[k] + pb[k];
            hi[k] += coefficient * ((both >> 16) + (both < pa[k] ? 65536u : 0u));
            lo[k] += coefficient * (both & 0xFFFFu);
#else
            hi[k] += coefficient * ((pa[k] >> 16) + (pb[k] >> 16));
            lo[k] += coefficient * ((pa[k] & 0xFFFFu) + (pb[k] & 0xFFFFu));
#endif
        }
#if FW_RD > 0
        if (nextRow && fi >= OFF) {
            const uint next = kVifFilter[SCALE + 1][fi - OFF];
            refRdSum += next * (a.x + b.x);
            disRdSum += next * (a.y + b.y);
        }
#endif
    }
    const uint plane = TH * TCOLS;
#if WIDE
    uint4 results;
#define WORD(k) results[k]
#else
#define WORD(k) gTile[(k) * plane + at]
#endif
    WORD(0) = (((mu1 + kAddVP) >> kShiftVP) & 0xFFFFu) | ((((mu2 + kAddVP) >> kShiftVP) & 0xFFFFu) << 16);
    for (int k = 0; k < 3; ++k) {
#if SMALL
        WORD(k + 1) = lo[k];
#elif WIDE
        // S + addSq - hi 2^16 is the sum of the low halves plus addSq, below
        // 2^32: lo minus hi 2^16, wrapping, is it exactly.
        WORD(k + 1) = (hi[k] << (16 - kShiftSq)) + ((lo[k] - (hi[k] << 16)) >> kShiftSq);
#else
        WORD(k + 1) = (hi[k] << (16 - kShiftSq)) + ((lo[k] + kAddSq) >> kShiftSq);
#endif
    }
#if WIDE
    gTile[at] = results;
#endif
#if FW_RD > 0
    if (nextRow)
        NEXT(at) = (((refRdSum + kAddVP) >> kShiftVP) & 0xFFFFu)
                   | ((((disRdSum + kAddVP) >> kShiftVP) & 0xFFFFu) << 16);
#endif
}

[shader("compute")]
[numthreads(THREADS, 1, 1)]
void main(uint3 group : SV_GroupID, uint local : SV_GroupIndex)
{
    const int x0 = int(group.x) * TW, y0 = int(group.y) * TH;
#if LOG_VERIFY && FAST_LOG
    if (group.x == 0 && group.y == 0 && local == 0) {  // every entry, once a pass
        uint wrong = 0;
        for (uint i = 0; i < 32768u; ++i) {
            uint value;
            if (fast_log(i, value) && value != log_table(i))
                ++wrong;
        }
        if (wrong != 0)
            InterlockedAdd(acc[2 * LOG_VERIFY], wrong);
    }
#endif
    if (local < WORDS)
        gTotals[local] = 0;  // before the barrier below; added to after it
    // The vertical pass for the tile's columns x0 - FW/2 .. x0 + TW - 1 + FW/2,
    // mirrored at the edges as the horizontal filter mirrors them (columns
    // only pixels beyond the row read are clamped into it, and unused).
    for (uint e = local; e < uint(TH * TCOLS); e += THREADS) {
        const int row = int(e / uint(TCOLS)), column = int(e % uint(TCOLS));
        const int y = y0 + row;
        if (y >= kH)
            continue;
#if WIDE
        if (x0 + column >= kW + FW - 1)  // no pixel's: most of a narrow picture's last tile
            continue;
#endif
        int x = abs(x0 - FW / 2 + column);
        if (x >= kW)
            x = 2 * kW - x - 2;
        vertical(clamp(x, 0, kW - 1), y, uint(row * TCOLS + column));
    }
    GroupMemoryBarrierWithGroupSync();

    int totals[VALUES];
    for (int i = 0; i < VALUES; ++i)
        totals[i] = 0;
    const uint plane = TH * TCOLS;
    // Kept a loop: unrolled, each of its turns is a copy of statistics()'s
    // long code, and the GPU's instruction cache takes the cost (Core Ultra 9
    // 285K's iGPU, scale 1 at two rows a tile, 4K: 1.88 ms against 1.29).
    [loop]
    for (uint o = local; o < uint(TW * TH); o += THREADS) {
        const int row = int(o / uint(TW)), px = int(o % uint(TW));
        const int x = x0 + px, y = y0 + row;
        if (x >= kW || y >= kH)
            continue;
        const uint base = uint(row * TCOLS + px);
        uint mu1 = 0, mu2 = 0;
        uint refSqHigh = 0, refSqLow = 0, disSqHigh = 0, disSqLow = 0, refDisHigh = 0, refDisLow = 0;
        // vif_hori.slang's filter: symmetric taps added before their
        // coefficient multiplies them, 48-bit sums in two 32-bit halves.
        for (int fj = 0; fj <= FW / 2; ++fj) {
            const uint a = base + uint(fj), b = base + uint(FW - 1 - fj);
            const uint coefficient = kVifFilter[SCALE][fj];
            const bool pair = fj < FW / 2;
#if WIDE
            const uint4 wordsA = gTile[a], wordsB = pair ? gTile[b] : uint4(0, 0, 0, 0);
            uint meansA = wordsA.x, meansB = wordsB.x;
            uint refSqA = wordsA.y, refSqB = wordsB.y;
            uint disSqA = wordsA.z, disSqB = wordsB.z;
            uint refDisA = wordsA.w, refDisB = wordsB.w;
#else
            uint meansA = gTile[a], meansB = pair ? gTile[b] : 0u;
            uint refSqA = gTile[plane + a], refSqB = pair ? gTile[plane + b] : 0u;
            uint disSqA = gTile[2 * plane + a], disSqB = pair ? gTile[2 * plane + b] : 0u;
            uint refDisA = gTile[3 * plane + a], refDisB = pair ? gTile[3 * plane + b] : 0u;
#endif
            mu1 += coefficient * ((meansA & 0xFFFFu) + (meansB & 0xFFFFu));
            mu2 += coefficient * ((meansA >> 16) + (meansB >> 16));
            refSqHigh += coefficient * ((refSqA >> 16) + (refSqB >> 16));
            refSqLow += coefficient * ((refSqA & 0xFFFFu) + (refSqB & 0xFFFFu));
            disSqHigh += coefficient * ((disSqA >> 16) + (disSqB >> 16));
            disSqLow += coefficient * ((disSqA & 0xFFFFu) + (disSqB & 0xFFFFu));
            refDisHigh += coefficient * ((refDisA >> 16) + (refDisB >> 16));
            refDisLow += coefficient * ((refDisA & 0xFFFFu) + (refDisB & 0xFFFFu));
        }
        int sums[SUMS];
        for (int i = 0; i < SUMS; ++i)
            sums[i] = 0;
        statistics(mu1, mu2, refSqHigh + ((refSqLow + 32768u) >> 16), disSqHigh + ((disSqLow + 32768u) >> 16),
                   refDisHigh + ((refDisLow + 32768u) >> 16), sums);
        totals[0] += sums[0];
        totals[1] += sums[1];
        totals[2] += sums[2];
        totals[3] += sums[3] & 0xFFFF;
        totals[4] += sums[3] >> 16;
        for (int i = 4; i < SUMS; ++i)
            totals[i + 1] += sums[i];
    }
#if FW_RD > 0
    // The next scale's samples: even pixels of even rows, a thread each (a
    // subgroup's lanes busy, where in the loop above half would wait).
    for (uint o = local; o < uint(TW / 2 * TH); o += THREADS) {
        const int row = int(o / uint(TW / 2)), px = 2 * int(o % uint(TW / 2));
        const int x = x0 + px, y = y0 + row;
        if (x >= kW || y >= kH || (y & 1) != 0)
            continue;
        const uint base = uint(row * TCOLS + px);
        uint refRdSum = 0, disRdSum = 0;
        for (int fj = OFF; fj <= FW / 2; ++fj) {
            const uint a = base + uint(fj), b = base + uint(FW - 1 - fj);
            const bool pair = fj < FW / 2;
            const uint next = kVifFilter[SCALE + 1][fj - OFF];
            const uint samplesA = NEXT(a), samplesB = pair ? NEXT(b) : 0u;
            refRdSum += next * ((samplesA & 0xFFFFu) + (samplesB & 0xFFFFu));
            disRdSum += next * ((samplesA >> 16) + (samplesB >> 16));
        }
        const int at = (y / 2) * kRdStride + x / 2;
        refRd[at] = (((refRdSum + 32768u) >> 16) & 0xFFFFu) | ((((disRdSum + 32768u) >> 16) & 0xFFFFu) << 16);
    }
#endif

    // Each subgroup's sum of every word, added into the group's: the words'
    // sums are the values' sums, packed the same way (nothing overflows its
    // field: see group_words).
    const int words[WORDS] = { totals[0] + (totals[1] << 14) + (totals[5] << 23), totals[2], totals[3], totals[4],
                               totals[7], totals[9], totals[6] + (totals[8] << 16) };
    for (int i = 0; i < WORDS; ++i) {
        const int sum = WaveActiveSum(words[i]);
        if (WaveIsFirstLane())
            InterlockedAdd(gTotals[i], sum);
    }
    GroupMemoryBarrierWithGroupSync();
    if (local < SUMS) {  // a sum a thread
        // group_words: a group has at most 511 pixels, and a pixel adds
        // -16..-3 to x, 0 or 1 to num_x and den_non_log, -63..63 to each
        // limit's x2: x (at least -8176) in the first word's low 14 bits,
        // num_x and den_non_log (at most 511) 9 bits each above it (the word
        // taken modulo 2^32); the two x2 (within +-32193) in 16 bits each of
        // the last word.
        const int first = gTotals[0], last = gTotals[6];
        const int x = (first << 18) >> 18, x2 = (last << 16) >> 16;
        const uint counts = uint(first - x) >> 14;
        const int values[SUMS] = { x, int(counts & 0x1FFu), gTotals[1], 0, int(counts >> 9), x2, gTotals[4],
                                   (last - x2) >> 16, gTotals[5] };
        const int64_t value = local == 3 ? int64_t(gTotals[2]) + (int64_t(gTotals[3]) << 16) : int64_t(values[local]);
        if (value != 0)
            acc_add64(acc, kSlot + local, uint64_t(value));
    }
}
