// Derived from libvmaf (https://github.com/Netflix/vmaf), Copyright 2016-2026
// Netflix, Inc., licensed under the BSD+Patent License
// (https://opensource.org/licenses/BSDplusPatent); see LICENSE at the root of
// this repository.
//
// The picture conversion of the HDR VMAF models (vmaf_picture_convert: zimg's
// resizes, depth changes and colour operations) run from the plan
// vmaf_picture_convert_gpu_plan() builds (libvmaf/picture_gpu_plan.h states
// each step's arithmetic). One dispatch per step (or pair of steps):
//   STEP 1  RESIZE_FLOAT_H / _V
//   STEP 2  RESIZE_INT16_H / _V
//   STEP 3  COLOUR (UPSAMPLE: with the resizes down before it, which then
//           have no dispatch of their own)
//   STEP 4  CONVERT
//   STEP 5  two resizes, across then down or down then across, as one
//           (FLOATS: float, else int16)
//   STEP 6  COLOUR as STEP 3 with UPSAMPLE, and the float resizes of up to
//           two of its planes (a STEP 5 pair each) in the same pass
// The plan's samples come out bit for bit as zimg's on the CPU only if every
// float operation rounds as there: the shader is compiled with NO_CONTRACTION
// (every multiply and add decorated NoContraction, so none is fused), and
// fma() stands exactly where zimg's AVX2 code fuses (GLSL's Fma, which every
// GPU maker runs as one rounding; the host's guard compares a whole
// picture with the CPU's and falls back to it if a driver does otherwise).
// Rounding to an integer and to a half float is done without the driver's
// round() (GLSL leaves its ties to the driver).
//
// Bindings: 0 the plan's words (vv_context's copy of it, followed by where
// each of its buffers is: `places`), 1 the source planes (16-bit samples, two
// a word), 2 the scratch buffers (32-bit elements), 3 and 4 the target's luma
// and chroma planes (16-bit, two a word). Each thread makes two neighbouring
// samples of a row, so that a 16-bit target word is written whole by one
// thread.

#ifndef UPSAMPLE
#define UPSAMPLE 0
#endif
#ifndef FLOATS
#define FLOATS 0  // STEP 5: float resizes (else int16)
#endif

[[vk::binding(0)]] StructuredBuffer<uint> plan;
[[vk::binding(1)]] StructuredBuffer<uint> source;
[[vk::binding(2)]] RWStructuredBuffer<uint> scratch;
[[vk::binding(3)]] RWStructuredBuffer<uint> targetLuma;
[[vk::binding(4)]] RWStructuredBuffer<uint> targetChroma;

[[vk::push_constant]] cbuffer Constants {
    uint step;      // the step record's offset in `plan` (STEP 5: the first step's)
    uint places;    // the offset of the buffers' places: three words each (where, base, stride)
    uint vertical;  // UPSAMPLE: where the down steps' offsets are in `plan` (then the across steps', then STEP 6's pairs'); STEP 5: the second step's offset
    uint zero;      // 0.0f, from outside so that fma(c, x, +0.0) is not folded into c * x
};

// Where a plan buffer is (the places' first word).
#define PLACE_SOURCE 0
#define PLACE_SCRATCH 1
#define PLACE_LUMA 2
#define PLACE_CHROMA 3
#define PLACE_SCRATCH16 4  // scratch of 16-bit samples, two a word (the low one first), from word `base` on

// The step record (picture_gpu_plan.h's VMAF_GPU_PLAN_S_*).
#define S_PLANES 1
#define S_IN 2
#define S_OUT 5
#define S_IN_W 8
#define S_IN_H 9
#define S_OUT_W 10
#define S_OUT_H 11
#define S_READ 12
#define S_WRITE 24
#define S_TABLE 36
#define S_FILTER_WIDTH 37
#define S_LIMIT 38

#define READ_FLOAT 0
#define READ_WORD 1
#define READ_W2F 2
#define WRITE_FLOAT 0  // (or WORD: either stores the float's bits)
#define WRITE_F2W 2

#define OP_MATRIX 1
#define OP_TO_LINEAR 2

// The step's shape, fixed when its pipeline is made: the words of the plan
// that decide what the shader does rather than with what (a resize's filter
// width and direction, how planes are read and written, which kind of
// buffer each is, a colour step's operations), so that the driver unrolls
// the filters and drops the branches not taken. The pass's constant word
// 4 + i is shape word i (conversion.cpp's add_side puts them after the four
// that are pushed; a pass's word k is specialization constant k); the
// plan's floats and places stay in `plan`, read at run time.
[vk::constant_id(4)] const uint kShape0 = 0;
[vk::constant_id(5)] const uint kShape1 = 0;
[vk::constant_id(6)] const uint kShape2 = 0;
[vk::constant_id(7)] const uint kShape3 = 0;
[vk::constant_id(8)] const uint kShape4 = 0;
[vk::constant_id(9)] const uint kShape5 = 0;
[vk::constant_id(10)] const uint kShape6 = 0;
[vk::constant_id(11)] const uint kShape7 = 0;
[vk::constant_id(12)] const uint kShape8 = 0;
[vk::constant_id(13)] const uint kShape9 = 0;
[vk::constant_id(14)] const uint kShape10 = 0;
[vk::constant_id(15)] const uint kShape11 = 0;
[vk::constant_id(16)] const uint kShape12 = 0;
[vk::constant_id(17)] const uint kShape13 = 0;
[vk::constant_id(18)] const uint kShape14 = 0;
[vk::constant_id(19)] const uint kShape15 = 0;
[vk::constant_id(20)] const uint kShape16 = 0;
[vk::constant_id(21)] const uint kShape17 = 0;
[vk::constant_id(22)] const uint kShape18 = 0;
[vk::constant_id(23)] const uint kShape19 = 0;
[vk::constant_id(24)] const uint kShape20 = 0;
[vk::constant_id(25)] const uint kShape21 = 0;
[vk::constant_id(26)] const uint kShape22 = 0;
[vk::constant_id(27)] const uint kShape23 = 0;
[vk::constant_id(28)] const uint kShape24 = 0;
[vk::constant_id(29)] const uint kShape25 = 0;
[vk::constant_id(30)] const uint kShape26 = 0;
[vk::constant_id(31)] const uint kShape27 = 0;
[vk::constant_id(32)] const uint kShape28 = 0;

// Word a, b or c by p (0, 1 or 2): a plane's own shape word.
#define PICK3(p, a, b, c) ((p) == 0u ? (a) : (p) == 1u ? (b) : (c))

struct Place {
    uint where, base, stride;  // stride: rows of a target plane apart (samples); else packed
};

// Where plan buffer `buffer` is; `where` the kind its shape gives.
Place place_of(uint buffer, uint where)
{
    Place p;
    p.where = where;
    p.base = plan[places + 3 * buffer + 1];
    p.stride = plan[places + 3 * buffer + 2];
    return p;
}

// Element `index` of a source or scratch buffer (rows packed).
uint load(Place p, uint index)
{
    if (p.where == PLACE_SOURCE) {
        const uint at = p.base + index;
        return (source[at >> 1] >> ((at & 1u) * 16u)) & 0xFFFFu;
    }
    if (p.where == PLACE_SCRATCH16) {
        const uint at = 2u * p.base + index;
        return (scratch[at >> 1] >> ((at & 1u) * 16u)) & 0xFFFFu;
    }
    return scratch[p.base + index];
}

// Samples x and x + 1 of row y (the second only if `both`) of a plan buffer
// `width` wide. A target's base and stride are even (the host checks), and
// so is a 16-bit scratch buffer's width, so that x, which is even, starts a
// word.
void store2(Place p, uint width, uint x, uint y, uint v0, uint v1, bool both)
{
    if (p.where == PLACE_SCRATCH) {
        const uint at = p.base + y * width + x;
        scratch[at] = v0;
        if (both)
            scratch[at + 1] = v1;
        return;
    }
    const uint packed = (v0 & 0xFFFFu) | (both ? (v1 << 16) : 0u);
    if (p.where == PLACE_SCRATCH16) {
        scratch[p.base + ((y * width + x) >> 1)] = packed;
        return;
    }
    const uint word = (p.base + y * p.stride + x) >> 1;
    if (p.where == PLACE_LUMA)
        targetLuma[word] = packed;
    else
        targetChroma[word] = packed;
}

// A 32-bit value is 0 if it is NaN or its magnitude reaches 2^31 (where the
// CPU's cvtps_epi32 gives INT_MIN), tested on its bits: Vulkan does not
// promise isnan() without float controls.
bool out_of_int_range(float v) { return (asuint(v) & 0x7FFFFFFFu) >= 0x4F000000u; }

// v (not NaN) rounded to the nearest integer, ties to even, and clamped to
// 0..top (an integer below 2^23): clamping first gives the same. The
// fraction c - trunc(c) is exact. (Slang folds the usual (c + 2^23) - 2^23
// into c.)
uint round_clamped(float v, float top)
{
    const float c = min(max(v, 0.0), top);
    const uint t = uint(c);
    const float fraction = c - float(t);
    return t + ((fraction > 0.5 || (fraction == 0.5 && (t & 1u) != 0u)) ? 1u : 0u);
}

// The read of element `raw` as a float, or as an integer for READ_WORD
// (kind: the read's kind, the shape's; mode: the step's read words of the
// plane, whose scale and offset it takes).
float read_value(uint kind, uint mode, uint raw)
{
    if (kind == READ_W2F)
        return fma(asfloat(plan[mode + 1]), float(raw), asfloat(plan[mode + 2]));
    if (kind == READ_WORD)
        return float(raw);
    return asfloat(raw);
}

uint write_value(uint kind, uint mode, float x)
{
    if (kind != WRITE_F2W)
        return asuint(x);
    const float v = fma(asfloat(plan[mode + 1]), x, asfloat(plan[mode + 2]));
    if (out_of_int_range(v))
        return 0;
    return min(round_clamped(v, 65535.0), plan[mode + 3]);
}

// A float's bits as a half float's, rounded to nearest even (cvtps_ph).
uint half_from_float(float f)
{
    const uint x = asuint(f);
    const uint sign = (x >> 16) & 0x8000u;
    const uint a = x & 0x7FFFFFFFu;
    if (a > 0x7F800000u)
        return sign | 0x7E00u | ((a >> 13) & 0x3FFu);  // NaN, quiet
    if (a >= 0x477FF000u)
        return sign | 0x7C00u;  // rounds past the largest half: infinity
    if (a >= 0x38800000u) {     // a normal half
        uint r = a - 0x38000000u;
        r += 0xFFFu + ((r >> 13) & 1u);
        return sign | (r >> 13);
    }
    if (a <= 0x33000000u)  // half of the smallest half denormal or less: zero
        return sign;
    const uint shift = 126u - (a >> 23);  // a half denormal
    const uint m = (a & 0x7FFFFFu) | 0x800000u;
    uint q = m >> shift;
    const uint rest = m & ((1u << shift) - 1u), half = 1u << (shift - 1u);
    if (rest > half || (rest == half && (q & 1u) != 0u))
        ++q;
    return sign | q;
}

#if STEP == 1 || STEP == 2 || STEP == 5 || (STEP == 3 && UPSAMPLE) || STEP == 6
#if STEP == 1 || (STEP == 5 && FLOATS) || STEP == 3 || STEP == 6
#define RESIZE_FLOATS 1
#else
#define RESIZE_FLOATS 0
#endif

// Tap k (coefficient c, input v) of a float resize into accumulator k % 2
// (zimg's AVX2 kernels); each accumulator's first tap starts it:
// fma(c, x, +0.0) across, c * x down (they differ only in a zero's sign).
void add_tap(uint k, float c, float v, bool down, inout float acc0, inout float acc1)
{
    if (k == 0)
        acc0 = down ? c * v : fma(c, v, asfloat(zero));
    else if (k == 1)
        acc1 = down ? c * v : fma(c, v, asfloat(zero));
    else if ((k & 1u) == 0u)
        acc0 = fma(c, v, acc0);
    else
        acc1 = fma(c, v, acc1);
}

// What resize step `s` writes at (x, y): its shape's filter width, direction
// (1: down), read and write kinds, and where its input is.
uint resize_sample(uint s, uint fw, uint down, uint read, uint write, uint inWhere, uint x, uint y)
{
    const uint inW = plan[s + S_IN_W];
    const uint i = down != 0 ? y : x;
    const uint table = plan[s + S_TABLE];
    const uint left = plan[table + i];
    const uint coef = table + (down != 0 ? plan[s + S_OUT_H] : plan[s + S_OUT_W]) + i * fw;
    const uint stepIn = down != 0 ? inW : 1u;
    uint at = down != 0 ? left * inW + x : y * inW + left;
    const Place in = place_of(plan[s + S_IN], inWhere);
#if RESIZE_FLOATS
    float acc0 = 0.0, acc1 = 0.0;
    for (uint k = 0; k < fw; ++k, at += stepIn)
        add_tap(k, asfloat(plan[coef + k]), read_value(read, s + S_READ, load(in, at)), down != 0, acc0, acc1);
    return write_value(write, s + S_WRITE, fw == 1 ? acc0 : acc0 + acc1);
#else
    // Exact in 32-bit integers, any order.
    int sum = 0;
    for (uint k = 0; k < fw; ++k, at += stepIn)
        sum += int(plan[coef + k]) * (int(load(in, at)) - 32768);
    const int v = clamp((sum + 8192) >> 14, -32768, 32767);
    return uint(min(v, int(plan[s + S_LIMIT]) - 32768) + 32768);
#endif
}
#endif

#if STEP == 1 || STEP == 2
// A resize's shape: filter width, direction (1: down), read and write kinds,
// and where its input and output are.
#define FW kShape0
#define DOWN kShape1
#define READ kShape2
#define WRITE kShape3
#define IN_WHERE kShape4
#define OUT_WHERE kShape5
#endif

#if STEP == 5
// Two resizes of a plane as one pass (conversion.cpp's plan_pairs): the
// first (push constant `step`) across or down into scratch that only the
// second (push constant `vertical`), the other way, reads. A workgroup makes
// a TILE x TILE tile of the second's output from the first's samples that
// the tile's filters reach, which it makes into shared memory (each as the
// first step would have written it) instead of a scratch buffer: the samples
// come out the same, and the first's output is neither written nor read
// back. The shape: the first's filter width, direction (1: down), read and
// write kinds and where its input is; the second's filter width, read and
// write kinds and where its output is.
#define A_FW kShape0
#define A_DOWN kShape1
#define A_READ kShape2
#define A_WRITE kShape3
#define A_IN_WHERE kShape4
#define B_FW kShape5
#define B_READ kShape6
#define B_WRITE kShape7
#define B_OUT_WHERE kShape8
#define TILE 32
#define SPAN 64  // the first's samples a tile's filters reach in the second's direction, at most (the host checks)

groupshared uint gMiddle[TILE * SPAN];

// The second step's sample (x, y) of the tile whose first sample in its
// direction is `lo`: its taps from gMiddle (rows of TILE when it goes down,
// of SPAN across).
uint second_sample(uint x, uint y, uint x0, uint y0, uint lo)
{
    const uint s = vertical;
    const bool down = A_DOWN == 0;
    const uint i = down ? y : x;
    const uint table = plan[s + S_TABLE];
    const uint coef = table + (down ? plan[s + S_OUT_H] : plan[s + S_OUT_W]) + i * B_FW;
    uint at = down ? (plan[table + i] - lo) * TILE + (x - x0) : (y - y0) * SPAN + (plan[table + i] - lo);
    const uint stepIn = down ? TILE : 1u;
#if RESIZE_FLOATS
    float acc0 = 0.0, acc1 = 0.0;
    for (uint k = 0; k < B_FW; ++k, at += stepIn)
        add_tap(k, asfloat(plan[coef + k]), read_value(B_READ, s + S_READ, gMiddle[at]), down, acc0, acc1);
    return write_value(B_WRITE, s + S_WRITE, B_FW == 1 ? acc0 : acc0 + acc1);
#else
    int sum = 0;
    for (uint k = 0; k < B_FW; ++k, at += stepIn)
        sum += int(plan[coef + k]) * (int(gMiddle[at]) - 32768);
    const int v = clamp((sum + 8192) >> 14, -32768, 32767);
    return uint(min(v, int(plan[s + S_LIMIT]) - 32768) + 32768);
#endif
}
#endif

#if STEP == 3 || STEP == 6
// A colour step's shape: the operations' count and kinds (up to 8), then by
// plane the read and write kinds and where its input and output are, and
// with UPSAMPLE its down step's filter width (0: the plane read as planned)
// and read kind.
#define OPS kShape0
#define READ(p) PICK3(p, kShape9, kShape10, kShape11)
#define WRITE(p) PICK3(p, kShape12, kShape13, kShape14)
#define IN_WHERE(p) PICK3(p, kShape15, kShape16, kShape17)
#define OUT_WHERE(p) PICK3(p, kShape18, kShape19, kShape20)
#define DOWN_FW(p) PICK3(p, kShape21, kShape22, kShape23)
#define DOWN_READ(p) PICK3(p, kShape24, kShape25, kShape26)
// and its across step's filter width (0: the down step reads its room) and
// read kind, 9 bits a plane in shape word 27.
#define ACROSS_FW(p) ((kShape27 >> (9u * (p))) & 127u)
#define ACROSS_READ(p) ((kShape27 >> (9u * (p) + 7u)) & 3u)
#endif

#if (STEP == 3 || STEP == 6) && UPSAMPLE
// The upsample's resize down made in the colour step (UPSAMPLE,
// convert_colour_up): where the plan makes a colour step's plane by a float
// resize across a source plane and then one down into scratch
// (conversion.cpp's plan_upsample), the across step runs as planned but into
// scratch that the colour step leaves alone (its room), and each colour
// sample's value of the plane is what the down step would have written
// there, made here from the across step's samples as that step makes it.
// Push constant `vertical` is where the down steps are, a word a plane; the
// host has pointed each one's input at its room. Or, where the plane's
// across step is made here too (ACROSS_FW, its offset a word a plane after
// the down steps'), each of the down step's taps is the across step's
// sample made from the source as STEP 1 makes it: no room, and no pass.

// What down step `d` (filter width fw, read kind `read`) of plane p writes
// at (x, y): its taps into accumulators k % 2, as STEP 1 adds them.
uint down_value(uint p, uint d, uint fw, uint read, uint x, uint y)
{
    const uint table = plan[d + S_TABLE];
    const uint coef = table + plan[d + S_OUT_H] + y * fw;
    const uint inW = plan[d + S_IN_W];
    const uint left = plan[table + y];
    uint at = left * inW + x;
    const uint across = plan[vertical + 3 + p];
    float acc0 = 0.0, acc1 = 0.0;
    for (uint k = 0; k < fw; ++k, at += inW) {
        const float c = asfloat(plan[coef + k]);
        uint raw;
        if (ACROSS_FW(p) != 0)
            raw = resize_sample(across, ACROSS_FW(p), 0u, ACROSS_READ(p), WRITE_FLOAT, PLACE_SOURCE, x, left + k);
        else  // (only then is the down step's input a room, with memory)
            raw = load(place_of(plan[d + S_IN], PLACE_SCRATCH), at);
        const float v = read_value(read, d + S_READ, raw);
        if (k == 0)
            acc0 = c * v;
        else if (k == 1)
            acc1 = c * v;
        else if ((k & 1u) == 0u)
            acc0 = fma(c, v, acc0);
        else
            acc1 = fma(c, v, acc1);
    }
    return write_value(WRITE_FLOAT, d + S_WRITE, fw == 1 ? acc0 : acc0 + acc1);
}
#endif

#if STEP == 3 || STEP == 6
// Operation k's kind (shape word 1 + k): a choice the driver resolves once
// the loop over the operations is unrolled.
uint op_kind(uint k)
{
    return k == 0u ? kShape1 : k == 1u ? kShape2 : k == 2u ? kShape3 : k == 3u ? kShape4
         : k == 4u ? kShape5 : k == 5u ? kShape6 : k == 6u ? kShape7 : kShape8;
}

// One colour operation on the three channels.
void colour_op(uint kind, uint at, inout float v[3])
{
    float next[3];
    if (kind == OP_MATRIX) {
        // Every product and sum rounded, in this order (zimg's AVX code).
        for (uint r = 0; r < 3; ++r) {
            const float ab = asfloat(plan[at + 3 * r]) * v[0] + asfloat(plan[at + 3 * r + 1]) * v[1];
            next[r] = ab + asfloat(plan[at + 3 * r + 2]) * v[2];
        }
    } else if (kind == OP_TO_LINEAR) {
        for (uint ch = 0; ch < 3; ++ch) {
            const float s = fma(v[ch], 32768.0, 16384.0);
            const uint i = out_of_int_range(s) ? 0u : round_clamped(s, 65536.0);
            next[ch] = asfloat(plan[at + i]);
        }
    } else {
        for (uint ch = 0; ch < 3; ++ch)
            next[ch] = asfloat(plan[at + half_from_float(v[ch])]);
    }
    v = next;
}

uint3 colour_sample(uint x, uint y, uint index)
{
    float v[3];
    [unroll]
    for (uint p = 0; p < 3; ++p) {
#if UPSAMPLE
        const uint raw = DOWN_FW(p) != 0 ? down_value(p, plan[vertical + p], DOWN_FW(p), DOWN_READ(p), x, y)
                                         : load(place_of(plan[step + S_IN + p], IN_WHERE(p)), index);
#else
        const uint raw = load(place_of(plan[step + S_IN + p], IN_WHERE(p)), index);
#endif
        v[p] = read_value(READ(p), step + S_READ + 4 * p, raw);
    }
    // The operations in order, each of its kind (shape words 1 to 8).
    const uint list = plan[step + S_TABLE];
    [unroll]
    for (uint k = 0; k < OPS; ++k)
        colour_op(op_kind(k), plan[list + 2 * k + 1], v);
    uint3 out;
    [unroll]
    for (uint p = 0; p < 3; ++p)
        out[p] = write_value(WRITE(p), step + S_WRITE + 4 * p, v[p]);
    return out;
}
#endif

#if STEP == 4
// A conversion's shape: its read and write kinds, where its input and
// output are.
#define READ kShape0
#define WRITE kShape1
#define IN_WHERE kShape2
#define OUT_WHERE kShape3
#endif

#if STEP == 6
// The colour step and the float resizes of up to two of its planes, each a
// pair (STEP 5's: down then across or across then down) that alone reads
// what the colour step writes there, as one pass (conversion.cpp's
// plan_colour_down). A workgroup makes a CD_TW x CD_TH tile of the pairs'
// output: the colour step's samples that the tile's filters reach go into
// shared memory (each plane's as the colour step would have written it),
// then the first steps' samples that the tile's second steps read, also in
// shared memory, then the second steps' from those, each as its step makes
// it (22 KB of shared memory a workgroup; the host checks the limit). The
// colour step's other planes are written a sample at a time (to scratch a
// word a sample: the host keeps them out of 16-bit scratch), each sample by
// one tile: the tile owns the rows from its first output row's filter's
// left to the next tile's (the first tile from 0, the last to the end), and
// the same in columns.
// The pairs' shape (shape word 28, bits): the first's filter width (0-6),
// direction (7, 1: down), read and write kinds (8-9, 10-11); the second's
// filter width (12-18), read and write kinds (19-20, 21-22) and where its
// output is (23-25, the same for every plane: the host sees to it); the
// planes made down here (26-28, a bit each). In `plan` at `vertical` + 6 +
// p and + 9 + p: plane p's first and second step (after the across steps'
// offsets).
#define CD_SHAPE kShape28
#define CD_A_FW (CD_SHAPE & 127u)
#define CD_A_DOWN ((CD_SHAPE >> 7) & 1u)
#define CD_A_READ ((CD_SHAPE >> 8) & 3u)
#define CD_A_WRITE ((CD_SHAPE >> 10) & 3u)
#define CD_B_FW ((CD_SHAPE >> 12) & 127u)
#define CD_B_READ ((CD_SHAPE >> 19) & 3u)
#define CD_B_WRITE ((CD_SHAPE >> 21) & 3u)
#define CD_B_OUT_WHERE ((CD_SHAPE >> 23) & 7u)  // (3 bits: PLACE_SCRATCH16 is 4)
#define CD_PLANES ((CD_SHAPE >> 26) & 7u)
#define CD_TW 32
#define CD_TH 16
#define CD_ROWS 32  // the colour samples a tile reaches, at most (the host checks)
#define CD_COLS 56
#define CD_PLANE (CD_ROWS * CD_COLS)
#define CD_MIDDLE 1024  // a plane's first-step samples: CD_TH x CD_COLS (first down) or CD_ROWS x CD_TW (across)

groupshared uint gColour[2 * CD_PLANE];   // 14 KB
groupshared uint gMiddle[2 * CD_MIDDLE];  // 8 KB

// The samples tile t (first output sample `o0`, to `oEnd`, of n) reaches
// in the colour step's `size` along a filter table: [lo, hi) for the
// filters, [own0, own1) the ones it writes.
void reach(uint table, uint fw, uint o0, uint oEnd, uint n, uint size, out uint lo, out uint hi, out uint own0, out uint own1)
{
    const uint first = plan[table + o0];
    own0 = o0 == 0 ? 0u : first;
    own1 = oEnd == n ? size : plan[table + oEnd];
    lo = min(own0, first);
    hi = max(own1, plan[table + oEnd - 1] + fw);
}

// A thread of the 16 x 16: the colour samples of its rows and columns 16
// apart, then the first steps' of the planes made down here, then two
// neighbouring samples of a row of the tile for each such plane.
[numthreads(16, 16, 1)]
void main(uint3 group : SV_GroupID, uint3 inGroup : SV_GroupThreadID, uint local : SV_GroupIndex)
{
    const bool aDown = CD_A_DOWN != 0;
    const uint q = (CD_PLANES & 1u) != 0 ? 0u : (CD_PLANES & 2u) != 0 ? 1u : 2u;  // the first such plane
    const uint a = plan[vertical + 6 + q], b = plan[vertical + 9 + q];
    const uint outW = plan[b + S_OUT_W], outH = plan[b + S_OUT_H];
    const uint colourW = plan[step + S_OUT_W], colourH = plan[step + S_OUT_H];
    const uint down = aDown ? a : b, across = aDown ? b : a;
    const uint x0 = group.x * CD_TW, y0 = group.y * CD_TH;
    const uint xEnd = min(x0 + CD_TW, outW), yEnd = min(y0 + CD_TH, outH);
    uint r0, r1, ownR0, ownR1, c0, c1, ownC0, ownC1;
    reach(plan[down + S_TABLE], aDown ? CD_A_FW : CD_B_FW, y0, yEnd, outH, colourH, r0, r1, ownR0, ownR1);
    reach(plan[across + S_TABLE], aDown ? CD_B_FW : CD_A_FW, x0, xEnd, outW, colourW, c0, c1, ownC0, ownC1);
    const uint width = c1 - c0;
    for (uint i = local; i < (r1 - r0) * width; i += 256) {
        {
            const uint r = r0 + i / width, c = c0 + i % width;
            const uint3 v = colour_sample(c, r, r * colourW + c);
            const bool own = r >= ownR0 && r < ownR1 && c >= ownC0 && c < ownC1;
            uint slot = 0;
            [unroll]
            for (uint p = 0; p < 3; ++p) {
                if (((CD_PLANES >> p) & 1u) != 0) {
                    gColour[slot * CD_PLANE + (r - r0) * CD_COLS + (c - c0)] = v[p];
                    ++slot;
                } else if (own) {
                    store2(place_of(plan[step + S_OUT + p], OUT_WHERE(p)), colourW, c, r, v[p], 0u, false);
                }
            }
        }
    }
    GroupMemoryBarrierWithGroupSync();
    // The first steps' samples the tile's second steps read: going down
    // first, the tile's rows by the colour samples' columns (rows of
    // CD_COLS); across first, the colour samples' rows by the tile's
    // columns (rows of CD_TW). Each as the first step would write it.
    {
        const uint rows = aDown ? yEnd - y0 : r1 - r0, columns = aDown ? c1 - c0 : xEnd - x0;
        const uint pitch = aDown ? CD_COLS : CD_TW;
        uint slot = 0;
        [unroll]
        for (uint p = 0; p < 3; ++p) {
            if (((CD_PLANES >> p) & 1u) != 0) {
                const uint pa = plan[vertical + 6 + p];
                const uint table = plan[pa + S_TABLE];
                const uint coefs = table + (aDown ? plan[pa + S_OUT_H] : plan[pa + S_OUT_W]);
                for (uint i = inGroup.y; i < rows; i += 16) {
                    for (uint j = inGroup.x; j < columns; j += 16) {
                        // Its sample at (row, column) of the first step's output.
                        const uint o = aDown ? y0 + i : x0 + j;
                        uint at = slot * CD_PLANE + (aDown ? (plan[table + o] - r0) * CD_COLS + j
                                                           : i * CD_COLS + (plan[table + o] - c0));
                        const uint coef = coefs + o * CD_A_FW;
                        float m0 = 0.0, m1 = 0.0;
                        for (uint t = 0; t < CD_A_FW; ++t, at += aDown ? CD_COLS : 1u)
                            add_tap(t, asfloat(plan[coef + t]), read_value(CD_A_READ, pa + S_READ, gColour[at]), aDown, m0, m1);
                        gMiddle[slot * CD_MIDDLE + i * pitch + j] = write_value(CD_A_WRITE, pa + S_WRITE, CD_A_FW == 1 ? m0 : m0 + m1);
                    }
                }
                ++slot;
            }
        }
    }
    GroupMemoryBarrierWithGroupSync();
    const uint x = x0 + inGroup.x * 2, y = y0 + inGroup.y;
    if (x >= xEnd || y >= yEnd)
        return;
    const bool both = x + 1 < xEnd;
    uint slot = 0;
    [unroll]
    for (uint p = 0; p < 3; ++p) {
        if (((CD_PLANES >> p) & 1u) != 0) {
            const uint pb = plan[vertical + 9 + p];
            const uint table = plan[pb + S_TABLE];
            const uint coefs = table + (aDown ? plan[pb + S_OUT_W] : plan[pb + S_OUT_H]);
            uint v[2] = { 0u, 0u };
            [unroll]
            for (uint e = 0; e < 2; ++e) {
                if (e == 1 && !both)
                    break;
                // The second step's sample at (x + e, y): along the row when
                // the first went down, else down the column.
                const uint o = aDown ? x + e : y;
                uint at = slot * CD_MIDDLE + (aDown ? (y - y0) * CD_COLS + (plan[table + o] - c0)
                                                    : (plan[table + o] - r0) * CD_TW + (x + e - x0));
                const uint coef = coefs + o * CD_B_FW;
                float acc0 = 0.0, acc1 = 0.0;
                for (uint k = 0; k < CD_B_FW; ++k, at += aDown ? 1u : CD_TW)
                    add_tap(k, asfloat(plan[coef + k]), read_value(CD_B_READ, pb + S_READ, gMiddle[at]), !aDown, acc0, acc1);
                v[e] = write_value(CD_B_WRITE, pb + S_WRITE, CD_B_FW == 1 ? acc0 : acc0 + acc1);
            }
            store2(place_of(plan[pb + S_OUT], CD_B_OUT_WHERE), outW, x, y, v[0], v[1], both);
            ++slot;
        }
    }
}
#elif STEP != 5
[numthreads(16, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    const uint outW = plan[step + S_OUT_W], outH = plan[step + S_OUT_H];
    const uint x = id.x * 2, y = id.y;
    if (x >= outW || y >= outH)
        return;
    const bool both = x + 1 < outW;
#if STEP == 1 || STEP == 2
    const uint v0 = resize_sample(step, FW, DOWN, READ, WRITE, IN_WHERE, x, y);
    const uint v1 = both ? resize_sample(step, FW, DOWN, READ, WRITE, IN_WHERE, x + 1, y) : 0u;
    store2(place_of(plan[step + S_OUT], OUT_WHERE), outW, x, y, v0, v1, both);
#elif STEP == 3
    // Each sample's three planes are read before any is written: the step
    // may write a buffer it reads.
    const uint index = y * outW + x;
    const uint3 a = colour_sample(x, y, index), b = both ? colour_sample(x + 1, y, index + 1) : uint3(0, 0, 0);
    [unroll]
    for (uint p = 0; p < 3; ++p)
        store2(place_of(plan[step + S_OUT + p], OUT_WHERE(p)), outW, x, y, a[p], b[p], both);
#else
    const uint index = y * outW + x;
    const Place in = place_of(plan[step + S_IN], IN_WHERE);
    const uint v0 = write_value(WRITE, step + S_WRITE, read_value(READ, step + S_READ, load(in, index)));
    const uint v1 = both ? write_value(WRITE, step + S_WRITE, read_value(READ, step + S_READ, load(in, index + 1))) : 0u;
    store2(place_of(plan[step + S_OUT], OUT_WHERE), outW, x, y, v0, v1, both);
#endif
}
#else
// A thread makes two neighbouring samples of a row in each of four rows,
// 8 apart, of the tile.
[numthreads(16, 8, 1)]
void main(uint3 group : SV_GroupID, uint3 inGroup : SV_GroupThreadID, uint local : SV_GroupIndex)
{
    const uint s = vertical;
    const uint outW = plan[s + S_OUT_W], outH = plan[s + S_OUT_H];
    const uint x0 = group.x * TILE, y0 = group.y * TILE;
    const uint xEnd = min(x0 + TILE, outW), yEnd = min(y0 + TILE, outH);
    // The first's samples the tile reaches, lo to lo + span - 1 in the second's
    // direction (its filters' lefts rise with the output).
    const bool down = A_DOWN == 0;
    const uint table = plan[s + S_TABLE];
    const uint lo = plan[table + (down ? y0 : x0)];
    const uint span = plan[table + (down ? yEnd : xEnd) - 1] + B_FW - lo;
    for (uint i = local; i < TILE * span; i += 128) {
        if (down) {
            const uint r = i / TILE, c = i % TILE;
            if (x0 + c < xEnd)
                gMiddle[i] = resize_sample(step, A_FW, A_DOWN, A_READ, A_WRITE, A_IN_WHERE, x0 + c, lo + r);
        } else {
            const uint r = i / span, c = i % span;
            if (y0 + r < yEnd)
                gMiddle[r * SPAN + c] = resize_sample(step, A_FW, A_DOWN, A_READ, A_WRITE, A_IN_WHERE, lo + c, y0 + r);
        }
    }
    GroupMemoryBarrierWithGroupSync();
    const uint x = x0 + inGroup.x * 2;
    if (x >= xEnd)
        return;
    const bool both = x + 1 < xEnd;
    const Place out = place_of(plan[s + S_OUT], B_OUT_WHERE);
    [unroll]
    for (uint j = 0; j < TILE / 8; ++j) {
        const uint y = y0 + inGroup.y + 8 * j;
        if (y < yEnd) {
            const uint v0 = second_sample(x, y, x0, y0, lo), v1 = both ? second_sample(x + 1, y, x0, y0, lo) : 0u;
            store2(out, outW, x, y, v0, v1, both);
        }
    }
}
#endif
