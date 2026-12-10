// Derived from libvmaf (https://github.com/Netflix/vmaf), whose CUDA feature
// extractors are Copyright 2016-2023 Netflix, Inc. and Copyright 2021 NVIDIA
// Corporation, licensed under the BSD+Patent License
// (https://opensource.org/licenses/BSDplusPatent); see
// LICENSE at the root of this repository.
//
// The HDR models' picture conversion on the GPU (vv_v1_convert).
#include "conversion.h"

#include "../../libvmaf/include/libvmaf/picture_gpu_plan.h"

#include <algorithm>

namespace vv {
namespace {

// Every plan buffer of `kind` this engine lays out: a source plane (Y, U or
// V of the 4:2:0 source), a target plane (this context's size: the features'
// luma, SpEED's chroma) or scratch.
bool plan_buffer_fits(uint32_t kind, uint32_t plane, uint64_t elements, const uint32_t sourceW[3],
                             const uint32_t sourceH[3], int w, int h)
{
    if (kind == VMAF_GPU_PLAN_SCRATCH)
        return elements > 0 && elements < (1ull << 30);
    if (plane > 2)
        return false;
    if (kind == VMAF_GPU_PLAN_SOURCE)
        return elements == (uint64_t)sourceW[plane] * sourceH[plane];
    const uint64_t targetW = plane ? (uint64_t)(w >> 1) : (uint64_t)w, targetH = plane ? (uint64_t)(h >> 1) : (uint64_t)h;
    return kind == VMAF_GPU_PLAN_TARGET && elements == targetW * targetH;
}

// The upsample's resize down made in the colour step (convert.slang's
// UPSAMPLE; the plans have it for the chroma planes): where a checked plan's
// colour step reads a plane that a float
// resize down wrote into scratch from what a float resize across wrote into
// scratch from a source plane, the down step is left out (its pass, and its
// output written and read again): the across step writes somewhere the steps
// leave alone until the colour step has read it, which makes the down step's
// samples from there. Only where no step that runs reads what the plan would
// have had in a buffer by then that is not there; else nothing changes.
struct Upsample {
    std::vector<char> skip;  // the down steps left out
    uint32_t down[3] = {};   // the colour step's plane p's down step's offset (0: the plane read as planned)
    uint32_t across[3] = {}; // ... and its across step's index
    // Where an across step writes: a plan scratch buffer's elements from
    // `offset` on, or new scratch (buffer -1).
    struct Room { int buffer = -1; uint64_t offset = 0, elements = 0; } room[3];
};

Upsample plan_upsample(const uint32_t *plan)
{
    const uint32_t steps = plan[VMAF_GPU_PLAN_H_STEP_COUNT], buffers = plan[VMAF_GPU_PLAN_H_BUFFER_COUNT];
    auto step = [&](uint32_t i) { return plan + plan[VMAF_GPU_PLAN_H_STEPS] + i * VMAF_GPU_PLAN_STEP_WORDS; };
    auto record = [&](uint32_t b) { return plan + plan[VMAF_GPU_PLAN_H_BUFFERS] + b * VMAF_GPU_PLAN_BUFFER_WORDS; };
    // The last step before `before` that writes buffer b, or -1.
    auto writer = [&](uint32_t b, uint32_t before) {
        for (int j = (int)before - 1; j >= 0; --j)
            for (uint32_t p = 0; p < step((uint32_t)j)[VMAF_GPU_PLAN_S_PLANES]; ++p)
                if (step((uint32_t)j)[VMAF_GPU_PLAN_S_OUT + p] == b)
                    return j;
        return -1;
    };
    Upsample none, u;
    u.skip.assign(steps, 0);
    int colour = -1;
    for (uint32_t i = 0; i < steps; ++i)
        if (step(i)[VMAF_GPU_PLAN_S_KIND] == VMAF_GPU_PLAN_COLOUR) {
            if (colour >= 0)
                return none;
            colour = (int)i;
        }
    if (colour < 0)
        return none;
    const uint32_t *c = step((uint32_t)colour);
    std::vector<char> moved(steps, 0);  // the across steps, which write elsewhere
    bool any = false;
    for (uint32_t p = 0; p < 3; ++p) {
        const int down = writer(c[VMAF_GPU_PLAN_S_IN + p], (uint32_t)colour);
        if (down < 0 || step((uint32_t)down)[VMAF_GPU_PLAN_S_KIND] != VMAF_GPU_PLAN_RESIZE_FLOAT_V)
            continue;
        const uint32_t *d = step((uint32_t)down);
        const int across = writer(d[VMAF_GPU_PLAN_S_IN], (uint32_t)down);
        if (across < 0 || step((uint32_t)across)[VMAF_GPU_PLAN_S_KIND] != VMAF_GPU_PLAN_RESIZE_FLOAT_H || moved[(size_t)across])
            continue;
        const uint32_t *a = step((uint32_t)across);
        if (record(a[VMAF_GPU_PLAN_S_IN])[VMAF_GPU_PLAN_B_KIND] != VMAF_GPU_PLAN_SOURCE
            || record(a[VMAF_GPU_PLAN_S_OUT])[VMAF_GPU_PLAN_B_KIND] != VMAF_GPU_PLAN_SCRATCH
            || record(d[VMAF_GPU_PLAN_S_OUT])[VMAF_GPU_PLAN_B_KIND] != VMAF_GPU_PLAN_SCRATCH
            || d[VMAF_GPU_PLAN_S_WRITE] == VMAF_GPU_PLAN_WRITE_F2W  // (convert.slang's down_value stores floats)
            || a[VMAF_GPU_PLAN_S_OUT_W] != d[VMAF_GPU_PLAN_S_IN_W] || a[VMAF_GPU_PLAN_S_OUT_H] != d[VMAF_GPU_PLAN_S_IN_H]
            || d[VMAF_GPU_PLAN_S_OUT_W] != c[VMAF_GPU_PLAN_S_OUT_W] || d[VMAF_GPU_PLAN_S_OUT_H] != c[VMAF_GPU_PLAN_S_OUT_H])
            continue;
        u.down[p] = (uint32_t)(d - plan);
        u.across[p] = (uint32_t)across;
        u.room[p].elements = (uint64_t)a[VMAF_GPU_PLAN_S_OUT_W] * a[VMAF_GPU_PLAN_S_OUT_H];
        u.skip[(size_t)down] = moved[(size_t)across] = 1;
        any = true;
    }
    if (!any)
        return none;
    // Whether every step that runs reads only what it would have read
    // without the change, with the rooms as in u. fresh[b]: how many of
    // buffer b's leading elements hold what the plan has there by now (all
    // at the start; none once a step left out or moved would have written
    // it, or a room is written in it, until a step that runs writes it
    // again). And no step that runs writes a room's buffer from the room's
    // across step to the colour step.
    auto holds = [&]() {
        std::vector<uint64_t> fresh(buffers, UINT64_MAX);
        for (uint32_t i = 0; i < steps; ++i) {
            const uint32_t *s = step(i);
            const uint32_t planes = s[VMAF_GPU_PLAN_S_PLANES];
            if (u.skip[i]) {  // (what it would write is not there: the colour step makes it from the room)
                fresh[s[VMAF_GPU_PLAN_S_OUT]] = 0;
                continue;
            }
            for (uint32_t p = 0; p < planes; ++p)
                if (!((int)i == colour && u.down[p])
                    && (uint64_t)s[VMAF_GPU_PLAN_S_IN_W] * s[VMAF_GPU_PLAN_S_IN_H] > fresh[s[VMAF_GPU_PLAN_S_IN + p]])
                    return false;
            for (uint32_t p = 0; p < planes; ++p) {
                const uint32_t out = s[VMAF_GPU_PLAN_S_OUT + p];
                if (moved[i]) {
                    fresh[out] = 0;  // (the across step's own output, which it no longer writes)
                    continue;
                }
                for (uint32_t q = 0; q < 3; ++q)
                    if (u.down[q] && u.room[q].buffer == (int)out && u.across[q] < i && (int)i <= colour)
                        return false;
                fresh[out] = std::max<uint64_t>(fresh[out], (uint64_t)s[VMAF_GPU_PLAN_S_OUT_W] * s[VMAF_GPU_PLAN_S_OUT_H]);
            }
            for (uint32_t q = 0; q < 3; ++q)
                if (u.down[q] && u.across[q] == i && u.room[q].buffer >= 0)
                    fresh[(uint32_t)u.room[q].buffer] = 0;
        }
        return true;
    };
    if (!holds())
        return none;
    // Each room in plan scratch where it fits and holds, the rooms of a
    // buffer one after another; else new scratch.
    std::vector<uint64_t> used(buffers, 0);
    for (uint32_t p = 0; p < 3; ++p) {
        if (!u.down[p])
            continue;
        for (uint32_t b = 0; b < buffers && u.room[p].buffer < 0; ++b) {
            if (record(b)[VMAF_GPU_PLAN_B_KIND] != VMAF_GPU_PLAN_SCRATCH
                || used[b] + u.room[p].elements > record(b)[VMAF_GPU_PLAN_B_ELEMENTS])
                continue;
            u.room[p].buffer = (int)b;
            u.room[p].offset = used[b];
            if (holds())
                used[b] += u.room[p].elements;
            else
                u.room[p].buffer = -1;
        }
    }
    return u;
}

// Two resizes as one pass (convert.slang's STEP 5): where step i + 1 resizes
// the other way, of the same kind (float or int16), just what step i resized
// into scratch, and no step after it reads that scratch before one writes it
// again, step i runs inside step i + 1's pass, each tile of the second's
// output making the first's samples that its filters reach in shared memory
// (at most kTile x kSpan: the second's lefts rise and a tile's reach at most
// kSpan). first[i]: step i is made in step i + 1's pass.
constexpr uint32_t kTile = 32, kSpan = 64;  // convert.slang's TILE and SPAN

std::vector<char> plan_pairs(const uint32_t *plan, const std::vector<char> &skip)
{
    const uint32_t steps = plan[VMAF_GPU_PLAN_H_STEP_COUNT];
    auto step = [&](uint32_t i) { return plan + plan[VMAF_GPU_PLAN_H_STEPS] + i * VMAF_GPU_PLAN_STEP_WORDS; };
    auto record = [&](uint32_t b) { return plan + plan[VMAF_GPU_PLAN_H_BUFFERS] + b * VMAF_GPU_PLAN_BUFFER_WORDS; };
    auto partner = [](uint32_t kind) -> uint32_t {
        switch (kind) {
        case VMAF_GPU_PLAN_RESIZE_FLOAT_H: return VMAF_GPU_PLAN_RESIZE_FLOAT_V;
        case VMAF_GPU_PLAN_RESIZE_FLOAT_V: return VMAF_GPU_PLAN_RESIZE_FLOAT_H;
        case VMAF_GPU_PLAN_RESIZE_INT16_H: return VMAF_GPU_PLAN_RESIZE_INT16_V;
        case VMAF_GPU_PLAN_RESIZE_INT16_V: return VMAF_GPU_PLAN_RESIZE_INT16_H;
        default: return 0;
        }
    };
    std::vector<char> first(steps, 0);
    for (uint32_t i = 0; i + 1 < steps; ++i) {
        if (skip[i] || skip[i + 1] || (i > 0 && first[i - 1]))
            continue;
        const uint32_t *a = step(i), *b = step(i + 1);
        const uint32_t mid = a[VMAF_GPU_PLAN_S_OUT];
        if (!partner(a[VMAF_GPU_PLAN_S_KIND]) || b[VMAF_GPU_PLAN_S_KIND] != partner(a[VMAF_GPU_PLAN_S_KIND])
            || a[VMAF_GPU_PLAN_S_PLANES] != 1 || b[VMAF_GPU_PLAN_S_PLANES] != 1
            || b[VMAF_GPU_PLAN_S_IN] != mid || record(mid)[VMAF_GPU_PLAN_B_KIND] != VMAF_GPU_PLAN_SCRATCH
            || b[VMAF_GPU_PLAN_S_OUT] == a[VMAF_GPU_PLAN_S_IN] || b[VMAF_GPU_PLAN_S_OUT] == mid
            || a[VMAF_GPU_PLAN_S_OUT_W] != b[VMAF_GPU_PLAN_S_IN_W] || a[VMAF_GPU_PLAN_S_OUT_H] != b[VMAF_GPU_PLAN_S_IN_H])
            continue;
        // No later step reads what step i wrote.
        bool read = false;
        for (uint32_t j = i + 2; j < steps && !read; ++j) {
            const uint32_t *s = step(j);
            bool written = false;
            for (uint32_t p = 0; p < s[VMAF_GPU_PLAN_S_PLANES]; ++p) {
                read = read || s[VMAF_GPU_PLAN_S_IN + p] == mid;
                written = written || s[VMAF_GPU_PLAN_S_OUT + p] == mid;
            }
            if (written)
                break;
        }
        if (read)
            continue;
        // The second's lefts rise, and a tile's filters reach at most kSpan
        // of the first's samples.
        const bool down = b[VMAF_GPU_PLAN_S_KIND] == VMAF_GPU_PLAN_RESIZE_FLOAT_V
                          || b[VMAF_GPU_PLAN_S_KIND] == VMAF_GPU_PLAN_RESIZE_INT16_V;
        const uint32_t n = down ? b[VMAF_GPU_PLAN_S_OUT_H] : b[VMAF_GPU_PLAN_S_OUT_W];
        const uint32_t *left = plan + b[VMAF_GPU_PLAN_S_TABLE];
        const uint32_t fw = b[VMAF_GPU_PLAN_S_FILTER_WIDTH];
        bool fits = true;
        for (uint32_t k = 1; k < n && fits; ++k)
            fits = left[k] >= left[k - 1];
        for (uint32_t t = 0; t < n && fits; t += kTile)
            fits = (uint64_t)left[std::min(t + kTile, n) - 1] + fw - left[t] <= kSpan;
        if (fits)
            first[i] = 1;
    }
    return first;
}

// The colour step and the float resizes of up to two of its planes as one
// pass (convert.slang's STEP 6): where a colour step's plane p goes to
// scratch that the next step to touch reads, that step being a float pair's
// first (plan_pairs) that reads only it, and nothing reads it after; no step
// between the colour step and the pair's second touches the pair's output;
// the pairs of the planes so made have the same shape, sizes and filter
// lefts; the colour step's other planes go to scratch that none of its
// inputs read from a buffer is; and each CD_TW x CD_TH tile of the pairs'
// output reaches at most CD_ROWS x CD_COLS of the colour step's samples (and
// owns its part of them, conversion as convert.slang's reach()). Then the
// pairs' steps have no pass of their own, and the colour step's plane p is
// not written.
constexpr uint32_t kColourTileW = 32, kColourTileH = 16, kColourRows = 32, kColourCols = 56;  // convert.slang's CD_*
constexpr uint32_t kColourShared = (2 * kColourRows * kColourCols + 2 * 1024) * 4;  // its gColour and gMiddle

struct ColourDown {
    int colour = -1;
    uint32_t first[3] = {}, second[3] = {};  // plane p's pair, by offset in the plan (0: none)
    uint32_t planes = 0;                     // a bit a plane
    std::vector<char> gone;                  // the pairs' steps
};

ColourDown plan_colour_down(const uint32_t *plan, const std::vector<char> &skip, const std::vector<char> &paired,
                            const Upsample &up)
{
    const uint32_t steps = plan[VMAF_GPU_PLAN_H_STEP_COUNT];
    auto stepAt = [&](uint32_t i) { return plan[VMAF_GPU_PLAN_H_STEPS] + i * VMAF_GPU_PLAN_STEP_WORDS; };
    auto step = [&](uint32_t i) { return plan + stepAt(i); };
    auto record = [&](uint32_t b) { return plan + plan[VMAF_GPU_PLAN_H_BUFFERS] + b * VMAF_GPU_PLAN_BUFFER_WORDS; };
    auto touches = [&](uint32_t i, uint32_t b) {
        const uint32_t *s = step(i);
        for (uint32_t p = 0; p < s[VMAF_GPU_PLAN_S_PLANES]; ++p)
            if (s[VMAF_GPU_PLAN_S_IN + p] == b || s[VMAF_GPU_PLAN_S_OUT + p] == b)
                return true;
        return false;
    };
    ColourDown none, cd;
    for (uint32_t i = 0; i < steps; ++i)
        if (step(i)[VMAF_GPU_PLAN_S_KIND] == VMAF_GPU_PLAN_COLOUR && !skip[i])
            cd.colour = (int)i;
    if (cd.colour < 0)
        return none;
    const uint32_t ci = (uint32_t)cd.colour;
    const uint32_t *c = step(ci);
    int model = -1;  // the first plane's pair: the others' match it
    for (uint32_t p = 0; p < 3 && cd.planes != 3 && cd.planes != 5 && cd.planes != 6; ++p) {
        const uint32_t out = c[VMAF_GPU_PLAN_S_OUT + p];
        if (record(out)[VMAF_GPU_PLAN_B_KIND] != VMAF_GPU_PLAN_SCRATCH)
            continue;
        bool shared = false;  // (another plane's output too)
        for (uint32_t q = 0; q < 3; ++q)
            shared = shared || (q != p && c[VMAF_GPU_PLAN_S_OUT + q] == out);
        uint32_t j = ci + 1;
        while (j < steps && !touches(j, out))
            ++j;
        if (shared || j + 1 >= steps || !paired[j])
            continue;
        const uint32_t *a = step(j), *b = step(j + 1);
        const uint32_t aKind = a[VMAF_GPU_PLAN_S_KIND];
        if ((aKind != VMAF_GPU_PLAN_RESIZE_FLOAT_H && aKind != VMAF_GPU_PLAN_RESIZE_FLOAT_V)
            || a[VMAF_GPU_PLAN_S_IN] != out || a[VMAF_GPU_PLAN_S_OUT] == out || b[VMAF_GPU_PLAN_S_OUT] == out
            || a[VMAF_GPU_PLAN_S_IN_W] != c[VMAF_GPU_PLAN_S_OUT_W] || a[VMAF_GPU_PLAN_S_IN_H] != c[VMAF_GPU_PLAN_S_OUT_H])
            continue;
        // Nothing between touches the pair's output, and nothing after reads
        // the plane before a step writes all of it. The pair's output is none
        // of what the fused pass reads or writes otherwise: the colour step's
        // inputs and outputs, and the rooms (plan_upsample keeps a room's
        // buffer from writes only up to the colour step).
        const uint32_t bOut = b[VMAF_GPU_PLAN_S_OUT];
        bool clear = true;
        for (uint32_t q = 0; q < 3; ++q)
            clear = clear && bOut != c[VMAF_GPU_PLAN_S_IN + q] && bOut != c[VMAF_GPU_PLAN_S_OUT + q]
                    && !(up.room[q].elements && up.room[q].buffer == (int)bOut);
        for (uint32_t k = ci + 1; k < j && clear; ++k)
            clear = !touches(k, bOut);
        for (uint32_t k = j + 2; k < steps && clear; ++k) {
            const uint32_t *s = step(k);
            bool written = false;
            for (uint32_t q = 0; q < s[VMAF_GPU_PLAN_S_PLANES]; ++q) {
                clear = clear && s[VMAF_GPU_PLAN_S_IN + q] != out;
                written = written || s[VMAF_GPU_PLAN_S_OUT + q] == out;
            }
            if (written) {
                clear = clear && (uint64_t)s[VMAF_GPU_PLAN_S_OUT_W] * s[VMAF_GPU_PLAN_S_OUT_H]
                                     >= (uint64_t)c[VMAF_GPU_PLAN_S_OUT_W] * c[VMAF_GPU_PLAN_S_OUT_H];
                break;
            }
        }
        if (!clear)
            continue;
        if (model >= 0) {
            const uint32_t *ma = step((uint32_t)model), *mb = step((uint32_t)model + 1);
            auto same = [&](const uint32_t *x, const uint32_t *y) {
                const bool down = x[VMAF_GPU_PLAN_S_KIND] == VMAF_GPU_PLAN_RESIZE_FLOAT_V;
                const uint32_t n = down ? x[VMAF_GPU_PLAN_S_OUT_H] : x[VMAF_GPU_PLAN_S_OUT_W];
                if (x[VMAF_GPU_PLAN_S_KIND] != y[VMAF_GPU_PLAN_S_KIND] || x[VMAF_GPU_PLAN_S_FILTER_WIDTH] != y[VMAF_GPU_PLAN_S_FILTER_WIDTH]
                    || x[VMAF_GPU_PLAN_S_READ] != y[VMAF_GPU_PLAN_S_READ] || x[VMAF_GPU_PLAN_S_WRITE] != y[VMAF_GPU_PLAN_S_WRITE]
                    || x[VMAF_GPU_PLAN_S_IN_W] != y[VMAF_GPU_PLAN_S_IN_W] || x[VMAF_GPU_PLAN_S_IN_H] != y[VMAF_GPU_PLAN_S_IN_H]
                    || x[VMAF_GPU_PLAN_S_OUT_W] != y[VMAF_GPU_PLAN_S_OUT_W] || x[VMAF_GPU_PLAN_S_OUT_H] != y[VMAF_GPU_PLAN_S_OUT_H])
                    return false;
                return memcmp(plan + x[VMAF_GPU_PLAN_S_TABLE], plan + y[VMAF_GPU_PLAN_S_TABLE], n * 4) == 0;
            };
            const uint32_t *mOut = record(mb[VMAF_GPU_PLAN_S_OUT]), *pOut = record(bOut);
            if (!same(ma, a) || !same(mb, b) || mOut[VMAF_GPU_PLAN_B_KIND] != pOut[VMAF_GPU_PLAN_B_KIND]
                || (mOut[VMAF_GPU_PLAN_B_PLANE] == 0) != (pOut[VMAF_GPU_PLAN_B_PLANE] == 0))  // (one place kind)
                continue;
        }
        if (model < 0)
            model = (int)j;
        cd.first[p] = stepAt(j);
        cd.second[p] = stepAt(j + 1);
        cd.planes |= 1u << p;
    }
    if (!cd.planes)
        return none;
    // The other planes: to scratch, and not what the colour step reads from a buffer.
    for (uint32_t p = 0; p < 3; ++p) {
        if (cd.planes >> p & 1u)
            continue;
        const uint32_t out = c[VMAF_GPU_PLAN_S_OUT + p];
        if (record(out)[VMAF_GPU_PLAN_B_KIND] != VMAF_GPU_PLAN_SCRATCH)
            return none;
        for (uint32_t q = 0; q < 3; ++q)
            if (!up.down[q] && c[VMAF_GPU_PLAN_S_IN + q] == out)
                return none;
    }
    // Every tile's reach, in rows (the down step's lefts) and columns.
    const uint32_t *a = step((uint32_t)model), *b = step((uint32_t)model + 1);
    const bool aDown = a[VMAF_GPU_PLAN_S_KIND] == VMAF_GPU_PLAN_RESIZE_FLOAT_V;
    const uint32_t *downStep = aDown ? a : b, *acrossStep = aDown ? b : a;
    auto fits = [&](const uint32_t *s, uint32_t n, uint32_t size, uint32_t tile, uint32_t most) {
        const uint32_t *left = plan + s[VMAF_GPU_PLAN_S_TABLE];
        const uint32_t fw = s[VMAF_GPU_PLAN_S_FILTER_WIDTH];
        for (uint32_t k = 1; k < n; ++k)
            if (left[k] < left[k - 1])
                return false;
        for (uint32_t t = 0; t < n; t += tile) {
            const uint32_t end = std::min(t + tile, n);
            const uint64_t own0 = t == 0 ? 0 : left[t], own1 = end == n ? size : left[end];
            const uint64_t lo = std::min<uint64_t>(own0, left[t]), hi = std::max<uint64_t>(own1, (uint64_t)left[end - 1] + fw);
            if (own1 < own0 || hi - lo > most)
                return false;
        }
        return true;
    };
    if (!fits(downStep, b[VMAF_GPU_PLAN_S_OUT_H], c[VMAF_GPU_PLAN_S_OUT_H], kColourTileH, kColourRows)
        || !fits(acrossStep, b[VMAF_GPU_PLAN_S_OUT_W], c[VMAF_GPU_PLAN_S_OUT_W], kColourTileW, kColourCols))
        return none;
    cd.gone.assign(steps, 0);
    for (uint32_t p = 0; p < 3; ++p)
        if (cd.planes >> p & 1u) {
            const uint32_t j = (cd.first[p] - plan[VMAF_GPU_PLAN_H_STEPS]) / VMAF_GPU_PLAN_STEP_WORDS;
            cd.gone[j] = cd.gone[j + 1] = 1;
        }
    return cd;
}

// A side's plan checked, step by step, so that the shaders read and write
// only inside their buffers whatever the words (a read past a buffer's end
// can reset the GPU), and kept.
} // namespace

int Conversion::load_plan(int side, const uint32_t *plan, size_t words, int w, int h)
{
    if (!plan || words < VMAF_GPU_PLAN_HEADER_WORDS || words > (1u << 26)
        || plan[VMAF_GPU_PLAN_H_MAGIC] != VMAF_GPU_PLAN_MAGIC || plan[VMAF_GPU_PLAN_H_VERSION] != VMAF_GPU_PLAN_VERSION
        || plan[VMAF_GPU_PLAN_H_WORDS] != words)
        return fail(-3, "not a picture conversion plan of this version");
    if (plan[VMAF_GPU_PLAN_H_DST_W] != (uint32_t)w || plan[VMAF_GPU_PLAN_H_DST_H] != (uint32_t)h
        || plan[VMAF_GPU_PLAN_H_DST_BPC] != 16)
        return fail(-3, "the conversion plan's target is not this context's size at 16 bits");
    const uint32_t buffers = plan[VMAF_GPU_PLAN_H_BUFFER_COUNT], steps = plan[VMAF_GPU_PLAN_H_STEP_COUNT];
    if (buffers > 64 || steps > 64 || (uint64_t)plan[VMAF_GPU_PLAN_H_BUFFERS] + (uint64_t)buffers * VMAF_GPU_PLAN_BUFFER_WORDS > words
        || (uint64_t)plan[VMAF_GPU_PLAN_H_STEPS] + (uint64_t)steps * VMAF_GPU_PLAN_STEP_WORDS > words)
        return fail(-3, "the conversion plan's buffers or steps run past its end");
    ConvertSide &c = convertSides[side];
    const uint32_t srcW = plan[VMAF_GPU_PLAN_H_SRC_W], srcH = plan[VMAF_GPU_PLAN_H_SRC_H];
    if (srcW < 2 || srcH < 2 || srcW > 16384 || srcH > 16384)
        return fail(-3, "the conversion plan's source size is not taken");
    if (plan[VMAF_GPU_PLAN_H_SRC_BPC] <= 8 || plan[VMAF_GPU_PLAN_H_SRC_BPC] > 16)  // (the shaders read 16-bit samples)
        return fail(-4, "the conversion runs on the GPU for sources of 9 to 16 bits");
    const uint32_t planeW[3] = { srcW, srcW >> 1, srcW >> 1 }, planeH[3] = { srcH, srcH >> 1, srcH >> 1 };
    std::vector<uint64_t> elements(buffers);
    std::vector<uint32_t> kinds(buffers);
    for (uint32_t b = 0; b < buffers; ++b) {
        const uint32_t *record = plan + plan[VMAF_GPU_PLAN_H_BUFFERS] + b * VMAF_GPU_PLAN_BUFFER_WORDS;
        kinds[b] = record[VMAF_GPU_PLAN_B_KIND];
        elements[b] = record[VMAF_GPU_PLAN_B_ELEMENTS];
        if (!plan_buffer_fits(kinds[b], record[VMAF_GPU_PLAN_B_PLANE], elements[b], planeW, planeH, w, h))
            return fail(-3, "a conversion plan buffer is not a plane this engine lays out");
    }
    auto table_fits = [&](uint64_t at, uint64_t count) { return at + count <= words; };
    for (uint32_t i = 0; i < steps; ++i) {
        const uint32_t *s = plan + plan[VMAF_GPU_PLAN_H_STEPS] + i * VMAF_GPU_PLAN_STEP_WORDS;
        const uint32_t kind = s[VMAF_GPU_PLAN_S_KIND], planes = s[VMAF_GPU_PLAN_S_PLANES];
        const uint32_t inW = s[VMAF_GPU_PLAN_S_IN_W], inH = s[VMAF_GPU_PLAN_S_IN_H];
        const uint32_t outW = s[VMAF_GPU_PLAN_S_OUT_W], outH = s[VMAF_GPU_PLAN_S_OUT_H];
        const bool resize = kind >= VMAF_GPU_PLAN_RESIZE_FLOAT_H && kind <= VMAF_GPU_PLAN_RESIZE_INT16_V;
        if ((!resize && kind != VMAF_GPU_PLAN_COLOUR && kind != VMAF_GPU_PLAN_CONVERT)
            || planes != (kind == VMAF_GPU_PLAN_COLOUR ? 3u : 1u) || !inW || !inH || !outW || !outH
            || inW > 16384 || inH > 16384 || outW > 16384 || outH > 16384 || (!resize && (inW != outW || inH != outH)))
            return fail(-3, "a conversion plan step is not one this engine runs");
        for (uint32_t p = 0; p < planes; ++p) {
            const uint32_t in = s[VMAF_GPU_PLAN_S_IN + p], out = s[VMAF_GPU_PLAN_S_OUT + p];
            const uint32_t read = s[VMAF_GPU_PLAN_S_READ + 4 * p], write = s[VMAF_GPU_PLAN_S_WRITE + 4 * p];
            if (in >= buffers || out >= buffers || kinds[in] == VMAF_GPU_PLAN_TARGET || kinds[out] == VMAF_GPU_PLAN_SOURCE
                || elements[in] < (uint64_t)inW * inH || elements[out] < (uint64_t)outW * outH
                || read > VMAF_GPU_PLAN_READ_W2F || write > VMAF_GPU_PLAN_WRITE_F2W || (resize && in == out))
                return fail(-3, "a conversion plan step reads or writes outside its buffers");
            // A target plane is written row by row at the engine's stride: the step makes all of it.
            if (kinds[out] == VMAF_GPU_PLAN_TARGET && elements[out] != (uint64_t)outW * outH)
                return fail(-3, "a conversion plan step writes part of a target plane");
        }
        const uint32_t table = s[VMAF_GPU_PLAN_S_TABLE], width = s[VMAF_GPU_PLAN_S_FILTER_WIDTH];
        if (resize) {
            const bool vertical = kind == VMAF_GPU_PLAN_RESIZE_FLOAT_V || kind == VMAF_GPU_PLAN_RESIZE_INT16_V;
            const uint32_t dim = vertical ? outH : outW, inDim = vertical ? inH : inW;
            // (an int16 resize's samples at most its limit: 16 bits, which PLACE_SCRATCH16 keeps)
            const bool int16 = kind == VMAF_GPU_PLAN_RESIZE_INT16_H || kind == VMAF_GPU_PLAN_RESIZE_INT16_V;
            if ((vertical ? outW != inW : outH != inH) || width < 1 || width > 64 || (int16 && s[VMAF_GPU_PLAN_S_LIMIT] > 65535)
                || !table_fits(table, (uint64_t)dim * (1 + width)))
                return fail(-3, "a conversion plan resize's filter runs past the plan or its picture");
            for (uint32_t k = 0; k < dim; ++k)
                if ((uint64_t)plan[table + k] + width > inDim)
                    return fail(-3, "a conversion plan resize's filter runs past the plan or its picture");
        } else if (kind == VMAF_GPU_PLAN_COLOUR) {
            if (width > 8 || !table_fits(table, 2ull * width))
                return fail(-3, "a conversion plan's colour operations run past its end");
            for (uint32_t k = 0; k < width; ++k) {
                const uint32_t op = plan[table + 2 * k], at = plan[table + 2 * k + 1];
                const uint32_t size = op == VMAF_GPU_PLAN_OP_MATRIX ? 9 : op == VMAF_GPU_PLAN_OP_TO_LINEAR ? 65537
                                    : op == VMAF_GPU_PLAN_OP_TO_GAMMA ? 65536 : 0;
                if (!size || !table_fits(at, size))
                    return fail(-3, "a conversion plan's colour operations run past its end");
            }
        }
    }
    c.words.assign(plan, plan + words);
    memcpy(c.planeW, planeW, sizeof planeW);
    memcpy(c.planeH, planeH, sizeof planeH);
    return 0;
}

// A side's places (convert.slang: where each plan buffer is, for each slot),
// its plan and places on the GPU, its scratch, and a pass per step that runs.
int Conversion::add_side(const BuildEnv &env, int side, SpeedFeature &speed)
{
    // What the passes are built from, by the names it had as the context's.
    VulkanDevice &gpu = env.gpu;
    PassBuilder &builder = env.builder;
    std::vector<Slot> &slots = env.slots;
    const int w = env.w, h = env.h;
    const uint32_t strideBytes = env.strideBytes;
    Buffer &picRef = env.picRef, &picDis = env.picDis;
    ConvertSide &c = convertSides[side];
    const uint32_t buffers = c.words[VMAF_GPU_PLAN_H_BUFFER_COUNT];
    const uint32_t chromaStride = chroma_stride_bytes(w), chromaPlane = chromaStride * (uint32_t)(h / 2);
    // The resize down in the colour step where the plan allows
    // (plan_upsample). With rooms, in the words on the GPU each moved across
    // step writes, and its down step reads, a buffer numbered after the
    // plan's (its room: in a plan scratch buffer or in new scratch); the down
    // steps' offsets, then the across steps' (0 with rooms), follow the plan
    // (push constant `vertical`).
    Upsample up = plan_upsample(c.words.data());
    // Or, where each such plane's across step writes floats (or words: the
    // bits) with a filter of at most 127 taps (ACROSS_FW's 7 bits; the plan's
    // are at most 64), the across steps made in the
    // colour step too, from the source (convert.slang's ACROSS_FW): no
    // rooms, and the across steps have no pass either.
    const uint32_t *stepsAt = c.words.data() + c.words[VMAF_GPU_PLAN_H_STEPS];
    bool acrossHere = env.colourAcross;
    bool anyDown = false;
    for (uint32_t p = 0; p < 3; ++p) {
        if (!up.down[p])
            continue;
        anyDown = true;
        const uint32_t *a = stepsAt + up.across[p] * VMAF_GPU_PLAN_STEP_WORDS;
        acrossHere = acrossHere && a[VMAF_GPU_PLAN_S_WRITE] != VMAF_GPU_PLAN_WRITE_F2W && a[VMAF_GPU_PLAN_S_FILTER_WIDTH] < 128;
    }
    acrossHere = acrossHere && anyDown;
    uint32_t acrossAt[3] = {};
    if (acrossHere) {
        for (uint32_t p = 0; p < 3; ++p) {
            if (!up.down[p])
                continue;
            acrossAt[p] = c.words[VMAF_GPU_PLAN_H_STEPS] + up.across[p] * VMAF_GPU_PLAN_STEP_WORDS;
            up.skip[up.across[p]] = 1;
            up.room[p] = Upsample::Room{};
        }
    }
    uint32_t rooms = 0;
    for (uint32_t p = 0; p < 3 && !acrossHere; ++p) {
        if (!up.down[p])
            continue;
        const uint32_t room = buffers + rooms++;
        c.words[c.words[VMAF_GPU_PLAN_H_STEPS] + up.across[p] * VMAF_GPU_PLAN_STEP_WORDS + VMAF_GPU_PLAN_S_OUT] = room;
        c.words[up.down[p] + VMAF_GPU_PLAN_S_IN] = room;
    }
    const uint32_t downAt = (uint32_t)c.words.size();
    c.words.insert(c.words.end(), up.down, up.down + 3);
    c.words.insert(c.words.end(), acrossAt, acrossAt + 3);
    c.words.insert(c.words.end(), 6, 0u);  // STEP 6's pairs (plan_colour_down, below)
    const bool upsample = rooms || acrossHere;
    // The resizes made two as one pass (plan_pairs): the first's step left
    // out, made in the second's pass (push constant `vertical` the second's
    // offset, `step` the first's). A scratch buffer that no pass reads or
    // writes then (the first's output) gets no memory of its own.
    const uint32_t steps = c.words[VMAF_GPU_PLAN_H_STEP_COUNT];
    const std::vector<char> skip = upsample ? up.skip : std::vector<char>(steps, 0);
    const std::vector<char> paired = env.resize2d ? plan_pairs(c.words.data(), skip) : std::vector<char>(steps, 0);
    // And the colour step with the float pairs of up to two of its planes
    // (plan_colour_down): those pairs' steps have no pass, and the colour
    // step's pass (push constant `vertical` = downAt, as with rooms) finds
    // plane p's first and second step at downAt + 6 + p and + 9 + p (after the across steps' offsets).
    const ColourDown cd = env.resize2d && env.colourDown && gpu.properties.limits.maxComputeSharedMemorySize >= kColourShared
                              ? plan_colour_down(c.words.data(), skip, paired, up) : ColourDown{};
    for (uint32_t p = 0; p < 3; ++p) {
        c.words[downAt + 6 + p] = cd.first[p];
        c.words[downAt + 9 + p] = cd.second[p];
    }
    auto gone = [&](uint32_t i) { return !cd.gone.empty() && cd.gone[i]; };
    std::vector<char> touched(buffers, 0);
    for (uint32_t i = 0; i < steps; ++i) {
        if (skip[i])
            continue;
        const uint32_t *s = c.words.data() + c.words[VMAF_GPU_PLAN_H_STEPS] + i * VMAF_GPU_PLAN_STEP_WORDS;
        for (uint32_t p = 0; p < s[VMAF_GPU_PLAN_S_PLANES]; ++p) {
            const uint32_t in = s[VMAF_GPU_PLAN_S_IN + p], out = s[VMAF_GPU_PLAN_S_OUT + p];
            // (a pair's second reads the first's samples from shared memory,
            // and the first writes them there; a colour step's plane made
            // from a room keeps its buffer, which the shader still names; the
            // across steps made in the colour step are skipped and write none;
            // a pair made in the colour step's pass reads the colour step's
            // samples from shared memory, which it does not write)
            const bool reads = !(i > 0 && paired[i - 1]) && !gone(i);
            const bool writes = !paired[i] && !((int)i == cd.colour && (cd.planes >> p & 1u));
            if (reads && in < buffers)
                touched[in] = 1;
            if (writes && out < buffers)
                touched[out] = 1;
        }
    }
    for (const Upsample::Room &room : up.room)
        if (room.elements && room.buffer >= 0)
            touched[(size_t)room.buffer] = 1;
    // Scratch that only ever holds 16-bit samples kept as such, two a word
    // (convert.slang's PLACE_SCRATCH16; half the memory and the traffic):
    // where every pass that writes the buffer writes words (an int16 resize,
    // or F2W) at an even width (so that each of store2's pairs is a word of
    // its own), and no room is in it.
    std::vector<char> narrow(buffers, 0);
    if (env.narrowScratch) {
        for (uint32_t b = 0; b < buffers; ++b) {
            const uint32_t *record = c.words.data() + c.words[VMAF_GPU_PLAN_H_BUFFERS] + b * VMAF_GPU_PLAN_BUFFER_WORDS;
            narrow[b] = record[VMAF_GPU_PLAN_B_KIND] == VMAF_GPU_PLAN_SCRATCH;
        }
        for (const Upsample::Room &room : up.room)
            if (room.elements && room.buffer >= 0)
                narrow[(size_t)room.buffer] = 0;
        for (uint32_t i = 0; i < steps; ++i) {
            if (skip[i] || paired[i])  // (a pair's first writes shared memory)
                continue;
            const uint32_t *s = c.words.data() + c.words[VMAF_GPU_PLAN_H_STEPS] + i * VMAF_GPU_PLAN_STEP_WORDS;
            const uint32_t kind = s[VMAF_GPU_PLAN_S_KIND];
            for (uint32_t p = 0; p < s[VMAF_GPU_PLAN_S_PLANES]; ++p) {
                const uint32_t out = s[VMAF_GPU_PLAN_S_OUT + p];
                const bool words = kind == VMAF_GPU_PLAN_RESIZE_INT16_H || kind == VMAF_GPU_PLAN_RESIZE_INT16_V
                                   || s[VMAF_GPU_PLAN_S_WRITE + 4 * p] == VMAF_GPU_PLAN_WRITE_F2W;
                if (out < buffers && (!words || s[VMAF_GPU_PLAN_S_OUT_W] % 2 != 0))
                    narrow[out] = 0;
            }
        }
        // STEP 6 writes the colour step's other planes a sample at a time
        // (each tile its own part, whose edges may split a word): a word each.
        if (cd.planes) {
            const uint32_t *s = c.words.data() + c.words[VMAF_GPU_PLAN_H_STEPS] + (uint32_t)cd.colour * VMAF_GPU_PLAN_STEP_WORDS;
            for (uint32_t p = 0; p < s[VMAF_GPU_PLAN_S_PLANES]; ++p)
                if (!(cd.planes >> p & 1u) && s[VMAF_GPU_PLAN_S_OUT + p] < buffers)
                    narrow[s[VMAF_GPU_PLAN_S_OUT + p]] = 0;
            // And the pairs' outputs take one place kind (CD_B_OUT_WHERE, the
            // first plane's): both narrow or neither.
            bool all = true;
            for (uint32_t p = 0; p < 3; ++p) {
                const uint32_t out = cd.second[p] ? c.words[cd.second[p] + VMAF_GPU_PLAN_S_OUT] : buffers;
                all = all && (out >= buffers || narrow[out]);
            }
            for (uint32_t p = 0; p < 3 && !all; ++p) {
                const uint32_t out = cd.second[p] ? c.words[cd.second[p] + VMAF_GPU_PLAN_S_OUT] : buffers;
                if (out < buffers)
                    narrow[out] = 0;
            }
        }
    }
    std::vector<uint32_t> places;
    uint64_t scratchWords = 0;
    std::vector<uint64_t> scratchAt(buffers);
    for (size_t k = 0; k < slots.size(); ++k) {
        scratchWords = 0;
        for (uint32_t b = 0; b < buffers; ++b) {
            scratchAt[b] = scratchWords;
            const uint32_t *record = c.words.data() + c.words[VMAF_GPU_PLAN_H_BUFFERS] + b * VMAF_GPU_PLAN_BUFFER_WORDS;
            const uint32_t plane = record[VMAF_GPU_PLAN_B_PLANE];
            switch (record[VMAF_GPU_PLAN_B_KIND]) {
            case VMAF_GPU_PLAN_SOURCE:  // in slot k's part of convertSource (16-bit samples)
                places.insert(places.end(), { 0u, (uint32_t)((k * convertSourceBytes + c.planeOffset[plane]) / 2), 0u });
                break;
            case VMAF_GPU_PLAN_SCRATCH:  // the side's own, the same for every slot: commit's first two barriers
                                         // (compute -> transfer -> compute) order it after the last frame's passes
                places.insert(places.end(), { narrow[b] ? 4u : 1u, (uint32_t)scratchWords, 0u });
                if (touched[b])
                    scratchWords += narrow[b] ? (record[VMAF_GPU_PLAN_B_ELEMENTS] + 1) / 2 : record[VMAF_GPU_PLAN_B_ELEMENTS];
                break;
            default:  // the target's: luma at the features' stride, chroma in SpEED's layout (ref U, ref V, dis U, dis V)
                if (plane == 0)
                    places.insert(places.end(), { 2u, 0u, strideBytes / 2 });
                else
                    places.insert(places.end(),
                                  { 3u, ((uint32_t)side * 2 + plane - 1) * chromaPlane / 2, chromaStride / 2 });
                break;
            }
        }
        for (const Upsample::Room &room : up.room) {
            if (!room.elements)
                continue;
            if (room.buffer >= 0) {
                places.insert(places.end(), { 1u, (uint32_t)(scratchAt[(size_t)room.buffer] + room.offset), 0u });
            } else {
                places.insert(places.end(), { 1u, (uint32_t)scratchWords, 0u });
                scratchWords += room.elements;
            }
        }
    }
    if (scratchWords >= (1ull << 30) || (uint64_t)slots.size() * convertSourceBytes >= (1ull << 32))
        return fail(-3, "the conversion's pictures are too large");
    c.placesAt = (uint32_t)c.words.size();
    c.placesWords = 3 * (buffers + rooms);
    c.words.insert(c.words.end(), places.begin(), places.end());
    const uint32_t *plan = c.words.data();
    const uint32_t placesAt = c.placesAt;
    if (int error = gpu.create_buffer(c.tables, c.words.size() * 4, Memory::device))
        return error;
    if (int error = env.upload(c.tables, c.words.data(), c.words.size() * 4))
        return error;
    if (int error = gpu.create_buffer(c.scratch, std::max<uint64_t>(scratchWords, 1) * 4, Memory::device))
        return error;
    Buffer *luma = side ? &picDis : &picRef;
    for (uint32_t i = 0; i < steps; ++i) {
        if (skip[i] || paired[i] || gone(i))
            continue;
        const uint32_t at = plan[VMAF_GPU_PLAN_H_STEPS] + i * VMAF_GPU_PLAN_STEP_WORDS;
        const uint32_t kind = plan[at + VMAF_GPU_PLAN_S_KIND];
        const bool fused = (int)i == cd.colour && cd.planes;
        const bool withDown = kind == VMAF_GPU_PLAN_COLOUR && (upsample || fused);
        const bool second = i > 0 && paired[i - 1];
        const uint32_t firstAt = at - VMAF_GPU_PLAN_STEP_WORDS;
        const int shader = second ? (kind <= VMAF_GPU_PLAN_RESIZE_FLOAT_V ? kShader_convert_resize2d_float
                                                                          : kShader_convert_resize2d_int16)
                           : fused ? kShader_convert_colour_down
                           : withDown ? kShader_convert_colour_up
                           : kind == VMAF_GPU_PLAN_COLOUR ? kShader_convert_colour
                           : kind == VMAF_GPU_PLAN_CONVERT ? kShader_convert_samples
                           : kind <= VMAF_GPU_PLAN_RESIZE_FLOAT_V ? kShader_convert_resize_float
                                                                  : kShader_convert_resize_int16;
        const uint32_t vertical = withDown ? downAt
                                  : kind == VMAF_GPU_PLAN_RESIZE_FLOAT_V || kind == VMAF_GPU_PLAN_RESIZE_INT16_V;
        // (the places' offset is slot 0's here: Conversion::record pushes the frame's slot's)
        std::vector<uint32_t> constants = { second ? firstAt : at, placesAt, second ? at : vertical, 0 };  // (the last: 0.0f)
        // Then the step's shape (convert.slang's kShape words), which its
        // pipeline is made for; `where` a buffer's kind of place (slot 0's,
        // the same in every slot).
        auto where = [&](uint32_t b) { return places[3 * b]; };
        const uint32_t *s = plan + at;
        if (second) {
            const uint32_t *a = plan + firstAt;
            const uint32_t aKind = a[VMAF_GPU_PLAN_S_KIND];
            constants.insert(constants.end(), { a[VMAF_GPU_PLAN_S_FILTER_WIDTH],
                                                aKind == VMAF_GPU_PLAN_RESIZE_FLOAT_V || aKind == VMAF_GPU_PLAN_RESIZE_INT16_V,
                                                a[VMAF_GPU_PLAN_S_READ], a[VMAF_GPU_PLAN_S_WRITE],
                                                where(a[VMAF_GPU_PLAN_S_IN]), s[VMAF_GPU_PLAN_S_FILTER_WIDTH],
                                                s[VMAF_GPU_PLAN_S_READ], s[VMAF_GPU_PLAN_S_WRITE],
                                                where(s[VMAF_GPU_PLAN_S_OUT]) });
        } else if (kind == VMAF_GPU_PLAN_COLOUR) {
            const uint32_t list = s[VMAF_GPU_PLAN_S_TABLE], ops = s[VMAF_GPU_PLAN_S_FILTER_WIDTH];
            constants.push_back(ops);
            for (uint32_t k = 0; k < 8; ++k)
                constants.push_back(k < ops ? plan[list + 2 * k] : 0);
            for (uint32_t p = 0; p < 3; ++p)
                constants.push_back(s[VMAF_GPU_PLAN_S_READ + 4 * p]);
            for (uint32_t p = 0; p < 3; ++p)
                constants.push_back(s[VMAF_GPU_PLAN_S_WRITE + 4 * p]);
            for (uint32_t p = 0; p < 3; ++p)
                constants.push_back(where(s[VMAF_GPU_PLAN_S_IN + p]));
            for (uint32_t p = 0; p < 3; ++p)
                constants.push_back(where(s[VMAF_GPU_PLAN_S_OUT + p]));
            for (uint32_t p = 0; p < 3; ++p)
                constants.push_back(up.down[p] ? plan[up.down[p] + VMAF_GPU_PLAN_S_FILTER_WIDTH] : 0);
            for (uint32_t p = 0; p < 3; ++p)
                constants.push_back(up.down[p] ? plan[up.down[p] + VMAF_GPU_PLAN_S_READ] : 0);
            uint32_t across = 0;  // ACROSS_FW and ACROSS_READ, 9 bits a plane
            for (uint32_t p = 0; p < 3; ++p)
                if (acrossAt[p])
                    across |= (plan[acrossAt[p] + VMAF_GPU_PLAN_S_FILTER_WIDTH] | plan[acrossAt[p] + VMAF_GPU_PLAN_S_READ] << 7) << (9 * p);
            constants.push_back(across);
            if (fused) {  // the pairs' shape, convert.slang's CD_SHAPE (the first such plane's: the others' match it)
                const uint32_t q = cd.planes & 1u ? 0 : cd.planes & 2u ? 1 : 2;
                const uint32_t *pa = plan + cd.first[q], *pb = plan + cd.second[q];
                constants.push_back(pa[VMAF_GPU_PLAN_S_FILTER_WIDTH]
                                    | (uint32_t)(pa[VMAF_GPU_PLAN_S_KIND] == VMAF_GPU_PLAN_RESIZE_FLOAT_V) << 7
                                    | pa[VMAF_GPU_PLAN_S_READ] << 8 | pa[VMAF_GPU_PLAN_S_WRITE] << 10
                                    | pb[VMAF_GPU_PLAN_S_FILTER_WIDTH] << 12 | pb[VMAF_GPU_PLAN_S_READ] << 19
                                    | pb[VMAF_GPU_PLAN_S_WRITE] << 21 | where(pb[VMAF_GPU_PLAN_S_OUT]) << 23
                                    | cd.planes << 26);  // (where: 3 bits)
            }
        } else if (kind == VMAF_GPU_PLAN_CONVERT) {
            constants.insert(constants.end(), { s[VMAF_GPU_PLAN_S_READ], s[VMAF_GPU_PLAN_S_WRITE],
                                                where(s[VMAF_GPU_PLAN_S_IN]), where(s[VMAF_GPU_PLAN_S_OUT]) });
        } else {
            constants.insert(constants.end(), { s[VMAF_GPU_PLAN_S_FILTER_WIDTH], vertical, s[VMAF_GPU_PLAN_S_READ],
                                                s[VMAF_GPU_PLAN_S_WRITE], where(s[VMAF_GPU_PLAN_S_IN]),
                                                where(s[VMAF_GPU_PLAN_S_OUT]) });
        }
        // A thread makes two samples of a row (convert.slang's 16 x 8 groups;
        // a pair's, of a 32 x 32 tile; with the colour step's pairs, of a
        // CD_TW x CD_TH tile of their output).
        const uint32_t sized = fused ? cd.second[cd.planes & 1u ? 0 : cd.planes & 2u ? 1 : 2] : at;
        const uint32_t outW = plan[sized + VMAF_GPU_PLAN_S_OUT_W], outH = plan[sized + VMAF_GPU_PLAN_S_OUT_H];
        Buffer *chroma = speed.on ? &speed.slotParts[0].speedChroma : &convertChroma;
        if (int error = builder.add(c.passes, shader, { &c.tables, &convertSource, &c.scratch, luma, chroma },
                                    constants.data(), (uint32_t)constants.size() * 4,
                                    fused ? groups((int)outW, (int)kColourTileW)
                                    : second ? groups((int)outW, (int)kTile) : groups((int)(outW + 1) / 2, 16),
                                    fused ? groups((int)outH, (int)kColourTileH)
                                    : second ? groups((int)outH, (int)kTile) : groups((int)outH, 8)))
            return error;
        // SpEED's chroma is the slot's own: a set a slot for a step that
        // writes it (the colour step's pass, its pairs' outputs too).
        bool writesChroma = false;
        auto chroma_out = [&](uint32_t b) {
            if (b >= buffers)
                return false;
            const uint32_t *out = plan + plan[VMAF_GPU_PLAN_H_BUFFERS] + b * VMAF_GPU_PLAN_BUFFER_WORDS;
            return out[VMAF_GPU_PLAN_B_KIND] == VMAF_GPU_PLAN_TARGET && out[VMAF_GPU_PLAN_B_PLANE] != 0;
        };
        for (uint32_t p = 0; p < plan[at + VMAF_GPU_PLAN_S_PLANES]; ++p) {
            writesChroma = writesChroma || chroma_out(plan[at + VMAF_GPU_PLAN_S_OUT + p]);
            if (fused && (cd.planes >> p & 1u))
                writesChroma = writesChroma || chroma_out(plan[cd.second[p] + VMAF_GPU_PLAN_S_OUT]);
        }
        if (speed.on && writesChroma) {
            if (int error = builder.per_slot(c.passes, slots, [&](Slot &slot) {
                    Buffer &chroma = speed.slotParts[(size_t)(&slot - slots.data())].speedChroma;
                    return std::vector<Bound>{ &c.tables, &convertSource, &c.scratch, luma, &chroma };
                }))
                return error;
        }
    }
    return 0;
}

int Conversion::enable(const BuildEnv &env, const uint32_t *const plans[2], const size_t words[2],
                       SpeedFeature &speed)
{
    VulkanDevice &gpu = env.gpu;
    std::vector<Slot> &slots = env.slots;
    const int w = env.w, h = env.h;
    for (int side = 0; side < 2; ++side) {
        if (int error = load_plan(side, plans[side], words[side], w, h))
            return error;
    }
    // Both sides' source planes in each slot's part of convertSource, rows
    // packed, each plane starting on a word.
    convertSourceBytes = 0;
    for (ConvertSide &c : convertSides) {
        for (int p = 0; p < 3; ++p) {
            c.planeOffset[p] = convertSourceBytes;
            convertSourceBytes += (c.planeW[p] * c.planeH[p] * 2 + 3) & ~3u;
        }
    }
    if (env.shared) {
        // A decoder writes the source planes into the slots' shared buffers
        // (vv_convert_source), which it imported when the context was made:
        // they must hold them, and stay as they are. commit copies them into
        // convertSource on the GPU (4K, both sides: 37 MB, tens of
        // microseconds), which stays in the GPU's memory.
        for (int side = 0; side < 2; ++side) {
            if (shared_source_offset(side, env.split) + convert_side_bytes(side) > slots[0].staging.size)
                return fail(-3, "the conversion's source pictures do not fit the shared buffers");
        }
        if (int error = gpu.create_buffer(convertSource, (VkDeviceSize)slots.size() * convertSourceBytes, Memory::device))
            return error;
    } else {
        if (int error = gpu.create_buffer(convertSource, (VkDeviceSize)slots.size() * convertSourceBytes, Memory::upload))
            return error;
        // The staging buffers the conversion leaves unused (VMAF v1 copies
        // them into picRef and picDis, which the conversion writes instead):
        // 4K, two 16-bit planes, 31.6 MB a slot.
        for (Slot &slot : slots) {
            if (int error = gpu.remake_buffer(slot.staging, 4, Memory::upload))
                return error;
        }
    }
    if (!speed.on) {  // the chroma's target, which only SpEED reads
        const VkDeviceSize chromaPlane = (VkDeviceSize)chroma_stride_bytes(w) * (uint32_t)(h / 2);
        if (int error = gpu.create_buffer(convertChroma, 4 * chromaPlane, Memory::device))
            return error;
    }
    for (int side = 0; side < 2; ++side) {
        if (int error = add_side(env, side, speed))
            return error;
    }
    if (int error = env.compile())
        return error;
    on = true;
    return 0;
}

void Conversion::write_source(uint8_t *base, int side, const uint16_t *const planes[3],
                              const ptrdiff_t strides[3]) const
{
    const ConvertSide &c = convertSides[side];
    for (int p = 0; p < 3; ++p) {
        const size_t rowBytes = (size_t)c.planeW[p] * 2;
        for (uint32_t y = 0; y < c.planeH[p]; ++y)
            memcpy(base + c.planeOffset[p] + y * rowBytes, (const uint8_t *)planes[p] + y * strides[p], rowBytes);
    }
}

} // namespace vv
