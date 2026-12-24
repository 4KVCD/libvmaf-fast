// Derived from libvmaf (https://github.com/Netflix/vmaf), whose CUDA feature
// extractors are Copyright 2016-2023 Netflix, Inc. and Copyright 2021 NVIDIA
// Corporation, licensed under the BSD+Patent License
// (https://opensource.org/licenses/BSDplusPatent); see
// LICENSE at the root of this repository.
//
// The YUV context's metrics: a VMAF v1 context (vv_create_v1) scores any set of them, each frame pair in one
// submission. A metric is its feature's class (cambi_feature.h, speed_feature.h, ciede_ms_ssim.h, vmaf_planes.h),
// its start and scores (vv_context's enable_* and *_scores) and a line of kMetrics below: started by name on its
// planes (vv_v1_start, or its own export: vv_v1_cambi ...), its scores read by name (vv_scores).
#include "context.h"

#include <iterator>

namespace {

struct Metric {
    const char *name;   // vv_v1_start's and vv_scores' (as VideoMetricsLab names them)
    const char *title;  // in errors
    unsigned sets;      // the sets of planes it is started on: bit 1 << p for planes p (1 Y, 2 Cb, 4 Cr)
    int options;        // the doubles its start takes
    int values;         // the doubles a frame vv_scores gives
    bool byPlane;       // scored on each plane apart: vv_scores' plane one it was started on, else -1
    int (vv_context::*start)(unsigned planes, const double *options);
    int (vv_context::*scores)(int plane, double *out, unsigned frames);
};

constexpr unsigned on(unsigned planes) { return 1u << planes; }

constexpr Metric kMetrics[] = {
    { "cambi", "CAMBI", on(1), 9, 1, false, &vv_context::enable_cambi, &vv_context::cambi_scores },
    { "speed_chroma", "SpEED", on(6), 7, 3, false, &vv_context::enable_speed, &vv_context::speed_scores },
    { "ciede2000", "CIEDE2000", on(7), 0, 1, false, &vv_context::enable_ciede, &vv_context::ciede_scores },
    { "ms_ssim", "MS-SSIM", on(1) | on(7), 0, 1, true, &vv_context::enable_ms_ssim, &vv_context::ms_ssim_scores },
    { "vmaf", "VMAF on planes", 0xFE, 0, kFeatures, true, &vv_context::enable_vmaf, &vv_context::vmaf_scores },
    { "psnr", "PSNR", on(1) | on(7), 0, 1, true, &vv_context::enable_psnr, &vv_context::psnr_scores },
    { "ssim", "SSIM", on(1) | on(7), 0, 1, true, &vv_context::enable_ssim, &vv_context::ssim_scores },
    { "xpsnr", "XPSNR", on(1), 2, 1, false, &vv_context::enable_xpsnr, &vv_context::xpsnr_scores },
    { "psnr_hvs", "PSNR-HVS-M", on(7), 0, 4, false, &vv_context::enable_psnr_hvs, &vv_context::psnr_hvs_scores },
};
constexpr int kCount = (int)std::size(kMetrics);

constexpr bool every_metric_names_its_planes()
{
    for (const Metric &metric : kMetrics) {
        if (!(metric.sets & 0xFE) || (metric.sets & ~0xFEu))
            return false;
    }
    return true;
}
static_assert(every_metric_names_its_planes(), "each metric names the planes it reads (sets: 1 Y, 2 Cb, 4 Cr)");
static_assert(kCount <= vv_context::kMetricsMax, "vv_context::started holds a planes mask a metric");

int find(const char *name)
{
    for (int i = 0; name && i < kCount; ++i) {
        if (strcmp(kMetrics[i].name, name) == 0)
            return i;
    }
    return -1;
}

} // namespace

// The checks every start makes, then the metric's own (start_feature: one that fails once it has made buffers or
// passes ends the context).
int vv_context::start_metric(const char *name, unsigned planes, const double *options, int count)
{
    const int i = find(name);
    if (i < 0)
        return fail(-3, std::string("no such metric: ") + (name ? name : "(null)"));
    const Metric &metric = kMetrics[i];
    const std::string title = metric.title;
    return start_feature([&] {
        if (!v1)
            return fail(-3, title + " is calculated in a VMAF v1 context only");
        if (frames || started[i])
            return fail(-3, title + " is started once, before the first frame");
        if (planes > 7 || !(metric.sets & on(planes)))
            return fail(-3, title + " is not calculated on these planes");
        if (chromaOnly && (planes & 1))
            return fail(-3, title + " reads the luma, which this context leaves out (flag bit 4)");
        if (count != metric.options || (metric.options && !options))
            return fail(-3, title + " takes " + std::to_string(metric.options) + " options");
        const int error = (this->*metric.start)(planes, options);
        if (!error)
            started[i] = planes;
        return error;
    });
}

int vv_context::metric_scores(const char *name, int plane, double *out, unsigned frames)
{
    const int i = find(name);
    if (i < 0)
        return fail(-3, std::string("no such metric: ") + (name ? name : "(null)"));
    const Metric &metric = kMetrics[i];
    if (!started[i])
        return fail(-3, std::string(metric.title) + " is not calculated in this context");
    if (metric.byPlane ? plane < 0 || plane > 2 || !(started[i] & (1u << plane)) : plane != -1)
        return fail(-3, std::string(metric.title) + (metric.byPlane ? " of this plane is not calculated here"
                                                                     : " scores the planes together: plane -1"));
    return (this->*metric.scores)(plane, out, frames);
}

namespace vv {

int metric_line(int index, const char **name, unsigned *sets, int *options, int *values, int *byPlane)
{
    if (index < 0 || index >= kCount)
        return kCount;
    const Metric &metric = kMetrics[index];
    if (name) *name = metric.name;
    if (sets) *sets = metric.sets;
    if (options) *options = metric.options;
    if (values) *values = metric.values;
    if (byPlane) *byPlane = metric.byPlane;
    return kCount;
}

// VMAF on the luma alone keeps a context of its own (vv_create): its passes read the frames where the CPU or a
// decoder wrote them (direct), it runs its passes by levels, and it takes a decoder's textures; on an integrated
// GPU, Resizable BAR and a decoder's shared memory it is faster than the YUV context's VMAF on Y. Every other set,
// VMAF on Y with any other metric included, is one YUV context (vv_create_v1 with flag bits 16 and 18 where VMAF
// v1's own features are not wanted).
int context_kind(const char *const *names, const unsigned *planes, int count)
{
    if (count <= 0 || !names || !planes)
        return fail(-3, "no metrics");
    unsigned seen = 0;
    for (int i = 0; i < count; ++i) {
        const int m = find(names[i]);
        if (m < 0)
            return fail(-3, std::string("no such metric: ") + (names[i] ? names[i] : "(null)"));
        if (planes[i] > 7 || !(kMetrics[m].sets & on(planes[i])))
            return fail(-3, std::string(kMetrics[m].title) + " is not calculated on these planes");
        if (seen & (1u << m))
            return fail(-3, std::string(kMetrics[m].title) + " is named twice");
        seen |= 1u << m;
    }
    return count == 1 && strcmp(names[0], "vmaf") == 0 && planes[0] == 1 ? 0 : 1;
}

} // namespace vv
