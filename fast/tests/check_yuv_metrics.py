"""Checks the YUV context's metrics' table (yuv_metrics.cpp): vv_metric, vv_context_kind, vv_v1_start, vv_scores
and vv_counts.

A VMAF v1 context with every metric started by name (vv_v1_start) and one with each started by its own export
(vv_v1_cambi ...) score the same 4:2:0 frames; every metric's scores by name (vv_scores), in both, are expected to
be the doubles the own exports give in the second (whose scores against the previous engine's are the A/B's,
ab_vmaf_vulkan.py, and check_vmaf_planes.py's). Each pair is expected to take one GPU submission and one fence wait in the
one context (vv_counts), against one a plane in VMAF contexts of each plane (vv_create, as VideoMetricsLab scored
VMAF on Y, Cb and Cr before). The starts' and the scores' refusals are checked too. Needs a GPU with Vulkan and
vmaf_vulkan.dll (--dll, else fast/dist's).

    python fast/tests/check_yuv_metrics.py [--device N] [--dll PATH]
"""
from __future__ import annotations

import argparse
import ctypes
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "python"))
from vmaf_fast import vulkan  # noqa: E402
import check_vmaf_planes as planes_test  # noqa: E402

_V1_OPTIONS = planes_test._V1_OPTIONS
_ONLY_EXTRAS = planes_test._ONLY_EXTRAS
_CAMBI = (0.0, 0.0, 1000.0, 0.6, 65.0, 0.019, 2.0, 0.0, 0.0)  # vv_v1_cambi's nine: cambi.c's defaults, no test flags
_SPEED = (1.0, 1.0, 0.0, 0.29, 0.0, 0.0, 1000.0)  # vv_v1_speed's seven: speed.c's
_double_p = ctypes.POINTER(ctypes.c_double)
# name, planes, options: the 5 metrics with legacy per-metric exports (compared against vv_v1_start/vv_scores)
_STARTS = (("cambi", 1, _CAMBI), ("speed_chroma", 6, _SPEED), ("ciede2000", 7, ()), ("ms_ssim", 7, ()),
           ("vmaf", 7, ()))
_ALL_METRICS = tuple(n for n, _, _ in _STARTS) + ("psnr", "ssim", "xpsnr", "psnr_hvs")


def _bind(lib):
    planes_test._bind(lib)

    def bind(name, argtypes):
        getattr(lib, name).restype = ctypes.c_int
        getattr(lib, name).argtypes = argtypes

    handle = ctypes.c_void_p
    bind("vv_metric", [ctypes.c_int, ctypes.POINTER(ctypes.c_char_p), ctypes.POINTER(ctypes.c_uint),
                       ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int)])
    bind("vv_context_kind", [ctypes.POINTER(ctypes.c_char_p), ctypes.POINTER(ctypes.c_uint), ctypes.c_int])
    bind("vv_v1_start", [handle, ctypes.c_char_p, ctypes.c_uint, _double_p, ctypes.c_int])
    bind("vv_scores", [handle, ctypes.c_char_p, ctypes.c_int, _double_p, ctypes.c_uint])
    bind("vv_counts", [handle, ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64)])
    bind("vv_v1_cambi", [handle, _double_p])
    bind("vv_v1_cambi_scores", [handle, _double_p, ctypes.c_uint])
    bind("vv_v1_speed", [handle, _double_p])
    bind("vv_v1_speed_scores", [handle, _double_p, ctypes.c_uint])
    bind("vv_create", [ctypes.POINTER(handle), ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int])
    bind("vv_staging", [handle, ctypes.POINTER(handle), ctypes.POINTER(handle), ctypes.POINTER(ctypes.c_uint32)])
    bind("vv_shared_host_plane", [handle, ctypes.c_int, ctypes.POINTER(handle), ctypes.POINTER(ctypes.c_uint32)])
    bind("vv_submit", [handle, ctypes.c_void_p, ctypes.c_ssize_t, ctypes.c_void_p, ctypes.c_ssize_t, ctypes.c_int])


def metrics(lib):
    """{name: (sets, options, values, by_plane)} from vv_metric."""
    table = {}
    count = lib.vv_metric(-1, None, None, None, None, None)
    for index in range(count):
        name, sets, options, values, by_plane = (ctypes.c_char_p(), ctypes.c_uint(), ctypes.c_int(), ctypes.c_int(),
                                                 ctypes.c_int())
        lib.vv_metric(index, ctypes.byref(name), ctypes.byref(sets), ctypes.byref(options), ctypes.byref(values),
                      ctypes.byref(by_plane))
        table[name.value.decode()] = (sets.value, options.value, values.value, bool(by_plane.value))
    return table


def counts(lib, context):
    submits, waits = ctypes.c_uint64(), ctypes.c_uint64()
    lib.vv_counts(context, ctypes.byref(submits), ctypes.byref(waits))
    return submits.value, waits.value


def doubles(values):
    return (ctypes.c_double * max(1, len(values)))(*values)


def submit_all(lib, context, frames):
    for ref, dis in frames:
        arrays = [np.ascontiguousarray(p) for p in (*ref, *dis)]
        pointers = (ctypes.c_void_p * 6)(*(a.ctypes.data for a in arrays))
        strides = (ctypes.c_ssize_t * 6)(*(a.strides[0] for a in arrays))
        vulkan._check(lib, lib.vv_submit_v1(context, pointers, strides, 1), "vv_submit_v1")
    vulkan._check(lib, lib.vv_flush(context), "vv_flush")


def by_name(lib, context, table, frames):
    """{(name, plane): [frame][value]} through vv_scores."""
    out = {}
    for name, planes, _ in _STARTS:
        _, _, values, by_plane = table[name]
        for plane in [p for p in range(3) if planes & (1 << p)] if by_plane else [-1]:
            scores = np.zeros((frames, values))
            got = lib.vv_scores(context, name.encode(), plane, scores.ctypes.data_as(_double_p), frames)
            vulkan._check(lib, got, f"vv_scores {name} {plane}")
            out[(name, plane)] = scores
    return out


def by_exports(lib, context, frames):
    """The same through each metric's own exports."""
    out = {}
    one = np.zeros((frames, 1))
    vulkan._check(lib, lib.vv_v1_cambi_scores(context, one.ctypes.data_as(_double_p), frames), "cambi")
    out[("cambi", -1)] = one.copy()
    speed = np.zeros((frames, 3))
    vulkan._check(lib, lib.vv_v1_speed_scores(context, speed.ctypes.data_as(_double_p), frames), "speed")
    out[("speed_chroma", -1)] = speed
    vulkan._check(lib, lib.vv_v1_ciede_scores(context, one.ctypes.data_as(_double_p), frames), "ciede")
    out[("ciede2000", -1)] = one.copy()
    for plane in range(3):
        vulkan._check(lib, lib.vv_v1_ms_ssim_scores(context, one.ctypes.data_as(_double_p), frames, plane), "ms")
        out[("ms_ssim", plane)] = one.copy()
    for plane, features in planes_test.plane_features(lib, context, 7, frames).items():
        out[("vmaf", plane)] = features
    return out


def yuv_context(lib, device, width, height, bits, named):
    """A VMAF v1 context (no VMAF v1 motion, no ADM) with every metric of _STARTS: by name, or by its own export."""
    context = ctypes.c_void_p()
    vulkan._check(lib, lib.vv_create_v1_ex(ctypes.byref(context), device, width, height, bits, _ONLY_EXTRAS,
                                           doubles(_V1_OPTIONS), 9), "vv_create_v1_ex")
    for name, planes, options in _STARTS:
        if named:
            code = lib.vv_v1_start(context, name.encode(), planes, doubles(options), len(options))
        else:
            code = {"cambi": lambda: lib.vv_v1_cambi(context, doubles(options)),
                    "speed_chroma": lambda: lib.vv_v1_speed(context, doubles(options)),
                    "ciede2000": lambda: lib.vv_v1_ciede(context),
                    "ms_ssim": lambda: lib.vv_v1_ms_ssim(context, 3),
                    "vmaf": lambda: lib.vv_v1_vmaf(context, planes)}[name]()
        vulkan._check(lib, code, f"start {name}")
    return context


def refusals(lib, device):
    """(what, code, expected code, error text) of calls the table refuses."""
    out = []

    def record(what, code, expected):
        out.append((what, code, expected, (lib.vv_error() or b"").decode() if code < 0 else ""))

    context = ctypes.c_void_p()
    vulkan._check(lib, lib.vv_create_v1_ex(ctypes.byref(context), device, 704, 576, 8, _ONLY_EXTRAS,
                                           doubles(_V1_OPTIONS), 9), "vv_create_v1_ex")
    try:
        none = doubles(())
        record("unknown name", lib.vv_v1_start(context, b"no_such_metric", 1, none, 0), -3)
        record("CIEDE2000 on Y alone", lib.vv_v1_start(context, b"ciede2000", 1, none, 0), -3)
        record("MS-SSIM on Cb and Cr", lib.vv_v1_start(context, b"ms_ssim", 6, none, 0), -3)
        record("MS-SSIM planes 2 (own export)", lib.vv_v1_ms_ssim(context, 2), -3)
        record("VMAF on no plane", lib.vv_v1_start(context, b"vmaf", 0, none, 0), -3)
        record("VMAF on plane bit 8", lib.vv_v1_start(context, b"vmaf", 9, none, 0), -3)
        record("CAMBI with 8 options", lib.vv_v1_start(context, b"cambi", 1, doubles(_CAMBI[:8]), 8), -3)
        record("scores before the start", lib.vv_scores(context, b"vmaf", 0, none, 0), -3)
        record("VMAF on Y", lib.vv_v1_start(context, b"vmaf", 1, none, 0), 0)
        record("VMAF started twice", lib.vv_v1_start(context, b"vmaf", 2, none, 0), -3)
        record("VMAF twice, own export", lib.vv_v1_vmaf(context, 2), -3)
        record("scores of an unstarted plane", lib.vv_scores(context, b"vmaf", 1, none, 0), -3)
        record("scores of plane -1 by plane", lib.vv_scores(context, b"vmaf", -1, none, 0), -3)
        record("CIEDE2000", lib.vv_v1_start(context, b"ciede2000", 7, none, 0), 0)
        record("CIEDE2000's scores of plane 0", lib.vv_scores(context, b"ciede2000", 0, none, 0), -3)
        record("SpEED on Cb alone", lib.vv_v1_start(context, b"speed_chroma", 2, doubles(_SPEED), 7), -3)
        record("CAMBI with no options", lib.vv_v1_start(context, b"cambi", 1, None, 9), -3)
        record("CAMBI with no options (own export)", lib.vv_v1_cambi(context, None), -3)
        record("CAMBI with ten options", lib.vv_v1_start(context, b"cambi", 1, doubles(_CAMBI + (0.0,)), 10), -3)
    finally:
        lib.vv_destroy(context)
    vulkan._check(lib, lib.vv_create_v1_ex(ctypes.byref(context), device, 704, 576, 8, _ONLY_EXTRAS,
                                           doubles(_V1_OPTIONS), 9), "vv_create_v1_ex")
    try:
        record("MS-SSIM on Y by name", lib.vv_v1_start(context, b"ms_ssim", 1, doubles(()), 0), 0)
        record("MS-SSIM's scores of Cb", lib.vv_scores(context, b"ms_ssim", 1, doubles(()), 0), -3)
        submit_all(lib, context, planes_test.sequence(704, 576, 8, 1, np.random.default_rng(3)))
        record("CIEDE2000 after the first frame", lib.vv_v1_start(context, b"ciede2000", 7, doubles(()), 0), -3)
        record("CIEDE2000 after the first frame (own export)", lib.vv_v1_ciede(context), -3)
    finally:
        lib.vv_destroy(context)
    # A plane nobody reads may be null: the reference's luma beside CAMBI, not beside CIEDE2000
    ref, dis = planes_test.sequence(704, 576, 8, 1, np.random.default_rng(3))[0]
    arrays = [np.ascontiguousarray(p) for p in (*ref, *dis)]
    strides = (ctypes.c_ssize_t * 6)(*(a.strides[0] for a in arrays))
    no_reference = (ctypes.c_void_p * 6)(None, *(a.ctypes.data for a in arrays[1:]))
    for name, planes, options, expected in ((b"cambi", 1, _CAMBI, 0), (b"ciede2000", 7, (), -3)):
        vulkan._check(lib, lib.vv_create_v1_ex(ctypes.byref(context), device, 704, 576, 8, _ONLY_EXTRAS,
                                               doubles(_V1_OPTIONS), 9), "vv_create_v1_ex")
        try:
            vulkan._check(lib, lib.vv_v1_start(context, name, planes, doubles(options), len(options)), "vv_v1_start")
            record(f"{name.decode()} without the reference's luma", lib.vv_submit_v1(context, no_reference, strides, 1),
                   expected)
        finally:
            lib.vv_destroy(context)
    chroma_only = planes_test._CHROMA_ONLY
    for what, flags in (("motion", chroma_only & ~(1 << 16)), ("ADM", chroma_only & ~(1 << 18)),
                        ("the conversion", chroma_only | vulkan.SHARED_FLAG | 2),
                        ("a decoder's textures", chroma_only | vulkan.SHARED_FLAG | 4)):
        record(f"the chroma alone with {what}", lib.vv_create_v1_ex(ctypes.byref(context), device, 704, 576, 8, flags,
                                                                    doubles(_V1_OPTIONS), 9), -3)
    record("the chroma alone in a VMAF context", lib.vv_create(ctypes.byref(context), device, 704, 576, 8,
                                                               chroma_only), -3)
    vulkan._check(lib, lib.vv_create_v1_ex(ctypes.byref(context), device, 704, 576, 8, chroma_only,
                                           doubles(_V1_OPTIONS), 9), "vv_create_v1_ex")
    try:
        record("CIEDE2000 without the luma", lib.vv_v1_start(context, b"ciede2000", 7, doubles(()), 0), -3)
        record("VMAF on Y, Cb and Cr without the luma", lib.vv_v1_vmaf(context, 7), -3)
        record("VMAF on Cb and Cr", lib.vv_v1_start(context, b"vmaf", 6, doubles(()), 0), 0)
        record("vv_submit without the luma", lib.vv_submit(context, None, 0, None, 0, 1), -3)
        plane, stride = ctypes.c_void_p(), ctypes.c_uint32()
        record("vv_staging without the luma", lib.vv_staging(context, ctypes.byref(plane), ctypes.byref(plane),
                                                             ctypes.byref(stride)), -3)
    finally:
        lib.vv_destroy(context)
    vulkan._check(lib, lib.vv_create_v1_ex(ctypes.byref(context), device, 704, 576, 8,
                                           chroma_only | vulkan.SHARED_FLAG, doubles(_V1_OPTIONS), 9),
                  "vv_create_v1_ex")
    try:
        vulkan._check(lib, lib.vv_v1_vmaf(context, 6), "vv_v1_vmaf")
        slot, offset = ctypes.c_int(), ctypes.c_uint32()
        vulkan._check(lib, lib.vv_shared_next(context, ctypes.byref(slot), ctypes.byref(stride),
                                              ctypes.byref(offset)), "vv_shared_next")
        record("a shared slot's luma without the luma", lib.vv_test_fill_slot(context, slot, None, None), -3)
        record("a luma from the host without the luma", lib.vv_shared_host_plane(
            context, 0, ctypes.byref(plane), ctypes.byref(stride)), -3)
    finally:
        lib.vv_destroy(context)
    vulkan._check(lib, lib.vv_create(ctypes.byref(context), device, 704, 576, 8, 0), "vv_create")
    try:
        record("a VMAF context", lib.vv_v1_start(context, b"ciede2000", 7, doubles(()), 0), -3)
    finally:
        lib.vv_destroy(context)
    return out


def kinds(lib):
    """(set, vv_context_kind, expected)."""
    out = []
    for names, masks, expected in (((b"vmaf",), (1,), 0), ((b"vmaf",), (7,), 1), ((b"vmaf",), (6,), 1),
                                   ((b"vmaf", b"ciede2000"), (1, 7), 1), ((b"ms_ssim",), (1,), 1),
                                   ((b"cambi",), (1,), 1), ((b"psnr",), (1,), 1), ((b"no_such_metric",), (1,), -3),
                                   ((b"ciede2000",), (1,), -3), ((b"vmaf", b"vmaf"), (1, 2), -3),
                                   ((b"cambi",), (6,), -3), ((), (), -3)):
        got = lib.vv_context_kind((ctypes.c_char_p * max(1, len(names)))(*names),
                                  (ctypes.c_uint * max(1, len(masks)))(*masks), len(names))
        out.append((" + ".join(f"{n.decode()} {m}" for n, m in zip(names, masks)), got, expected))
    return out


def three_contexts(lib, device, frames, width, height, bits):
    """VMAF on Y, Cb and Cr in a VMAF context each: the submissions and fence waits their frames took."""
    total = [0, 0]
    for plane in range(3):
        pw, ph = (width, height) if plane == 0 else (width // 2, height // 2)
        context = ctypes.c_void_p()
        vulkan._check(lib, lib.vv_create(ctypes.byref(context), device, pw, ph, bits, 0), "vv_create")
        try:
            before = counts(lib, context)
            for ref, dis in frames:
                r, d = np.ascontiguousarray(ref[plane][:ph, :pw]), np.ascontiguousarray(dis[plane][:ph, :pw])
                vulkan._check(lib, lib.vv_submit(context, r.ctypes.data, r.strides[0], d.ctypes.data, d.strides[0],
                                                 1), "vv_submit")
            vulkan._check(lib, lib.vv_flush(context), "vv_flush")
            after = counts(lib, context)
            total = [t + a - b for t, a, b in zip(total, after, before)]
        finally:
            lib.vv_destroy(context)
    return total


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--dll", type=pathlib.Path)
    args = parser.parse_args()
    if args.dll:
        vulkan.LIBRARY_PATH = args.dll
    lib = vulkan._load()
    _bind(lib)
    failures = cases = 0

    def check(label, ok, detail=""):
        nonlocal failures, cases
        cases += 1
        failures += not ok
        print(f"{label}: {'ok' if ok else 'FAILED'}{(' ' + detail) if detail else ''}")

    table = metrics(lib)
    check("vv_metric", sorted(table) == sorted(_ALL_METRICS), str(table))
    for what, got, expected in kinds(lib):
        check(f"vv_context_kind {what}", got == expected, f"{got}, expected {expected}")
    for what, got, expected, error in refusals(lib, args.device):
        check(f"refused: {what}" if expected else what, got == expected, f"{got} {error}".rstrip())
    rng = np.random.default_rng(11)
    for width, height, bits in ((704, 576, 8), (1920, 1080, 10)):
        frames = planes_test.sequence(width, height, bits, 6, rng)
        results = {}
        for named in (True, False):
            context = yuv_context(lib, args.device, width, height, bits, named)
            try:
                before = counts(lib, context)
                submit_all(lib, context, frames)
                after = counts(lib, context)
                results[named] = (by_name(lib, context, table, len(frames)),
                                  by_exports(lib, context, len(frames)))
            finally:
                lib.vv_destroy(context)
            submits, waits = after[0] - before[0], after[1] - before[1]
            check(f"{width}x{height} {bits}-bit {'by name' if named else 'own exports'}: one submission and one "
                  f"fence wait a pair", submits == len(frames) and waits == len(frames),
                  f"{submits} submissions, {waits} waits, {len(frames)} pairs")
        # The own exports of the context started by them (their scores against the previous engine's: the A/B and
        # check_vmaf_planes.py), against the scores by name of each context
        reference = results[False][1]
        for named in (True, False):
            bad = [key for key in reference if not planes_test.same(results[named][0][key], reference[key])]
            check(f"{width}x{height} {bits}-bit started {'by name' if named else 'by own exports'}, read by "
                  f"vv_scores: the own exports' doubles", not bad, str(bad) if bad else "")
        three = three_contexts(lib, args.device, frames, width, height, bits)
        print(f"  (VMAF on Y, Cb and Cr in three VMAF contexts, as before: {three[0]} submissions, {three[1]} "
              f"waits for {len(frames)} pairs)")
    print(f"{cases} cases, {failures} failing")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
