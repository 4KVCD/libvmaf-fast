"""Checks VMAF on planes (vv_v1_vmaf) against VMAF contexts (vv_create) of each plane's size.

A VMAF v1 context with VMAF on Y, Cb and Cr scores 4:2:0 frame sequences from vv_submit_v1; a VMAF context of each
plane's size (the luma's, libvmaf's 4:2:0 chroma's w / 2 x h / 2) scores the same plane as its luma, from vv_submit.
Each frame's features (vv_v1_vmaf_features, vv_features: motion, motion2, VIF's scales and ADM2 at both gain
limits) are expected to be the same doubles. Sizes even and odd, 8, 10 and 12 bits, every frame scored and some
not (their motion only: the reference's chroma every frame); the VMAF v1 context alone (flag bits 16 and 18), with
its own motion and ADM, on Cb and Cr alone without the luma (flag bit 4 too), and with CIEDE2000 and MS-SSIM YUV
beside, whose scores are expected to be what a context without VMAF on planes gives. Needs a GPU with Vulkan and
vmaf_vulkan.dll (--dll, else fast/dist's).

    python fast/tests/check_vmaf_planes.py [--device N] [--dll PATH]
"""
from __future__ import annotations

import argparse
import ctypes
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "python"))
from vmaf_fast import vulkan  # noqa: E402

_V1_OPTIONS = (3.0, 1080, 0, 0.03125, 1.0, 0.0, 10000.0, 0, 0)  # vv_create_v1's nine
_ONLY_EXTRAS = (1 << 16) | (1 << 18)  # vv_create's flag bits: no VMAF v1 motion, no ADM
_CHROMA_ONLY = _ONLY_EXTRAS | (1 << 4)  # ... and no room for the luma, which is then not given
_FEATURES = 12  # vv_features' doubles a frame
_double_p = ctypes.POINTER(ctypes.c_double)


def _bind(lib: ctypes.CDLL) -> None:
    def bind(name, argtypes):
        getattr(lib, name).restype = ctypes.c_int
        getattr(lib, name).argtypes = argtypes

    handle = ctypes.c_void_p
    bind("vv_create_v1_ex", [ctypes.POINTER(handle), ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                             ctypes.c_int, _double_p, ctypes.c_int])
    bind("vv_v1_vmaf", [handle, ctypes.c_uint])
    bind("vv_v1_vmaf_features", [handle, ctypes.c_int, ctypes.c_uint, _double_p])
    bind("vv_v1_ciede", [handle])
    bind("vv_v1_ciede_scores", [handle, _double_p, ctypes.c_uint])
    bind("vv_v1_ms_ssim", [handle, ctypes.c_int])
    bind("vv_v1_ms_ssim_scores", [handle, _double_p, ctypes.c_uint, ctypes.c_int])
    bind("vv_submit_v1", [handle, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_ssize_t), ctypes.c_int])
    bind("vv_features", [handle, ctypes.c_uint, _double_p])
    bind("vv_flush", [handle])
    bind("vv_shared_chroma", [handle, ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint32),
                              ctypes.POINTER(ctypes.c_uint32)])
    bind("vv_shared_next", [handle, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_uint32),
                            ctypes.POINTER(ctypes.c_uint32)])
    bind("vv_test_fill_slot", [handle, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p])
    bind("vv_test_fill_chroma", [handle, ctypes.c_int, ctypes.c_void_p])
    bind("vv_commit", [handle, ctypes.c_int])


def plane_features(lib, context, planes, frames):
    """{plane: [frame][feature]} of a flushed context's VMAF on `planes`."""
    features = {}
    for plane in range(3):
        if planes & (1 << plane):
            out = np.zeros((frames, _FEATURES))
            for i in range(frames):
                vulkan._check(lib, lib.vv_v1_vmaf_features(context, plane, i, out[i].ctypes.data_as(_double_p)),
                              "vv_v1_vmaf_features")
            features[plane] = out
    return features


def v1_scores(lib, device, frames, scored, width, height, bits, flags, planes, extras):
    """A VMAF v1 context's: VMAF on `planes` (a bit each; 0: none), and with `extras` CIEDE2000's and MS-SSIM YUV's.
    Returns ({plane: [frame][feature]}, [frame][ciede, ms-ssim y, cb, cr])."""
    context = ctypes.c_void_p()
    options = (ctypes.c_double * 9)(*_V1_OPTIONS)
    vulkan._check(lib, lib.vv_create_v1_ex(ctypes.byref(context), device, width, height, bits, flags, options, 9),
                  "vv_create_v1_ex")
    try:
        if planes:
            vulkan._check(lib, lib.vv_v1_vmaf(context, planes), "vv_v1_vmaf")
        ms_ssim = extras and min(width, height) // 2 >= 176  # (MS-SSIM's least at five scales)
        if extras:
            vulkan._check(lib, lib.vv_v1_ciede(context), "vv_v1_ciede")
        if ms_ssim:
            vulkan._check(lib, lib.vv_v1_ms_ssim(context, 3), "vv_v1_ms_ssim")
        for (ref, dis), score in zip(frames, scored):
            arrays = [np.ascontiguousarray(p) for p in (*ref, *dis)]
            pointers = (ctypes.c_void_p * 6)(*(a.ctypes.data for a in arrays))
            if planes == 6 and not extras and flags & _ONLY_EXTRAS == _ONLY_EXTRAS:  # (nobody reads the luma)
                pointers[0] = pointers[3] = None
            strides = (ctypes.c_ssize_t * 6)(*(a.strides[0] for a in arrays))
            vulkan._check(lib, lib.vv_submit_v1(context, pointers, strides, int(score)), "vv_submit_v1")
        vulkan._check(lib, lib.vv_flush(context), "vv_flush")
        features = plane_features(lib, context, planes, len(frames))
        others = np.zeros((4, len(frames)))
        if extras:
            vulkan._check(lib, lib.vv_v1_ciede_scores(context, others[0].ctypes.data_as(_double_p), len(frames)),
                          "vv_v1_ciede_scores")
            for plane in range(3 if ms_ssim else 0):
                vulkan._check(lib, lib.vv_v1_ms_ssim_scores(context, others[1 + plane].ctypes.data_as(_double_p),
                                                            len(frames), plane), "vv_v1_ms_ssim_scores")
        return features, others.T
    finally:
        lib.vv_destroy(context)


def shared_scores(lib, device, frames, scored, width, height, bits, flags, planes):
    """As v1_scores', of a context whose frames are in GPU memory a decoder shares (flag bit 19): the lumas and the
    chroma written into the slots as a decoder would (vv_test_fill_slot, vv_test_fill_chroma); the planes are read
    where they are."""
    sample = 1 if bits == 8 else 2
    context = ctypes.c_void_p()
    options = (ctypes.c_double * 9)(*_V1_OPTIONS)
    vulkan._check(lib, lib.vv_create_v1_ex(ctypes.byref(context), device, width, height, bits,
                                           flags | vulkan.SHARED_FLAG, options, 9), "vv_create_v1_ex")
    try:
        vulkan._check(lib, lib.vv_v1_vmaf(context, planes), "vv_v1_vmaf")
        offset, spacing, cstride = ctypes.c_uint64(), ctypes.c_uint32(), ctypes.c_uint32()
        chroma_read = planes & 6
        if chroma_read:
            vulkan._check(lib, lib.vv_shared_chroma(context, ctypes.byref(offset), ctypes.byref(spacing),
                                                    ctypes.byref(cstride)), "vv_shared_chroma")
        for (ref, dis), score in zip(frames, scored):
            slot, stride, dis_offset = ctypes.c_int(), ctypes.c_uint32(), ctypes.c_uint32()
            vulkan._check(lib, lib.vv_shared_next(context, ctypes.byref(slot), ctypes.byref(stride),
                                                  ctypes.byref(dis_offset)), "vv_shared_next")
            lumas = []
            for y in (ref[0], dis[0]):
                rows = np.zeros((height, stride.value), np.uint8)
                rows[:, :width * sample] = np.ascontiguousarray(y).view(np.uint8)
                lumas.append(rows)
            if flags != _CHROMA_ONLY:
                vulkan._check(lib, lib.vv_test_fill_slot(context, slot, lumas[0].ctypes.data, lumas[1].ctypes.data),
                              "vv_test_fill_slot")
            if chroma_read:
                chroma = np.zeros(4 * spacing.value, np.uint8)
                for i, plane in enumerate((ref[1], ref[2], dis[1], dis[2])):
                    part = np.ascontiguousarray(plane[:height // 2, :width // 2]).view(np.uint8)
                    view = chroma[i * spacing.value:i * spacing.value + part.shape[0] * cstride.value]
                    view.reshape(part.shape[0], cstride.value)[:, :part.shape[1]] = part
                vulkan._check(lib, lib.vv_test_fill_chroma(context, slot, chroma.ctypes.data), "vv_test_fill_chroma")
            vulkan._check(lib, lib.vv_commit(context, int(score)), "vv_commit")
        vulkan._check(lib, lib.vv_flush(context), "vv_flush")
        return plane_features(lib, context, planes, len(frames))
    finally:
        lib.vv_destroy(context)


def vmaf_scores(lib, device, planes, scored, bits):
    """A VMAF context's features of `planes` ((reference, distorted) arrays) as its luma: [frame][feature]."""
    height, width = planes[0][0].shape
    context = ctypes.c_void_p()
    vulkan._check(lib, lib.vv_create(ctypes.byref(context), device, width, height, bits, 0), "vv_create")
    try:
        for (ref, dis), score in zip(planes, scored):
            ref, dis = np.ascontiguousarray(ref), np.ascontiguousarray(dis)
            vulkan._check(lib, lib.vv_submit(context, ref.ctypes.data, ref.strides[0], dis.ctypes.data,
                                             dis.strides[0], int(score)), "vv_submit")
        vulkan._check(lib, lib.vv_flush(context), "vv_flush")
        out = np.zeros((len(planes), _FEATURES))
        for i in range(len(planes)):
            vulkan._check(lib, lib.vv_features(context, i, out[i].ctypes.data_as(_double_p)), "vv_features")
        return out
    finally:
        lib.vv_destroy(context)


def sequence(width, height, bits, count, rng):
    """(reference, distorted) 4:2:0 pairs of a moving, noisy picture: chroma (w + 1) / 2 x (h + 1) / 2."""
    top = (1 << bits) - 1
    dtype = np.uint8 if bits == 8 else np.uint16
    shift = 1 << (bits - 8)
    sizes = ((height, width), ((height + 1) // 2, (width + 1) // 2), ((height + 1) // 2, (width + 1) // 2))
    bases = [rng.integers(16 * shift, 236 * shift, (h * 2 + 8, w * 2 + 8)) for h, w in sizes]
    pairs = []
    for frame in range(count):
        ref, dis = [], []
        for (h, w), base in zip(sizes, bases):
            y0, x0 = frame, 2 * frame  # it moves
            picture = base[y0:y0 + h, x0:x0 + w] + np.add.outer(np.arange(h), np.arange(w)) * shift // 4
            ref.append(np.clip(picture, 0, top).astype(dtype))
            noise = rng.integers(-6 * shift, 6 * shift + 1, (h, w)) * (frame % 3)
            dis.append(np.clip(picture + noise, 0, top).astype(dtype))
        pairs.append((tuple(ref), tuple(dis)))
    return pairs


def same(a, b):
    return np.array_equal(a, b) or np.array_equal(np.nan_to_num(a, nan=-1.0), np.nan_to_num(b, nan=-1.0))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--dll", type=pathlib.Path)
    args = parser.parse_args()
    if args.dll:
        vulkan.LIBRARY_PATH = args.dll
    lib = vulkan._load()
    _bind(lib)
    rng = np.random.default_rng(7)
    failures = 0
    cases = 0
    # (355: an odd chroma width, 177; 353, 351, 1281 and 721: an odd luma size, whose last chroma column or row
    # libvmaf's pictures do not hold)
    for width, height, bits in ((352, 288, 8), (353, 351, 10), (355, 289, 8), (130, 96, 12), (1920, 1080, 10),
                                (1281, 721, 8)):
        frames = sequence(width, height, bits, 8, rng)
        for scored in ([True] * 8, [True, False, True, True, False, False, True, True]):
            expected = {}
            for plane in range(3):
                pw, ph = (width, height) if plane == 0 else (width // 2, height // 2)
                expected[plane] = vmaf_scores(lib, args.device,
                                              [(r[plane][:ph, :pw], d[plane][:ph, :pw]) for r, d in frames],
                                              scored, bits)
            alone = v1_scores(lib, args.device, frames, scored, width, height, bits, _ONLY_EXTRAS, 0, True)[1]
            for flags, mask, extras in ((_ONLY_EXTRAS, 7, False), (0, 7, False), (_ONLY_EXTRAS, 6, True),
                                        (0, 7, True), (_ONLY_EXTRAS, 1, False), (_ONLY_EXTRAS, 6, False),
                                        (_CHROMA_ONLY, 6, False)):
                got, others = v1_scores(lib, args.device, frames, scored, width, height, bits, flags, mask, extras)
                label = (f"{width}x{height} {bits}-bit scored {''.join('1' if s else '0' for s in scored)} "
                         f"flags {flags:#x} planes {mask}{' +CIEDE +MS-SSIM' if extras else ''}")
                bad = [plane for plane in got if not same(got[plane], expected[plane])]
                if extras and not same(others, alone):
                    bad.append("ciede/ms-ssim")
                cases += 1
                if bad:
                    failures += 1
                    print(f"{label}: DIFFERENT {bad}")
                    for plane in bad:
                        if isinstance(plane, int):
                            print("  got     ", got[plane][:3].tolist())
                            print("  expected", expected[plane][:3].tolist())
                else:
                    print(f"{label}: identical (adm2 Cb frame 0 {got.get(1, got.get(0))[0][4]:.6f})")
            # From GPU memory a decoder shares: read in place (even sizes; odd ones' chroma stays the caller's)
            for flags, mask in ((_ONLY_EXTRAS, 7), (0, 7), (_ONLY_EXTRAS, 1),
                                (_CHROMA_ONLY, 6)) if width % 2 == 0 and height % 2 == 0 else ():
                got = shared_scores(lib, args.device, frames, scored, width, height, bits, flags, mask)
                label = (f"{width}x{height} {bits}-bit scored {''.join('1' if s else '0' for s in scored)} "
                         f"flags {flags:#x} planes {mask} shared")
                bad = [plane for plane in got if not same(got[plane], expected[plane])]
                cases += 1
                if bad:
                    failures += 1
                    print(f"{label}: DIFFERENT {bad}")
                else:
                    print(f"{label}: identical")
    print(f"{cases} cases, {failures} failing")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
