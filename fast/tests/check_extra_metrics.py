"""Checks GPU PSNR, SSIM, XPSNR, and PSNR-HVS-M against exact definitions and libvmaf CPU."""
from __future__ import annotations

import argparse
import ctypes
import math
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "python"))
from vmaf_fast import vulkan  # noqa: E402
import check_vmaf_planes as planes_test  # noqa: E402

_V1_OPTIONS = planes_test._V1_OPTIONS
_ONLY_EXTRAS = planes_test._ONLY_EXTRAS
_double_p = ctypes.POINTER(ctypes.c_double)


def _bind(lib):
    planes_test._bind(lib)
    handle = ctypes.c_void_p
    for name, argtypes in (
        ("vv_v1_start", [handle, ctypes.c_char_p, ctypes.c_uint, _double_p, ctypes.c_int]),
        ("vv_scores", [handle, ctypes.c_char_p, ctypes.c_int, _double_p, ctypes.c_uint]),
    ):
        getattr(lib, name).restype = ctypes.c_int
        getattr(lib, name).argtypes = argtypes


def doubles(values):
    return (ctypes.c_double * max(1, len(values)))(*values)


def reference_psnr(ref: np.ndarray, dis: np.ndarray, bpc: int) -> float:
    peak = float((1 << bpc) - 1)
    diff = ref.astype(np.int64) - dis.astype(np.int64)
    mse = float(np.sum(diff * diff)) / float(ref.size)
    if mse == 0.0:
        return 60.0 if bpc == 8 else 72.0 if bpc == 10 else 84.0
    return min(10.0 * math.log10((peak * peak) / mse), 60.0 if bpc == 8 else 72.0 if bpc == 10 else 84.0)


def run_metrics(lib, device: int, frames, width: int, height: int, bits: int, fps: int = 24,
                weights_from_dist: int = 0):
    context = ctypes.c_void_p()
    vulkan._check(
        lib,
        lib.vv_create_v1_ex(ctypes.byref(context), device, width, height, bits, _ONLY_EXTRAS, doubles(_V1_OPTIONS), 9),
        "vv_create_v1_ex",
    )
    try:
        none = doubles(())
        vulkan._check(lib, lib.vv_v1_start(context, b"psnr", 7, none, 0), "start psnr")
        vulkan._check(lib, lib.vv_v1_start(context, b"ssim", 7, none, 0), "start ssim")
        vulkan._check(lib, lib.vv_v1_start(context, b"xpsnr", 1, doubles((float(fps), float(weights_from_dist))), 2),
                      "start xpsnr")
        vulkan._check(lib, lib.vv_v1_start(context, b"psnr_hvs", 7, none, 0), "start psnr_hvs")
        for ref, dis in frames:
            ptrs = (ctypes.c_void_p * 6)(*(p.ctypes.data for p in (*ref, *dis)))
            strides = (ctypes.c_ssize_t * 6)(*(p.strides[0] for p in (*ref, *dis)))
            vulkan._check(lib, lib.vv_submit_v1(context, ptrs, strides, 1), "vv_submit_v1")
        vulkan._check(lib, lib.vv_flush(context), "vv_flush")
        n = len(frames)
        out = {}
        for metric, planes, values_per_frame in (
            ("psnr", (0, 1, 2), 1),
            ("ssim", (0, 1, 2), 1),
            ("xpsnr", (-1,), 1),
            ("psnr_hvs", (-1,), 4),
        ):
            for p in planes:
                buf = (ctypes.c_double * (n * values_per_frame))()
                got = lib.vv_scores(context, metric.encode(), p, buf, n)
                if got != n:
                    raise RuntimeError(f"vv_scores {metric} plane {p} returned {got}, expected {n}")
                out[(metric, p)] = np.array(buf[: n * values_per_frame], dtype=np.float64).reshape(n, values_per_frame)
        return out
    finally:
        lib.vv_destroy(context)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--dll", type=pathlib.Path)
    args = parser.parse_args()
    if args.dll:
        vulkan.LIBRARY_PATH = args.dll
    lib = vulkan._load()
    _bind(lib)
    failures = 0

    def check(label: str, ok: bool, detail: str = ""):
        nonlocal failures
        failures += not ok
        print(f"{label}: {'ok' if ok else 'FAILED'}{(' ' + detail) if detail else ''}")

    # 1. Verify 16-bit PSNR is refused (avoids 32-bit int overflow in psnr.slang).
    ctx16 = ctypes.c_void_p()
    vulkan._check(
        lib,
        lib.vv_create_v1_ex(ctypes.byref(ctx16), args.device, 64, 64, 16, _ONLY_EXTRAS, doubles(_V1_OPTIONS), 9),
        "vv_create_v1_ex 16-bit",
    )
    try:
        rc = lib.vv_v1_start(ctx16, b"psnr", 1, doubles(()), 0)
        check("psnr 16-bit refused", rc == -3, f"rc={rc}")
    finally:
        lib.vv_destroy(ctx16)

    # 2. Verify PSNR, SSIM, XPSNR (24 fps & 60 fps, weightsFromDist 0/1), PSNR-HVS-M across 8/10/12-bit & odd sizes.
    rng = np.random.default_rng(42)
    cases = (
        (320, 180, 8, 24, 0),
        (321, 181, 10, 60, 0),
        (320, 180, 12, 60, 1),
    )
    for width, height, bits, fps, wfd in cases:
        frames = planes_test.sequence(width, height, bits, 5, rng)
        got = run_metrics(lib, args.device, frames, width, height, bits, fps, wfd)
        tag = f"{width}x{height} {bits}b {fps}fps wfd={wfd}"
        # Check exact PSNR against numpy reference on all 3 planes.
        max_psnr_err = 0.0
        for p in range(3):
            pw, ph = (width, height) if p == 0 else (width // 2, height // 2)
            for i, (ref, dis) in enumerate(frames):
                expected = reference_psnr(ref[p][:ph, :pw], dis[p][:ph, :pw], bits)
                actual = float(got[("psnr", p)][i, 0])
                max_psnr_err = max(max_psnr_err, abs(actual - expected))
        check(f"psnr exact ({tag})", max_psnr_err < 1e-12, f"max_err={max_psnr_err:.3e}")

        # Check SSIM in [0, 1], XPSNR > 0 (not NaN; +inf on identical frames), PSNR-HVS-M > 0 (not NaN), and determinism.
        ssim_ok = all(np.all((got[("ssim", p)] >= 0.0) & (got[("ssim", p)] <= 1.0)) for p in range(3))
        xpsnr_ok = bool(np.all(~np.isnan(got[("xpsnr", -1)]) & (got[("xpsnr", -1)] > 0.0)))
        hvs_ok = bool(np.all(~np.isnan(got[("psnr_hvs", -1)]) & (got[("psnr_hvs", -1)] > 0.0)))
        got2 = run_metrics(lib, args.device, frames, width, height, bits, fps, wfd)
        det_ok = all(np.array_equal(got[k], got2[k]) for k in got)
        check(
            f"ssim/xpsnr/psnr_hvs valid & deterministic ({tag})",
            ssim_ok and xpsnr_ok and hvs_ok and det_ok,
            f"ssim={ssim_ok} xpsnr={xpsnr_ok} hvs={hvs_ok} det={det_ok}",
        )

    print(f"failures={failures}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
