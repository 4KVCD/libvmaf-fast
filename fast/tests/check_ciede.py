"""Checks CIEDE2000 on the GPU (vv_v1_ciede, shaders/ciede.slang) against libvmaf's ciede.c.

The same 4:2:0 frame pairs go to both: synthetic ones (8, 10 and 12 bits, odd and even sizes; noise, a near-lossless
gradient, grey, black against white, identical pictures) and, with --clips, the first frames of real video pairs,
decoded by FFmpeg into a pipe. The GPU's float arithmetic is expected within 1e-4 of ciede.c's score on every frame
(3e-6 on real video). Needs a GPU with Vulkan, fast/dist's vmaf_vulkan.dll and a libvmaf.dll (--libvmaf).

    python fast/tests/check_ciede.py [--device N] [--libvmaf DLL] [--clips REF TEST BITS FRAMES ...]
"""
from __future__ import annotations

import argparse
import ctypes
import math
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "python"))
from check_ms_ssim import cpu_scores, decoded_frames, video_size  # noqa: E402
from vmaf_fast import DIST, vulkan  # noqa: E402

TOLERANCE = 1e-4
# Odd in both, in one, in neither; 33: the odd last column or row starts a workgroup of its own (16 chroma samples)
SIZES = ((33, 33, 8), (64, 33, 10), (37, 32, 12), (64, 48, 10), (320, 180, 10), (641, 361, 10), (1919, 1079, 8))
_V1_OPTIONS = (3.0, 1080, 0, 0.03125, 1.0, 0.0, 10000.0, 0, 0)  # vv_create_v1's nine (unused: no motion, no ADM)
_ONLY_EXTRAS = (1 << 16) | (1 << 18)  # vv_create's flag bits: no motion, no ADM


def _bind(lib: ctypes.CDLL) -> None:
    lib.vv_create_v1_ex.restype = ctypes.c_int
    lib.vv_create_v1_ex.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                    ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.c_int]
    lib.vv_v1_ciede.restype = ctypes.c_int
    lib.vv_v1_ciede.argtypes = [ctypes.c_void_p]
    lib.vv_v1_ciede_scores.restype = ctypes.c_int
    lib.vv_v1_ciede_scores.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_double), ctypes.c_uint]
    lib.vv_submit_v1.restype = ctypes.c_int
    lib.vv_submit_v1.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_ssize_t),
                                 ctypes.c_int]


class GpuCiede:
    """A context that calculates CIEDE2000 alone; frames are (Y, U, V) arrays of uint8 or uint16."""

    def __init__(self, lib: ctypes.CDLL, device: int, width: int, height: int, bits: int) -> None:
        self.lib, self.frames = lib, 0
        self.context = ctypes.c_void_p()
        options = (ctypes.c_double * 9)(*_V1_OPTIONS)
        vulkan._check(lib, lib.vv_create_v1_ex(ctypes.byref(self.context), device, width, height, bits,
                                               _ONLY_EXTRAS, options, 9), "vv_create_v1_ex")
        try:
            vulkan._check(lib, lib.vv_v1_ciede(self.context), "vv_v1_ciede")
        except Exception:
            lib.vv_destroy(self.context)
            raise

    def add(self, reference, distorted, score: bool = True) -> None:
        planes = [np.ascontiguousarray(p) for p in (*reference, *distorted)]
        pointers = (ctypes.c_void_p * 6)(*(p.ctypes.data for p in planes))
        strides = (ctypes.c_ssize_t * 6)(*(p.strides[0] for p in planes))
        vulkan._check(self.lib, self.lib.vv_submit_v1(self.context, pointers, strides, int(score)), "vv_submit_v1")
        self.frames += 1

    def scores(self) -> np.ndarray:
        vulkan._check(self.lib, self.lib.vv_flush(self.context), "vv_flush")
        out = np.zeros(self.frames)
        count = self.lib.vv_v1_ciede_scores(self.context, out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                                            self.frames)
        vulkan._check(self.lib, min(count, 0), "vv_v1_ciede_scores")
        return out

    def close(self) -> None:
        self.lib.vv_destroy(self.context)


# ------------------------------------------------- the frames

def synthetic_pairs(width: int, height: int, bits: int, rng: np.random.Generator):
    """(name, reference, distorted) 4:2:0 pairs."""
    top = (1 << bits) - 1
    dtype = np.uint8 if bits == 8 else np.uint16
    cw, ch = (width + 1) // 2, (height + 1) // 2

    def frame(y, u, v):
        return tuple(np.clip(p, 0, top).astype(dtype) for p in (y, u, v))

    def noise(scale):
        return rng.integers(-scale, scale + 1, (height, width)), rng.integers(-scale, scale + 1, (ch, cw)), \
            rng.integers(-scale, scale + 1, (ch, cw))

    shift = 1 << (bits - 8)
    base = frame(rng.integers(0, top + 1, (height, width)), rng.integers(0, top + 1, (ch, cw)),
                 rng.integers(0, top + 1, (ch, cw)))
    n = noise(4 * shift)
    yield "noise", base, frame(base[0] + n[0], base[1] + n[1], base[2] + n[2])
    # Near lossless (mean dE00 about 0.07): a small mean magnifies any bias of the GPU's arithmetic in the score.
    smooth = frame(np.add.outer(np.arange(height), np.arange(width)) * shift // 2 + 64 * shift,
                   np.full((ch, cw), 120 * shift), np.full((ch, cw), 136 * shift))
    flips = (rng.random((height, width)) < 0.1).astype(np.int64)
    yield "near lossless", smooth, frame(smooth[0] + flips * shift, smooth[1], smooth[2])
    grey = frame(np.full((height, width), 128 * shift), np.full((ch, cw), 128 * shift), np.full((ch, cw), 128 * shift))
    yield "grey", grey, frame(grey[0] + 3 * shift, grey[1], grey[2])
    black = frame(np.zeros((height, width)), np.zeros((ch, cw)), np.zeros((ch, cw)))
    white = frame(np.full((height, width), top), np.full((ch, cw), top), np.full((ch, cw), top))
    yield "black/white", black, white
    yield "identical", base, base


def compare(lib, args, label: str, names, pairs, width: int, height: int, bits: int) -> float:
    """Prints each frame's scores; returns the largest difference (inf where one failed to match)."""
    gpu = GpuCiede(lib, args.device, width, height, bits)
    try:
        for ref, dis in pairs:
            gpu.add(ref, dis)
        got = gpu.scores()
    finally:
        gpu.close()
    expected = cpu_scores(args.libvmaf, pairs, width, height, bits, "ciede", (), ("ciede2000",))[:, 0]
    worst = 0.0
    for name, g, e in zip(names, got, expected):
        diff = 0.0 if g == e else abs(g - e) if math.isfinite(g - e) else math.inf
        worst = max(worst, diff)
        print(f"{label} {name:13s} GPU {g:.9f}  CPU {e:.9f}  diff {diff:.2e}{'' if diff <= TOLERANCE else '  FAILED'}")
    return worst


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--libvmaf", type=pathlib.Path, default=DIST / "libvmaf" / "libvmaf.dll")
    parser.add_argument("--clips", nargs="*", default=[], metavar="ARG",
                        help="groups of four: reference, distorted, bit depth, frames")
    args = parser.parse_args()
    lib = vulkan._load()
    _bind(lib)
    rng = np.random.default_rng(1)
    worst = 0.0
    for width, height, bits in SIZES:
        pairs = list(synthetic_pairs(width, height, bits, rng))
        worst = max(worst, compare(lib, args, f"{width}x{height} {bits}-bit", [p[0] for p in pairs],
                                   [(p[1], p[2]) for p in pairs], width, height, bits))
    for i in range(0, len(args.clips), 4):
        ref_path, dis_path, bits_text, count_text = args.clips[i:i + 4]
        bits, count = int(bits_text), int(count_text)
        width, height = video_size(ref_path)
        pairs = list(zip(decoded_frames(ref_path, width, height, bits, count),
                         decoded_frames(dis_path, width, height, bits, count)))
        if len(pairs) != count:
            raise RuntimeError(f"{dis_path}: {len(pairs)} of {count} frames")
        worst = max(worst, compare(lib, args, pathlib.Path(dis_path).name, [f"frame {n}" for n in range(len(pairs))],
                                   pairs, width, height, bits))
    print(f"largest difference {worst:.3e} ({'ok' if worst <= TOLERANCE else 'FAILED'}, tolerance {TOLERANCE:g})")
    return 0 if worst <= TOLERANCE else 1


if __name__ == "__main__":
    sys.exit(main())
