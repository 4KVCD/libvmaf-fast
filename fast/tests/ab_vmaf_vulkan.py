"""A/B check of two builds of vmaf_vulkan.dll: every route and knob of the engine run on the same frames by each,
and everything they give compared bit for bit -- each frame's raw sums (vv_sums), the features (vv_features,
vv_features_v1), the CAMBI, SpEED, CIEDE2000 and MS-SSIM scores, VMAF's features of planes, the converted pictures
(vv_test_convert), a few of the engine's buffers, the profile's shader names and counts, and the return code and
error text of every call. For
changes that must not change any output (refactors, speed-ups): any difference is a bug.

Each build runs in processes of its own (VMAF_FAST_DIST's layout: <dist>/vmaf_vulkan/vmaf_vulkan.dll, and
<dist>/libvmaf/libvmaf.dll for the conversion's plans), one for each set of VV_* environment knobs (the DLL reads
them when a context is made, from the environment its C runtime copied when it was loaded). Needs a GPU with Vulkan;
takes about five minutes (RTX 5090). Run it on a discrete and an integrated GPU: each picks routes of its own (the
frames in its memory, Resizable BAR, subgroup sizes). The conversion's cases are skipped, and said to be, where
neither build's libvmaf makes plans (-ENOTSUP: the Mac's, for one; x86-64 builds with zimg's sources make them),
and a case that calls a function an older base does not have; the last line counts them.

    python fast/tests/ab_vmaf_vulkan.py --base DIST --new DIST [--device NAME] [--only REGEX] [--list] [--base-older]

--base-older: the base is an engine before CIEDE2000's fix at odd sizes; what differs for that (meant) is said to be
expected and counted apart, not as a failure. Apple's GPUs have VIF and CAMBI shaders of their own (vif_fused_*w,
cambi_front_lanes_*, cambi_cvalues_lanes_*): the cases that list the shaders fail where an Apple GPU ran the others' or
another GPU ran Apple's, as the scores are the same.
"""
import argparse
import ctypes
import errno
import os
import pathlib
import re
import subprocess
import sys
import tempfile
import zlib

import numpy as np

V1_OPTIONS = [3.0, 1080.0, 0.0, 0.03125, 1.0, 0.0, 10000.0, 0.0, 0.0]  # vv_create_v1's nine, libvmaf's defaults
CAMBI_OPTIONS = [0.0, 0.0, 1000.0, 0.6, 65.0, 0.019, 2.0, 0.0]          # vv_v1_cambi's first eight, cambi.c's
SPEED_OPTIONS = [1.0, 1.0, 0.0, 0.29, 0.0, 0.0, 1000.0]                 # vv_v1_speed's seven, speed.c's
SHARED = 1 << 19
CONVERT = 1 << 1               # VMAF v1's pictures are converted (case() sets it)
ALONE = (1 << 16) | (1 << 18)  # no VMAF v1 motion, no ADM
CPU_SCORES = 1 << 5            # VMAF v0.6.1's motion and ADM as libvmaf's CPU code
NO_LUMA = 1 << 4               # with ALONE: no room for the luma (a build that does not know the bit has it)


def case(name, w=641, h=361, bits=8, frames=7, flags=0, env=None, v1=False, route="submit", step=1, options=None,
         cambi=None, speed=False, ciede=False, ms_ssim=0, vmaf=0, convert=False, profile=False, read_buffers=False,
         evidence=False, expect_fail=False, banded=False, on_off=False, k_edges=False, lanes=0, speedup=0,
         source=(960, 540, 10)):
    """One case: a context, how its frames go in (route) and what it calculates. `route`: submit (vv_submit, or
    vv_submit_v1 where chroma is needed), staging (vv_staging + vv_commit), shared (flag bit 19: vv_shared_next +
    vv_test_fill_slot), host_plane (shared, the distorted luma by vv_shared_host_plane), host_planes (shared,
    both lumas by it: without vv_test_fill_slot, which waits for the GPU, the frames overlap), split (flag bits 19
    and 3: the reference by vv_test_fill_slot, the distorted into its own buffer by vv_shared_host_plane). With
    `convert`, shared: vv_test_fill_slot gives every slot its own pictures before the first frame and the frames take
    them in turn, so that they overlap (fill_sources). `step`:
    every step-th frame scored. `cambi`: vv_v1_cambi's test flags. `vmaf`: vv_v1_vmaf's planes. `evidence`: a small
    profiled context too, whose shader names show which passes the knobs chose. `banded`: the distorted picture banded
    all over (frames()), or "right" its right part only. `on_off`: the CAMBI scores the same with every scale pooled on the CPU (cambi flag 1)
    toggled. `k_edges`: CAMBI's first frame with k (scale 0's) at the nonzero c-values' count less one, the
    count, and one more, as the threshold slot finds it (cambi_edges); scale 0 pooled from its lanes (FLAG_LANES) at
    the count and one more, not one less. `lanes`: the scales (bits) every frame must pool from their lanes. `speedup`:
    CAMBI's high_res_speedup, 1080 as the app sets it (w x h at least 1920x1080: scale 0 at half size). Every
    CAMBI case also checks the last frame's lane slots against its c-values (read_lanes)."""
    spec = dict(locals())  # (the arguments)
    spec["env"] = env or {}
    if convert:
        spec["flags"] |= CONVERT
    return spec


CASES = [
    # VMAF v0.6.1 and NEG
    case("v0_320x192_8", w=320, h=192, read_buffers=True),
    case("v0_641x361_10", bits=10),
    case("v0_1080p_8", w=1920, h=1080, frames=5),
    # (VIF's tiles, 160 or 480 pixels wide: a picture narrower than one, and a last tile of 1 or 2 pixels)
    case("v0_33x35_8", w=33, h=35),
    case("v0_481x271_16", w=481, h=271, bits=16),
    case("v0_962x540_12", w=962, h=540, bits=12),
    case("v0_4k_10", w=3840, h=2160, bits=10, frames=4),
    case("v0_staging_10", bits=10, route="staging"),
    case("v0_step2", step=2),
    case("v0_step5", step=5, frames=11),
    *[case(f"v0_skip_{bit}", flags=1 << bit) for bit in (16, 17, 18)],
    case("v0_pass_limit_5", flags=5 << 20),
    case("v0_slots_5", flags=5 << 8, frames=9),
    case("v0_shared_10", bits=10, route="shared", flags=SHARED),
    case("v0_shared_host_plane", route="host_plane", flags=SHARED),
    case("v0_split", route="split", flags=SHARED | 8),
    case("v0_cpu_scores_12", bits=12, flags=CPU_SCORES),
    case("v0_cpu_scores_12_split_step2", bits=12, step=2, route="split", flags=SHARED | 8 | CPU_SCORES),
    case("v0_cpu_scores_12_copied", bits=12, flags=CPU_SCORES, env={"VV_DIRECT_FRAMES": "0"}),
    case("v0_profile", profile=True),
    case("v0_gpu_time", env={"VV_GPU_TIME": "?"}),
    case("v0_gpu_time_pairs", env={"VV_GPU_TIME": "?", "VV_GPU_TIME_PASSES": "0"}),  # (its report: a line a context)
    # VMAF v1
    case("v1_8", v1=True),
    case("v1_10_staging", v1=True, bits=10, route="staging"),
    case("v1_1080p_10", v1=True, w=1920, h=1080, bits=10, frames=5),
    case("v1_step3", v1=True, step=3, frames=9),
    case("v1_five_frame_moving", v1=True, options=V1_OPTIONS[:7] + [1.0, 1.0]),
    case("v1_csf3", v1=True, options=[5.0, 2160.0, 3.0] + V1_OPTIONS[3:]),
    case("v1_skip_scale0", v1=True, bits=10, options=V1_OPTIONS + [1.0]),
    case("v1_shared_10", v1=True, bits=10, route="shared", flags=SHARED),
    case("v1_shared_five", v1=True, route="shared", flags=SHARED, options=V1_OPTIONS[:7] + [1.0, 0.0]),
    case("v1_cambi", v1=True, bits=10, cambi=0),
    case("v1_cambi_pool_on_cpu", v1=True, cambi=1, on_off=True),
    case("v1_cambi_brute_force", v1=True, cambi=2),
    case("v1_cambi_alone_4k", v1=True, w=3840, h=2160, bits=10, frames=4, flags=(1 << 16) | (1 << 18), cambi=0,
         on_off=True),
    case("v1_cambi_pool_on_cpu_4k_banded", v1=True, w=3840, h=2160, bits=10, frames=3, flags=(1 << 16) | (1 << 18),
         cambi=1, banded=True),
    # CAMBI's lanes: an odd count of c-values, the last nonzero, fewer than k nonzero but adding up to 2^53 units or
    # more (pooled from the lanes, not on the CPU); k at the nonzero count's edges
    case("v1_cambi_lanes_odd_4k", v1=True, w=3839, h=2169, bits=10, frames=3, flags=(1 << 16) | (1 << 18), cambi=0,
         banded="right", on_off=True, lanes=0b11111),
    # CAMBI as the app asks for it: windows of 31 (odd sizes) and 41 pixels
    case("v1_cambi_speedup_1608", v1=True, w=3840, h=1608, bits=10, frames=3, flags=(1 << 16) | (1 << 18), cambi=0,
         speedup=1080, banded=True, on_off=True),
    case("v1_cambi_speedup_odd", v1=True, w=3839, h=1607, frames=3, flags=(1 << 16) | (1 << 18), cambi=0,
         speedup=1080, banded=True),
    case("v1_cambi_speedup_wide", v1=True, w=5158, h=2160, bits=10, frames=3, flags=(1 << 16) | (1 << 18), cambi=0,
         speedup=1080, banded="right"),
    # windows of 43 and 55 pixels: half a window (21, 27) not a multiple of 4, in CVALUES_SLIDE's two larger variants
    case("v1_cambi_pad_21", v1=True, w=2560, h=1440, bits=10, frames=3, flags=(1 << 16) | (1 << 18), cambi=0,
         banded=True),
    case("v1_cambi_pad_27_odd", v1=True, w=3201, h=1799, frames=3, flags=(1 << 16) | (1 << 18), cambi=0,
         banded="right"),
    # windows of 17 and 33 pixels: the most that CVALUES_SLIDE's two smaller variants take
    case("v1_cambi_pad_8", v1=True, w=1920, h=1080, bits=10, frames=3, flags=ALONE, cambi=0, speedup=1080),
    case("v1_cambi_pad_16", v1=True, w=1920, h=1080, frames=3, flags=ALONE, cambi=0, banded=True),
    case("v1_cambi_k_edges", v1=True, bits=10, cambi=0, frames=1, banded="right", k_edges=True),
    case("v1_speed_8", v1=True, speed=True),
    case("v1_speed_10", v1=True, bits=10, speed=True, cambi=0),
    case("v1_speed_shared", v1=True, bits=10, route="shared", flags=SHARED, speed=True),
    case("v1_ciede", v1=True, ciede=True),
    case("v1_ciede_even", v1=True, w=640, h=360, bits=10, ciede=True),
    case("v1_ciede_odd_chroma", v1=True, w=642, h=362, ciede=True),
    case("v1_ciede_alone", v1=True, bits=10, flags=(1 << 16) | (1 << 18), ciede=True),
    case("v1_ciede_alone_step2", v1=True, w=320, h=192, flags=(1 << 16) | (1 << 18), ciede=True, step=2),
    case("v1_ms_ssim_1", v1=True, ms_ssim=1),
    case("v1_ms_ssim_3", v1=True, bits=10, ms_ssim=3, ciede=True),
    case("v1_ms_ssim_alone", v1=True, flags=(1 << 16) | (1 << 18), ms_ssim=1),
    case("v1_ms_ssim_shared", v1=True, route="shared", flags=SHARED, ms_ssim=1),
    case("v1_all", v1=True, bits=10, cambi=0, speed=True, ciede=True, ms_ssim=3),
    # Metrics beside which nobody reads the reference's luma, or either
    case("v1_vmaf_uv", v1=True, flags=ALONE, vmaf=6, step=3),
    case("v1_vmaf_uv_speed", v1=True, bits=10, flags=ALONE, vmaf=6, speed=True),
    case("v1_vmaf_uv_cambi", v1=True, bits=10, flags=ALONE, vmaf=6, cambi=0),
    case("v1_vmaf_uv_shared", v1=True, w=640, h=360, bits=10, route="shared", flags=SHARED | ALONE, vmaf=6, step=2),
    case("v1_chroma_only", v1=True, bits=10, flags=ALONE | NO_LUMA, vmaf=6, speed=True, step=2),
    case("v1_chroma_only_shared", v1=True, w=640, h=360, route="shared", flags=SHARED | ALONE | NO_LUMA,
         vmaf=6, speed=True, step=3),
    case("v1_chroma_only_split", v1=True, w=640, h=360, route="shared", flags=SHARED | ALONE | NO_LUMA | 8, speed=True),
    case("v1_cambi_ciede_alone", v1=True, w=640, h=360, bits=10, flags=ALONE, cambi=0, ciede=True),
    case("v1_alone_shared", v1=True, w=640, h=360, bits=10, route="shared", flags=SHARED | ALONE, cambi=0, ms_ssim=1,
         vmaf=7, frames=9),
    case("v1_alone_host_planes", v1=True, w=640, h=360, bits=10, route="host_planes", flags=SHARED | ALONE, cambi=0,
         ms_ssim=1, vmaf=1, frames=12),
    case("v1_profile", v1=True, cambi=0, speed=True, ms_ssim=1, profile=True),
    case("v1_profile_cambi_10", v1=True, bits=10, flags=ALONE, cambi=0, profile=True),
    case("v1_gpu_time", v1=True, cambi=0, env={"VV_GPU_TIME": "?"}),
    case("v1_gpu_time_pairs", v1=True, cambi=0, env={"VV_GPU_TIME": "?", "VV_GPU_TIME_PASSES": "0"}),
    # The HDR models' conversion (from 960x540 10-bit PQ to 640x360 16-bit)
    case("v1_convert", v1=True, w=640, h=360, bits=16, convert=True, options=V1_OPTIONS + [1.0]),
    case("v1_convert_speed_cambi", v1=True, w=640, h=360, bits=16, convert=True, speed=True, cambi=0),
    # ... from the same size, from a smaller one, at 12 bits, and with odd chroma sizes (`source`: w, h, bits)
    case("v1_convert_same", v1=True, w=640, h=360, bits=16, convert=True, source=(640, 360, 10)),
    case("v1_convert_up", v1=True, w=640, h=360, bits=16, convert=True, speed=True, source=(320, 180, 10)),
    case("v1_convert_12", v1=True, w=640, h=360, bits=16, convert=True, source=(960, 540, 12)),
    case("v1_convert_odd", v1=True, w=642, h=362, bits=16, convert=True, speed=True, source=(482, 270, 10)),
    case("v1_convert_odd_up", v1=True, w=642, h=362, bits=16, convert=True, source=(322, 182, 12)),
    # (luma up, chroma down from 4:4:4 by 1.33: both resizes made two as one pass, convert.slang's STEP 5)
    case("v1_convert_both", v1=True, w=960, h=540, bits=16, convert=True, source=(640, 360, 10)),
    case("v1_convert_both_odd", v1=True, w=966, h=542, bits=16, convert=True, speed=True, source=(642, 362, 10)),
    # ... and from a decoder's shared buffers: one for both pictures, or one each
    case("v1_convert_shared", v1=True, w=640, h=360, bits=16, convert=True, route="shared", flags=SHARED,
         speed=True, cambi=0, source=(640, 360, 10), frames=12),
    case("v1_convert_split", v1=True, w=640, h=360, bits=16, convert=True, route="shared", flags=SHARED | 8,
         source=(482, 270, 10), frames=12),
    # Failures: their codes and texts
    case("fail_size", w=16, h=16, frames=0, expect_fail=True),
    case("fail_bits", bits=7, frames=0, expect_fail=True),
    case("fail_cpu_scores_v1", v1=True, flags=CPU_SCORES, frames=0, expect_fail=True),
    case("fail_cambi_v0", cambi=0, frames=0, expect_fail=True),
    case("fail_destroy_in_flight", frames=3, expect_fail=True),
    # (a sample above the bit depth's in the second frame: CAMBI has no score for it)
    case("fail_cambi_sample", v1=True, bits=10, frames=3, flags=ALONE, cambi=0, expect_fail=True),
]
# Each knob off, the cases of a knob in a process of their own (the environment the DLL was loaded with)
for knob in ("VV_VIF_FUSED", "VV_SAMPLES16", "VV_SAMPLES8", "VV_DIRECT_FRAMES", "VV_BAR_FRAMES", "VV_COMPUTE_QUEUE",
             "VV_SUBGROUP_SUM64"):
    CASES.append(case(f"knob_{knob}_0", bits=10, env={knob: "0"}, evidence=True))
    CASES.append(case(f"knob_{knob}_0_v1", v1=True, cambi=0, speed=True, env={knob: "0"},
                      ciede=knob == "VV_SUBGROUP_SUM64"))
# (VIF's two passes of VMAF on planes beside CAMBI's: both write their own slots of the sums)
CASES.append(case("knob_VV_VIF_FUSED_0_planes_cambi", v1=True, flags=ALONE, vmaf=7, cambi=0, env={"VV_VIF_FUSED": "0"}))
# (the form of CAMBI's window counts that Intel's GPUs take by themselves, at each of its windows' sizes)
for size in ((641, 361), (1920, 1080), (2560, 1440)):
    CASES.append(case(f"knob_VV_CAMBI_BYTES_1_{size[1]}", v1=True, w=size[0], h=size[1], frames=3, flags=ALONE, cambi=0,
                      env={"VV_CAMBI_BYTES": "1"}))
CASES.append(case("knob_VV_COPY_THREADS_1", bits=10, env={"VV_COPY_THREADS": "1"}))
CASES.append(case("knob_VV_COPY_THREADS_1_v1", v1=True, speed=True, ciede=True, env={"VV_COPY_THREADS": "1"}))


# ------------------------------------------------------------------ one build

class NotInBuild(Exception):
    """The case calls a function this (older) build does not have: its name."""


def not_in_build(name):
    def call(*_arguments):
        raise NotInBuild(name)
    return call


def load(dist: pathlib.Path):
    lib = ctypes.CDLL(str(dist / "vmaf_vulkan" / ("vmaf_vulkan.dylib" if sys.platform == "darwin" else "vmaf_vulkan.dll")))
    p, i, u32, u64, d = ctypes.c_void_p, ctypes.c_int, ctypes.c_uint32, ctypes.c_uint64, ctypes.c_double
    P = ctypes.POINTER
    signatures = {
        "vv_device": [i, ctypes.c_char_p, i, P(u32), P(u32), P(u32)],
        "vv_create": [P(p), i, i, i, i, i],
        "vv_create_v1_ex": [P(p), i, i, i, i, i, P(d), i],
        "vv_submit": [p, p, ctypes.c_ssize_t, p, ctypes.c_ssize_t, i],
        "vv_submit_v1": [p, P(p), P(ctypes.c_ssize_t), i],
        "vv_staging": [p, P(p), P(p), P(u32)],
        "vv_commit": [p, i],
        "vv_shared_next": [p, P(i), P(u32), P(u32)],
        "vv_test_fill_slot": [p, i, p, p],
        "vv_convert_source": [p, i, i, P(u64), P(u32), P(u32)],
        "vv_test_fill_chroma": [p, i, p],
        "vv_shared_chroma": [p, P(u64), P(u32), P(u32)],
        "vv_v1_vmaf": [p, ctypes.c_uint],
        "vv_v1_vmaf_features": [p, i, ctypes.c_uint, P(d)],
        "vv_shared_host_plane": [p, i, P(p), P(u32)],
        "vv_chroma_staging": [p, P(p), P(u32)],
        "vv_flush": [p],
        "vv_features": [p, ctypes.c_uint, P(d)],
        "vv_features_v1": [p, P(d), ctypes.c_uint],
        "vv_sums": [p, ctypes.c_uint, P(u64), i],
        "vv_v1_cambi": [p, P(d)],
        "vv_v1_cambi_scores": [p, P(d), ctypes.c_uint],
        "vv_v1_speed": [p, P(d)],
        "vv_v1_speed_scores": [p, P(d), ctypes.c_uint],
        "vv_v1_ciede": [p],
        "vv_v1_ciede_scores": [p, P(d), ctypes.c_uint],
        "vv_v1_ms_ssim": [p, i],
        "vv_v1_ms_ssim_scores": [p, P(d), ctypes.c_uint, i],
        "vv_v1_convert": [p, P(P(u32)), P(ctypes.c_size_t)],
        "vv_test_convert": [p, i, P(p), P(ctypes.c_ssize_t), P(p), P(ctypes.c_ssize_t)],
        "vv_profile": [p],
        "vv_profile_text": [p, ctypes.c_char_p, i],
        "vv_read_buffer": [p, i, p, u64],
    }
    for name, arguments in signatures.items():
        if not hasattr(lib, name):
            setattr(lib, name, not_in_build(name))
            continue
        function = getattr(lib, name)
        function.restype, function.argtypes = i, arguments
    lib.vv_destroy.restype, lib.vv_destroy.argtypes = None, [p]
    lib.vv_error.restype, lib.vv_error.argtypes = ctypes.c_char_p, []
    return lib


def device_index(lib, wanted: str) -> int:
    count = lib.vv_device(-1, None, 0, None, None, None)
    for index in range(count):
        name = ctypes.create_string_buffer(256)
        lib.vv_device(index, name, 256, None, None, None)
        if wanted.lower() in name.value.decode().lower():
            return index
    raise SystemExit(f"no Vulkan device named like {wanted!r}")


def frames(w, h, bits, count, seed, banded=False):
    """`count` deterministic pairs of 4:2:0 pictures (Y, U, V each), the reference moving a pixel a frame (motion), the
    distorted noisy and banded (VIF, ADM, CAMBI). `banded`: the distorted instead mid-grey steps of one code value
    every 16 columns, all over (nearly every CAMBI c-value nonzero: KEEP's most)."""
    rng = np.random.default_rng(seed)
    top = (1 << bits) - 1
    canvas = rng.random((h + count + 8, w + 2 * count + 8))
    canvas = (canvas[:-2, :-2] + canvas[1:-1, 1:-1] + canvas[2:, 2:] + canvas[2:, :-2]) / 4  # some smoothness
    ramp = np.linspace(0.0, 1.0, w)[None, :]
    pairs = []
    for f in range(count):
        luma = 0.6 * canvas[f:f + h, 2 * f:2 * f + w] + 0.4 * ramp
        ref = np.clip(np.rint(luma * top), 0, top)
        dis = np.clip(ref + rng.normal(0.0, 0.01 * top, ref.shape), 0, top)
        dis[:, : w // 3] = np.floor(dis[:, : w // 3] / max(1, top // 64)) * max(1, top // 64)  # bands
        if banded:
            steps = (np.arange(w)[None, :] // 16 + np.arange(h)[:, None] // 16 + f) % 32
            dis = ((top + 1) // 2 + steps).astype(np.float64)
            if banded == "right":  # flat on the left: fewer than k c-values nonzero, the last ones among them
                dis[:, : w * 5 // 8] = (top + 1) // 2
        planes = []
        for picture in (ref, dis):
            chroma = picture[::2, ::2][: (h + 1) // 2, : (w + 1) // 2]
            planes.append([picture, chroma, top - chroma])
        dtype = np.uint8 if bits <= 8 else np.uint16
        pairs.append([[np.ascontiguousarray(p.astype(dtype)) for p in side] for side in planes])
    return pairs


def padded(plane, stride):
    """A plane's rows `stride` bytes apart."""
    rows = np.zeros((plane.shape[0], stride), np.uint8)
    raw = plane.view(np.uint8).reshape(plane.shape[0], -1)
    rows[:, :raw.shape[1]] = raw
    return rows


def write_rows(address, stride, plane):
    """A plane written to memory the engine gave (rows `stride` bytes apart)."""
    raw = plane.view(np.uint8).reshape(plane.shape[0], -1)
    view = np.ctypeslib.as_array(ctypes.cast(address, ctypes.POINTER(ctypes.c_uint8)), shape=(plane.shape[0], stride))
    view[:, :raw.shape[1]] = raw


class NoPlan(Exception):
    """This libvmaf makes no conversion plans: it is built without zimg's sources, or not for x86-64."""


def conversion_plans(dist, c):
    """vv_v1_convert's two plans, from libvmaf: the case's source (960x540 10-bit unless set) PQ BT.2020 to the
    context's size at 16 bits, ICtCp."""
    libvmaf = ctypes.CDLL(str(dist / "libvmaf" / ("libvmaf.dylib" if sys.platform == "darwin" else "libvmaf.dll")))

    class Colour(ctypes.Structure):
        _fields_ = [("range", ctypes.c_int), ("primaries", ctypes.c_int), ("trc", ctypes.c_int), ("matrix", ctypes.c_int)]

    class Picture(ctypes.Structure):
        _fields_ = [("pix_fmt", ctypes.c_int), ("bpc", ctypes.c_uint), ("w", ctypes.c_uint * 3),
                    ("h", ctypes.c_uint * 3), ("stride", ctypes.c_ssize_t * 3), ("data", ctypes.c_void_p * 3),
                    ("ref", ctypes.c_void_p), ("priv", ctypes.c_void_p), ("color", Colour)]

    class Target(ctypes.Structure):
        _fields_ = [("pix_fmt", ctypes.c_int), ("bpc", ctypes.c_uint), ("w", ctypes.c_uint), ("h", ctypes.c_uint),
                    ("color", Colour), ("resample_filter", ctypes.c_int)]

    libvmaf.vmaf_picture_convert_gpu_plan.restype = ctypes.c_int
    libvmaf.vmaf_picture_convert_gpu_plan.argtypes = [ctypes.POINTER(Picture), ctypes.POINTER(Target),
                                                      ctypes.POINTER(ctypes.POINTER(ctypes.c_uint32)),
                                                      ctypes.POINTER(ctypes.c_size_t)]
    sw, sh, bits = c["source"]
    source = Picture(pix_fmt=1, bpc=bits, w=(ctypes.c_uint * 3)(sw, sw // 2, sw // 2),
                     h=(ctypes.c_uint * 3)(sh, sh // 2, sh // 2), stride=(ctypes.c_ssize_t * 3)(2 * sw, sw, sw),
                     color=Colour(1, 2, 2, 2))
    target = Target(pix_fmt=1, bpc=16, w=c["w"], h=c["h"], color=Colour(1, 2, 2, 3), resample_filter=3)
    plans, words = [], []
    for _side in range(2):
        plan, count = ctypes.POINTER(ctypes.c_uint32)(), ctypes.c_size_t()
        code = libvmaf.vmaf_picture_convert_gpu_plan(ctypes.byref(source), ctypes.byref(target), ctypes.byref(plan),
                                                     ctypes.byref(count))
        if code == -errno.ENOTSUP:
            raise NoPlan
        if code:
            raise SystemExit(f"libvmaf made no conversion plan ({code})")
        plans.append(plan)
        words.append(count.value)
    return plans, words


class Run:
    """One case in one build: what it gives, by name, for the comparison."""

    def __init__(self, lib, device, dist, c):
        self.lib, self.c, self.out = lib, c, {}
        self.calls = []  # every call's code, and the error text of those that failed
        self.context = ctypes.c_void_p()
        sample = 1 if c["bits"] <= 8 else 2
        self.stride = (c["w"] * sample + 3) & ~3
        self.plans = conversion_plans(dist, c) if c["convert"] else None
        source = c["source"] if c["convert"] else (c["w"], c["h"], c["bits"])
        self.pairs = frames(*source, c["frames"], seed=zlib.crc32(c["name"].encode()), banded=c["banded"])
        if c["name"] == "fail_cambi_sample":
            self.pairs[1][1][0][c["h"] // 2, c["w"] // 2] = 1 << c["bits"]
        self.device, self.dist = device, dist
        self.topk = CAMBI_OPTIONS[3]  # (cambi_edges)

    def call(self, what, code):
        """A call's return code, kept with the error text of a failure."""
        text = (self.lib.vv_error() or b"").decode(errors="replace") if code < 0 else ""
        self.calls.append(f"{what}: {code} {text}".rstrip())
        return code

    def run(self):
        c, lib = self.c, self.lib
        if c["v1"]:
            options = (ctypes.c_double * 10)(*(c["options"] or V1_OPTIONS))
            created = lib.vv_create_v1_ex(ctypes.byref(self.context), self.device, c["w"], c["h"], c["bits"],
                                          c["flags"], options, len(c["options"] or V1_OPTIONS))
        else:
            created = lib.vv_create(ctypes.byref(self.context), self.device, c["w"], c["h"], c["bits"], c["flags"])
        if self.call("create", created) < 0:
            if (sys.platform == "darwin" and c["flags"] & SHARED and created == -4
                    and "cannot share its memory with a decoder" in self.calls[-1]):
                self.out["unsupported_sharing"] = np.array(True)
            return
        try:
            self.enable()
            for index, pair in enumerate(self.pairs):
                if self.add(index, pair) < 0:
                    break
            if c["name"] == "fail_destroy_in_flight":
                return  # destroyed with its frames in flight, not flushed
            self.call("flush", lib.vv_flush(self.context))
            self.read()
        finally:
            lib.vv_destroy(self.context)
        if c["on_off"]:
            twin = Run(lib, self.device, self.dist, dict(c, cambi=c["cambi"] ^ 1, on_off=False, k_edges=False))
            twin.run()
            self.calls += ["on_off " + call for call in twin.calls]
            self.out["cambi_on_off_same"] = np.array(self.out["cambi"].tobytes() == twin.out["cambi"].tobytes())
        if c["k_edges"]:
            self.cambi_edges()

    def cambi_edges(self):
        """Scale 0's nonzero c-values in the first frame counted (N: the most k whose k-th largest c-value is not 0,
        a binary search on the threshold slot), then the frame with k at N - 1, N and N + 1, each pooled on the GPU
        and on the CPU: the scores, the same both ways, and the scale's slots."""
        n0 = self.c["w"] * self.c["h"]

        def frame(k, cambi):
            one = Run(self.lib, self.device, self.dist, dict(self.c, frames=1, cambi=cambi, on_off=False,
                                                             k_edges=False))
            one.topk = (k + 0.5) / n0  # (cambi.c's clip(topk * n) truncates: k)
            one.run()
            self.calls += [f"k={k} cambi={cambi} {call}" for call in one.calls]
            return one.out

        low, high = 1, n0  # threshold(low) != 0 (unless N is 0), threshold(high + 1) == 0
        if frame(1, 0)["sums"][0, SLOT_CAMBI + 1] == 0:
            self.out["edges_n"] = np.array(0)
            return
        while low < high:
            middle = (low + high + 1) // 2
            if frame(middle, 0)["sums"][0, SLOT_CAMBI + 1] != 0:
                low = middle
            else:
                high = middle - 1
        self.out["edges_n"] = np.array(low)
        self.out["info_edges_n"] = np.array(low)
        for k in (low - 1, low, low + 1):
            if not 1 <= k <= n0:
                continue
            gpu, cpu = frame(k, 0), frame(k, 1)
            self.out[f"edges_{k - low:+d}_cambi"] = gpu["cambi"]
            self.out[f"edges_{k - low:+d}_same"] = np.array(gpu["cambi"].tobytes() == cpu["cambi"].tobytes())
            self.out[f"edges_{k - low:+d}_sums"] = gpu["sums"]
            self.out[f"info_edges_{k - low:+d}_flags"] = gpu["sums"][:, SLOT_CAMBI + 3]
            if "info_cambi_lanes_same" in gpu:
                self.out[f"info_edges_{k - low:+d}_lanes_same"] = gpu["info_cambi_lanes_same"]

    def enable(self):
        c, lib, ctx = self.c, self.lib, self.context
        if c["profile"]:
            self.call("profile", lib.vv_profile(ctx))
        if c["cambi"] is not None:
            options = [float(c["speedup"])] + CAMBI_OPTIONS[1:3] + [self.topk] + CAMBI_OPTIONS[4:]
            self.call("cambi", lib.vv_v1_cambi(ctx, (ctypes.c_double * 9)(*options, float(c["cambi"]))))
        if c["speed"]:
            self.call("speed", lib.vv_v1_speed(ctx, (ctypes.c_double * 7)(*SPEED_OPTIONS)))
        if c["convert"]:
            plans, words = self.plans
            self.call("convert", lib.vv_v1_convert(ctx, (ctypes.POINTER(ctypes.c_uint32) * 2)(*plans),
                                                   (ctypes.c_size_t * 2)(*words)))
        if c["ciede"]:
            self.call("ciede", lib.vv_v1_ciede(ctx))
        if c["ms_ssim"]:
            self.call("ms_ssim", lib.vv_v1_ms_ssim(ctx, c["ms_ssim"]))
        if c["vmaf"]:
            self.call("vmaf", lib.vv_v1_vmaf(ctx, c["vmaf"]))

    def add(self, index, pair):
        c, lib, ctx = self.c, self.lib, self.context
        score = index % c["step"] == 0
        (ref_y, ref_u, ref_v), (dis_y, dis_u, dis_v) = pair
        route = c["route"]
        if route == "submit":
            if c["speed"] or c["ciede"] or c["ms_ssim"] == 3 or c["convert"] or c["vmaf"] & 6:
                planes = [ref_y, ref_u, ref_v, dis_y, dis_u, dis_v]
                pointers = (ctypes.c_void_p * 6)(*(p.ctypes.data for p in planes))
                strides = (ctypes.c_ssize_t * 6)(*(p.strides[0] for p in planes))
                return self.call(f"submit_v1 {index}", lib.vv_submit_v1(ctx, pointers, strides, int(score)))
            return self.call(f"submit {index}", lib.vv_submit(ctx, ref_y.ctypes.data, ref_y.strides[0],
                                                              dis_y.ctypes.data, dis_y.strides[0], int(score)))
        if route == "staging":
            ref, dis, stride = ctypes.c_void_p(), ctypes.c_void_p(), ctypes.c_uint32()
            if self.call(f"staging {index}", lib.vv_staging(ctx, ctypes.byref(ref), ctypes.byref(dis),
                                                            ctypes.byref(stride))) < 0:
                return -1
            write_rows(ref.value, stride.value, ref_y)
            if score:
                write_rows(dis.value, stride.value, dis_y)
            return self.call(f"commit {index}", lib.vv_commit(ctx, int(score)))
        slot, stride, offset = ctypes.c_int(), ctypes.c_uint32(), ctypes.c_uint32()
        slots = lib.vv_shared_next(ctx, ctypes.byref(slot), ctypes.byref(stride), ctypes.byref(offset))
        if self.call(f"shared_next {index}", min(slots, 0)) < 0:
            return -1
        self.out["info_shared_slots"] = np.array(slots)  # (shown, not compared: a build may need fewer)
        if c["convert"]:
            if index == 0 and self.fill_sources(slots) < 0:
                return -1
            return self.call(f"commit {index}", lib.vv_commit(ctx, int(score)))
        if route != "host_planes" and not c["flags"] & NO_LUMA:
            fill_dis = dis_y if route == "shared" else ref_y  # (split: the slot's one buffer holds the reference)
            ref_rows, dis_rows = padded(ref_y, stride.value), padded(fill_dis, stride.value)
            self.call(f"fill {index}", lib.vv_test_fill_slot(ctx, slot.value, ref_rows.ctypes.data,
                                                             dis_rows.ctypes.data))
        if c["vmaf"] & 6:
            at, spacing, pitch = ctypes.c_uint64(), ctypes.c_uint32(), ctypes.c_uint32()
            self.call(f"shared_chroma {index}", lib.vv_shared_chroma(ctx, ctypes.byref(at), ctypes.byref(spacing),
                                                                     ctypes.byref(pitch)))
            chroma = np.zeros((4, spacing.value), np.uint8)
            for part, plane in zip(chroma, (ref_u, ref_v, dis_u, dis_v)):
                rows = padded(plane, pitch.value)
                part[:rows.size] = rows.ravel()
            self.call(f"fill_chroma {index}", lib.vv_test_fill_chroma(ctx, slot.value, chroma.ctypes.data))
        for which, luma in ((0, ref_y), (1, dis_y)):
            if route == "host_planes" or (route in ("host_plane", "split") and which and score):
                plane, pitch = ctypes.c_void_p(), ctypes.c_uint32()
                if self.call(f"host_plane {index}", lib.vv_shared_host_plane(ctx, which, ctypes.byref(plane),
                                                                             ctypes.byref(pitch))) >= 0:
                    write_rows(plane.value, pitch.value, luma)
        if c["speed"] and score and not c["vmaf"] & 6:  # the chroma from host memory (staging's would be unwritten)
            chroma, pitch = (ctypes.c_void_p * 4)(), ctypes.c_uint32()
            if self.call(f"chroma_staging {index}", lib.vv_chroma_staging(ctx, chroma, ctypes.byref(pitch))) >= 0:
                cw, ch = c["w"] // 2, c["h"] // 2
                for address, plane in zip(chroma, (ref_u, ref_v, dis_u, dis_v)):
                    write_rows(address, pitch.value, np.ascontiguousarray(plane[:ch, :cw]))
        return self.call(f"commit {index}", lib.vv_commit(ctx, int(score)))

    def fill_sources(self, slots):
        """Each shared slot's source pictures (vv_convert_source's layout): slot k has pair k's. A build whose
        vv_test_fill_slot takes no source pictures gives other scores."""
        for slot, pair in zip(range(slots), self.pairs):
            sides = []
            for side, planes in enumerate(pair):
                at, w, h, rows, first = ctypes.c_uint64(), ctypes.c_uint32(), ctypes.c_uint32(), [], 0
                for number, plane in enumerate(planes):
                    if self.call(f"convert_source {slot} {side} {number}", self.lib.vv_convert_source(
                            self.context, side, number, ctypes.byref(at), ctypes.byref(w), ctypes.byref(h))) < 0:
                        return -1
                    first = first if number else at.value
                    rows += [bytes(at.value - first - sum(map(len, rows))), plane[:h.value, :w.value].tobytes()]
                # (the last plane's padding, and no less than such a build reads: a luma plane of the context's)
                sides.append(b"".join(rows).ljust(self.stride * self.c["h"], b"\0") + bytes(8))
            if self.call(f"fill {slot}", self.lib.vv_test_fill_slot(self.context, slot, *sides)) < 0:
                return -1
        return 0

    def read(self):
        c, lib, ctx, n = self.c, self.lib, self.context, len(self.pairs)
        sums = np.zeros((n, 256), np.uint64)
        slots = 0
        for frame in range(n):
            slots = lib.vv_sums(ctx, frame, sums[frame].ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)), 256)
            self.call(f"sums {frame}", min(slots, 0))  # (the count of slots, kept apart: "slots")
        self.out["sums"] = sums
        self.out["slots"] = np.array(slots)
        if c["cambi"] is not None:  # how each frame's scales were pooled (flags_follow), shown
            self.out["info_cambi_flags"] = sums[:, SLOT_CAMBI + 3:SLOT_CAMBI + 4 * CAMBI_SCALES:4]
            if slots >= SLOT_LANES + 8 * CAMBI_SCALES and (n - 1) % c["step"] == 0:  # (the c-values: the last scored)
                self.read_lanes(sums[n - 1])
        if c["v1"]:
            rows = np.zeros((n, 6))
            self.call("features_v1", lib.vv_features_v1(ctx, rows.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), n))
        else:
            rows = np.zeros((n, 12))
            for frame in range(n):
                self.call(f"features {frame}", lib.vv_features(ctx, frame, rows[frame].ctypes.data_as(
                    ctypes.POINTER(ctypes.c_double))))
        self.out["features"] = rows

        def scores(key, function, width, *extra):
            out = np.full(n * width, -1.0)
            self.call(key, function(ctx, out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), n, *extra))
            self.out[key] = out

        if c["cambi"] is not None:
            scores("cambi", lib.vv_v1_cambi_scores, 1)
        if c["speed"]:
            scores("speed", lib.vv_v1_speed_scores, 3)
        if c["ciede"]:
            scores("ciede", lib.vv_v1_ciede_scores, 1)
        for plane in range(c["ms_ssim"]):
            scores(f"ms_ssim_{plane}", lib.vv_v1_ms_ssim_scores, 1, plane)
        for plane in [plane for plane in range(3) if c["vmaf"] >> plane & 1]:
            rows = np.zeros((n, 12))
            for frame in range(n):
                self.call(f"vmaf_features {plane} {frame}", lib.vv_v1_vmaf_features(
                    ctx, plane, frame, rows[frame].ctypes.data_as(ctypes.POINTER(ctypes.c_double))))
            self.out[f"vmaf_{plane}"] = rows
        if c["convert"]:
            self.read_conversion()
        if c["read_buffers"]:
            for which in (0, 3, 7, 8, 9, 13):
                buffer = np.zeros(1 << 16, np.uint8)
                self.call(f"read_buffer {which}", lib.vv_read_buffer(ctx, which, buffer.ctypes.data, buffer.size))
                self.out[f"buffer_{which}"] = buffer
        if c["profile"]:
            self.out["profile"] = profile_names(lib, ctx)

    def read_lanes(self, row):
        """The last frame's lane slots against its c-values (vv_read_buffer 17-21) added up by position as HIST adds
        them, which spatial_pooling_sparse's order needs: in units of 2^-24, value i in lane i & 7 but the last n % 8
        in lane 0, values not a whole number of units left out. A build without those buffers leaves it out
        (check() then fails a build with the lanes)."""
        w, h = self.c["w"], self.c["h"]
        if self.c["speedup"]:  # (scale 0 at half size)
            w, h = (w + 1) >> 1, (h + 1) >> 1
        same = []
        for scale in range(CAMBI_SCALES):
            if scale:
                w, h = (w + 1) >> 1, (h + 1) >> 1
            bits = np.zeros(w * h, np.uint32)
            if self.lib.vv_read_buffer(self.context, 17 + scale, bits.ctypes.data, bits.nbytes) < 0:
                return
            e = (bits >> 23).astype(np.int64)
            whole_units = (bits != 0) & (e >= 126) & (e < 142)
            units = ((bits & 0x7FFFFF) | 0x800000).astype(np.uint64) << np.clip(e - 126, 0, 15).astype(np.uint64)
            units[~whole_units] = 0
            whole = w * h & ~7
            lanes = units[:whole].reshape(-1, 8).sum(axis=0, dtype=np.uint64)
            lanes[0] += units[whole:].sum(dtype=np.uint64)
            same.append(np.array_equal(lanes, row[SLOT_LANES + 8 * scale:SLOT_LANES + 8 * scale + 8]))
        self.out["info_cambi_lanes_same"] = np.array(all(same))

    def read_conversion(self):
        w, h = self.c["w"], self.c["h"]
        for side in range(2):
            source = self.pairs[0][side]
            planes = (ctypes.c_void_p * 3)(*(p.ctypes.data for p in source))
            strides = (ctypes.c_ssize_t * 3)(*(p.strides[0] for p in source))
            out = [np.zeros((h, w), np.uint16), np.zeros((h // 2, w // 2), np.uint16),
                   np.zeros((h // 2, w // 2), np.uint16)]
            self.call(f"test_convert {side}", self.lib.vv_test_convert(
                self.context, side, planes, strides, (ctypes.c_void_p * 3)(*(p.ctypes.data for p in out)),
                (ctypes.c_ssize_t * 3)(*(p.strides[0] for p in out))))
            for p, plane in enumerate(out):
                self.out[f"converted_{side}_{p}"] = plane


def profile_names(lib, ctx):
    """vv_profile_text's lines without their times: each GPU shader's and CPU step's name and count."""
    size = lib.vv_profile_text(ctx, None, 0)
    text = ctypes.create_string_buffer(size)
    lib.vv_profile_text(ctx, text, size)
    return [" ".join(line.split()[:2] + line.split()[3:]) for line in text.value.decode().splitlines()]


def evidence(lib, device, c):
    """The shaders a small profiled context of the case's kind runs: what the knobs chose."""
    context = ctypes.c_void_p()
    if lib.vv_create(ctypes.byref(context), device, 320, 192, c["bits"], 0) < 0:
        return [f"create failed: {lib.vv_error().decode()}"]
    try:
        lib.vv_profile(context)
        plane = np.zeros((192, 320), np.uint8 if c["bits"] <= 8 else np.uint16)
        for _ in range(2):
            lib.vv_submit(context, plane.ctypes.data, plane.strides[0], plane.ctypes.data, plane.strides[0], 1)
        lib.vv_flush(context)
        return [line for line in profile_names(lib, context) if line.startswith("gpu ")]
    finally:
        lib.vv_destroy(context)


def run_build(dist, names, out, device_name):
    lib = load(dist)
    device = device_index(lib, device_name)
    name = ctypes.create_string_buffer(256)
    lib.vv_device(device, name, 256, None, None, None)
    results = {"device": np.array(name.value.decode())}
    for c in CASES:
        if c["name"] not in names:
            continue
        prefix = c["name"] + "/"
        try:
            run = Run(lib, device, dist, c)
            run.run()
        except NoPlan:
            results[prefix + "skipped"] = np.array(True)
            continue
        except NotInBuild as function:
            results[prefix + "lacks"] = np.array(str(function))
            continue
        for key, value in run.out.items():
            results[prefix + key] = np.asarray(value)
        results[prefix + "calls"] = np.array(run.calls)
        if c["evidence"]:
            results[prefix + "evidence"] = np.array(evidence(lib, device, c))
    if os.environ.get("VV_GPU_TIME"):
        results["gpu_time"] = np.array(gpu_time_names(os.environ["VV_GPU_TIME"]))
    np.savez(out, **results)


def gpu_time_names(path):
    """VV_GPU_TIME's report without its times: the size and pairs, and the step names."""
    lines = pathlib.Path(path).read_text().splitlines() if os.path.exists(path) else []
    return sorted(line.split(":")[0] if not line.startswith(" ") else line.split("ms", 1)[1].strip()
                  for line in lines)


# ------------------------------------------------------------- the comparison

SLOT_CAMBI, CAMBI_SCALES = 73, 5  # frame_records.h's kSlotCambi (4 a scale: sum, threshold bits, remaining, flags)
SLOT_CIEDE = 94                   # its kSlotCiede
SLOT_LANES = 140                  # its kSlotCambiLanes (8 a scale)
FLAG_LANES = 8                    # shaders/cambi.slang's: a scale pooled from its lanes
SLOT_MS_SSIM = 95                 # its kSlotMsSsim ([plane][scale][l, c, s])
# MS-SSIM's l sums of scales 0-3, which a build that leaves their l out (its alpha is 0) has at 0
MS_SSIM_UNUSED_L = [SLOT_MS_SSIM + (plane * 5 + scale) * 3 for plane in range(3) for scale in range(4)]


def old_inexact(row):
    """A frame's sums (vv_sums) from a build without CAMBI's lanes: whether a scale's top-k sum was not exact in a
    double (a value not a whole number of 2^-24, or 2^53 units or more), spatial_pooling's order then deciding the
    rounding: where the lanes' order (spatial_pooling_sparse's) may round otherwise."""
    for scale in range(CAMBI_SCALES):
        total, bits, remaining, flags = (int(v) for v in row[SLOT_CAMBI + 4 * scale:SLOT_CAMBI + 4 * scale + 4])
        threshold = float(np.array([bits & 0xFFFFFFFF], np.uint32).view(np.float32)[0]) * 16777216.0
        if flags & 1 or not threshold >= 0 or threshold != int(threshold):
            return True
        if total + remaining * int(threshold) >= 1 << 53:
            return True
    return False


def flags_follow(base, new):
    """A scale's flags (shaders/cambi.slang's FLAG_*) in a build with the lanes (`new`) against one without: the
    same, but that scales pooled on the CPU (KEEP, 2) may now be pooled from their lanes (LANES, 8; only where at most
    k values are nonzero, SPARSE, 4), and a lane of 2^53 units or more marks a KEEP scale inexact (1)."""
    if base >> 2 or new >> 4:
        return False
    if (new & 1) != (base & 1) and not (new & 1 and base & 2):
        return False
    if new & 2 and not base & 2 or base & 2 and not new & 2 and not new & 8:
        return False
    return not (new & 8 and (new & 2 or not new & 4))


def matches(c, base, new, key):
    """A result the same in both builds. Between a build without CAMBI's lanes (fewer slots) and one with them: the
    sums in the old slots only, the CAMBI flags as flags_follow allows, and the CAMBI scores bit for bit but where
    the old top-k sum was inexact (old_inexact), there within 1e-12 of the old. MS-SSIM's l sums of scales 0-3
    (MS_SSIM_UNUSED_L) are left out where the new build has them all at 0."""
    if "/info_" in key:
        return True
    if key not in base or key not in new:
        return False
    a, b = base[key], new[key]
    prefix = key.rsplit("/", 1)[0] + "/"
    lanes_new = int(base.get(prefix + "slots", 0)) < int(new.get(prefix + "slots", 0))
    if key.endswith("/slots"):
        return lanes_new or a.tobytes() == b.tobytes()
    if key.endswith("sums") and a.ndim == 2:
        used = min(int(base[prefix + "slots"]), int(new[prefix + "slots"]))
        a, b = a[:, :used], b[:, :used]
        if used > max(MS_SSIM_UNUSED_L) and not b[:, MS_SSIM_UNUSED_L].any():  # (the new build leaves them out)
            a = a.copy()
            a[:, MS_SSIM_UNUSED_L] = 0
        if lanes_new:
            flags = [SLOT_CAMBI + 4 * scale + 3 for scale in range(CAMBI_SCALES)]
            if not all(flags_follow(int(x), int(y)) for x, y in zip(a[:, flags].ravel(), b[:, flags].ravel())):
                return False
            a, b = np.delete(a, flags, axis=1), np.delete(b, flags, axis=1)
        return a.shape == b.shape and a.tobytes() == b.tobytes()
    if lanes_new and key.endswith("cambi") and a.shape == b.shape:
        sums = base[key[:-len("cambi")] + "sums"]
        for frame, (x, y) in enumerate(zip(a, b)):
            if x.tobytes() != y.tobytes() and not (old_inexact(sums[frame]) and x >= 0 and abs(y - x) <= 1e-12 * x):
                return False
        return True
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def expected(c, base, new, key):
    """Whether a result that differs is meant to, from an engine before 2026-12-10's (--base-older): CIEDE2000 at an odd
    width or height (libvmaf's since then: its score, and its slot of the raw sums), the shaders' names in the
    profile, buffer 0 (ADM's decoupled image then, contrast masking's row sums since), and in the knobs' evidence the
    names of VIF's tile for Apple's GPUs (wrong_forms: where they may run)."""
    if key.endswith(("/profile", "/buffer_0")):
        return True
    if key not in base or key not in new:
        return False
    if key.endswith("/evidence"):
        names = "\n".join(new[key].tolist())
        names = re.sub(r"(vif_fused_0_\d+)w ", r"\1s ", names)
        names = re.sub(r"(vif_fused_[123])w ", r"\1 ", names)
        return sorted(names.split("\n")) == sorted(base[key].tolist())
    if not c["ciede"] or (c["w"] | c["h"]) % 2 == 0:
        return False
    if key.endswith("/sums"):
        sums = base[key].copy()
        sums[:, SLOT_CIEDE] = new[key][:, SLOT_CIEDE]
        return matches(c, dict(base, **{key: sums}), new, key)
    return key.endswith("/ciede")


def wrong_forms(c, results):
    """The shaders a case lists that are not for its GPU: on Apple's the forms the others run, on the others Apple's."""
    apples = r"vif_fused_\w+w$|cambi_(front|cvalues)_lanes"
    others = r"vif_fused_(0_\d+s|[123])$|cambi_(front|cvalues)(?!_lanes)"
    wrong = others if "Apple" in str(results["device"]) else apples
    names = [line.split()[1] for key in (f"{c['name']}/profile", f"{c['name']}/evidence") if key in results
             for line in results[key].tolist()]
    return [name for name in names if re.match(wrong, name)]


def check(c, results):
    """A case's results are not empty: scored frames, sums not all zero (else it proves nothing)."""
    prefix = c["name"] + "/"
    if c["expect_fail"]:
        return None
    sums = results.get(prefix + "sums")
    planes = [plane for plane in range(3) if c["vmaf"] >> plane & 1]
    no_luma = c["flags"] & NO_LUMA  # (SpEED's and VMAF's of planes are not among the sums)
    if sums is None or not (sums.any() or planes or no_luma):
        return "no sums"
    if no_luma and c["speed"] and not (results[prefix + "speed"][:3] > 0).all():
        return "no SpEED scores"
    if not all(results[prefix + f"vmaf_{plane}"].any(axis=0).sum() >= 10 for plane in planes):
        return "no VMAF features"
    failed = [call for call in results[prefix + "calls"] if re.search(r": -\d", call)]
    if failed:
        return "a call failed: " + "; ".join(failed)
    differ = [k[len(prefix):] for k in results if k.startswith(prefix) and k.endswith("same") and not results[k]]
    if differ:
        return "not the same (the CPU's pooling, the lanes): " + ", ".join(differ)
    if c["k_edges"] and int(results[prefix + "edges_n"]) < 2:
        return "no nonzero c-values to count"
    if c["cambi"] is not None and int(results.get(prefix + "slots", 0)) >= SLOT_LANES + 8 * CAMBI_SCALES:
        missing = [k for k in ["info_cambi_lanes_same"] + [f"info_edges_{d}_lanes_same" for d in ("-1", "+0", "+1")
                                                           if c["k_edges"]] if prefix + k not in results]
        if missing:
            return "lane slots not checked: " + ", ".join(missing)
        flags = results[prefix + "info_cambi_flags"].astype(np.int64)
        if c["lanes"] and not all((flags[:, s] & FLAG_LANES).all() for s in range(CAMBI_SCALES) if c["lanes"] >> s & 1):
            return "not pooled from the lanes: flags " + str(flags.tolist())
        if c["k_edges"]:
            edges = {d: int(results[prefix + f"info_edges_{d}_flags"][0]) for d in ("-1", "+0", "+1")}
            if edges["-1"] & FLAG_LANES or not edges["+0"] & FLAG_LANES or not edges["+1"] & FLAG_LANES:
                return f"scale 0 not pooled from its lanes at k = N and N + 1 only: flags {edges}"
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base", type=pathlib.Path)
    parser.add_argument("--new", type=pathlib.Path)
    parser.add_argument("--device", default="RTX", help="a part of the GPU's name")
    parser.add_argument("--only", default="", help="cases whose name matches this regular expression")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--base-older", action="store_true", help="the differences meant since then are expected")
    parser.add_argument("--run", type=pathlib.Path, help=argparse.SUPPRESS)  # (a child: one build)
    parser.add_argument("--cases", default="", help=argparse.SUPPRESS)
    parser.add_argument("--out", type=pathlib.Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.run:
        run_build(args.run, set(args.cases.split(",")), args.out, args.device)
        return 0
    chosen = [c for c in CASES if re.search(args.only, c["name"])]
    if args.list:
        print("\n".join(c["name"] for c in chosen))
        return 0
    # The cases grouped by their environment: a process each, for each build.
    groups = {}
    for c in chosen:
        groups.setdefault(tuple(sorted(c["env"].items())), []).append(c)
    failures = compared = skipped = meant = 0
    with tempfile.TemporaryDirectory() as scratch:
        for number, (env, members) in enumerate(groups.items()):
            results = []
            for side, dist in (("base", args.base), ("new", args.new)):
                environment = dict(os.environ, **{k: (str(pathlib.Path(scratch) / f"time_{side}_{number}.txt")
                                                      if v == "?" else v) for k, v in env})
                out = pathlib.Path(scratch) / f"{side}_{number}.npz"
                subprocess.run([sys.executable, __file__, "--run", str(dist), "--device", args.device,
                                "--cases", ",".join(c["name"] for c in members), "--out", str(out)],
                               env=environment, check=True)
                with np.load(out) as data:
                    results.append({key: data[key] for key in data.files})
            base, new = results
            if "gpu_time" in base:
                same = base["gpu_time"].tobytes() == new["gpu_time"].tobytes() and len(base["gpu_time"]) > 0
                failures += not (same or args.base_older)
                meant += not same and args.base_older
                status = "the same" if same else "other names, as expected" if args.base_older else "DIFFERENT"
                print(f"  VV_GPU_TIME's report: {status} ({len(base['gpu_time'])} lines)")
            for c in members:
                prefix = c["name"] + "/"
                if prefix + "unsupported_sharing" in base and prefix + "unsupported_sharing" in new:
                    skipped += 1
                    print(f"{c['name']:32} skipped (decoder memory sharing unsupported on both builds)")
                    continue
                if prefix + "skipped" in base and prefix + "skipped" in new:  # (in one build only: DIFFERENT)
                    skipped += 1
                    print(f"{c['name']:32} skipped (libvmaf makes no conversion plan here: -ENOTSUP)")
                    continue
                if args.base_older and c["convert"] and c["route"] == "shared":  # (fill_sources)
                    skipped += 1
                    print(f"{c['name']:32} skipped (an older vv_test_fill_slot takes no source pictures)")
                    continue
                if prefix + "lacks" in base:  # (the new build lacks it: DIFFERENT)
                    skipped += 1
                    print(f"{c['name']:32} skipped (the base has no {base[prefix + 'lacks']})")
                    continue
                keys = sorted(k for k in set(base) | set(new) if k.startswith(prefix))
                different = [k[len(prefix):] for k in keys if not matches(c, base, new, k)]
                wanted = [k for k in different if args.base_older and expected(c, base, new, prefix + k)]
                different = [k for k in different if k not in wanted]
                empty = check(c, base) or check(c, new)
                wrong = wrong_forms(c, new)
                info = [f"{k[len(prefix) + 5:]} {new[k].tolist()}" for k in keys if "/info_" in k and k in new]
                values = sum(base[k].size for k in keys if k in base)
                compared += values
                failures += bool(different or empty or wrong)
                meant += bool(wanted)
                status = ("DIFFERENT: " + ", ".join(different) if different else "EMPTY: " + empty if empty else
                          "NOT THIS GPU'S SHADERS: " + " ".join(wrong) if wrong else
                          "same but, as expected, " + ", ".join(wanted) if wanted else "same")
                print(f"{c['name']:32} {status} ({values} values)")
                for line in info:
                    print("    " + line)
                if c["evidence"]:
                    print("    shaders: " + " ".join(line.split()[1] for line in new[prefix + "evidence"]))
    print(f"{len(chosen)} cases, {compared} values compared, {failures} failing"
          + (f", {meant} with expected differences" if meant else "") + (f", {skipped} skipped" if skipped else ""))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
