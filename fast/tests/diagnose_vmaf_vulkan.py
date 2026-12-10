"""Finds where a GPU's Vulkan VMAF first differs from the known-good sums,
for a GPU whose driver fails the probe ("calculates VMAF wrongly") and
cannot be debugged where the app is developed (AMD's, say).

    python fast\\tests\\diagnose_vmaf_vulkan.py [--device N]

Scores the probe's frames (vmaf_vulkan.probe_frames) at 8 and 10 bits:
1. All three frames: every sum that differs from the reference, by name.
2. The first frame again, stopping after 1, 2, 3 ... of the shader passes:
   after each, the sums and the working buffers are compared with the
   reference's. The first pass after which something differs is the shader
   that goes wrong; its differing 256-word blocks are counted and the first
   of them printed, to look up against the reference where it was made.
   Each pass is named as the engine's profile names it (vv_profile), the
   shader that ran once more than with one pass less. Stopping part-way,
   the engine runs ADM's contrast masking as passes of their own
   (adm_csf_den, adm_decouple, adm_cm): the one shader it otherwise does
   them in (adm_dcm, with adm_rows) runs in section 1 only, so a fault in it
   shows there alone.
3. The scale-0 decouple shader (where a Radeon 780M first differed) as it
   was until 2026-10 (VARIANT in shaders/adm_decouple.slang): reading the
   division table at o + 32768 and calculating in 64 bits as the CUDA kernel
   does -- the sums of that -- and with one step of it written out in place
   of the result, and the table as the GPU's memory holds it. On the Radeon
   780M (driver 32.0.21028.21) these differ and the table is right: its
   driver reads the table as 0 for a negative o. The shader the app uses
   reads it at |o| + 32768, so they differing there is expected; sections 1
   and 2 are what must match.

The reference (fast/tests/vmaf_vulkan_reference.json) is written with
--write-reference on a GPU that passes the probe. It prints a report to
send back; nothing else is written.
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

from vmaf_fast import vulkan as vmaf_vulkan

REFERENCE = Path(__file__).with_name("vmaf_vulkan_reference.json")
BLOCK_WORDS = 256
WIDTH, HEIGHT = vmaf_vulkan._PROBE_SIZE
#: vv_read_buffer's buffers: their index and size in bytes for a WIDTH x HEIGHT picture. The
#: band images hold h, v, d (two words a position at scales 0 and 2, three at 1 and 3) and a
#: (bandsA*, one word; scale 0's 16-bit, two a word), as common.slang's adm_hvd describes.
_W1, _H1 = (WIDTH + 1) // 2, (HEIGHT + 1) // 2
_W2, _H2 = (_W1 + 1) // 2, (_H1 + 1) // 2
BUFFERS = {"admR": (0, _W1 * _H1 * 16), "admA": (1, _W1 * _H1 * 16), "admF": (2, _W1 * _H1 * 16),
           "bandsRef0": (3, _W1 * _H1 * 8), "bandsDis0": (4, _W1 * _H1 * 8),
           "bandsRef1": (5, _W2 * _H2 * 12), "bandsDis1": (6, _W2 * _H2 * 12), "vifTmp": (7, WIDTH * HEIGHT * 20),
           "bandsARef0": (13, _W1 * _H1 * 4), "bandsADis0": (14, _W1 * _H1 * 4),
           "bandsARef1": (15, _W2 * _H2 * 4), "bandsADis1": (16, _W2 * _H2 * 4)}
#: VMAF v0.6.1's sums, which the reference holds: the engine's later slots are VMAF v1's and the other metrics'.
SUMS = vmaf_vulkan._PROBE_SLOTS
MAX_PASSES = 64  # more than VMAF v0.6.1 has
_VIF = ("x", "num_x", "den_log", "num_non_log", "den_non_log", "x2 (limit 100)", "num_log (limit 100)",
        "x2 (limit 1)", "num_log (limit 1)")


#: adm_decouple_0's variants: 1 is the 64-bit way to the same result, the
#: rest show a step of that calculation.
VARIANTS = {2: "the division table's entry (quotient)", 3: "k", 4: "(quotient * t + 16384) >> 15",
            5: "quotient * t + 16384, low word", 6: "quotient * t + 16384, high word", 7: "k * o"}


def slot_name(slot: int) -> str:
    if slot == 0:
        return "motion: SAD"
    if slot < 37:
        return f"VIF scale {(slot - 1) // 9}: {_VIF[(slot - 1) % 9]}"
    if slot < 49:
        return f"ADM csf_den scale {(slot - 37) // 3} band {(slot - 37) % 3}"
    rest = slot - 49
    return f"ADM cm gain limit {(100, 1)[rest // 12]} scale {rest % 12 // 3} band {rest % 3}"


def shader_kind(shader: str) -> str:
    """A shader's name without its scale and build ("adm_dwt_0_16a": "adm_dwt")."""
    return re.sub(r"_(\d|v\d|both).*$", "", shader)


def added_shader(counts: dict[str, int], before: dict[str, int]) -> str:
    """The scored shader (not motion's) that ran once more than `before`: "" if none did."""
    return next((name for name, count in counts.items()
                 if count > before.get(name, 0) and not name.startswith("motion")), "")


class PassNames:
    """The scored passes' names, from each limited run's shader counts (after_passes), given in order."""

    def __init__(self) -> None:
        self._before: dict[str, int] = {}
        self._scales: dict[str, int] = {}  # by kind: its last pass's scale
        self._given: list[str] = []

    def add(self, counts: dict[str, int]) -> str:
        """The pass this run has and the one before had not: its shader and scale, "" if it has none more."""
        shader = added_shader(counts, self._before)
        self._before = counts
        if not shader:
            return ""
        kind = shader_kind(shader)
        # A kind's passes come a scale at a time: VIF's and adm_dwt once a scale, the rest in adm_dwt's last one.
        if kind.startswith("vif_") or kind == "adm_dwt":
            self._scales[kind] = self._scales.get(kind, -1) + 1
            scale = self._scales[kind]
        else:
            scale = self._scales.get("adm_dwt", 0)
        name = f"{shader}, scale {scale}"
        if kind == "adm_cm":  # run for each gain limit
            name += f", gain limit {1 if f'{name}, gain limit 100' in self._given else 100}"
        self._given.append(name)
        return name


def profile_counts(scorer) -> dict[str, int]:
    """How many times each shader ran (vv_profile_text's GPU lines)."""
    lib = scorer._lib
    lib.vv_profile_text.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int]
    text = ctypes.create_string_buffer(lib.vv_profile_text(scorer._context, None, 0))
    lib.vv_profile_text(scorer._context, text, len(text))
    counts = {}
    for line in text.value.decode().splitlines():
        side, name, _milliseconds, count = line.split()
        if side == "gpu" and not name.startswith("("):  # "(upload)", "(copies)"
            counts[name] = int(count)
    return counts


def read_buffer(scorer, which: int, size: int) -> np.ndarray:
    lib = scorer._lib
    lib.vv_read_buffer.restype = ctypes.c_int
    lib.vv_read_buffer.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_uint64]
    out = np.zeros(size // 4, dtype="<u4")
    if lib.vv_read_buffer(scorer._context, which, out.ctypes.data, size) != 0:
        raise vmaf_vulkan.VmafVulkanError("reading a GPU buffer failed")
    return out


def blocks(words: np.ndarray) -> list[str]:
    return [hashlib.sha256(words[start:start + BLOCK_WORDS].tobytes()).hexdigest()[:10]
            for start in range(0, len(words), BLOCK_WORDS)]


def full_sums(device: int, bits: int, variant: int = 0) -> list[list[int]]:
    reference, distorted = vmaf_vulkan.probe_frames(bits)
    scorer = vmaf_vulkan.VulkanScorer(WIDTH, HEIGHT, bits, {}, device=device, decouple_variant=variant)
    try:
        for ref, dis in zip(reference, distorted, strict=True):
            scorer.add(ref, dis)
        scorer.features()
        return [[int(value) for value in scorer.sums(frame)[:SUMS]] for frame in range(len(reference))]
    finally:
        scorer.close()


def table_check(device: int, bits: int) -> str:
    """Whether the division table read back from the GPU is the host's."""
    reference, distorted = vmaf_vulkan.probe_frames(bits, 1)
    scorer = vmaf_vulkan.VulkanScorer(WIDTH, HEIGHT, bits, {}, device=device)
    try:
        scorer.add(reference[0], distorted[0])
        scorer.features()
        got = read_buffer(scorer, 8, 65536 * 4).view("<i4")
    finally:
        scorer.close()
    divisor = np.arange(-32768, 32768)
    want = np.zeros(65536, dtype=np.int32)
    want[divisor != 0] = (np.float32(1073741824) / divisor[divisor != 0].astype(np.float32)).astype(np.int32)
    wrong = int(np.count_nonzero(got != want))
    return "right" if not wrong else f"{wrong} of 65536 entries differ"


def after_passes(device: int, bits: int, count: int, variant: int = 0,
                 ) -> tuple[list[int], dict[str, np.ndarray], dict[str, int]]:
    """The first frame's sums and the working buffers after `count` scored passes, and how many times each shader ran
    (nothing on a GPU whose queue has no timestamps)."""
    reference, distorted = vmaf_vulkan.probe_frames(bits, 1)
    scorer = vmaf_vulkan.VulkanScorer(WIDTH, HEIGHT, bits, {}, device=device, pass_limit=count,
                                      decouple_variant=variant)
    try:
        scorer._lib.vv_profile.argtypes = [ctypes.c_void_p]
        profiled = scorer._lib.vv_profile(scorer._context) == 0
        scorer.add(reference[0], distorted[0])
        scorer.features()
        sums = [int(value) for value in scorer.sums(0)[:SUMS]]
        buffers = {name: read_buffer(scorer, which, size) for name, (which, size) in BUFFERS.items()}
        return sums, buffers, profile_counts(scorer) if profiled else {}
    finally:
        scorer.close()


def decouple_pass(device: int, bits: int, variant: int) -> int:
    """After how many scored passes admR holds the scale-0 decouple shader's result for gain limit 100: its first
    pass, in a context of this variant (which runs it once for each gain limit). 0 on a GPU that names no passes."""
    before: dict[str, int] = {}
    for count in range(1, MAX_PASSES):
        counts = after_passes(device, bits, count, variant)[2]
        shader = added_shader(counts, before)
        if not shader:
            return 0
        if shader_kind(shader) == "adm_decouple":
            return count
        before = counts
    return 0


def write_reference(device: int) -> None:
    document = {}
    for bits in (8, 10):
        steps = []
        previous: dict[str, str] = {}
        names = PassNames()
        for count in range(1, MAX_PASSES):
            sums, buffers, counts = after_passes(device, bits, count)
            name_of_pass = names.add(counts)
            if not name_of_pass:
                break
            changed = {}
            for name, words in buffers.items():
                digest = hashlib.sha256(words.tobytes()).hexdigest()
                if previous.get(name) != digest:  # only what this pass wrote
                    changed[name] = {"sha256": digest, "blocks": blocks(words)}
                    previous[name] = digest
            steps.append({"name": name_of_pass, "sums": sums, "buffers": changed})
        shown = {}
        decoupled = decouple_pass(device, bits, next(iter(VARIANTS)))
        if not steps or not decoupled:
            sys.exit("this GPU's queue has no timestamps: the reference needs them, for its passes' names")
        for variant in VARIANTS:
            words = after_passes(device, bits, decoupled, variant)[1]["admR"]
            shown[str(variant)] = {"sha256": hashlib.sha256(words.tobytes()).hexdigest(), "blocks": blocks(words)}
        document[str(bits)] = {"frames": full_sums(device, bits), "passes": steps, "variants": shown,
                               "variants_after": decoupled}
    REFERENCE.write_text(json.dumps(document, separators=(",", ":")), encoding="utf-8")
    print(f"reference written: {REFERENCE} ({REFERENCE.stat().st_size // 1024} KB)")


def diagnose(device: int, name: str) -> bool:
    reference = json.loads(REFERENCE.read_text(encoding="utf-8"))
    print(f"Vulkan VMAF diagnosis on GPU {device}: {name}")
    all_same = True
    all_compared = True
    for bits in (8, 10):
        want = reference[str(bits)]
        print(f"== {bits}-bit")
        got = full_sums(device, bits)
        differing = [(frame, slot) for frame in range(len(got)) for slot in range(len(got[frame]))
                     if got[frame][slot] != want["frames"][frame][slot]]
        digest = vmaf_vulkan.probe_sums(device, bits)
        expected = vmaf_vulkan._PROBE_SUMS[bits == 10]
        print(f"1. three frames: probe sums {'MATCH' if digest == expected else 'DIFFER'}; "
              f"{len(differing)} of {sum(len(frame) for frame in got)} sums differ")
        for frame, slot in differing[:60]:
            print(f"   frame {frame} {slot_name(slot)}: got {got[frame][slot]}, expected {want['frames'][frame][slot]}")
        if len(differing) > 60:
            print(f"   ... and {len(differing) - 60} more")
        all_same &= not differing
        print("2. the first frame, pass by pass")
        known: dict[str, dict] = {}
        first_bad = None
        names = PassNames()
        passes_compare = True
        for count, step in enumerate(want["passes"], start=1):
            known.update(step["buffers"])
            sums, buffers, counts = after_passes(device, bits, count)
            # (A GPU that names no passes: the reference's name, this GPU being taken to run the same.)
            name_of_pass = names.add(counts) if counts else f"{step['name']} in the reference"
            if counts and shader_kind(name_of_pass.split(",")[0]) != shader_kind(step["name"].split(",")[0]):
                passes_compare = False
                print(f"   pass {count} is {name_of_pass or 'none'} here and {step['name']} in the reference: this GPU "
                      "runs other shaders (VIF in two passes a scale where it cannot add up in subgroups), so its "
                      "passes cannot be compared with the reference's one by one")
                break
            bad_sums = [slot for slot in range(len(sums)) if sums[slot] != step["sums"][slot]]
            bad_buffers = [label for label, words in buffers.items()
                           if hashlib.sha256(words.tobytes()).hexdigest() != known[label]["sha256"]]
            verdict = "same" if not bad_sums and not bad_buffers else "DIFFERENT"
            print(f"   after {count:2d} passes (last: {name_of_pass}): {verdict}")
            if verdict == "same":
                continue
            all_same = False
            for slot in bad_sums:
                print(f"      sum {slot_name(slot)}: got {sums[slot]}, expected {step['sums'][slot]}")
            for label in bad_buffers:
                mine, theirs = blocks(buffers[label]), known[label]["blocks"]
                bad = [index for index in range(len(mine)) if mine[index] != theirs[index]]
                print(f"      buffer {label}: {len(bad)} of {len(mine)} blocks of {BLOCK_WORDS} words differ; "
                      f"blocks {bad[:24]}{' ...' if len(bad) > 24 else ''}")
                if first_bad is None and bad:
                    start = bad[0] * BLOCK_WORDS
                    words = buffers[label][start:start + BLOCK_WORDS]
                    print(f"      {label} words {start}..{start + len(words) - 1} as this GPU wrote them (hex):")
                    for row in range(0, len(words), 16):
                        print("        " + " ".join(f"{int(word):08x}" for word in words[row:row + 16]))
            if first_bad is None:
                first_bad = count
                print(f"   => the first difference is in pass {count}: {name_of_pass}")
            if count >= first_bad + 2:
                print("   (stopping two passes after the first difference)")
                break
        all_compared &= passes_compare
        if differing and passes_compare and first_bad is None:
            print("   => every pass is right on its own: the fault is in what only section 1 runs, ADM's contrast "
                  "masking in one shader (adm_dcm, adm_rows) or the passes side by side")
        print("3. the scale-0 decouple shader built other ways")
        other = full_sums(device, bits, 1)
        wrong = sum(other[frame][slot] != want["frames"][frame][slot]
                    for frame in range(len(other)) for slot in range(len(other[frame])))
        print(f"   the table read at o + 32768, as it was (variant 1): "
              f"{'ALL SUMS MATCH' if not wrong else f'{wrong} sums differ'}")
        print(f"   the division table in the GPU's memory: {table_check(device, bits)}")
        decoupled = decouple_pass(device, bits, next(iter(VARIANTS))) or want["variants_after"]
        for variant, what in VARIANTS.items():
            words = after_passes(device, bits, decoupled, variant)[1]["admR"]
            entry = want["variants"][str(variant)]
            if hashlib.sha256(words.tobytes()).hexdigest() == entry["sha256"]:
                print(f"   variant {variant}, {what}: same")
                continue
            mine = blocks(words)
            bad = [index for index in range(len(mine)) if mine[index] != entry["blocks"][index]]
            start = bad[0] * BLOCK_WORDS
            print(f"   variant {variant}, {what}: DIFFERENT in {len(bad)} of {len(mine)} blocks; "
                  f"words {start}..{start + BLOCK_WORDS - 1} as this GPU wrote them (hex):")
            for row in range(0, BLOCK_WORDS, 16):
                print("        " + " ".join(f"{int(word):08x}" for word in words[start + row:start + row + 16]))
    print("RESULT: " + ("this GPU differs: see above" if not all_same
                        else "every sum and buffer is the reference's" if all_compared
                        else "every sum is the reference's; the passes were not compared"))
    return all_same


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--device", type=int, help="Vulkan's number of the GPU (default: the one the app would use)")
    parser.add_argument("--write-reference", action="store_true")
    args = parser.parse_args()
    found = vmaf_vulkan.devices()
    for device in found:
        print(f"Vulkan GPU {device.index}: {device.name}{'' if device.usable else ' (not usable: no 64-bit integers)'}")
    chosen = (next((d for d in found if d.index == args.device), None) if args.device is not None
              else vmaf_vulkan.best_device(found))
    if chosen is None:
        sys.exit("no such GPU")
    if args.write_reference:
        for bits, expected in zip((8, 10), vmaf_vulkan._PROBE_SUMS, strict=True):
            if vmaf_vulkan.probe_sums(chosen.index, bits) != expected:
                sys.exit(f"{chosen.name} fails the probe: the reference must come from a GPU that passes it")
        write_reference(chosen.index)
        return 0
    return 0 if diagnose(chosen.index, chosen.name) else 1


if __name__ == "__main__":
    sys.exit(main())
