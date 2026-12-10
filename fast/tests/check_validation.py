"""The Vulkan engine held to Vulkan's rules: one build's vmaf_vulkan.dll on every case of ab_vmaf_vulkan.py (its routes,
knobs and failures) under Khronos' validation layer, with its core and synchronization checks. A driver may forgive a
broken rule and the next one not, so any error or warning is a bug. The one exception is SEPARATE_PARTS: passes that run
side by side on separate parts of a buffer, where the synchronization check knows only whole buffers. Run it after any
change to the engine, on a discrete and an integrated GPU (--device, a part of the GPU's name), beside the A/B: it says
nothing about the sums.

It also takes every SPIR-V module out of the DLL and checks what no case reaches: that no image has a format (the
pictures of a decoder are views of 8 and 16 bits, vv_pictures, and no case here has a decoder), and with --spirv-val,
Khronos' tool, every module against Vulkan 1.1's rules, also those another GPU's driver would be given.

    python fast/tests/check_validation.py --dist DIST --layer FOLDER [--spirv-val EXE] [--device NAME] [--only REGEX]

DIST is laid out as ab_vmaf_vulkan.py takes it; FOLDER holds VkLayer_khronos_validation.json and its DLL. They come with
LunarG's Vulkan SDK, or from source (KhronosGroup/Vulkan-ValidationLayers, about ten minutes; a short path to it):

    git clone --depth 1 --branch vulkan-sdk-1.4.363.1 https://github.com/KhronosGroup/Vulkan-ValidationLayers.git
    cmake -S Vulkan-ValidationLayers -B build -A x64 -DUPDATE_DEPS=ON -DBUILD_TESTS=OFF
    cmake --build build --config Release --parallel        (build/layers/Release; spirv-val among the dependencies)

Exit code 0: no rule broken; 1: some, each listed with its count, the first cases that broke it and the text; 2: not
checked.
"""
import argparse
import collections
import os
import pathlib
import re
import struct
import subprocess
import sys
import tempfile

import ab_vmaf_vulkan as ab

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts"))
from build_vmaf_vulkan_shaders import shader_table  # noqa: E402

LAYER = "VK_LAYER_KHRONOS_validation"
# (shader_accesses_heuristic: the synchronization check counts what the shaders read and write. Without it, the
# layer's default, an engine whose barriers left out every shader write passed.)
SETTINGS = """khronos_validation.validate_core = true
khronos_validation.validate_sync = true
khronos_validation.syncval_shader_accesses_heuristic = true
khronos_validation.debug_action = VK_DBG_LAYER_ACTION_LOG_MSG
khronos_validation.report_flags = error,warn,info
khronos_validation.enable_message_limit = false
khronos_validation.log_filename = {log}
"""
# The hazards that are none, for the cases with the feature: (hazard, command, the buffer's binding in the later pass).
SEPARATE_PARTS = {
    "cambi": {("SYNC-HAZARD-WRITE-AFTER-WRITE", "vkCmdDispatchIndirect", "1"),  # cambi_keep: each scale's kept c-values
              ("SYNC-HAZARD-WRITE-AFTER-READ", "vkCmdDispatch", "2")},  # cambi_select's slots of the sums beside ADM's
    "ms_ssim": {("SYNC-HAZARD-WRITE-AFTER-READ", "vkCmdDispatch", "2")},  # ms_ssim_next writes the next scale beside
                                                                          # ms_ssim, which reads this one
    # ... and with the chroma, the next plane's passes read this scale beside it. (For the luma alone, a read of what
    # was written without a barrier is the barrier between two scales gone.)
    "ms_ssim_yuv": {("SYNC-HAZARD-READ-AFTER-WRITE", "vkCmdDispatch", "2")},
    "convert": {("SYNC-HAZARD-WRITE-AFTER-WRITE", "vkCmdDispatch", "4")},  # convert_*: each side's chroma planes
    # VMAF on planes with VIF in two passes (VV_VIF_FUSED=0): vif_hori adds to its plane's slots of the sums beside
    # cambi_select, which writes CAMBI's
    "vif_planes_cambi": {("SYNC-HAZARD-READ-AFTER-WRITE", "vkCmdDispatch", "3")},
}
SPIRV_MAGIC = struct.pack("<I", 0x07230203)
OP_TYPE_IMAGE, OP_FUNCTION, OP_FUNCTION_END = 25, 54, 56


def instructions(module):
    """(its end, opcode, operand words) of each instruction of a SPIR-V module, or of bytes
    that begin with one: up to its last function's end."""
    at = 20  # past the header's five words
    while at + 4 <= len(module):
        first, = struct.unpack_from("<I", module, at)
        opcode, words = first & 0xFFFF, first >> 16
        if words == 0:
            return
        yield at + 4 * words, opcode, struct.unpack_from(f"<{words - 1}I", module, at + 4)
        at += 4 * words
        if opcode == OP_FUNCTION_END and struct.unpack_from("<I", module + b"\0\0\0\0", at)[0] & 0xFFFF != OP_FUNCTION:
            return


def modules_of(dll):
    """The SPIR-V modules in the DLL, as its build embedded them."""
    data, at, found = dll.read_bytes(), 0, []
    while (at := data.find(SPIRV_MAGIC, at)) >= 0:
        if at % 4 == 0 and data[at + 4:at + 8] == b"\x00\x03\x01\x00":  # SPIR-V 1.3: not the number by chance
            end = max((end for end, _, _ in instructions(data[at:at + (1 << 20)])), default=0)
            found.append(data[at:at + end])
            at += max(end, 4)
        else:
            at += 4
    return found


def check_modules(dll, spirv_val):
    """Broken rules of the DLL's SPIR-V: [(rule, where, text)]."""
    modules, broken = modules_of(dll), []
    names = [name for name, _, _ in shader_table()]  # the DLL's order too, if it is this checkout's
    if len(names) != len(modules):
        names = [f"module {number}" for number in range(len(modules))]
    for name, module in zip(names, modules):
        for _, opcode, words in instructions(module):
            if opcode == OP_TYPE_IMAGE and words[7] != 0:
                broken.append(("image with a format", name,
                               f"OpTypeImage's format is {words[7]}, not Unknown (8- and 16-bit views are read)"))
        if spirv_val:
            done = subprocess.run([str(spirv_val.resolve()), "--target-env", "vulkan1.1", "-"], input=module,
                                  capture_output=True)
            if done.returncode:
                broken.append(("spirv-val", name, (done.stdout + done.stderr).decode(errors="replace")))
    print(f"{len(modules)} SPIR-V modules in the DLL{'' if spirv_val else ' (no --spirv-val: their images only)'}")
    return broken if modules else [("no SPIR-V", str(dll), "no module found in the DLL")]


def run_layer(args, cases, environment, scratch):
    """The cases of one set of knobs in a process of their own under the layer; the layer's log."""
    scratch.mkdir()
    log, settings = scratch / "layer.txt", scratch / "vk_layer_settings.txt"
    settings.write_text(SETTINGS.format(log=log.as_posix()), encoding="ascii")
    # (XDG_CACHE_HOME: the layer keeps there which shaders it has checked, and would not check them again)
    layer = {"VK_LAYER_PATH": str(args.layer.resolve()), "VK_INSTANCE_LAYERS": LAYER,
             "VK_LAYER_SETTINGS_PATH": str(settings), "XDG_CACHE_HOME": str(scratch)}
    knobs = {name: str(scratch / "time.txt") if value == "?" else value for name, value in environment}
    subprocess.run([sys.executable, ab.__file__, "--run", str(args.dist), "--device", args.device, "--cases",
                    ",".join(case["name"] for case in cases), "--out", str(scratch / "out.npz")],
                   env=dict(os.environ, **layer, **knobs), check=True)
    return log.read_text(encoding="utf-8", errors="replace") if log.exists() else ""


def shared_features(case):
    """The features of SEPARATE_PARTS the case calculates."""
    used = {"cambi": case["cambi"] is not None, "ms_ssim": case["ms_ssim"] > 0, "ms_ssim_yuv": case["ms_ssim"] > 1,
            "convert": case["convert"],
            "vif_planes_cambi": case["vmaf"] and case["cambi"] is not None and case["env"].get("VV_VIF_FUSED") == "0"}
    return tuple(name for name, on in used.items() if on)


def on_separate_parts(rule, text, features):
    """Whether a message is one of SEPARATE_PARTS's, of these features."""
    command, binding = re.match(r"(\w+)\(\)", text), re.search(r"descriptor binding (\d+)", text)
    return bool(command and binding) and any((rule, command[1], binding[1]) in SEPARATE_PARTS[name]
                                             for name in features)


def messages(log):
    """The layer's errors and warnings: [(rule, text)]."""
    parts = re.split(r"^Validation (Error|Warning|Information|Performance Warning): ", log, flags=re.M)
    found = []
    for kind, text in zip(parts[1::2], parts[2::2]):
        if kind != "Information":
            rule = re.match(r"\[ (\S+) \]", text)
            found.append((rule[1] if rule else "a rule without a name", text.split("\n", 1)[-1].strip()))
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__.split(":")[0])
    parser.add_argument("--dist", type=pathlib.Path, required=True)
    parser.add_argument("--layer", type=pathlib.Path, required=True)
    parser.add_argument("--spirv-val", type=pathlib.Path)
    parser.add_argument("--device", default="RTX", help="a part of the GPU's name")
    parser.add_argument("--only", default="", help="cases whose name matches this regular expression")
    args = parser.parse_args()
    if not (args.layer / "VkLayer_khronos_validation.json").exists():
        print(f"not checked: no VkLayer_khronos_validation.json in {args.layer}")
        return 2
    broken = check_modules(args.dist / "vmaf_vulkan" / "vmaf_vulkan.dll", args.spirv_val)
    groups = collections.defaultdict(list)  # by their environment, as the A/B runs them, and by shared_features
    for case in ab.CASES:
        if re.search(args.only, case["name"]):
            groups[tuple(sorted(case["env"].items())), shared_features(case)].append(case)
    if not groups:
        print(f"not checked: no case matches {args.only!r}")
        return 2
    with tempfile.TemporaryDirectory() as scratch:
        for number, ((environment, features), cases) in enumerate(groups.items()):
            log = run_layer(args, cases, environment, pathlib.Path(scratch) / str(number))
            if "Current Validation Enabled" not in log or "Synchronization" not in log:
                print(f"not checked: the layer did not load, or not its synchronization check ({cases[0]['name']})")
                return 2
            where = cases[0]["name"] + (f" and {len(cases) - 1} more" if len(cases) > 1 else "")
            broken += [(rule, where, text) for rule, text in messages(log)
                       if not on_separate_parts(rule, text, features)]
    rules = collections.defaultdict(list)
    for rule, where, text in broken:
        rules[rule].append((where, text))
    for rule, found in rules.items():
        print(f"\n{rule}: {len(found)} times, first in {found[0][0]}\n    {found[0][1][:600]}")
    print(f"\n{sum(map(len, groups.values()))} cases, {len(rules)} rules broken")
    return 1 if rules else 0


if __name__ == "__main__":
    sys.exit(main())
