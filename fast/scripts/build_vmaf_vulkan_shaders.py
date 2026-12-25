"""The Vulkan engine's shaders, compiled to SPIR-V and embedded in a header
(shaders_spv.h), with one of their enumeration (shaders_enum.h), as
fast/scripts/build_vmaf_vulkan.ps1 makes them on Windows,
for the other systems' builds (build_vmaf_vulkan_macos.sh).

The shaders, their definitions and their order are read from
build_vmaf_vulkan.ps1's $shaders table, so that there is one list; the
NoContraction decorations are added as embed_shaders.cpp adds them there.

    python3 build_vmaf_vulkan_shaders.py [--moltenvk] SLANGC OUTPUT_FOLDER [DEFINITION ...]

The definitions after the folder are given to every shader (the macOS
build's FUSED=1). --moltenvk (the macOS build) leaves the
MOLTENVK_CONTRACTED shaders without NoContraction.
"""
from __future__ import annotations

import hashlib
import os
import re
import shutil
import struct
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
SOURCE = SCRIPTS.parent / "vulkan"

# The shaders built for MoltenVK (--moltenvk) without NoContraction: MS-SSIM,
# SpEED, PSNR-HVS-M, and SSIM box decimation (MOLTENVK_CONTRACTED below).
# MoltenVK's SPIRV-Cross turns each NoContraction operation into a call to a
# [[clang::optnone]] fma helper, which made them about 40 times slower. Metal
# fuses a multiply and an add even with fast math off, so their two-sums were
# not exact there anyway: on macOS their scores are not bit-identical to other
# systems' (nor were they with NoContraction, under MoltenVK's fast math).
# SpEED's are slowed the same way; what must be fused in them is spelled out
# (FUSED, shaders/speed.slang), and nothing else in them can be.
# PSNR-HVS-M's and SSIM's first pass (ssim_decimate) give the same scores on an
# M1 Pro either way, and PSNR-HVS-M ran about 3 times slower with NoContraction.
MOLTENVK_CONTRACTED = frozenset({"ms_ssim_8", "ms_ssim_16", "ms_ssim_next_8", "ms_ssim_next_16",
                                 "speed_dec", "speed_dec_img", "speed_dec_split", "speed_blur",
                                 "psnr_hvs_8", "psnr_hvs_16", "psnr_hvs_8a", "psnr_hvs_16a",
                                 "ssim_decimate_8", "ssim_decimate_16"})


def shader_table() -> list[tuple[str, str, list[str]]]:
    """build_vmaf_vulkan.ps1's $shaders, in order: (name, file, definitions)."""
    text = (SCRIPTS / "build_vmaf_vulkan.ps1").read_text(encoding="utf-8")
    start = text.index("$shaders = [ordered]@{")
    end = text.index("\n}\n", start)
    table = []
    for line in text[start:end].splitlines()[1:]:
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        match = re.fullmatch(r"'([^']+)'\s*=\s*(.+)", line)
        if not match:
            raise ValueError(f"an entry of the shader table not understood: {line!r}")
        values = re.findall(r"'([^']*)'", match.group(2))
        table.append((match.group(1), values[0], values[1:]))
    if not table:
        raise ValueError("no shaders in build_vmaf_vulkan.ps1")
    return table


def add_no_contraction(spirv: bytes) -> bytes:
    """Every float multiply, add, subtract and negation decorated
    NoContraction (as embed_shaders.cpp's without_contraction): the
    decorations before the module's first."""
    words = list(struct.unpack(f"<{len(spirv) // 4}I", spirv))
    if words[0] != 0x07230203:
        raise ValueError("not a SPIR-V module")
    ids = []
    first = -1
    i = 5
    while i < len(words):
        opcode = words[i] & 0xFFFF
        length = words[i] >> 16
        if length == 0 or i + length > len(words):
            raise ValueError("a malformed SPIR-V module")
        if first < 0 and opcode in (71, 72):  # OpDecorate, OpMemberDecorate
            first = i
        if opcode in (127, 129, 131, 133):  # OpFNegate, OpFAdd, OpFSub, OpFMul
            ids.append(words[i + 2])
        i += length
    if first < 0:
        raise ValueError("a SPIR-V module without decorations")
    decorations = []
    for result in ids:
        decorations += [0x00030047, result, 42]  # OpDecorate, 3 words; NoContraction
    patched = words[:first] + decorations + words[first:]
    return struct.pack(f"<{len(patched)}I", *patched)


def sources(file: str) -> bytes:
    """A shader file's text and, after it, that of every file it includes, each once."""
    seen, order, pending = set(), [], [f"{file}.slang"]
    while pending:
        name = pending.pop()
        if name in seen:
            continue
        seen.add(name)
        text = (SOURCE / "shaders" / name).read_bytes()
        order.append(name.encode() + b"\0" + text)
        pending += re.findall(r'^\s*#\s*include\s+"([^"]+)"', text.decode("utf-8"), re.MULTILINE)
    return b"\0".join(order)


def main() -> int:
    moltenvk = "--moltenvk" in sys.argv
    args = [arg for arg in sys.argv[1:] if arg != "--moltenvk"]
    # --cache FOLDER: compiled shaders kept by a hash of their command and sources (one folder a Slang release).
    cache = None
    if "--cache" in args:
        at = args.index("--cache")
        cache = Path(args[at + 1])
        del args[at:at + 2]
        cache.mkdir(parents=True, exist_ok=True)
    slangc, output, common = Path(args[0]), Path(args[1]), args[2:]
    output.mkdir(parents=True, exist_ok=True)
    table = shader_table()
    missing = MOLTENVK_CONTRACTED - {name for name, _, _ in table}
    if moltenvk and missing:
        raise ValueError(f"MOLTENVK_CONTRACTED names shaders build_vmaf_vulkan.ps1 does not have: {sorted(missing)}")
    lines = ["// Generated by fast/scripts/build_vmaf_vulkan_shaders.py from fast/vulkan/shaders.",
             "#include <stdint.h>", "#include <stddef.h>", '#include "shaders_enum.h"', ""]

    def compile_shader(name: str, file: str, definitions: list[str]) -> None:
        options = ["-target", "spirv", "-profile", "spirv_1_3", "-entry", "main", "-stage", "compute", "-O2",
                   "-default-image-format-unknown"] + [f"-D{definition}" for definition in definitions + common]
        spirv = output / f"{name}.spv"
        if cache is not None:
            key = hashlib.sha256("\0".join(options).encode() + b"\0\0" + sources(file)).hexdigest()
            kept = cache / f"{key}.spv"
            if kept.is_file():
                shutil.copyfile(kept, spirv)
                return
        subprocess.run([str(slangc), str(SOURCE / "shaders" / f"{file}.slang"), *options[:10], "-o", str(spirv),
                        *options[10:]], check=True)
        if cache is not None:
            partial = cache / f"{key}.{os.getpid()}.{name}.part"
            shutil.copyfile(spirv, partial)
            os.replace(partial, kept)

    # One Slang process a shader, as many at once as the machine has cores; the header lists them in order.
    with ThreadPoolExecutor(max_workers=os.cpu_count() or 1) as pool:
        for done in [pool.submit(compile_shader, *line) for line in table]:
            done.result()
    for name, file, definitions in table:
        spirv = output / f"{name}.spv"
        data = spirv.read_bytes()
        if "NO_CONTRACTION=1" in definitions and not (moltenvk and name in MOLTENVK_CONTRACTED):
            data = add_no_contraction(data)
        words = [f"0x{word:08x}" for word in struct.unpack(f"<{len(data) // 4}I", data)]
        lines.append(f"static const uint32_t kSpirv_{name}[] = {{")
        for i in range(0, len(words), 10):
            lines.append("    " + ", ".join(words[i:i + 10]) + ",")
        lines += ["};", ""]
    enumeration = ["// Generated by fast/scripts/build_vmaf_vulkan_shaders.py from fast/vulkan/shaders.",
                   "#pragma once", "", "enum {"]
    enumeration += [f"    kShader_{name}," for name, _, _ in table]
    enumeration += ["    kShaderCount", "};", "",
                    "// A shader's name, as the list above gives it (passes.cpp).",
                    "const char *shader_name(int shader);"]
    (output / "shaders_enum.h").write_text("\n".join(enumeration) + "\n", encoding="ascii")
    lines.append("static const struct { const char *name; const uint32_t *code; size_t bytes; } "
                 "kShaders[kShaderCount] = {")
    lines += [f'    {{ "{name}", kSpirv_{name}, sizeof kSpirv_{name} }},' for name, _, _ in table]
    lines.append("};")
    (output / "shaders_spv.h").write_text("\n".join(lines) + "\n", encoding="ascii")
    print(f"{len(table)} shaders in {output / 'shaders_spv.h'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
