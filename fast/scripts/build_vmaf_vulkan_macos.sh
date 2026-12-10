#!/bin/bash
# Builds VMAF's features for any GPU with Vulkan on macOS (arm64), as
# build_vmaf_vulkan.ps1 builds vmaf_vulkan.dll on Windows: vmaf_vulkan.dylib,
# the same shaders (build_vmaf_vulkan_shaders.py compiles that script's list
# with the same Slang release and flags) and the same engine.
#
# macOS has no Vulkan of its own: the library runs on MoltenVK (Vulkan on
# Metal) through Khronos' loader, which it loads by its rpath,
# @loader_path/../vulkan (libvulkan.1.dylib, as an application bundles it),
# else as the system finds it. Whoever loads it points the loader at
# MoltenVK (VK_DRIVER_FILES, or MoltenVK installed).
#
# The engine turns the GPU's sums into features with libvmaf's expressions,
# so it is compiled as libvmaf is on this machine: with clang's own
# floating-point settings, which fuse a multiply and an add on Apple's chips
# (as libvmaf's macOS builds, Homebrew's and VideoMetricsLab's, are made).
# Built without that contraction, VMAF v1's ADM3 differed from libvmaf's in
# the last bit on some 10-bit frames. SpEED chroma's host code is libvmaf's
# own (v1_speed.c includes speed.c), whose rounding mul_add.h fixes.
#
#     fast/scripts/build_vmaf_vulkan_macos.sh [OUTPUT_FOLDER]   (default fast/dist/vmaf_vulkan)
#
# Needs git, curl, python3 and the Command Line Tools' clang. Slang and
# Vulkan-Headers are downloaded.
set -euo pipefail

slang_version="2026.10.2"  # as build_vmaf_vulkan.ps1
slang_sha256="a0e438467aa4a5936546bc3d1ebaa677de5174b52c7a2dd9d50bce230b15df58"  # its macos-aarch64 archive
vulkan_headers_commit="3c65a01745e4a1134d32b9c2c456472212dba16d"  # 2026-09-25, as build_vmaf_vulkan.ps1
deployment_target="14.4"

repository="$(cd "$(dirname "$0")/../.." && pwd)"
output="${1:-$repository/fast/dist/vmaf_vulkan}"
work="$(mktemp -d "${TMPDIR:-/tmp}/vmaf-vulkan-macos-XXXXXX")"
trap 'rm -rf "$work"' EXIT

curl -sSfL -o "$work/slang.tar.gz" \
    "https://github.com/shader-slang/slang/releases/download/v$slang_version/slang-$slang_version-macos-aarch64.tar.gz"
actual="$(shasum -a 256 "$work/slang.tar.gz" | cut -d' ' -f1)"
if [[ "$actual" != "$slang_sha256" ]]; then
    echo "Slang $slang_version has SHA-256 $actual, expected $slang_sha256" >&2
    exit 1
fi
mkdir -p "$work/slang" && tar -xzf "$work/slang.tar.gz" -C "$work/slang"
git -c advice.detachedHead=false clone --quiet --filter=blob:none --no-checkout \
    https://github.com/KhronosGroup/Vulkan-Headers.git "$work/Vulkan-Headers"
git -C "$work/Vulkan-Headers" -c advice.detachedHead=false checkout --quiet --force "$vulkan_headers_commit"

# Metal has no 64-bit subgroup arithmetic: those sums in 32-bit pieces
# (shaders/common.slang's wave_sum_u64), the same bits. --moltenvk: MS-SSIM's
# and SpEED's shaders without NoContraction (build_vmaf_vulkan_shaders.py's
# MOLTENVK_CONTRACTED). FUSED: SpEED's sums as libvmaf's arm64 code rounds them.
python3 "$repository/fast/scripts/build_vmaf_vulkan_shaders.py" --moltenvk "$work/slang/bin/slangc" "$work/build" WAVE_INT64=0 FUSED=1

# The commit it is built from, which vv_version() reports.
commit="$(git -C "$repository" rev-parse --short=8 HEAD)"
if [[ -n "$(git -C "$repository" status --porcelain --untracked-files=no)" ]]; then
    commit+="-dirty"
fi

flags=(-O2 -arch arm64 -mmacosx-version-min="$deployment_target" -fPIC)
cd "$repository"
mkdir -p "$output"
# SpEED from libvmaf's sources, with what meson would put into config.h. What
# they need only for a whole libvmaf goes unused (-dead_strip).
mkdir -p "$work/libvmaf"
printf '#define ARCH_AARCH64 1\n#define ARCH_X86 0\n' > "$work/libvmaf/config.h"
for file in fast/vulkan/v1_speed.c libvmaf/src/feature/vif_tools.c libvmaf/src/feature/arm64/speed_neon.c; do
    clang "${flags[@]}" -std=c11 -w -fvisibility=hidden -I "$work/libvmaf" -I libvmaf/include -I libvmaf/src \
        -I libvmaf/src/feature -c "$file" -o "$work/build/$(basename "$file" .c).o"
done
clang "${flags[@]}" -std=c11 -w -c fast/vulkan/v1_host.c -o "$work/build/v1_host.o"
clang++ "${flags[@]}" -std=c++17 -w -fvisibility=hidden -DVV_COMMIT="\"$commit\"" -I "$work/build" \
    -I "$work/Vulkan-Headers/include" fast/vulkan/*.cpp "$work/build"/*.o -shared -Wl,-dead_strip \
    -install_name @rpath/vmaf_vulkan.dylib -Wl,-rpath,@loader_path/../vulkan -o "$output/vmaf_vulkan.dylib"
codesign --force --sign - "$output/vmaf_vulkan.dylib" 2>/dev/null
if otool -L "$output/vmaf_vulkan.dylib" | tail -n +2 | awk '{print $1}' | grep -v -E '^(@rpath/|/usr/lib/|/System/Library/)'; then
    echo "vmaf_vulkan.dylib links a library that is not the system's" >&2
    exit 1
fi

# The notice that ships with it, as on Windows.
rm -rf "$output/licenses"
mkdir -p "$output/licenses"
cp LICENSE "$output/licenses/LICENSE.libvmaf.txt"

echo "VMAF for Vulkan ($commit): $output/vmaf_vulkan.dylib"
echo "SHA-256 $(shasum -a 256 "$output/vmaf_vulkan.dylib" | cut -d' ' -f1), $(stat -f %z "$output/vmaf_vulkan.dylib") bytes"
