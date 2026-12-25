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
# Vulkan-Headers are downloaded once into the cache folder,
# $VMAF_VULKAN_CACHE or ~/Library/Caches/libvmaf-fast-build, which also
# keeps each compiled shader and object file under a hash of its sources and
# options: a build compiles only what changed, on all cores.
set -euo pipefail

repository="$(cd "$(dirname "$0")/../.." && pwd)"
read -r slang_version slang_sha256 vulkan_headers_commit < <(
    python3 -c 'import json, sys; m = json.load(open(sys.argv[1], encoding="utf-8")); print(m["slang_version"], m["slang_sha256_macos"], m["vulkan_headers_commit"])' \
        "$repository/fast/scripts/shaders.json"
)
deployment_target="14.4"

output="${1:-$repository/fast/dist/vmaf_vulkan}"
work="$(mktemp -d "${TMPDIR:-/tmp}/vmaf-vulkan-macos-XXXXXX")"
trap 'rm -rf "$work"' EXIT
cache="${VMAF_VULKAN_CACHE:-$HOME/Library/Caches/libvmaf-fast-build}"
mkdir -p "$cache"

# Each download is checked, then moved into the cache whole, so a build that
# stops halfway leaves nothing there.
slang="$cache/slang-$slang_version"
if [[ ! -x "$slang/bin/slangc" ]]; then
    url="https://github.com/shader-slang/slang/releases/download/v$slang_version"
    curl -sSfL -o "$work/slang.tar.gz" "$url/slang-$slang_version-macos-aarch64.tar.gz"
    actual="$(shasum -a 256 "$work/slang.tar.gz" | cut -d' ' -f1)"
    if [[ "$actual" != "$slang_sha256" ]]; then
        echo "Slang $slang_version has SHA-256 $actual, expected $slang_sha256" >&2
        exit 1
    fi
    mkdir -p "$work/slang" && tar -xzf "$work/slang.tar.gz" -C "$work/slang"
    rm -rf "$slang" && mv "$work/slang" "$slang"
fi
vulkan_headers="$cache/vulkan-headers-$vulkan_headers_commit"
if [[ ! -f "$vulkan_headers/include/vulkan/vulkan_core.h" ]]; then
    git -c advice.detachedHead=false clone --quiet --filter=blob:none --no-checkout \
        https://github.com/KhronosGroup/Vulkan-Headers.git "$work/Vulkan-Headers"
    git -C "$work/Vulkan-Headers" -c advice.detachedHead=false checkout --quiet --force "$vulkan_headers_commit"
    mkdir -p "$work/headers-checked" && mv "$work/Vulkan-Headers/include" "$work/headers-checked/include"
    rm -rf "$vulkan_headers" && mv "$work/headers-checked" "$vulkan_headers"
fi

# --moltenvk: MS-SSIM's and SpEED's shaders without NoContraction (build_vmaf_vulkan_shaders.py's
# MOLTENVK_CONTRACTED). FUSED: SpEED's sums as libvmaf's arm64 code rounds them.
python3 "$repository/fast/scripts/build_vmaf_vulkan_shaders.py" --moltenvk --cache "$cache/spirv-$slang_version" \
    "$slang/bin/slangc" "$work/build" FUSED=1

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
# Every file compiled at once, then linked in the order one clang++ call
# compiled and linked them: the engine's files, then the C objects by name.
# Each object is kept in the cache under a SHA-256 of what decides its bytes:
# the compiler, the code options and the preprocessed source (which holds
# VV_COMMIT where it is used), so a file is compiled again only when that
# changes.
objects="$cache/objects"
mkdir -p "$objects"
compiler="$(clang --version | head -n 1)"
# compile DRIVER SOURCE OBJECT, with the options in code=() and preprocessor=()
# (which may be empty: bash 3.2 calls an empty array unbound under set -u).
compile() {
    local key kept part
    key="$({
        printf '%s\0' "$compiler" "$1" "${code[@]}"
        "$1" "${code[@]}" ${preprocessor[@]+"${preprocessor[@]}"} -E -P "$2"
    } | shasum -a 256 | cut -d' ' -f1)"
    kept="$objects/$key.o"
    if [[ -f "$kept" ]]; then
        cp "$kept" "$3"
    else
        "$1" "${code[@]}" ${preprocessor[@]+"${preprocessor[@]}"} -c "$2" -o "$3"
        part="$(mktemp "$objects/.part.XXXXXX")"
        cp "$3" "$part" && mv "$part" "$kept"
    fi
}
pids=()
code=("${flags[@]}" -std=c11 -w -fvisibility=hidden)
preprocessor=(-I "$work/libvmaf" -I libvmaf/include -I libvmaf/src -I libvmaf/src/feature)
for file in fast/vulkan/v1_speed.c libvmaf/src/feature/vif_tools.c libvmaf/src/feature/arm64/speed_neon.c; do
    compile clang "$file" "$work/build/$(basename "$file" .c).o" &
    pids+=($!)
done
code=("${flags[@]}" -std=c11 -w)
preprocessor=()
compile clang fast/vulkan/v1_host.c "$work/build/v1_host.o" &
pids+=($!)
mkdir -p "$work/engine"
engine=()
code=("${flags[@]}" -std=c++17 -Wall -Wno-sign-compare -Wno-missing-field-initializers -Wno-unused-function -fvisibility=hidden)
preprocessor=(-DVV_COMMIT="\"$commit\"" -I "$work/build" -I "$vulkan_headers/include")
for file in fast/vulkan/*.cpp; do
    engine+=("$work/engine/$(basename "$file" .cpp).o")
    compile clang++ "$file" "${engine[${#engine[@]} - 1]}" &
    pids+=($!)
done
for pid in "${pids[@]}"; do
    wait "$pid"
done
clang++ "${flags[@]}" "${engine[@]}" "$work/build"/*.o -shared -Wl,-dead_strip \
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
