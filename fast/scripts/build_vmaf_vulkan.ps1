# Builds VMAF's features for any GPU with Vulkan (vmaf_vulkan.dll) from
# fast/vulkan: the compute shaders are compiled to SPIR-V with Slang and
# embedded in the DLL.
#
# MSVC with the static C runtime, as build_libvmaf_cuda.ps1 builds libvmaf:
# the DLL turns the GPU's sums into feature scores with the same powf(),
# pow() and log2() as libvmaf does, and needs only Windows and a Vulkan
# driver (vulkan-1.dll is loaded when first used).
#
# Needs git and Visual Studio 2022 Build Tools (C++). Slang is downloaded.
param(
    [string]$SlangVersion = '2026.10.2',
    [string]$SlangSha256 = 'f21fca4ba78bfb366ef3b282b4926e3efca61c2ffd72a482b024c9f8413331d0',
    [string]$VulkanHeadersCommit = '3c65a01745e4a1134d32b9c2c456472212dba16d',  # 2026-09-25
    [string]$WorkDirectory = (Join-Path $env:TEMP 'vmaf-vulkan-build'),
    [string]$OutputDirectory = ''  # default: fast/dist/vmaf_vulkan
)
$ErrorActionPreference = 'Stop'
$repository = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
$source = Join-Path $repository 'fast/vulkan'
$outputDirectory = if ($OutputDirectory) { $OutputDirectory } else { Join-Path $repository 'fast/dist/vmaf_vulkan' }
$output = Join-Path $outputDirectory 'vmaf_vulkan.dll'

# name = file, then the preprocessor definitions. The order is the order of
# the kShader_ enumeration the engine indexes (shaders_enum.h): the scales of
# a shader follow each other.
$shaders = [ordered]@{
    'motion_8'          = 'motion', 'BPC16=0'
    'motion_16'         = 'motion', 'BPC16=1'
    'motion_8w'         = 'motion', 'BPC16=0', 'WAVE=1'
    'motion_16w'        = 'motion', 'BPC16=1', 'WAVE=1'
    'vif_vert_0_8'      = 'vif_vert', 'SRC_PICTURE=1', 'BPC16=0', 'SCALE=0', 'FW=17', 'FW_RD=9'
    'vif_vert_0_16'     = 'vif_vert', 'SRC_PICTURE=1', 'BPC16=1', 'SCALE=0', 'FW=17', 'FW_RD=9'
    'vif_vert_1'        = 'vif_vert', 'SRC_PICTURE=0', 'BPC16=0', 'SCALE=1', 'FW=9', 'FW_RD=5'
    'vif_vert_2'        = 'vif_vert', 'SRC_PICTURE=0', 'BPC16=0', 'SCALE=2', 'FW=5', 'FW_RD=3'
    'vif_vert_3'        = 'vif_vert', 'SRC_PICTURE=0', 'BPC16=0', 'SCALE=3', 'FW=3', 'FW_RD=0'
    'vif_hori_0'        = 'vif_hori', 'NATIVE_F64=0', 'BPC16=0', 'SCALE=0', 'FW=17', 'FW_RD=9'
    'vif_hori_1'        = 'vif_hori', 'NATIVE_F64=0', 'BPC16=0', 'SCALE=1', 'FW=9', 'FW_RD=5'
    'vif_hori_2'        = 'vif_hori', 'NATIVE_F64=0', 'BPC16=0', 'SCALE=2', 'FW=5', 'FW_RD=3'
    'vif_hori_3'        = 'vif_hori', 'NATIVE_F64=0', 'BPC16=0', 'SCALE=3', 'FW=3', 'FW_RD=0'
    'vif_hori_native_0' = 'vif_hori', 'NATIVE_F64=1', 'BPC16=0', 'SCALE=0', 'FW=17', 'FW_RD=9'
    'vif_hori_native_1' = 'vif_hori', 'NATIVE_F64=1', 'BPC16=0', 'SCALE=1', 'FW=9', 'FW_RD=5'
    'vif_hori_native_2' = 'vif_hori', 'NATIVE_F64=1', 'BPC16=0', 'SCALE=2', 'FW=5', 'FW_RD=3'
    'vif_hori_native_3' = 'vif_hori', 'NATIVE_F64=1', 'BPC16=0', 'SCALE=3', 'FW=3', 'FW_RD=0'
    'adm_dwt_0_8'       = 'adm_dwt', 'SCALE0=1', 'BPC16=0'
    'adm_dwt_0_16'      = 'adm_dwt', 'SCALE0=1', 'BPC16=1'
    'adm_dwt_0_8a'      = 'adm_dwt', 'SCALE0=1', 'BPC16=0', 'A16=1'
    'adm_dwt_0_16a'     = 'adm_dwt', 'SCALE0=1', 'BPC16=1', 'A16=1'
    'adm_dwt_1'         = 'adm_dwt', 'SCALE0=0', 'BPC16=0', 'DWT_SCALE=1'
    'adm_dwt_2'         = 'adm_dwt', 'SCALE0=0', 'BPC16=0', 'DWT_SCALE=2'
    'adm_dwt_3'         = 'adm_dwt', 'SCALE0=0', 'BPC16=0', 'DWT_SCALE=3'
    'adm_decouple_0'    = 'adm_decouple', 'SCALE0=1', 'BPC16=0', 'V1=0', 'VARIANT=0'
    'adm_decouple'      = 'adm_decouple', 'SCALE0=0', 'BPC16=0', 'V1=0', 'VARIANT=0'
    'adm_csf_den_0'     = 'adm_csf_den', 'SCALE0=1', 'BPC16=0', 'ROWWISE=0'
    'adm_csf_den'       = 'adm_csf_den', 'SCALE0=0', 'BPC16=0', 'ROWWISE=0'
    'adm_cm_0'          = 'adm_cm', 'SCALE0=1', 'BPC16=0'
    'adm_cm'            = 'adm_cm', 'SCALE0=0', 'BPC16=0'
    # VMAF v1: libvmaf's CPU code, not its CUDA kernels. Its scale-0 decouple
    # shader reads the division table and takes the 32-bit steps (VARIANT 0)
    # as VMAF v0.6.1's does.
    'motion_v1_8'       = 'motion_v1', 'BPC16=0'
    'motion_v1_16'      = 'motion_v1', 'BPC16=1'
    'motion_v1_8_img'   = 'motion_v1', 'BPC16=0', 'FROM_IMAGE=1'  # vv_pictures: from a decoder's textures
    'motion_v1_16_img'  = 'motion_v1', 'BPC16=1', 'FROM_IMAGE=1'
    'adm_decouple_v1_0' = 'adm_decouple', 'SCALE0=1', 'BPC16=0', 'V1=1', 'VARIANT=0'
    'adm_decouple_v1'   = 'adm_decouple', 'SCALE0=0', 'BPC16=0', 'V1=1', 'VARIANT=0'
    'adm_csf_den_v1_0'  = 'adm_csf_den', 'SCALE0=1', 'BPC16=0', 'ROWWISE=1'
    'adm_csf_den_v1'    = 'adm_csf_den', 'SCALE0=0', 'BPC16=0', 'ROWWISE=1'
    # adm_decouple_0 as it was (the table read at o + 32768, 64 bits) (1), and steps
    # of that shown (2-7), for the diagnosis (fast/tests/diagnose_vmaf_vulkan.py): see VARIANT
    # in the shader.
    'adm_decouple_0_v1' = 'adm_decouple', 'SCALE0=1', 'BPC16=0', 'V1=0', 'VARIANT=1'
    'adm_decouple_0_v2' = 'adm_decouple', 'SCALE0=1', 'BPC16=0', 'V1=0', 'VARIANT=2'
    'adm_decouple_0_v3' = 'adm_decouple', 'SCALE0=1', 'BPC16=0', 'V1=0', 'VARIANT=3'
    'adm_decouple_0_v4' = 'adm_decouple', 'SCALE0=1', 'BPC16=0', 'V1=0', 'VARIANT=4'
    'adm_decouple_0_v5' = 'adm_decouple', 'SCALE0=1', 'BPC16=0', 'V1=0', 'VARIANT=5'
    'adm_decouple_0_v6' = 'adm_decouple', 'SCALE0=1', 'BPC16=0', 'V1=0', 'VARIANT=6'
    'adm_decouple_0_v7' = 'adm_decouple', 'SCALE0=1', 'BPC16=0', 'V1=0', 'VARIANT=7'
    'vif_fused_0_8'     = 'vif_fused', 'SRC_PICTURE=1', 'BPC16=0', 'SCALE=0', 'FW=17', 'FW_RD=9', 'TH=2', 'FAST_LOG=1'
    'vif_fused_0_16'    = 'vif_fused', 'SRC_PICTURE=1', 'BPC16=1', 'SCALE=0', 'FW=17', 'FW_RD=9', 'TH=2', 'FAST_LOG=1'
    'vif_fused_0_8s'    = 'vif_fused', 'SRC_PICTURE=1', 'BPC16=0', 'SCALE=0', 'FW=17', 'FW_RD=9', 'TH=2', 'SAMPLES8=1', 'FAST_LOG=1'
    'vif_fused_0_16s'   = 'vif_fused', 'SRC_PICTURE=1', 'BPC16=1', 'SCALE=0', 'FW=17', 'FW_RD=9', 'TH=2', 'SAMPLES16=1', 'FAST_LOG=1'
    'vif_fused_1'       = 'vif_fused', 'SRC_PICTURE=0', 'BPC16=0', 'SCALE=1', 'FW=9', 'FW_RD=5', 'TH=2'
    'vif_fused_2'       = 'vif_fused', 'SRC_PICTURE=0', 'BPC16=0', 'SCALE=2', 'FW=5', 'FW_RD=3', 'TH=2'
    'vif_fused_3'       = 'vif_fused', 'SRC_PICTURE=0', 'BPC16=0', 'SCALE=3', 'FW=3', 'FW_RD=0', 'TH=2'
    'adm_decouple_0_both' = 'adm_decouple', 'SCALE0=1', 'BPC16=0', 'V1=0', 'VARIANT=0', 'BOTH=1'
    'adm_decouple_both' = 'adm_decouple', 'SCALE0=0', 'BPC16=0', 'V1=0', 'VARIANT=0', 'BOTH=1'
    'adm_dcm_0'         = 'adm_dcm', 'SCALE0=1'
    'adm_dcm'           = 'adm_dcm', 'SCALE0=0'
    'adm_rows'          = 'adm_rows', 'ROWS=1'
    # VMAF v1's CAMBI (shaders/cambi.slang), a step per STAGE.
    'cambi_mode'        = 'cambi', 'STAGE=5', 'BPC16=0'
    'cambi_cvalues'     = 'cambi', 'STAGE=6', 'BPC16=0'
    'cambi_hist'        = 'cambi', 'STAGE=8', 'BPC16=0'
    'cambi_select'      = 'cambi', 'STAGE=9', 'BPC16=0'
    'cambi_sum'         = 'cambi', 'STAGE=10', 'BPC16=0'
    'cambi_args'        = 'cambi', 'STAGE=11', 'BPC16=0'
    'cambi_keep'        = 'cambi', 'STAGE=12', 'BPC16=0'
    'cambi_cvalues_slide' = 'cambi', 'STAGE=13', 'BPC16=0'
    'cambi_cvalues_slide_16' = 'cambi', 'STAGE=13', 'BPC16=0', 'MAX_PAD=16'
    'cambi_cvalues_slide_24' = 'cambi', 'STAGE=13', 'BPC16=0', 'MAX_PAD=24'
    'cambi_front_8'     = 'cambi', 'STAGE=14', 'BPC16=0', 'STEP=2'
    'cambi_front_16'    = 'cambi', 'STAGE=14', 'BPC16=1', 'STEP=2'
    'cambi_front_8_1'   = 'cambi', 'STAGE=14', 'BPC16=0', 'STEP=1'
    'cambi_front_16_1'  = 'cambi', 'STAGE=14', 'BPC16=1', 'STEP=1'
    'cambi_front_8_img'    = 'cambi', 'STAGE=14', 'BPC16=0', 'STEP=2', 'FROM_IMAGE=1'
    'cambi_front_16_img'   = 'cambi', 'STAGE=14', 'BPC16=1', 'STEP=2', 'FROM_IMAGE=1'
    'cambi_front_8_1_img'  = 'cambi', 'STAGE=14', 'BPC16=0', 'STEP=1', 'FROM_IMAGE=1'
    'cambi_front_16_1_img' = 'cambi', 'STAGE=14', 'BPC16=1', 'STEP=1', 'FROM_IMAGE=1'
    # The same two steps for subgroups of 32 lanes without shared memory (Apple's GPUs).
    'cambi_front_lanes_8'    = 'cambi', 'STAGE=15', 'BPC16=0', 'STEP=2'
    'cambi_front_lanes_16'   = 'cambi', 'STAGE=15', 'BPC16=1', 'STEP=2'
    'cambi_front_lanes_8_1'  = 'cambi', 'STAGE=15', 'BPC16=0', 'STEP=1'
    'cambi_front_lanes_16_1' = 'cambi', 'STAGE=15', 'BPC16=1', 'STEP=1'
    'cambi_cvalues_lanes_16' = 'cambi', 'STAGE=16', 'BPC16=0', 'MAX_PAD=16'
    'cambi_cvalues_lanes'    = 'cambi', 'STAGE=16', 'BPC16=0'
    # VMAF v1's ADM after the wavelet transform, one pass per scale (shaders/adm_fused.slang).
    'adm_fused_0_8'     = 'adm_fused', 'SCALE0=1', 'FROM_PICTURE=1', 'BPC16=0', 'SLIDE=1'
    'adm_fused_0_16'    = 'adm_fused', 'SCALE0=1', 'FROM_PICTURE=1', 'BPC16=1', 'SLIDE=1'
    'adm_fused_0_8_img'  = 'adm_fused', 'SCALE0=1', 'FROM_PICTURE=1', 'BPC16=0', 'SLIDE=1', 'FROM_IMAGE=1'
    'adm_fused_0_16_img' = 'adm_fused', 'SCALE0=1', 'FROM_PICTURE=1', 'BPC16=1', 'SLIDE=1', 'FROM_IMAGE=1'
    # adm_skip_scale0 (HDR VMAF): scale 0 only transformed for scale 1.
    'adm_fused_0_8_skip'      = 'adm_fused', 'SCALE0=1', 'FROM_PICTURE=1', 'BPC16=0', 'SLIDE=1', 'SKIP_SCALE0=1'
    'adm_fused_0_16_skip'     = 'adm_fused', 'SCALE0=1', 'FROM_PICTURE=1', 'BPC16=1', 'SLIDE=1', 'SKIP_SCALE0=1'
    'adm_fused_0_8_img_skip'  = 'adm_fused', 'SCALE0=1', 'FROM_PICTURE=1', 'BPC16=0', 'SLIDE=1', 'FROM_IMAGE=1', 'SKIP_SCALE0=1'
    'adm_fused_0_16_img_skip' = 'adm_fused', 'SCALE0=1', 'FROM_PICTURE=1', 'BPC16=1', 'SLIDE=1', 'FROM_IMAGE=1', 'SKIP_SCALE0=1'
    'adm_fused'         = 'adm_fused', 'SCALE0=0', 'FROM_PICTURE=0', 'BPC16=0', 'SLIDE=1', 'BAND=8'
    'adm_fused_next'    = 'adm_fused', 'SCALE0=0', 'FROM_PICTURE=0', 'BPC16=0', 'SLIDE=1', 'BAND=8', 'NEXT_SCALE=1'
    # ... with the GPU's own 64-bit subgroup sums, in their place where it has them (passes.cpp's with_sum64; so
    # ciede_*_sum64)
    'adm_fused_0_8_sum64'      = 'adm_fused', 'SCALE0=1', 'FROM_PICTURE=1', 'BPC16=0', 'SLIDE=1', 'WAVE_INT64=1'
    'adm_fused_0_16_sum64'     = 'adm_fused', 'SCALE0=1', 'FROM_PICTURE=1', 'BPC16=1', 'SLIDE=1', 'WAVE_INT64=1'
    'adm_fused_0_8_img_sum64'  = 'adm_fused', 'SCALE0=1', 'FROM_PICTURE=1', 'BPC16=0', 'SLIDE=1', 'FROM_IMAGE=1', 'WAVE_INT64=1'
    'adm_fused_0_16_img_sum64' = 'adm_fused', 'SCALE0=1', 'FROM_PICTURE=1', 'BPC16=1', 'SLIDE=1', 'FROM_IMAGE=1', 'WAVE_INT64=1'
    'adm_fused_sum64'          = 'adm_fused', 'SCALE0=0', 'FROM_PICTURE=0', 'BPC16=0', 'SLIDE=1', 'BAND=8', 'WAVE_INT64=1'
    'adm_fused_next_sum64'     = 'adm_fused', 'SCALE0=0', 'FROM_PICTURE=0', 'BPC16=0', 'SLIDE=1', 'BAND=8', 'NEXT_SCALE=1', 'WAVE_INT64=1'
    'adm_rowsum'        = 'adm_fused', 'SCALE0=0', 'FROM_PICTURE=0', 'BPC16=0', 'ROWSUM=1'
    # VMAF v1's SpEED chroma (shaders/speed.slang): float sums in libvmaf's
    # order, each multiply and add rounded (NO_CONTRACTION: see Add-NoContraction).
    'speed_dec'         = 'speed', 'STAGE=1', 'NO_CONTRACTION=1'
    'speed_dec_img'     = 'speed', 'STAGE=1', 'NO_CONTRACTION=1', 'FROM_IMAGE=1'
    'speed_dec_split'   = 'speed', 'STAGE=1', 'NO_CONTRACTION=1', 'SPLIT=1'  # vv_export_part's two buffers
    'speed_blur'        = 'speed', 'STAGE=2', 'NO_CONTRACTION=1'
    # The HDR models' picture conversion (shaders/convert.slang): zimg's
    # float arithmetic exactly, so every multiply and add rounded.
    'convert_resize_float' = 'convert', 'STEP=1', 'NO_CONTRACTION=1'
    'convert_resize_int16' = 'convert', 'STEP=2', 'NO_CONTRACTION=1'
    'convert_colour'       = 'convert', 'STEP=3', 'NO_CONTRACTION=1'
    'convert_colour_up'    = 'convert', 'STEP=3', 'UPSAMPLE=1', 'NO_CONTRACTION=1'  # (with the resizes down)
    'convert_samples'      = 'convert', 'STEP=4', 'NO_CONTRACTION=1'
    'convert_resize2d_float' = 'convert', 'STEP=5', 'FLOATS=1', 'NO_CONTRACTION=1'  # (two resizes as one pass)
    'convert_resize2d_int16' = 'convert', 'STEP=5', 'FLOATS=0', 'NO_CONTRACTION=1'
    'convert_colour_down'    = 'convert', 'STEP=6', 'UPSAMPLE=1', 'NO_CONTRACTION=1'  # (colour and the chroma's resizes down as one pass)
    # CIEDE2000 (shaders/ciede.slang), in float.
    'ciede_8'           = 'ciede', 'BPC16=0'
    'ciede_8_sum64'           = 'ciede', 'BPC16=0', 'WAVE_INT64=1'
    'ciede_16'          = 'ciede', 'BPC16=1'
    'ciede_16_sum64'          = 'ciede', 'BPC16=1', 'WAVE_INT64=1'
    # MS-SSIM (shaders/ms_ssim.slang): a scale's SSIM terms (STAGE 1) and the
    # next scale (STAGE 2), each multiply and add rounded (its two-sums need it).
    'ms_ssim_8'         = 'ms_ssim', 'STAGE=1', 'BPC16=0', 'NO_CONTRACTION=1'
    'ms_ssim_16'        = 'ms_ssim', 'STAGE=1', 'BPC16=1', 'NO_CONTRACTION=1'
    'ms_ssim_tall_8'    = 'ms_ssim', 'STAGE=1', 'BPC16=0', 'PLACES=2', 'NO_CONTRACTION=1'
    'ms_ssim_tall_16'   = 'ms_ssim', 'STAGE=1', 'BPC16=1', 'PLACES=2', 'NO_CONTRACTION=1'
    'ms_ssim_next_8'    = 'ms_ssim', 'STAGE=2', 'BPC16=0', 'NO_CONTRACTION=1'
    'ms_ssim_next_16'   = 'ms_ssim', 'STAGE=2', 'BPC16=1', 'NO_CONTRACTION=1'
}

# A SPIR-V module with every float multiply, add, subtract and negation
# decorated NoContraction, which forbids the driver to fuse a multiply and an
# add (Vulkan otherwise lets it). Slang drops HLSL's `precise`, which is what
# would ask for this. The decorations go before the module's first.
function Add-NoContraction([byte[]]$bytes) {
    $count = $bytes.Length / 4
    $words = New-Object 'uint32[]' $count
    [Buffer]::BlockCopy($bytes, 0, $words, 0, $bytes.Length)
    if ($words[0] -ne 0x07230203) { throw 'not a SPIR-V module' }
    $ids = [System.Collections.Generic.List[uint32]]::new()
    $first = -1
    $i = 5
    while ($i -lt $count) {
        $opcode = $words[$i] -band 0xFFFF
        $length = $words[$i] -shr 16
        if ($length -eq 0 -or $i + $length -gt $count) { throw 'a malformed SPIR-V module' }
        if ($first -lt 0 -and ($opcode -eq 71 -or $opcode -eq 72)) { $first = $i }  # OpDecorate, OpMemberDecorate
        if ($opcode -in 127, 129, 131, 133) { $ids.Add($words[$i + 2]) }  # OpFNegate, OpFAdd, OpFSub, OpFMul
        $i += $length
    }
    if ($first -lt 0) { throw 'a SPIR-V module without decorations' }
    $patched = New-Object 'uint32[]' ($count + 3 * $ids.Count)
    [Array]::Copy($words, 0, $patched, 0, $first)
    $at = $first
    foreach ($id in $ids) {
        $patched[$at] = [uint32]0x00030047  # OpDecorate, 3 words
        $patched[$at + 1] = $id
        $patched[$at + 2] = [uint32]42      # NoContraction
        $at += 3
    }
    [Array]::Copy($words, $first, $patched, $at, $count - $first)
    $out = New-Object 'byte[]' ($patched.Length * 4)
    [Buffer]::BlockCopy($patched, 0, $out, 0, $out.Length)
    return , $out
}

function Invoke-Checked([string]$what, [scriptblock]$command) {
    $previous = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try { & $command 2>&1 | ForEach-Object { Write-Host "$_" } }
    finally { $ErrorActionPreference = $previous }
    if ($LASTEXITCODE -ne 0) { throw "$what failed (exit code $LASTEXITCODE)" }
}

New-Item -ItemType Directory -Path $WorkDirectory -Force | Out-Null

# Slang, the shader compiler.
$slang = Join-Path $WorkDirectory "slang-$SlangVersion"
$slangc = Join-Path $slang 'bin/slangc.exe'
if (-not (Test-Path $slangc)) {
    $archive = Join-Path $WorkDirectory "slang-$SlangVersion.zip"
    $url = "https://github.com/shader-slang/slang/releases/download/v$SlangVersion/slang-$SlangVersion-windows-x86_64.zip"
    Invoke-WebRequest -Uri $url -OutFile $archive -UseBasicParsing
    $hash = (Get-FileHash $archive -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($SlangSha256 -and $hash -ne $SlangSha256) { throw "Slang $SlangVersion has SHA-256 $hash, expected $SlangSha256" }
    Expand-Archive -Path $archive -DestinationPath $slang -Force
}

# The Vulkan headers.
$headers = Join-Path $WorkDirectory 'Vulkan-Headers'
if (-not (Test-Path (Join-Path $headers '.git'))) {
    Invoke-Checked 'Cloning Vulkan-Headers' {
        git clone --quiet --filter=blob:none --no-checkout https://github.com/KhronosGroup/Vulkan-Headers.git $headers
    }
}
git -C $headers cat-file -e "$VulkanHeadersCommit^{commit}" 2>$null
if ($LASTEXITCODE -ne 0) { Invoke-Checked 'Fetching Vulkan-Headers' { git -C $headers fetch --quiet origin } }
Invoke-Checked 'Checking out Vulkan-Headers' {
    git -C $headers -c advice.detachedHead=false checkout --quiet --force $VulkanHeadersCommit
}

# The shaders, as a header of SPIR-V words (shaders_spv.h) and one of their
# enumeration (shaders_enum.h).
$build = Join-Path $WorkDirectory 'build'
New-Item -ItemType Directory -Path $build -Force | Out-Null
$header = [System.Text.StringBuilder]::new()
[void]$header.AppendLine('// Generated by fast/scripts/build_vmaf_vulkan.ps1 from fast/vulkan/shaders.')
[void]$header.AppendLine('#include <stdint.h>')
[void]$header.AppendLine('#include <stddef.h>')
[void]$header.AppendLine("#include `"shaders_enum.h`"`n")
# A slangc for each shader, as many at a time as the CPU has threads (one
# after the other, they took most of the build); each one's output is
# printed when it is collected, in the shaders' order. The images without a
# format: a decoder's pictures are views of 8 and 16 bits, not the 32 Slang
# would declare, and reading them as those is undefined.
$compiles = [ordered]@{}
foreach ($name in $shaders.Keys) {
    $file, $definitions = $shaders[$name]
    $arguments = @((Join-Path $source "shaders/$file.slang"), '-target', 'spirv', '-profile', 'spirv_1_3', '-entry', 'main',
                   '-stage', 'compute', '-O2', '-default-image-format-unknown', '-o',
                   (Join-Path $build "$name.spv")) + @($definitions | ForEach-Object { "-D$_" })
    $running = @($compiles.Values | Where-Object { -not $_.HasExited })
    if ($running.Count -ge [Environment]::ProcessorCount) { $running[0].WaitForExit() }
    $process = Start-Process -FilePath $slangc -ArgumentList ($arguments | ForEach-Object { "`"$_`"" }) -NoNewWindow -PassThru `
        -RedirectStandardOutput (Join-Path $build "$name.out") -RedirectStandardError (Join-Path $build "$name.err")
    $null = $process.Handle  # kept, or Windows PowerShell loses the exit code
    $compiles[$name] = $process
}
foreach ($name in $compiles.Keys) {
    $process = $compiles[$name]
    $process.WaitForExit()
    Get-Content (Join-Path $build "$name.out"), (Join-Path $build "$name.err") | ForEach-Object { Write-Host "$_" }
    if ($process.ExitCode -ne 0) { throw "Compiling the shader $name failed (exit code $($process.ExitCode))" }
}
foreach ($name in $shaders.Keys) {
    $file, $definitions = $shaders[$name]
    $spirv = Join-Path $build "$name.spv"
    $bytes = [System.IO.File]::ReadAllBytes($spirv)
    if ($definitions -contains 'NO_CONTRACTION=1') { $bytes = Add-NoContraction $bytes }
    $words = for ($i = 0; $i -lt $bytes.Length; $i += 4) { '0x{0:x8}' -f [System.BitConverter]::ToUInt32($bytes, $i) }
    [void]$header.AppendLine("static const uint32_t kSpirv_$name[] = {")
    for ($i = 0; $i -lt $words.Count; $i += 10) {
        [void]$header.AppendLine('    ' + (($words[$i..([Math]::Min($i + 9, $words.Count - 1))]) -join ', ') + ',')
    }
    [void]$header.AppendLine("};`n")
}
[void]$header.AppendLine('static const struct { const char *name; const uint32_t *code; size_t bytes; } kShaders[kShaderCount] = {')
foreach ($name in $shaders.Keys) { [void]$header.AppendLine("    { `"$name`", kSpirv_$name, sizeof kSpirv_$name },") }
[void]$header.AppendLine('};')
Set-Content -Path (Join-Path $build 'shaders_spv.h') -Encoding ascii -Value $header.ToString()
# The shaders' enumeration, which every part of the engine includes (the
# SPIR-V above only passes.cpp, so that the DLL holds it once).
$enumeration = [System.Text.StringBuilder]::new()
[void]$enumeration.AppendLine('// Generated by fast/scripts/build_vmaf_vulkan.ps1 from fast/vulkan/shaders.')
[void]$enumeration.AppendLine("#pragma once`n")
[void]$enumeration.AppendLine('enum {')
foreach ($name in $shaders.Keys) { [void]$enumeration.AppendLine("    kShader_$name,") }
[void]$enumeration.AppendLine("    kShaderCount`n};`n")
[void]$enumeration.AppendLine('// A shader''s name, as the list above gives it (passes.cpp).')
[void]$enumeration.AppendLine('const char *shader_name(int shader);')
Set-Content -Path (Join-Path $build 'shaders_enum.h') -Encoding ascii -Value $enumeration.ToString()

# The DLL. The Visual Studio environment is taken in a child cmd, so nothing
# of it stays in the caller's session.
$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
$visualStudio = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $visualStudio) { throw 'Visual Studio with the C++ tools was not found' }
New-Item -ItemType Directory -Path $outputDirectory -Force | Out-Null
# The commit it is built from, which vv_version() reports (package.ps1 checks
# it, as it does libvmaf's): build from a clean checkout of the commit released.
$commit = (git -C $repository rev-parse --short=8 HEAD).Trim()
if ($LASTEXITCODE -ne 0 -or -not $commit) { throw 'The commit being built could not be read (git rev-parse)' }
if (git -C $repository status --porcelain --untracked-files=no) { $commit += '-dirty' }
# SpEED's covariance kernels are libvmaf's own files, compiled as libvmaf's
# meson.build compiles them (/arch:AVX2, /arch:AVX512), so they round as its.
# The same bytes wherever the checkout and the work directory are: the
# compiler runs in the checkout, given the sources relative to it (assert
# keeps the path it was given), and /pathmap -- with
# /experimental:deterministic, without which cl ignores it -- rewrites the
# absolute paths it would keep otherwise (headers', and the source paths
# its names for anonymous namespaces are made from, which moved code).
$x86 = 'libvmaf\src\feature\x86'
$vulkanSource = 'fast\vulkan'
$deterministic = "/experimental:deterministic `"/pathmap:$([IO.Path]::GetFullPath($repository).TrimEnd('\'))=.`" " +
    "`"/pathmap:$([IO.Path]::GetFullPath($WorkDirectory).TrimEnd('\'))=work`""
# (and v1_speed_cov.c, their sums four at a time, so with the same flags).
# Every call compiles its files in parallel (/MP); a folder of objects for
# each /arch, as v1_speed_cov.c is compiled for both.
$kernels = @()
foreach ($arch in 'AVX2', 'AVX512') {
    $objects = Join-Path $build $arch.ToLowerInvariant()
    New-Item -ItemType Directory -Path $objects -Force | Out-Null
    $kernels += "cl /nologo /c /MP /O2 /MT /W3 /Brepro $deterministic /arch:$arch " +
        "`"$x86\speed_$($arch.ToLowerInvariant()).c`" `"$vulkanSource\v1_speed_cov.c`" /Fo`"$objects\\`""
    $kernels += "if errorlevel 1 exit /b 1"
}
# The engine: vmaf_vulkan.cpp (the C API) and the parts it is made of.
$compile = "cl /nologo /LD /MP /O2 /MT /EHsc /std:c++17 /W3 /wd4244 /wd4267 /wd4305 /wd4996 /Brepro $deterministic /DVV_COMMIT=\`"$commit\`" /I`"$build`" /I`"$(Join-Path $headers 'include')`" " +
    "`"$vulkanSource\*.cpp`" `"$vulkanSource\v1_host.c`" `"$vulkanSource\v1_speed.c`" " +
    "`"$build\avx2\speed_avx2.obj`" `"$build\avx512\speed_avx512.obj`" `"$build\avx2\v1_speed_cov.obj`" `"$build\avx512\v1_speed_cov.obj`" /Fo`"$build\\`" /Fe`"$output`" /link /Brepro /IMPLIB:`"$build\vmaf_vulkan.lib`""
$batch = Join-Path $build 'compile.bat'
Set-Content -Path $batch -Encoding ascii -Value (@(
    '@echo off',
    "set PATH=$(Split-Path $vswhere);%PATH%",
    "call `"$visualStudio\VC\Auxiliary\Build\vcvars64.bat`" >nul",
    "cd /d `"$repository`"") + $kernels + @($compile))
Invoke-Checked 'Compiling vmaf_vulkan.dll' { cmd /c $batch }

# The notice that ships with it: the shaders and the engine are a port of
# libvmaf's feature extractors.
$licenses = Join-Path $outputDirectory 'licenses'
if (Test-Path $licenses) { Remove-Item -Recurse -Force $licenses }  # made afresh
New-Item -ItemType Directory -Path $licenses -Force | Out-Null
Copy-Item (Join-Path $repository 'LICENSE') (Join-Path $licenses 'LICENSE.libvmaf.txt')
Remove-Item (Join-Path $outputDirectory 'vmaf_vulkan.lib'), (Join-Path $outputDirectory 'vmaf_vulkan.exp') -ErrorAction SilentlyContinue

$hash = (Get-FileHash $output -Algorithm SHA256).Hash.ToLowerInvariant()
Write-Host "VMAF for Vulkan ($commit): $output"
Write-Host "SHA-256 $hash, $((Get-Item $output).Length) bytes"
