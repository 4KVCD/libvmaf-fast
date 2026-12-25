# Builds VMAF's features for any GPU with Vulkan (vmaf_vulkan.dll) from
# fast/vulkan: the compute shaders are compiled to SPIR-V with Slang and
# embedded in the DLL.
#
# MSVC with the static C runtime, as build_libvmaf_cuda.ps1 builds libvmaf:
# the DLL turns the GPU's sums into feature scores with the same powf(),
# pow() and log2() as libvmaf does, and needs only Windows and a Vulkan
# driver (vulkan-1.dll is loaded when first used).
#
# Needs git, Visual Studio 2022 Build Tools (C++) and Ninja, which their
# CMake tools bring (see Find-Ninja). Slang is downloaded.
#
# A build after a change builds only what the change reaches. A DLL to be
# released is built with -Clean.
param(
    [string]$SlangVersion = '',
    [string]$SlangSha256 = '',
    [string]$VulkanHeadersCommit = '',
    [string]$WorkDirectory = (Join-Path $env:TEMP 'vmaf-vulkan-build'),  # Slang and the headers, for every checkout
    [string]$OutputDirectory = '',  # default: fast/dist/vmaf_vulkan
    [string]$Python = 'python',  # one with Ninja (pip install ninja), where there is no other
    [switch]$Clean  # builds everything anew, in an emptied build folder
)
$ErrorActionPreference = 'Stop'
$repository = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
$source = Join-Path $repository 'fast/vulkan'
$outputDirectory = if ($OutputDirectory) { $OutputDirectory } else { Join-Path $repository 'fast/dist/vmaf_vulkan' }
$output = Join-Path $outputDirectory 'vmaf_vulkan.dll'

# Single source of truth for Slang/Vulkan-Headers pins and the ordered shader
# table (kShader_* enumeration in shaders_enum.h): fast/scripts/shaders.json.
$manifest = Get-Content -Raw -LiteralPath (Join-Path $PSScriptRoot 'shaders.json') | ConvertFrom-Json
if (-not $SlangVersion) { $SlangVersion = [string]$manifest.slang_version }
if (-not $SlangSha256) { $SlangSha256 = [string]$manifest.slang_sha256_windows }
if (-not $VulkanHeadersCommit) { $VulkanHeadersCommit = [string]$manifest.vulkan_headers_commit }
$shaders = [ordered]@{}
foreach ($entry in $manifest.shaders) {
    $shaders[[string]$entry.name] = @([string]$entry.file) + @($entry.defines | ForEach-Object { [string]$_ })
}

function Invoke-Checked([string]$what, [scriptblock]$command) {
    $previous = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try { & $command 2>&1 | ForEach-Object { Write-Host "$_" } }
    finally { $ErrorActionPreference = $previous }
    if ($LASTEXITCODE -ne 0) { throw "$what failed (exit code $LASTEXITCODE)" }
}

# Makes $Folder with $Make, which is given another folder to fill: renamed
# when it is whole, so that a download cut short, or another checkout's build
# doing the same, never leaves half of it there.
function New-WholeFolder([string]$Folder, [scriptblock]$Make) {
    if (Test-Path -LiteralPath $Folder) { return }
    $partial = "$Folder.partial-$PID"
    try {
        & $Make $partial
        if (-not (Test-Path -LiteralPath $Folder)) { Move-Item -LiteralPath $partial -Destination $Folder }
    } finally {
        if (Test-Path -LiteralPath $partial) { Remove-Item -LiteralPath $partial -Recurse -Force }
    }
}

# Ninja: Visual Studio's (its CMake tools bring one), one on the PATH, or the
# Python's that builds libvmaf (README.md).
function Find-Ninja([string]$VisualStudio) {
    $own = Join-Path $VisualStudio 'Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja\ninja.exe'
    if (Test-Path -LiteralPath $own) { return $own }
    $onPath = Get-Command ninja.exe -ErrorAction SilentlyContinue
    if ($onPath) { return $onPath.Source }
    if (Get-Command $Python -ErrorAction SilentlyContinue) {
        $ErrorActionPreference = 'Continue'  # (a Python without it says so on stderr)
        $found = & $Python -c "import ninja, os; print(os.path.join(ninja.BIN_DIR, 'ninja.exe'))" 2>$null
        if ($LASTEXITCODE -eq 0 -and $found) { return $found }
    }
    throw 'Ninja was not found: winget install Ninja-build.Ninja (or pip install ninja, and -Python <that Python>)'
}

New-Item -ItemType Directory -Path $WorkDirectory -Force | Out-Null

# Slang, the shader compiler, and the Vulkan headers: in the work directory,
# for every checkout's build.
$slang = Join-Path $WorkDirectory "slang-$SlangVersion"
$slangc = Join-Path $slang 'bin/slangc.exe'
if ((Test-Path $slang) -and -not (Test-Path $slangc)) { Remove-Item -Recurse -Force $slang }
New-WholeFolder $slang {
    param($folder)
    $archive = "$folder.zip"
    $url = "https://github.com/shader-slang/slang/releases/download/v$SlangVersion/slang-$SlangVersion-windows-x86_64.zip"
    $ProgressPreference = 'SilentlyContinue'  # (the progress bar slows Windows PowerShell's downloads)
    try {
        Invoke-WebRequest -Uri $url -OutFile $archive -UseBasicParsing
        $hash = (Get-FileHash $archive -Algorithm SHA256).Hash.ToLowerInvariant()
        if ($SlangSha256 -and $hash -ne $SlangSha256) { throw "Slang $SlangVersion has SHA-256 $hash, expected $SlangSha256" }
        New-Item -ItemType Directory -Path $folder | Out-Null
        # Windows' own tar, 30 times faster than Expand-Archive (Git's, first on the PATH in Git Bash, takes C: for a computer).
        Invoke-Checked 'Unpacking Slang' { & "$env:SystemRoot\System32\tar.exe" -xf $archive -C $folder }
    } finally {
        if (Test-Path $archive) { Remove-Item -Force $archive }
    }
}
$headers = Join-Path $WorkDirectory "Vulkan-Headers-$($VulkanHeadersCommit.Substring(0, 12))"
New-WholeFolder $headers {
    param($folder)
    Invoke-Checked 'Cloning Vulkan-Headers' {
        git clone --quiet --filter=blob:none --no-checkout https://github.com/KhronosGroup/Vulkan-Headers.git $folder
    }
    Invoke-Checked 'Checking out Vulkan-Headers' {
        git -C $folder -c advice.detachedHead=false checkout --quiet $VulkanHeadersCommit
    }
}

# The build folder, the checkout's own (git ignores build/): two checkouts
# can be built at once.
$buildPath = 'fast\build\vmaf_vulkan'
$build = Join-Path $repository $buildPath

# What is built from what, for Ninja: it builds again only what a change
# reaches (a shader, a file it includes, its definitions, a compiler option),
# as many at a time as the CPU has threads. It runs in the checkout, and every
# path is relative to it, as Ninja takes cl's included files down: a generated
# header under its full path would be another file to it, and what includes
# it would be compiled one build late.

# The commit it is built from, which vv_version() reports (package.ps1 checks
# it, as it does libvmaf's): build from a clean checkout of the commit released.
$commit = (git -C $repository rev-parse --short=8 HEAD).Trim()
if ($LASTEXITCODE -ne 0 -or -not $commit) { throw 'The commit being built could not be read (git rev-parse)' }
if (git -C $repository status --porcelain --untracked-files=no) { $commit += '-dirty' }

# The same bytes wherever the checkout and the work directory are: the
# compiler runs in the checkout, given the sources relative to it (assert
# keeps the path it was given), and /pathmap -- with
# /experimental:deterministic, without which cl ignores it -- rewrites the
# absolute paths it would keep otherwise (headers', and the source paths
# its names for anonymous namespaces are made from, which moved code).
$deterministic = "/Brepro /experimental:deterministic `"/pathmap:$([IO.Path]::GetFullPath($repository).TrimEnd('\'))=.`" " +
    "`"/pathmap:$([IO.Path]::GetFullPath($WorkDirectory).TrimEnd('\'))=work`""
$engineFlags = "/O2 /MT /EHsc /std:c++17 /W3 /wd4244 /wd4267 /wd4305 /wd4996 $deterministic /I$buildPath /I`"$(Join-Path $headers 'include')`""

$generated = "$buildPath\shaders_spv.h $buildPath\shaders_enum.h"

# (The images without a format: a decoder's pictures are views of 8 and 16
# bits, not the 32 Slang would declare, and reading them as those is undefined.)
$graph = @(
    "builddir = $buildPath",
    "include $buildPath\tools.ninja",  # (written by compile.bat)
    'rule shader',
    "  command = `"$slangc`" `$in -target spirv -profile spirv_1_3 -entry main -stage compute -O2 -default-image-format-unknown -o `$out -depfile `$out.d `$definitions",
    '  description = $in $definitions',
    '  depfile = $out.d',
    '  deps = gcc',
    'rule compile',
    '  command = cl /nologo /showIncludes $flags /c $in /Fo$out',
    '  description = $in',
    '  deps = msvc',
    'rule program',
    "  command = cl /nologo /O2 /EHsc /std:c++17 `$in /Fo`$out.obj /Fe`$out",
    '  description = $in',
    'rule embed',
    "  command = $buildPath\embed_shaders.exe $buildPath\shaders.txt $buildPath $generated",
    '  description = shaders_spv.h',
    "  rspfile = $buildPath\shaders.txt",
    '  rspfile_content = $shaders',
    '  restat = 1',  # (a header left as it was makes nothing after it)
    'rule library',
    "  command = cl /nologo /LD /MT $deterministic `$in /Fe`$out /link /Brepro /IMPLIB:$buildPath\vmaf_vulkan.lib",
    '  description = vmaf_vulkan.dll')
$modules = foreach ($name in $shaders.Keys) {
    $file, $definitions = $shaders[$name]
    $module = "$buildPath\$name.spv"
    $graph += "build ${module}: shader fast\vulkan\shaders\$file.slang"
    $graph += "  definitions = $(($definitions | ForEach-Object { "-D$_" }) -join ' ')"
    $module
}
$graph += "build $buildPath\embed_shaders.exe: program fast\scripts\embed_shaders.cpp"
$graph += "build ${generated}: embed $modules | $buildPath\embed_shaders.exe"
$graph += "  shaders = $($shaders.Keys | ForEach-Object {
    if ($shaders[$_] -contains 'NO_CONTRACTION=1') { "${_}:NO_CONTRACTION" } else { $_ } })"

# The engine: c_api.cpp (the C API) and the parts it is made of. Only
# c_api.cpp is given the commit, so that a new one compiles it alone.
$objects = @()
$parts = @(Get-ChildItem (Join-Path $source '*.cpp') | ForEach-Object Name) + 'v1_host.c', 'v1_speed.c'
foreach ($part in $parts) {
    $object = "$buildPath\$([IO.Path]::ChangeExtension($part, '.obj'))"
    $graph += "build ${object}: compile fast\vulkan\$part || $generated"
    $graph += "  flags = $engineFlags" + $(if ($part -eq 'c_api.cpp') { " /DVV_COMMIT=\`"$commit\`"" })
    $objects += $object
}
# SpEED's covariance kernels are libvmaf's own files, compiled as libvmaf's
# meson.build compiles them (/arch:AVX2, /arch:AVX512), so they round as its
# (and v1_speed_cov.c, their sums four at a time, so with the same flags); a
# folder of objects for each /arch, as v1_speed_cov.c is compiled for both.
foreach ($part in 'libvmaf\src\feature\x86\speed_{0}.c', 'fast\vulkan\v1_speed_cov.c') {
    foreach ($arch in 'avx2', 'avx512') {
        $file = $part -f $arch
        $object = "$buildPath\$arch\$([IO.Path]::GetFileNameWithoutExtension($file)).obj"
        $graph += "build ${object}: compile $file"
        $graph += "  flags = /O2 /MT /W3 $deterministic /arch:$($arch.ToUpperInvariant())"
        $objects += $object
    }
}
$graph += "build $buildPath\vmaf_vulkan.dll: library $objects"

# The Visual Studio environment is taken in a child cmd, so nothing of it
# stays in the caller's session.
$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
$visualStudio = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $visualStudio) { throw 'Visual Studio with the C++ tools was not found' }
$ninja = Find-Ninja $visualStudio
$batch = @(
    '@echo off',
    "set PATH=$(Split-Path $vswhere);%PATH%",
    "call `"$visualStudio\VC\Auxiliary\Build\vcvars64.bat`" >nul",
    "cd /d `"$build`"",
    # Another compiler or Windows SDK: Ninja's records go, and all is built again.
    '(where cl & cl 2>&1 & set INCLUDE & set LIB) > tools.new',
    'fc /b tools.new tools.txt >nul 2>&1 || (del .ninja_log .ninja_deps 2>nul & copy /y tools.new tools.txt >nul)',
    # What cl puts before an included file's name, in its language ("Note: including file:"): how Ninja finds them.
    "for /f `"tokens=1,2 delims=:`" %%a in ('cl /nologo /showIncludes /c probe.c ^| findstr /i stddef.h') do echo msvc_deps_prefix = %%a:%%b:> tools.ninja",
    "cd /d `"$repository`"",
    "`"$ninja`" -f $buildPath\build.ninja")

# One build of a checkout at a time: Ninja does not look whether another runs.
New-Item -ItemType Directory -Path $build -Force | Out-Null
try { $lock = [IO.File]::Open("$build.lock", 'OpenOrCreate', 'ReadWrite', 'None') }
catch [IO.IOException] { throw "Another build of this checkout is running ($build)" }
try {
    if ($Clean) { Get-ChildItem -LiteralPath $build -Force | Remove-Item -Recurse -Force }
    [IO.File]::WriteAllLines("$build\build.ninja", [string[]]$graph)
    [IO.File]::WriteAllLines("$build\probe.c", [string[]]'#include <stddef.h>')
    [IO.File]::WriteAllLines("$build\compile.bat", [string[]]$batch)
    Invoke-Checked 'Building vmaf_vulkan.dll' { cmd /c (Join-Path $build 'compile.bat') }
    New-Item -ItemType Directory -Path $outputDirectory -Force | Out-Null
    Copy-Item -LiteralPath (Join-Path $build 'vmaf_vulkan.dll') -Destination $output
} finally {
    $lock.Dispose()
}

# The notice that ships with it: the shaders and the engine are a port of
# libvmaf's feature extractors.
$licenses = Join-Path $outputDirectory 'licenses'
if (Test-Path $licenses) { Remove-Item -Recurse -Force $licenses }  # made afresh
New-Item -ItemType Directory -Path $licenses -Force | Out-Null
Copy-Item (Join-Path $repository 'LICENSE') (Join-Path $licenses 'LICENSE.libvmaf.txt')

$hash = (Get-FileHash $output -Algorithm SHA256).Hash.ToLowerInvariant()
Write-Host "VMAF for Vulkan ($commit): $output"
Write-Host "SHA-256 $hash, $((Get-Item $output).Length) bytes"
