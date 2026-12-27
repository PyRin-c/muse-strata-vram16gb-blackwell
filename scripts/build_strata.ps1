<#
.SYNOPSIS
    Build patched strata-glimmer natively on Windows (CUDA, out-of-tree under build/strata/).
.DESCRIPTION
    Builds `vendor/Strata/engine/src/glimmer` into `build/strata/Release/strata-glimmer.exe`.
    Defaults to Blackwell `sm_120a` (RTX 5080 / RTX 5090). Use -Portable for release builds.
.EXAMPLE
    .\scripts\build_strata.ps1 -ApplyPatches
    .\scripts\build_strata.ps1 -CudaArchs "120a" -Portable -Clean
#>
param(
    [string]$CudaArchs = "120a",
    [string]$Generator = "Visual Studio 17 2022",
    [string]$CudaRoot = "",
    [switch]$ApplyPatches,
    [switch]$Portable,
    [switch]$BuildTests,
    [switch]$Clean
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$StrataDir = Join-Path $RepoRoot "vendor\Strata"
$SrcDir = Join-Path $StrataDir "engine\src\glimmer"
$BuildDir = Join-Path $RepoRoot "build\strata"
$ExePath = Join-Path $BuildDir "Release\strata-glimmer.exe"

if ($ApplyPatches) {
    & (Join-Path $PSScriptRoot "apply_patches.ps1") -Target strata -Reset
    if ($LASTEXITCODE -ne 0) { throw "apply_patches.ps1 failed" }
}

if (-not (Test-Path (Join-Path $SrcDir "CMakeLists.txt"))) {
    throw "Strata source not found at $SrcDir. Run: git submodule update --init --recursive"
}

$CommitSha = (& git -C $StrataDir rev-parse --short=12 HEAD).Trim()
Write-Host "[build_strata] Strata upstream base: $CommitSha (arch=$CudaArchs, portable=$Portable)" -ForegroundColor Green

if ($Clean -and (Test-Path $BuildDir)) {
    Write-Host "[build_strata] Cleaning $BuildDir ..." -ForegroundColor Yellow
    Remove-Item -Recurse -Force $BuildDir
}

$CmakeArgs = @(
    "-S", $SrcDir,
    "-B", $BuildDir,
    "-G", $Generator,
    "-A", "x64",
    "-DCMAKE_CUDA_ARCHITECTURES=$CudaArchs",
    "-DSTRATA_BUILD_TESTS=$(if ($BuildTests) { 'ON' } else { 'OFF' })"
)

if ($Portable) {
    $CmakeArgs += "-DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreaded"
}

if ($CudaRoot) {
    $CudaRootPosix = $CudaRoot.Replace('\', '/')
    $CmakeArgs += @(
        "-DCUDAToolkit_ROOT=$CudaRootPosix",
        "-DCMAKE_CUDA_COMPILER=$CudaRootPosix/bin/nvcc.exe"
    )
}

Write-Host "[build_strata] Configuring CMake ..." -ForegroundColor Cyan
& cmake @CmakeArgs
if ($LASTEXITCODE -ne 0) { throw "CMake configure failed ($LASTEXITCODE)" }

Write-Host "[build_strata] Building strata-glimmer (Release) ..." -ForegroundColor Cyan
$BuildTmp = Join-Path $BuildDir ".tmp"
New-Item -ItemType Directory -Force -Path $BuildTmp | Out-Null
$PrevTemp = $env:TEMP
$PrevTmp = $env:TMP
$env:TEMP = $BuildTmp
$env:TMP = $BuildTmp
try {
    & cmake --build $BuildDir --config Release --target strata-glimmer --parallel
    if ($LASTEXITCODE -ne 0) { throw "CMake build failed ($LASTEXITCODE)" }
} finally {
    $env:TEMP = $PrevTemp
    $env:TMP = $PrevTmp
    Remove-Item -Recurse -Force -ErrorAction SilentlyContinue $BuildTmp
}

if (-not (Test-Path $ExePath)) {
    throw "Expected binary not found: $ExePath"
}

$VerOut = (& $ExePath --version) -join "`n"
if ($LASTEXITCODE -ne 0) {
    throw "Built binary failed --version check ($LASTEXITCODE)"
}

Write-Host "[build_strata] Build succeeded: $ExePath" -ForegroundColor Green
Write-Host "[build_strata] Version: $VerOut (base $CommitSha, arch=$CudaArchs)" -ForegroundColor Green
