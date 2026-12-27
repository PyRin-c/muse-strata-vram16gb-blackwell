<#
.SYNOPSIS
    Build patched llama.cpp natively on Windows (CUDA, out-of-tree under build/llama.cpp/).
.DESCRIPTION
    Builds `vendor/llama.cpp` with CUDA + FlashAttention + CUDA Graphs + SWA KV cache type patch
    into `build/llama.cpp/bin/Release/`.
.EXAMPLE
    .\scripts\build_llama.ps1 -ApplyPatches
    .\scripts\build_llama.ps1 -Targets @("llama-server","llama-quantize","llama-imatrix","llama-perplexity")
#>
param(
    [string]$CudaArchs = "120",
    [string]$Generator = "Visual Studio 17 2022",
    [string]$CudaRoot = "",
    [string[]]$Targets = @("llama-server", "llama-quantize", "llama-imatrix", "llama-perplexity", "llama-bench"),
    [switch]$ApplyPatches,
    [switch]$Clean
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$LlamaDir = Join-Path $RepoRoot "vendor\llama.cpp"
$BuildDir = Join-Path $RepoRoot "build\llama.cpp"

if ($ApplyPatches) {
    & (Join-Path $PSScriptRoot "apply_patches.ps1") -Target llama.cpp -Reset
    if ($LASTEXITCODE -ne 0) { throw "apply_patches.ps1 failed" }
}

if (-not (Test-Path (Join-Path $LlamaDir "CMakeLists.txt"))) {
    throw "llama.cpp source not found at $LlamaDir. Run: git submodule update --init --recursive"
}

$CommitSha = (& git -C $LlamaDir rev-parse --short=12 HEAD).Trim()
Write-Host "[build_llama] llama.cpp upstream base: $CommitSha (arch=$CudaArchs)" -ForegroundColor Green

if ($Clean -and (Test-Path $BuildDir)) {
    Write-Host "[build_llama] Cleaning $BuildDir ..." -ForegroundColor Yellow
    Remove-Item -Recurse -Force $BuildDir
}

$CmakeArgs = @(
    "-S", $LlamaDir,
    "-B", $BuildDir,
    "-G", $Generator,
    "-A", "x64",
    "-DGGML_CUDA=ON",
    "-DGGML_CUDA_FA=ON",
    "-DGGML_CUDA_FA_ALL_QUANTS=OFF",
    "-DGGML_CUDA_FA_QUANTS=f16-f16;bf16-bf16;q4_0-q4_0;q8_0-q8_0;q4_1-q4_1",
    "-DGGML_CUDA_GRAPHS=ON",
    "-DGGML_CUDA_COMPRESSION_MODE=size",
    "-DCMAKE_CUDA_ARCHITECTURES=$CudaArchs",
    "-DLLAMA_BUILD_TESTS=OFF"
)

if ($CudaRoot) {
    $CudaRootPosix = $CudaRoot.Replace('\', '/')
    $CmakeArgs += @(
        "-DCUDAToolkit_ROOT=$CudaRootPosix",
        "-DCMAKE_CUDA_COMPILER=$CudaRootPosix/bin/nvcc.exe"
    )
}

Write-Host "[build_llama] Configuring CMake ..." -ForegroundColor Cyan
& cmake @CmakeArgs
if ($LASTEXITCODE -ne 0) { throw "CMake configure failed ($LASTEXITCODE)" }

Write-Host "[build_llama] Building targets: $($Targets -join ', ') ..." -ForegroundColor Cyan
$BuildTmp = Join-Path $BuildDir ".tmp"
New-Item -ItemType Directory -Force -Path $BuildTmp | Out-Null
$PrevTemp = $env:TEMP
$PrevTmp = $env:TMP
$env:TEMP = $BuildTmp
$env:TMP = $BuildTmp
try {
    & cmake --build $BuildDir --config Release --target @Targets --parallel
    if ($LASTEXITCODE -ne 0) { throw "CMake build failed ($LASTEXITCODE)" }
} finally {
    $env:TEMP = $PrevTemp
    $env:TMP = $PrevTmp
    Remove-Item -Recurse -Force -ErrorAction SilentlyContinue $BuildTmp
}

$ServerExe = Join-Path $BuildDir "bin\Release\llama-server.exe"
if (Test-Path $ServerExe) {
    $swaHelp = (& $ServerExe --help 2>&1 | Select-String "cache-type-k-swa")
    if ($swaHelp) {
        Write-Host "[build_llama] Verified --cache-type-k-swa support in $ServerExe" -ForegroundColor Green
    } else {
        Write-Host "[build_llama] [WARN] --cache-type-k-swa not found in --help output" -ForegroundColor Yellow
    }
}

Write-Host "[build_llama] Build succeeded: $BuildDir\bin\Release" -ForegroundColor Green
