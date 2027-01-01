<#
.SYNOPSIS
    Launch muse-strata-vram16gb-blackwell in 1M (1,048,576) context mode (Windows).
.DESCRIPTION
    Full-kit launcher defaulting to 1M context (13/13 Global nvfp4_v2 KV layers on GPU, 0.0 MiB host spill, DFlash-2 + Suffix + CPU Vision + SSD cache).
    Accepts all options supported by scripts\serve_core.ps1 (-Build, -Download, -Kv, -DiskCacheDir, -Port, -Engine, -DryRun, etc.).
.EXAMPLE
    .\serve_1m.ps1 -Build -Download
    .\serve_1m.ps1
    .\serve_1m.ps1 -NoNvfp4Attn  # Disable native NVFP4 prefill (default on for supported SM120 configurations)
    .\serve_1m.ps1 -NoDiskCache -Port 8080
#>
$ErrorActionPreference = "Stop"
$Core = Join-Path $PSScriptRoot "scripts\serve_core.ps1"

$hasCtx = $false
foreach ($a in $args) {
    if ($a -is [string] -and $a -match '^-Ctx(:|$)') {
        $hasCtx = $true
        break
    }
}

if ($hasCtx) {
    & $Core @args
} else {
    & $Core -Ctx 1048576 @args
}
exit $LASTEXITCODE
