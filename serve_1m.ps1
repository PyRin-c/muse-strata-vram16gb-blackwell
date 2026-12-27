<#
.SYNOPSIS
    Launch muse-strata-vram16gb-blackwell in 1M (1,048,576) context mode (Windows).
.DESCRIPTION
    Full-kit launcher defaulting to 1M context (13/13 Global NVFP4 KV layers on GPU, 0.0 MiB host spill).
    Accepts all options supported by scripts\serve_core.ps1 (-Build, -Download, -DiskCacheDir, -Port, -Engine, -DryRun, etc.).
.EXAMPLE
    .\serve_1m.ps1 -Build -Download
    .\serve_1m.ps1
    .\serve_1m.ps1 -DiskCacheDir .\kv_cache -Port 8080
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
