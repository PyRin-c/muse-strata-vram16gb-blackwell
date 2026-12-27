<#
.SYNOPSIS
    Launch muse-strata-vram16gb-blackwell in 512K (524,288) context mode (Windows).
.DESCRIPTION
    Full-kit launcher defaulting to 512K context (more free VRAM headroom for desktop/multitasking while keeping 13/13 GPU KV zero-spill).
    Accepts all options supported by scripts\serve_core.ps1 (-Build, -Download, -DiskCacheDir, -Port, -Engine, -DryRun, etc.).
.EXAMPLE
    .\serve_512k.ps1 -Build -Download
    .\serve_512k.ps1
    .\serve_512k.ps1 -DiskCacheDir .\kv_cache -Port 8080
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
    & $Core -Ctx 524288 @args
}
exit $LASTEXITCODE
