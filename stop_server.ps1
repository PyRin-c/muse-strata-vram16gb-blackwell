<#
.SYNOPSIS
    Gracefully stop ONLY this repository's Muse-Glimmer servers (Strata and llama-server).
.DESCRIPTION
    Strictly scopes process matching to this repository's root path so unrelated
    strata-glimmer / llama-server processes in other workspaces are never touched.
    Attempts clean /unload?wait=1 and graceful shutdown before falling back to forced termination.
.EXAMPLE
    .\stop_server.ps1
    .\stop_server.ps1 -TimeoutSec 30
#>
[CmdletBinding()]
param(
    [int]$TimeoutSec = 20
)

$ErrorActionPreference = "Continue"
$Root = (Resolve-Path $PSScriptRoot).Path.ToLowerInvariant()
$stoppedAny = $false

function Test-BelongsToRepo([string]$ExecutablePath, [string]$CommandLine) {
    $exe = if ($ExecutablePath) { $ExecutablePath.ToLowerInvariant() } else { "" }
    $cmd = if ($CommandLine) { $CommandLine.ToLowerInvariant() } else { "" }
    return ($exe.Contains($Root) -or $cmd.Contains($Root))
}

function Stop-ProcessGracefully([int]$PidToStop, [string]$Label, [int]$WaitSec) {
    $proc = Get-Process -Id $PidToStop -ErrorAction SilentlyContinue
    if (-not $proc) { return }
    Write-Host "[stop] Stopping $Label (PID=$PidToStop) gracefully..." -ForegroundColor Cyan
    # Soft taskkill without /F sends WM_CLOSE / console close without detaching caller's console
    Start-Process -FilePath "taskkill.exe" -ArgumentList @("/PID", "$PidToStop") -NoNewWindow -Wait -ErrorAction SilentlyContinue
    $exited = $false
    try { $exited = $proc.WaitForExit($WaitSec * 1000) } catch { $exited = $proc.HasExited }
    if (-not $exited) {
        Write-Host "[stop] $Label (PID=$PidToStop) did not exit within ${WaitSec}s; forcing stop." -ForegroundColor Yellow
        Start-Process -FilePath "taskkill.exe" -ArgumentList @("/PID", "$PidToStop", "/T", "/F") -NoNewWindow -Wait -ErrorAction SilentlyContinue
        if (-not $proc.HasExited) {
            Stop-Process -Id $PidToStop -Force -ErrorAction SilentlyContinue
        }
    } else {
        Write-Host "[stop] $Label (PID=$PidToStop) exited gracefully." -ForegroundColor Green
    }
}

# 1. Stop ONLY this repo's Strata HTTP server (call /unload?wait=1 first if port is detectable)
$strataPyProcs = @(Get-CimInstance Win32_Process -Filter "Name='python.exe'" -ErrorAction SilentlyContinue |
    Where-Object { ($_.CommandLine -like "*serve.server*--engine strata*") -and (Test-BelongsToRepo $_.ExecutablePath $_.CommandLine) })
foreach ($sp in $strataPyProcs) {
    if ($sp.CommandLine -match "--port\s+(\d+)") {
        $port = $Matches[1]
        $reqHost = "127.0.0.1"
        if ($sp.CommandLine -match "--host\s+(\S+)") {
            $parsedHost = $Matches[1].Trim('"').Trim("'")
            if ($parsedHost -and $parsedHost -ne "0.0.0.0" -and $parsedHost -ne "::") {
                $reqHost = $parsedHost
            }
        }
        try {
            Invoke-WebRequest -Uri "http://${reqHost}:${port}/unload?wait=1" -Method Post -UseBasicParsing -TimeoutSec 5 -ErrorAction SilentlyContinue | Out-Null
        } catch {}
    }
    Stop-ProcessGracefully -PidToStop $sp.ProcessId -Label "Strata HTTP server" -WaitSec $TimeoutSec
    $stoppedAny = $true
}

# 2. Stop any residual strata-glimmer belonging ONLY to this repo
$glimmerProcs = @(Get-CimInstance Win32_Process -Filter "Name='strata-glimmer.exe'" -ErrorAction SilentlyContinue |
    Where-Object { Test-BelongsToRepo $_.ExecutablePath $_.CommandLine })
foreach ($gp in $glimmerProcs) {
    Stop-ProcessGracefully -PidToStop $gp.ProcessId -Label "strata-glimmer" -WaitSec 5
    $stoppedAny = $true
}

# 3. Stop ONLY this repo's llama-server gracefully (to flush SSD prompt cache)
$llamaProcs = @(Get-CimInstance Win32_Process -Filter "Name='llama-server.exe'" -ErrorAction SilentlyContinue |
    Where-Object { Test-BelongsToRepo $_.ExecutablePath $_.CommandLine })
foreach ($lp in $llamaProcs) {
    Stop-ProcessGracefully -PidToStop $lp.ProcessId -Label "llama-server" -WaitSec $TimeoutSec
    $stoppedAny = $true
}

if (-not $stoppedAny) {
    Write-Host "[stop] No running Muse-Glimmer server found for repository: $Root" -ForegroundColor DarkGray
}
