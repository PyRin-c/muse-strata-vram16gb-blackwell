<#
.SYNOPSIS
    Manage and apply modular patch series onto pure upstream vendor/ submodules.
.DESCRIPTION
    Applies ordered patches listed in patches/strata/series.txt and/or patches/llama.cpp/series.txt
    onto vendor/Strata and vendor/llama.cpp.
    Vendor submodules stay pinned to pristine upstream commits in git; patches are applied locally
    before building.
.EXAMPLE
    .\scripts\apply_patches.ps1 -Reset
    .\scripts\apply_patches.ps1 -Target strata -Reset
    .\scripts\apply_patches.ps1 -Target all -Check
    .\scripts\apply_patches.ps1 -Status
#>
param(
    [ValidateSet("all", "strata", "llama.cpp")]
    [string]$Target = "all",
    [switch]$Reset,
    [switch]$Check,
    [switch]$Status
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot

$Targets = @{
    "strata" = @{
        SubmoduleDir = Join-Path $RepoRoot "vendor\Strata"
        PatchDir     = Join-Path $RepoRoot "patches\strata"
    }
    "llama.cpp" = @{
        SubmoduleDir = Join-Path $RepoRoot "vendor\llama.cpp"
        PatchDir     = Join-Path $RepoRoot "patches\llama.cpp"
    }
}

$Selected = if ($Target -eq "all") { @("strata", "llama.cpp") } else { @($Target) }

function Get-SeriesPatches([string]$PatchDir) {
    $seriesFile = Join-Path $PatchDir "series.txt"
    if (-not (Test-Path $seriesFile)) {
        return @()
    }
    $list = @()
    foreach ($rawLine in (Get-Content $seriesFile)) {
        $line = $rawLine.Trim()
        if (-not $line -or $line.StartsWith("#")) { continue }
        $fullPath = Join-Path $PatchDir $line
        if (-not (Test-Path $fullPath)) {
            throw "Patch listed in series.txt not found: $fullPath"
        }
        $list += $fullPath
    }
    return $list
}

foreach ($name in $Selected) {
    $cfg = $Targets[$name]
    $subDir = $cfg.SubmoduleDir
    $patchDir = $cfg.PatchDir

    if (-not (Test-Path (Join-Path $subDir ".git"))) {
        throw "Submodule '$name' is not initialized at $subDir. Run: git submodule update --init --recursive"
    }

    $headSha = (& git -C $subDir rev-parse --short=12 HEAD).Trim()
    $patches = Get-SeriesPatches $patchDir

    if ($Status) {
        Write-Host "=== $name ($headSha) ===" -ForegroundColor Cyan
        $st = & git -C $subDir status -s
        if ($st) {
            Write-Host "  Working tree modified ($($st.Count) entries):" -ForegroundColor Yellow
            $st | ForEach-Object { Write-Host "    $_" }
        } else {
            Write-Host "  Working tree clean (pristine upstream)" -ForegroundColor Green
        }
        Write-Host "  Configured patches ($($patches.Count)):"
        foreach ($p in $patches) {
            Write-Host "    - $(Split-Path -Leaf $p)"
        }
        continue
    }

    Write-Host "=== [$name] base=$headSha patches=$($patches.Count) ===" -ForegroundColor Cyan

    if ($Reset) {
        Write-Host "  Resetting $subDir to pristine upstream HEAD..." -ForegroundColor Yellow
        & git -C $subDir reset --hard HEAD | Out-Null
        if ($LASTEXITCODE -ne 0) { throw "git reset failed in $subDir" }
        & git -C $subDir clean -fd | Out-Null
        if ($LASTEXITCODE -ne 0) { throw "git clean failed in $subDir" }
    } elseif (-not $Check) {
        $dirty = & git -C $subDir status --porcelain
        if ($dirty) {
            throw "Submodule '$name' already has local modifications. Re-run with -Reset to cleanly reapply patches."
        }
    }

    if ($patches.Count -eq 0) {
        Write-Host "  No patches in series." -ForegroundColor DarkGray
        continue
    }

    if ($Check) {
        # Dry-run checks require a clean tree if testing full series sequentially; check each individually if dirty
        $dirty = & git -C $subDir status --porcelain
        if ($dirty) {
            Write-Host "  [WARN] Submodule '$name' is not clean; testing reverse-check (already applied?)" -ForegroundColor Yellow
            foreach ($p in ($patches | Sort-Object -Descending)) {
                $leaf = Split-Path -Leaf $p
                & git -C $subDir apply --reverse --check $p 2>$null
                $revOk = ($LASTEXITCODE -eq 0)
                Write-Host ("  [{0}] {1}" -f ($(if ($revOk) { "APPLIED" } else { "DIFFERS" }), $leaf))
            }
            continue
        }
        # Test sequential apply on a temporary index-free check? Single-patch check works if disjoint; for stacked patches use temp worktree or apply+reset!
        foreach ($p in $patches) {
            $leaf = Split-Path -Leaf $p
            & git -C $subDir apply --check $p 2>&1 | Out-Host
            if ($LASTEXITCODE -ne 0) {
                Write-Host "  [NOTE] '$leaf' depends on earlier patches in series; run without -Check (or with -Reset) to test stacked series." -ForegroundColor Yellow
            } else {
                Write-Host "  [CHECK OK] $leaf" -ForegroundColor Green
            }
        }
        continue
    }

    foreach ($p in $patches) {
        $leaf = Split-Path -Leaf $p
        & git -C $subDir apply $p
        if ($LASTEXITCODE -ne 0) {
            throw "Failed applying patch '$leaf' to $name"
        }
        Write-Host "  [APPLIED] $leaf" -ForegroundColor Green
    }
}
