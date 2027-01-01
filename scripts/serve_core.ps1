<#
.SYNOPSIS
    Full-kit Windows launcher for muse-strata-vram16gb-blackwell.
.DESCRIPTION
    One-command workflow for RTX 5080 (Blackwell sm_120a, 16 GB VRAM) and PyRin/muse-glimmer-1.5-pyrin-custom-v9:
      1. Optionally applies patches and builds strata-glimmer (or llama-server) (-Build)
      2. Optionally downloads the companion V9 GGUF, bundled Q8_0 mmproj, and official Meta DFlash-2 drafter (-Download)
      3. Automatically prepares a local Python .venv for Strata's OpenAI/Anthropic HTTP server if needed
      4. Launches the OpenAI-compatible (+ Anthropic /v1/messages & Web Chat UI) server at http://127.0.0.1:8080
.EXAMPLE
    .\serve_1m.ps1 -Build -Download
    .\serve_512k.ps1 -Build -Download
    .\serve_1m.ps1
    .\serve_1m.ps1 -NoDiskCache -Port 8080
    .\serve_1m.ps1 -Engine llama -Ctx 262144
    .\serve_1m.ps1 -NoDraft
#>
[CmdletBinding()]
param(
    [ValidateSet("strata", "llama")]
    [string]$Engine = "strata",
    [string]$StrataExe = "",

    [string]$ModelsDir = "",
    [string]$ModelPath = "",
    [string]$MmprojPath = "",
    [string]$DraftPath = "",

    [string]$HostAddr = "127.0.0.1",
    [int]$Port = 8080,
    [int]$Ctx = 0,
    [ValidateSet("auto", "nvfp4", "nvfp4_v2", "q4_1", "q4_0", "q5_0", "q8_0", "fp16")]
    [string]$Kv = "auto",
    [int]$PrefillChunk = 0,
    [int]$Parallel = 1,
    [ValidateSet("", "pastree", "chain")]
    [string]$DraftTree = "",

    [ValidateSet("low", "medium", "high", "xhigh")]
    [string]$ReasoningEffort = "xhigh",

    [string]$DiskCacheDir = "",
    [int]$DiskCacheMaxMiB = 10240,
    [int]$DiskCacheMinTokens = 1024,
    [int]$CacheRetentionDays = 7,
    [int]$RamCacheMiB = 16384,

    [string]$CudaArchs = "",
    [string]$CudaRoot = "",
    [string]$PythonExe = "",

    [switch]$Build,
    [switch]$Portable,
    [switch]$Download,
    [switch]$NoDiskCache,
    [switch]$NoVision,
    [switch]$NoDraft,
    [switch]$NoSuffix,
    [switch]$NoElastic,
    [switch]$NoSm120Opt,
    [switch]$NoNvfp4Attn,
    [switch]$RawEngine,
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"

$RepoRoot     = Split-Path -Parent $PSScriptRoot
$BuildDir     = Join-Path $RepoRoot "build"
$ModelsRoot   = if ($ModelsDir) { $ModelsDir } else { Join-Path $RepoRoot "models" }
$HfModelRepo  = "PyRin/muse-glimmer-1.5-pyrin-custom-v9"
$HfDraftRepo  = "meta-models/Muse-Glimmer-1.5-30B-GGUF"

$DefaultModelFile  = "muse-glimmer-1.5-pyrin-custom-v9.gguf"
$DefaultMmprojFile = "mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf"
$DefaultDraftFile  = "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"

if ($Ctx -le 0) {
    $Ctx = if ($Engine -eq "strata") { 1048576 } else { 262144 }
}
$ResolvedKv = if ($Kv -ne "auto") {
    $Kv
} elseif ($Ctx -gt 524288) {
    "nvfp4_v2"
} else {
    "nvfp4"
}
if ($PrefillChunk -le 0) {
    $PrefillChunk = if ($Ctx -gt 524288) { 512 } else { 1024 }
}
if (-not $CudaArchs) {
    $CudaArchs = if ($Engine -eq "strata") { "120a" } else { "120" }
}

function Resolve-AbsPath([string]$PathValue) {
    if (-not $PathValue) { return "" }
    if ([System.IO.Path]::IsPathRooted($PathValue)) { return $PathValue }
    return [System.IO.Path]::GetFullPath((Join-Path $RepoRoot $PathValue))
}

function Invoke-HfDownload([string]$RepoId, [string[]]$Files, [string]$DestDir) {
    New-Item -ItemType Directory -Force -Path $DestDir | Out-Null
    $missing = @()
    foreach ($f in $Files) {
        if (-not (Test-Path (Join-Path $DestDir $f))) {
            $missing += $f
        }
    }
    if ($missing.Count -eq 0) {
        Write-Host "[download] Already present in $DestDir : $($Files -join ', ')" -ForegroundColor DarkGray
        return
    }

    Write-Host "[download] Fetching from $RepoId : $($missing -join ', ')" -ForegroundColor Cyan
    $hfCmd = Get-Command "hf" -ErrorAction SilentlyContinue
    if ($hfCmd) {
        & $hfCmd.Source download $RepoId @missing --local-dir $DestDir
        if ($LASTEXITCODE -ne 0) { throw "hf download failed for $RepoId ($LASTEXITCODE)" }
        return
    }
    $uvxCmd = Get-Command "uvx" -ErrorAction SilentlyContinue
    if ($uvxCmd) {
        & $uvxCmd.Source --from huggingface_hub hf download $RepoId @missing --local-dir $DestDir
        if ($LASTEXITCODE -ne 0) { throw "uvx hf download failed for $RepoId ($LASTEXITCODE)" }
        return
    }
    $hfCli = Get-Command "huggingface-cli" -ErrorAction SilentlyContinue
    if ($hfCli) {
        & $hfCli.Source download $RepoId @missing --local-dir $DestDir
        if ($LASTEXITCODE -ne 0) { throw "huggingface-cli download failed for $RepoId ($LASTEXITCODE)" }
        return
    }
    throw "No Hugging Face CLI found ('hf', 'uvx', or 'huggingface-cli'). Install uv (https://docs.astral.sh/uv/) or run: pip install -U huggingface_hub"
}

function Resolve-StrataPython([string]$RequestedPython, [string]$ReqFile) {
    if ($RequestedPython) {
        $resolved = Resolve-AbsPath $RequestedPython
        if (-not (Test-Path $resolved)) { throw "Specified -PythonExe not found: $resolved" }
        return $resolved
    }

    $venvPy = Join-Path $RepoRoot ".venv\Scripts\python.exe"
    $candidates = @()
    if (Test-Path $venvPy) { $candidates += $venvPy }
    foreach ($cmdName in @("python", "python3")) {
        $cmd = Get-Command $cmdName -ErrorAction SilentlyContinue
        if ($cmd -and ($candidates -notcontains $cmd.Source)) {
            $candidates += $cmd.Source
        }
    }

    foreach ($py in $candidates) {
        & $py -c "import jinja2, regex, PIL" 2>$null
        if ($LASTEXITCODE -eq 0) {
            return $py
        }
    }

    # Auto-bootstrap local .venv for Strata's HTTP wrapper
    $basePy = if ($candidates.Count -gt 0) { $candidates[0] } else { $null }
    if (-not $basePy) {
        throw "Python 3.10+ not found in PATH. Install Python 3.10+ or pass -PythonExe <path> (or -RawEngine to run strata-glimmer --serve directly)."
    }

    Write-Host "[python] Creating local .venv and installing Strata terminal dependencies..." -ForegroundColor Cyan
    if (-not (Test-Path $venvPy)) {
        $uvCmd = Get-Command "uv" -ErrorAction SilentlyContinue
        if ($uvCmd) {
            & $uvCmd.Source venv (Join-Path $RepoRoot ".venv")
        } else {
            & $basePy -m venv (Join-Path $RepoRoot ".venv")
        }
        if ($LASTEXITCODE -ne 0) { throw "Failed to create .venv ($LASTEXITCODE)" }
    }

    $uvCmd = Get-Command "uv" -ErrorAction SilentlyContinue
    if ($uvCmd) {
        & $uvCmd.Source pip install --python $venvPy -r $ReqFile
    } else {
        & $venvPy -m pip install -r $ReqFile
    }
    if ($LASTEXITCODE -ne 0) { throw "Failed to install Strata Python requirements from $ReqFile ($LASTEXITCODE)" }
    return $venvPy
}

# Allow isolated experimental builds without replacing the normal release binary.
if ($StrataExe -and ($Engine -ne "strata" -or $Build)) {
    throw "-StrataExe selects an existing Strata binary. Use it with -Engine strata and omit -Build."
}

# 1. Resolve model / mmproj / draft paths
$ModelsRootAbs = Resolve-AbsPath $ModelsRoot
$ResolvedModel  = if ($ModelPath)  { Resolve-AbsPath $ModelPath  } else { Join-Path $ModelsRootAbs $DefaultModelFile }
$ResolvedMmproj = if ($NoVision)   { "" } elseif ($MmprojPath) { Resolve-AbsPath $MmprojPath } else { Join-Path $ModelsRootAbs $DefaultMmprojFile }
$ResolvedDraft  = if ($NoDraft)    { "" } elseif ($DraftPath)  { Resolve-AbsPath $DraftPath  } else { Join-Path $ModelsRootAbs $DefaultDraftFile }

# 2. Optional build step (patches + CMake CUDA compile)
if ($Build) {
    if ($Engine -eq "strata") {
        $buildArgs = @{
            CudaArchs    = $CudaArchs
            ApplyPatches = $true
        }
        if ($CudaRoot) { $buildArgs["CudaRoot"] = $CudaRoot }
        if ($Portable) { $buildArgs["Portable"] = $true }
        & (Join-Path $RepoRoot "scripts\build_strata.ps1") @buildArgs
        if ($LASTEXITCODE -ne 0) { throw "build_strata.ps1 failed ($LASTEXITCODE)" }
    } else {
        $buildArgs = @{
            CudaArchs    = $CudaArchs
            ApplyPatches = $true
            Targets      = @("llama-server")
        }
        if ($CudaRoot) { $buildArgs["CudaRoot"] = $CudaRoot }
        & (Join-Path $RepoRoot "scripts\build_llama.ps1") @buildArgs
        if ($LASTEXITCODE -ne 0) { throw "build_llama.ps1 failed ($LASTEXITCODE)" }
    }
}

# 3. Optional model download step
if ($Download) {
    $modelFiles = @()
    if (-not $ModelPath) { $modelFiles += $DefaultModelFile }
    if (-not $NoVision -and -not $MmprojPath) { $modelFiles += $DefaultMmprojFile }
    if ($modelFiles.Count -gt 0) {
        Invoke-HfDownload -RepoId $HfModelRepo -Files $modelFiles -DestDir $ModelsRootAbs
    }
    if (-not $NoDraft -and -not $DraftPath) {
        Invoke-HfDownload -RepoId $HfDraftRepo -Files @($DefaultDraftFile) -DestDir $ModelsRootAbs
    }
}

# 4. Validate binary and model assets
if ($Engine -eq "strata") {
    $EngineExe = if ($StrataExe) { Resolve-AbsPath $StrataExe } else { Join-Path $BuildDir "strata\Release\strata-glimmer.exe" }
    if (-not (Test-Path -LiteralPath $EngineExe -PathType Leaf)) {
        throw "strata-glimmer.exe not found at $EngineExe. Run: .\serve_1m.ps1 -Build"
    }
} else {
    $EngineExe = Join-Path $BuildDir "llama.cpp\bin\Release\llama-server.exe"
    if (-not (Test-Path $EngineExe)) {
        throw "llama-server.exe not found at $EngineExe. Run: .\serve_1m.ps1 -Engine llama -Build"
    }
}

if (-not (Test-Path $ResolvedModel)) {
    throw "Model GGUF not found at $ResolvedModel. Run: .\serve_1m.ps1 -Download (or specify -ModelPath <path>)"
}

$HasVision = ($ResolvedMmproj -and (Test-Path $ResolvedMmproj))
if (-not $NoVision -and -not $HasVision) {
    Write-Host "[warn] mmproj not found at $ResolvedMmproj; starting in text-only mode (run with -Download to fetch)." -ForegroundColor Yellow
}

$HasDraft = ($ResolvedDraft -and (Test-Path $ResolvedDraft))
if (-not $NoDraft -and -not $HasDraft) {
    Write-Host "[warn] DFlash-2 drafter not found at $ResolvedDraft; starting without speculative decoding (run with -Download to fetch)." -ForegroundColor Yellow
}

$UseDiskCache = (-not $NoDiskCache) -and ($DiskCacheMaxMiB -gt 0)
$ResolvedDiskCache = ""
if ($UseDiskCache) {
    $ResolvedDiskCache = if ($DiskCacheDir) { Resolve-AbsPath $DiskCacheDir } else { Join-Path $RepoRoot "kv_cache" }
    if (-not $DryRun) {
        New-Item -ItemType Directory -Force -Path $ResolvedDiskCache | Out-Null
        if ($CacheRetentionDays -gt 0) {
            $Cutoff = (Get-Date).AddDays(-$CacheRetentionDays)
            if ($Engine -eq "strata") {
                $Expired = @(Get-ChildItem -Path $ResolvedDiskCache -File -ErrorAction SilentlyContinue |
                    Where-Object { ($_.Name -like "glmkv_*") -and ($_.Extension -in @(".glmkv", ".tmp")) -and ($_.LastWriteTime -lt $Cutoff) })
            } else {
                $Expired = @(Get-ChildItem -Path $ResolvedDiskCache -File -ErrorAction SilentlyContinue |
                    Where-Object { ($_.Extension -in @(".bin", ".cache")) -and ($_.LastWriteTime -lt $Cutoff) })
            }
            if ($Expired.Count -gt 0) {
                $Expired | Remove-Item -Force -ErrorAction SilentlyContinue
                Write-Host "[cache] Cleaned $($Expired.Count) expired SSD KV cache file(s) older than $CacheRetentionDays days." -ForegroundColor DarkYellow
            }
        }
    }
}

$CtxLabel = if ($Ctx -ge 1048576) { "1M" } elseif ($Ctx -ge 524288) { "512K" } elseif ($Ctx -ge 262144) { "256K" } elseif ($Ctx -ge 131072) { "128K" } else { "$Ctx" }

# ==============================================================================
# Engine: Strata (Blackwell 1M 13/13 GPU Zero-Spill)
# ==============================================================================
if ($Engine -eq "strata") {
    $draftTreeEffective = if ($DraftTree) {
        $DraftTree.ToLowerInvariant()
    } elseif (-not [string]::IsNullOrWhiteSpace($env:GLIMMER_DRAFT_TREE)) {
        switch ($env:GLIMMER_DRAFT_TREE.Trim().ToLowerInvariant()) {
            { $_ -in @("0", "off", "false", "chain") } { "chain" }
            default { "pastree" }
        }
    } else {
        "pastree"
    }

    $SpillDir = Join-Path $BuildDir "strata_kv_spill"
    $EngineArgs = @(
        "--model", $ResolvedModel,
        "--ctx", "$Ctx",
        "--kv", $ResolvedKv,
        "--kv-swa", "q8_0",
        "--elastic", $(if ($NoElastic) { "0" } else { "1" }),
        "--prefill-chunk", "$PrefillChunk",
        "--suffix", $(if ($NoSuffix) { "0" } else { "1" }),
        "--host-selector", "1",
        "--kv-spill-dir", $SpillDir
    )
    if (-not $NoElastic) {
        $EngineArgs += @("--kv-init", "65536")
    }
    if ($HasVision) {
        $EngineArgs += @("--mmproj", $ResolvedMmproj, "--vision-mode", "cpu")
    }
    if ($HasDraft) {
        $EngineArgs += @("--draft", $ResolvedDraft, "--draft-tree", $draftTreeEffective)
    }
    if ($ResolvedDiskCache) {
        $EngineArgs += @(
            "--disk-cache-dir", $ResolvedDiskCache,
            "--disk-cache-max-mib", "$DiskCacheMaxMiB",
            "--disk-cache-min-tokens", "$DiskCacheMinTokens"
        )
    }
    if ($Parallel -gt 1) {
        $EngineArgs += @("--parallel", "$Parallel")
    }

    # Blackwell SM120 optimizations (patches 0008-0011, 0013):
    # Enable by default in the launcher while honoring explicit caller overrides.
    # Each patch safely falls back to the baseline path when preconditions are not met
    # (e.g., M1 is automatically inactive at <=512K; S2 falls back on cache reuse/progress).
    $Sm120EnvNames = @("GLIMMER_S1_LUT", "GLIMMER_S2_PAIR", "GLIMMER_S4_GLOBAL", "GLIMMER_M1_POOL", "GLIMMER_NVFP4_ATTN")
    $Sm120Env = [ordered]@{}
    foreach ($envName in $Sm120EnvNames) {
        if ($NoSm120Opt -or ($NoNvfp4Attn -and $envName -eq "GLIMMER_NVFP4_ATTN")) {
            $Sm120Env[$envName] = "0"
        } else {
            $existingVal = [Environment]::GetEnvironmentVariable($envName, "Process")
            $Sm120Env[$envName] = if ([string]::IsNullOrEmpty($existingVal)) { "1" } else { $existingVal }
        }
    }
    $sm120Label = if ($NoSm120Opt) {
        "OFF (-NoSm120Opt)"
    } else {
        "S1=$($Sm120Env['GLIMMER_S1_LUT']) S2=$($Sm120Env['GLIMMER_S2_PAIR']) S4=$($Sm120Env['GLIMMER_S4_GLOBAL']) M1=$($Sm120Env['GLIMMER_M1_POOL']) NVFP4-attn=$($Sm120Env['GLIMMER_NVFP4_ATTN']) (auto-guard)"
    }

    if ($RawEngine) {
        Write-Host "[serve] Raw Strata engine mode: $EngineExe --serve $($EngineArgs -join ' ')" -ForegroundColor Cyan
        Write-Host "[serve] SM120 Opt: $sm120Label" -ForegroundColor Cyan
        if ($DryRun) { exit 0 }
        New-Item -ItemType Directory -Force -Path $SpillDir | Out-Null
        $prevSm120 = @{}
        foreach ($envName in $Sm120EnvNames) {
            $prevSm120[$envName] = [Environment]::GetEnvironmentVariable($envName, "Process")
            [Environment]::SetEnvironmentVariable($envName, $Sm120Env[$envName], "Process")
        }
        try {
            & $EngineExe --serve @EngineArgs
            exit $LASTEXITCODE
        } finally {
            foreach ($envName in $Sm120EnvNames) {
                [Environment]::SetEnvironmentVariable($envName, $prevSm120[$envName], "Process")
            }
        }
    }

    $StrataTerminal = Join-Path $RepoRoot "vendor\Strata\terminal"
    $ReqFile        = Join-Path $StrataTerminal "requirements.txt"
    $TokDir         = Join-Path $BuildDir "strata_tokenizer"
    $SlotSaveDir    = Join-Path $BuildDir "strata_sessions"
    $LogDir         = Join-Path $BuildDir "logs"
    $CfgPath        = Join-Path $BuildDir "strata_serve_cfg.json"

    $PyExe = Resolve-StrataPython -RequestedPython $PythonExe -ReqFile $ReqFile

    $ModelAlias = [System.IO.Path]::GetFileNameWithoutExtension($ResolvedModel)
    $CfgObj = [ordered]@{
        exe              = $EngineExe
        args             = $EngineArgs
        cwd              = $StrataTerminal
        tokenizer        = $TokDir
        model_name       = $ModelAlias
        arch             = "muse-glimmer"
        log              = (Join-Path $LogDir "strata_serve.log")
        port             = $Port
        host             = $HostAddr
        family           = "glimmer"
        slot_save_path   = $SlotSaveDir
        reasoning_effort = $ReasoningEffort
        sampling         = [ordered]@{
            temperature = 1.0
            top_p       = 0.95
            top_k       = 64
        }
        any_model        = $true
        open_browser     = $false
    }
    if ($HasVision) {
        $CfgObj["glimmer_mmproj"]        = $ResolvedMmproj
        $CfgObj["glimmer_vision_device"] = "cpu"
    }
    if ($HasDraft) {
        $CfgObj["glimmer_draft"] = $ResolvedDraft
    }

    $draftLabel  = if ($HasDraft)  { "$(Split-Path -Leaf $ResolvedDraft) (tree=$draftTreeEffective)" }  else { "OFF" }
    $visionLabel = if ($HasVision) { "$(Split-Path -Leaf $ResolvedMmproj) (CPU, 0 VRAM)" } else { "OFF" }
    $cacheLabel  = if ($ResolvedDiskCache) {
        $retText = if ($CacheRetentionDays -gt 0) { "${CacheRetentionDays}d auto-purge" } else { "no expiry" }
        "$ResolvedDiskCache (${DiskCacheMaxMiB} MiB, min=${DiskCacheMinTokens} tok, $retText)"
    } else { "OFF" }

    Write-Host "========================================================================" -ForegroundColor DarkCyan
    Write-Host " muse-strata-vram16gb-blackwell :: Strata $CtxLabel Full-Kit Server (Windows)" -ForegroundColor Cyan
    Write-Host "  Endpoint : http://${HostAddr}:${Port}/v1  (Web Chat: http://${HostAddr}:${Port}/)" -ForegroundColor White
    Write-Host "  Model    : $(Split-Path -Leaf $ResolvedModel) (ctx=$Ctx, kv=$ResolvedKv, chunk=$PrefillChunk, suffix=$(if ($NoSuffix) {'0'} else {'1'}), effort=$ReasoningEffort)" -ForegroundColor White
    Write-Host "  DFlash-2 : $draftLabel" -ForegroundColor White
    Write-Host "  Vision   : $visionLabel" -ForegroundColor White
    Write-Host "  SSD Cache: $cacheLabel" -ForegroundColor White
    Write-Host "  SM120 Opt: $sm120Label" -ForegroundColor White
    Write-Host "========================================================================" -ForegroundColor DarkCyan

    if ($DryRun) {
        Write-Host "[dry-run] Python: $PyExe" -ForegroundColor Yellow
        Write-Host "[dry-run] SM120 Env: $(($Sm120Env.GetEnumerator() | ForEach-Object { "$($_.Key)=$($_.Value)" }) -join ' ')" -ForegroundColor Yellow
        Write-Host "[dry-run] Config preview:" -ForegroundColor Yellow
        $CfgObj | ConvertTo-Json -Depth 6 | Write-Host
        exit 0
    }

    New-Item -ItemType Directory -Force -Path $SpillDir, $TokDir, $SlotSaveDir, $LogDir | Out-Null

    if (-not (Test-Path (Join-Path $TokDir "tokenizer.json"))) {
        Write-Host "[serve] Exporting tokenizer from $(Split-Path -Leaf $ResolvedModel)..." -ForegroundColor Cyan
        & $EngineExe --export-tokenizer $ResolvedModel $TokDir
        if ($LASTEXITCODE -ne 0) { throw "Failed to export tokenizer ($LASTEXITCODE)" }
    }

    $CfgObj | ConvertTo-Json -Depth 6 | Set-Content -Path $CfgPath -Encoding UTF8

    $prevPyPath = $env:PYTHONPATH
    $prevUtf8   = $env:PYTHONUTF8
    $prevSm120  = @{}
    foreach ($envName in $Sm120EnvNames) {
        $prevSm120[$envName] = [Environment]::GetEnvironmentVariable($envName, "Process")
        [Environment]::SetEnvironmentVariable($envName, $Sm120Env[$envName], "Process")
    }
    $env:PYTHONPATH = $StrataTerminal
    $env:PYTHONUTF8 = "1"
    try {
        & $PyExe -m serve.server --engine strata --config $CfgPath --host $HostAddr --port "$Port"
        exit $LASTEXITCODE
    } finally {
        $env:PYTHONPATH = $prevPyPath
        $env:PYTHONUTF8 = $prevUtf8
        foreach ($envName in $Sm120EnvNames) {
            [Environment]::SetEnvironmentVariable($envName, $prevSm120[$envName], "Process")
        }
    }
}

# ==============================================================================
# Engine: llama.cpp (Hybrid SWA-Q8_0 / Global-Q4_0, up to 256K)
# ==============================================================================
$LlamaArgs = @(
    "-m", $ResolvedModel,
    "--host", $HostAddr,
    "--port", "$Port",
    "-c", "$Ctx",
    "-np", "$Parallel",
    "-ngl", "999",
    "-fa", "on",
    "-ot", "token_embd.weight=CPU",
    "--cache-type-k", "q4_0",
    "--cache-type-v", "q4_0",
    "--cache-type-k-swa", "q8_0",
    "--cache-type-v-swa", "q8_0",
    "--cache-ram", "$RamCacheMiB",
    "--jinja",
    "--temp", "1.0",
    "--top-p", "0.95",
    "--top-k", "64"
)
if ($HasVision) {
    $LlamaArgs += @("--mmproj", $ResolvedMmproj, "--no-mmproj-offload")
}
if ($HasDraft) {
    $LlamaArgs += @(
        "--model-draft", $ResolvedDraft,
        "--spec-type", "draft-dflash",
        "--spec-draft-n-max", "15",
        "-ngld", "999",
        "-ctkd", "q4_1",
        "-ctvd", "q4_1",
        "--spec-draft-n-ubatch", "64"
    )
}
if ($ResolvedDiskCache) {
    $LlamaArgs += @(
        "--cache-disk", $ResolvedDiskCache,
        "--cache-disk-max-size", "$DiskCacheMaxMiB",
        "--cache-disk-min-tokens", "$DiskCacheMinTokens"
    )
}

Write-Host "========================================================================" -ForegroundColor DarkCyan
Write-Host " muse-strata-vram16gb-blackwell :: llama.cpp Server (Windows)" -ForegroundColor Cyan
Write-Host "  Endpoint : http://${HostAddr}:${Port}/v1" -ForegroundColor White
Write-Host "  Model    : $(Split-Path -Leaf $ResolvedModel) (ctx=$Ctx, Global Q4_0 + SWA Q8_0)" -ForegroundColor White
Write-Host "========================================================================" -ForegroundColor DarkCyan

if ($DryRun) {
    Write-Host "[dry-run] $EngineExe $($LlamaArgs -join ' ')" -ForegroundColor Yellow
    exit 0
}

& $EngineExe @LlamaArgs
exit $LASTEXITCODE
