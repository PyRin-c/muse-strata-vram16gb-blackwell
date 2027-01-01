param([string]$VS = 'C:/Program Files/Microsoft Visual Studio/2022/Community')
$ErrorActionPreference = 'Stop'
$root = Resolve-Path "$PSScriptRoot/../.."
$build = New-Item -ItemType Directory -Force -Path "$root/build/nvfp4_attention"
Import-Module (Join-Path $VS 'Common7/Tools/Microsoft.VisualStudio.DevShell.dll')
Enter-VsDevShell -VsInstallPath $VS -SkipAutomaticLocation -DevCmdArguments '-arch=x64 -host_arch=x64' | Out-Null
Push-Location -LiteralPath $build.FullName
try {
    nvcc -O3 -std=c++20 -arch=sm_120a --expt-relaxed-constexpr -lineinfo -Xptxas=-v -Xcompiler=/utf-8 -I "$root/vendor/Strata/engine/src/glimmer" "$PSScriptRoot/bench.cu" -o bench.exe
    if ($LASTEXITCODE -ne 0) { throw 'nvcc failed' }
} finally { Pop-Location }
