# Copies the built AMReX workers into app\bin, with the runtime libraries they load, so that the offline package
# (tools\make_download.py copies app\) runs them on a PC with only the NVIDIA driver installed.
#
#   powershell -ExecutionPolicy Bypass -File install_bin.ps1
#
#   mpsim_amr_cuda.exe    build-win-cuda\mpsim_amr.exe (every NVIDIA GPU of compute capability 6.0 and up,
#                         CUDA 12.9 runtime linked statically)
#   curand64_10.dll       cuRAND (AMReX's random numbers, made at start) and cuFFT (FANS): CUDA Toolkit
#   cufft64_11.dll        redistributables (NVIDIA CUDA Toolkit EULA, Attachment A); nvcuda.dll comes with the driver
#   mpsim_amr_cpu.exe     build-win-cpu-omp\mpsim_amr.exe (clang-cl, OpenMP: every thread)
#   libomp.dll            the LLVM OpenMP runtime (Apache-2.0 WITH LLVM-exception)
#   msvcp140.dll, vcruntime140.dll, vcruntime140_1.dll
#                         the Visual C++ runtime both executables and libomp.dll import (Visual Studio redistributables)
# The single-thread CPU build (build-win-cpu) is never installed: it is far slower than MPSim's built-in solver.
param([string]$Env = "$env:USERPROFILE\anaconda3\envs\amrbuild",
      [string]$CudaEnv = "$env:USERPROFILE\anaconda3\envs\amrbuild129")

$ErrorActionPreference = "Stop"
$amr = Split-Path -Parent $PSScriptRoot
$bin = Join-Path (Split-Path -Parent $amr) "app\bin"
New-Item -ItemType Directory -Force $bin | Out-Null

function Put($from, $name) {
    if (-not (Test-Path $from)) { throw "missing: $from" }
    Copy-Item $from (Join-Path $bin $name) -Force
    "{0,-22} {1,8:N1} MB  <- {2}" -f $name, ((Get-Item $from).Length / 1MB), $from
}

$cuda = Join-Path $amr "build-win-cuda\mpsim_amr.exe"
if (Test-Path $cuda) {
    Put $cuda "mpsim_amr_cuda.exe"
    Put "$CudaEnv\Library\bin\curand64_10.dll" "curand64_10.dll"        # AMReX's random numbers, made at start
    Put "$CudaEnv\Library\bin\cufft64_11.dll" "cufft64_11.dll"          # the FFT of FANS (elasticity, compression)
    # cuSPARSE (and the nvJitLink it loads) is delay-loaded and never called: the GPU build's multigrid bottom is
    # BiCGStab, not the algebraic multigrid that would need it (main.cpp); left out (540 MB)
    foreach ($old in "cusparse64_12.dll", "nvJitLink_120_0.dll") {
        if (Test-Path (Join-Path $bin $old)) { Remove-Item (Join-Path $bin $old) -Force; "removed $old" }
    }
} else { Write-Warning "no CUDA build ($cuda)" }

$cpu = Join-Path $amr "build-win-cpu-omp\mpsim_amr.exe"
if (Test-Path $cpu) {
    Put $cpu "mpsim_amr_cpu.exe"
    Put (Join-Path $amr "build-win-cpu-omp\libomp.dll") "libomp.dll"
} else { Write-Warning "no threaded CPU build ($cpu)" }

$vs = & "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -property installationPath
$crt = Get-ChildItem "$vs\VC\Redist\MSVC" -Directory | Sort-Object Name -Descending |
       ForEach-Object { Join-Path $_.FullName "x64\Microsoft.VC143.CRT" } | Where-Object { Test-Path $_ } | Select-Object -First 1
foreach ($f in "msvcp140.dll", "vcruntime140.dll", "vcruntime140_1.dll") { Put (Join-Path $crt $f) $f }

Copy-Item (Join-Path $amr "THIRD_PARTY.md") (Join-Path $bin "THIRD_PARTY.md") -Force
New-Item -ItemType Directory -Force (Join-Path $bin "licenses") | Out-Null
Copy-Item (Join-Path $amr "licenses\*") (Join-Path $bin "licenses") -Force
"installed in $bin"
