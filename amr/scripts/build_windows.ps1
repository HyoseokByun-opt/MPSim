# Windows build of mpsim_amr (the release path; a computer running the GPU build needs only the NVIDIA driver).
#
# Needs: Visual Studio 2022 Build Tools (C++ workload) and two conda environments (conda-forge); AMReX 26.12 is
# fetched by CMake.
#   amrbuild     the CPU build: cmake ninja clang lld llvm-openmp
#   amrbuild129  the GPU build: cmake ninja cuda-version=12.9 cuda-nvcc cuda-cudart-dev cuda-cccl cuda-profiler-api
#                libcurand-dev libcusparse-dev (CUDA 12.9: the last CUDA with machine code for compute capability 6.x
#                and 7.0, and the first ones with 10.0 and 12.0)
#
#   powershell -ExecutionPolicy Bypass -File build_windows.ps1 -CudaOnly        # every NVIDIA GPU of compute 6.0+
#   powershell -ExecutionPolicy Bypass -File build_windows.ps1 -CpuOnly -Clang  # the CPU on all threads
#   -Archs "86-real;89-real": other GPU architectures (default: amr/CMakeLists.txt, every family from 6.0 to 12.0)
#   -NoOpenMP: the CPU version on one thread (MSVC cannot build AMReX with OpenMP, not even with -openmp:llvm)
param([switch]$CpuOnly, [switch]$CudaOnly, [switch]$NoOpenMP, [switch]$Clang, [int]$Jobs = 4, [string]$Archs = "",
      [string]$Env = "$env:USERPROFILE\anaconda3\envs\amrbuild",
      [string]$CudaEnv = "$env:USERPROFILE\anaconda3\envs\amrbuild129")

$ErrorActionPreference = "Stop"
$src = Split-Path -Parent $PSScriptRoot
$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
if (-not (Test-Path $vswhere)) { throw "Visual Studio 2022 Build Tools (C++) are not installed" }
$vs = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $vs) { throw "no MSVC x64 tools found" }

# the MSVC environment (vcvars64) into this PowerShell session
$vcvars = Join-Path $vs "VC\Auxiliary\Build\vcvars64.bat"
cmd /c "`"$vcvars`" >nul && set" | ForEach-Object {
    if ($_ -match "^([^=]+)=(.*)$") { Set-Item -Path "env:$($matches[1])" -Value $matches[2] }
}
$basePath = $env:PATH

function Build([string]$dir, [string[]]$extra) {
    # every argument as one array element (a one-element array would otherwise unroll to a string)
    [string[]]$args_ = @("-S", $src, "-B", $dir, "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release")
    # AMReX already fetched and patched in this folder: CMake leaves it alone (no git step, no patch run that would
    # date the patched headers and compile the whole library again)
    $fetched = Test-Path (Join-Path $dir "_deps\amrex-src\CMakeLists.txt")
    $args_ += "-DFETCHCONTENT_FULLY_DISCONNECTED=" + $(if ($fetched) { "ON" } else { "OFF" })
    if (-not ($extra -match "CMAKE_CXX_COMPILER")) { $args_ += "-DCMAKE_CXX_COMPILER=cl" }
    $args_ += $extra
    & cmake @args_
    if ($LASTEXITCODE -ne 0) { throw "configure failed: $dir" }
    cmake --build $dir -j $Jobs
    if ($LASTEXITCODE -ne 0) { throw "build failed: $dir" }
}

if (-not $CudaOnly) {
    $env:PATH = "$Env\Library\bin;$Env\Scripts;$basePath"
    if ($Clang) {
        # clang-cl (conda-forge clang) with the LLVM OpenMP runtime: MSVC's headers and libraries, all threads
        Build "$src\build-win-cpu-omp" @("-DMPSIM_AMR_OMP=ON", "-DCMAKE_CXX_COMPILER=$Env\Library\bin\clang-cl.exe",
                                     "-DCMAKE_C_COMPILER=$Env\Library\bin\clang-cl.exe",
                                     "-DCMAKE_LINKER=$Env\Library\bin\lld-link.exe",
                                     "-DOpenMP_CXX_FLAGS=-Xclang -fopenmp", "-DOpenMP_C_FLAGS=-Xclang -fopenmp",
                                     "-DOpenMP_CXX_LIB_NAMES=libomp", "-DOpenMP_C_LIB_NAMES=libomp",
                                     "-DOpenMP_libomp_LIBRARY=$Env\Library\lib\libomp.lib")
        Copy-Item "$Env\Library\bin\libomp.dll" "$src\build-win-cpu-omp\" -Force
    } elseif ($NoOpenMP) {
        Build "$src\build-win-cpu" @("-DMPSIM_AMR_OMP=OFF")
    } else {
        throw "the threaded CPU build needs -Clang (MSVC cannot compile AMReX with OpenMP); -NoOpenMP builds one thread"
    }
}
if (-not $CpuOnly) {
    $env:PATH = "$CudaEnv\Library\bin;$CudaEnv\Scripts;$basePath"
    $env:CUDA_PATH = "$CudaEnv\Library"
    [string[]]$cu = @("-DMPSIM_AMR_CUDA=ON", "-DCMAKE_CUDA_COMPILER=$CudaEnv\Library\bin\nvcc.exe",
                      "-DCUDAToolkit_ROOT=$CudaEnv\Library")
    if ($Archs) { $cu += "-DCMAKE_CUDA_ARCHITECTURES=$Archs" }
    Build "$src\build-win-cuda" $cu
}
Write-Host "done"
