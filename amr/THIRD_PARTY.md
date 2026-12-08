# Third-party software in app/bin

The adaptive finite-volume workers `mpsim_amr_cuda.exe` and `mpsim_amr_cpu.exe` are MPSim's own code (MIT, the
source in `amr/` of the MPSim repository) built on the libraries below. Their licences travel with them in
`licenses/`.

| component | version | licence | files |
|---|---|---|---|
| AMReX — block-structured adaptive mesh refinement (Lawrence Berkeley National Laboratory; W. Zhang et al., *J. Open Source Softw.* 4, 1370 (2019), doi:10.21105/joss.01370) | 26.12 | BSD-3-Clause (`licenses/AMReX-LICENSE.txt`, `licenses/AMReX-NOTICE.txt`) | linked into both executables |
| LLVM OpenMP runtime | 23.1 (conda-forge llvm-openmp) | Apache-2.0 WITH LLVM-exception (`licenses/LLVM-OpenMP-LICENSE.txt`) | `libomp.dll` |
| CUDA runtime, cuRAND, cuFFT | CUDA 12.9 | NVIDIA CUDA Toolkit End User License Agreement: redistributable runtime components (Attachment A) | runtime linked into `mpsim_amr_cuda.exe`; `curand64_10.dll`, `cufft64_11.dll` |
| Visual C++ runtime | 14.44 | Visual Studio redistributable files | `msvcp140.dll`, `vcruntime140.dll`, `vcruntime140_1.dll` |

AMReX's source is fetched by CMake (`amr/CMakeLists.txt`) and patched in two places for Windows
(`amr/cmake/patch_amrex.cmake`): the legacy `amrex.lib` alias is copied instead of linked, and the struct `CopyMemory`
is renamed `AmrexCopyMemory`, whose name a Windows macro would otherwise replace. For Blackwell GPUs the build also uses
a corrected copy of one CUDA 12.9 header (`clusterlaunchcontrol.h`, `long2` to `longlong2`, as in later CUDA releases).
