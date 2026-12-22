# mpsim_amr: adaptive (block-structured AMR) finite-volume conduction worker for MPSim.
# Built on AMReX (BSD-3-Clause, https://github.com/AMReX-Codes/amrex), pinned to release 26.12.
#
#   CPU:   cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
#   CUDA:  cmake -S . -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release -DMPSIM_AMR_CUDA=ON
#          -DCMAKE_CUDA_ARCHITECTURES="86;89"     (86 = RTX A6000, 89 = RTX 4090)
#
# An AMReX source tree already on disk can be used with -DFETCHCONTENT_SOURCE_DIR_AMREX=<path>.
cmake_minimum_required(VERSION 3.25)
project(mpsim_amr LANGUAGES CXX)

option(MPSIM_AMR_CUDA "Build the CUDA (NVIDIA GPU) version" OFF)
option(MPSIM_AMR_OMP "OpenMP threads in the CPU version" ON)
# FANS (voxel elasticity and the flow of the compression) in the worker: AMReX's FFT, cuFFT on the GPU and FFTW
# on the CPU (the CPU build MPSim ships has none: MPSim solves FANS on the CPU itself)
if (MPSIM_AMR_CUDA)
    option(MPSIM_AMR_FFT "FANS mode (AMReX FFT)" ON)
else()
    option(MPSIM_AMR_FFT "FANS mode (AMReX FFT; FFTW needed)" OFF)
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if (NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

if (MPSIM_AMR_CUDA)
    if (NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        # every NVIDIA GPU AMReX supports (compute capability 6.0 and up; CUDA 12.8 or later for 10.0 and 12.0):
        # machine code for each family - a cubin runs on the later minor versions of its major one (6.0 on 6.1,
        # 7.0 on 7.5, 8.0 on 8.7) - and for the 8.6 (RTX A6000, RTX 30) and 8.9 (RTX 40) cards themselves, plus
        # PTX of 12.0 that the driver compiles for a newer GPU
        set(CMAKE_CUDA_ARCHITECTURES "60-real;70-real;80-real;86-real;89-real;90-real;100-real;120-real;120-virtual"
            CACHE STRING "" FORCE)
    endif()
    # the device code compressed in the executable (it holds one copy per architecture), no line tables
    set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -Xfatbin=-compress-all")
    # CCCL 2.8 (CUDA 12.8 / 12.9) passes the halves of a 128-bit value to a 64-bit asm operand as long2, whose
    # long is 32 bits on Windows: the Blackwell (10.0, 12.0) code does not compile. A copy of that one header with
    # longlong2 - the fix of later CCCL releases - goes in front of the toolkit's; the toolkit is left as it is.
    if (WIN32 AND CMAKE_CUDA_COMPILER)
        get_filename_component(_cuda_bin "${CMAKE_CUDA_COMPILER}" DIRECTORY)
        set(_cll "cuda/__ptx/instructions/generated/clusterlaunchcontrol.h")
        set(_cll_src "${_cuda_bin}/../include/${_cll}")
        if (EXISTS "${_cll_src}")
            file(READ "${_cll_src}" _cll_text)
            string(FIND "${_cll_text}" "<long2*>" _cll_bug)
            if (NOT _cll_bug EQUAL -1)
                string(REPLACE "<long2*>" "<longlong2*>" _cll_text "${_cll_text}")
                # written only when it changes (configure_file): rewritten on every configure, its new date made
                # ninja compile all of AMReX again for a change of one source file
                file(WRITE "${CMAKE_BINARY_DIR}/cccl_fix_new/${_cll}" "${_cll_text}")
                configure_file("${CMAKE_BINARY_DIR}/cccl_fix_new/${_cll}" "${CMAKE_BINARY_DIR}/cccl_fix/${_cll}" COPYONLY)
                set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -I\"${CMAKE_BINARY_DIR}/cccl_fix\"")
                message(STATUS "CCCL: ${_cll} with longlong2 (Windows) in ${CMAKE_BINARY_DIR}/cccl_fix")
            endif()
        endif()
    endif()
    set(AMReX_CUDA_SHOW_LINENUMBERS OFF CACHE BOOL "" FORCE)
    enable_language(CUDA)
    set(AMReX_GPU_BACKEND CUDA CACHE STRING "" FORCE)
    set(AMReX_OMP OFF CACHE BOOL "" FORCE)
else()
    set(AMReX_GPU_BACKEND NONE CACHE STRING "" FORCE)
    set(AMReX_OMP ${MPSIM_AMR_OMP} CACHE BOOL "" FORCE)
endif()

set(AMReX_SPACEDIM 3 CACHE STRING "" FORCE)
set(AMReX_PRECISION DOUBLE CACHE STRING "" FORCE)
set(AMReX_MPI OFF CACHE BOOL "" FORCE)
set(AMReX_FORTRAN OFF CACHE BOOL "" FORCE)
set(AMReX_LINEAR_SOLVERS ON CACHE BOOL "" FORCE)
# only the cell-centred solvers (MLABecLaplacian, MLMG, GMRES, AlgMG) are used; the nodal projection and
# electromagnetic solvers are left out (MSVC needs hours for MLNodeLaplacian_sten.cpp alone)
set(AMReX_LINEAR_SOLVERS_INCFLO OFF CACHE BOOL "" FORCE)
set(AMReX_LINEAR_SOLVERS_EM OFF CACHE BOOL "" FORCE)
set(AMReX_PARTICLES OFF CACHE BOOL "" FORCE)
# AmrCore only: the AmrLevel class is not used (and its CUDA stub collides with a Windows macro, CopyMemory)
set(AMReX_AMRLEVEL OFF CACHE BOOL "" FORCE)
set(AMReX_EB OFF CACHE BOOL "" FORCE)
set(AMReX_FFT ${MPSIM_AMR_FFT} CACHE BOOL "" FORCE)
set(AMReX_TINY_PROFILE OFF CACHE BOOL "" FORCE)
set(AMReX_ENABLE_TESTS OFF CACHE BOOL "" FORCE)
set(AMReX_BUILD_TUTORIALS OFF CACHE BOOL "" FORCE)

include(FetchContent)
FetchContent_Declare(amrex
    GIT_REPOSITORY https://github.com/AMReX-Codes/amrex.git
    GIT_TAG 26.12
    GIT_SHALLOW TRUE
    # fetched and patched once: no git update (and no new patch run, which would date every patched header and
    # make the whole library compile again) at each configure
    UPDATE_DISCONNECTED TRUE
    PATCH_COMMAND ${CMAKE_COMMAND} -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/patch_amrex.cmake)
FetchContent_MakeAvailable(amrex)

set(MPSIM_AMR_SOURCES src/main.cpp src/AmrGrid.cpp src/Conduction.cpp src/Particles.cpp src/Labels.cpp src/Fans.cpp src/FvCg.cpp
                      src/CvCg.cpp)
add_executable(mpsim_amr ${MPSIM_AMR_SOURCES})
target_include_directories(mpsim_amr PRIVATE src)
target_link_libraries(mpsim_amr PRIVATE AMReX::amrex_3d)

if (MPSIM_AMR_CUDA)
    setup_target_for_cuda_compilation(mpsim_amr)
    # one self-contained executable: the CUDA runtime linked statically, only the NVIDIA driver needed
    set_target_properties(mpsim_amr PROPERTIES CUDA_RUNTIME_LIBRARY Static)
    if (MSVC)
        # cuSPARSE serves only AMReX's algebraic multigrid, which the GPU build does not use (main.cpp): loaded
        # when first called - never - so the DLL (and the nvJitLink it needs) need not ship
        target_link_options(mpsim_amr PRIVATE "LINKER:/DELAYLOAD:cusparse64_12.dll")
        target_link_libraries(mpsim_amr PRIVATE delayimp)
    endif()
endif()

install(TARGETS mpsim_amr RUNTIME DESTINATION bin)
