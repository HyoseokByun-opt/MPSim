# Two changes to AMReX's sources for the Windows builds, made by FetchContent (PATCH_COMMAND) in the AMReX source
# directory. A file is written only when its content changes, so that running this again (CMake does when the
# patch step changes) leaves the files' dates and the build as they are.
function(mpsim_patch file from_regex to)
    file(READ ${file} c)
    string(REGEX REPLACE "${from_regex}" "${to}" n "${c}")
    if (NOT n STREQUAL c)
        file(WRITE ${file} "${n}")
    endif()
endfunction()

# 1. AMReX's legacy alias amrex.lib is a symbolic link made after the library is built; Windows refuses symbolic
#    links to a user without Developer Mode, so the alias is made as a copy.
mpsim_patch(Src/CMakeLists.txt "-E create_symlink" "-E copy_if_different")

# 2. AMReX's struct CopyMemory (the CUDA-graph copies of FillBoundary) is also the name of a Windows macro
#    (winbase.h: CopyMemory -> RtlCopyMemory). CUDA 12.9's C++ library includes windows.h on Windows (its thread
#    support), and the host stub nvcc writes for a kernel then names amrex::RtlCopyMemory. The struct is renamed
#    AmrexCopyMemory; makeCopyMemory and every other name stay.
foreach(f Src/Base/AMReX_CudaGraph.H Src/Base/AMReX_FabArrayBase.H Src/Base/AMReX_FBI.H)
    mpsim_patch(${f} "([^A-Za-z0-9_])CopyMemory([^A-Za-z0-9_])" "\\1AmrexCopyMemory\\2")
endforeach()
