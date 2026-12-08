#!/usr/bin/env bash
# CPU build of mpsim_amr inside WSL (development check only; the release build is scripts/build_windows.ps1).
# Sources are read from the Windows tree; AMReX 26.12 and the build live in the WSL home (fast native disk).
#   wsl -d Ubuntu -e bash /mnt/c/.../v5/amr/scripts/build_wsl.sh [jobs]
set -euo pipefail
SRC="$(cd "$(dirname "$0")/.." && pwd)"
WORK="$HOME/mpsim_amr"
JOBS="${1:-4}"
ENV="$HOME/miniconda3/envs/amrdev/bin"
export PATH="$ENV:$PATH"
mkdir -p "$WORK/_deps"
if [ ! -d "$WORK/_deps/amrex" ]; then
    git clone -q --depth 1 --branch 26.12 https://github.com/AMReX-Codes/amrex.git "$WORK/_deps/amrex"
fi
# FFT=1: with AMReX's FFT on FFTW (the FANS mode, to check it against MPSim's FANS) in build-cpu-fft
BUILD="$WORK/build-cpu"
EXTRA=()
if [ "${FFT:-0}" = "1" ]; then
    BUILD="$WORK/build-cpu-fft"
    export PKG_CONFIG_PATH="$HOME/miniconda3/envs/amrdev/lib/pkgconfig"
    EXTRA=(-DMPSIM_AMR_FFT=ON)
fi
cmake -S "$SRC" -B "$BUILD" -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DFETCHCONTENT_SOURCE_DIR_AMREX="$WORK/_deps/amrex" -DCMAKE_CXX_COMPILER=g++ "${EXTRA[@]}"
cmake --build "$BUILD" -j "$JOBS"
echo "built: $BUILD/mpsim_amr"
