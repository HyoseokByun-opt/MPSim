# mpsim_amr — finite volume and FANS on the GPU, adaptive finite volume

`mpsim_amr` solves MPSim's periodic cell conduction problem (thermal, electrical, dielectric and magnetic
properties share it) and its voxel thermo-elasticity, by conjugate gradients with the FFT on the uniform grid
(`mpamr.problem = fv` and `fans`, what MPSim runs on a GPU) or, for the conduction, on an adaptive grid. Built with [AMReX](https://github.com/AMReX-Codes/amrex)
(BSD-3-Clause; W. Zhang et al., *J. Open Source Softw.* 4, 1370 (2019), doi:10.21105/joss.01370), release 26.12.
MPSim calls it through `mpsim/solvers/amr_fv.py`, which has the arguments and the result of the built-in
`conduction.solve_direction`.

## The uniform grid by conjugate gradients with the FFT (`problem = fv`, 5.17.0)

`FvCg.cpp` is the algorithm of MPSim's built-in solver (`app/mpsim/solvers/fvcg.py`) on the GPU: no array of face
conductances - the kernels read a face's conductance from a table by the labels of its two voxels and the class of its
contact or resin film - and the preconditioner, the exact inverse of a uniform medium in Fourier space, in single
precision (cuFFT). Labels and mask 2, u, r and p in double 24, the FFT 8 and its work space about 8: 44 bytes of device
memory per voxel, 12 GB at 656³. A solve that does not fit ends with `"fits": false` before it starts, and MPSim takes
its own solver. The CPU build of the FFT gives the built-in solver's columns, temperatures, fluxes and energy split to
1e-7 and better, with interface and contact resistances, resin films and axis anisotropy.

Links from voxel to voxel (the contact model's contacts of the network joined across the resin, MPSim's
`bridges.py`; `mpamr.links`, `mpamr.nlinks`, unreleased after 5.17.3) are added beside the stencil as in `fvcg.py`:
their load, their share of p·Ap, the residual at their voxels before each step (atomic additions), and their flux
and energy (counted with the interfaces) at the end. The result says how many links it took (`"links"`), and MPSim
uses a worker for them only when that number is right and its check with 120 links on the 24³ cell has passed
(`amr_fv.cg_links_on_gpu`). The CPU build with the FFT (WSL) gives the built-in solver's value to 1e-11 on that
cell, in the same number of iterations, and to 1e-14 on filler RVEs with 64-764 links; leaving the links out of the
reference moves it by 6.7 %, so the check finds a worker without them.

## The frequency sweep of the EMI shielding (`problem = cv`, 5.18.0)

`CvCg.cpp` solves the same finite volume with a complex value per label, σ + jωε, for many cases on one structure in one
run: every frequency and in-plane direction of a sweep. The iterations are conjugate orthogonal conjugate gradients with
the Fourier preconditioner of `app/mpsim/solvers/complex_cond.py` - periodic, or a film with insulated faces (a cosine
transform by the mirrored box) - and carry the contact faces, resin films and links of the voxel solves. About 76 bytes of
device memory per voxel. The CPU build with the FFT gives the built-in solver's admittivities to 1e-11 on twelve cases;
MPSim checks two of them before the first use (`cv_gpu.self_check`).

## Discretisation of the adaptive grid (`problem = conduction`)

The worker reads MPSim's voxel model: the label of every voxel, the contact faces between particles, the
conductivity of every label along x, y and z, the interface resistance between labels and the contact resistance.
A face carries the two half cells in series plus those resistances — the built-in finite volume's rule. A cell
coarser than a voxel is made only where its voxels and their face neighbours carry one label and no contact face,
so every interface and contact stays at voxel resolution and only the inside of uniform regions is coarsened.
Coarse faces under or next to a finer level take the area mean of the fine faces, which keeps the composite
problem conservative. For a unit macroscopic gradient the periodic part of the temperature solves
`-div(B grad phi) = div(B G)` (AMReX `MLABecLaplacian`, singular periodic system), by GMRES with one MLMG V-cycle as
the preconditioner, AMReX's algebraic multigrid at the bottom of the cycle on the CPU and its BiCGStab on the GPU
(the bottom changes neither the result nor the iterations; the GPU build so needs no cuSPARSE). The effective tensor is the volume
mean of the face fluxes over the cells no finer level covers; the energy split per phase and interface and the
Hill–Mandel gap are computed as in the built-in solver.

The number of levels follows the structure and the memory: the worker builds the grid for every possible number of
levels and keeps the uniform one unless a hierarchy needs at most half its cells (ghost cells counted; `amr_gain`)
or the uniform grid does not fit in the memory the solve may use (`mem_gb`: 80 % of the free RAM when MPSim starts
the solve; on a GPU the card's free memory). A composite solve costs about 1.6 times more per cell than a uniform
one (192³ bimodal packing, 8 threads: uniform 33 s, two levels with 2 % fewer cells 55 s), so a dense structure
keeps one level; several levels pay for sparse fine particles in large uniform regions, and above all make a
structure solvable whose uniform grid would not fit. Boxes of the fine levels are at least 8³ cells: with 4³ the
finest level of that packing fell into 7,900 boxes and its solve took twice as long.

Films (z not periodic) and particles whose conductivity tensors are turned in the box are not taken; MPSim then
uses its built-in solver and says so in the log.

## FANS (elasticity, CTE, the flow of the compression)

With `mpamr.problem = fans` the worker solves MPSim's voxel thermo-elasticity (`app/mpsim/solvers/fans.py`): the
same trilinear voxel elements (MPSim writes their element matrices, the B-bar matrix, the stiffnesses and the
symbol of the reference medium to files), the periodic displacement fluctuation by conjugate gradients preconditioned
with the exact inverse of the homogeneous reference medium in Fourier space (Leuschner and Fritzen, *Comput. Mech.*
62, 359-392 (2018), doi:10.1007/s00466-017-1501-5), the FFT that of AMReX (cuFFT on the GPU, FFTW on the CPU). K u
is gathered node by node from the 8 voxels around each node (no atomics: the same result every run). One run takes
the list of loads of one structure - the six strains and the temperature change of the elasticity and CTE, the two
or three load cases of a compression step with the previous step's solution as the first guess - and returns the
mean stress of each and the displacement, stress and strain fields asked for (`Fans.cpp` lists the inputs).

At the tolerances of a run (1e-6 and looser, `fans.single = 1`) the residual, the search direction and the FFT are kept
in single precision and the displacement in double: 70 bytes of device memory per voxel (300 before 5.17.0), 20 GB at
656³; a tighter tolerance keeps everything in double (120). The fields are written slab by slab. A grid that does not fit
ends with `"fits": false` and goes to MPSim's own FANS.

MPSim sends FANS to the worker only on the GPU, for grids of 40³ voxels and more, after a check of the GPU worker
against its own FANS (a 16³ two-phase cell, contrast 50, a thermal load: the mean stresses must agree to 1e-6 in double
and 1e-5 in single precision); on a
CPU it solves FANS itself. A failed worker run hands the structure back to MPSim's own FANS, with the reason in the
log. The GPU build carries the FFT (`MPSIM_AMR_FFT`, on with CUDA); the CPU build MPSim ships has none.

## Verification

- One level against the built-in finite volume: the same column to 1e-9–1e-12, the same energy split, and the same
  temperature and flux fields to float32 precision, with and without interface resistances, contact resistances
  and axis anisotropy (`selftest.py`, check "AMReX finite volume"; Linux and native Windows builds alike).
- Several levels on bimodal sphere packings (`bench/case.py`): within 0.05–0.7 % of the uniform finite volume for
  the particle-list source with contacts at the finest level (see the design review, section 8).

## Build

CPU (Linux / WSL, development): `scripts/build_wsl.sh`.
Windows (release): Visual Studio 2022 Build Tools (C++) and two conda environments from conda-forge -
`amrbuild` (`cmake ninja clang lld llvm-openmp`) for the CPU build and `amrbuild129` (`cmake ninja cuda-version=12.9
cuda-nvcc cuda-cudart-dev cuda-cccl cuda-profiler-api libcurand-dev libcusparse-dev`) for the GPU build - then
`scripts/build_windows.ps1 -CudaOnly` (GPU), `scripts/build_windows.ps1 -CpuOnly -Clang` (CPU, all threads) and
`scripts/install_bin.ps1` (both into `app/bin` with their runtime libraries).

- The CUDA executable carries code for every NVIDIA GPU of compute capability 6.0 and up (CUDA 12.9 is the last
  release with code for 6.x and 7.0 and among the first with 10.0 and 12.0) and links the CUDA runtime statically;
  a computer running it needs only the NVIDIA driver (527.41 or later for CUDA 12).
- The CPU executable is built by clang-cl with the LLVM OpenMP runtime (`libomp.dll` goes beside it): MSVC cannot
  compile AMReX with OpenMP, and its single-thread build (`-NoOpenMP`) is far slower than MPSim's built-in solver.
- Only AMReX's cell-centred solvers are built (`AMReX_LINEAR_SOLVERS_INCFLO` and `_EM` off): the nodal ones are not
  used, and MSVC needs hours for one of their files. `cmake/patch_amrex.cmake` makes AMReX's legacy `amrex.lib`
  alias a copy instead of a symbolic link, which Windows refuses without Developer Mode.

MPSim looks for `app/bin/mpsim_amr_cuda.exe` (used when an NVIDIA GPU is present) and `app/bin/mpsim_amr_cpu.exe`;
the environment variable `MPSIM_AMR_EXE` overrides both. Which solver takes a periodic finite-volume solve
(`options.fv_solver`):

- `auto` (default): `problem = fv` on the GPU where the worker runs there and the grid fits in 85 % (93 % when it runs alone) of the card's free
  memory; MPSim's built-in solver on every CPU core otherwise (38 bytes per voxel);
- `builtin`: never the GPU;
- `amrex`: the adaptive grid (`problem = conduction`), on the GPU or the CPU, where its memory fits (280 bytes per
  voxel and more); otherwise as `auto`.

Before its first solve the GPU worker is checked once against the built-in solver (a 24³ three-phase cell with
contrast 150, interface and contact resistances; the columns must agree to 1e-6); the answer is kept per installed
executable in the temporary folder. A GPU worker that fails the check, or stops on a CUDA error (no or an old
driver), is not used: the run says why in its log and continues on the CPU. Any other failure of the worker hands
that solve to the built-in solver, also with the reason in the log.

GMRES minimises the residual and the built-in conjugate gradients the energy-norm error, so the effective
conductivity converges with the residual in the first and with its square in the second; MPSim passes the worker a
tolerance 1000 times tighter than its own (192³ packing at tolerance 1e-6: built-in K within 3e-9 of the converged
value, the worker within 3e-9 with the tighter tolerance and 2e-6 without).
On the GPU independent solves run side by side as far as the card's memory goes, at most three: each reserves
its memory (44 bytes per voxel for `fv`, 400 for the adaptive grid) in a ledger the processes keep together (80 % of the card for MPSim, the rest for the
display and other programs), is told that share as its memory limit, and waits while it does not fit; a solve
larger than the share runs alone, and `fv` and `fans`, whose memory is known beforehand, may then take 93 % of the
memory free (FANS on 656³ voxels, 20.6 GB, on a 24 GB card). More would not help: kernels of different processes take turns on a GPU (NVIDIA's
MPS, which lets them share, is Linux only), so what overlaps is each solve's work on the CPU - starting the worker,
CUDA, reading the structure, building the grid. AMReX takes device memory as the solve needs it
(`amrex.the_arena_init_size = 0`) instead of three quarters of the card at start.

The GPU build carries machine code for every NVIDIA GPU family of compute capability 6.0 and up (Pascal, Volta,
Turing, Ampere, Ada, Hopper, Blackwell: 6.0, 7.0, 8.0, 8.6, 8.9, 9.0, 10.0, 12.0 - a family's code runs on its later
minor versions) and PTX of 12.0 for newer ones; AMReX does not support older GPUs (compute 5.x), which the check
before the first solve finds, and the run continues on the CPU.

## Inputs (AMReX ParmParse text)

| key | meaning |
|---|---|
| `mpamr.problem` | `conduction` (default: the adaptive grid), `fv` (the uniform grid, CG with the FFT) or `fans` (inputs in `Fans.cpp`) |
| `geometry.prob_hi` | box in µm (periodic in x, y, z); adaptive grid only |
| `mpamr.source` | `labels` (default) or `particles` (sphere list, prototype) |
| `mpamr.labels`, `mpamr.n` | uint8 voxel labels in NumPy C order, and their shape |
| `mpamr.cmask` | optional uint8 contact faces (bits 0-2: the face to the +x, +y, +z neighbour; bits 3-7: the class of the resin film) |
| `mpamr.nlab`, `mpamr.k` or `mpamr.kx/ky/kz` | conductivity of every label |
| `mpamr.rpair`, `mpamr.rcpair` | optional nlab × nlab resistances divided by the voxel size |
| `mpamr.levels` | `auto` (default) or the number of levels above the voxel level |
| `mpamr.amr_gain`, `mpamr.mem_gb` | auto: how many times fewer cells several levels must need (2), memory limit (GB, 0 none) |
| `mpamr.dirs`, `mpamr.tol`, `mpamr.max_iter` | directions (0 1 2), relative tolerance, iteration limit |
| `mpamr.fields` | file prefix: u and q of every direction at voxel resolution (float32) |
| `mpamr.result` | JSON result: tensor columns, energy split, levels, cells, timings, peak memory |
