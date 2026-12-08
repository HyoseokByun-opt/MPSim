// FANS in the worker: MPSim's voxel thermo-elasticity (app/mpsim/solvers/fans.py) on AMReX - the same trilinear
// voxel elements (MPSim's element matrices, read from files), the periodic displacement fluctuation solved by
// conjugate gradients preconditioned with the exact inverse of a homogeneous reference medium in Fourier space
// (Leuschner and Fritzen, Comput. Mech. 62 (2018) 359-392), on the GPU with cuFFT or on the CPU with FFTW.
//
// One run solves a list of loads (macroscopic strain and temperature change) on one structure: the mean stress of
// each, and on request its displacement fluctuation, stress and total strain fields. MPSim's elasticity, CTE and the
// creeping flow of its compression (velocity in place of displacement) all call it.
#ifndef MPSIM_AMR_FANS_H_
#define MPSIM_AMR_FANS_H_

namespace mpamr {

// Reads the "fans." inputs (see Fans.cpp), solves, writes the result JSON and the fields asked for.
void run_fans ();

}  // namespace mpamr

#endif
