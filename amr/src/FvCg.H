// The uniform periodic finite volume by conjugate gradients with the FFT (5.17.0): mpamr.problem = fv.
//
// The same discretisation and the same steps as MPSim's built-in solver (mpsim/solvers/conduction.py,
// solve_direction), kept lean so that a large grid stays inside the GPU's own memory: the conductance of a face is
// read from a table by the labels on its two sides whenever it is needed (no face arrays), the operator is applied
// twice per iteration instead of being stored, and the preconditioner - the exact inverse of the constant-coefficient
// Laplacian by FFT - works in single precision (the solution, the residual and the search direction stay in double,
// so the answer does not change). About 40 bytes per voxel, against 400 for the multigrid on AMReX's grid.
#ifndef MPSIM_AMR_FVCG_H_
#define MPSIM_AMR_FVCG_H_

namespace mpamr {

void run_fv ();

}  // namespace mpamr

#endif
