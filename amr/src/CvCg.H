// The complex admittivity sigma + j w eps of a voxel structure (5.18.0): mpamr.problem = cv.
//
// The discretisation and the steps of MPSim's built-in solver (mpsim/solvers/complex_cond.py): the finite volume of the
// steady conduction in complex arithmetic, conjugate orthogonal conjugate gradients (the matrix is complex symmetric, not
// Hermitian) preconditioned with the FFT inverse of the constant-coefficient Laplacian over a complex reference value, in
// single precision. The cases of a frequency sweep - every frequency and direction - are solved in one run.
#ifndef MPSIM_AMR_CVCG_H_
#define MPSIM_AMR_CVCG_H_

namespace mpamr {

void run_cv ();

}  // namespace mpamr

#endif
