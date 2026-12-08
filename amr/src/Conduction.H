// Steady conduction in the periodic cell on the AMR levels: the effective conductivity tensor.
//
// For a unit macroscopic gradient G = e_j the temperature is T = G.x + phi with phi periodic, and
//     -div(B grad phi) = div(B G)
// with B the face conductances of MPSim's finite volume (conduction.py): the two half cells in series plus the
// interface and contact resistances (Labels.H, face_resistance). Faces of a coarse level that a finer level covers,
// and the faces on the coarse-fine boundary, take the area mean of the fine faces, so the load and the operator see
// the same conductances and the composite problem is conservative. AMReX's MLABecLaplacian solves it (a = 0, b = 1,
// all boundaries periodic: singular, solvable because the load sums to zero) by GMRES with an MLMG V-cycle as the
// preconditioner. K e_j = -<q>, the volume mean of the face fluxes over the cells no finer level covers.
#ifndef MPSIM_AMR_CONDUCTION_H_
#define MPSIM_AMR_CONDUCTION_H_

#include "AmrGrid.H"
#include "Labels.H"

#include <AMReX_Array.H>
#include <AMReX_MultiFab.H>
#include <AMReX_iMultiFab.H>

#include <string>

namespace mpamr {

struct SolveOptions {
    amrex::Real tol_rel = 1e-8;
    int max_iter = 200;
    int verbose = 1;
    int bottom_verbose = 0;
    int max_order = 2;                    // coarse-fine interpolation order
    std::string bottom = "algmg";         // AMReX's algebraic multigrid at the bottom of the V-cycle
    std::string method = "gmres";         // GMRES preconditioned by one MLMG V-cycle, or "mlmg" (V-cycles alone)
    std::string mg_type = "geometric";    // AMR level 0: geometric, algebraic (AMReX AlgMG) or hybrid
    int smooth = 2;                       // pre- and post-smoothing sweeps of a V-cycle
    int restart = 30;                     // GMRES restart length
    std::string field_prefix;             // when set: u and q of every direction at voxel resolution (float32)
};

struct DirectionResult {
    int dir = 0;
    amrex::Real K[3] = {0, 0, 0};         // column j of the tensor: -<q> for G = e_j
    int iterations = 0;
    amrex::Real residual = 0;
    bool converged = true;
    double seconds = 0;
    amrex::Vector<amrex::Real> energy;    // per label, then the interfaces (MPSim's energy split)
    amrex::Real hill_mandel_gap = 0;      // |<q.grad T> - K_jj| / K_jj
};

class Conduction {
public:
    Conduction (AmrGrid& grid, MaterialView mat);
    DirectionResult solve (int dir, SolveOptions const& opt);
    [[nodiscard]] amrex::Real volume_fraction (int label) const;   // of the composite grid

    // public only because nvcc requires it of a function holding a device lambda
    void define_level (int lev, CellSource const& src);
    void write_fields (amrex::Vector<amrex::MultiFab> const& phi,
                       amrex::Vector<amrex::Array<amrex::MultiFab, AMREX_SPACEDIM>> const& q,
                       std::string const& prefix) const;
    [[nodiscard]] amrex::MultiFab to_finest (amrex::Vector<amrex::MultiFab const*> const& data) const;

private:
    AmrGrid& m_grid;
    MaterialView m_mat;
    int m_nlev;
    amrex::Vector<amrex::iMultiFab> m_lab;                               // cell label (1 ghost)
    amrex::Vector<amrex::Array<amrex::MultiFab, AMREX_SPACEDIM>> m_B;    // face conductances
    amrex::Vector<amrex::iMultiFab> m_valid;                             // 1 where no finer level covers the cell
};

}  // namespace mpamr

#endif
