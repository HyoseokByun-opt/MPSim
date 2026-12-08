// The adaptive grid: AMReX levels made from MPSim's structure without a uniform solver array. Two sources:
//   labels    - MPSim's voxel labels; a cell stays coarse only inside a uniform region (Labels.H)
//   particles - a sphere list; surfaces at d / res, contacts at the finest level (Particles.H)
#ifndef MPSIM_AMR_AMRGRID_H_
#define MPSIM_AMR_AMRGRID_H_

#include <cstdint>
#include "Labels.H"
#include "Particles.H"

#include <AMReX_AmrCore.H>
#include <AMReX_MultiFab.H>

namespace mpamr {

// what the cells are made of (trivially copyable: captured by the device kernels)
struct CellSource {
    bool from_labels = true;
    LabelView lv;                                  // labels mode
    ParticleView pv;                               // particles mode

    // the label of cell (i, j, k) of a level whose cells are s voxels wide (finest cell = voxel of size h)
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    int cell_label (int i, int j, int k, int s) const noexcept
    {
        if (from_labels) { return lv.label(s * i, s * j, s * k); }
        const Real hs = pv.h * s;
        return phase_at(pv, (i + Real(0.5)) * hs, (j + Real(0.5)) * hs, (k + Real(0.5)) * hs);
    }
};

class AmrGrid : public amrex::AmrCore {
public:
    // AmrCore reads amr.* and geometry.* (n_cell, max_level, ref_ratio, blocking_factor, max_grid_size,
    // n_error_buf, grid_eff, prob_lo/hi, is_periodic) from the inputs.
    // mixed: labels mode, the "not uniform" flags of levels 0..max_level-1 (device); contact: particles mode
    AmrGrid (CellSource const& src, amrex::Vector<const std::uint8_t*> mixed, int contact);

    void ErrorEst (int lev, amrex::TagBoxArray& tags, amrex::Real time, int ngrow) override;
    void MakeNewLevelFromScratch (int lev, amrex::Real time, const amrex::BoxArray& ba,
                                  const amrex::DistributionMapping& dm) override;
    void MakeNewLevelFromCoarse (int, amrex::Real, const amrex::BoxArray&, const amrex::DistributionMapping&) override;
    void RemakeLevel (int, amrex::Real, const amrex::BoxArray&, const amrex::DistributionMapping&) override;
    void ClearLevel (int) override {}

    [[nodiscard]] amrex::Vector<std::int64_t> valid_cells () const;   // cells of each level not covered by a finer one
    [[nodiscard]] CellSource const& source () const noexcept { return m_src; }
    [[nodiscard]] int ratio_to_finest (int lev) const noexcept { return 1 << (max_level - lev); }

private:
    CellSource m_src;
    amrex::Vector<const std::uint8_t*> m_mixed;
    int m_contact;
};

}  // namespace mpamr

#endif
