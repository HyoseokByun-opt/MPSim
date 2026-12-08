#include <cstdint>
#include "AmrGrid.H"

#include <AMReX_MultiFabUtil.H>
#include <AMReX_TagBox.H>

namespace mpamr {

using namespace amrex;

AmrGrid::AmrGrid (CellSource const& src, Vector<const std::uint8_t*> mixed, int contact)
    : AmrCore(), m_src(src), m_mixed(std::move(mixed)), m_contact(contact)
{
    for (int lev = 0; lev < max_level; ++lev) {
        if (ref_ratio[lev] != IntVect(2)) { amrex::Abort("mpsim_amr: the refinement ratio must be 2"); }
    }
}

void AmrGrid::ErrorEst (int lev, TagBoxArray& tags, Real, int)
{
    const int s = 1 << (max_level - lev);       // voxels per cell of this level
    auto const& ta = tags.arrays();
    if (m_src.from_labels) {
        const std::uint8_t* mixed = m_mixed[lev];
        const int m0 = m_src.lv.n[0] / s, m1 = m_src.lv.n[1] / s, m2 = m_src.lv.n[2] / s;
        ParallelFor(tags, [=] AMREX_GPU_DEVICE (int b, int i, int j, int k) noexcept
        {
            int ii = i % m0, jj = j % m1, kk = k % m2;
            ii += ii < 0 ? m0 : 0; jj += jj < 0 ? m1 : 0; kk += kk < 0 ? m2 : 0;
            if (mixed[(static_cast<std::int64_t>(ii) * m1 + jj) * m2 + kk]) { ta[b](i, j, k) = TagBox::SET; }
        });
    } else {
        const ParticleView pv = m_src.pv;
        const int contact = m_contact;
        const int finest = max_level;
        ParallelFor(tags, [=] AMREX_GPU_DEVICE (int b, int i, int j, int k) noexcept
        {
            if (level_needed(pv, i, j, k, s, contact, finest) > lev) { ta[b](i, j, k) = TagBox::SET; }
        });
    }
    Gpu::streamSynchronize();
}

void AmrGrid::MakeNewLevelFromScratch (int, Real, const BoxArray&, const DistributionMapping&) {}

void AmrGrid::MakeNewLevelFromCoarse (int, Real, const BoxArray&, const DistributionMapping&)
{
    amrex::Abort("mpsim_amr: regridding is not used");
}

void AmrGrid::RemakeLevel (int, Real, const BoxArray&, const DistributionMapping&)
{
    amrex::Abort("mpsim_amr: regridding is not used");
}

Vector<std::int64_t> AmrGrid::valid_cells () const
{
    Vector<std::int64_t> out(finest_level + 1);
    for (int lev = 0; lev <= finest_level; ++lev) {
        std::int64_t n = grids[lev].numPts();
        if (lev < finest_level) { n -= grids[lev + 1].numPts() / 8; }
        out[lev] = n;
    }
    return out;
}

}  // namespace mpamr
