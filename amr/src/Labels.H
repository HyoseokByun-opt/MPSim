// MPSim's voxel model as the source of the adaptive grid: the label of every voxel (uint8), the contact faces
// between particles (uint8 bit mask, bit d = the face to the +d neighbour) and the material table. Any structure
// MPSim makes (particles of any shape, images, networks, pressed beds) comes this way.
//
// A cell coarser than a voxel is allowed only where its voxels and their face neighbours all carry one label and
// no contact face: every interface and every contact stays at voxel resolution, so the composite grid discretises
// the same faces as MPSim's uniform finite volume and coarsens only the inside of uniform regions.
#ifndef MPSIM_AMR_LABELS_H_
#define MPSIM_AMR_LABELS_H_

#include <AMReX_Gpu.H>
#include <AMReX_GpuContainers.H>
#include <AMReX_REAL.H>
#include <AMReX_Vector.H>

#include <cstdint>
#include <string>

namespace mpamr {

using amrex::Real;

// Conductivity of each label along x, y, z (k[d * nlab + a]), the interface resistance between two labels (on every
// face between them) and the contact resistance (on flagged contact faces), both divided by the voxel size -
// MPSim's rpair and rcpair (conduction.solve_direction). Device pointers.
struct MaterialView {
    int nlab = 1;
    const Real* k = nullptr;
    const Real* rpair = nullptr;     // nlab * nlab, or nullptr
    const Real* rcpair = nullptr;    // nlab * nlab * ncls, or nullptr
    int ncls = 1;                    // film classes of a contact face (5.16.0): 1 = the regions' contact resistance only
};

struct LabelView {
    const std::uint8_t* lab = nullptr;
    const std::uint8_t* cmask = nullptr;    // nullptr when there are no contact faces
    int n[3] = {1, 1, 1};

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    std::int64_t index (int i, int j, int k) const noexcept
    {
        i %= n[0]; if (i < 0) { i += n[0]; }
        j %= n[1]; if (j < 0) { j += n[1]; }
        k %= n[2]; if (k < 0) { k += n[2]; }
        return (static_cast<std::int64_t>(i) * n[1] + j) * n[2] + k;   // NumPy C order, axis 0 = x
    }
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    int label (int i, int j, int k) const noexcept { return lab[index(i, j, k)]; }
    // whether the face between voxel (i,j,k) and its +d neighbour is a contact between two particles
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    bool contact (int i, int j, int k, int d) const noexcept
    {
        return cmask != nullptr && ((cmask[index(i, j, k)] >> d) & 1);
    }
    // the resin-film class of the voxel's contact faces (bits 3-7 of the mask; 0 = a true contact), MPSim films.py
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    int film_class (int i, int j, int k) const noexcept
    {
        return cmask == nullptr ? 0 : static_cast<int>(cmask[index(i, j, k)] >> 3);
    }
};

// The face resistance of MPSim's finite volume between labels a and b (the two half cells in series, plus the
// interface resistance between different labels, plus the contact resistance on a contact face), for a face of a
// cell `ratio` voxels wide (resistances per voxel size scale with 1/ratio; coarse faces never carry them).
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real face_resistance (MaterialView const& m, int d, int a, int b, bool contact, Real ratio, int fclass = 0) noexcept
{
    Real r = Real(0.5) / m.k[d * m.nlab + a] + Real(0.5) / m.k[d * m.nlab + b];
    if (a != b && m.rpair != nullptr) { r += m.rpair[a * m.nlab + b] / ratio; }
    if (contact && m.rcpair != nullptr) {
        // the contact resistance of the regions (class 0), or the resin film of the face's class
        const int c = (m.ncls > 1 && fclass < m.ncls) ? fclass : 0;
        r += m.rcpair[(a * m.nlab + b) * m.ncls + c] / ratio;
    }
    return r;
}

class Materials {
public:
    // k_axes: 3 * nlab values (x values of every label, then y, then z); rpair, rcpair: nlab * nlab or empty
    void set (int nlab, amrex::Vector<Real> const& k_axes, amrex::Vector<Real> const& rpair,
              amrex::Vector<Real> const& rcpair);
    [[nodiscard]] MaterialView view () const noexcept { return m_view; }
    [[nodiscard]] Real k_host (int d, int a) const noexcept { return m_k_h[d * m_view.nlab + a]; }

private:
    amrex::Vector<Real> m_k_h;
    amrex::Gpu::DeviceVector<Real> m_k, m_rpair, m_rcpair;
    MaterialView m_view;
};

class Labels {
public:
    // labels: raw uint8 file of n0*n1*n2 values (C order); cmask: same size or empty
    void load (std::string const& lab_file, std::string const& cmask_file, const int n[3]);
    // the "not uniform" flag of every cell of levels 0..finest-1 (cells of 2^(finest-lev) voxels)
    void build_pyramid (int finest);
    [[nodiscard]] LabelView view () const noexcept { return m_view; }
    // device pointer to the flags of a level (cells of that level, C order over its index space)
    [[nodiscard]] const std::uint8_t* mixed (int lev) const noexcept { return m_mixed_d[lev].data(); }
    [[nodiscard]] amrex::Vector<std::int64_t> const& mixed_count () const noexcept { return m_mixed_count; }

private:
    amrex::Vector<std::uint8_t> m_lab_h, m_cmask_h;
    amrex::Gpu::DeviceVector<std::uint8_t> m_lab_d, m_cmask_d;
    amrex::Vector<amrex::Gpu::DeviceVector<std::uint8_t>> m_mixed_d;
    amrex::Vector<std::int64_t> m_mixed_count;
    LabelView m_view;
};

}  // namespace mpamr

#endif
