// Particle geometry for the AMR worker: spheres in a periodic box, a bin hash for point and box queries, and the
// tagging rule of MPSim's graded mesh (tetmesh.plan / _octree) in AMR level terms.
#ifndef MPSIM_AMR_PARTICLES_H_
#define MPSIM_AMR_PARTICLES_H_

#include <AMReX_Gpu.H>
#include <AMReX_GpuContainers.H>
#include <AMReX_REAL.H>
#include <AMReX_Vector.H>

#include <climits>
#include <cmath>
#include <string>

namespace mpamr {

using amrex::Real;

// A device view of the particles and their bins. The bins are cubes of nbc finest cells aligned with the grid, so a
// cell of any level lies in a whole number of bins and every lookup is in integer index space.
struct ParticleView {
    const Real* x = nullptr;
    const Real* y = nullptr;
    const Real* z = nullptr;
    const Real* r = nullptr;
    const int* phase = nullptr;   // material index of the particle (0 is the matrix)
    const int* need = nullptr;    // the AMR level its surface asks for
    const int* bstart = nullptr;  // first item of each bin (nbin + 1)
    const int* bitem = nullptr;   // particle indices, bin by bin
    int nb[3] = {1, 1, 1};        // bins along each axis
    int nbc = 1;                  // finest cells along a bin edge
    int nfine[3] = {1, 1, 1};     // finest cells along each axis
    Real h = 1;                   // finest cell size
    Real L[3] = {1, 1, 1};        // box (periodic in all three directions)
};

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real min_image (Real d, Real L) noexcept { return d - L * std::floor(d / L + Real(0.5)); }

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
int wrap_index (int i, int n) noexcept { i %= n; return i < 0 ? i + n : i; }

// The material at a point: the lowest-numbered particle that contains it, 0 (matrix) when none does. The same rule
// rasterises the uniform reference (bench/reference.py), so a single-level run reproduces the uniform voxel model.
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
int phase_at (ParticleView const& pv, Real px, Real py, Real pz) noexcept
{
    const Real bs = pv.nbc * pv.h;
    const int bi = wrap_index(static_cast<int>(std::floor(px / bs)), pv.nb[0]);
    const int bj = wrap_index(static_cast<int>(std::floor(py / bs)), pv.nb[1]);
    const int bk = wrap_index(static_cast<int>(std::floor(pz / bs)), pv.nb[2]);
    const int b = (bi * pv.nb[1] + bj) * pv.nb[2] + bk;
    int best = INT_MAX;
    int ph = 0;
    for (int q = pv.bstart[b]; q < pv.bstart[b + 1]; ++q) {
        const int m = pv.bitem[q];
        if (m >= best) { continue; }
        const Real dx = min_image(px - pv.x[m], pv.L[0]);
        const Real dy = min_image(py - pv.y[m], pv.L[1]);
        const Real dz = min_image(pz - pv.z[m], pv.L[2]);
        if (dx * dx + dy * dy + dz * dz < pv.r[m] * pv.r[m]) { best = m; ph = pv.phase[m]; }
    }
    return ph;
}

// The level a cell needs. The cell is (i, j, k) of a level whose cells are s finest cells wide. Every particle whose
// surface passes through the cell asks for its own level (cells of d / res at its surface); where two or more
// particle surfaces pass through one cell (a contact or a narrow gap) the cell asks for `contact` levels more,
// as in MPSim's graded mesh. Returns 0 when no surface passes through the cell.
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
int level_needed (ParticleView const& pv, int i, int j, int k, int s, int contact, int finest) noexcept
{
    const Real hs = pv.h * s;
    const Real hh = Real(0.5) * hs;
    const Real cx = (i + Real(0.5)) * hs, cy = (j + Real(0.5)) * hs, cz = (k + Real(0.5)) * hs;
    const int b0i = (i * s) / pv.nbc, b1i = ((i + 1) * s - 1) / pv.nbc;
    const int b0j = (j * s) / pv.nbc, b1j = ((j + 1) * s - 1) / pv.nbc;
    const int b0k = (k * s) / pv.nbc, b1k = ((k + 1) * s - 1) / pv.nbc;
    int need = 0;
    int first = -1;
    bool two = false;
    for (int bi = b0i; bi <= b1i; ++bi) {
    for (int bj = b0j; bj <= b1j; ++bj) {
    for (int bk = b0k; bk <= b1k; ++bk) {
        const int b = (wrap_index(bi, pv.nb[0]) * pv.nb[1] + wrap_index(bj, pv.nb[1])) * pv.nb[2]
                      + wrap_index(bk, pv.nb[2]);
        for (int q = pv.bstart[b]; q < pv.bstart[b + 1]; ++q) {
            const int m = pv.bitem[q];
            const Real ax = std::abs(min_image(pv.x[m] - cx, pv.L[0]));
            const Real ay = std::abs(min_image(pv.y[m] - cy, pv.L[1]));
            const Real az = std::abs(min_image(pv.z[m] - cz, pv.L[2]));
            const Real ex = ax > hh ? ax - hh : Real(0);
            const Real ey = ay > hh ? ay - hh : Real(0);
            const Real ez = az > hh ? az - hh : Real(0);
            const Real dmin2 = ex * ex + ey * ey + ez * ez;
            const Real dmax2 = (ax + hh) * (ax + hh) + (ay + hh) * (ay + hh) + (az + hh) * (az + hh);
            const Real r2 = pv.r[m] * pv.r[m];
            if (dmin2 < r2 && r2 < dmax2) {            // the sphere's surface passes through the cell
                if (pv.need[m] > need) { need = pv.need[m]; }
                if (first < 0) { first = m; } else if (m != first) { two = true; }
            }
        }
    }}}
    if (two) { need = need + contact < finest ? need + contact : finest; }
    return need;
}

// Host side: the particles (read from MPSim's binary list) and their bins in device memory.
class Particles {
public:
    // file: float64 records (x, y, z, r, phase) in µm; L: box; h: finest cell; nfine: finest cells per axis;
    // res: cells across a particle at its surface; finest: the finest AMR level.
    void load (std::string const& file);
    void build (const Real L[3], Real h, const int nfine[3], Real res, int finest, int nbc);
    [[nodiscard]] ParticleView view () const noexcept { return m_view; }
    [[nodiscard]] int size () const noexcept { return static_cast<int>(m_x.size()); }
    [[nodiscard]] Real min_diameter () const noexcept
    {
        Real d = 1e300;
        for (Real r : m_r) { d = r < Real(0.5) * d ? 2 * r : d; }
        return d;
    }
    [[nodiscard]] amrex::Vector<int> const& need_host () const noexcept { return m_need_h; }

private:
    amrex::Vector<Real> m_x, m_y, m_z, m_r;
    amrex::Vector<int> m_phase, m_need_h;
    amrex::Gpu::DeviceVector<Real> d_x, d_y, d_z, d_r;
    amrex::Gpu::DeviceVector<int> d_phase, d_need, d_bstart, d_bitem;
    ParticleView m_view;
};

}  // namespace mpamr

#endif
