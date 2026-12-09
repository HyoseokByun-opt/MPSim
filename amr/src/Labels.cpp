#include <cstdint>
#include "Labels.H"

#include <AMReX.H>
#include <AMReX_Print.H>

#include <fstream>

namespace mpamr {

namespace {
void read_raw (std::string const& file, amrex::Vector<std::uint8_t>& out, std::int64_t n)
{
    std::ifstream f(file, std::ios::binary | std::ios::ate);
    if (!f) { amrex::Abort("mpsim_amr: cannot open " + file); }
    if (static_cast<std::int64_t>(f.tellg()) != n) { amrex::Abort("mpsim_amr: " + file + " is not n0*n1*n2 bytes"); }
    out.resize(n);
    f.seekg(0);
    f.read(reinterpret_cast<char*>(out.data()), n);
}
}  // namespace

void Labels::load (std::string const& lab_file, std::string const& cmask_file, const int n[3])
{
    const std::int64_t nv = static_cast<std::int64_t>(n[0]) * n[1] * n[2];
    read_raw(lab_file, m_lab_h, nv);
    m_lab_d.resize(nv);
    amrex::Gpu::copyAsync(amrex::Gpu::hostToDevice, m_lab_h.begin(), m_lab_h.end(), m_lab_d.begin());
    if (!cmask_file.empty()) {
        read_raw(cmask_file, m_cmask_h, nv);
        m_cmask_d.resize(nv);
        amrex::Gpu::copyAsync(amrex::Gpu::hostToDevice, m_cmask_h.begin(), m_cmask_h.end(), m_cmask_d.begin());
    }
    amrex::Gpu::streamSynchronize();
    m_view.lab = m_lab_d.data();
    m_view.cmask = m_cmask_h.empty() ? nullptr : m_cmask_d.data();
    for (int d = 0; d < 3; ++d) { m_view.n[d] = n[d]; }
}

void Labels::build_pyramid (int finest)
{
    m_mixed_d.clear();
    m_mixed_d.resize(finest);
    m_mixed_count.assign(finest, 0);
    if (finest == 0) { return; }
    // host view (the labels are on the host too)
    LabelView hv = m_view;
    hv.lab = m_lab_h.data();
    hv.cmask = m_cmask_h.empty() ? nullptr : m_cmask_h.data();
    const int* n = m_view.n;
    // level finest-1: cells of 2 voxels; a cell is mixed when one of its voxels differs from a face neighbour or
    // touches a contact face
    int m[3] = {n[0] / 2, n[1] / 2, n[2] / 2};
    amrex::Vector<std::uint8_t> cur(static_cast<std::size_t>(m[0]) * m[1] * m[2]);
#ifdef AMREX_USE_OMP
#pragma omp parallel for
#endif
    for (int I = 0; I < m[0]; ++I) {
        for (int J = 0; J < m[1]; ++J) {
            for (int K = 0; K < m[2]; ++K) {
                std::uint8_t mixed = 0;
                for (int c = 0; c < 8 && !mixed; ++c) {
                    const int i = 2 * I + (c & 1), j = 2 * J + ((c >> 1) & 1), k = 2 * K + ((c >> 2) & 1);
                    const int a = hv.label(i, j, k);
                    if (hv.label(i + 1, j, k) != a || hv.label(i - 1, j, k) != a ||
                        hv.label(i, j + 1, k) != a || hv.label(i, j - 1, k) != a ||
                        hv.label(i, j, k + 1) != a || hv.label(i, j, k - 1) != a) { mixed = 1; }
                    if (hv.cmask != nullptr) {
                        if (hv.cmask[hv.index(i, j, k)] != 0 || hv.contact(i - 1, j, k, 0) ||
                            hv.contact(i, j - 1, k, 1) || hv.contact(i, j, k - 1, 2)) { mixed = 1; }
                    }
                }
                cur[(static_cast<std::size_t>(I) * m[1] + J) * m[2] + K] = mixed;
            }
        }
    }
    for (int lev = finest - 1; lev >= 0; --lev) {
        std::int64_t cnt = 0;
        for (auto v : cur) { cnt += v; }
        m_mixed_count[lev] = cnt;
        m_mixed_d[lev].resize(cur.size());
        amrex::Gpu::copyAsync(amrex::Gpu::hostToDevice, cur.begin(), cur.end(), m_mixed_d[lev].begin());
        amrex::Gpu::streamSynchronize();
        if (lev == 0) { break; }
        const int p[3] = {m[0] / 2, m[1] / 2, m[2] / 2};
        amrex::Vector<std::uint8_t> up(static_cast<std::size_t>(p[0]) * p[1] * p[2]);
#ifdef AMREX_USE_OMP
#pragma omp parallel for
#endif
        for (int I = 0; I < p[0]; ++I) {
            for (int J = 0; J < p[1]; ++J) {
                for (int K = 0; K < p[2]; ++K) {
                    std::uint8_t v = 0;
                    for (int c = 0; c < 8; ++c) {
                        v |= cur[(static_cast<std::size_t>(2 * I + (c & 1)) * m[1] + 2 * J + ((c >> 1) & 1)) * m[2]
                                 + 2 * K + ((c >> 2) & 1)];
                    }
                    up[(static_cast<std::size_t>(I) * p[1] + J) * p[2] + K] = v;
                }
            }
        }
        cur.swap(up);
        for (int d = 0; d < 3; ++d) { m[d] = p[d]; }
    }
}

void Materials::set (int nlab, amrex::Vector<Real> const& k_axes, amrex::Vector<Real> const& rpair,
                     amrex::Vector<Real> const& rcpair)
{
    if (static_cast<int>(k_axes.size()) != 3 * nlab) { amrex::Abort("mpsim_amr: k needs 3 * nlab values"); }
    for (Real v : k_axes) { if (!(v > 0)) { amrex::Abort("mpsim_amr: every conductivity must be > 0"); } }
    m_k_h = k_axes;
    auto up = [] (amrex::Vector<Real> const& src, amrex::Gpu::DeviceVector<Real>& dst) {
        dst.resize(src.size());
        if (!src.empty()) { amrex::Gpu::copyAsync(amrex::Gpu::hostToDevice, src.begin(), src.end(), dst.begin()); }
    };
    up(k_axes, m_k);
    if (!rpair.empty() && static_cast<int>(rpair.size()) != nlab * nlab) { amrex::Abort("mpsim_amr: rpair size"); }
    // rcpair: nlab * nlab (the regions' contact resistance) or nlab * nlab * ncls (with the film classes, 5.16.0)
    if (!rcpair.empty() && static_cast<int>(rcpair.size()) % (nlab * nlab) != 0) { amrex::Abort("mpsim_amr: rcpair size"); }
    up(rpair, m_rpair);
    up(rcpair, m_rcpair);
    amrex::Gpu::streamSynchronize();
    m_view.nlab = nlab;
    m_view.k = m_k.data();
    m_view.rpair = rpair.empty() ? nullptr : m_rpair.data();
    m_view.rcpair = rcpair.empty() ? nullptr : m_rcpair.data();
    m_view.ncls = rcpair.empty() ? 1 : static_cast<int>(rcpair.size()) / (nlab * nlab);
}

}  // namespace mpamr
