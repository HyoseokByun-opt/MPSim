#include <cstdint>
#include "Particles.H"

#include <AMReX.H>
#include <AMReX_Print.H>

#include <algorithm>
#include <cmath>
#include <fstream>

namespace mpamr {

void Particles::load (std::string const& file)
{
    std::ifstream f(file, std::ios::binary | std::ios::ate);
    if (!f) { amrex::Abort("mpsim_amr: cannot open the particle file " + file); }
    const auto bytes = static_cast<std::size_t>(f.tellg());
    if (bytes % (5 * sizeof(double)) != 0) { amrex::Abort("mpsim_amr: the particle file is not n x 5 float64"); }
    const std::size_t n = bytes / (5 * sizeof(double));
    std::vector<double> buf(5 * n);
    f.seekg(0);
    f.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(bytes));
    m_x.resize(n); m_y.resize(n); m_z.resize(n); m_r.resize(n); m_phase.resize(n);
    for (std::size_t m = 0; m < n; ++m) {
        m_x[m] = buf[5 * m]; m_y[m] = buf[5 * m + 1]; m_z[m] = buf[5 * m + 2];
        m_r[m] = buf[5 * m + 3]; m_phase[m] = static_cast<int>(std::lround(buf[5 * m + 4]));
    }
}

void Particles::build (const Real L[3], Real h, const int nfine[3], Real res, int finest, int nbc)
{
    const int n = size();
    // level per particle: the coarsest level whose cell is at most d / res (MPSim tetmesh.plan, counted from the top)
    m_need_h.resize(n);
    for (int m = 0; m < n; ++m) {
        const Real w = 2 * m_r[m];
        int lp = static_cast<int>(std::floor(std::log2(std::max(w / res / h, Real(1e-12))) + 1e-9));
        lp = std::clamp(lp, 0, finest);
        m_need_h[m] = finest - lp;
    }
    int nb[3];
    for (int d = 0; d < 3; ++d) {
        if (nfine[d] % nbc != 0) { amrex::Abort("mpsim_amr: the bin size must divide the grid"); }
        nb[d] = nfine[d] / nbc;
    }
    const Real bs = nbc * h;
    const std::int64_t nbin = static_cast<std::int64_t>(nb[0]) * nb[1] * nb[2];
    // every particle goes into each bin its bounding box touches (periodic images wrapped)
    std::vector<std::int64_t> count(nbin + 1, 0);
    auto for_bins = [&] (int m, auto&& fn) {
        const Real c[3] = {m_x[m], m_y[m], m_z[m]};
        int lo[3], hi[3];
        for (int d = 0; d < 3; ++d) {
            lo[d] = static_cast<int>(std::floor((c[d] - m_r[m]) / bs));
            hi[d] = static_cast<int>(std::floor((c[d] + m_r[m]) / bs));
            if (hi[d] - lo[d] + 1 > nb[d]) { lo[d] = 0; hi[d] = nb[d] - 1; }
        }
        for (int i = lo[0]; i <= hi[0]; ++i) {
        for (int j = lo[1]; j <= hi[1]; ++j) {
        for (int k = lo[2]; k <= hi[2]; ++k) {
            fn((static_cast<std::int64_t>(wrap_index(i, nb[0])) * nb[1] + wrap_index(j, nb[1])) * nb[2] + wrap_index(k, nb[2]));
        }}}
    };
    for (int m = 0; m < n; ++m) { for_bins(m, [&] (std::int64_t b) { ++count[b + 1]; }); }
    for (std::int64_t b = 0; b < nbin; ++b) { count[b + 1] += count[b]; }
    if (count[nbin] > INT_MAX) { amrex::Abort("mpsim_amr: too many particle-bin entries"); }
    std::vector<int> item(static_cast<std::size_t>(count[nbin]));
    std::vector<std::int64_t> fill(count.begin(), count.end() - 1);
    for (int m = 0; m < n; ++m) { for_bins(m, [&] (std::int64_t b) { item[fill[b]++] = m; }); }
    // items of a bin in increasing particle order (phase_at keeps the lowest index; the order is already so)
    std::vector<int> start(count.begin(), count.end());

    auto up = [] (auto const& src, auto& dst) {
        dst.resize(src.size());
        amrex::Gpu::copyAsync(amrex::Gpu::hostToDevice, src.begin(), src.end(), dst.begin());
    };
    up(m_x, d_x); up(m_y, d_y); up(m_z, d_z); up(m_r, d_r); up(m_phase, d_phase); up(m_need_h, d_need);
    up(start, d_bstart); up(item, d_bitem);
    amrex::Gpu::streamSynchronize();

    m_view.x = d_x.data(); m_view.y = d_y.data(); m_view.z = d_z.data(); m_view.r = d_r.data();
    m_view.phase = d_phase.data(); m_view.need = d_need.data();
    m_view.bstart = d_bstart.data(); m_view.bitem = d_bitem.data();
    for (int d = 0; d < 3; ++d) { m_view.nb[d] = nb[d]; m_view.nfine[d] = nfine[d]; m_view.L[d] = L[d]; }
    m_view.nbc = nbc;
    m_view.h = h;
    amrex::Print() << "mpsim_amr: " << n << " particles, " << nbin << " bins of " << nbc << " cells, "
                   << count[nbin] << " entries\n";
}

}  // namespace mpamr
