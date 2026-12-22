// mpsim_amr: effective conductivity of a periodic composite on an adaptive (AMReX block-structured) grid.
//
//   mpsim_amr inputs.txt [key=value ...]
//
// The inputs are AMReX ParmParse text written by MPSim (mpsim/solvers/amr_fv.py):
//   geometry.prob_hi       box (µm; prob_lo = 0, periodic in x, y, z)
//   mpamr.source           labels (MPSim's voxel model, default) | particles (a sphere list)
//   labels:  mpamr.labels (uint8 raw, C order), mpamr.n (n0 n1 n2), mpamr.cmask (optional uint8 contact faces),
//            mpamr.nlab, mpamr.kx / ky / kz (nlab each) or mpamr.k (isotropic), mpamr.rpair, mpamr.rcpair
//            (nlab*nlab, resistance / voxel size, optional)
//   particles: mpamr.particles (float64 x y z r phase), mpamr.k, mpamr.h (finest cell), mpamr.res, mpamr.contact
//   mpamr.levels           auto (default) or a number: levels above the finest (voxel) one. Auto builds the grid
//                          for every possible number and keeps the uniform one unless a hierarchy has at most
//                          1/amr_gain of its cells (ghost cells counted; a composite solve costs more per cell) or
//                          the uniform grid does not fit in mem_gb; among those, the fewest cells
//   mpamr.amr_gain         2: how many times fewer cells several levels need to be taken (measured 1.6x per cell)
//   mpamr.mem_gb           memory the solve may use (0: no limit; on a GPU the free device memory also bounds it)
//   mpamr.dirs, mpamr.tol, mpamr.max_iter, mpamr.method, mpamr.bottom, mpamr.mg_type, mpamr.verbose
//   mpamr.fields           prefix: u and q of every direction at voxel resolution (float32 files)
//   mpamr.result           JSON result file
//   mpamr.problem          conduction (default), fv: the uniform grid by conjugate gradients with the FFT (FvCg.cpp),
//                          or fans: MPSim's voxel thermo-elasticity (inputs in Fans.cpp)
#include <cstdint>
#include "AmrGrid.H"
#include "Conduction.H"
#include "CvCg.H"
#include "Fans.H"
#include "FvCg.H"
#include "Labels.H"
#include "Particles.H"

#include <AMReX.H>
#include <AMReX_FabArray.H>
#include <AMReX_Gpu.H>
#include <AMReX_ParmParse.H>
#include <AMReX_Print.H>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <memory>
#include <numeric>
#include <sstream>

using namespace amrex;

namespace {

std::string num (double v)
{
    std::ostringstream s;
    s << std::setprecision(17) << v;
    return s.str();
}

int pow2_dividing (int n, int cap)
{
    int b = 1;
    while (b < cap && n % (2 * b) == 0) { b *= 2; }
    return b;
}

void set_amr_params (int L, int const n[3], int bf0, int bff, int mgs, int nbuf, Real geff)
{
    ParmParse pa("amr");
    for (const char* key : {"n_cell", "max_level", "ref_ratio", "blocking_factor", "max_grid_size",
                            "n_error_buf", "grid_eff"}) { pa.remove(key); }
    pa.addarr("n_cell", std::vector<int>{n[0] >> L, n[1] >> L, n[2] >> L});
    pa.add("max_level", L);
    pa.add("ref_ratio", 2);
    std::vector<int> bf(L + 1);
    for (int l = 0; l <= L; ++l) {
        // a power of two that divides every edge of the level (a grid of 21 x 21 x 18 takes 1)
        const int nl = std::gcd(std::gcd((n[0] >> L) << l, (n[1] >> L) << l), (n[2] >> L) << l);
        bf[l] = l == 0 ? bf0 : std::min(bff, pow2_dividing(nl, bff));
    }
    pa.addarr("blocking_factor", bf);
    pa.add("max_grid_size", mgs);
    pa.add("n_error_buf", nbuf);
    pa.add("grid_eff", geff);
}

// cells and ghost cells (one layer) of a grid hierarchy: the storage and work the solve will have
double grid_cost (mpamr::AmrGrid const& g)
{
    double c = 0;
    for (int lev = 0; lev <= g.finestLevel(); ++lev) {
        const BoxArray& ba = g.boxArray(lev);
        for (int b = 0; b < ba.size(); ++b) { c += static_cast<double>(amrex::grow(ba[b], 1).numPts()); }
    }
    return c;
}

int levels_possible (int const n[3])
{
    int L = 0;
    while (L < 6 && n[0] % (2 << L) == 0 && n[1] % (2 << L) == 0 && n[2] % (2 << L) == 0 &&
           std::min({n[0], n[1], n[2]}) / (2 << L) >= 4) { ++L; }
    return L;
}

void run ()
{
    const double t_start = amrex::second();
    {
        // mpamr.problem = fans: MPSim's voxel elasticity (Fans.cpp), fv: the uniform finite volume by conjugate
        // gradients with the FFT (FvCg.cpp), cv: the same in complex arithmetic at many frequencies (CvCg.cpp);
        // otherwise the conduction of the cell on the adaptive grid
        ParmParse p0("mpamr");
        std::string problem = "conduction";
        p0.query("problem", problem);
        if (problem == "fans") {
            mpamr::run_fans();
            return;
        }
        if (problem == "fv") {
            mpamr::run_fv();
            return;
        }
        if (problem == "cv") {
            mpamr::run_cv();
            return;
        }
    }
    ParmParse pg("geometry"), pm("mpamr");
    Vector<Real> hi;
    pg.getarr("prob_hi", hi);
    pg.remove("prob_lo"); pg.addarr("prob_lo", std::vector<Real>{0, 0, 0});
    pg.remove("is_periodic"); pg.addarr("is_periodic", std::vector<int>{1, 1, 1});
    pg.remove("coord_sys"); pg.add("coord_sys", 0);
    std::string source = "labels", result = "result.json";
    pm.query("source", source);
    pm.query("result", result);
    Vector<int> dirs{0, 1, 2};
    if (const int nd = pm.countval("dirs"); nd > 0) { dirs.resize(nd); pm.getarr("dirs", dirs, 0, nd); }
    mpamr::SolveOptions opt;
    pm.query("tol", opt.tol_rel);
    pm.query("max_iter", opt.max_iter);
    pm.query("verbose", opt.verbose);
    pm.query("bottom_verbose", opt.bottom_verbose);
    pm.query("max_order", opt.max_order);
    pm.query("smooth", opt.smooth);
    pm.query("restart", opt.restart);
    pm.query("mg_type", opt.mg_type);
    pm.query("method", opt.method);
    pm.query("bottom", opt.bottom);
#ifdef AMREX_USE_GPU
    // On the GPU the bottom of the V-cycle is AMReX's BiCGStab: its algebraic multigrid would load cuSPARSE (455 MB,
    // with nvJitLink 83 MB), which the GPU build therefore does not ship (delay-loaded, never called). The bottom
    // solver changes neither the result nor the iterations (192^3 packing: algmg, bicgstab, cg, smoother all 33).
    if (opt.bottom == "algmg") { opt.bottom = "bicgstab"; }
    if (opt.mg_type != "geometric") { opt.mg_type = "geometric"; }
#endif
    pm.query("fields", opt.field_prefix);
    int bff = 8, mgs = 64, nbuf = 1;                // fine boxes of 8^3 and up: 4^3 split a level into thousands
    Real geff = 0.7;
    Real amr_gain = 2, mem_gb = 0;
    pm.query("amr_gain", amr_gain);
    pm.query("mem_gb", mem_gb);
    pm.query("blocking_factor", bff);
    pm.query("max_grid_size", mgs);
    pm.query("n_error_buf", nbuf);
    pm.query("grid_eff", geff);
    std::string levels_s = "auto";
    pm.query("levels", levels_s);

    int n[3];
    mpamr::Labels labels;
    mpamr::Particles parts;
    mpamr::Materials mats;
    mpamr::CellSource cs;
    int Lmax = 0, contact = 99;
    Real ph = 0, pres = 10;
    if (source == "labels") {
        Vector<int> nv;
        pm.getarr("n", nv);
        for (int d = 0; d < 3; ++d) { n[d] = nv[d]; }
        std::string lf, cf;
        pm.get("labels", lf);
        pm.query("cmask", cf);
        labels.load(lf, cf, n);
        int nlab = 0;
        pm.get("nlab", nlab);
        Vector<Real> kax(3 * nlab);
        if (pm.contains("kx")) {
            Vector<Real> kx, ky, kz;
            pm.getarr("kx", kx); pm.getarr("ky", ky); pm.getarr("kz", kz);
            for (int a = 0; a < nlab; ++a) { kax[a] = kx[a]; kax[nlab + a] = ky[a]; kax[2 * nlab + a] = kz[a]; }
        } else {
            Vector<Real> kiso;
            pm.getarr("k", kiso);
            for (int d = 0; d < 3; ++d) { for (int a = 0; a < nlab; ++a) { kax[d * nlab + a] = kiso[a]; } }
        }
        Vector<Real> rp, rc;
        if (pm.contains("rpair")) { pm.getarr("rpair", rp); }
        if (pm.contains("rcpair")) { pm.getarr("rcpair", rc); }
        mats.set(nlab, kax, rp, rc);
        Lmax = levels_possible(n);
        labels.build_pyramid(Lmax);
        cs.from_labels = true;
        cs.lv = labels.view();
    } else {
        std::string pfile;
        pm.get("particles", pfile);
        parts.load(pfile);
        Vector<Real> kph;
        pm.getarr("k", kph);
        const int nlab = static_cast<int>(kph.size());
        Vector<Real> kax(3 * nlab);
        for (int d = 0; d < 3; ++d) { for (int a = 0; a < nlab; ++a) { kax[d * nlab + a] = kph[a]; } }
        mats.set(nlab, kax, {}, {});
        pm.get("h", ph);
        pm.query("res", pres);
        pm.query("contact", contact);
        for (int d = 0; d < 3; ++d) { n[d] = static_cast<int>(std::lround(hi[d] / ph)); }
        Lmax = levels_possible(n);
        cs.from_labels = false;
    }
    const Real h = hi[0] / n[0];
    for (int d = 1; d < 3; ++d) {
        if (std::abs(hi[d] / n[d] - h) > 1e-9 * h) { amrex::Abort("mpsim_amr: the cells must be cubes"); }
    }
    // a particle list's bins and levels belong to one hierarchy: rebuilt for each number of levels
    auto particles_for = [&] (int L) {
        int nbc = 1;
        while (2 * nbc <= (1 << L) && 2 * nbc * h <= parts.min_diameter()) { nbc *= 2; }
        parts.build(hi.data(), h, n, pres, L, nbc);
        cs.pv = parts.view();
    };
    auto make_grid = [&] (int L) {
        set_amr_params(L, n, pow2_dividing(std::gcd(std::gcd(n[0] >> L, n[1] >> L), n[2] >> L), 8), bff, mgs, nbuf,
                       geff);
        Vector<const std::uint8_t*> mixed;
        if (cs.from_labels) { for (int l = 0; l < L; ++l) { mixed.push_back(labels.mixed(Lmax - L + l)); } }
        else { particles_for(L); }
        auto g = std::make_unique<mpamr::AmrGrid>(cs, mixed, contact);
        g->InitFromScratch(0.0);
        return g;
    };

    // the hierarchy: one number of levels, or every possible one and the cheapest
    const double t_grid0 = amrex::second();
    Vector<int> candidates;
    if (levels_s == "auto") { for (int L = 0; L <= Lmax; ++L) { candidates.push_back(L); } }
    else { candidates.push_back(std::min(std::stoi(levels_s), Lmax)); }
    // memory: the solution, the load, the face conductances, GMRES's Krylov vectors and the multigrid levels, about
    // 8 * (restart + 20) bytes per cell with its ghosts (measured 3.04 GB for 7.76 M cells at restart 30)
    double budget = mem_gb > 0 ? mem_gb * 1e9 : 1e300;
#ifdef AMREX_USE_GPU
    budget = std::min(budget, 0.9 * static_cast<double>(amrex::Gpu::Device::freeMemAvailable()));
#endif
    const double bytes_per_cell = 8.0 * (opt.restart + 20);
    std::unique_ptr<mpamr::AmrGrid> grid;
    double c_uniform = 0, best = 1e300;
    int bestL = -1;
    bool best_fits = false;
    std::ostringstream tried;
    Vector<double> cost;
    for (int L : candidates) {
        auto g = make_grid(L);
        const double c = grid_cost(*g);
        cost.push_back(c);
        tried << (L == candidates.front() ? "" : ", ") << "{\"levels\": " << L + 1 << ", \"cells_with_ghosts\": "
              << num(c) << ", \"memory_gb\": " << num(c * bytes_per_cell / 1e9) << "}";
        amrex::Print() << "mpsim_amr: " << L + 1 << " level(s): " << c << " cells with ghosts, about "
                       << c * bytes_per_cell / 1e9 << " GB\n";
        if (L == 0) { c_uniform = c; }
        const bool fits = c * bytes_per_cell <= budget;
        bool take;
        if (candidates.size() == 1) { take = true; }
        else if (L == 0) { take = true; }
        else if (bestL == 0 && best_fits) { take = fits && c * amr_gain <= c_uniform && c < 0.97 * best; }
        // nothing fits yet: the smallest so far, the uniform grid included (until 5.16.0 two levels were taken
        // although they had more cells); otherwise fewer levels on a near tie
        else { take = c < 0.97 * best; }
        if (take) { best = c; bestL = L; best_fits = fits; grid = std::move(g); }
    }
    if (bestL < 0) { bestL = 0; }
    if (!grid || (!cs.from_labels && bestL != candidates.back())) { grid = make_grid(bestL); }
    if (best * bytes_per_cell > budget) {
        amrex::Print() << "mpsim_amr: warning - the grid needs about " << best * bytes_per_cell / 1e9
                       << " GB, more than the " << budget / 1e9 << " GB available\n";
    }
    const double t_grid = amrex::second() - t_grid0;
    const int nlev = grid->finestLevel() + 1;
    const auto valid = grid->valid_cells();
    std::int64_t cells_all = 0;
    for (int lev = 0; lev < nlev; ++lev) {
        cells_all += grid->boxArray(lev).numPts();
        amrex::Print() << "mpsim_amr: level " << lev << "  cell " << grid->Geom(lev).CellSize(0) << " um  "
                       << grid->boxArray(lev).size() << " boxes  " << grid->boxArray(lev).numPts() << " cells  ("
                       << valid[lev] << " not covered)\n";
    }
    const double uniform = static_cast<double>(n[0]) * n[1] * n[2];
    amrex::Print() << "mpsim_amr: " << cells_all << " cells on " << nlev << " level(s), uniform " << uniform
                   << " -> " << uniform / cells_all << "x  (grid " << t_grid << " s)\n";

    const double t_setup0 = amrex::second();
    mpamr::Conduction cond(*grid, mats.view());
    const double t_setup = amrex::second() - t_setup0;
    const int nlab = mats.view().nlab;
    Vector<Real> vf(nlab);
    for (int a = 0; a < nlab; ++a) { vf[a] = cond.volume_fraction(a); }

    Vector<mpamr::DirectionResult> out;
    for (int d : dirs) {
        auto r = cond.solve(d, opt);
        amrex::Print() << "mpsim_amr: direction " << d << "  K = " << r.K[0] << " " << r.K[1] << " " << r.K[2]
                       << "  iterations " << r.iterations << "  residual " << r.residual
                       << (r.converged ? "" : "  NOT CONVERGED") << "  " << r.seconds << " s\n";
        out.push_back(r);
    }

    if (ParallelDescriptor::IOProcessor()) {
        std::ofstream f(result);
        f << "{\n  \"method\": \"adaptive FV (AMReX " << amrex::Version() << ")\",\n  \"device\": \"" <<
#ifdef AMREX_USE_GPU
             "gpu"
#else
             "cpu"
#endif
          << "\",\n  \"source\": \"" << source << "\", \"h_um\": " << num(h) << ", \"n\": [" << n[0] << ", " << n[1]
          << ", " << n[2] << "],\n  \"levels_tried\": [" << tried.str() << "],\n  \"levels\": [";
        for (int lev = 0; lev < nlev; ++lev) {
            f << (lev ? ", " : "") << "{\"cell_um\": " << num(grid->Geom(lev).CellSize(0)) << ", \"boxes\": "
              << grid->boxArray(lev).size() << ", \"cells\": " << grid->boxArray(lev).numPts()
              << ", \"valid\": " << valid[lev] << "}";
        }
        f << "],\n  \"cells_all_levels\": " << cells_all << ", \"uniform_cells\": " << num(uniform) << ",\n";
        f << "  \"volume_fraction\": [";
        for (int a = 0; a < nlab; ++a) { f << (a ? ", " : "") << num(vf[a]); }
        f << "],\n  \"directions\": [";
        for (std::size_t q = 0; q < out.size(); ++q) {
            auto const& r = out[q];
            f << (q ? ", " : "") << "\n    {\"dir\": " << r.dir << ", \"K\": [" << num(r.K[0]) << ", "
              << num(r.K[1]) << ", " << num(r.K[2]) << "], \"iterations\": " << r.iterations << ", \"residual\": "
              << num(r.residual) << ", \"converged\": " << (r.converged ? "true" : "false") << ", \"seconds\": "
              << num(r.seconds) << ", \"hill_mandel_gap\": " << num(r.hill_mandel_gap) << ", \"energy\": [";
            for (std::size_t a = 0; a < r.energy.size(); ++a) { f << (a ? ", " : "") << num(r.energy[a]); }
            f << "]}";
        }
        f << "],\n  \"seconds\": {\"grid\": " << num(t_grid) << ", \"setup\": " << num(t_setup)
          << ", \"total\": " << num(amrex::second() - t_start) << "},\n";
        f << "  \"fab_bytes_peak\": " << amrex::TotalBytesAllocatedInFabsHWM() << "\n}\n";
    }
}

}  // namespace

int main (int argc, char* argv[])
{
    amrex::Initialize(argc, argv);
    run();
    amrex::Finalize();
    return 0;
}
