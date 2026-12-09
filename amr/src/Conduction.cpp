#include <cstdint>
#include "Conduction.H"

#include <AMReX_GMRES_MLMG.H>
#include <AMReX_MLABecLaplacian.H>
#include <AMReX_MLMG.H>
#include <AMReX_MultiFabUtil.H>
#include <AMReX_ParReduce.H>

#include <fstream>

namespace mpamr {

using namespace amrex;

namespace {
template <class T>
Vector<T> first_n (Vector<T> const& v, int n) { return Vector<T>(v.begin(), v.begin() + n); }
}

Conduction::Conduction (AmrGrid& grid, MaterialView mat)
    : m_grid(grid), m_mat(mat), m_nlev(grid.finestLevel() + 1)
{
    const CellSource src = grid.source();
    m_lab.resize(m_nlev);
    m_B.resize(m_nlev);
    m_valid.resize(m_nlev);
    for (int lev = 0; lev < m_nlev; ++lev) { define_level(lev, src); }
    // Face conductances of a coarse level under (and on the boundary of) a finer level: the area mean of the fine
    // faces, so the coarse side of a coarse-fine boundary uses the conductances the fine side uses.
    for (int lev = m_nlev - 2; lev >= 0; --lev) {
        average_down_faces(GetArrOfConstPtrs(m_B[lev + 1]), GetArrOfPtrs(m_B[lev]), IntVect(2), grid.Geom(lev));
    }
}

// the labels, face conductances and valid mask of one level (the kernels may not sit in the constructor: nvcc)
void Conduction::define_level (int lev, CellSource const& src_in)
{
    const CellSource src = src_in;                     // a value the device lambdas copy
    AmrGrid& grid = m_grid;
    const MaterialView mat = m_mat;
    const int nlab = mat.nlab;
    {
        const BoxArray& ba = grid.boxArray(lev);
        const DistributionMapping& dm = grid.DistributionMap(lev);
        const int s = grid.ratio_to_finest(lev);
        // Every cell, its ghost cells included, takes its label from the source at this level's resolution, so a
        // face on a grid's edge sees the right neighbour whatever lies beyond (periodic images, another level).
        m_lab[lev].define(ba, dm, 1, 1);
        auto const& la = m_lab[lev].arrays();
        ParallelFor(m_lab[lev], IntVect(1), [=] AMREX_GPU_DEVICE (int b, int i, int j, int k) noexcept
        {
            const int a = src.cell_label(i, j, k, s);
            la[b](i, j, k) = a < nlab ? a : nlab - 1;
        });
        Gpu::streamSynchronize();

        for (int d = 0; d < AMREX_SPACEDIM; ++d) {
            m_B[lev][d].define(amrex::convert(ba, IntVect::TheDimensionVector(d)), dm, 1, 0);
            auto const& Ba = m_B[lev][d].arrays();
            auto const& lc = m_lab[lev].const_arrays();
            const MaterialView m = mat;
            const bool voxel = (s == 1) && src.from_labels;
            const LabelView lv = src.lv;
            const IntVect e = IntVect::TheDimensionVector(d);
            ParallelFor(m_B[lev][d], [=] AMREX_GPU_DEVICE (int b, int i, int j, int k) noexcept
            {
                // the face between cell (i,j,k) - e_d and cell (i,j,k)
                const int a = lc[b](i - e[0], j - e[1], k - e[2]);
                const int c = lc[b](i, j, k);
                const bool contact = voxel && lv.contact(i - e[0], j - e[1], k - e[2], d);
                const int fclass = contact ? lv.film_class(i - e[0], j - e[1], k - e[2]) : 0;
                Ba[b](i, j, k) = Real(1) / face_resistance(m, d, a, c, contact, Real(s), fclass);
            });
        }
        Gpu::streamSynchronize();
        if (lev < m_nlev - 1) {
            m_valid[lev] = makeFineMask(ba, dm, grid.boxArray(lev + 1), IntVect(2), 1, 0);
        } else {
            m_valid[lev].define(ba, dm, 1, 0);
            m_valid[lev].setVal(1);
        }
    }
}

Real Conduction::volume_fraction (int label) const
{
    Real total = 0;
    for (int lev = 0; lev < m_nlev; ++lev) {
        const Real vol = m_grid.Geom(lev).CellSize(0) * m_grid.Geom(lev).CellSize(1) * m_grid.Geom(lev).CellSize(2);
        auto const& la = m_lab[lev].const_arrays();
        auto const& va = m_valid[lev].const_arrays();
        const Real n = ParReduce(TypeList<ReduceOpSum>{}, TypeList<Real>{}, m_valid[lev], IntVect(0),
            [=] AMREX_GPU_DEVICE (int b, int i, int j, int k) noexcept -> GpuTuple<Real>
            {
                return { (va[b](i, j, k) && la[b](i, j, k) == label) ? Real(1) : Real(0) };
            });
        total += n * vol;
    }
    const Geometry& g = m_grid.Geom(0);
    return total / (g.ProbLength(0) * g.ProbLength(1) * g.ProbLength(2));
}

DirectionResult Conduction::solve (int dir, SolveOptions const& opt)
{
    const double t0 = amrex::second();
    const auto geoms = first_n(m_grid.Geom(), m_nlev);
    const auto grids = first_n(m_grid.boxArray(), m_nlev);
    const auto dmaps = first_n(m_grid.DistributionMap(), m_nlev);

    // load: div(B G) with G = e_dir, from the face conductances (coarse faces already the mean of the fine ones)
    Vector<MultiFab> rhs(m_nlev), phi(m_nlev);
    for (int lev = 0; lev < m_nlev; ++lev) {
        rhs[lev].define(grids[lev], dmaps[lev], 1, 0);
        phi[lev].define(grids[lev], dmaps[lev], 1, 1);
        phi[lev].setVal(0.0);
        const Real dxi = geoms[lev].InvCellSize(dir);
        auto const& ra = rhs[lev].arrays();
        auto const& Ba = m_B[lev][dir].const_arrays();
        const IntVect e = IntVect::TheDimensionVector(dir);
        ParallelFor(rhs[lev], [=] AMREX_GPU_DEVICE (int b, int i, int j, int k) noexcept
        {
            ra[b](i, j, k) = (Ba[b](i + e[0], j + e[1], k + e[2]) - Ba[b](i, j, k)) * dxi;
        });
    }
    Gpu::streamSynchronize();

    LPInfo info;
    info.setAgglomeration(true);
    info.setConsolidation(true);
    MLABecLaplacian op(geoms, grids, dmaps, info);
    op.setMaxOrder(opt.max_order);
    op.setDomainBC({AMREX_D_DECL(LinOpBCType::Periodic, LinOpBCType::Periodic, LinOpBCType::Periodic)},
                   {AMREX_D_DECL(LinOpBCType::Periodic, LinOpBCType::Periodic, LinOpBCType::Periodic)});
    for (int lev = 0; lev < m_nlev; ++lev) { op.setLevelBC(lev, &phi[lev]); }
    op.setScalars(0.0, 1.0);
    for (int lev = 0; lev < m_nlev; ++lev) {
        op.setACoeffs(lev, 0.0);
        op.setBCoeffs(lev, GetArrOfConstPtrs(m_B[lev]));
    }

    MLMG mlmg(op);
    mlmg.setMaxIter(opt.max_iter);
    mlmg.setVerbose(opt.verbose);
    mlmg.setBottomVerbose(opt.bottom_verbose);
    if (opt.bottom == "cg") { mlmg.setBottomSolver(MLMG::BottomSolver::cg); }
    else if (opt.bottom == "bicgcg") { mlmg.setBottomSolver(MLMG::BottomSolver::bicgcg); }
    else if (opt.bottom == "smoother") { mlmg.setBottomSolver(MLMG::BottomSolver::smoother); }
    else if (opt.bottom == "bicgstab") { mlmg.setBottomSolver(MLMG::BottomSolver::bicgstab); }
    else { mlmg.setBottomSolver(MLMG::BottomSolver::algmg); }
    mlmg.setPreSmooth(opt.smooth);
    mlmg.setPostSmooth(opt.smooth);
    mlmg.setThrowException(true);       // a solve that misses the tolerance is reported, not aborted
    if (opt.mg_type == "algebraic") { mlmg.setMultigridType(MLMG::MultigridType::algebraic); }
    else if (opt.mg_type == "hybrid") { mlmg.setMultigridType(MLMG::MultigridType::hybrid); }

    DirectionResult out;
    out.dir = dir;
    if (opt.method == "gmres") {
        GMRESMLMG gm(mlmg);
        gm.setMaxIters(opt.max_iter);
        gm.setVerbose(opt.verbose);
        gm.getGMRES().setRestartLength(opt.restart);
        try {
            gm.solve(GetVecOfPtrs(phi), GetVecOfConstPtrs(rhs), opt.tol_rel, 0.0);
        } catch (std::exception const& e) {
            out.converged = false;
            amrex::Print() << "mpsim_amr: " << e.what() << "\n";
        }
        out.iterations = gm.getNumIters();
        out.residual = gm.getResidualNorm();
        out.converged = out.converged && out.iterations < opt.max_iter;
    } else {
        try {
            mlmg.solve(GetVecOfPtrs(phi), GetVecOfConstPtrs(rhs), opt.tol_rel, 0.0);
        } catch (std::exception const& e) {
            out.converged = false;
            amrex::Print() << "mpsim_amr: " << e.what() << "\n";
        }
        out.iterations = mlmg.getNumIters();
        out.residual = mlmg.getInitResidual() > 0 ? mlmg.getFinalResidual() / mlmg.getInitResidual() : Real(0);
    }

    // fluxes -B grad(phi) on every level, the total flux q = -B (grad(phi) + G), fine faces averaged onto coarse
    Vector<Array<MultiFab, AMREX_SPACEDIM>> q(m_nlev);
    for (int lev = 0; lev < m_nlev; ++lev) {
        for (int d = 0; d < AMREX_SPACEDIM; ++d) {
            q[lev][d].define(m_B[lev][d].boxArray(), dmaps[lev], 1, 0);
        }
    }
    // the coarse-fine boundary values of the final solution (GMRES leaves MLMG's own copy at a preconditioner step)
    mlmg.prepareForFluxes(GetVecOfConstPtrs(phi));
    mlmg.getFluxes(GetVecOfArrOfPtrs(q), GetVecOfPtrs(phi), MLMG::Location::FaceCenter);
    for (int lev = 0; lev < m_nlev; ++lev) {
        MultiFab::Subtract(q[lev][dir], m_B[lev][dir], 0, 0, 1, 0);
    }
    for (int lev = m_nlev - 2; lev >= 0; --lev) {
        average_down_faces(GetArrOfConstPtrs(q[lev + 1]), GetArrOfPtrs(q[lev]), IntVect(2), geoms[lev]);
    }

    Real sum[3] = {0, 0, 0};
    for (int lev = 0; lev < m_nlev; ++lev) {
        const Real vol = geoms[lev].CellSize(0) * geoms[lev].CellSize(1) * geoms[lev].CellSize(2);
        auto const& va = m_valid[lev].const_arrays();
        auto const& qx = q[lev][0].const_arrays();
        auto const& qy = q[lev][1].const_arrays();
        auto const& qz = q[lev][2].const_arrays();
        const auto r = ParReduce(TypeList<ReduceOpSum, ReduceOpSum, ReduceOpSum>{}, TypeList<Real, Real, Real>{},
            m_valid[lev], IntVect(0),
            [=] AMREX_GPU_DEVICE (int b, int i, int j, int k) noexcept -> GpuTuple<Real, Real, Real>
            {
                if (!va[b](i, j, k)) { return {Real(0), Real(0), Real(0)}; }
                return { Real(0.5) * (qx[b](i, j, k) + qx[b](i + 1, j, k)),
                         Real(0.5) * (qy[b](i, j, k) + qy[b](i, j + 1, k)),
                         Real(0.5) * (qz[b](i, j, k) + qz[b](i, j, k + 1)) };
            });
        sum[0] += vol * amrex::get<0>(r);
        sum[1] += vol * amrex::get<1>(r);
        sum[2] += vol * amrex::get<2>(r);
    }
    const Real V = geoms[0].ProbLength(0) * geoms[0].ProbLength(1) * geoms[0].ProbLength(2);
    for (int d = 0; d < 3; ++d) { out.K[d] = -sum[d] / V; }

    // MPSim's energy split: on a face of resistance r = 1/(2k_a) + 1/(2k_b) + R the flux q dissipates q^2/(2k_a)
    // in cell a, q^2/(2k_b) in cell b and q^2 R in the interface. Each cell takes its own half of its six faces
    // and half of their interface part; summed, q.grad(T) = K_jj (Hill-Mandel), checked below.
    const int nlab = m_mat.nlab;
    out.energy.assign(nlab + 1, Real(0));
    for (int lev = 0; lev < m_nlev; ++lev) {
        const Real vol = geoms[lev].CellSize(0) * geoms[lev].CellSize(1) * geoms[lev].CellSize(2);
        auto const& va = m_valid[lev].const_arrays();
        auto const& la = m_lab[lev].const_arrays();
        Array<MultiArray4<Real const>, 3> qa{q[lev][0].const_arrays(), q[lev][1].const_arrays(),
                                             q[lev][2].const_arrays()};
        Array<MultiArray4<Real const>, 3> ba{m_B[lev][0].const_arrays(), m_B[lev][1].const_arrays(),
                                             m_B[lev][2].const_arrays()};
        const MaterialView m = m_mat;
        for (int target = 0; target <= nlab; ++target) {      // a label, then the interfaces (target == nlab)
            const Real e = ParReduce(TypeList<ReduceOpSum>{}, TypeList<Real>{}, m_valid[lev], IntVect(0),
                [=] AMREX_GPU_DEVICE (int b, int i, int j, int k) noexcept -> GpuTuple<Real>
                {
                    if (!va[b](i, j, k)) { return {Real(0)}; }
                    const int a = la[b](i, j, k);
                    if (target < nlab && a != target) { return {Real(0)}; }
                    Real s = 0;
                    for (int d = 0; d < 3; ++d) {
                        const IntVect ed = IntVect::TheDimensionVector(d);
                        for (int side = 0; side < 2; ++side) {
                            const int fi = i + side * ed[0], fj = j + side * ed[1], fk = k + side * ed[2];
                            const int ni = side ? i + ed[0] : i - ed[0];
                            const int nj = side ? j + ed[1] : j - ed[1];
                            const int nk = side ? k + ed[2] : k - ed[2];
                            const Real qf = qa[d][b](fi, fj, fk);
                            const Real ka = m.k[d * m.nlab + a];
                            if (target < nlab) {
                                s += qf * qf * Real(0.25) / ka;          // half of the face, own half cell
                            } else {
                                const Real kb = m.k[d * m.nlab + la[b](ni, nj, nk)];
                                const Real extra = Real(1) / ba[d][b](fi, fj, fk) - Real(0.5) / ka - Real(0.5) / kb;
                                if (extra > 0) { s += Real(0.5) * qf * qf * extra * Real(0.5); }
                            }
                        }
                    }
                    return {s};
                });
            out.energy[target] += e * vol;
        }
    }
    // a face shared by two cells is visited from both: each visit counted a quarter of q^2/k_a for the owner and
    // a quarter of the interface; doubling gives MPSim's per-face halves
    Real etot = 0;
    for (auto& e : out.energy) { e *= 2; etot += e; }
    out.hill_mandel_gap = std::abs(etot / V - out.K[dir]) / std::max(std::abs(out.K[dir]), Real(1e-300));

    if (!opt.field_prefix.empty()) {
        write_fields(phi, q, opt.field_prefix + "_d" + std::to_string(dir));
    }
    out.seconds = amrex::second() - t0;
    return out;
}

// cell data of every level onto the finest level over the whole box: each level is prolonged (trilinear, periodic)
// onto the next finer one and the finer level's own cells are copied over it
MultiFab Conduction::to_finest (Vector<MultiFab const*> const& data) const
{
    const int nc = data[0]->nComp();
    MultiFab F(data[0]->boxArray(), data[0]->DistributionMap(), nc, 0);
    MultiFab::Copy(F, *data[0], 0, 0, nc, 0);
    for (int lev = 1; lev < m_nlev; ++lev) {
        BoxArray ba(m_grid.Geom(lev).Domain());
        ba.maxSize(64);
        DistributionMapping dm(ba);
        MultiFab crse(amrex::coarsen(ba, 2), dm, nc, 1);
        crse.ParallelCopy(F, 0, 0, nc, IntVect(0), IntVect(1), m_grid.Geom(lev - 1).periodicity());
        MultiFab Fl(ba, dm, nc, 0);
        auto const& ca = crse.const_arrays();
        auto const& fa = Fl.arrays();
        ParallelFor(Fl, IntVect(0), nc, [=] AMREX_GPU_DEVICE (int b, int i, int j, int k, int n) noexcept
        {
            const int ic = i >> 1, jc = j >> 1, kc = k >> 1;          // i >= 0 on the output grid
            const int si = (i & 1) ? 1 : -1, sj = (j & 1) ? 1 : -1, sk = (k & 1) ? 1 : -1;
            Real v = 0;
            for (int a = 0; a < 2; ++a) {
                for (int c = 0; c < 2; ++c) {
                    for (int e = 0; e < 2; ++e) {
                        const Real w = (a ? Real(0.25) : Real(0.75)) * (c ? Real(0.25) : Real(0.75)) *
                                       (e ? Real(0.25) : Real(0.75));
                        v += w * ca[b](ic + a * si, jc + c * sj, kc + e * sk, n);
                    }
                }
            }
            fa[b](i, j, k, n) = v;
        });
        Fl.ParallelCopy(*data[lev], 0, 0, nc);
        F = std::move(Fl);
    }
    return F;
}

void Conduction::write_fields (Vector<MultiFab> const& phi, Vector<Array<MultiFab, AMREX_SPACEDIM>> const& q,
                               std::string const& prefix) const
{
    // u = phi / h (MPSim's field: a unit gradient per voxel) and the cell flux 0.5 (q_lo + q_hi) of each axis
    const Real h = m_grid.Geom(m_nlev - 1).CellSize(0);
    Vector<MultiFab> cell(m_nlev);
    for (int lev = 0; lev < m_nlev; ++lev) {
        cell[lev].define(phi[lev].boxArray(), phi[lev].DistributionMap(), 4, 0);
        auto const& ca = cell[lev].arrays();
        auto const& pa = phi[lev].const_arrays();
        auto const& qx = q[lev][0].const_arrays();
        auto const& qy = q[lev][1].const_arrays();
        auto const& qz = q[lev][2].const_arrays();
        const Real hi = Real(1) / h;
        ParallelFor(cell[lev], [=] AMREX_GPU_DEVICE (int b, int i, int j, int k) noexcept
        {
            ca[b](i, j, k, 0) = pa[b](i, j, k) * hi;
            ca[b](i, j, k, 1) = Real(0.5) * (qx[b](i, j, k) + qx[b](i + 1, j, k));
            ca[b](i, j, k, 2) = Real(0.5) * (qy[b](i, j, k) + qy[b](i, j + 1, k));
            ca[b](i, j, k, 3) = Real(0.5) * (qz[b](i, j, k) + qz[b](i, j, k + 1));
        });
    }
    Vector<MultiFab const*> ptr;
    for (auto const& c : cell) { ptr.push_back(&c); }
    MultiFab F = to_finest(ptr);
    cell.clear();
    const Box dom = m_grid.Geom(m_nlev - 1).Domain();
    const std::int64_t n0 = dom.length(0), n1 = dom.length(1), n2 = dom.length(2);
    std::vector<float> u(static_cast<std::size_t>(n0 * n1 * n2));
    std::vector<float> qv(static_cast<std::size_t>(3 * n0 * n1 * n2));
    for (MFIter mfi(F); mfi.isValid(); ++mfi) {
        const Box& bx = mfi.validbox();
        FArrayBox host(bx, 4, The_Pinned_Arena());
        host.copy<RunOn::Device>(F[mfi], bx, 0, bx, 0, 4);
        Gpu::streamSynchronize();
        auto const& ha = host.const_array();
        amrex::LoopOnCpu(bx, [&] (int i, int j, int k)
        {
            const std::size_t idx = (static_cast<std::size_t>(i) * n1 + j) * n2 + k;
            u[idx] = static_cast<float>(ha(i, j, k, 0));
            for (int c = 0; c < 3; ++c) { qv[3 * idx + c] = static_cast<float>(ha(i, j, k, 1 + c)); }
        });
    }
    std::ofstream(prefix + "_u.f32", std::ios::binary).write(reinterpret_cast<const char*>(u.data()),
                                                            static_cast<std::streamsize>(u.size() * sizeof(float)));
    std::ofstream(prefix + "_q.f32", std::ios::binary).write(reinterpret_cast<const char*>(qv.data()),
                                                            static_cast<std::streamsize>(qv.size() * sizeof(float)));
}

}  // namespace mpamr
