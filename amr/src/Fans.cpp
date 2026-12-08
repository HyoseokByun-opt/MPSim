// FANS in the worker (see Fans.H). Inputs (AMReX ParmParse, prefix "fans."):
//   labels, n             uint8 voxel labels (NumPy C order, axis 0 = x) and their shape
//   nmat                  materials (labels 0 .. nmat-1)
//   kmat                  float64 nmat x 24 x 24 element stiffness (fans.element), rows 3 n + d, local node
//                         n = a + 2 b + 4 c at the voxel corner (a, b, c)
//   bbar                  float64 6 x 24, the voxel-averaged strain-displacement matrix
//   cmat, alpha           float64 nmat x 6 x 6 (Voigt, engineering shear) and nmat thermal expansion coefficients
//   ref                   float64 3 x 3 x 3 x 3 x 3, the reference medium's stencil (fans.stencil)
//   eig                   optional float64 per voxel: an isotropic eigenstrain
//   nload, load_<l>       the loads: 6 macroscopic strains and a temperature change each
//   x0_<l>                optional float64 3 x n: a first guess of load l's displacement fluctuation
//   tol, maxiter          relative residual and iteration limit of the conjugate gradients
//   keep_disp, keep_stress, keep_strain, out
//                         fields written as <out>_<l>_disp.f64 (3 x n), _stress.f64 and _strain.f64 (6 x n)
//   result                the JSON result: mean stress, iterations, residual and time of every load
#include "Fans.H"
#include "Labels.H"

#include <AMReX.H>
#include <AMReX_Geometry.H>
#include <AMReX_GpuComplex.H>
#include <AMReX_Math.H>
#include <AMReX_MultiFab.H>
#include <AMReX_ParReduce.H>
#include <AMReX_ParmParse.H>
#include <AMReX_Print.H>
#include <AMReX_iMultiFab.H>
#ifdef AMREX_USE_FFT
#include <AMReX_FFT.H>
#endif

#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

namespace mpamr {

using namespace amrex;

namespace {

std::vector<double> read_f64 (std::string const& file, std::size_t n)
{
    std::vector<double> v(n);
    std::ifstream f(file, std::ios::binary);
    if (!f) { amrex::Abort("mpsim_amr: cannot open " + file); }
    f.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(n * sizeof(double)));
    if (static_cast<std::size_t>(f.gcount()) != n * sizeof(double)) { amrex::Abort("mpsim_amr: " + file + " is short"); }
    return v;
}

std::string fnum (double v)
{
    std::ostringstream s;
    s << std::setprecision(17) << v;
    return s.str();
}

}  // namespace

#ifndef AMREX_USE_FFT

void run_fans () { amrex::Abort("mpsim_amr: this build has no FFT; FANS needs AMReX_FFT (MPSIM_AMR_FFT=ON)"); }

#else

using R2CType = FFT::R2C<Real, FFT::Direction::both>;

// The voxel strain (Bbar u_e, 6) and stress C_m (eps + E - (alpha dT + eig) [1 1 1 0 0 0]) of the element at
// (i, j, k), whose nodes are (i, j, k) + {0, 1}^3.
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void element_state (Array4<Real const> const& u, int i, int j, int k, const Real* B, const Real* Cm, Real th,
                    GpuArray<Real, 6> const& E, Real eps[6], Real s[6]) noexcept
{
    Real ue[24];
    for (int nn = 0; nn < 8; ++nn) {
        const int ni = i + (nn & 1), nj = j + ((nn >> 1) & 1), nk = k + ((nn >> 2) & 1);
        ue[3 * nn] = u(ni, nj, nk, 0);
        ue[3 * nn + 1] = u(ni, nj, nk, 1);
        ue[3 * nn + 2] = u(ni, nj, nk, 2);
    }
    Real e[6];
    for (int r = 0; r < 6; ++r) {
        Real a = 0;
        for (int q = 0; q < 24; ++q) { a += B[r * 24 + q] * ue[q]; }
        eps[r] = a;
        e[r] = a + E[r] - (r < 3 ? th : Real(0));
    }
    for (int r = 0; r < 6; ++r) {
        Real a = 0;
        for (int c = 0; c < 6; ++c) { a += Cm[r * 6 + c] * e[c]; }
        s[r] = a;
    }
}

// The solver; the functions holding device lambdas are public members (nvcc requires it).
class FansSolver {
public:
    void init (int const nn[3], int max_grid_size, LabelView lv, int nmat_, std::vector<double> const& Kh,
               std::vector<double> const& Bh, std::vector<double> const& Ch, std::vector<double> const& Mh,
               std::vector<double> const& alpha, std::vector<double> const* eigh);
    void apply (MultiFab& u, MultiFab& out);
    void precond (MultiFab const& r, MultiFab& z);
    void rhs (Real const E[6], Real dT, MultiFab& b);
    void stress (MultiFab& x, Real const E[6], Real dT, Real sbar[6], MultiFab* sig, MultiFab* eps);
    void set_x0 (std::vector<double> const& h, MultiFab& x);
    void write (MultiFab const& mf, int ncomp, std::string const& file) const;

    Geometry geom;
    BoxArray ba;
    DistributionMapping dm;
    iMultiFab lab;
    MultiFab eig;
    bool has_eig = false;
    int n[3] = {1, 1, 1};
    int nmat = 1;
    std::vector<double> Bh_, Ch_, alpha_;
    Gpu::DeviceVector<Real> Kd, Bd, Cd, Md, Fd, Gd, Ad;
    std::unique_ptr<R2CType> r2c;
    R2CType::cMF chat;
};

void FansSolver::init (int const nn[3], int max_grid_size, LabelView lv, int nmat_, std::vector<double> const& Kh,
                       std::vector<double> const& Bh, std::vector<double> const& Ch, std::vector<double> const& Mh,
                       std::vector<double> const& alpha, std::vector<double> const* eigh)
{
    for (int d = 0; d < 3; ++d) { n[d] = nn[d]; }
    nmat = nmat_;
    Bh_ = Bh;
    Ch_ = Ch;
    alpha_ = alpha;
    const Box domain(IntVect(0), IntVect(n[0] - 1, n[1] - 1, n[2] - 1));
    const RealBox rb({Real(0), Real(0), Real(0)}, {Real(n[0]), Real(n[1]), Real(n[2])});
    const Array<int, AMREX_SPACEDIM> per{1, 1, 1};
    geom.define(domain, rb, CoordSys::cartesian, per);
    ba.define(domain);
    ba.maxSize(max_grid_size);
    dm.define(ba);
    lab.define(ba, dm, 1, 1);
    auto const& la = lab.arrays();
    ParallelFor(lab, IntVect(1), [=] AMREX_GPU_DEVICE (int b, int i, int j, int k) noexcept
    {
        la[b](i, j, k) = lv.label(i, j, k);
    });
    auto to_dev = [] (std::vector<double> const& h, Gpu::DeviceVector<Real>& d) {
        d.resize(h.size());
        Gpu::copyAsync(Gpu::hostToDevice, h.begin(), h.end(), d.begin());
    };
    to_dev(Kh, Kd);
    to_dev(Bh, Bd);
    to_dev(Ch, Cd);
    to_dev(Mh, Md);
    to_dev(alpha, Ad);
    Fd.resize(static_cast<std::size_t>(nmat) * 24);
    Gd.resize(static_cast<std::size_t>(nmat) * 24);
    if (eigh != nullptr) {
        has_eig = true;
        Gpu::DeviceVector<Real> ed;
        to_dev(*eigh, ed);
        eig.define(ba, dm, 1, 1);
        auto const& ea = eig.arrays();
        const Real* ep = ed.data();
        ParallelFor(eig, IntVect(1), [=] AMREX_GPU_DEVICE (int b, int i, int j, int k) noexcept
        {
            ea[b](i, j, k) = ep[lv.index(i, j, k)];
        });
        Gpu::streamSynchronize();
    }
    r2c = std::make_unique<R2CType>(domain);
    auto [cba, cdm] = r2c->getSpectralDataLayout();
    chat.define(cba, cdm, 3, 0);
    Gpu::streamSynchronize();
}

// out = K u: every node gathers the forces of the 8 voxels around it (no two threads add to one node)
void FansSolver::apply (MultiFab& u, MultiFab& out)
{
    u.FillBoundary(geom.periodicity());
    auto const& ua = u.const_arrays();
    auto const& oa = out.arrays();
    auto const& la = lab.const_arrays();
    const Real* K = Kd.data();
    ParallelFor(out, [=] AMREX_GPU_DEVICE (int b, int i, int j, int k) noexcept
    {
        Real f0 = 0, f1 = 0, f2 = 0;
        for (int o = 0; o < 8; ++o) {
            const int ei = i - (o & 1), ej = j - ((o >> 1) & 1), ek = k - ((o >> 2) & 1);
            const Real* Km = K + static_cast<std::ptrdiff_t>(la[b](ei, ej, ek)) * 576 + 3 * o * 24;
            for (int nn = 0; nn < 8; ++nn) {
                const int ni = ei + (nn & 1), nj = ej + ((nn >> 1) & 1), nk = ek + ((nn >> 2) & 1);
                const Real u0 = ua[b](ni, nj, nk, 0), u1 = ua[b](ni, nj, nk, 1), u2 = ua[b](ni, nj, nk, 2);
                const Real* r0 = Km + 3 * nn;
                f0 += r0[0] * u0 + r0[1] * u1 + r0[2] * u2;
                f1 += r0[24] * u0 + r0[25] * u1 + r0[26] * u2;
                f2 += r0[48] * u0 + r0[49] * u1 + r0[50] * u2;
            }
        }
        oa[b](i, j, k, 0) = f0;
        oa[b](i, j, k, 1) = f1;
        oa[b](i, j, k, 2) = f2;
    });
    Gpu::streamSynchronize();
}

// z = K0^-1 r: the reference medium's operator is one 3 x 3 block per frequency (zero for the mean)
void FansSolver::precond (MultiFab const& r, MultiFab& z)
{
    for (int c = 0; c < 3; ++c) { r2c->forward(r, chat, c, c); }
    auto const& ca = chat.arrays();
    const Real* M = Md.data();
    const int nx = n[0], ny = n[1], nz = n[2];
    ParallelFor(chat, [=] AMREX_GPU_DEVICE (int b, int i, int j, int k) noexcept
    {
        auto const& A = ca[b];
        const GpuComplex<Real> zero(Real(0), Real(0));
        if (i == 0 && j == 0 && k == 0) {
            A(i, j, k, 0) = zero;
            A(i, j, k, 1) = zero;
            A(i, j, k, 2) = zero;
            return;
        }
        const Real tp = Real(2) * Math::pi<Real>();
        const Real tx = tp * Real(i) / Real(nx), ty = tp * Real(j) / Real(ny), tz = tp * Real(k) / Real(nz);
        GpuComplex<Real> a[9];
        for (auto& e : a) { e = zero; }
        for (int p = 0; p < 3; ++p) {
            for (int q = 0; q < 3; ++q) {
                for (int s = 0; s < 3; ++s) {
                    const Real th = tx * Real(p - 1) + ty * Real(q - 1) + tz * Real(s - 1);
                    const GpuComplex<Real> ph(std::cos(th), std::sin(th));
                    const Real* Mb = M + ((p * 3 + q) * 3 + s) * 9;
                    for (int e = 0; e < 9; ++e) { a[e] += Mb[e] * ph; }
                }
            }
        }
        const GpuComplex<Real> c00 = a[4] * a[8] - a[5] * a[7], c01 = a[2] * a[7] - a[1] * a[8],
                               c02 = a[1] * a[5] - a[2] * a[4], c10 = a[5] * a[6] - a[3] * a[8],
                               c11 = a[0] * a[8] - a[2] * a[6], c12 = a[2] * a[3] - a[0] * a[5],
                               c20 = a[3] * a[7] - a[4] * a[6], c21 = a[1] * a[6] - a[0] * a[7],
                               c22 = a[0] * a[4] - a[1] * a[3];
        const GpuComplex<Real> det = a[0] * c00 + a[1] * c10 + a[2] * c20;
        if (amrex::abs(det) < Real(1e-300)) {
            A(i, j, k, 0) = zero;
            A(i, j, k, 1) = zero;
            A(i, j, k, 2) = zero;
            return;
        }
        const GpuComplex<Real> x0 = A(i, j, k, 0), x1 = A(i, j, k, 1), x2 = A(i, j, k, 2);
        A(i, j, k, 0) = (c00 * x0 + c01 * x1 + c02 * x2) / det;
        A(i, j, k, 1) = (c10 * x0 + c11 * x1 + c12 * x2) / det;
        A(i, j, k, 2) = (c20 * x0 + c21 * x1 + c22 * x2) / det;
    });
    Gpu::streamSynchronize();
    for (int c = 0; c < 3; ++c) { r2c->backward(chat, z, c, c); }
    z.mult(Real(1) / (Real(nx) * Real(ny) * Real(nz)), 0, 3, 0);
}

// the nodal forces of a load: f = - sum_e Bbar^T C_e (E - (alpha_e dT + eig_e) [1 1 1 0 0 0])
void FansSolver::rhs (Real const E[6], Real dT, MultiFab& b)
{
    std::vector<double> F(static_cast<std::size_t>(nmat) * 24), G(static_cast<std::size_t>(nmat) * 24);
    for (int m = 0; m < nmat; ++m) {
        double e[6], s[6], g[6];
        for (int r = 0; r < 6; ++r) { e[r] = E[r] - (r < 3 ? alpha_[m] * dT : 0.0); }
        for (int r = 0; r < 6; ++r) {
            s[r] = 0;
            g[r] = 0;
            for (int c = 0; c < 6; ++c) {
                s[r] += Ch_[m * 36 + r * 6 + c] * e[c];
                g[r] += Ch_[m * 36 + r * 6 + c] * (c < 3 ? 1.0 : 0.0);
            }
        }
        for (int q = 0; q < 24; ++q) {
            double fs = 0, gs = 0;
            for (int r = 0; r < 6; ++r) {
                fs += Bh_[r * 24 + q] * s[r];
                gs += Bh_[r * 24 + q] * g[r];
            }
            F[m * 24 + q] = -fs;
            G[m * 24 + q] = gs;
        }
    }
    Gpu::copyAsync(Gpu::hostToDevice, F.begin(), F.end(), Fd.begin());
    Gpu::copyAsync(Gpu::hostToDevice, G.begin(), G.end(), Gd.begin());
    Gpu::streamSynchronize();
    auto const& bo = b.arrays();
    auto const& la = lab.const_arrays();
    const Real* Fp = Fd.data();
    const Real* Gp = Gd.data();
    if (has_eig) {
        auto const& ea = eig.const_arrays();
        ParallelFor(b, [=] AMREX_GPU_DEVICE (int bx, int i, int j, int k) noexcept
        {
            Real f[3] = {0, 0, 0};
            for (int o = 0; o < 8; ++o) {
                const int ei = i - (o & 1), ej = j - ((o >> 1) & 1), ek = k - ((o >> 2) & 1);
                const int m = la[bx](ei, ej, ek);
                const Real e = ea[bx](ei, ej, ek);
                for (int d = 0; d < 3; ++d) { f[d] += Fp[m * 24 + 3 * o + d] + Gp[m * 24 + 3 * o + d] * e; }
            }
            for (int d = 0; d < 3; ++d) { bo[bx](i, j, k, d) = f[d]; }
        });
    } else {
        ParallelFor(b, [=] AMREX_GPU_DEVICE (int bx, int i, int j, int k) noexcept
        {
            Real f[3] = {0, 0, 0};
            for (int o = 0; o < 8; ++o) {
                const int ei = i - (o & 1), ej = j - ((o >> 1) & 1), ek = k - ((o >> 2) & 1);
                const int m = la[bx](ei, ej, ek);
                for (int d = 0; d < 3; ++d) { f[d] += Fp[m * 24 + 3 * o + d]; }
            }
            for (int d = 0; d < 3; ++d) { bo[bx](i, j, k, d) = f[d]; }
        });
    }
    Gpu::streamSynchronize();
}

void FansSolver::stress (MultiFab& x, Real const E[6], Real dT, Real sbar[6], MultiFab* sig, MultiFab* epsf)
{
    x.FillBoundary(geom.periodicity());
    auto const& xa = x.const_arrays();
    auto const& la = lab.const_arrays();
    const Real* B = Bd.data();
    const Real* C = Cd.data();
    const Real* al = Ad.data();
    GpuArray<Real, 6> Ev{};
    for (int r = 0; r < 6; ++r) { Ev[r] = E[r]; }
    const bool he = has_eig;
    // the eigenstrain's arrays only when there is one (an undefined MultiFab has none)
    MultiFab zero_eig;
    if (!he) { zero_eig.define(ba, dm, 1, 0); zero_eig.setVal(0); }
    auto const& ea = he ? eig.const_arrays() : zero_eig.const_arrays();
    if (sig != nullptr || epsf != nullptr) {
        MultiFab& outs = (sig != nullptr) ? *sig : *epsf;
        auto const& sa = (sig != nullptr) ? sig->arrays() : outs.arrays();
        auto const& ta = (epsf != nullptr) ? epsf->arrays() : outs.arrays();
        const bool ws = sig != nullptr, wt = epsf != nullptr;
        ParallelFor(outs, [=] AMREX_GPU_DEVICE (int b, int i, int j, int k) noexcept
        {
            const int m = la[b](i, j, k);
            const Real th = al[m] * dT + ea[b](i, j, k);
            Real eps[6], s[6];
            element_state(xa[b], i, j, k, B, C + m * 36, th, Ev, eps, s);
            for (int r = 0; r < 6; ++r) {
                if (ws) { sa[b](i, j, k, r) = s[r]; }
                if (wt) { ta[b](i, j, k, r) = eps[r] + Ev[r]; }
            }
        });
        Gpu::streamSynchronize();
    }
    const auto red = ParReduce(
        TypeList<ReduceOpSum, ReduceOpSum, ReduceOpSum, ReduceOpSum, ReduceOpSum, ReduceOpSum>{},
        TypeList<Real, Real, Real, Real, Real, Real>{}, lab, IntVect(0),
        [=] AMREX_GPU_DEVICE (int b, int i, int j, int k) noexcept -> GpuTuple<Real, Real, Real, Real, Real, Real>
        {
            const int m = la[b](i, j, k);
            const Real th = al[m] * dT + ea[b](i, j, k);
            Real eps[6], s[6];
            element_state(xa[b], i, j, k, B, C + m * 36, th, Ev, eps, s);
            return {s[0], s[1], s[2], s[3], s[4], s[5]};
        });
    const Real nv = Real(n[0]) * Real(n[1]) * Real(n[2]);
    sbar[0] = amrex::get<0>(red) / nv;
    sbar[1] = amrex::get<1>(red) / nv;
    sbar[2] = amrex::get<2>(red) / nv;
    sbar[3] = amrex::get<3>(red) / nv;
    sbar[4] = amrex::get<4>(red) / nv;
    sbar[5] = amrex::get<5>(red) / nv;
}

void FansSolver::set_x0 (std::vector<double> const& h, MultiFab& x)
{
    Gpu::DeviceVector<Real> d(h.size());
    Gpu::copyAsync(Gpu::hostToDevice, h.begin(), h.end(), d.begin());
    Gpu::streamSynchronize();
    auto const& xa = x.arrays();
    const Real* dp = d.data();
    const std::int64_t nx = n[0], ny = n[1], nz = n[2];
    ParallelFor(x, [=] AMREX_GPU_DEVICE (int b, int i, int j, int k) noexcept
    {
        for (int c = 0; c < 3; ++c) { xa[b](i, j, k, c) = dp[((c * nx + i) * ny + j) * nz + k]; }
    });
    Gpu::streamSynchronize();
}

// a field to a float64 file in NumPy's order (component, x, y, z)
void FansSolver::write (MultiFab const& mf, int ncomp, std::string const& file) const
{
    FArrayBox fab(geom.Domain(), ncomp, The_Pinned_Arena());
    mf.copyTo(fab, 0, 0, ncomp);
    Gpu::streamSynchronize();
    auto const& a = fab.const_array();
    std::vector<double> out(static_cast<std::size_t>(ncomp) * n[0] * n[1] * n[2]);
    std::size_t t = 0;
    for (int c = 0; c < ncomp; ++c) {
        for (int i = 0; i < n[0]; ++i) {
            for (int j = 0; j < n[1]; ++j) {
                for (int k = 0; k < n[2]; ++k) { out[t++] = a(i, j, k, c); }
            }
        }
    }
    std::ofstream f(file, std::ios::binary);
    f.write(reinterpret_cast<const char*>(out.data()), static_cast<std::streamsize>(out.size() * sizeof(double)));
}

void run_fans ()
{
    const double t_start = amrex::second();
    ParmParse pp("fans");
    std::string lab_file, kmat_f, bbar_f, cmat_f, ref_f, alpha_f, eig_f, out_prefix, result = "fans.json";
    pp.get("labels", lab_file);
    Vector<int> nv;
    pp.getarr("n", nv);
    const int n[3] = {nv[0], nv[1], nv[2]};
    const std::size_t nvox = static_cast<std::size_t>(n[0]) * n[1] * n[2];
    int nmat = 1, nload = 0, maxiter = 5000, verbose = 1, mgs = 64;
    int keep_disp = 0, keep_stress = 0, keep_strain = 0;
    Real tol = 1e-5;
    pp.get("nmat", nmat);
    pp.get("kmat", kmat_f);
    pp.get("bbar", bbar_f);
    pp.get("cmat", cmat_f);
    pp.get("ref", ref_f);
    pp.query("alpha", alpha_f);
    pp.query("eig", eig_f);
    pp.get("nload", nload);
    pp.query("tol", tol);
    pp.query("maxiter", maxiter);
    pp.query("verbose", verbose);
    pp.query("max_grid_size", mgs);
    pp.query("keep_disp", keep_disp);
    pp.query("keep_stress", keep_stress);
    pp.query("keep_strain", keep_strain);
    pp.query("out", out_prefix);
    pp.query("result", result);

    const auto Kh = read_f64(kmat_f, static_cast<std::size_t>(nmat) * 576);
    const auto Bh = read_f64(bbar_f, 144);
    const auto Ch = read_f64(cmat_f, static_cast<std::size_t>(nmat) * 36);
    const auto Mh = read_f64(ref_f, 243);
    const auto ah = alpha_f.empty() ? std::vector<double>(nmat, 0.0) : read_f64(alpha_f, nmat);
    std::vector<double> eh;
    if (!eig_f.empty()) { eh = read_f64(eig_f, nvox); }

    Labels labels;
    labels.load(lab_file, "", n);
    FansSolver S;
    S.init(n, mgs, labels.view(), nmat, Kh, Bh, Ch, Mh, ah, eig_f.empty() ? nullptr : &eh);
    const double t_setup = amrex::second() - t_start;

    MultiFab x(S.ba, S.dm, 3, 1), p(S.ba, S.dm, 3, 1), r(S.ba, S.dm, 3, 0), z(S.ba, S.dm, 3, 0),
             q(S.ba, S.dm, 3, 0), b(S.ba, S.dm, 3, 0);
    std::unique_ptr<MultiFab> sig, eps;
    if (keep_stress) { sig = std::make_unique<MultiFab>(S.ba, S.dm, 6, 0); }
    if (keep_strain) { eps = std::make_unique<MultiFab>(S.ba, S.dm, 6, 0); }

    std::ostringstream loads;
    for (int l = 0; l < nload; ++l) {
        const double tl = amrex::second();
        Vector<Real> ld;
        pp.getarr("load_" + std::to_string(l), ld);
        Real E[6];
        for (int c = 0; c < 6; ++c) { E[c] = ld[c]; }
        const Real dT = ld.size() > 6 ? ld[6] : Real(0);
        std::string x0f;
        pp.query("x0_" + std::to_string(l), x0f);
        S.rhs(E, dT, b);
        const Real bn = std::sqrt(MultiFab::Dot(b, 0, b, 0, 3, 0));
        x.setVal(0);
        int its = 0;
        Real res = 0;
        bool conv = bn == 0;
        if (bn > 0) {
            MultiFab::Copy(r, b, 0, 0, 3, 0);
            if (!x0f.empty()) {
                S.set_x0(read_f64(x0f, 3 * nvox), x);
                S.apply(x, q);
                MultiFab::Saxpy(r, Real(-1), q, 0, 0, 3, 0);
            }
            S.precond(r, z);
            MultiFab::Copy(p, z, 0, 0, 3, 0);
            Real rz = MultiFab::Dot(r, 0, z, 0, 3, 0);
            for (int it = 1; it <= maxiter; ++it) {
                its = it;
                S.apply(p, q);
                const Real pq = MultiFab::Dot(p, 0, q, 0, 3, 0);
                if (pq <= 0) { break; }
                const Real a = rz / pq;
                MultiFab::Saxpy(x, a, p, 0, 0, 3, 0);
                MultiFab::Saxpy(r, -a, q, 0, 0, 3, 0);
                res = std::sqrt(MultiFab::Dot(r, 0, r, 0, 3, 0)) / bn;
                if (verbose > 0 && (it % 2 == 0 || res < tol)) {
                    amrex::Print() << "fans: load " << l << " it " << it << " res " << res << "\n";
                }
                if (res < tol) { conv = true; break; }
                S.precond(r, z);
                const Real rzn = MultiFab::Dot(r, 0, z, 0, 3, 0);
                MultiFab::Xpay(p, rzn / rz, z, 0, 0, 3, IntVect(0));
                rz = rzn;
            }
        }
        Real sbar[6];
        S.stress(x, E, dT, sbar, sig.get(), eps.get());
        const std::string base = out_prefix + "_" + std::to_string(l);
        if (keep_disp && !out_prefix.empty()) { S.write(x, 3, base + "_disp.f64"); }
        if (sig && !out_prefix.empty()) { S.write(*sig, 6, base + "_stress.f64"); }
        if (eps && !out_prefix.empty()) { S.write(*eps, 6, base + "_strain.f64"); }
        const double sec = amrex::second() - tl;
        amrex::Print() << "mpsim_amr: fans load " << l << "  iterations " << its << "  residual " << res
                       << (conv ? "" : "  NOT CONVERGED") << "  " << sec << " s\n";
        loads << (l ? ", " : "") << "\n    {\"sbar\": [" << fnum(sbar[0]) << ", " << fnum(sbar[1]) << ", "
              << fnum(sbar[2]) << ", " << fnum(sbar[3]) << ", " << fnum(sbar[4]) << ", " << fnum(sbar[5])
              << "], \"iterations\": " << its << ", \"residual\": " << fnum(res) << ", \"converged\": "
              << (conv ? "true" : "false") << ", \"seconds\": " << fnum(sec) << "}";
    }
    if (ParallelDescriptor::IOProcessor()) {
        std::ofstream f(result);
        f << "{\n  \"method\": \"FANS (AMReX " << amrex::Version() << ")\",\n  \"device\": \"" <<
#ifdef AMREX_USE_GPU
             "gpu"
#else
             "cpu"
#endif
          << "\",\n  \"n\": [" << n[0] << ", " << n[1] << ", " << n[2] << "],\n  \"loads\": [" << loads.str()
          << "],\n  \"seconds\": {\"setup\": " << fnum(t_setup) << ", \"total\": " << fnum(amrex::second() - t_start)
          << "},\n  \"fab_bytes_peak\": " << amrex::TotalBytesAllocatedInFabsHWM() << "\n}\n";
    }
}

#endif  // AMREX_USE_FFT

}  // namespace mpamr
