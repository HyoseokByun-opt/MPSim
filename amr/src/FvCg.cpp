// The uniform periodic finite volume by conjugate gradients with the FFT (see FvCg.H). Inputs (ParmParse, "mpamr."):
//   labels, n, nlab, k or kx ky kz, rpair, cmask, rcpair     as for the adaptive grid (main.cpp)
//   dirs, tol, max_iter      the directions, the relative residual of the conjugate gradients, the iteration limit
//   mem_gb                   device memory the solve may use (0: 0.95 of what is free)
//   fields                   prefix: u (float32) and q (float32 x 3) of every direction, NumPy's C order
//   result                   the JSON result; {"fits": false, "need_gb", "free_gb"} when the memory is too small
//   links, nlinks            optional (5.17.4): links from voxel to voxel beside the stencil - contacts of the network
//                            joined across the resin (MPSim's bridges.py) - as one binary file: i and j (int64 x n,
//                            the cells in NumPy's C order), d (float64 x 3n, j's position less i's in voxels, the
//                            periodic image) and g (float64 x n, the conductance in the units of k); the result
//                            says how many it took ("links"), so that MPSim never takes a value from a worker
//                            without them
#include <cstdint>
#include "FvCg.H"
#include "Labels.H"

#include <AMReX.H>
#include <AMReX_Gpu.H>
#include <AMReX_GpuComplex.H>
#include <AMReX_GpuContainers.H>
#include <AMReX_Math.H>
#include <AMReX_ParmParse.H>
#include <AMReX_Print.H>
#include <AMReX_Reduce.H>
#ifdef AMREX_USE_FFT
#include <AMReX_FFT.H>
#endif

#include <cmath>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

namespace mpamr {

using namespace amrex;

#ifndef AMREX_USE_FFT

void run_fv () { amrex::Abort("mpsim_amr: this build has no FFT (MPSIM_AMR_FFT=ON)"); }

#else

// The cells in NumPy's C order: voxel (i, j, k) at (i * n1 + j) * n2 + k. The kernels run over the box (k, j, i),
// whose first index is the fastest in AMReX.
struct FvView {
    const std::uint8_t* lab = nullptr;
    const std::uint8_t* cm = nullptr;        // contact faces and film classes, or nullptr
    const Real* T = nullptr;                 // conductance [axis][(a * nlab + b) * m + c]; c = 0 no contact, 1 + class
    std::int64_t n0 = 1, n1 = 1, n2 = 1;
    int nlab = 1, m = 1, stride = 1;

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    std::int64_t at (std::int64_t i, std::int64_t j, std::int64_t k) const noexcept { return (i * n1 + j) * n2 + k; }

    // the conductance of the +axis face of cell s, whose neighbour there is cell t
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    Real cond (int axis, std::int64_t s, std::int64_t t) const noexcept
    {
        int q = 0;
        if (cm != nullptr) {
            const int c = cm[s];
            if ((c >> axis) & 1) { q = (m == 2) ? 1 : (c >> 3) + 1; }
        }
        return T[axis * stride + (static_cast<int>(lab[s]) * nlab + static_cast<int>(lab[t])) * m + q];
    }

    struct Nb { std::int64_t c, xp, xm, yp, ym, zp, zm; };
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    Nb nb (int k, int j, int i) const noexcept
    {
        const std::int64_t c = at(i, j, k);
        return {c, i + 1 < n0 ? c + n1 * n2 : at(0, j, k), i > 0 ? c - n1 * n2 : at(n0 - 1, j, k),
                j + 1 < n1 ? c + n2 : at(i, 0, k), j > 0 ? c - n2 : at(i, n1 - 1, k),
                k + 1 < n2 ? c + 1 : at(i, j, 0), k > 0 ? c - 1 : at(i, j, n2 - 1)};
    }

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    Real apply (const double* p, Nb const& b) const noexcept
    {
        const Real c = p[b.c];
        return cond(0, b.c, b.xp) * (c - p[b.xp]) + cond(0, b.xm, b.c) * (c - p[b.xm])
             + cond(1, b.c, b.yp) * (c - p[b.yp]) + cond(1, b.ym, b.c) * (c - p[b.ym])
             + cond(2, b.c, b.zp) * (c - p[b.zp]) + cond(2, b.zm, b.c) * (c - p[b.zm]);
    }
};

// the solver; the functions holding device lambdas are public members (nvcc requires it)
class FvCg {
public:
    using Cf = GpuComplex<float>;
    using PlanF = FFT::Plan<float>;

    void init (Labels const& labels, int const nn[3], std::vector<double> const& Th, int nlab, int m);
    void alloc ();
    void free_work ();
    Real load (int dir);                          // r = z = the load less its mean; returns |r|^2
    void precond ();                              // z = (k0 * -Laplacian)^-1 z
    void zr (Real s[3]);                          // sum z, sum z r, sum r
    void direction (Real shift, Real beta);       // p = z - shift + beta p
    void apply_dots (Real s[3]);                  // sum A p, sum p A p, sum p
    Real step (Real alpha, Real shift);           // u += alpha p, r -= alpha (A p - shift), z = r; returns |r|^2
    void range (Real& kmin, Real& kmax);          // of the face conductances present
    void center ();                               // u less its mean
    void flux (int dir, Real col[3]);
    Real energy (int dir, int target, std::vector<double> const& half);   // of a label, or of the interfaces (nlab)
    void write (int dir, std::string const& prefix, Real scale);
    // the links from voxel to voxel (fvcg.py's): their load, their part of p.Ap and of the residual, their flux
    void set_links (std::vector<std::int64_t> const& i, std::vector<std::int64_t> const& j,
                    std::vector<double> const& d, std::vector<double> const& g);
    void links_load (int dir);                    // r += g d at i, the opposite at j
    Real links_pap ();                            // sum g (p_i - p_j)^2
    void links_step (Real alpha);                 // r -= alpha g (p_i - p_j) at i, the opposite at j
    void links_flux (int dir, Real col[3], Real& e);   // col += sum g dphi d / N, e = sum g dphi^2 / N

    FvView v;
    Box box;                                      // (n2, n1, n0): the fastest index first
    std::int64_t N = 0;
    int n[3] = {1, 1, 1};
    float k0 = 1.f;
    std::size_t work_bytes = 0;
    Gpu::DeviceVector<Real> Td, hd;
    Gpu::DeviceVector<double> u, r, p;
    Gpu::DeviceVector<float> z;
    Gpu::DeviceVector<Cf> zh;
    Gpu::DeviceVector<float> l0, l1, l2;
    PlanF fwd, bwd;
    Gpu::DeviceVector<std::int64_t> li, lj;
    Gpu::DeviceVector<double> ld, lg;             // d (n x 3) and g over the scale
    int nl = 0;
};

void FvCg::set_links (std::vector<std::int64_t> const& i, std::vector<std::int64_t> const& j,
                      std::vector<double> const& d, std::vector<double> const& g)
{
    nl = static_cast<int>(i.size());
    li.resize(nl); lj.resize(nl); ld.resize(3 * nl); lg.resize(nl);
    Gpu::copy(Gpu::hostToDevice, i.begin(), i.end(), li.begin());
    Gpu::copy(Gpu::hostToDevice, j.begin(), j.end(), lj.begin());
    Gpu::copy(Gpu::hostToDevice, d.begin(), d.end(), ld.begin());
    Gpu::copy(Gpu::hostToDevice, g.begin(), g.end(), lg.begin());
}

// the links' load of a unit gradient along dir (conduction.links_load): their sum is zero, the mean stays
void FvCg::links_load (int dir)
{
    if (nl == 0) { return; }
    double* rp = r.data();
    const std::int64_t* a = li.data();
    const std::int64_t* b = lj.data();
    const double* d = ld.data();
    const double* g = lg.data();
    ParallelFor(nl, [=] AMREX_GPU_DEVICE (int q) noexcept
    {
        const Real t = g[q] * d[3 * q + dir];
        Gpu::Atomic::AddNoRet(rp + a[q], t);
        Gpu::Atomic::AddNoRet(rp + b[q], -t);
    });
    Gpu::streamSynchronize();
}

Real FvCg::links_pap ()
{
    if (nl == 0) { return 0; }
    const double* pp = p.data();
    const std::int64_t* a = li.data();
    const std::int64_t* b = lj.data();
    const double* g = lg.data();
    ReduceOps<ReduceOpSum> op;
    ReduceData<Real> data(op);
    op.eval(nl, data, [=] AMREX_GPU_DEVICE (int q) noexcept -> GpuTuple<Real>
    {
        const Real dp = pp[a[q]] - pp[b[q]];
        return {g[q] * dp * dp};
    });
    return amrex::get<0>(data.value(op));
}

// before step(): the residual at the links' voxels less alpha times their part of A p (p is not changed by step, so
// the order does not matter; step() then sums |r|^2 with them)
void FvCg::links_step (Real alpha)
{
    if (nl == 0) { return; }
    const double* pp = p.data();
    double* rp = r.data();
    const std::int64_t* a = li.data();
    const std::int64_t* b = lj.data();
    const double* g = lg.data();
    ParallelFor(nl, [=] AMREX_GPU_DEVICE (int q) noexcept
    {
        const Real t = alpha * g[q] * (pp[a[q]] - pp[b[q]]);
        Gpu::Atomic::AddNoRet(rp + a[q], -t);
        Gpu::Atomic::AddNoRet(rp + b[q], t);
    });
    Gpu::streamSynchronize();
}

// the links' flux summed along each axis and their energy (their dissipation counts with the interfaces), for the
// field u plus the unit gradient along dir (conduction.links_flux)
void FvCg::links_flux (int dir, Real col[3], Real& e)
{
    e = 0;
    if (nl == 0) { return; }
    const double* up = u.data();
    const std::int64_t* a = li.data();
    const std::int64_t* b = lj.data();
    const double* d = ld.data();
    const double* g = lg.data();
    ReduceOps<ReduceOpSum, ReduceOpSum, ReduceOpSum, ReduceOpSum> op;
    ReduceData<Real, Real, Real, Real> data(op);
    op.eval(nl, data, [=] AMREX_GPU_DEVICE (int q) noexcept -> GpuTuple<Real, Real, Real, Real>
    {
        const Real dphi = up[b[q]] - up[a[q]] + d[3 * q + dir];
        const Real f = g[q] * dphi;
        return {f * d[3 * q], f * d[3 * q + 1], f * d[3 * q + 2], f * dphi};
    });
    const auto h = data.value(op);
    col[0] += amrex::get<0>(h) / static_cast<Real>(N);
    col[1] += amrex::get<1>(h) / static_cast<Real>(N);
    col[2] += amrex::get<2>(h) / static_cast<Real>(N);
    e = amrex::get<3>(h) / static_cast<Real>(N);
}

void FvCg::init (Labels const& labels, int const nn[3], std::vector<double> const& Th, int nlab, int m)
{
    for (int d = 0; d < 3; ++d) { n[d] = nn[d]; }
    N = static_cast<std::int64_t>(n[0]) * n[1] * n[2];
    box = Box(IntVect(0), IntVect(n[2] - 1, n[1] - 1, n[0] - 1));
    Td.resize(Th.size());
    Gpu::copy(Gpu::hostToDevice, Th.begin(), Th.end(), Td.begin());
    const LabelView lv = labels.view();
    v.lab = lv.lab;
    v.cm = lv.cmask;
    v.T = Td.data();
    v.n0 = n[0]; v.n1 = n[1]; v.n2 = n[2];
    v.nlab = nlab; v.m = m; v.stride = nlab * nlab * m;
    auto eig = [] (int len, int cnt, Gpu::DeviceVector<float>& d) {
        std::vector<float> h(cnt);
        for (int i = 0; i < cnt; ++i) {
            const double s = std::sin(Math::pi<double>() * i / len);
            h[i] = static_cast<float>(4.0 * s * s);
        }
        d.resize(cnt);
        Gpu::copy(Gpu::hostToDevice, h.begin(), h.end(), d.begin());
    };
    eig(n[0], n[0], l0);
    eig(n[1], n[1], l1);
    eig(n[2], n[2] / 2 + 1, l2);
#ifdef AMREX_USE_CUDA
    // the FFT's plans first: they say how much work memory they need, before any field is stored
    const IntVect len(n[2], n[1], n[0]);
    fwd.init_r2c<FFT::Direction::forward>(len, nullptr, nullptr, false, 1);
    bwd.init_r2c<FFT::Direction::backward>(len, nullptr, nullptr, false, 1);
    std::size_t wf = 0, wb = 0;
    AMREX_CUFFT_SAFE_CALL(cufftGetSize(fwd.plan, &wf));
    AMREX_CUFFT_SAFE_CALL(cufftGetSize(bwd.plan, &wb));
    work_bytes = std::max(wf, wb);
#endif
}

void FvCg::alloc ()
{
    u.resize(N); r.resize(N); p.resize(N);
    z.resize(N);
    zh.resize(static_cast<std::int64_t>(n[0]) * n[1] * (n[2] / 2 + 1));
#ifdef AMREX_USE_CUDA
    fwd.set_ptrs(z.data(), zh.data());
    bwd.set_ptrs(z.data(), zh.data());
#else
    const IntVect len(n[2], n[1], n[0]);
    fwd.init_r2c<FFT::Direction::forward>(len, z.data(), zh.data(), false, 1);
    bwd.init_r2c<FFT::Direction::backward>(len, z.data(), zh.data(), false, 1);
#endif
}

void FvCg::free_work ()
{
    auto drop = [] (auto& w) { std::remove_reference_t<decltype(w)> e; w.swap(e); };
    drop(r); drop(p); drop(z); drop(zh);
}

void FvCg::range (Real& kmin, Real& kmax)
{
    const FvView w = v;
    ReduceOps<ReduceOpMin, ReduceOpMax> op;
    ReduceData<Real, Real> data(op);
    op.eval(box, data, [=] AMREX_GPU_DEVICE (int k, int j, int i) noexcept -> GpuTuple<Real, Real>
    {
        const auto b = w.nb(k, j, i);
        const Real x = w.cond(0, b.c, b.xp), y = w.cond(1, b.c, b.yp), z_ = w.cond(2, b.c, b.zp);
        return {amrex::min(x, y, z_), amrex::max(x, y, z_)};
    });
    const auto h = data.value(op);
    kmin = amrex::get<0>(h);
    kmax = amrex::get<1>(h);
}

Real FvCg::load (int dir)
{
    const FvView w = v;
    double* rp = r.data();
    double* up = u.data();
    double* pp = p.data();
    float* zp = z.data();
    ReduceOps<ReduceOpSum> op;
    ReduceData<Real> data(op);
    op.eval(box, data, [=] AMREX_GPU_DEVICE (int k, int j, int i) noexcept -> GpuTuple<Real>
    {
        const auto b = w.nb(k, j, i);
        const Real x = dir == 0 ? w.cond(0, b.c, b.xp) - w.cond(0, b.xm, b.c)
                     : dir == 1 ? w.cond(1, b.c, b.yp) - w.cond(1, b.ym, b.c)
                                : w.cond(2, b.c, b.zp) - w.cond(2, b.zm, b.c);
        rp[b.c] = x;
        up[b.c] = 0;
        pp[b.c] = 0;
        return {x};
    });
    const Real mean = amrex::get<0>(data.value(op)) / static_cast<Real>(N);
    links_load(dir);
    ReduceOps<ReduceOpSum> op2;
    ReduceData<Real> data2(op2);
    op2.eval(box, data2, [=] AMREX_GPU_DEVICE (int k, int j, int i) noexcept -> GpuTuple<Real>
    {
        const std::int64_t c = w.at(i, j, k);
        const Real x = rp[c] - mean;
        rp[c] = x;
        zp[c] = static_cast<float>(x);
        return {x * x};
    });
    return amrex::get<0>(data2.value(op2));
}

void FvCg::precond ()
{
    fwd.compute_r2c<FFT::Direction::forward>();
    Cf* h = zh.data();
    const float* a0 = l0.data();
    const float* a1 = l1.data();
    const float* a2 = l2.data();
    const std::int64_t m1 = n[1], m2 = n[2] / 2 + 1;
    const float s = 1.f / (k0 * static_cast<float>(N));
    const Box spec(IntVect(0), IntVect(n[2] / 2, n[1] - 1, n[0] - 1));
    ParallelFor(spec, [=] AMREX_GPU_DEVICE (int k, int j, int i) noexcept
    {
        const float d = a0[i] + a1[j] + a2[k];
        const float f = d > 0.f ? s / d : 0.f;
        Cf& c = h[(i * m1 + j) * m2 + k];
        c = Cf(c.real() * f, c.imag() * f);
    });
    Gpu::streamSynchronize();
    bwd.compute_r2c<FFT::Direction::backward>();
}

void FvCg::zr (Real s[3])
{
    const FvView w = v;
    const double* rp = r.data();
    const float* zp = z.data();
    ReduceOps<ReduceOpSum, ReduceOpSum, ReduceOpSum> op;
    ReduceData<Real, Real, Real> data(op);
    op.eval(box, data, [=] AMREX_GPU_DEVICE (int k, int j, int i) noexcept -> GpuTuple<Real, Real, Real>
    {
        const std::int64_t c = w.at(i, j, k);
        const Real a = zp[c], b = rp[c];
        return {a, a * b, b};
    });
    const auto h = data.value(op);
    s[0] = amrex::get<0>(h); s[1] = amrex::get<1>(h); s[2] = amrex::get<2>(h);
}

void FvCg::direction (Real shift, Real beta)
{
    const FvView w = v;
    double* pp = p.data();
    const float* zp = z.data();
    ParallelFor(box, [=] AMREX_GPU_DEVICE (int k, int j, int i) noexcept
    {
        const std::int64_t c = w.at(i, j, k);
        pp[c] = (static_cast<Real>(zp[c]) - shift) + beta * pp[c];
    });
    Gpu::streamSynchronize();
}

void FvCg::apply_dots (Real s[3])
{
    const FvView w = v;
    const double* pp = p.data();
    ReduceOps<ReduceOpSum, ReduceOpSum, ReduceOpSum> op;
    ReduceData<Real, Real, Real> data(op);
    op.eval(box, data, [=] AMREX_GPU_DEVICE (int k, int j, int i) noexcept -> GpuTuple<Real, Real, Real>
    {
        const auto b = w.nb(k, j, i);
        const Real a = w.apply(pp, b);
        return {a, a * pp[b.c], pp[b.c]};
    });
    const auto h = data.value(op);
    s[0] = amrex::get<0>(h); s[1] = amrex::get<1>(h); s[2] = amrex::get<2>(h);
}

Real FvCg::step (Real alpha, Real shift)
{
    const FvView w = v;
    const double* pp = p.data();
    double* rp = r.data();
    double* up = u.data();
    float* zp = z.data();
    ReduceOps<ReduceOpSum> op;
    ReduceData<Real> data(op);
    op.eval(box, data, [=] AMREX_GPU_DEVICE (int k, int j, int i) noexcept -> GpuTuple<Real>
    {
        const auto b = w.nb(k, j, i);
        const Real x = rp[b.c] - alpha * (w.apply(pp, b) - shift);
        up[b.c] += alpha * pp[b.c];
        rp[b.c] = x;
        zp[b.c] = static_cast<float>(x);
        return {x * x};
    });
    return amrex::get<0>(data.value(op));
}

void FvCg::center ()
{
    const FvView w = v;
    double* up = u.data();
    ReduceOps<ReduceOpSum> op;
    ReduceData<Real> data(op);
    op.eval(box, data, [=] AMREX_GPU_DEVICE (int k, int j, int i) noexcept -> GpuTuple<Real>
    { return {up[w.at(i, j, k)]}; });
    const Real mean = amrex::get<0>(data.value(op)) / static_cast<Real>(N);
    ParallelFor(box, [=] AMREX_GPU_DEVICE (int k, int j, int i) noexcept { up[w.at(i, j, k)] -= mean; });
    Gpu::streamSynchronize();
}

void FvCg::flux (int dir, Real col[3])
{
    const FvView w = v;
    const double* up = u.data();
    const Real gx = dir == 0 ? 1 : 0, gy = dir == 1 ? 1 : 0, gz = dir == 2 ? 1 : 0;
    ReduceOps<ReduceOpSum, ReduceOpSum, ReduceOpSum> op;
    ReduceData<Real, Real, Real> data(op);
    op.eval(box, data, [=] AMREX_GPU_DEVICE (int k, int j, int i) noexcept -> GpuTuple<Real, Real, Real>
    {
        const auto b = w.nb(k, j, i);
        const Real c = up[b.c];
        return {w.cond(0, b.c, b.xp) * (up[b.xp] - c + gx), w.cond(1, b.c, b.yp) * (up[b.yp] - c + gy),
                w.cond(2, b.c, b.zp) * (up[b.zp] - c + gz)};
    });
    const auto h = data.value(op);
    col[0] = amrex::get<0>(h) / static_cast<Real>(N);
    col[1] = amrex::get<1>(h) / static_cast<Real>(N);
    col[2] = amrex::get<2>(h) / static_cast<Real>(N);
}

// half: 0.5 / k of every label along x, y, z (3 * nlab): a face of resistance 1 / K with the flux q dissipates
// q^2 half[a] in cell a, q^2 half[b] in cell b and the rest of q^2 / K in the interface (conduction._energy)
Real FvCg::energy (int dir, int target, std::vector<double> const& half)
{
    if (hd.empty()) {
        hd.resize(half.size());
        Gpu::copy(Gpu::hostToDevice, half.begin(), half.end(), hd.begin());
    }
    const FvView w = v;
    const double* up = u.data();
    const Real* H = hd.data();
    const int nl = v.nlab;
    ReduceOps<ReduceOpSum> op;
    ReduceData<Real> data(op);
    op.eval(box, data, [=] AMREX_GPU_DEVICE (int k, int j, int i) noexcept -> GpuTuple<Real>
    {
        const auto b = w.nb(k, j, i);
        const std::int64_t t[3] = {b.xp, b.yp, b.zp};
        const Real c = up[b.c];
        const int la = w.lab[b.c];
        Real s = 0;
        for (int d = 0; d < 3; ++d) {
            const Real K = w.cond(d, b.c, t[d]);
            if (K == Real(0)) { continue; }
            const int lb = w.lab[t[d]];
            const Real q = K * (up[t[d]] - c + (d == dir ? Real(1) : Real(0)));
            if (target < nl) {
                if (la == target) { s += q * q * H[d * nl + la]; }
                if (lb == target) { s += q * q * H[d * nl + lb]; }
            } else {
                const Real extra = Real(1) / K - H[d * nl + la] - H[d * nl + lb];
                if (extra > Real(0)) { s += q * q * extra; }
            }
        }
        return {s};
    });
    return amrex::get<0>(data.value(op)) / static_cast<Real>(N);
}

// u as float32 and the cell flux -(q- + q+) / 2 of each axis (float32 x 3), slab by slab through the host
void FvCg::write (int dir, std::string const& prefix, Real scale)
{
    const FvView w = v;
    const double* up = u.data();
    const std::int64_t plane = static_cast<std::int64_t>(n[1]) * n[2];
    const int slab = static_cast<int>(std::min<std::int64_t>(n[0], std::max<std::int64_t>(1, (64LL << 20) / plane)));
    Gpu::DeviceVector<float> bd(4 * slab * plane);
    Gpu::PinnedVector<float> bh(4 * slab * plane);
    std::ofstream fu(prefix + "_d" + std::to_string(dir) + "_u.f32", std::ios::binary);
    std::ofstream fq(prefix + "_d" + std::to_string(dir) + "_q.f32", std::ios::binary);
    const Real gx = dir == 0 ? 1 : 0, gy = dir == 1 ? 1 : 0, gz = dir == 2 ? 1 : 0;
    for (int i0 = 0; i0 < n[0]; i0 += slab) {
        const int ni = std::min(slab, n[0] - i0);
        float* bu = bd.data();
        float* bq = bd.data() + ni * plane;
        ParallelFor(Box(IntVect(0, 0, i0), IntVect(n[2] - 1, n[1] - 1, i0 + ni - 1)),
            [=] AMREX_GPU_DEVICE (int k, int j, int i) noexcept
            {
                const auto b = w.nb(k, j, i);
                const std::int64_t o = ((i - i0) * w.n1 + j) * w.n2 + k;
                const Real c = up[b.c];
                bu[o] = static_cast<float>(c);
                const Real qx = w.cond(0, b.c, b.xp) * (up[b.xp] - c + gx) + w.cond(0, b.xm, b.c) * (c - up[b.xm] + gx);
                const Real qy = w.cond(1, b.c, b.yp) * (up[b.yp] - c + gy) + w.cond(1, b.ym, b.c) * (c - up[b.ym] + gy);
                const Real qz = w.cond(2, b.c, b.zp) * (up[b.zp] - c + gz) + w.cond(2, b.zm, b.c) * (c - up[b.zm] + gz);
                bq[3 * o] = static_cast<float>(Real(-0.5) * qx * scale);
                bq[3 * o + 1] = static_cast<float>(Real(-0.5) * qy * scale);
                bq[3 * o + 2] = static_cast<float>(Real(-0.5) * qz * scale);
            });
        Gpu::streamSynchronize();
        Gpu::copy(Gpu::deviceToHost, bd.begin(), bd.begin() + 4 * ni * plane, bh.begin());
        fu.write(reinterpret_cast<const char*>(bh.data()), static_cast<std::streamsize>(ni * plane * sizeof(float)));
        fq.write(reinterpret_cast<const char*>(bh.data() + ni * plane),
                 static_cast<std::streamsize>(3 * ni * plane * sizeof(float)));
    }
}

void run_fv ()
{
    const double t_start = amrex::second();
    ParmParse pm("mpamr");
    Vector<int> nv;
    pm.getarr("n", nv);
    const int n[3] = {nv[0], nv[1], nv[2]};
    std::string lf, cf, fields, result = "result.json";
    pm.get("labels", lf);
    pm.query("cmask", cf);
    pm.query("fields", fields);
    pm.query("result", result);
    Vector<int> dirs{0, 1, 2};
    if (const int nd = pm.countval("dirs"); nd > 0) { dirs.resize(nd); pm.getarr("dirs", dirs, 0, nd); }
    Real tol = 1e-7, mem_gb = 0;
    int maxiter = 20000, nlab = 0;
    pm.query("tol", tol);
    pm.query("max_iter", maxiter);
    pm.query("mem_gb", mem_gb);
    pm.get("nlab", nlab);
    std::vector<double> kax(3 * nlab);
    for (int d = 0; d < 3; ++d) {
        const char* nm[3] = {"kx", "ky", "kz"};
        Vector<Real> a;
        pm.getarr(pm.contains("kx") ? nm[d] : "k", a);
        for (int q = 0; q < nlab; ++q) { kax[d * nlab + q] = a[q]; }
    }
    Vector<Real> rp(nlab * nlab, 0.0), rc;
    if (pm.contains("rpair")) { pm.getarr("rpair", rp); }
    if (pm.contains("rcpair") && !cf.empty()) { pm.getarr("rcpair", rc); } else { cf.clear(); }

    // the values in O(1) numbers, the table of the face conductances (conduction.py)
    double vmin = 1e300, vmax = 0;
    for (double a : kax) { vmin = std::min(vmin, a); vmax = std::max(vmax, a); }
    const double scale = std::sqrt(vmin * vmax);
    const int ncls = rc.empty() ? 0 : static_cast<int>(rc.size()) / (nlab * nlab);
    const int m = ncls + 1;
    std::vector<double> T(3 * nlab * nlab * m), half(3 * nlab);
    for (int d = 0; d < 3; ++d) {
        for (int a = 0; a < nlab; ++a) { half[d * nlab + a] = 0.5 * scale / kax[d * nlab + a]; }
        for (int a = 0; a < nlab; ++a) {
            for (int b = 0; b < nlab; ++b) {
                const double base = half[d * nlab + a] + half[d * nlab + b] +
                                    (a == b ? 0.0 : rp[a * nlab + b] * scale);
                double* t = &T[(d * nlab * nlab + a * nlab + b) * m];
                t[0] = 1.0 / base;
                for (int c = 0; c < ncls; ++c) { t[1 + c] = 1.0 / (base + rc[(a * nlab + b) * ncls + c] * scale); }
            }
        }
    }

    // the links from voxel to voxel, their conductance over the scale like the table's
    std::string lkf;
    int nlk = 0;
    pm.query("links", lkf);
    pm.query("nlinks", nlk);
    std::vector<std::int64_t> la(nlk), lb(nlk);
    std::vector<double> ldv(3 * static_cast<std::size_t>(nlk)), lgv(nlk);
    if (nlk > 0) {
        std::ifstream lk(lkf, std::ios::binary);
        lk.read(reinterpret_cast<char*>(la.data()), static_cast<std::streamsize>(8) * nlk);
        lk.read(reinterpret_cast<char*>(lb.data()), static_cast<std::streamsize>(8) * nlk);
        lk.read(reinterpret_cast<char*>(ldv.data()), static_cast<std::streamsize>(24) * nlk);
        lk.read(reinterpret_cast<char*>(lgv.data()), static_cast<std::streamsize>(8) * nlk);
        if (!lk) { amrex::Abort("mpsim_amr: the links file is shorter than nlinks"); }
        const std::int64_t ncell = static_cast<std::int64_t>(n[0]) * n[1] * n[2];
        for (int q = 0; q < nlk; ++q) {
            if (la[q] < 0 || la[q] >= ncell || lb[q] < 0 || lb[q] >= ncell) {
                amrex::Abort("mpsim_amr: a link outside the grid");
            }
            lgv[q] /= scale;
        }
    }

    Labels labels;
    labels.load(lf, cf, n);
    FvCg S;
    S.init(labels, n, T, nlab, m);
    S.set_links(la, lb, ldv, lgv);
    const double N = static_cast<double>(S.N);
    const double fields_b = 32.0 * N + 8.0 * n[0] * static_cast<double>(n[1]) * (n[2] / 2 + 1);
    const double need = 1.02 * (fields_b - 4.0 * N + static_cast<double>(S.work_bytes)) + 64e6 + 48.0 * nlk;
#ifdef AMREX_USE_GPU
    const double avail = static_cast<double>(Gpu::Device::freeMemAvailable());
    const double lim = mem_gb > 0 ? std::min(mem_gb * 1e9, 0.95 * avail) : 0.95 * avail;
    const char* dev = "gpu";
#else
    const double avail = mem_gb > 0 ? mem_gb * 1e9 : 1e300, lim = avail;
    const char* dev = "cpu";
#endif
    std::ofstream f(result);
    f << std::setprecision(17);
    amrex::Print() << "mpsim_amr: conjugate gradients with the FFT on " << N << " voxels: about " << need / 1e9
                   << " GB\n";
    if (need > lim) {
        f << "{\"method\": \"fv-cg\", \"device\": \"" << dev << "\", \"fits\": false, \"need_gb\": " << need / 1e9
          << ", \"free_gb\": " << std::min(lim, avail) / 1e9 << "}\n";
        return;
    }
    S.alloc();
    Real kmin = 1, kmax = 1;
    S.range(kmin, kmax);
    S.k0 = static_cast<float>(std::sqrt(kmin * kmax));
    const double t_setup = amrex::second() - t_start;

    f << "{\n  \"method\": \"FV, conjugate gradients with the FFT (AMReX " << amrex::Version() << ")\",\n  \"device\": \""
      << dev << "\", \"fits\": true, \"need_gb\": " << need / 1e9 << ", \"links\": " << S.nl
      << ",\n  \"directions\": [";
    for (std::size_t iq = 0; iq < dirs.size(); ++iq) {
        const int dir = dirs[iq];
        const double t0 = amrex::second();
        if (iq > 0) { S.alloc(); }
        const Real bn = std::sqrt(S.load(dir));
        int its = 0;
        Real res = 0;
        bool conv = bn == 0;
        if (bn > 0) {
            S.precond();
            Real s[3];
            S.zr(s);
            Real mz = s[0] / N;
            Real rz = s[1] - mz * s[2];
            S.direction(mz, 0);
            for (int it = 1; it <= maxiter; ++it) {
                its = it;
                S.apply_dots(s);
                s[1] += S.links_pap();                // the links' share of p.Ap (their sum of A p is zero)
                const Real ma = s[0] / N;
                const Real pap = s[1] - ma * s[2];
                if (!(pap > 0)) { break; }
                const Real alpha = rz / pap;
                S.links_step(alpha);
                res = std::sqrt(std::max(S.step(alpha, ma), Real(0))) / bn;
                amrex::Print() << "fv: dir " << dir << " it " << it << " res " << res << std::endl;
                if (res < tol) { conv = true; break; }
                S.precond();
                S.zr(s);
                mz = s[0] / N;
                const Real rzn = s[1] - mz * s[2];
                S.direction(mz, rzn / rz);
                rz = rzn;
            }
        }
        const double t_solve = amrex::second() - t0;
        S.free_work();
        S.center();
        Real col[3];
        S.flux(dir, col);
        Real elk = 0;
        S.links_flux(dir, col, elk);
        std::vector<double> E(nlab + 1);
        double etot = 0;
        for (int a = 0; a <= nlab; ++a) { E[a] = S.energy(dir, a, half); etot += E[a]; }
        E[nlab] += elk;
        etot += elk;
        const double gap = std::abs(etot - col[dir]) / std::max(std::abs(col[dir]), Real(1e-300));
        if (!fields.empty()) { S.write(dir, fields, scale); }
        const double sec = amrex::second() - t0;
        amrex::Print() << "mpsim_amr: fv direction " << dir << "  K = " << col[0] * scale << " " << col[1] * scale << " "
                       << col[2] * scale << "  iterations " << its << "  residual " << res
                       << (conv ? "" : "  NOT CONVERGED") << "  " << t_solve << " s\n";
        f << (iq ? ", " : "") << "\n    {\"dir\": " << dir << ", \"K\": [" << col[0] * scale << ", " << col[1] * scale
          << ", " << col[2] * scale << "], \"iterations\": " << its << ", \"residual\": " << res << ", \"converged\": "
          << (conv ? "true" : "false") << ", \"solve_seconds\": " << t_solve << ", \"seconds\": " << sec
          << ", \"hill_mandel_gap\": " << gap << ", \"energy\": [";
        for (std::size_t a = 0; a < E.size(); ++a) { f << (a ? ", " : "") << E[a]; }
        f << "]}";
    }
    f << "],\n  \"seconds\": {\"setup\": " << t_setup << ", \"total\": " << amrex::second() - t_start << "}\n}\n";
}

#endif  // AMREX_USE_FFT

}  // namespace mpamr
