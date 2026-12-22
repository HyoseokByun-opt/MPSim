// The complex admittivity of a voxel structure at many frequencies (see CvCg.H). Inputs (ParmParse, "mpamr."):
//   labels, n, nlab, cmask   as for the finite volume (FvCg.cpp); ncls the film classes of rcpair (0: no contact faces)
//   ncase, cases             the solves, one binary file of float64: per case the direction, the reference value (re im),
//                            the value of every label along x, y and z (re im, 3 x nlab), the resistances of the contact
//                            faces (re im, nlab x nlab x ncls), the conductances of the links (re im, nlinks) - all over
//                            the case's own scale (O(1) numbers), which MPSim takes out and puts back
//   links, nlinks            i and j (int64 x nlinks), d (float64 x 3 nlinks): the links from voxel to voxel
//   film                     1: periodic in x and y, the z faces insulated
//   tol, max_iter, mem_gb, result    as for the finite volume
#include <cstdint>
#include "CvCg.H"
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
#include <string>
#include <vector>

namespace mpamr {

using namespace amrex;

#ifndef AMREX_USE_FFT

void run_cv () { amrex::Abort("mpsim_amr: this build has no FFT (MPSIM_AMR_FFT=ON)"); }

#else

using Cd = GpuComplex<double>;

struct CvView {
    const std::uint8_t* lab = nullptr;
    const std::uint8_t* cm = nullptr;
    const Cd* T = nullptr;                   // conductance [axis][(a * nlab + b) * m + c], as FvView
    std::int64_t n0 = 1, n1 = 1, n2 = 1;
    int nlab = 1, m = 1, stride = 1, film = 0;

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    std::int64_t at (std::int64_t i, std::int64_t j, std::int64_t k) const noexcept { return (i * n1 + j) * n2 + k; }

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    Cd cond (int axis, std::int64_t s, std::int64_t t) const noexcept
    {
        if (film != 0 && axis == 2 && s % n2 == n2 - 1) { return Cd(0, 0); }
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
    Cd apply (const Cd* p, Nb const& b) const noexcept
    {
        const Cd c = p[b.c];
        return cond(0, b.c, b.xp) * (c - p[b.xp]) + cond(0, b.xm, b.c) * (c - p[b.xm])
             + cond(1, b.c, b.yp) * (c - p[b.yp]) + cond(1, b.ym, b.c) * (c - p[b.ym])
             + cond(2, b.c, b.zp) * (c - p[b.zp]) + cond(2, b.zm, b.c) * (c - p[b.zm]);
    }
};

// the solver; the functions holding device lambdas are public members (nvcc requires it)
class CvCg {
public:
    using Cf = GpuComplex<float>;
    using PlanF = FFT::Plan<float>;

    void init (Labels const& labels, int const nn[3], int nlab, int m, int film);
    void alloc ();
    void table (std::vector<Cd> const& Th, Cd k0);
    void links (std::vector<std::int64_t> const& i, std::vector<std::int64_t> const& j, std::vector<double> const& d);
    void link_values (std::vector<Cd> const& g);
    void load (int dir, double& bn2);             // u = p = 0, r = z the load less its mean
    void half (Gpu::DeviceVector<float>& a);      // L^-1 of a real part, in place
    void precond () { half(zr); half(zi); }       // z = L^-1 r (the reference value is taken into account in sums)
    void sums_zr (Cd s[3]);                       // sum z, sum z r, sum r
    void direction (Cd shift, Cd beta);           // p = z - shift + beta p
    void sums_ap (Cd s[3]);                       // sum A p, sum p A p, sum p
    void links_ap (Cd& pap);                      // the links' share of p.Ap
    void links_step (Cd alpha);
    double step (Cd alpha, Cd shift);             // u += alpha p, r -= alpha (A p - shift), z = r; |r|^2
    void flux (int dir, Cd col[3], Cd& form);     // the mean flux and the stationary form, over N

    CvView v;
    Box box;
    std::int64_t N = 0;
    int n[3] = {1, 1, 1}, nl = 0, zmode = 0;
    Cd ik0{1.0, 0.0};
    std::size_t work_bytes = 0;
    Gpu::DeviceVector<Cd> Td, u, r, p, lg;
    Gpu::DeviceVector<float> zr, zi, zext, l0, l1, l2;
    Gpu::DeviceVector<Cf> zh;
    Gpu::DeviceVector<std::int64_t> li, lj;
    Gpu::DeviceVector<double> ld;
    PlanF fwd, bwd;
};

void CvCg::init (Labels const& labels, int const nn[3], int nlab, int m, int film)
{
    for (int d = 0; d < 3; ++d) { n[d] = nn[d]; }
    N = static_cast<std::int64_t>(n[0]) * n[1] * n[2];
    box = Box(IntVect(0), IntVect(n[2] - 1, n[1] - 1, n[0] - 1));
    const LabelView lv = labels.view();
    v.lab = lv.lab;
    v.cm = lv.cmask;
    v.n0 = n[0]; v.n1 = n[1]; v.n2 = n[2];
    v.nlab = nlab; v.m = m; v.stride = nlab * nlab * m; v.film = film;
    zmode = film != 0 ? 1 : 0;
    auto eig = [] (int len, int cnt, Gpu::DeviceVector<float>& d) {
        std::vector<float> h(cnt);
        for (int i = 0; i < cnt; ++i) {
            const double s = std::sin(Math::pi<double>() * i / len);
            h[i] = static_cast<float>(4.0 * s * s);
        }
        d.resize(cnt);
        Gpu::copy(Gpu::hostToDevice, h.begin(), h.end(), d.begin());
    };
    const int nzf = zmode != 0 ? 2 * n[2] : n[2];              // a film: the box mirrored evenly about its z faces
    eig(n[0], n[0], l0);
    eig(n[1], n[1], l1);
    eig(nzf, nzf / 2 + 1, l2);
#ifdef AMREX_USE_CUDA
    const IntVect len(nzf, n[1], n[0]);
    fwd.init_r2c<FFT::Direction::forward>(len, nullptr, nullptr, false, 1);
    bwd.init_r2c<FFT::Direction::backward>(len, nullptr, nullptr, false, 1);
    std::size_t wf = 0, wb = 0;
    AMREX_CUFFT_SAFE_CALL(cufftGetSize(fwd.plan, &wf));
    AMREX_CUFFT_SAFE_CALL(cufftGetSize(bwd.plan, &wb));
    work_bytes = std::max(wf, wb);
#endif
}

void CvCg::alloc ()
{
    u.resize(N); r.resize(N); p.resize(N);
    zr.resize(N); zi.resize(N);
    const int nzf = zmode != 0 ? 2 * n[2] : n[2];
    zh.resize(static_cast<std::int64_t>(n[0]) * n[1] * (nzf / 2 + 1));
    zext.resize(zmode != 0 ? 2 * N : N);
#ifdef AMREX_USE_CUDA
    fwd.set_ptrs(zext.data(), zh.data());
    bwd.set_ptrs(zext.data(), zh.data());
#else
    const IntVect len(nzf, n[1], n[0]);
    fwd.init_r2c<FFT::Direction::forward>(len, zext.data(), zh.data(), false, 1);
    bwd.init_r2c<FFT::Direction::backward>(len, zext.data(), zh.data(), false, 1);
#endif
}

void CvCg::table (std::vector<Cd> const& Th, Cd k0)
{
    Td.resize(Th.size());
    Gpu::copy(Gpu::hostToDevice, Th.begin(), Th.end(), Td.begin());
    v.T = Td.data();
    ik0 = Cd(1.0, 0.0) / k0;
}

void CvCg::links (std::vector<std::int64_t> const& i, std::vector<std::int64_t> const& j, std::vector<double> const& d)
{
    nl = static_cast<int>(i.size());
    li.resize(nl); lj.resize(nl); ld.resize(3 * nl); lg.resize(nl);
    Gpu::copy(Gpu::hostToDevice, i.begin(), i.end(), li.begin());
    Gpu::copy(Gpu::hostToDevice, j.begin(), j.end(), lj.begin());
    Gpu::copy(Gpu::hostToDevice, d.begin(), d.end(), ld.begin());
}

void CvCg::link_values (std::vector<Cd> const& g)
{
    if (nl > 0) { Gpu::copy(Gpu::hostToDevice, g.begin(), g.end(), lg.begin()); }
}

namespace {
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void add_c (Cd* a, Cd const& x) noexcept
{
    double* q = reinterpret_cast<double*>(a);
    Gpu::Atomic::AddNoRet(q, x.real());
    Gpu::Atomic::AddNoRet(q + 1, x.imag());
}
}

void CvCg::load (int dir, double& bn2)
{
    const CvView w = v;
    Cd* rp = r.data();
    Cd* up = u.data();
    Cd* pp = p.data();
    ParallelFor(box, [=] AMREX_GPU_DEVICE (int k, int j, int i) noexcept
    {
        const auto b = w.nb(k, j, i);
        rp[b.c] = dir == 0 ? w.cond(0, b.c, b.xp) - w.cond(0, b.xm, b.c)
                : dir == 1 ? w.cond(1, b.c, b.yp) - w.cond(1, b.ym, b.c)
                           : w.cond(2, b.c, b.zp) - w.cond(2, b.zm, b.c);
        up[b.c] = Cd(0, 0);
        pp[b.c] = Cd(0, 0);
    });
    if (nl > 0) {
        const std::int64_t* a = li.data();
        const std::int64_t* b = lj.data();
        const double* d = ld.data();
        const Cd* g = lg.data();
        ParallelFor(nl, [=] AMREX_GPU_DEVICE (int q) noexcept
        {
            const Cd t = g[q] * d[3 * q + dir];
            add_c(rp + a[q], t);
            add_c(rp + b[q], -t);
        });
    }
    Gpu::streamSynchronize();
    ReduceOps<ReduceOpSum, ReduceOpSum> op;
    ReduceData<double, double> data(op);
    op.eval(box, data, [=] AMREX_GPU_DEVICE (int k, int j, int i) noexcept -> GpuTuple<double, double>
    {
        const Cd x = rp[w.at(i, j, k)];
        return {x.real(), x.imag()};
    });
    const auto h = data.value(op);
    const Cd mean(amrex::get<0>(h) / static_cast<double>(N), amrex::get<1>(h) / static_cast<double>(N));
    float* a = zr.data();
    float* e = zi.data();
    ReduceOps<ReduceOpSum> op2;
    ReduceData<double> data2(op2);
    op2.eval(box, data2, [=] AMREX_GPU_DEVICE (int k, int j, int i) noexcept -> GpuTuple<double>
    {
        const std::int64_t c = w.at(i, j, k);
        const Cd x = rp[c] - mean;
        rp[c] = x;
        a[c] = static_cast<float>(x.real());
        e[c] = static_cast<float>(x.imag());
        return {x.real() * x.real() + x.imag() * x.imag()};
    });
    bn2 = amrex::get<0>(data2.value(op2));
}

void CvCg::half (Gpu::DeviceVector<float>& av)
{
    const CvView w = v;
    float* a = av.data();
    float* e = zext.data();
    const std::int64_t n2 = n[2];
    const int film = zmode;
    const int nzf = film != 0 ? 2 * n[2] : n[2];
    ParallelFor(box, [=] AMREX_GPU_DEVICE (int k, int j, int i) noexcept
    {
        const std::int64_t line = (static_cast<std::int64_t>(i) * w.n1 + j) * (film != 0 ? 2 * n2 : n2);
        const float x = a[w.at(i, j, k)];
        e[line + k] = x;
        if (film != 0) { e[line + 2 * n2 - 1 - k] = x; }
    });
    Gpu::streamSynchronize();
    fwd.compute_r2c<FFT::Direction::forward>();
    Cf* h = zh.data();
    const float* a0 = l0.data();
    const float* a1 = l1.data();
    const float* a2 = l2.data();
    const std::int64_t m1 = n[1], m2 = nzf / 2 + 1;
    const float s = 1.f / (static_cast<float>(N) * static_cast<float>(nzf / n[2]));
    const int kdrop = film != 0 ? nzf / 2 : -1;                // the even line has no part in that mode
    const Box spec(IntVect(0), IntVect(nzf / 2, n[1] - 1, n[0] - 1));
    ParallelFor(spec, [=] AMREX_GPU_DEVICE (int k, int j, int i) noexcept
    {
        const float d = a0[i] + a1[j] + a2[k];
        const float f = (d > 0.f && k != kdrop) ? s / d : 0.f;
        Cf& c = h[(i * m1 + j) * m2 + k];
        c = Cf(c.real() * f, c.imag() * f);
    });
    Gpu::streamSynchronize();
    bwd.compute_r2c<FFT::Direction::backward>();
    ParallelFor(box, [=] AMREX_GPU_DEVICE (int k, int j, int i) noexcept
    {
        a[w.at(i, j, k)] = e[(static_cast<std::int64_t>(i) * w.n1 + j) * (film != 0 ? 2 * n2 : n2) + k];
    });
    Gpu::streamSynchronize();
}

void CvCg::sums_zr (Cd s[3])
{
    const CvView w = v;
    const Cd* rp = r.data();
    const float* a = zr.data();
    const float* e = zi.data();
    const Cd q = ik0;
    ReduceOps<ReduceOpSum, ReduceOpSum, ReduceOpSum, ReduceOpSum, ReduceOpSum, ReduceOpSum> op;
    ReduceData<double, double, double, double, double, double> data(op);
    op.eval(box, data, [=] AMREX_GPU_DEVICE (int k, int j, int i) noexcept
            -> GpuTuple<double, double, double, double, double, double>
    {
        const std::int64_t c = w.at(i, j, k);
        const Cd z = q * Cd(a[c], e[c]);
        const Cd t = z * rp[c];
        return {z.real(), z.imag(), t.real(), t.imag(), rp[c].real(), rp[c].imag()};
    });
    const auto h = data.value(op);
    s[0] = Cd(amrex::get<0>(h), amrex::get<1>(h));
    s[1] = Cd(amrex::get<2>(h), amrex::get<3>(h));
    s[2] = Cd(amrex::get<4>(h), amrex::get<5>(h));
}

void CvCg::direction (Cd shift, Cd beta)
{
    const CvView w = v;
    Cd* pp = p.data();
    const float* a = zr.data();
    const float* e = zi.data();
    const Cd q = ik0;
    ParallelFor(box, [=] AMREX_GPU_DEVICE (int k, int j, int i) noexcept
    {
        const std::int64_t c = w.at(i, j, k);
        pp[c] = (q * Cd(a[c], e[c]) - shift) + beta * pp[c];
    });
    Gpu::streamSynchronize();
}

void CvCg::sums_ap (Cd s[3])
{
    const CvView w = v;
    const Cd* pp = p.data();
    ReduceOps<ReduceOpSum, ReduceOpSum, ReduceOpSum, ReduceOpSum, ReduceOpSum, ReduceOpSum> op;
    ReduceData<double, double, double, double, double, double> data(op);
    op.eval(box, data, [=] AMREX_GPU_DEVICE (int k, int j, int i) noexcept
            -> GpuTuple<double, double, double, double, double, double>
    {
        const auto b = w.nb(k, j, i);
        const Cd a = w.apply(pp, b);
        const Cd t = a * pp[b.c];
        return {a.real(), a.imag(), t.real(), t.imag(), pp[b.c].real(), pp[b.c].imag()};
    });
    const auto h = data.value(op);
    s[0] = Cd(amrex::get<0>(h), amrex::get<1>(h));
    s[1] = Cd(amrex::get<2>(h), amrex::get<3>(h));
    s[2] = Cd(amrex::get<4>(h), amrex::get<5>(h));
}

void CvCg::links_ap (Cd& pap)
{
    if (nl == 0) { return; }
    const Cd* pp = p.data();
    const std::int64_t* a = li.data();
    const std::int64_t* b = lj.data();
    const Cd* g = lg.data();
    ReduceOps<ReduceOpSum, ReduceOpSum> op;
    ReduceData<double, double> data(op);
    op.eval(nl, data, [=] AMREX_GPU_DEVICE (int q) noexcept -> GpuTuple<double, double>
    {
        const Cd d = pp[a[q]] - pp[b[q]];
        const Cd t = g[q] * d * d;
        return {t.real(), t.imag()};
    });
    const auto h = data.value(op);
    pap += Cd(amrex::get<0>(h), amrex::get<1>(h));
}

void CvCg::links_step (Cd alpha)
{
    if (nl == 0) { return; }
    const Cd* pp = p.data();
    Cd* rp = r.data();
    const std::int64_t* a = li.data();
    const std::int64_t* b = lj.data();
    const Cd* g = lg.data();
    ParallelFor(nl, [=] AMREX_GPU_DEVICE (int q) noexcept
    {
        const Cd t = alpha * g[q] * (pp[a[q]] - pp[b[q]]);
        add_c(rp + a[q], -t);
        add_c(rp + b[q], t);
    });
    Gpu::streamSynchronize();
}

double CvCg::step (Cd alpha, Cd shift)
{
    const CvView w = v;
    const Cd* pp = p.data();
    Cd* rp = r.data();
    Cd* up = u.data();
    float* a = zr.data();
    float* e = zi.data();
    ReduceOps<ReduceOpSum> op;
    ReduceData<double> data(op);
    op.eval(box, data, [=] AMREX_GPU_DEVICE (int k, int j, int i) noexcept -> GpuTuple<double>
    {
        const auto b = w.nb(k, j, i);
        const Cd x = rp[b.c] - alpha * (w.apply(pp, b) - shift);
        up[b.c] += alpha * pp[b.c];
        rp[b.c] = x;
        a[b.c] = static_cast<float>(x.real());
        e[b.c] = static_cast<float>(x.imag());
        return {x.real() * x.real() + x.imag() * x.imag()};
    });
    return amrex::get<0>(data.value(op));
}

void CvCg::flux (int dir, Cd col[3], Cd& form)
{
    const CvView w = v;
    const Cd* up = u.data();
    const double gx = dir == 0 ? 1 : 0, gy = dir == 1 ? 1 : 0, gz = dir == 2 ? 1 : 0;
    ReduceOps<ReduceOpSum, ReduceOpSum, ReduceOpSum, ReduceOpSum, ReduceOpSum, ReduceOpSum, ReduceOpSum, ReduceOpSum> op;
    ReduceData<double, double, double, double, double, double, double, double> data(op);
    op.eval(box, data, [=] AMREX_GPU_DEVICE (int k, int j, int i) noexcept
            -> GpuTuple<double, double, double, double, double, double, double, double>
    {
        const auto b = w.nb(k, j, i);
        const Cd c = up[b.c];
        const Cd dx = up[b.xp] - c + gx, dy = up[b.yp] - c + gy, dz = up[b.zp] - c + gz;
        const Cd fx = w.cond(0, b.c, b.xp) * dx, fy = w.cond(1, b.c, b.yp) * dy, fz = w.cond(2, b.c, b.zp) * dz;
        const Cd q = fx * dx + fy * dy + fz * dz;
        return {fx.real(), fx.imag(), fy.real(), fy.imag(), fz.real(), fz.imag(), q.real(), q.imag()};
    });
    const auto h = data.value(op);
    const double M = 1.0 / static_cast<double>(N);
    col[0] = Cd(amrex::get<0>(h) * M, amrex::get<1>(h) * M);
    col[1] = Cd(amrex::get<2>(h) * M, amrex::get<3>(h) * M);
    col[2] = Cd(amrex::get<4>(h) * M, amrex::get<5>(h) * M);
    form = Cd(amrex::get<6>(h) * M, amrex::get<7>(h) * M);
    if (nl == 0) { return; }
    const std::int64_t* a = li.data();
    const std::int64_t* b = lj.data();
    const double* d = ld.data();
    const Cd* g = lg.data();
    ReduceData<double, double, double, double, double, double, double, double> data2(op);
    op.eval(nl, data2, [=] AMREX_GPU_DEVICE (int q) noexcept
            -> GpuTuple<double, double, double, double, double, double, double, double>
    {
        const Cd dphi = up[b[q]] - up[a[q]] + d[3 * q + dir];
        const Cd f = g[q] * dphi, e = f * dphi;
        return {f.real() * d[3 * q], f.imag() * d[3 * q], f.real() * d[3 * q + 1], f.imag() * d[3 * q + 1],
                f.real() * d[3 * q + 2], f.imag() * d[3 * q + 2], e.real(), e.imag()};
    });
    const auto h2 = data2.value(op);
    col[0] += Cd(amrex::get<0>(h2) * M, amrex::get<1>(h2) * M);
    col[1] += Cd(amrex::get<2>(h2) * M, amrex::get<3>(h2) * M);
    col[2] += Cd(amrex::get<4>(h2) * M, amrex::get<5>(h2) * M);
    form += Cd(amrex::get<6>(h2) * M, amrex::get<7>(h2) * M);
}

void run_cv ()
{
    const double t_start = amrex::second();
    ParmParse pm("mpamr");
    Vector<int> nv;
    pm.getarr("n", nv);
    const int n[3] = {nv[0], nv[1], nv[2]};
    std::string lf, cf, casef, lkf, result = "result.json";
    int nlab = 0, ncls = 0, ncase = 0, nlk = 0, film = 0, maxiter = 20000;
    double tol = 1e-7, mem_gb = 0;
    pm.get("labels", lf);
    pm.query("cmask", cf);
    pm.get("nlab", nlab);
    pm.query("ncls", ncls);
    pm.get("ncase", ncase);
    pm.get("cases", casef);
    pm.query("links", lkf);
    pm.query("nlinks", nlk);
    pm.query("film", film);
    pm.query("tol", tol);
    pm.query("max_iter", maxiter);
    pm.query("mem_gb", mem_gb);
    pm.query("result", result);
    if (cf.empty()) { ncls = 0; }
    const int m = ncls + 1;
    const std::size_t len = 1 + 2 * (1 + 3 * static_cast<std::size_t>(nlab) + static_cast<std::size_t>(nlab) * nlab * ncls + nlk);
    std::vector<double> C(len * ncase);
    {
        std::ifstream fh(casef, std::ios::binary);
        fh.read(reinterpret_cast<char*>(C.data()), static_cast<std::streamsize>(C.size() * 8));
        if (!fh) { amrex::Abort("mpsim_amr: the file of the cases is short"); }
    }
    std::vector<std::int64_t> la(nlk), lb(nlk);
    std::vector<double> ldv(3 * static_cast<std::size_t>(nlk));
    if (nlk > 0) {
        std::ifstream lk(lkf, std::ios::binary);
        lk.read(reinterpret_cast<char*>(la.data()), static_cast<std::streamsize>(8) * nlk);
        lk.read(reinterpret_cast<char*>(lb.data()), static_cast<std::streamsize>(8) * nlk);
        lk.read(reinterpret_cast<char*>(ldv.data()), static_cast<std::streamsize>(24) * nlk);
        if (!lk) { amrex::Abort("mpsim_amr: the links file is shorter than nlinks"); }
        const std::int64_t ncell = static_cast<std::int64_t>(n[0]) * n[1] * n[2];
        for (int q = 0; q < nlk; ++q) {
            if (la[q] < 0 || la[q] >= ncell || lb[q] < 0 || lb[q] >= ncell) {
                amrex::Abort("mpsim_amr: a link outside the grid");
            }
        }
    }
    Labels labels;
    labels.load(lf, cf, n);
    CvCg S;
    S.init(labels, n, nlab, m, film);
    S.links(la, lb, ldv);
    const double N = static_cast<double>(S.N);
    const int nzf = film != 0 ? 2 * n[2] : n[2];
    const double need = 1.02 * (48.0 * N + 8.0 * N + 4.0 * N * (film != 0 ? 2 : 1)
                                + 8.0 * n[0] * static_cast<double>(n[1]) * (nzf / 2 + 1) + 2.0 * N
                                + static_cast<double>(S.work_bytes)) + 64e6 + 56.0 * nlk;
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
    amrex::Print() << "mpsim_amr: complex admittivity on " << S.N << " voxels, " << ncase << " cases: about " << need / 1e9
                   << " GB\n";
    if (need > lim) {
        f << "{\"method\": \"cv-cg\", \"device\": \"" << dev << "\", \"fits\": false, \"need_gb\": " << need / 1e9
          << ", \"free_gb\": " << std::min(lim, avail) / 1e9 << "}\n";
        return;
    }
    S.alloc();
    f << "{\n  \"method\": \"complex FV, COCG with the FFT (AMReX " << amrex::Version() << ")\",\n  \"device\": \"" << dev
      << "\", \"fits\": true, \"need_gb\": " << need / 1e9 << ", \"links\": " << nlk << ", \"film\": " << film
      << ",\n  \"cases\": [";
    for (int q = 0; q < ncase; ++q) {
        const double t0 = amrex::second();
        const double* c = &C[len * q];
        const int dir = static_cast<int>(c[0]);
        auto z = [] (const double* a) { return Cd(a[0], a[1]); };
        const Cd k0 = z(c + 1);
        const double* vx = c + 3;
        const double* rc = vx + 6 * nlab;
        const double* gl = rc + 2 * static_cast<std::size_t>(nlab) * nlab * ncls;
        std::vector<Cd> T(3 * static_cast<std::size_t>(nlab) * nlab * m), lgv(nlk);
        for (int d = 0; d < 3; ++d) {
            for (int a = 0; a < nlab; ++a) {
                for (int b = 0; b < nlab; ++b) {
                    const Cd va = z(vx + 2 * (d * nlab + a)), vb = z(vx + 2 * (d * nlab + b));
                    // as complex_cond._faces_cx: one label on both sides is that label's value itself
                    const Cd base = a == b ? Cd(1.0, 0.0) / va : Cd(0.5, 0.0) / va + Cd(0.5, 0.0) / vb;
                    Cd* t = &T[(static_cast<std::size_t>(d) * nlab * nlab + a * nlab + b) * m];
                    t[0] = Cd(1.0, 0.0) / base;
                    for (int e = 0; e < ncls; ++e) {
                        t[1 + e] = Cd(1.0, 0.0) / (base + z(rc + 2 * ((static_cast<std::size_t>(a) * nlab + b) * ncls + e)));
                    }
                }
            }
        }
        for (int l = 0; l < nlk; ++l) { lgv[l] = z(gl + 2 * static_cast<std::size_t>(l)); }
        S.table(T, k0);
        S.link_values(lgv);
        double bn2 = 0;
        S.load(dir, bn2);
        const double bn = bn2 > 0 ? std::sqrt(bn2) : 1.0;
        int its = 0;
        double res = 1.0;
        bool conv = bn2 == 0;
        if (bn2 > 0) {
            Cd s[3];
            S.precond();
            S.sums_zr(s);
            Cd mz = s[0] / N;
            Cd rho = s[1] - mz * s[2];
            S.direction(mz, Cd(0, 0));
            for (int it = 1; it <= maxiter; ++it) {
                its = it;
                S.sums_ap(s);
                S.links_ap(s[1]);
                const Cd ma = s[0] / N;
                const Cd pap = s[1] - ma * s[2];
                if (pap.real() == 0 && pap.imag() == 0) { break; }
                const Cd alpha = rho / pap;
                S.links_step(alpha);
                res = std::sqrt(std::max(S.step(alpha, ma), 0.0)) / bn;
                if (it % 5 == 0 || res < tol) {
                    amrex::Print() << "cv: case " << q << " it " << it << " res " << res << std::endl;
                }
                if (res < tol) { conv = true; break; }
                S.precond();
                S.sums_zr(s);
                mz = s[0] / N;
                const Cd rn = s[1] - mz * s[2];
                S.direction(mz, rn / rho);
                rho = rn;
            }
        }
        Cd col[3], form;
        S.flux(dir, col, form);
        f << (q ? ", " : "") << "\n    {\"dir\": " << dir << ", \"column\": [" << col[0].real() << ", " << col[0].imag() << ", "
          << col[1].real() << ", " << col[1].imag() << ", " << col[2].real() << ", " << col[2].imag() << "], \"form\": ["
          << form.real() << ", " << form.imag() << "], \"iterations\": " << its << ", \"residual\": " << res
          << ", \"converged\": " << (conv ? "true" : "false") << ", \"seconds\": " << amrex::second() - t0 << "}";
    }
    f << "],\n  \"seconds\": " << amrex::second() - t_start << "\n}\n";
}

#endif  // AMREX_USE_FFT

}  // namespace mpamr
