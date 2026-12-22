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
//   aid, kturned, nturned    optional (5.18.0): particles whose conductivity tensors are turned in the box (hexagonal
//                            boron nitride platelets, say) - aid the particle of every cell (int32, -1 none, NumPy's
//                            C order), kturned per particle kxx kyy kzz kxy kxz kyz (float64 x 6, in the units of k).
//                            As conduction.py: the diagonal on the faces, cell by cell (the two half cells in series
//                            with the interface resistances), the off-diagonal terms inside each particle by the
//                            positive one-sided-difference form of fvturn.py (each side to a cell of the same
//                            particle weighted 1/2), so the operator stays symmetric positive definite. The result
//                            says "turned": nturned.
//   film                     optional (5.18.0): 1 for a film between walls - periodic in x and y, the real thickness in
//                            z (conduction.solve_direction with film, solve_film_z): no face across the film's faces.
//                            In-plane (dirs 0 or 1) the faces are insulated, and the preconditioner is the cosine
//                            transform along z (as the FFT of the box mirrored evenly about its z faces).
//   plates                   with film: tb tt - the film between two plates at tb (below z = 0) and tt (above z = n2),
//                            each touching the cells of the layer next to it through that half cell (conductance
//                            2 k_z), as solve_film_z: the potential itself is solved for (no periodic split), and the
//                            preconditioner is the sine transform along z (the box mirrored oddly). One solve; the
//                            result gives the heat through each plate, the in-plane fluxes and the energy split.
//   kvox                     with plates: float64 x 3 N, the value of every voxel along x, y and z (in the units of k)
//                            in place of its label's - a conductivity that follows the local temperature
//   heat                     with plates: float64 x N, the heat (or current) generated per volume times h^2, in the
//                            units of k times those of the potential
//   x0, u_out                with plates: float64 x N, a first guess of the field, and the file the field is written to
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
#include <limits>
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
    // turned particles (5.18.0), else nullptr: the particle of every cell (-1 none), per particle kxx kyy kzz kxy kxz
    // kyz over the scale, 0.5 / k of every label along x, y, z over the scale (3 * nlab), the resistance of a face
    // beyond its two half cells [(a * nlab + b) * m + c] over the scale, and the cross terms' s0 s1 s2 of every cell
    // (3 x N; nullptr when no tensor has off-diagonal terms)
    const int* aid = nullptr;
    const Real* Kp = nullptr;
    const Real* H = nullptr;
    const Real* R = nullptr;
    const Real* xs = nullptr;
    // a film between walls (5.18.0): no face across its z faces; plates: each z face held through its half cell; the
    // value of every voxel along x, y, z over the scale (3 x N) or nullptr
    int film = 0, plates = 0;
    const Real* KV = nullptr;

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    std::int64_t at (std::int64_t i, std::int64_t j, std::int64_t k) const noexcept { return (i * n1 + j) * n2 + k; }

    // 0.5 / k of cell s along axis (its particle's tensor diagonal, else its label's value)
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    Real half (int axis, std::int64_t s) const noexcept
    {
        if (KV != nullptr) { return Real(0.5) / KV[axis * (n0 * n1 * n2) + s]; }
        const int p = aid != nullptr ? aid[s] : -1;
        return p >= 0 ? Real(0.5) / Kp[6 * p + axis] : H[axis * nlab + lab[s]];
    }

    // the conductance of the +axis face of cell s, whose neighbour there is cell t
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    Real cond (int axis, std::int64_t s, std::int64_t t) const noexcept
    {
        if (film != 0 && axis == 2 && s % n2 == n2 - 1) { return Real(0); }     // across the film's faces
        int q = 0;
        if (cm != nullptr) {
            const int c = cm[s];
            if ((c >> axis) & 1) { q = (m == 2) ? 1 : (c >> 3) + 1; }
        }
        if (R != nullptr) {
            return Real(1) / (half(axis, s) + half(axis, t)
                              + R[(static_cast<int>(lab[s]) * nlab + static_cast<int>(lab[t])) * m + q]);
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
        Real a = cond(0, b.c, b.xp) * (c - p[b.xp]) + cond(0, b.xm, b.c) * (c - p[b.xm])
               + cond(1, b.c, b.yp) * (c - p[b.yp]) + cond(1, b.ym, b.c) * (c - p[b.ym])
               + cond(2, b.c, b.zp) * (c - p[b.zp]) + cond(2, b.zm, b.c) * (c - p[b.zm]);
        if (plates != 0) { a += plate(b.c) * c; }
        return xs != nullptr ? a + cross_gather(b) : a;
    }

    // the conductance between cell s and the plates next to it (2 k_z for the first and the last layer, both for a
    // film one cell thick), 0 elsewhere
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    Real plate (std::int64_t s) const noexcept
    {
        const std::int64_t k = s % n2;
        const Real g = Real(1) / half(2, s);
        return (k == 0 ? g : Real(0)) + (k == n2 - 1 ? g : Real(0));
    }

    // ---- the cross terms of turned particles (solvers/fvturn.py)
    // the weight of the side of cell s towards cell t: 1/2 when both lie in the same particle
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    Real w (std::int64_t s, std::int64_t t) const noexcept { return aid[t] == aid[s] ? Real(0.5) : Real(0); }

    // s0 s1 s2 of cell b.c for the field f plus the unit gradient `add` along dir (zero outside the particles)
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    void cross_s (const double* f, Nb const& b, int dir, Real add, Real s[3]) const noexcept
    {
        const int p = aid[b.c];
        if (p < 0) { s[0] = s[1] = s[2] = 0; return; }
        const Real c = f[b.c];
        const Real wp0 = w(b.c, b.xp), wm0 = w(b.c, b.xm), wp1 = w(b.c, b.yp), wm1 = w(b.c, b.ym),
                   wp2 = w(b.c, b.zp), wm2 = w(b.c, b.zm);
        const Real g0 = dir == 0 ? add : Real(0), g1 = dir == 1 ? add : Real(0), g2 = dir == 2 ? add : Real(0);
        const Real A0 = wp0 * (f[b.xp] - c + g0) + wm0 * (c - f[b.xm] + g0);
        const Real A1 = wp1 * (f[b.yp] - c + g1) + wm1 * (c - f[b.ym] + g1);
        const Real A2 = wp2 * (f[b.zp] - c + g2) + wm2 * (c - f[b.zm] + g2);
        const Real W0 = wp0 + wm0, W1 = wp1 + wm1, W2 = wp2 + wm2;
        const Real kxy = Kp[6 * p + 3], kxz = Kp[6 * p + 4], kyz = Kp[6 * p + 5];
        s[0] = kxy * A1 * W2 + kxz * A2 * W1;
        s[1] = kxy * A0 * W2 + kyz * A2 * W0;
        s[2] = kxz * A0 * W1 + kyz * A1 * W0;
    }

    // F0 .. F5 of cell b.c from the stored s: dE / dD of its six one-sided differences
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    void cross_F (Nb const& b, std::int64_t N, Real F[6]) const noexcept
    {
        if (aid[b.c] < 0) { for (int q = 0; q < 6; ++q) { F[q] = 0; } return; }
        const Real s0 = xs[b.c], s1 = xs[N + b.c], s2 = xs[2 * N + b.c];
        F[0] = w(b.c, b.xp) * s0; F[1] = w(b.c, b.xm) * s0;
        F[2] = w(b.c, b.yp) * s1; F[3] = w(b.c, b.ym) * s1;
        F[4] = w(b.c, b.zp) * s2; F[5] = w(b.c, b.zm) * s2;
    }

    // dE_cross / du at cell b.c: its own sides and its neighbours' sides towards it
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    Real cross_gather (Nb const& b) const noexcept
    {
        const std::int64_t N = n0 * n1 * n2;
        Real F[6];
        cross_F(b, N, F);
        Real g = -F[0] + F[1] - F[2] + F[3] - F[4] + F[5];
        // F0 of the -x neighbour (its +x side, towards this cell), F1 of the +x neighbour, ...
        if (aid[b.xm] >= 0) { g += w(b.xm, b.c) * xs[b.xm]; }
        if (aid[b.xp] >= 0) { g -= w(b.xp, b.c) * xs[b.xp]; }
        if (aid[b.ym] >= 0) { g += w(b.ym, b.c) * xs[N + b.ym]; }
        if (aid[b.yp] >= 0) { g -= w(b.yp, b.c) * xs[N + b.yp]; }
        if (aid[b.zm] >= 0) { g += w(b.zm, b.c) * xs[2 * N + b.zm]; }
        if (aid[b.zp] >= 0) { g -= w(b.zp, b.c) * xs[2 * N + b.zp]; }
        return g;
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
    // the turned particles (5.18.0)
    void set_turned (std::vector<int> const& aidh, std::vector<double> const& Kph, std::vector<double> const& Hh,
                     std::vector<double> const& Rh, bool cross, std::vector<double> const* KVh = nullptr);
    void set_half (std::vector<double> const& Hh);  // the labels' half cells alone (the plates of a film)
    void cross_update (const double* f, int dir, Real add);     // xs = s of the field f (+ the unit gradient)
    void cross_load (int dir);                    // r -= the cross terms of the unit gradient alone
    void cross_flux (int dir, Real col[3]);       // col += the cross terms' mean flux (xs of u + the gradient)
    Real cross_energy (int dir, int target);      // their energy in the cells of label target, over N
    // the film between plates (5.18.0)
    Real load_plates (Real tb, Real tt, std::vector<double> const* src, std::vector<double> const* x0);
    void plate_sums (Real tb, Real tt, Real out[4]);   // sum gb (u - tb), sum gt (u - tt), x and y face flux sums
    Real plate_energy (Real tb, Real tt, int target);  // the plates' half cells in the cells of label target, over N
    void links_apply_r (const double* f);         // r -= the links' part of A f
    void write_u (std::string const& file);       // u in float64
    int zmode = 0;                                // 0 periodic, 1 the z faces insulated (even), 2 held (odd)
    Real scale = 1, pl_tb = 1, pl_tt = 0;         // the values' scale; the plates' values
    Real norm_r ();
    Gpu::DeviceVector<float> zext;                // the box mirrored about its z faces (zmode 1, 2)
    Gpu::DeviceVector<Real> KVd;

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
    Gpu::DeviceVector<int> aidd;
    Gpu::DeviceVector<Real> Kpd, Hd, Rd, xsd;
    int nturned = 0;
};

void FvCg::set_half (std::vector<double> const& Hh)
{
    Hd.resize(Hh.size());
    Gpu::copy(Gpu::hostToDevice, Hh.begin(), Hh.end(), Hd.begin());
    v.H = Hd.data();
}

Real FvCg::norm_r ()
{
    const FvView w = v;
    const double* rp = r.data();
    ReduceOps<ReduceOpSum> op;
    ReduceData<Real> data(op);
    op.eval(box, data, [=] AMREX_GPU_DEVICE (int k, int j, int i) noexcept -> GpuTuple<Real>
    {
        const Real x = rp[w.at(i, j, k)];
        return {x * x};
    });
    return amrex::get<0>(data.value(op));
}

// the faces cell by cell (5.18.0): turned particles (aidh, Kph, cross terms) and/or the value of every voxel (KVh, 3 N
// over the scale); Hh the labels' half cells, Rh the faces' resistances beyond them
void FvCg::set_turned (std::vector<int> const& aidh, std::vector<double> const& Kph, std::vector<double> const& Hh,
                       std::vector<double> const& Rh, bool cross, std::vector<double> const* KVh)
{
    nturned = static_cast<int>(Kph.size() / 6);
    auto to_dev = [] (auto const& h, auto& d) {
        d.resize(h.size());
        Gpu::copy(Gpu::hostToDevice, h.begin(), h.end(), d.begin());
    };
    if (nturned > 0) {
        to_dev(aidh, aidd);
        to_dev(Kph, Kpd);
        v.aid = aidd.data();
        v.Kp = Kpd.data();
    }
    if (KVh != nullptr) {
        to_dev(*KVh, KVd);
        v.KV = KVd.data();
    }
    to_dev(Hh, Hd);
    to_dev(Rh, Rd);
    v.H = Hd.data();
    v.R = Rd.data();
    if (cross) {
        xsd.resize(3 * N);
        v.xs = xsd.data();
    }
    Gpu::streamSynchronize();
}

void FvCg::cross_update (const double* f, int dir, Real add)
{
    if (v.xs == nullptr) { return; }
    const FvView w = v;
    Real* x = xsd.data();
    const std::int64_t NN = N;
    ParallelFor(box, [=] AMREX_GPU_DEVICE (int k, int j, int i) noexcept
    {
        const auto b = w.nb(k, j, i);
        Real s[3];
        w.cross_s(f, b, dir, add, s);
        x[b.c] = s[0];
        x[NN + b.c] = s[1];
        x[2 * NN + b.c] = s[2];
    });
    Gpu::streamSynchronize();
}

// u is zero here (load() has set it): xs of the unit gradient alone, then r -= dE_cross / du
void FvCg::cross_load (int dir)
{
    if (v.xs == nullptr) { return; }
    cross_update(u.data(), dir, Real(1));
    const FvView w = v;
    double* rp = r.data();
    ParallelFor(box, [=] AMREX_GPU_DEVICE (int k, int j, int i) noexcept
    {
        const auto b = w.nb(k, j, i);
        rp[b.c] -= w.cross_gather(b);
    });
    Gpu::streamSynchronize();
}

// the cross terms' share of the mean flux: sum of F_2ax + F_2ax+1 over the cells, over N (xs of u + the gradient)
void FvCg::cross_flux (int dir, Real col[3])
{
    if (v.xs == nullptr) { return; }
    amrex::ignore_unused(dir);
    const FvView w = v;
    const std::int64_t NN = N;
    ReduceOps<ReduceOpSum, ReduceOpSum, ReduceOpSum> op;
    ReduceData<Real, Real, Real> data(op);
    op.eval(box, data, [=] AMREX_GPU_DEVICE (int k, int j, int i) noexcept -> GpuTuple<Real, Real, Real>
    {
        const auto b = w.nb(k, j, i);
        Real F[6];
        w.cross_F(b, NN, F);
        return {F[0] + F[1], F[2] + F[3], F[4] + F[5]};
    });
    const auto h = data.value(op);
    col[0] += amrex::get<0>(h) / static_cast<Real>(N);
    col[1] += amrex::get<1>(h) / static_cast<Real>(N);
    col[2] += amrex::get<2>(h) / static_cast<Real>(N);
}

// the cross terms' energy (as conduction._energy counts it) in the cells of label target, over N
Real FvCg::cross_energy (int dir, int target)
{
    if (v.xs == nullptr || target >= v.nlab) { return 0; }
    const FvView w = v;
    const double* f = u.data();
    const std::int64_t NN = N;
    const Real g0 = dir == 0 ? 1 : 0, g1 = dir == 1 ? 1 : 0, g2 = dir == 2 ? 1 : 0;
    ReduceOps<ReduceOpSum> op;
    ReduceData<Real> data(op);
    op.eval(box, data, [=] AMREX_GPU_DEVICE (int k, int j, int i) noexcept -> GpuTuple<Real>
    {
        const auto b = w.nb(k, j, i);
        if (w.aid[b.c] < 0 || w.lab[b.c] != target) { return {Real(0)}; }
        Real F[6];
        w.cross_F(b, NN, F);
        const Real c = f[b.c];
        return {F[0] * (f[b.xp] - c + g0) + F[1] * (c - f[b.xm] + g0) + F[2] * (f[b.yp] - c + g1)
                + F[3] * (c - f[b.ym] + g1) + F[4] * (f[b.zp] - c + g2) + F[5] * (c - f[b.zm] + g2)};
    });
    return amrex::get<0>(data.value(op)) / static_cast<Real>(N);
}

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
        const Real dphi = up[b[q]] - up[a[q]] + (dir >= 0 ? d[3 * q + dir] : Real(0));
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
    const int nzf = zmode != 0 ? 2 * n[2] : n[2];              // a film: the box mirrored about its z faces
    eig(n[0], n[0], l0);
    eig(n[1], n[1], l1);
    eig(nzf, nzf / 2 + 1, l2);
#ifdef AMREX_USE_CUDA
    // the FFT's plans first: they say how much work memory they need, before any field is stored
    const IntVect len(nzf, n[1], n[0]);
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
    const int nzf = zmode != 0 ? 2 * n[2] : n[2];
    zh.resize(static_cast<std::int64_t>(n[0]) * n[1] * (nzf / 2 + 1));
    if (zmode != 0) { zext.resize(2 * N); }
    float* zf = zmode != 0 ? zext.data() : z.data();
#ifdef AMREX_USE_CUDA
    fwd.set_ptrs(zf, zh.data());
    bwd.set_ptrs(zf, zh.data());
#else
    const IntVect len(nzf, n[1], n[0]);
    fwd.init_r2c<FFT::Direction::forward>(len, zf, zh.data(), false, 1);
    bwd.init_r2c<FFT::Direction::backward>(len, zf, zh.data(), false, 1);
#endif
}

void FvCg::free_work ()
{
    auto drop = [] (auto& w) { std::remove_reference_t<decltype(w)> e; w.swap(e); };
    drop(r); drop(p); drop(z); drop(zh); drop(zext);
}

void FvCg::range (Real& kmin, Real& kmax)
{
    const FvView w = v;
    ReduceOps<ReduceOpMin, ReduceOpMax> op;
    ReduceData<Real, Real> data(op);
    op.eval(box, data, [=] AMREX_GPU_DEVICE (int k, int j, int i) noexcept -> GpuTuple<Real, Real>
    {
        const auto b = w.nb(k, j, i);
        const Real f[3] = {w.cond(0, b.c, b.xp), w.cond(1, b.c, b.yp), w.cond(2, b.c, b.zp)};
        Real lo = std::numeric_limits<Real>::max(), hi = 0;
        for (Real x : f) {                            // the faces present (a film's z faces carry nothing)
            if (x > Real(0)) { lo = amrex::min(lo, x); hi = amrex::max(hi, x); }
        }
        return {lo, hi};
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
    links_load(dir);
    cross_load(dir);
    // the mean of the load after the links and the cross terms (theirs sum to zero; the CPU solver takes it after)
    ReduceOps<ReduceOpSum> opm;
    ReduceData<Real> datam(opm);
    opm.eval(box, datam, [=] AMREX_GPU_DEVICE (int k, int j, int i) noexcept -> GpuTuple<Real>
    { return {rp[w.at(i, j, k)]}; });
    amrex::ignore_unused(data.value(op));
    const Real mean = amrex::get<0>(datam.value(opm)) / static_cast<Real>(N);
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
    const int nzf = zmode != 0 ? 2 * n[2] : n[2];
    if (zmode != 0) {
        // the box mirrored about its z faces: evenly for insulated faces (the cosine transform), oddly for faces held
        // at zero half a cell beyond the last cells (the sine transform)
        const FvView w = v;
        const float* zp = z.data();
        float* e = zext.data();
        const float sg = zmode == 2 ? -1.f : 1.f;
        const std::int64_t n2 = n[2];
        ParallelFor(box, [=] AMREX_GPU_DEVICE (int k, int j, int i) noexcept
        {
            const std::int64_t line = (static_cast<std::int64_t>(i) * w.n1 + j) * 2 * n2;
            const float x = zp[w.at(i, j, k)];
            e[line + k] = x;
            e[line + 2 * n2 - 1 - k] = sg * x;
        });
        Gpu::streamSynchronize();
    }
    fwd.compute_r2c<FFT::Direction::forward>();
    Cf* h = zh.data();
    const float* a0 = l0.data();
    const float* a1 = l1.data();
    const float* a2 = l2.data();
    const std::int64_t m1 = n[1], m2 = nzf / 2 + 1;
    const float s = 1.f / (k0 * static_cast<float>(N) * static_cast<float>(nzf / n[2]));
    const Box spec(IntVect(0), IntVect(nzf / 2, n[1] - 1, n[0] - 1));
    // (5.18.0) the mirrored line has no part in one z mode: the odd line (sine transform) none at k = 0, the even one
    // (cosine transform) none at k = n2. In single precision the FFT leaves rounding there, and at k = 0 the long x, y
    // modes multiply it by up to n^2 / (4 pi^2). Those modes are dropped, as the transforms have none. (Not the cause
    // of the 5e-5 between the CPU's and the GPU's k_zz, which dropping them did not change: that was the plate's heat,
    // linear in the error of u - see _plates_result, amr_fv.py.)
    const int kdrop = zmode == 2 ? 0 : (zmode == 1 ? nzf / 2 : -1);
    ParallelFor(spec, [=] AMREX_GPU_DEVICE (int k, int j, int i) noexcept
    {
        const float d = a0[i] + a1[j] + a2[k];
        const float f = (d > 0.f && k != kdrop) ? s / d : 0.f;
        Cf& c = h[(i * m1 + j) * m2 + k];
        c = Cf(c.real() * f, c.imag() * f);
    });
    Gpu::streamSynchronize();
    bwd.compute_r2c<FFT::Direction::backward>();
    if (zmode != 0) {
        const FvView w = v;
        float* zp = z.data();
        const float* e = zext.data();
        const std::int64_t n2 = n[2];
        ParallelFor(box, [=] AMREX_GPU_DEVICE (int k, int j, int i) noexcept
        {
            zp[w.at(i, j, k)] = e[(static_cast<std::int64_t>(i) * w.n1 + j) * 2 * n2 + k];
        });
        Gpu::streamSynchronize();
    }
}

// the film between plates: r = b - A u with b the plates' values through their half cells (and the source), u the
// first guess (or the preconditioned load, as the CPU solver starts); z = r. Returns |b|^2.
Real FvCg::load_plates (Real tb, Real tt, std::vector<double> const* src, std::vector<double> const* x0)
{
    const FvView w = v;
    double* rp = r.data();
    double* up = u.data();
    double* pp = p.data();
    float* zp = z.data();
    Gpu::DeviceVector<Real> sd;
    const Real* sp = nullptr;
    if (src != nullptr) {
        sd.resize(N);
        Gpu::copy(Gpu::hostToDevice, src->begin(), src->end(), sd.begin());
        sp = sd.data();
    }
    const Real inv_scale = Real(1) / scale;
    ReduceOps<ReduceOpSum> op;
    ReduceData<Real> data(op);
    op.eval(box, data, [=] AMREX_GPU_DEVICE (int k, int j, int i) noexcept -> GpuTuple<Real>
    {
        const std::int64_t c = w.at(i, j, k);
        const Real g = Real(1) / w.half(2, c);
        Real x = (k == 0 ? g * tb : Real(0)) + (k == w.n2 - 1 ? g * tt : Real(0));
        if (sp != nullptr) { x += sp[c] * inv_scale; }
        rp[c] = x;
        pp[c] = 0;
        zp[c] = static_cast<float>(x);
        return {x * x};
    });
    const Real bn2 = amrex::get<0>(data.value(op));
    if (x0 != nullptr) {
        Gpu::copy(Gpu::hostToDevice, x0->begin(), x0->end(), u.begin());
    } else {
        precond();                                    // the constant-coefficient solution of the load
        ParallelFor(box, [=] AMREX_GPU_DEVICE (int k, int j, int i) noexcept
        {
            const std::int64_t c = w.at(i, j, k);
            up[c] = static_cast<Real>(zp[c]);
        });
    }
    Gpu::streamSynchronize();
    cross_update(up, 0, Real(0));
    ParallelFor(box, [=] AMREX_GPU_DEVICE (int k, int j, int i) noexcept
    {
        const auto b = w.nb(k, j, i);
        rp[b.c] -= w.apply(up, b);
    });
    Gpu::streamSynchronize();
    links_apply_r(up);
    ParallelFor(box, [=] AMREX_GPU_DEVICE (int k, int j, int i) noexcept
    {
        const std::int64_t c = w.at(i, j, k);
        zp[c] = static_cast<float>(rp[c]);
    });
    Gpu::streamSynchronize();
    return bn2;
}

void FvCg::links_apply_r (const double* f)
{
    if (nl == 0) { return; }
    double* rp = r.data();
    const std::int64_t* a = li.data();
    const std::int64_t* b = lj.data();
    const double* g = lg.data();
    ParallelFor(nl, [=] AMREX_GPU_DEVICE (int q) noexcept
    {
        const Real t = g[q] * (f[a[q]] - f[b[q]]);
        Gpu::Atomic::AddNoRet(rp + a[q], -t);
        Gpu::Atomic::AddNoRet(rp + b[q], t);
    });
    Gpu::streamSynchronize();
}

// sum over the first layer of gb (u - tb), over the last of gt (u - tt), and the x and y face flux sums
// k (u(+) - u) (solve_film_z's q_bottom, q_top, qx, qy before their factors)
void FvCg::plate_sums (Real tb, Real tt, Real out[4])
{
    const FvView w = v;
    const double* up = u.data();
    ReduceOps<ReduceOpSum, ReduceOpSum, ReduceOpSum, ReduceOpSum> op;
    ReduceData<Real, Real, Real, Real> data(op);
    op.eval(box, data, [=] AMREX_GPU_DEVICE (int k, int j, int i) noexcept -> GpuTuple<Real, Real, Real, Real>
    {
        const auto b = w.nb(k, j, i);
        const Real c = up[b.c];
        const Real g = Real(1) / w.half(2, b.c);
        return {k == 0 ? g * (c - tb) : Real(0), k == w.n2 - 1 ? g * (c - tt) : Real(0),
                w.cond(0, b.c, b.xp) * (up[b.xp] - c), w.cond(1, b.c, b.yp) * (up[b.yp] - c)};
    });
    const auto h = data.value(op);
    out[0] = amrex::get<0>(h);
    out[1] = amrex::get<1>(h);
    out[2] = amrex::get<2>(h);
    out[3] = amrex::get<3>(h);
}

// the dissipation of the plates' half cells, gb (tb - u)^2 and gt (u - tt)^2, in the cells of label target, over N
Real FvCg::plate_energy (Real tb, Real tt, int target)
{
    const FvView w = v;
    const double* up = u.data();
    ReduceOps<ReduceOpSum> op;
    ReduceData<Real> data(op);
    op.eval(box, data, [=] AMREX_GPU_DEVICE (int k, int j, int i) noexcept -> GpuTuple<Real>
    {
        const std::int64_t c = w.at(i, j, k);
        if (w.lab[c] != target) { return {Real(0)}; }
        const Real g = Real(1) / w.half(2, c);
        Real e = 0;
        if (k == 0) { e += g * (tb - up[c]) * (tb - up[c]); }
        if (k == w.n2 - 1) { e += g * (up[c] - tt) * (up[c] - tt); }
        return {e};
    });
    return amrex::get<0>(data.value(op)) / static_cast<Real>(N);
}

void FvCg::write_u (std::string const& file)
{
    const std::int64_t step = std::min<std::int64_t>(N, 16LL << 20);
    Gpu::PinnedVector<double> bh(step);
    std::ofstream f(file, std::ios::binary);
    for (std::int64_t a = 0; a < N; a += step) {
        const std::int64_t m = std::min(step, N - a);
        Gpu::copy(Gpu::deviceToHost, u.begin() + a, u.begin() + a + m, bh.begin());
        f.write(reinterpret_cast<const char*>(bh.data()), static_cast<std::streamsize>(m * 8));
    }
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
    cross_update(p.data(), 0, Real(0));           // the cross terms of p (kept for step())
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
            // 0.5 / k of the two cells: their particle's tensor diagonal where turned (5.18.0), else their label's
            const Real ha = w.R != nullptr ? w.half(d, b.c) : H[d * nl + la];
            const Real hb = w.R != nullptr ? w.half(d, t[d]) : H[d * nl + lb];
            if (target < nl) {
                if (la == target) { s += q * q * ha; }
                if (lb == target) { s += q * q * hb; }
            } else {
                const Real extra = Real(1) / K - ha - hb;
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
    const int dn = dir >= 0 ? dir : 2;
    std::ofstream fu(prefix + "_d" + std::to_string(dn) + "_u.f32", std::ios::binary);
    std::ofstream fq(prefix + "_d" + std::to_string(dn) + "_q.f32", std::ios::binary);
    const Real gx = dir == 0 ? 1 : 0, gy = dir == 1 ? 1 : 0, gz = dir == 2 ? 1 : 0;
    const Real tb = pl_tb, tt = pl_tt;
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
                Real qz = w.cond(2, b.c, b.zp) * (up[b.zp] - c + gz) + w.cond(2, b.zm, b.c) * (c - up[b.zm] + gz);
                if (w.plates != 0) {                  // the plates' half cells (solve_film_z's q_bottom, q_top)
                    const Real g = Real(1) / w.half(2, b.c);
                    if (k == 0) { qz += g * (c - tb); }
                    if (k == w.n2 - 1) { qz += g * (tt - c); }
                }
                Real F[6] = {0, 0, 0, 0, 0, 0};
                if (w.xs != nullptr) { w.cross_F(b, w.n0 * w.n1 * w.n2, F); }     // the turned particles' cross terms
                bq[3 * o] = static_cast<float>((Real(-0.5) * qx - F[0] - F[1]) * scale);
                bq[3 * o + 1] = static_cast<float>((Real(-0.5) * qy - F[2] - F[3]) * scale);
                bq[3 * o + 2] = static_cast<float>((Real(-0.5) * qz - F[4] - F[5]) * scale);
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

    // a film between walls (5.18.0): in-plane, or between plates (through the thickness)
    int film = 0;
    pm.query("film", film);
    Vector<Real> plates;
    if (film != 0 && pm.contains("plates")) { pm.getarr("plates", plates); }
    const bool pl = film != 0 && plates.size() == 2;
    std::string kvf, srcf, x0f, uof;
    pm.query("kvox", kvf);
    pm.query("heat", srcf);
    pm.query("x0", x0f);
    pm.query("u_out", uof);
    if (!pl) { kvf.clear(); srcf.clear(); x0f.clear(); }

    Labels labels;
    labels.load(lf, cf, n);
    FvCg S;
    S.zmode = film == 0 ? 0 : (pl ? 2 : 1);
    S.v.film = film != 0 ? 1 : 0;
    S.v.plates = pl ? 1 : 0;
    S.scale = scale;
    if (pl) { S.pl_tb = plates[0]; S.pl_tt = plates[1]; }
    S.init(labels, n, T, nlab, m);
    S.set_links(la, lb, ldv, lgv);
    const double N = static_cast<double>(S.N);
    auto read_vec = [] (std::string const& file, std::size_t cnt) {
        std::vector<double> h(cnt);
        std::ifstream fh(file, std::ios::binary);
        fh.read(reinterpret_cast<char*>(h.data()), static_cast<std::streamsize>(cnt * 8));
        if (!fh) { amrex::Abort("mpsim_amr: " + file + " is short"); }
        return h;
    };

    // the turned particles (5.18.0): their cells, tensors over the scale, the labels' half cells and the resistances
    // of the faces beyond the half cells (the table T without them)
    std::string aidf, kpf;
    int ntu = 0;
    pm.query("aid", aidf);
    pm.query("kturned", kpf);
    pm.query("nturned", ntu);
    bool cross = false;
    std::vector<int> aidh;
    std::vector<double> Kph, R;
    if (ntu > 0) {
        aidh.resize(S.N);
        Kph.resize(6 * static_cast<std::size_t>(ntu));
        {
            std::ifstream fa(aidf, std::ios::binary);
            fa.read(reinterpret_cast<char*>(aidh.data()), static_cast<std::streamsize>(4 * S.N));
            if (!fa) { amrex::Abort("mpsim_amr: the file of the turned particles' cells is short"); }
            std::ifstream fk(kpf, std::ios::binary);
            fk.read(reinterpret_cast<char*>(Kph.data()), static_cast<std::streamsize>(48) * ntu);
            if (!fk) { amrex::Abort("mpsim_amr: the file of the turned particles' tensors is short"); }
        }
        for (int a : aidh) { if (a >= ntu) { amrex::Abort("mpsim_amr: a cell of a turned particle out of range"); } }
        for (int q = 0; q < ntu; ++q) {
            for (int c = 0; c < 6; ++c) { Kph[6 * q + c] /= scale; }
            if (!(Kph[6 * q] > 0 && Kph[6 * q + 1] > 0 && Kph[6 * q + 2] > 0)) {
                amrex::Abort("mpsim_amr: a turned particle's tensor has a diagonal value <= 0");
            }
            cross = cross || Kph[6 * q + 3] != 0 || Kph[6 * q + 4] != 0 || Kph[6 * q + 5] != 0;
        }
        R.resize(static_cast<std::size_t>(nlab) * nlab * m);
        for (int a = 0; a < nlab; ++a) {
            for (int b = 0; b < nlab; ++b) {
                double* t = &R[(a * nlab + b) * m];
                t[0] = a == b ? 0.0 : rp[a * nlab + b] * scale;
                for (int c = 0; c < ncls; ++c) { t[1 + c] = t[0] + rc[(a * nlab + b) * ncls + c] * scale; }
            }
        }
    }
    // the value of every voxel (a film between plates whose conductivity follows the temperature): over the scale
    std::vector<double> KVh;
    if (!kvf.empty()) {
        KVh = read_vec(kvf, 3 * static_cast<std::size_t>(S.N));
        for (double& x : KVh) {
            if (!(x > 0)) { amrex::Abort("mpsim_amr: a voxel's value <= 0"); }
            x /= scale;
        }
    }
    if ((ntu > 0 || !KVh.empty()) && R.empty()) {
        R.resize(static_cast<std::size_t>(nlab) * nlab * m);
        for (int a = 0; a < nlab; ++a) {
            for (int b = 0; b < nlab; ++b) {
                double* t = &R[(a * nlab + b) * m];
                t[0] = a == b ? 0.0 : rp[a * nlab + b] * scale;
                for (int c = 0; c < ncls; ++c) { t[1 + c] = t[0] + rc[(a * nlab + b) * ncls + c] * scale; }
            }
        }
    }
    const int nzf = S.zmode != 0 ? 2 * n[2] : n[2];
    const double fields_b = 32.0 * N + 8.0 * n[0] * static_cast<double>(n[1]) * (nzf / 2 + 1)
                          + (S.zmode != 0 ? 8.0 * N : 0.0) + (KVh.empty() ? 0.0 : 24.0 * N)
                          + (srcf.empty() ? 0.0 : 8.0 * N);
    const double need = 1.02 * (fields_b - 4.0 * N + static_cast<double>(S.work_bytes)) + 64e6 + 48.0 * nlk
                        + (ntu > 0 ? (cross ? 28.0 : 4.0) * N + 48.0 * ntu : 0.0);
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
    if (ntu > 0 || !KVh.empty()) {                    // on the device once the memory is known to suffice
        S.set_turned(aidh, Kph, half, R, cross, KVh.empty() ? nullptr : &KVh);
        std::vector<int>().swap(aidh);
        std::vector<double>().swap(KVh);
    } else if (pl) {
        S.set_half(half);                             // the plates' half cells 1 / (2 k_z)
    }
    S.alloc();
    Real kmin = 1, kmax = 1;
    S.range(kmin, kmax);
    S.k0 = static_cast<float>(std::sqrt(kmin * kmax));
    const double t_setup = amrex::second() - t_start;

    if (pl) {
        // ---- the film between plates (solve_film_z): one solve of the potential itself
        const double t0 = amrex::second();
        std::vector<double> srch, x0h;
        if (!srcf.empty()) { srch = read_vec(srcf, static_cast<std::size_t>(S.N)); }
        if (!x0f.empty()) { x0h = read_vec(x0f, static_cast<std::size_t>(S.N)); }
        const Real tb = plates[0], tt = plates[1];
        Real bn = std::sqrt(S.load_plates(tb, tt, srch.empty() ? nullptr : &srch, x0h.empty() ? nullptr : &x0h));
        std::vector<double>().swap(srch);
        std::vector<double>().swap(x0h);
        if (!(bn > 0)) { bn = 1; }
        Real res = std::sqrt(S.norm_r()) / bn;
        int its = 0;
        bool conv = res < tol;
        if (!conv) {
            S.precond();
            Real s[3];
            S.zr(s);
            Real rz = s[1];
            S.direction(0, 0);
            for (int it = 1; it <= maxiter; ++it) {
                its = it;
                S.apply_dots(s);
                s[1] += S.links_pap();
                const Real pap = s[1];
                if (!(pap > 0)) { break; }
                const Real alpha = rz / pap;
                S.links_step(alpha);
                res = std::sqrt(std::max(S.step(alpha, 0), Real(0))) / bn;
                amrex::Print() << "fv: dir 2 it " << it << " res " << res << std::endl;
                if (res < tol) { conv = true; break; }
                S.precond();
                S.zr(s);
                const Real rzn = s[1];
                S.direction(0, rzn / rz);
                rz = rzn;
            }
        }
        const double t_solve = amrex::second() - t0;
        S.free_work();
        Real ps[4];
        S.plate_sums(tb, tt, ps);
        Real flk[3] = {0, 0, 0}, elk = 0;
        S.links_flux(-1, flk, elk);                   // the links' x and y flux (over N) and energy
        std::vector<double> E(nlab + 1);
        for (int a = 0; a < nlab; ++a) { E[a] = S.energy(-1, a, half) + S.plate_energy(tb, tt, a); }
        E[nlab] = S.energy(-1, nlab, half) + elk;
        if (!uof.empty()) { S.write_u(uof); }
        if (!fields.empty()) { S.write(-1, fields, scale); }
        amrex::Print() << "mpsim_amr: fv film between plates  iterations " << its << "  residual " << res
                       << (conv ? "" : "  NOT CONVERGED") << "  " << t_solve << " s\n";
        f << "{\n  \"method\": \"FV between plates, conjugate gradients with the FFT (AMReX " << amrex::Version()
          << ")\",\n  \"device\": \"" << dev << "\", \"fits\": true, \"need_gb\": " << need / 1e9 << ", \"links\": "
          << S.nl << ", \"turned\": " << S.nturned << ", \"film\": 1, \"kvox\": " << (kvf.empty() ? 0 : 1)
          << ", \"plates\": [" << tb << ", " << tt << "], \"scale\": " << scale
          << ",\n  \"iterations\": " << its << ", \"residual\": " << res << ", \"converged\": "
          << (conv ? "true" : "false") << ", \"solve_seconds\": " << t_solve
          << ",\n  \"q_bottom_sum\": " << ps[0] << ", \"q_top_sum\": " << ps[1] << ", \"flux_sum\": [" << ps[2]
          << ", " << ps[3] << "], \"links_flux\": [" << flk[0] << ", " << flk[1] << "], \"energy\": [";
        for (std::size_t a = 0; a < E.size(); ++a) { f << (a ? ", " : "") << E[a]; }
        f << "],\n  \"seconds\": {\"setup\": " << t_setup << ", \"total\": " << amrex::second() - t_start << "}\n}\n";
        return;
    }

    f << "{\n  \"method\": \"FV, conjugate gradients with the FFT (AMReX " << amrex::Version() << ")\",\n  \"device\": \""
      << dev << "\", \"fits\": true, \"need_gb\": " << need / 1e9 << ", \"links\": " << S.nl
      << ", \"turned\": " << S.nturned << ", \"film\": " << film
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
        S.cross_update(S.u.data(), dir, Real(1));     // the turned particles' cross terms of the field
        S.cross_flux(dir, col);
        Real elk = 0;
        S.links_flux(dir, col, elk);
        std::vector<double> E(nlab + 1);
        double etot = 0;
        for (int a = 0; a <= nlab; ++a) {
            E[a] = S.energy(dir, a, half) + S.cross_energy(dir, a);
            etot += E[a];
        }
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
