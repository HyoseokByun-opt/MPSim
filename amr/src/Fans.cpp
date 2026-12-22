// FANS in the worker (see Fans.H). Inputs (AMReX ParmParse, prefix "fans."):
//   labels, n             uint8 voxel labels (NumPy C order, axis 0 = x) and their shape
//   nmat                  materials (labels 0 .. nmat-1)
//   kmat                  float64 nmat x 24 x 24 element stiffness (fans.element), rows 3 n + d, local node
//                         n = a + 2 b + 4 c at the voxel corner (a, b, c)
//   bbar                  float64 6 x 24, the voxel-averaged strain-displacement matrix
//   cmat, alpha           float64 nmat x 6 x 6 (Voigt, engineering shear) and nmat thermal expansion coefficients
//   symbol                float64 24 + 6, the reference medium's symbol (fanscg.symbol: the polynomials D and O)
//   eig                   optional float64 per voxel: an isotropic eigenstrain
//   nload, load_<l>       the loads: 6 macroscopic strains and a temperature change each
//   x0_<l>                optional float64 3 x n: a first guess of load l's displacement fluctuation
//   tol, maxiter          relative residual and iteration limit of the conjugate gradients
//   single                1: the residual, the search direction and the preconditioner in single precision (x always in
//                         double), 0: everything in double
//   mem_gb                device memory the solve may use (0: 0.95 of what is free)
//   keep_disp, keep_stress, keep_strain, out
//                         fields written as <out>_<l>_disp.f64 (3 x n), _stress and _strain (6 x n, .f32 or, with
//                         single = 0, .f64)
//   result                the JSON result: mean stress, iterations, residual and time of every load;
//                         {"fits": false, "need_gb", "free_gb"} when the memory is too small
//   nfilm, film, film_start, film_d, film_bbar
//                         (5.18.0) the elements with a resin film between touching particles (elfilm.py): nfilm of
//                         them; the file film holds their flat voxel indices (int64), then per element the difference
//                         of its stiffness from its label's, dC (6 x 6), then that of its thermal stress per kelvin, db
//                         (6), in float32 when single = 1 else float64. They come sorted by colour class - per axis
//                         even, odd, and for an odd edge the last on its own: elements of one class share no node - and
//                         by voxel within a class; film_start the classes' offsets (27 + 1). film_d: float64 dN/dx,y,z
//                         of the 8 nodes at the 8 Gauss points (8 x 3 x 8) and at the centre (3 x 8); film_bbar 1 for
//                         B-bar elements (the creeping flow). The result then says "films": nfilm.
//
// Memory per voxel in single precision (5.17.0): labels 1, x 24, r and p 24, the three spectra 12, one component in real
// space 4 and cuFFT's work space, about 4: 70 bytes (300 before). The preconditioned residual z and then K p live in the
// memory of the spectra. A film element adds 8 + 42 x 4 = 176 bytes (8 + 42 x 8 in double).
//
// The film elements (5.18.0) are those of MPSim's CPU solver (elfilm.FilmOps): K u = K(labels) u plus, per film element,
// the element matrix of dC at the 2 x 2 x 2 Gauss points (B-bar as the labels' elements when asked); the loads add
// - Bc^T (dC (E - eig [1 1 1 0 0 0]) - db dT) and the stresses dC (Bc u + E - eig [1 1 1 0 0 0]) - db dT. One thread per
// element, a kernel per colour class: no two threads add to one node, and the sums come out the same in every run.
#include <cstdint>
#include "Fans.H"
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

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <string>
#include <type_traits>
#include <vector>

namespace mpamr {

using namespace amrex;

#ifndef AMREX_USE_FFT

void run_fans () { amrex::Abort("mpsim_amr: this build has no FFT; FANS needs AMReX_FFT (MPSIM_AMR_FFT=ON)"); }

#else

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

// The grid in NumPy's C order: voxel (or node) (i, j, k) at (i * n1 + j) * n2 + k. The kernels run over the box
// (k, j, i), whose first index is the fastest in AMReX. Node (i, j, k) is the lower corner of voxel (i, j, k).
struct FansGrid {
    const std::uint8_t* lab = nullptr;
    const double* eig = nullptr;              // an isotropic eigenstrain per voxel, or nullptr
    std::int64_t n0 = 1, n1 = 1, n2 = 1, N = 1;

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    std::int64_t at (std::int64_t i, std::int64_t j, std::int64_t k) const noexcept { return (i * n1 + j) * n2 + k; }

    // the offsets of the slabs, lines and cells before, at and after (i, j, k), periodic
    struct Nb { std::int64_t x[3], y[3], z[3]; };
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    Nb nb (int k, int j, int i) const noexcept
    {
        const std::int64_t s = n1 * n2;
        return {{(i > 0 ? i - 1 : n0 - 1) * s, i * s, (i + 1 < n0 ? i + 1 : 0) * s},
                {(j > 0 ? j - 1 : n1 - 1) * n2, j * n2, (j + 1 < n1 ? j + 1 : 0) * n2},
                {k > 0 ? k - 1 : n2 - 1, static_cast<std::int64_t>(k), k + 1 < n2 ? k + 1 : 0}};
    }

    // the voxel strain Bbar u (B: 6 x 24) + E
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    void strain (const double* u, const double* B, GpuArray<double, 6> const& E, int k, int j, int i, double e[6])
        const noexcept
    {
        const Nb b = nb(k, j, i);
        for (int r = 0; r < 6; ++r) { e[r] = E[r]; }
        for (int nn = 0; nn < 8; ++nn) {
            const std::int64_t t = b.x[1 + (nn & 1)] + b.y[1 + ((nn >> 1) & 1)] + b.z[1 + ((nn >> 2) & 1)];
            const double u0 = u[t], u1 = u[N + t], u2 = u[2 * N + t];
            for (int r = 0; r < 6; ++r) {
                const double* w = B + r * 24 + 3 * nn;
                e[r] += w[0] * u0 + w[1] * u1 + w[2] * u2;
            }
        }
    }

    // the stress C_m (e - (alpha_m dT + eig) [1 1 1 0 0 0])
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    void stress (const double* C, const double* al, double dT, std::int64_t c, double const e[6], double s[6])
        const noexcept
    {
        const int m = lab[c];
        const double th = al[m] * dT + (eig != nullptr ? eig[c] : 0.0);
        for (int r = 0; r < 6; ++r) {
            const double* w = C + m * 36 + r * 6;
            s[r] = w[0] * (e[0] - th) + w[1] * (e[1] - th) + w[2] * (e[2] - th) + w[3] * e[3] + w[4] * e[4] + w[5] * e[5];
        }
    }
};

// The solver; T the precision of r, p and the preconditioner. The functions holding device lambdas are public members
// (nvcc requires it).
template <typename T>
class FansSolver {
public:
    using Cx = GpuComplex<T>;
    using PlanT = FFT::Plan<T>;

    void init (Labels const& labels, int const nn[3], int nmat_, std::vector<double> const& Kh,
               std::vector<double> const& Bh, std::vector<double> const& Ch, std::vector<double> const& Sh,
               std::vector<double> const& alpha);
    [[nodiscard]] double bytes (bool has_eig, bool fields) const;
    void alloc (std::vector<double> const* eigh);
    double rhs (double const E[6], double dT);    // r = the nodal forces of the load, x = p = 0; returns |r|^2
    template <typename U> double apply (const U* u, const U* K);     // q = K u in the memory of the spectra; u . q
    double less_q ();                             // r -= q (a first guess's residual); returns |r|^2
    void precond ();                              // z = K0^-1 r in the memory of the spectra
    double rz ();
    void direction (double beta);                 // p = z + beta p
    double step (double a);                       // x += a p, r -= a q; returns |r|^2
    void mean_stress (double const E[6], double dT, double sbar[6]);
    void write_state (double const E[6], double dT, std::string const& sig, std::string const& eps);
    void write_disp (std::string const& file);

    // the film elements (5.18.0)
    void load_films (std::string const& file, std::int64_t nf, std::vector<std::int64_t> const& start,
                     std::string const& dfile, int bbar);
    template <typename U> double apply_films (const U* u);      // q += K_film u; returns u . K_film u
    void rhs_films (double const E[6], double dT);              // r -= Bc^T sigma_film
    double norm_r ();
    void films_sum (double const E[6], double dT, double s[6]);  // the sum of the film elements' added stresses
    void films_field (double const E[6], double dT, T* o, std::int64_t v0, std::int64_t v1);

    T* real_of (int c) { return reinterpret_cast<T*>(S[c].data()); }     // q or z of component c

    FansGrid g;
    Box box;                                      // (n2, n1, n0): the fastest index first
    int n[3] = {1, 1, 1};
    int nmat = 1;
    std::int64_t nspec = 1, slab = 1;
    std::size_t work_bytes = 0;
    std::vector<double> Bh_, Ch_, alpha_;
    Gpu::DeviceVector<double> Kd, Bd, Cd, Ad, Fd, Gd, Sd, eigd;
    Gpu::DeviceVector<T> Kt;
    Gpu::DeviceVector<double> x, cs[3];
    Gpu::DeviceVector<T> r, p, w;
    Gpu::DeviceVector<Cx> S[3];
    PlanT fwd[3], bwd[3];

    std::int64_t nfilm = 0;
    std::vector<std::int64_t> fstart, fidx_h;                   // class offsets; the voxels, on the host as well
    Gpu::DeviceVector<std::int64_t> fidx;
    Gpu::DeviceVector<T> fdC, fdb;                              // 36 and 6 per element
    Gpu::DeviceVector<double> fD;                               // 8 x 3 x 8 at the Gauss points, 3 x 8 at the centre
    int fbbar = 0;
};

// the 8 nodes of voxel v (flat index): node a + 2 b + 4 c at the corner (a, b, c), periodic
struct FilmNodes {
    std::int64_t t[8];
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    FilmNodes (FansGrid const& g, std::int64_t v) noexcept
    {
        const std::int64_t i = v / (g.n1 * g.n2), j = (v / g.n2) % g.n1, k = v % g.n2;
        const std::int64_t x[2] = {i * g.n1 * g.n2, (i + 1 < g.n0 ? i + 1 : 0) * g.n1 * g.n2};
        const std::int64_t y[2] = {j * g.n2, (j + 1 < g.n1 ? j + 1 : 0) * g.n2};
        const std::int64_t z[2] = {k, k + 1 < g.n2 ? k + 1 : 0};
        for (int nd = 0; nd < 8; ++nd) { t[nd] = x[nd & 1] + y[(nd >> 1) & 1] + z[(nd >> 2) & 1]; }
    }
};

template <typename T>
void FansSolver<T>::init (Labels const& labels, int const nn[3], int nmat_, std::vector<double> const& Kh,
                          std::vector<double> const& Bh, std::vector<double> const& Ch, std::vector<double> const& Sh,
                          std::vector<double> const& alpha)
{
    for (int d = 0; d < 3; ++d) { n[d] = nn[d]; }
    nmat = nmat_;
    Bh_ = Bh;
    Ch_ = Ch;
    alpha_ = alpha;
    g.n0 = n[0]; g.n1 = n[1]; g.n2 = n[2];
    g.N = g.n0 * g.n1 * g.n2;
    g.lab = labels.view().lab;
    nspec = g.n0 * g.n1 * (n[2] / 2 + 1);
    box = Box(IntVect(0), IntVect(n[2] - 1, n[1] - 1, n[0] - 1));
    const std::int64_t plane = g.n1 * g.n2;
    slab = std::min<std::int64_t>(g.n0, std::max<std::int64_t>(1, (4LL << 20) / plane));    // of the fields written
    auto to_dev = [] (auto const& h, auto& d) {
        d.resize(h.size());
        Gpu::copy(Gpu::hostToDevice, h.begin(), h.end(), d.begin());
    };
    to_dev(Kh, Kd);
    std::vector<T> Kf(Kh.size());
    for (std::size_t q = 0; q < Kh.size(); ++q) { Kf[q] = static_cast<T>(Kh[q]); }
    to_dev(Kf, Kt);
    to_dev(Bh, Bd);
    to_dev(Ch, Cd);
    to_dev(Sh, Sd);
    to_dev(alpha, Ad);
    Fd.resize(static_cast<std::size_t>(nmat) * 24);
    Gd.resize(static_cast<std::size_t>(nmat) * 24);
    for (int d = 0; d < 3; ++d) {
        const int len = n[d], cnt = d == 2 ? len / 2 + 1 : len;
        std::vector<double> h(2 * cnt);
        for (int a = 0; a < cnt; ++a) {
            const double t = 2.0 * Math::pi<double>() * a / len;
            h[2 * a] = std::cos(t);
            h[2 * a + 1] = (2 * a == len) ? 0.0 : std::sin(t);
        }
        to_dev(h, cs[d]);
    }
#ifdef AMREX_USE_CUDA
    // the FFT's plans first: they say how much work memory they need, before any field is stored
    const IntVect len(n[2], n[1], n[0]);
    fwd[0].template init_r2c<FFT::Direction::forward>(len, nullptr, nullptr, false, 1);
    bwd[0].template init_r2c<FFT::Direction::backward>(len, nullptr, nullptr, false, 1);
    std::size_t wf = 0, wb = 0;
    AMREX_CUFFT_SAFE_CALL(cufftGetSize(fwd[0].plan, &wf));
    AMREX_CUFFT_SAFE_CALL(cufftGetSize(bwd[0].plan, &wb));
    work_bytes = std::max(wf, wb);
#endif
}

// of what is still to allocate (the labels are on the device)
template <typename T>
double FansSolver<T>::bytes (bool has_eig, bool fields) const
{
    const double N = static_cast<double>(g.N), t = sizeof(T);
    return N * (24.0 + 7.0 * t + (has_eig ? 8.0 : 0.0)) + 3.0 * static_cast<double>(nspec) * 2.0 * t
         + static_cast<double>(work_bytes) + (fields ? 6.0 * t * static_cast<double>(slab * g.n1 * g.n2) : 0.0)
         + static_cast<double>(nfilm) * (8.0 + 42.0 * t);
}

// the film elements from the file (in parts, through a host buffer)
template <typename T>
void FansSolver<T>::load_films (std::string const& file, std::int64_t nf, std::vector<std::int64_t> const& start,
                                std::string const& dfile, int bbar)
{
    nfilm = nf;
    fstart = start;
    fbbar = bbar;
    const auto Dh = read_f64(dfile, 8 * 3 * 8 + 3 * 8);
    fD.resize(Dh.size());
    Gpu::copy(Gpu::hostToDevice, Dh.begin(), Dh.end(), fD.begin());
    std::ifstream f(file, std::ios::binary);
    if (!f) { amrex::Abort("mpsim_amr: cannot open " + file); }
    fidx_h.resize(nf);
    f.read(reinterpret_cast<char*>(fidx_h.data()), static_cast<std::streamsize>(nf * 8));
    fidx.resize(nf);
    Gpu::copy(Gpu::hostToDevice, fidx_h.begin(), fidx_h.end(), fidx.begin());
    for (std::int64_t q = 0; q < nf; ++q) {
        if (fidx_h[q] < 0 || fidx_h[q] >= g.N) { amrex::Abort("mpsim_amr: a film element lies outside the grid"); }
    }
    const std::int64_t part = std::int64_t(1) << 22;
    Gpu::PinnedVector<T> buf(static_cast<std::size_t>(36 * std::min(nf, part)) + 1);
    fdC.resize(36 * nf);
    fdb.resize(6 * nf);
    for (int what = 0; what < 2; ++what) {
        const int w = what == 0 ? 36 : 6;
        auto& dst = what == 0 ? fdC : fdb;
        for (std::int64_t a = 0; a < nf; a += part) {
            const std::int64_t m = std::min(part, nf - a);
            f.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(m * w * sizeof(T)));
            if (f.gcount() != static_cast<std::streamsize>(m * w * sizeof(T))) {
                amrex::Abort("mpsim_amr: " + file + " is short");
            }
            Gpu::copy(Gpu::hostToDevice, buf.begin(), buf.begin() + m * w, dst.begin() + a * w);
        }
    }
    Gpu::streamSynchronize();
}

// q += K_film u, a kernel per colour class; the displacements enter as differences from the element's first node (the
// element matrix takes a translation to zero), as in apply()
template <typename T>
template <typename U>
double FansSolver<T>::apply_films (const U* u)
{
    if (nfilm == 0) { return 0.0; }
    const FansGrid v = g;
    T* q0 = real_of(0);
    T* q1 = real_of(1);
    T* q2 = real_of(2);
    const std::int64_t* ix = fidx.data();
    const T* dCp = fdC.data();
    const double* D = fD.data();
    const double* Dc = fD.data() + 192;
    const bool bb = fbbar != 0;
    ReduceOps<ReduceOpSum> op;
    ReduceData<double> data(op);
    for (std::size_t c = 0; c + 1 < fstart.size(); ++c) {
        const std::int64_t lo = fstart[c], cnt = fstart[c + 1] - fstart[c];
        if (cnt <= 0) { continue; }
        op.eval(cnt, data, [=] AMREX_GPU_DEVICE (std::int64_t s) noexcept -> GpuTuple<double>
        {
            const std::int64_t t = lo + s;
            const FilmNodes nd(v, ix[t]);
            U ue[3][8], f[3][8], dc[36];
            for (int a = 0; a < 3; ++a) {
                const U base = u[a * v.N + nd.t[0]];
                for (int n = 0; n < 8; ++n) {
                    ue[a][n] = u[a * v.N + nd.t[n]] - base;
                    f[a][n] = 0;
                }
            }
            for (int a = 0; a < 36; ++a) { dc[a] = static_cast<U>(dCp[36 * t + a]); }
            U tc = 0;
            if (bb) {
                for (int n = 0; n < 8; ++n) {
                    tc += U(Dc[n]) * ue[0][n] + U(Dc[8 + n]) * ue[1][n] + U(Dc[16 + n]) * ue[2][n];
                }
            }
            for (int gp = 0; gp < 8; ++gp) {
                const double* Dg = D + 24 * gp;
                U e[6] = {0, 0, 0, 0, 0, 0};
                for (int n = 0; n < 8; ++n) {
                    const U dx = U(Dg[n]), dy = U(Dg[8 + n]), dz = U(Dg[16 + n]);
                    e[0] += dx * ue[0][n];
                    e[1] += dy * ue[1][n];
                    e[2] += dz * ue[2][n];
                    e[3] += dz * ue[1][n] + dy * ue[2][n];
                    e[4] += dz * ue[0][n] + dx * ue[2][n];
                    e[5] += dy * ue[0][n] + dx * ue[1][n];
                }
                if (bb) {
                    const U dv = (tc - e[0] - e[1] - e[2]) / U(3);
                    e[0] += dv;
                    e[1] += dv;
                    e[2] += dv;
                }
                U sg[6];
                for (int r = 0; r < 6; ++r) {
                    U a = 0;
                    for (int q = 0; q < 6; ++q) { a += dc[6 * r + q] * e[q]; }
                    sg[r] = U(0.125) * a;
                }
                const U sv = (sg[0] + sg[1] + sg[2]) / U(3);
                for (int n = 0; n < 8; ++n) {
                    const U dx = U(Dg[n]), dy = U(Dg[8 + n]), dz = U(Dg[16 + n]);
                    f[0][n] += dx * sg[0] + dz * sg[4] + dy * sg[5];
                    f[1][n] += dy * sg[1] + dz * sg[3] + dx * sg[5];
                    f[2][n] += dz * sg[2] + dy * sg[3] + dx * sg[4];
                    if (bb) {
                        f[0][n] += sv * (U(Dc[n]) - dx);
                        f[1][n] += sv * (U(Dc[8 + n]) - dy);
                        f[2][n] += sv * (U(Dc[16 + n]) - dz);
                    }
                }
            }
            double dot = 0;
            for (int n = 0; n < 8; ++n) {
                const std::int64_t w = nd.t[n];
                q0[w] = static_cast<T>(static_cast<U>(q0[w]) + f[0][n]);
                q1[w] = static_cast<T>(static_cast<U>(q1[w]) + f[1][n]);
                q2[w] = static_cast<T>(static_cast<U>(q2[w]) + f[2][n]);
                dot += static_cast<double>(ue[0][n]) * f[0][n] + static_cast<double>(ue[1][n]) * f[1][n]
                     + static_cast<double>(ue[2][n]) * f[2][n];
            }
            return {dot};
        });
    }
    return amrex::get<0>(data.value(op));
}

// the film elements' stress at the uniform strain E, dT (and the eigenstrain): dC (E - eig [1 1 1 0 0 0]) - db dT
// (double); with u the fluctuation's strain Bc u is added (films_sum, films_field)
struct FilmStress {
    template <typename T>
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    static void at (std::int64_t t, std::int64_t vox, const T* dCp, const T* dbp, const double* eig,
                    GpuArray<double, 6> const& e0, double dT, double s[6]) noexcept
    {
        double e[6];
        const double th = eig != nullptr ? eig[vox] : 0.0;
        for (int r = 0; r < 6; ++r) { e[r] = e0[r] - (r < 3 ? th : 0.0); }
        for (int r = 0; r < 6; ++r) {
            double a = 0;
            for (int q = 0; q < 6; ++q) { a += static_cast<double>(dCp[36 * t + 6 * r + q]) * e[q]; }
            s[r] = a - static_cast<double>(dbp[6 * t + r]) * dT;
        }
    }
};

// r -= Bc^T sigma_e of every film element at E, dT (a kernel per colour class)
template <typename T>
void FansSolver<T>::rhs_films (double const E[6], double dT)
{
    if (nfilm == 0) { return; }
    const FansGrid v = g;
    T* rp = r.data();
    const std::int64_t* ix = fidx.data();
    const T* dCp = fdC.data();
    const T* dbp = fdb.data();
    const double* Dc = fD.data() + 192;
    GpuArray<double, 6> Ev{};
    for (int a = 0; a < 6; ++a) { Ev[a] = E[a]; }
    for (std::size_t c = 0; c + 1 < fstart.size(); ++c) {
        const std::int64_t lo = fstart[c], cnt = fstart[c + 1] - fstart[c];
        if (cnt <= 0) { continue; }
        ParallelFor(cnt, [=] AMREX_GPU_DEVICE (std::int64_t s) noexcept
        {
            const std::int64_t t = lo + s;
            const FilmNodes nd(v, ix[t]);
            double sg[6];
            FilmStress::at(t, ix[t], dCp, dbp, v.eig, Ev, dT, sg);
            for (int n = 0; n < 8; ++n) {
                const double dx = Dc[n], dy = Dc[8 + n], dz = Dc[16 + n];
                const std::int64_t w = nd.t[n];
                rp[w] = static_cast<T>(static_cast<double>(rp[w]) - (dx * sg[0] + dz * sg[4] + dy * sg[5]));
                rp[v.N + w] = static_cast<T>(static_cast<double>(rp[v.N + w]) - (dy * sg[1] + dz * sg[3] + dx * sg[5]));
                rp[2 * v.N + w] = static_cast<T>(static_cast<double>(rp[2 * v.N + w])
                                                 - (dz * sg[2] + dy * sg[3] + dx * sg[4]));
            }
        });
        Gpu::streamSynchronize();
    }
}

template <typename T>
double FansSolver<T>::norm_r ()
{
    const FansGrid v = g;
    const T* rp = r.data();
    ReduceOps<ReduceOpSum> op;
    ReduceData<double> data(op);
    op.eval(box, data, [=] AMREX_GPU_DEVICE (int k, int j, int i) noexcept -> GpuTuple<double>
    {
        const std::int64_t c = v.at(i, j, k);
        double s = 0;
        for (int d = 0; d < 3; ++d) {
            const double a = static_cast<double>(rp[d * v.N + c]);
            s += a * a;
        }
        return {s};
    });
    return amrex::get<0>(data.value(op));
}

// the sum over the film elements of the stresses they add for the fluctuation x
template <typename T>
void FansSolver<T>::films_sum (double const E[6], double dT, double sum[6])
{
    for (int a = 0; a < 6; ++a) { sum[a] = 0; }
    if (nfilm == 0) { return; }
    const FansGrid v = g;
    const double* up = x.data();
    const double* B = Bd.data();
    const std::int64_t* ix = fidx.data();
    const T* dCp = fdC.data();
    const T* dbp = fdb.data();
    GpuArray<double, 6> Ev{};
    for (int a = 0; a < 6; ++a) { Ev[a] = E[a]; }
    ReduceOps<ReduceOpSum, ReduceOpSum, ReduceOpSum, ReduceOpSum, ReduceOpSum, ReduceOpSum> op;
    ReduceData<double, double, double, double, double, double> data(op);
    op.eval(nfilm, data, [=] AMREX_GPU_DEVICE (std::int64_t t) noexcept
            -> GpuTuple<double, double, double, double, double, double>
    {
        const std::int64_t vox = ix[t];
        const int i = static_cast<int>(vox / (v.n1 * v.n2)), j = static_cast<int>((vox / v.n2) % v.n1),
                  k = static_cast<int>(vox % v.n2);
        double e[6], s[6];
        v.strain(up, B, Ev, k, j, i, e);
        GpuArray<double, 6> ea{};
        for (int a = 0; a < 6; ++a) { ea[a] = e[a]; }
        FilmStress::at(t, vox, dCp, dbp, v.eig, ea, dT, s);
        return {s[0], s[1], s[2], s[3], s[4], s[5]};
    });
    const auto h = data.value(op);
    sum[0] = amrex::get<0>(h);
    sum[1] = amrex::get<1>(h);
    sum[2] = amrex::get<2>(h);
    sum[3] = amrex::get<3>(h);
    sum[4] = amrex::get<4>(h);
    sum[5] = amrex::get<5>(h);
}

// the film elements' added stresses onto the stress field o of the voxels v0 .. v1 - 1 (component a at a * cells + the
// voxel less v0); each element writes its own voxel. The elements of a class are sorted by voxel: the host finds the
// part of each class in the range.
template <typename T>
void FansSolver<T>::films_field (double const E[6], double dT, T* o, std::int64_t v0, std::int64_t v1)
{
    if (nfilm == 0) { return; }
    const FansGrid v = g;
    const double* up = x.data();
    const double* B = Bd.data();
    const std::int64_t* ix = fidx.data();
    const T* dCp = fdC.data();
    const T* dbp = fdb.data();
    const std::int64_t cells = v1 - v0;
    GpuArray<double, 6> Ev{};
    for (int a = 0; a < 6; ++a) { Ev[a] = E[a]; }
    for (std::size_t c = 0; c + 1 < fstart.size(); ++c) {
        auto b0 = fidx_h.begin() + fstart[c], b1 = fidx_h.begin() + fstart[c + 1];
        const std::int64_t lo = std::lower_bound(b0, b1, v0) - fidx_h.begin();
        const std::int64_t hi = std::lower_bound(b0, b1, v1) - fidx_h.begin();
        if (hi <= lo) { continue; }
        ParallelFor(hi - lo, [=] AMREX_GPU_DEVICE (std::int64_t s) noexcept
        {
            const std::int64_t t = lo + s, vox = ix[t];
            const int i = static_cast<int>(vox / (v.n1 * v.n2)), j = static_cast<int>((vox / v.n2) % v.n1),
                      k = static_cast<int>(vox % v.n2);
            double e[6], sg[6];
            v.strain(up, B, Ev, k, j, i, e);
            GpuArray<double, 6> ea{};
            for (int a = 0; a < 6; ++a) { ea[a] = e[a]; }
            FilmStress::at(t, vox, dCp, dbp, v.eig, ea, dT, sg);
            for (int a = 0; a < 6; ++a) {
                const std::int64_t w = a * cells + (vox - v0);
                o[w] = static_cast<T>(static_cast<double>(o[w]) + sg[a]);
            }
        });
        Gpu::streamSynchronize();
    }
}

template <typename T>
void FansSolver<T>::alloc (std::vector<double> const* eigh)
{
    if (eigh != nullptr) {
        eigd.resize(eigh->size());
        Gpu::copy(Gpu::hostToDevice, eigh->begin(), eigh->end(), eigd.begin());
        g.eig = eigd.data();
    }
    x.resize(3 * g.N);
    r.resize(3 * g.N);
    p.resize(3 * g.N);
    w.resize(g.N);
    for (auto& s : S) { s.resize(nspec); }
#ifndef AMREX_USE_CUDA
    const IntVect len(n[2], n[1], n[0]);
    for (int c = 0; c < 3; ++c) {
        fwd[c].template init_r2c<FFT::Direction::forward>(len, w.data(), S[c].data(), false, 1);
        bwd[c].template init_r2c<FFT::Direction::backward>(len, w.data(), S[c].data(), false, 1);
    }
#endif
}

// f = - sum_e Bbar^T C_e (E - (alpha_e dT + eig_e) [1 1 1 0 0 0]): every node gathers the 8 voxels around it
template <typename T>
double FansSolver<T>::rhs (double const E[6], double dT)
{
    std::vector<double> F(static_cast<std::size_t>(nmat) * 24), G(static_cast<std::size_t>(nmat) * 24);
    for (int m = 0; m < nmat; ++m) {
        double e[6], s[6], h[6];
        for (int a = 0; a < 6; ++a) { e[a] = E[a] - (a < 3 ? alpha_[m] * dT : 0.0); }
        for (int a = 0; a < 6; ++a) {
            s[a] = 0;
            h[a] = 0;
            for (int c = 0; c < 6; ++c) {
                s[a] += Ch_[m * 36 + a * 6 + c] * e[c];
                h[a] += Ch_[m * 36 + a * 6 + c] * (c < 3 ? 1.0 : 0.0);
            }
        }
        for (int q = 0; q < 24; ++q) {
            double fs = 0, gs = 0;
            for (int a = 0; a < 6; ++a) {
                fs += Bh_[a * 24 + q] * s[a];
                gs += Bh_[a * 24 + q] * h[a];
            }
            F[m * 24 + q] = -fs;
            G[m * 24 + q] = gs;
        }
    }
    Gpu::copy(Gpu::hostToDevice, F.begin(), F.end(), Fd.begin());
    Gpu::copy(Gpu::hostToDevice, G.begin(), G.end(), Gd.begin());
    const FansGrid v = g;
    const double* Fp = Fd.data();
    const double* Gp = Gd.data();
    double* xp = x.data();
    T* rp = r.data();
    T* pp = p.data();
    ReduceOps<ReduceOpSum> op;
    ReduceData<double> data(op);
    op.eval(box, data, [=] AMREX_GPU_DEVICE (int k, int j, int i) noexcept -> GpuTuple<double>
    {
        const auto b = v.nb(k, j, i);
        double f[3] = {0, 0, 0};
        for (int o = 0; o < 8; ++o) {
            const std::int64_t e = b.x[1 - (o & 1)] + b.y[1 - ((o >> 1) & 1)] + b.z[1 - ((o >> 2) & 1)];
            const int m = v.lab[e];
            for (int d = 0; d < 3; ++d) {
                f[d] += Fp[m * 24 + 3 * o + d];
                if (v.eig != nullptr) { f[d] += Gp[m * 24 + 3 * o + d] * v.eig[e]; }
            }
        }
        const std::int64_t c = b.x[1] + b.y[1] + b.z[1];
        double s = 0;
        for (int d = 0; d < 3; ++d) {
            rp[d * v.N + c] = static_cast<T>(f[d]);
            xp[d * v.N + c] = 0;
            pp[d * v.N + c] = 0;
            s += f[d] * f[d];
        }
        return {s};
    });
    return amrex::get<0>(data.value(op));
}

// Every node gathers the forces of the 8 voxels around it (no two threads add to one node). The displacements enter as
// differences from the node's own - the element matrices take a translation to zero - so that single precision keeps its
// seven digits of the differences, not of the displacements.
template <typename T>
template <typename U>
double FansSolver<T>::apply (const U* u, const U* K)
{
    const FansGrid v = g;
    T* q0 = real_of(0);
    T* q1 = real_of(1);
    T* q2 = real_of(2);
    ReduceOps<ReduceOpSum> op;
    ReduceData<double> data(op);
    op.eval(box, data, [=] AMREX_GPU_DEVICE (int k, int j, int i) noexcept -> GpuTuple<double>
    {
        const auto b = v.nb(k, j, i);
        const std::int64_t c = b.x[1] + b.y[1] + b.z[1];
        const U c0 = u[c], c1 = u[v.N + c], c2 = u[2 * v.N + c];
        U f0 = 0, f1 = 0, f2 = 0;
        for (int o = 0; o < 8; ++o) {
            const int ox = 1 - (o & 1), oy = 1 - ((o >> 1) & 1), oz = 1 - ((o >> 2) & 1);
            const U* Km = K + static_cast<std::ptrdiff_t>(v.lab[b.x[ox] + b.y[oy] + b.z[oz]]) * 576 + 3 * o * 24;
            for (int nn = 0; nn < 8; ++nn) {
                if (nn == o) { continue; }        // the node itself
                const std::int64_t t = b.x[ox + (nn & 1)] + b.y[oy + ((nn >> 1) & 1)] + b.z[oz + ((nn >> 2) & 1)];
                const U u0 = u[t] - c0, u1 = u[v.N + t] - c1, u2 = u[2 * v.N + t] - c2;
                const U* m = Km + 3 * nn;
                f0 += m[0] * u0 + m[1] * u1 + m[2] * u2;
                f1 += m[24] * u0 + m[25] * u1 + m[26] * u2;
                f2 += m[48] * u0 + m[49] * u1 + m[50] * u2;
            }
        }
        q0[c] = static_cast<T>(f0);
        q1[c] = static_cast<T>(f1);
        q2[c] = static_cast<T>(f2);
        return {static_cast<double>(f0) * static_cast<double>(c0) + static_cast<double>(f1) * static_cast<double>(c1)
                + static_cast<double>(f2) * static_cast<double>(c2)};
    });
    return amrex::get<0>(data.value(op));
}

template <typename T>
double FansSolver<T>::less_q ()
{
    const FansGrid v = g;
    const T* q0 = real_of(0);
    const T* q1 = real_of(1);
    const T* q2 = real_of(2);
    T* rp = r.data();
    ReduceOps<ReduceOpSum> op;
    ReduceData<double> data(op);
    op.eval(box, data, [=] AMREX_GPU_DEVICE (int k, int j, int i) noexcept -> GpuTuple<double>
    {
        const std::int64_t c = v.at(i, j, k);
        const double a = static_cast<double>(rp[c]) - static_cast<double>(q0[c]);
        const double b = static_cast<double>(rp[v.N + c]) - static_cast<double>(q1[c]);
        const double d = static_cast<double>(rp[2 * v.N + c]) - static_cast<double>(q2[c]);
        rp[c] = static_cast<T>(a);
        rp[v.N + c] = static_cast<T>(b);
        rp[2 * v.N + c] = static_cast<T>(d);
        return {a * a + b * b + d * d};
    });
    return amrex::get<0>(data.value(op));
}

// the reference medium's operator is one real symmetric 3 x 3 block per frequency (zero for the mean)
template <typename T>
void FansSolver<T>::precond ()
{
    const FansGrid v = g;
    T* wp = w.data();
    for (int c = 0; c < 3; ++c) {
        const T* rp = r.data() + c * g.N;
        ParallelFor(box, [=] AMREX_GPU_DEVICE (int k, int j, int i) noexcept
        {
            const std::int64_t t = v.at(i, j, k);
            wp[t] = rp[t];
        });
        Gpu::streamSynchronize();
#ifdef AMREX_USE_CUDA
        fwd[0].set_ptrs(w.data(), S[c].data());
        fwd[0].template compute_r2c<FFT::Direction::forward>();
#else
        fwd[c].template compute_r2c<FFT::Direction::forward>();
#endif
    }
    Cx* a0 = S[0].data();
    Cx* a1 = S[1].data();
    Cx* a2 = S[2].data();
    const double* D = Sd.data();
    const double* O = Sd.data() + 24;
    const double* tx = cs[0].data();
    const double* ty = cs[1].data();
    const double* tz = cs[2].data();
    const std::int64_t m1 = n[1], m2 = n[2] / 2 + 1;
    const double f = 1.0 / static_cast<double>(g.N);
    const Box spec(IntVect(0), IntVect(n[2] / 2, n[1] - 1, n[0] - 1));
    ParallelFor(spec, [=] AMREX_GPU_DEVICE (int k, int j, int i) noexcept
    {
        const std::int64_t t = (i * m1 + j) * m2 + k;
        if (t == 0) {
            a0[t] = Cx(T(0), T(0));
            a1[t] = Cx(T(0), T(0));
            a2[t] = Cx(T(0), T(0));
            return;
        }
        const double cx = tx[2 * i], sx = tx[2 * i + 1], cy = ty[2 * j], sy = ty[2 * j + 1], cz = tz[2 * k],
                     sz = tz[2 * k + 1];
        double dg[3];
        for (int a = 0; a < 3; ++a) {
            const double* q = D + 8 * a;                  // q[4 p + 2 q + s]: cos(x)^p cos(y)^q cos(z)^s
            dg[a] = q[0] + cz * q[1] + cy * (q[2] + cz * q[3]) + cx * (q[4] + cz * q[5] + cy * (q[6] + cz * q[7]));
        }
        const double xy = sx * sy * (O[4] + O[5] * cz), xz = sx * sz * (O[2] + O[3] * cy),
                     yz = sy * sz * (O[0] + O[1] * cx);
        const double m00 = dg[1] * dg[2] - yz * yz, m01 = xz * yz - xy * dg[2], m02 = xy * yz - xz * dg[1],
                     m11 = dg[0] * dg[2] - xz * xz, m12 = xy * xz - dg[0] * yz, m22 = dg[0] * dg[1] - xy * xy;
        const double h = f / (dg[0] * m00 + xy * m01 + xz * m02);
        const double r0 = a0[t].real(), r1 = a1[t].real(), r2 = a2[t].real();
        const double i0 = a0[t].imag(), i1 = a1[t].imag(), i2 = a2[t].imag();
        a0[t] = Cx(T(h * (m00 * r0 + m01 * r1 + m02 * r2)), T(h * (m00 * i0 + m01 * i1 + m02 * i2)));
        a1[t] = Cx(T(h * (m01 * r0 + m11 * r1 + m12 * r2)), T(h * (m01 * i0 + m11 * i1 + m12 * i2)));
        a2[t] = Cx(T(h * (m02 * r0 + m12 * r1 + m22 * r2)), T(h * (m02 * i0 + m12 * i1 + m22 * i2)));
    });
    Gpu::streamSynchronize();
    for (int c = 0; c < 3; ++c) {
#ifdef AMREX_USE_CUDA
        bwd[0].set_ptrs(w.data(), S[c].data());
        bwd[0].template compute_r2c<FFT::Direction::backward>();
#else
        bwd[c].template compute_r2c<FFT::Direction::backward>();
#endif
        T* zp = real_of(c);
        ParallelFor(box, [=] AMREX_GPU_DEVICE (int k, int j, int i) noexcept
        {
            const std::int64_t t = v.at(i, j, k);
            zp[t] = wp[t];
        });
        Gpu::streamSynchronize();
    }
}

template <typename T>
double FansSolver<T>::rz ()
{
    const FansGrid v = g;
    const T* z0 = real_of(0);
    const T* z1 = real_of(1);
    const T* z2 = real_of(2);
    const T* rp = r.data();
    ReduceOps<ReduceOpSum> op;
    ReduceData<double> data(op);
    op.eval(box, data, [=] AMREX_GPU_DEVICE (int k, int j, int i) noexcept -> GpuTuple<double>
    {
        const std::int64_t c = v.at(i, j, k);
        return {static_cast<double>(rp[c]) * static_cast<double>(z0[c])
                + static_cast<double>(rp[v.N + c]) * static_cast<double>(z1[c])
                + static_cast<double>(rp[2 * v.N + c]) * static_cast<double>(z2[c])};
    });
    return amrex::get<0>(data.value(op));
}

template <typename T>
void FansSolver<T>::direction (double beta)
{
    const FansGrid v = g;
    const T* z0 = real_of(0);
    const T* z1 = real_of(1);
    const T* z2 = real_of(2);
    T* pp = p.data();
    ParallelFor(box, [=] AMREX_GPU_DEVICE (int k, int j, int i) noexcept
    {
        const std::int64_t c = v.at(i, j, k);
        pp[c] = static_cast<T>(static_cast<double>(z0[c]) + beta * static_cast<double>(pp[c]));
        pp[v.N + c] = static_cast<T>(static_cast<double>(z1[c]) + beta * static_cast<double>(pp[v.N + c]));
        pp[2 * v.N + c] = static_cast<T>(static_cast<double>(z2[c]) + beta * static_cast<double>(pp[2 * v.N + c]));
    });
    Gpu::streamSynchronize();
}

template <typename T>
double FansSolver<T>::step (double a)
{
    const FansGrid v = g;
    const T* q0 = real_of(0);
    const T* q1 = real_of(1);
    const T* q2 = real_of(2);
    const T* pp = p.data();
    T* rp = r.data();
    double* xp = x.data();
    ReduceOps<ReduceOpSum> op;
    ReduceData<double> data(op);
    op.eval(box, data, [=] AMREX_GPU_DEVICE (int k, int j, int i) noexcept -> GpuTuple<double>
    {
        const std::int64_t c = v.at(i, j, k);
        const T* qs[3] = {q0, q1, q2};
        double s = 0;
        for (int d = 0; d < 3; ++d) {
            const std::int64_t t = d * v.N + c;
            xp[t] += a * static_cast<double>(pp[t]);
            const double y = static_cast<double>(rp[t]) - a * static_cast<double>(qs[d][c]);
            rp[t] = static_cast<T>(y);
            s += y * y;
        }
        return {s};
    });
    return amrex::get<0>(data.value(op));
}

template <typename T>
void FansSolver<T>::mean_stress (double const E[6], double dT, double sbar[6])
{
    const FansGrid v = g;
    const double* up = x.data();
    const double* B = Bd.data();
    const double* C = Cd.data();
    const double* al = Ad.data();
    GpuArray<double, 6> Ev{};
    for (int a = 0; a < 6; ++a) { Ev[a] = E[a]; }
    ReduceOps<ReduceOpSum, ReduceOpSum, ReduceOpSum, ReduceOpSum, ReduceOpSum, ReduceOpSum> op;
    ReduceData<double, double, double, double, double, double> data(op);
    op.eval(box, data, [=] AMREX_GPU_DEVICE (int k, int j, int i) noexcept
            -> GpuTuple<double, double, double, double, double, double>
    {
        double e[6], s[6];
        v.strain(up, B, Ev, k, j, i, e);
        v.stress(C, al, dT, v.at(i, j, k), e, s);
        return {s[0], s[1], s[2], s[3], s[4], s[5]};
    });
    const auto h = data.value(op);
    const double N = static_cast<double>(g.N);
    double fs[6];
    films_sum(E, dT, fs);
    sbar[0] = (amrex::get<0>(h) + fs[0]) / N;
    sbar[1] = (amrex::get<1>(h) + fs[1]) / N;
    sbar[2] = (amrex::get<2>(h) + fs[2]) / N;
    sbar[3] = (amrex::get<3>(h) + fs[3]) / N;
    sbar[4] = (amrex::get<4>(h) + fs[4]) / N;
    sbar[5] = (amrex::get<5>(h) + fs[5]) / N;
}

// the stress and the total strain of every voxel (component, x, y, z), some slabs at a time through the host
template <typename T>
void FansSolver<T>::write_state (double const E[6], double dT, std::string const& sig, std::string const& eps)
{
    const FansGrid v = g;
    const double* up = x.data();
    const double* B = Bd.data();
    const double* C = Cd.data();
    const double* al = Ad.data();
    GpuArray<double, 6> Ev{};
    for (int a = 0; a < 6; ++a) { Ev[a] = E[a]; }
    const std::int64_t plane = g.n1 * g.n2;
    Gpu::DeviceVector<T> bd(6 * slab * plane);
    Gpu::PinnedVector<T> bh(6 * slab * plane);
    for (int what = 0; what < 2; ++what) {
        std::string const& file = what == 0 ? sig : eps;
        if (file.empty()) { continue; }
        std::ofstream f(file, std::ios::binary);
        for (std::int64_t i0 = 0; i0 < g.n0; i0 += slab) {
            const std::int64_t ni = std::min(slab, g.n0 - i0), cells = ni * plane;
            T* o = bd.data();
            const Box part(IntVect(0, 0, static_cast<int>(i0)),
                           IntVect(n[2] - 1, n[1] - 1, static_cast<int>(i0 + ni - 1)));
            ParallelFor(part, [=] AMREX_GPU_DEVICE (int k, int j, int i) noexcept
            {
                double e[6], s[6];
                v.strain(up, B, Ev, k, j, i, e);
                if (what == 0) { v.stress(C, al, dT, v.at(i, j, k), e, s); }
                const std::int64_t t = v.at(i - i0, j, k);
                for (int a = 0; a < 6; ++a) { o[a * cells + t] = static_cast<T>(what == 0 ? s[a] : e[a]); }
            });
            Gpu::streamSynchronize();
            if (what == 0) { films_field(E, dT, o, i0 * plane, i0 * plane + cells); }
            Gpu::copy(Gpu::deviceToHost, bd.begin(), bd.begin() + 6 * cells, bh.begin());
            for (int a = 0; a < 6; ++a) {
                f.seekp(static_cast<std::streamoff>((a * g.N + i0 * plane) * static_cast<std::int64_t>(sizeof(T))));
                f.write(reinterpret_cast<const char*>(bh.data() + a * cells),
                        static_cast<std::streamsize>(cells * static_cast<std::int64_t>(sizeof(T))));
            }
        }
    }
}

template <typename T>
void FansSolver<T>::write_disp (std::string const& file)
{
    const std::int64_t len = 3 * g.N, step = std::min<std::int64_t>(len, 16LL << 20);
    Gpu::PinnedVector<double> bh(step);
    std::ofstream f(file, std::ios::binary);
    for (std::int64_t a = 0; a < len; a += step) {
        const std::int64_t m = std::min(step, len - a);
        Gpu::copy(Gpu::deviceToHost, x.begin() + a, x.begin() + a + m, bh.begin());
        f.write(reinterpret_cast<const char*>(bh.data()), static_cast<std::streamsize>(m * 8));
    }
}

template <typename T>
void solve_fans ()
{
    const double t_start = amrex::second();
    ParmParse pp("fans");
    std::string lab_file, kmat_f, bbar_f, cmat_f, sym_f, alpha_f, eig_f, out_prefix, result = "fans.json";
    pp.get("labels", lab_file);
    Vector<int> nv;
    pp.getarr("n", nv);
    const int n[3] = {nv[0], nv[1], nv[2]};
    const std::size_t nvox = static_cast<std::size_t>(n[0]) * n[1] * n[2];
    int nmat = 1, nload = 0, maxiter = 5000, verbose = 1;
    int keep_disp = 0, keep_stress = 0, keep_strain = 0;
    Real tol = 1e-5, mem_gb = 0;
    pp.get("nmat", nmat);
    pp.get("kmat", kmat_f);
    pp.get("bbar", bbar_f);
    pp.get("cmat", cmat_f);
    pp.get("symbol", sym_f);
    pp.query("alpha", alpha_f);
    pp.query("eig", eig_f);
    pp.get("nload", nload);
    pp.query("tol", tol);
    pp.query("maxiter", maxiter);
    pp.query("verbose", verbose);
    pp.query("mem_gb", mem_gb);
    pp.query("keep_disp", keep_disp);
    pp.query("keep_stress", keep_stress);
    pp.query("keep_strain", keep_strain);
    pp.query("out", out_prefix);
    pp.query("result", result);
    long long nfilm = 0;
    int film_bbar = 0;
    std::string film_f, film_d;
    Vector<long long> film_start;
    pp.query("nfilm", nfilm);
    if (nfilm > 0) {
        pp.get("film", film_f);
        pp.get("film_d", film_d);
        pp.getarr("film_start", film_start);
        pp.query("film_bbar", film_bbar);
        if (film_start.empty() || film_start.front() != 0 || film_start.back() != nfilm) {
            amrex::Abort("mpsim_amr: fans.film_start does not span the film elements");
        }
    }

    const auto Kh = read_f64(kmat_f, static_cast<std::size_t>(nmat) * 576);
    const auto Bh = read_f64(bbar_f, 144);
    const auto Ch = read_f64(cmat_f, static_cast<std::size_t>(nmat) * 36);
    const auto Sh = read_f64(sym_f, 30);
    const auto ah = alpha_f.empty() ? std::vector<double>(nmat, 0.0) : read_f64(alpha_f, nmat);

    Labels labels;
    labels.load(lab_file, "", n);
    FansSolver<T> S;
    S.init(labels, n, nmat, Kh, Bh, Ch, Sh, ah);
    S.nfilm = nfilm;                                  // for the memory it needs; loaded below
    const bool fields = (keep_stress != 0 || keep_strain != 0) && !out_prefix.empty();
    const double need = 1.02 * S.bytes(!eig_f.empty(), fields) + 64e6;
#ifdef AMREX_USE_GPU
    const double avail = static_cast<double>(Gpu::Device::freeMemAvailable());
    const double lim = mem_gb > 0 ? std::min(mem_gb * 1e9, 0.95 * avail) : 0.95 * avail;
    const char* dev = "gpu";
#else
    const double avail = mem_gb > 0 ? mem_gb * 1e9 : 1e300, lim = avail;
    const char* dev = "cpu";
#endif
    amrex::Print() << "mpsim_amr: FANS on " << nvox << " voxels: about " << need / 1e9 << " GB\n";
    if (need > lim) {
        std::ofstream f(result);
        f << "{\"method\": \"FANS\", \"device\": \"" << dev << "\", \"fits\": false, \"need_gb\": " << need / 1e9
          << ", \"free_gb\": " << std::min(lim, avail) / 1e9 << "}\n";
        return;
    }
    {
        std::vector<double> eh;
        if (!eig_f.empty()) { eh = read_f64(eig_f, nvox); }
        S.alloc(eig_f.empty() ? nullptr : &eh);
    }
    if (nfilm > 0) {
        std::vector<std::int64_t> st(film_start.begin(), film_start.end());
        S.load_films(film_f, nfilm, st, film_d, film_bbar);
    }
    const double t_setup = amrex::second() - t_start;

    std::ostringstream loads;
    for (int l = 0; l < nload; ++l) {
        const double tl = amrex::second();
        Vector<Real> ld;
        pp.getarr("load_" + std::to_string(l), ld);
        double E[6];
        for (int c = 0; c < 6; ++c) { E[c] = ld[c]; }
        const double dT = ld.size() > 6 ? ld[6] : 0.0;
        std::string x0f;
        pp.query("x0_" + std::to_string(l), x0f);
        double bn2 = S.rhs(E, dT);
        if (nfilm > 0) {
            S.rhs_films(E, dT);
            bn2 = S.norm_r();
        }
        const double bn = std::sqrt(bn2);
        int its = 0;
        double res = 0;
        bool conv = bn == 0;
        if (bn > 0) {
            if (!x0f.empty()) {
                const auto h = read_f64(x0f, 3 * nvox);
                Gpu::copy(Gpu::hostToDevice, h.begin(), h.end(), S.x.begin());
                S.template apply<double>(S.x.data(), S.Kd.data());
                S.template apply_films<double>(S.x.data());
                S.less_q();
            }
            S.precond();
            S.direction(0.0);
            double rz = S.rz();
            for (int it = 1; it <= maxiter; ++it) {
                its = it;
                const double pq = S.template apply<T>(S.p.data(), S.Kt.data()) + S.template apply_films<T>(S.p.data());
                if (!(pq > 0)) { break; }
                res = std::sqrt(std::max(S.step(rz / pq), 0.0)) / bn;
                if (verbose > 0 && (it % 2 == 0 || res < tol || nvox > 100000000)) {
                    amrex::Print() << "fans: load " << l << " it " << it << " res " << res << std::endl;
                }
                if (res < tol) { conv = true; break; }
                S.precond();
                const double rzn = S.rz();
                S.direction(rzn / rz);
                rz = rzn;
            }
        }
        double sbar[6];
        S.mean_stress(E, dT, sbar);
        const std::string base = out_prefix + "_" + std::to_string(l);
        const std::string ext = std::is_same_v<T, float> ? ".f32" : ".f64";
        if (keep_disp != 0 && !out_prefix.empty()) { S.write_disp(base + "_disp.f64"); }
        if (fields) {
            S.write_state(E, dT, keep_stress != 0 ? base + "_stress" + ext : std::string(),
                          keep_strain != 0 ? base + "_strain" + ext : std::string());
        }
        const double sec = amrex::second() - tl;
        amrex::Print() << "mpsim_amr: fans load " << l << "  iterations " << its << "  residual " << res
                       << (conv ? "" : "  NOT CONVERGED") << "  " << sec << " s\n";
        loads << (l ? ", " : "") << "\n    {\"sbar\": [" << fnum(sbar[0]) << ", " << fnum(sbar[1]) << ", "
              << fnum(sbar[2]) << ", " << fnum(sbar[3]) << ", " << fnum(sbar[4]) << ", " << fnum(sbar[5])
              << "], \"iterations\": " << its << ", \"residual\": " << fnum(res) << ", \"converged\": "
              << (conv ? "true" : "false") << ", \"seconds\": " << fnum(sec) << "}";
    }
    std::ofstream f(result);
    f << "{\n  \"method\": \"FANS (AMReX " << amrex::Version() << ")\",\n  \"device\": \"" << dev
      << "\", \"fits\": true, \"need_gb\": " << need / 1e9 << ", \"films\": " << nfilm << ",\n  \"n\": [" << n[0] << ", " << n[1] << ", " << n[2]
      << "],\n  \"loads\": [" << loads.str() << "],\n  \"seconds\": {\"setup\": " << fnum(t_setup) << ", \"total\": "
      << fnum(amrex::second() - t_start) << "}\n}\n";
}

void run_fans ()
{
    int single = 1;
    ParmParse pp("fans");
    pp.query("single", single);
    if (single != 0) { solve_fans<float>(); } else { solve_fans<double>(); }
}

#endif  // AMREX_USE_FFT

}  // namespace mpamr
