"""Frequency-resolved quasi-static homogenisation with complex coefficients.

At angular frequency w every region carries the complex admittivity

    kappa = sigma + j w eps0 eps_r (1 - j tan d)
          = (sigma + w eps0 eps_r tan d) + j w eps0 eps_r ,

and the RVE is solved for div(kappa grad phi) = 0 exactly as for a steady
conductivity - same cell-centred finite volume, same harmonic face values -
only in complex arithmetic. The effective kappa_eff(w) then holds both the
conduction and the displacement current of the composite at that frequency,
with their interaction: the interfacial (Maxwell-Wagner) polarisation of a
conducting filler below percolation, a conducting network above it, and
metal particles acting as the perfect conductors they are at radio
frequencies. Combining a DC conductivity solve with a separate dielectric
solve misses all three.

Valid while the RVE is much smaller than the wavelength in the material and
the skin depth inside the filler exceeds the particle size (eddy currents
inside a particle are not modelled); emi.validity reports those limits.

The system is complex symmetric (not Hermitian), so it is solved with the
conjugate orthogonal conjugate gradient method (COCG: CG with unconjugated
inner products), preconditioned by the exact inverse of the periodic
Laplacian scaled by a complex reference admittivity.

Boundary conditions (`bc`):
    "periodic"  all three directions periodic (a bulk RVE)
    "film"      x, y periodic, the z faces insulated (in-plane solve of a film)
    "plates_x"  fixed potentials on the x faces, the y and z faces insulated:
                the unit cell between the PEC (x) and PMC (y) walls of a
                full-wave simulation at normal incidence, E along x.
    "plates"    the same with the plates on the faces normal to `direction`
                (y for the magnetic field of that simulation).
"""
from __future__ import annotations

import math
import time

import numpy as np
from numba import njit, prange
from scipy import fft as sfft

EPS0 = 8.8541878128e-12


@njit(parallel=True, cache=True)
def _faces_c(labels, vals, axis, out):
    n0, n1, n2 = labels.shape
    for i0 in prange(n0):
        i = np.int64(i0)
        for j in range(n1):
            for k in range(n2):
                ni, nj, nk = i, j, k
                if axis == 0:
                    ni = i + 1 if i + 1 < n0 else 0
                elif axis == 1:
                    nj = j + 1 if j + 1 < n1 else 0
                else:
                    nk = k + 1 if k + 1 < n2 else 0
                a = labels[i, j, k]
                b = labels[ni, nj, nk]
                if a == b:
                    out[i, j, k] = vals[a]
                else:
                    out[i, j, k] = 1.0 / (0.5 / vals[a] + 0.5 / vals[b])


@njit(parallel=True, cache=True)
def _faces_cx(labels, vx, cmask, rc, use_c, axis, out):
    """_faces_c with each label's value along this axis (vx) and the contact table of the faces flagged in cmask
    (rc[a, b, class]: a film of its class, films.rc_table) in series - conduction._faces in complex arithmetic."""
    n0, n1, n2 = labels.shape
    for i0 in prange(n0):
        i = np.int64(i0)
        for j in range(n1):
            for k in range(n2):
                ni, nj, nk = i, j, k
                if axis == 0:
                    ni = i + 1 if i + 1 < n0 else 0
                elif axis == 1:
                    nj = j + 1 if j + 1 < n1 else 0
                else:
                    nk = k + 1 if k + 1 < n2 else 0
                a = labels[i, j, k]
                b = labels[ni, nj, nk]
                if a == b:
                    res = 1.0 / vx[a]
                else:
                    res = 0.5 / vx[a] + 0.5 / vx[b]
                if use_c and (cmask[i, j, k] >> axis) & 1:
                    c = np.int64(0)
                    if rc.shape[2] > 1:
                        c = np.int64(cmask[i, j, k] >> 3)
                    res += rc[a, b, c]
                out[i, j, k] = 1.0 / res


@njit(parallel=True, cache=True)
def _apply_c(u, kx, ky, kz, out):
    n0, n1, n2 = u.shape
    for i0 in prange(n0):
        i = np.int64(i0)
        ip = i + 1 if i + 1 < n0 else 0
        im = i - 1 if i > 0 else n0 - 1
        for j in range(n1):
            jp = j + 1 if j + 1 < n1 else 0
            jm = j - 1 if j > 0 else n1 - 1
            for k in range(n2):
                kp = k + 1 if k + 1 < n2 else 0
                km = k - 1 if k > 0 else n2 - 1
                c = u[i, j, k]
                out[i, j, k] = -(kx[i, j, k] * (u[ip, j, k] - c)
                                 - kx[im, j, k] * (c - u[im, j, k])
                                 + ky[i, j, k] * (u[i, jp, k] - c)
                                 - ky[i, jm, k] * (c - u[i, jm, k])
                                 + kz[i, j, k] * (u[i, j, kp] - c)
                                 - kz[i, j, km] * (c - u[i, j, km]))


# ---- the vector work of COCG, threaded --------------------------------------
# As in the conduction solver: the stencil and the transforms run on all of the
# job's threads, and the means, (unconjugated) dot products and updates between
# them run here, fused and threaded, instead of single-threaded NumPy. Sums are
# blocked (grid line, slab, then NumPy's pairwise sum over the slabs): as
# accurate as NumPy's and independent of the number of threads, which matters
# here - near a breakdown of COCG the bilinear form p.Ap cancels heavily.
@njit(parallel=True, cache=True)
def _csums3_rows(a, b, out):
    """Per slab i0: (sum a, sum a*b, sum b) of two complex arrays into out[:, i0]."""
    n0, n1, n2 = a.shape
    for i0 in prange(n0):
        sa = 0j
        sab = 0j
        sb = 0j
        for i1 in range(n1):
            la = 0j
            lab = 0j
            lb = 0j
            for i2 in range(n2):
                x = a[i0, i1, i2]
                y = b[i0, i1, i2]
                la += x
                lab += x * y
                lb += y
            sa += la
            sab += lab
            sb += lb
        out[0, i0] = sa
        out[1, i0] = sab
        out[2, i0] = sb


def _csums3(a, b):
    """(sum a, sum a*b, sum b) of two complex arrays of one shape."""
    out = np.empty((3, a.shape[0]), np.complex128)
    _csums3_rows(a, b, out)
    s = out.sum(axis=1)
    return complex(s[0]), complex(s[1]), complex(s[2])


@njit(parallel=True, cache=True)
def _ccg_step_rows(u, r, p, Ap, alpha, shift, out):
    """u += alpha p;  r -= alpha (Ap - shift);  the new ||r||^2 per slab."""
    n0, n1, n2 = u.shape
    for i0 in prange(n0):
        rr = 0.0
        for i1 in range(n1):
            lr = 0.0
            for i2 in range(n2):
                u[i0, i1, i2] += alpha * p[i0, i1, i2]
                v = r[i0, i1, i2] - alpha * (Ap[i0, i1, i2] - shift)
                r[i0, i1, i2] = v
                lr += v.real * v.real + v.imag * v.imag
            rr += lr
        out[i0] = rr


def _ccg_step(u, r, p, Ap, alpha, shift):
    """u += alpha p;  r -= alpha (Ap - shift);  returns the new ||r||^2."""
    out = np.empty(u.shape[0])
    _ccg_step_rows(u, r, p, Ap, complex(alpha), complex(shift), out)
    return float(out.sum())


@njit(parallel=True, cache=True)
def _ccg_direction(p, z, shift, beta):
    """p = (z - shift) + beta p, in place."""
    n0, n1, n2 = p.shape
    for i0 in prange(n0):
        for i1 in range(n1):
            for i2 in range(n2):
                p[i0, i1, i2] = (z[i0, i1, i2] - shift) + beta * p[i0, i1, i2]


@njit(parallel=True, cache=True)
def _csingle(r, z):
    for i in prange(r.shape[0]):
        for j in range(r.shape[1]):
            for k in range(r.shape[2]):
                z[i, j, k] = np.complex64(r[i, j, k])


@njit(parallel=True, cache=True)
def _cscale(R, l0, l1, l2, s):
    """R over k0 times the eigenvalues of the Laplacian (s = 1 / k0); a mode of eigenvalue zero is dropped."""
    n0, n1, n2 = R.shape
    for i in prange(n0):
        for j in range(n1):
            a = l0[i] + l1[j]
            for k in range(n2):
                d = a + l2[k]
                R[i, j, k] = np.complex64(R[i, j, k] * (s / d)) if d > 0.0 else np.complex64(0.0)


@njit(parallel=True, cache=True)
def _form_rows(u, kx, ky, kz, d, out):
    """Per slab the sum over its + faces of k (du + the unit field along d)^2 (d = -1: none)."""
    n0, n1, n2 = u.shape
    for i in prange(n0):
        ip = i + 1 if i + 1 < n0 else 0
        s = 0j
        for j in range(n1):
            jp = j + 1 if j + 1 < n1 else 0
            l = 0j
            for k in range(n2):
                kp = k + 1 if k + 1 < n2 else 0
                c = u[i, j, k]
                gx = u[ip, j, k] - c + (1.0 if d == 0 else 0.0)
                gy = u[i, jp, k] - c + (1.0 if d == 1 else 0.0)
                gz = u[i, j, kp] - c + (1.0 if d == 2 else 0.0)
                l += kx[i, j, k] * gx * gx + ky[i, j, k] * gy * gy + kz[i, j, k] * gz * gz
            s += l
        out[i] = s


def _form(u, kf, d):
    """The bilinear form of the field, sum of k (du + e_d)^2 over the faces. The problem is complex symmetric, and at
    its solution this form is stationary: read from it the effective admittivity is off by the square of the field's
    error, where the mean flux is off by the error itself (as the energy of the real solves, fvcg.py)."""
    out = np.empty(u.shape[0], np.complex128)
    _form_rows(u, kf[0], kf[1], kf[2], d, out)
    return complex(out.sum())


class _Precond:
    """(k0 L)^-1 with L the 7-point Laplacian on the grid's own boundaries:
    periodic -> FFT, insulated -> cosine transform, fixed potential half a cell
    beyond the last cell -> sine transform, one choice per axis. In single precision (5.18.0; the residual and the
    solution stay in double), the periodic axes in one transform and the division threaded."""

    def __init__(self, shape, k0, kinds, workers):
        self.shape, self.k0, self.kinds, self.w = shape, complex(k0), kinds, workers
        self.l = []
        for n, kind in zip(shape, kinds):
            m, d = ((np.arange(n), 1.0) if kind == "periodic" else (np.arange(n), 2.0) if kind == "neumann"
                    else (np.arange(n) + 1, 2.0))
            self.l.append(4.0 * np.sin(np.pi * m / (d * n)) ** 2)
        self.per = tuple(ax for ax, k in enumerate(kinds) if k == "periodic")
        self.singular = all(k != "dirichlet" for k in kinds)

    def __call__(self, r):
        # the real transforms act on the real and imaginary parts alike
        w = self.w if self.w is not None else _threads()
        a = np.empty(r.shape, np.complex64)
        _csingle(r, a)
        for ax, kind in enumerate(self.kinds):
            if kind != "periodic":
                a = (sfft.dct if kind == "neumann" else sfft.dst)(a, type=2, axis=ax, norm="ortho", workers=w,
                                                                  overwrite_x=True)
        if self.per:
            a = sfft.fftn(a, axes=self.per, workers=w, overwrite_x=True)
        _cscale(a, self.l[0], self.l[1], self.l[2], 1.0 / self.k0)
        if self.per:
            a = sfft.ifftn(a, axes=self.per, workers=w, overwrite_x=True)
        for ax, kind in reversed(list(enumerate(self.kinds))):
            if kind != "periodic":
                a = (sfft.idct if kind == "neumann" else sfft.idst)(a, type=2, axis=ax, norm="ortho", workers=w,
                                                                    overwrite_x=True)
        return a


def _threads():
    from .conduction import _threads as t
    return t()


def reference(labels, kappa, vx=None):
    """(scale, the values of every label along x, y, z over it (3, labels), the reference value of the preconditioner over
    it: the volume-weighted geometric mean of the regions) of a solve - O(1) numbers."""
    if vx is not None:
        vxa = np.asarray(vx, dtype=np.complex128)
    else:
        kap = np.asarray(kappa, dtype=np.complex128)
        vxa = np.stack([kap, kap, kap])
    if np.any(np.abs(vxa) == 0):
        raise ValueError("an admittivity of zero")
    scale = complex(np.exp(np.mean(np.log(vxa if vx is not None else kap))))
    vxs = vxa / scale
    v = np.exp(np.mean(np.log(vxs), axis=0)) if vx is not None else vxs[0]
    from .. import voxops as VX
    frac = VX.counts(np.asarray(labels), len(v)) / np.asarray(labels).size
    return scale, vxs, complex(np.exp(np.sum(frac * np.log(v))))


def solve(labels, kappa, direction, bc="periodic", tol=1e-7, maxiter=20000, should_stop=None, workers=None,
          callback=None, vx=None, rcpair=None, cmask=None, links=None):
    """Effective complex admittivity along `direction` for a unit macroscopic
    field. kappa: complex value per label. Returns {"kappa": complex,
    "column": complex[3], "iterations", "residual", "converged", "seconds"}.

    The resin films, gap voxels and contact links of the voxel solves (5.17.2,
    pipeline.emi_inputs; periodic and film boundaries): vx (3, labels) each
    label's value along x, y and z (kappa may then be None); rcpair the contact
    table of the faces flagged in cmask (two or three indices, films.rc_table:
    a film of class c adds its gap over the film resin's admittivity); links
    {"i", "j", "d", "g"} the contacts joined from voxel to voxel across the
    resin (bridges.values_c), as in conduction.solve_direction.

    For bc="plates_x" the direction must be 0: the two x faces are held at
    potentials 1 and 0 (through the half cell next to them) and kappa_eff is
    the current through the plates per unit area and field."""
    extra = (vx is not None or (cmask is not None and rcpair is not None)
             or (links is not None and len(links["i"]) > 0))
    if extra and bc not in ("periodic", "film"):
        raise ValueError("films and contact links are solved with periodic or film boundaries")
    if bc == "plates" and direction != 0:
        # plates on the faces normal to `direction`: the same problem with that
        # axis moved first
        r = solve(np.moveaxis(labels, direction, 0), kappa, 0, bc="plates_x", tol=tol, maxiter=maxiter,
                  should_stop=should_stop, workers=workers, callback=callback)
        col = np.zeros(3, np.complex128)
        col[direction] = r["kappa"]
        return dict(r, column=col)
    if bc == "plates":
        bc = "plates_x"
    labels = np.ascontiguousarray(labels, dtype=np.uint8)
    scale, vxs, k0 = reference(labels, kappa, vx)
    v = np.ascontiguousarray(vxs[0])                       # every axis the same when vx is None
    shape = labels.shape
    kf = [np.empty(shape, np.complex128) for _ in range(3)]
    use_c = cmask is not None and rcpair is not None
    if extra:
        rc = np.asarray(rcpair, np.complex128) * scale if use_c else np.zeros((1, 1, 1), np.complex128)
        if rc.ndim == 2:
            rc = rc[:, :, None]
        rc = np.ascontiguousarray(rc)
        cm = np.ascontiguousarray(cmask, dtype=np.uint8) if use_c else np.zeros((1, 1, 1), np.uint8)
        for ax in range(3):
            _faces_cx(labels, np.ascontiguousarray(vxs[ax]), cm, rc, use_c, ax, kf[ax])
    else:
        for ax in range(3):
            _faces_c(labels, v, ax, kf[ax])
    L = None
    if links is not None and len(links["i"]) > 0:
        L = (np.ascontiguousarray(links["i"], np.int64), np.ascontiguousarray(links["j"], np.int64),
             np.ascontiguousarray(links["d"], np.float64), np.asarray(links["g"], np.complex128) / scale)
    if bc == "film":
        kinds = ["periodic", "periodic", "neumann"]
        kf[2][:, :, -1] = 0.0
    elif bc == "plates_x":
        if direction != 0:
            raise ValueError("plates_x solves along x")
        kinds = ["dirichlet", "neumann", "neumann"]
        kf[1][:, -1, :] = 0.0
        kf[2][:, :, -1] = 0.0
    else:
        kinds = ["periodic", "periodic", "periodic"]
    t0 = time.time()
    n0 = shape[0]
    if bc == "plates_x":
        # potential phi itself; the x faces tie to the plates through half a cell
        kf[0][-1, :, :] = 0.0                      # no periodic wrap in x
        gb = 2.0 * v[labels[0, :, :]]              # plate at x = 0, potential 1
        gt = 2.0 * v[labels[-1, :, :]]             # plate at x = L, potential 0
        b = np.zeros(shape, np.complex128)
        b[0, :, :] = gb * 1.0

        def A(x, out):
            _apply_c(x, kf[0], kf[1], kf[2], out)
            out[0, :, :] += gb * x[0, :, :]
            out[-1, :, :] += gt * x[-1, :, :]
        centred = False
    else:
        b = np.empty(shape, np.complex128)
        kd = kf[direction]
        b[...] = kd - np.roll(kd, 1, axis=direction)
        if L is not None:
            from .conduction import links_load
            links_load(L, direction, b)
        b -= b.mean()

        # the mean of A x is taken out (the periodic problem fixes it) inside
        # the fused sums of the iteration
        if L is None:
            def A(x, out):
                _apply_c(x, kf[0], kf[1], kf[2], out)
        else:
            from .conduction import links_apply

            def A(x, out):
                _apply_c(x, kf[0], kf[1], kf[2], out)
                links_apply(L, x, out)
        centred = True
    M = _Precond(shape, k0, kinds, workers)

    u = np.zeros(shape, np.complex128)
    r = b.copy()
    ncell = float(labels.size)
    z = M(r)
    s_z, s_rz, s_r = _csums3(z, r)
    m_z = s_z / ncell if M.singular else 0j
    p = np.zeros(shape, np.complex128)
    _ccg_direction(p, z, m_z, 0j)
    Ap = np.empty(shape, np.complex128)
    rho = s_rz - m_z * s_r
    bnorm = float(np.linalg.norm(b)) or 1.0
    it, res, converged = 0, 1.0, False
    for it in range(1, maxiter + 1):
        A(p, Ap)
        # p.(Ap - m) = p.Ap - m sum(p), with m the mean of Ap when centred
        s_ap, s_pap, s_p = _csums3(Ap, p)
        m_ap = s_ap / ncell if centred else 0j
        pAp = s_pap - m_ap * s_p
        if pAp == 0:
            break
        alpha = rho / pAp
        res = math.sqrt(max(_ccg_step(u, r, p, Ap, alpha, m_ap), 0.0)) / bnorm
        if res < tol:
            converged = True
            break
        if should_stop is not None and it % 25 == 0 and should_stop():
            raise InterruptedError
        if callback is not None:
            callback(it, res)
        z = M(r)
        s_z, s_rz, s_r = _csums3(z, r)
        m_z = s_z / ncell if M.singular else 0j
        rho_new = s_rz - m_z * s_r
        _ccg_direction(p, z, m_z, rho_new / rho)
        rho = rho_new
    if bc == "plates_x":
        # current through the x = 0 plate per cell, over the face, for a unit
        # potential drop across n0 cells: kappa_eff = I / (A * 1 / L)
        # (5.18.0) by the stationary form of the field: the faces' and the plates' half cells
        cur = _form(u, kf, -1) + np.sum(gb * (1.0 - u[0, :, :]) ** 2) + np.sum(gt * u[-1, :, :] ** 2)
        kx = complex(cur / (shape[1] * shape[2]) * n0)
        col = np.array([kx, 0.0, 0.0], np.complex128) * scale
    else:
        col = np.zeros(3, np.complex128)
        for ax in range(3):
            g = np.roll(u, -1, axis=ax) - u
            if ax == direction:
                g = g + 1.0
            col[ax] = np.mean(kf[ax] * g)
        form = _form(u, kf, direction)
        if L is not None:
            li, lj, ld, lg = L
            uf = u.reshape(-1)
            dphi = uf[lj] - uf[li] + ld[:, direction]
            col += ((lg * dphi) @ ld) / ncell
            form += complex(np.sum(lg * dphi * dphi))
        col[direction] = form / ncell                  # the stationary form (5.18.0, _form)
        col = col * scale
    return {"kappa": complex(col[direction]), "column": col, "iterations": it, "residual": res,
            "converged": converged, "seconds": time.time() - t0}


def admittivity(table, f_hz):
    """Complex admittivity per label at frequency f."""
    w = 2.0 * math.pi * f_hz
    out = []
    for t in table:
        p = t["props"]
        eps = float(p.get("eps_r", 1.0))
        out.append(float(p.get("sigma", 0.0)) + w * EPS0 * eps * float(p.get("tan_d", 0.0)) + 1j * w * EPS0 * eps)
    return np.array(out, np.complex128)


def cap_contrast(labels, kap, direction, cap=1e6, cache=None):
    """Limit |kappa| contrast to `cap` so the Krylov solve converges, on the
    side that keeps the answer exact in the limit (phases unchanged), as
    conduction.contrast_policy does for real values:

    * the best conductors do not percolate along `direction`: they are lowered
      to cap x the least admitting region - the perfect-conductor limit that
      the true answer has already reached (a metal filler at 1 MHz is 10^11
      times more admitting than the resin around it);
    * they percolate: the network carries the current and the rest is raised
      to max / cap; the displacement part of kappa_eff is then not resolved
      (it is below 1/cap of the conduction part), and the result says so.
    Returns (kappa, policy)."""
    kap = np.asarray(kap, np.complex128).copy()
    a = np.abs(kap)
    top, bot = float(a.max()), float(a.min())
    if top / bot <= cap:
        return kap, "none"
    cache = {} if cache is None else cache
    if "wraps" not in cache:
        from .conduction import wrapping_axes
        high = np.nonzero(a >= top / 1e3)[0]
        cache["wraps"] = wrapping_axes(np.isin(labels, high))
    if cache["wraps"][direction]:
        low = a < top / cap
        kap[low] = kap[low] / a[low] * (top / cap)
        return kap, "network"
    hi = a > bot * cap
    kap[hi] = kap[hi] / a[hi] * (bot * cap)
    return kap, "dispersed"


def cap_contrast_x(labels, X, direction, cap=1e6, cache=None):
    """cap_contrast for the inputs of a solve with films and contact links (pipeline.emi_inputs: "vx" each label's
    value along x, y, z, "links", "link_labels"): the best conductors percolate through the link labels and the
    links from voxel to voxel too, as in bridges.contrast, and every axis value is limited alike; where they do
    not, the links are limited to the lowered conductors as well. Returns ({"vx", "links"}, policy)."""
    vx = np.array(X["vx"], np.complex128)
    links = X.get("links")
    a = np.abs(vx)
    top, bot = float(a.max()), float(a.min())
    if top / bot <= cap:
        return {"vx": vx, "links": links}, "none"
    cache = {} if cache is None else cache
    if "wraps" not in cache:
        from .conduction import wrapping_axes, spans_z
        high = set(np.nonzero(a.max(axis=0) >= top / 1e3)[0].tolist()) | set(int(x) for x in X.get("link_labels", ()))
        hm = np.isin(labels, np.array(sorted(high), np.int64))
        lk = None
        if links is not None and len(links["i"]):
            hf = hm.reshape(-1)
            k = hf[links["i"]] & hf[links["j"]]
            lk = (links["i"][k], links["j"][k], links["s"][k])
        wr = list(wrapping_axes(hm, links=lk))
        if X.get("film"):
            wr[2] = spans_z(hm, links=lk)
        cache["wraps"] = wr
    if cache["wraps"][direction]:
        low = a < top / cap
        vx[low] = vx[low] / a[low] * (top / cap)
        return {"vx": vx, "links": links}, "network"
    hi = a > bot * cap
    vx[hi] = vx[hi] / a[hi] * (bot * cap)
    if links is not None and len(links["i"]):
        g = np.asarray(links["g"], np.complex128).copy()
        ag = np.abs(g)
        k = ag > bot * cap
        g[k] = g[k] / ag[k] * (bot * cap)
        links = dict(links, g=g)
    return {"vx": vx, "links": links}, "dispersed"


def spectrum(labels, table, freqs, directions=(0, 1), bc="periodic", tol=1e-7, should_stop=None, log=None,
             pre=None, inputs=None):
    """kappa_eff(f) averaged over the given directions, at every frequency.
    Returns (kappa array, list of per-frequency records). pre: {(frequency
    index, direction): result} solved beforehand in the job's pool. inputs
    (5.17.2): f -> the solve's films and contact links at that frequency
    (pipeline.emi_inputs) or None, the labels as drawn."""
    out, recs = [], []
    cache = {}
    pre = dict(pre or {})
    from . import cv_gpu as CG
    if not pre and CG.wanted(np.asarray(labels).size, bc):
        # the whole sweep in one run on the GPU (5.18.0)
        cases = []
        X = None
        for i, f in enumerate(freqs):
            X = inputs(f) if inputs is not None else None
            for d in directions:
                if X is None:
                    cases.append({"i": i, "d": d, "kap": cap_contrast(labels, admittivity(table, f), d, cache=cache)[0]})
                else:
                    C = cap_contrast_x(X["labels"], X, d, cache=cache)[0]
                    cases.append({"i": i, "d": d, "vx": C["vx"], "rcpair": X["rcpair"], "links": C["links"]})
        try:
            got = CG.batch(labels if X is None else X["labels"], cases, None if X is None else X["cmask"], bc == "film", tol,
                           should_stop=should_stop, log=log)
            pre = {(c["i"], c["d"]): r for c, r in zip(cases, got)}
        except InterruptedError:
            raise
        except Exception as e:                                          # noqa: BLE001
            if log:
                log(f"    EMI: the sweep runs on the CPU, not on the GPU ({e})")
        cache = {}
    for i, f in enumerate(freqs):
        vals, pols, its = [], [], []
        X = inputs(f) if inputs is not None else None
        for d in directions:
            if X is None:
                kap, pol = cap_contrast(labels, admittivity(table, f), d, cache=cache)
            else:
                C, pol = cap_contrast_x(X["labels"], X, d, cache=cache)
            r = pre.get((i, d))
            if r is None and X is None:
                r = solve(labels, kap, d, bc=bc, tol=tol, should_stop=should_stop)
            elif r is None:
                r = solve(X["labels"], None, d, bc=bc, tol=tol, should_stop=should_stop, vx=C["vx"],
                          rcpair=X["rcpair"], cmask=X["cmask"], links=C["links"])
            vals.append(r["kappa"])
            pols.append(pol)
            its.append(r["iterations"])
            if log:
                log(f"    f = {f:.3g} Hz, {'xyz'[d]}: kappa = {r['kappa'].real:.4g} + j{r['kappa'].imag:.4g} S/m "
                    f"({r['iterations']} iterations{'' if r['converged'] else ', NOT converged'}"
                    f"{'' if pol == 'none' else ', contrast limited: ' + pol})")
        k = complex(np.mean(vals))
        out.append(k)
        recs.append({"f_hz": float(f), "kappa_re": k.real, "kappa_im": k.imag, "policy": pols,
                     "iterations": its})
    return np.array(out, np.complex128), recs
