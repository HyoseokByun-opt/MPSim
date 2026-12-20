"""Steady conduction homogenisation on a periodic voxel grid (built-in solver).

One operator serves four properties, because they are the same equation:

    thermal      div(k   grad T)   = 0
    electrical   div(sigma grad V) = 0
    dielectric   div(eps grad phi) = 0      (quasi-static)
    magnetic     div(mu  grad psi) = 0      (quasi-static)

Discretisation (from the TIM study, where it was verified against series and
parallel laminates): cell-centred finite volume, harmonic-mean face values -
exact for a sharp interface lying on a face - and the split T = G.x + u with
u periodic, so the RVE is periodic in all three directions. The system is
solved by conjugate gradients preconditioned with the exact inverse of the
constant-coefficient periodic Laplacian (FFT).

Additions over the TIM solver:
* numba stencil kernels (parallel) instead of np.roll temporaries;
* the periodic cell of materials constant in each region without stored face
  conductances and with a single-precision preconditioner (v5.17, fvcg.py):
  the same steps and field at a third of the memory;
* an interfacial resistance on faces between two phases,
      1/k_face = 1/(2k_a) + 1/(2k_b) + R/h ;
* the energy of the converged field split by phase, which gives the loss
  tangent of a composite dielectric (first order in tan delta) and a built-in
  Hill-Mandel check: the phase energies must add up to k_eff exactly;
* a periodic percolation test for the contrast policy;
* anisotropic conductivity (v5.2): a particle's tensor in its own axes,
  turned with the particle; the diagonal on the faces (harmonic, with the
  interface resistances), the off-diagonal terms inside each particle by a
  positive one-sided-difference form (_cross_flux), so the operator stays
  symmetric positive definite;
* a film (v4): periodic in x and y, the real thickness in z. In-plane the top
  and bottom faces are insulated (no flux through them); through the
  thickness the two faces are held at fixed potentials, as between the plates
  of a measurement - `solve_film_z`.
"""
from __future__ import annotations

import math
import time

import numpy as np
from numba import njit, prange
from scipy import fft as sfft
from scipy import ndimage

from . import fvcg as FVCG
from . import gpu_fv as GPU


# =========================================================================
# kernels
# =========================================================================
@njit(parallel=True, cache=True, fastmath=True)
def _apply(u, kx, ky, kz, out):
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


def _rc3(rcpair, nlab, scale, use_c):
    """The contact resistance table with its film-class index (nlab, nlab, classes): a table of the regions alone
    (nlab, nlab) has one class, 0; films.rc_table gives one per film class."""
    if not use_c:
        return np.zeros((nlab, nlab, 1))
    rc = np.asarray(rcpair, dtype=np.float64) * scale
    return np.ascontiguousarray(rc[:, :, None] if rc.ndim == 2 else rc)


@njit(parallel=True, cache=True)
def _faces(labels, vals, rpair, cmask, rcpair, use_c, axis, out):
    """Face value between cell (i,j,k) and its +axis neighbour.

    Two kinds of interface resistance: rpair[a, b] on every face between
    regions a and b (a filler and the matrix), and rcpair[a, b] only on faces
    flagged in cmask - where two different particles touch, which may be two
    particles of the same region."""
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
                    res = 1.0 / vals[a]
                else:
                    res = 0.5 / vals[a] + 0.5 / vals[b] + rpair[a, b]
                if use_c and (cmask[i, j, k] >> axis) & 1:
                    # the contact resistance (class 0) or the resin film of the face's class (films.py, 5.16.0)
                    c = np.int64(0)
                    if rcpair.shape[2] > 1:
                        c = np.int64(cmask[i, j, k] >> 3)
                    res += rcpair[a, b, c]
                out[i, j, k] = 1.0 / res


@njit(parallel=True, cache=True)
def _faces_v(labels, kv, rpair, cmask, rcpair, use_c, axis, out):
    """_faces with a value per voxel along this axis (anisotropic phases):
    the two half cells in series, plus the interface resistances."""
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
                res = 0.5 / kv[i, j, k] + 0.5 / kv[ni, nj, nk]
                if a != b:
                    res += rpair[a, b]
                if use_c and (cmask[i, j, k] >> axis) & 1:
                    # the contact resistance (class 0) or the resin film of the face's class (films.py, 5.16.0)
                    c = np.int64(0)
                    if rcpair.shape[2] > 1:
                        c = np.int64(cmask[i, j, k] >> 3)
                    res += rcpair[a, b, c]
                out[i, j, k] = 1.0 / res


@njit(parallel=True, cache=True)
def _cross_flux(u, aid, koff, direction, add, F):
    """The off-diagonal part of an anisotropic particle's tensor, cell by cell.

    The diagonal part of every tensor sits on the faces (_faces_v, harmonic,
    with the interface resistances). The off-diagonal part k_de (d != e) acts
    inside each particle only: a cell's gradient is taken from its one-sided
    differences D_d+ = u(+d) - u, D_d- = u - u(-d) towards neighbours of the
    same particle, each side weighted 1/2, and its energy
        E_c = 1/2 sum over side choices s of (prod of weights) sum_{d != e} k_de D_d^s D_e^s
    is added. With the diagonal of the same weighted sum this is a positive
    form, and no face carries more of it than the face term holds, so the
    operator stays symmetric positive definite (the CG converges) whatever
    the tensor. A layer one cell thick in a direction has no difference
    there: its cross terms in that direction drop out.
    F[2d + 0/1] = dE_c / dD_d+ / dD_d- (direction: the unit gradient `add`
    is part of the differences along it). aid: the particle's row in koff
    (rows kxy, kxz, kyz), -1 for every other cell."""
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
                p = aid[i, j, k]
                if p < 0:
                    for q in range(6):
                        F[q, i, j, k] = 0.0
                    continue
                c = u[i, j, k]
                # weights of the two sides of each direction and the weighted difference
                wp0 = 0.5 if aid[ip, j, k] == p else 0.0
                wm0 = 0.5 if aid[im, j, k] == p else 0.0
                wp1 = 0.5 if aid[i, jp, k] == p else 0.0
                wm1 = 0.5 if aid[i, jm, k] == p else 0.0
                wp2 = 0.5 if aid[i, j, kp] == p else 0.0
                wm2 = 0.5 if aid[i, j, km] == p else 0.0
                g0 = add if direction == 0 else 0.0
                g1 = add if direction == 1 else 0.0
                g2 = add if direction == 2 else 0.0
                A0 = wp0 * (u[ip, j, k] - c + g0) + wm0 * (c - u[im, j, k] + g0)
                A1 = wp1 * (u[i, jp, k] - c + g1) + wm1 * (c - u[i, jm, k] + g1)
                A2 = wp2 * (u[i, j, kp] - c + g2) + wm2 * (c - u[i, j, km] + g2)
                W0 = wp0 + wm0
                W1 = wp1 + wm1
                W2 = wp2 + wm2
                kxy = koff[p, 0]
                kxz = koff[p, 1]
                kyz = koff[p, 2]
                s0 = kxy * A1 * W2 + kxz * A2 * W1
                s1 = kxy * A0 * W2 + kyz * A2 * W0
                s2 = kxz * A0 * W1 + kyz * A1 * W0
                F[0, i, j, k] = wp0 * s0
                F[1, i, j, k] = wm0 * s0
                F[2, i, j, k] = wp1 * s1
                F[3, i, j, k] = wm1 * s1
                F[4, i, j, k] = wp2 * s2
                F[5, i, j, k] = wm2 * s2


@njit(parallel=True, cache=True)
def _cross_gather(F, out, sign):
    """out += sign * dE_cross/du: each cell's own sides and its neighbours'."""
    n0, n1, n2 = out.shape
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
                g = (-F[0, i, j, k] + F[1, i, j, k] - F[2, i, j, k] + F[3, i, j, k] - F[4, i, j, k] + F[5, i, j, k]
                     + F[0, im, j, k] - F[1, ip, j, k] + F[2, i, jm, k] - F[3, i, jp, k]
                     + F[4, i, j, km] - F[5, i, j, kp])
                out[i, j, k] += sign * g


@njit(cache=True)
def _cross_energy(u, aid, F, labels, direction, nlab):
    """The cross terms' part of sum q g per label (as _energy counts the faces,
    twice the energy): sum D F, the form being quadratic."""
    n0, n1, n2 = u.shape
    E = np.zeros(nlab)
    for i in range(n0):
        ip = i + 1 if i + 1 < n0 else 0
        im = i - 1 if i > 0 else n0 - 1
        for j in range(n1):
            jp = j + 1 if j + 1 < n1 else 0
            jm = j - 1 if j > 0 else n1 - 1
            for k in range(n2):
                if aid[i, j, k] < 0:
                    continue
                kp = k + 1 if k + 1 < n2 else 0
                km = k - 1 if k > 0 else n2 - 1
                c = u[i, j, k]
                g0 = 1.0 if direction == 0 else 0.0
                g1 = 1.0 if direction == 1 else 0.0
                g2 = 1.0 if direction == 2 else 0.0
                e = (F[0, i, j, k] * (u[ip, j, k] - c + g0) + F[1, i, j, k] * (c - u[im, j, k] + g0)
                     + F[2, i, j, k] * (u[i, jp, k] - c + g1) + F[3, i, j, k] * (c - u[i, jm, k] + g1)
                     + F[4, i, j, k] * (u[i, j, kp] - c + g2) + F[5, i, j, k] * (c - u[i, j, km] + g2))
                E[labels[i, j, k]] += e
    return E


@njit(cache=True)
def _energy_v(u, kx, ky, kz, labels, vx, vy, vz, direction, nlab):
    """_energy with a value per voxel along each axis (anisotropic solve)."""
    n0, n1, n2 = u.shape
    E = np.zeros(nlab)
    e_int = 0.0
    for i in range(n0):
        ip = i + 1 if i + 1 < n0 else 0
        for j in range(n1):
            jp = j + 1 if j + 1 < n1 else 0
            for k in range(n2):
                kp = k + 1 if k + 1 < n2 else 0
                a = labels[i, j, k]
                c = u[i, j, k]
                for ax in range(3):
                    if ax == 0:
                        ni, nj, nk = ip, j, k
                        kf = kx[i, j, k]
                        va, vb = vx[i, j, k], vx[ni, nj, nk]
                    elif ax == 1:
                        ni, nj, nk = i, jp, k
                        kf = ky[i, j, k]
                        va, vb = vy[i, j, k], vy[ni, nj, nk]
                    else:
                        ni, nj, nk = i, j, kp
                        kf = kz[i, j, k]
                        va, vb = vz[i, j, k], vz[ni, nj, nk]
                    if kf == 0.0:
                        continue
                    b = labels[ni, nj, nk]
                    g = u[ni, nj, nk] - c
                    if ax == direction:
                        g += 1.0
                    q2 = (kf * g) ** 2
                    E[a] += 0.5 * q2 / va
                    E[b] += 0.5 * q2 / vb
                    extra = 1.0 / kf - 0.5 / va - 0.5 / vb
                    if extra > 0.0:
                        e_int += q2 * extra
    return E, e_int


def aniso_axes(labels, vals, aniso, scale):
    """The value of every voxel along x, y, z (scaled) for an anisotropic
    solve: the label values, a label's own axes where its material is
    anisotropic in the box frame (the matrix), and every anisotropic
    particle's tensor diagonal in its cells."""
    kv = [vals[labels] for _ in range(3)]
    for li, ax in (aniso.get("label_axes") or {}).items():
        m = labels == int(li)
        for d in range(3):
            kv[d][m] = float(ax[d]) / scale
    aid = aniso.get("aid")
    if aid is not None:
        K = np.asarray(aniso["K"], float)
        m = aid >= 0
        for d in range(3):
            kv[d][m] = K[aid[m], d, d] / scale
    return kv


@njit(parallel=True, cache=True)
def _rhs(kd, axis, out):
    n0, n1, n2 = kd.shape
    for i0 in prange(n0):
        i = np.int64(i0)
        for j in range(n1):
            for k in range(n2):
                if axis == 0:
                    prev = kd[i - 1 if i > 0 else n0 - 1, j, k]
                elif axis == 1:
                    prev = kd[i, j - 1 if j > 0 else n1 - 1, k]
                else:
                    prev = kd[i, j, k - 1 if k > 0 else n2 - 1]
                out[i, j, k] = kd[i, j, k] - prev


@njit(parallel=True, cache=True)
def _mean_flux_rows(u, kf, axis, add, rows):
    n0, n1, n2 = u.shape
    for i0 in prange(n0):
        i = np.int64(i0)
        ip = i + 1 if i + 1 < n0 else 0
        row = 0.0
        for j in range(n1):
            jp = j + 1 if j + 1 < n1 else 0
            line = 0.0
            for k in range(n2):
                kp = k + 1 if k + 1 < n2 else 0
                if axis == 0:
                    g = u[ip, j, k] - u[i, j, k]
                elif axis == 1:
                    g = u[i, jp, k] - u[i, j, k]
                else:
                    g = u[i, j, kp] - u[i, j, k]
                line += kf[i, j, k] * (g + add)
            row += line
        rows[i] = row


def _mean_flux(u, kf, axis, add):
    """The mean flux along `axis`; blocked like _sums3, so the same on any
    number of threads."""
    rows = np.empty(u.shape[0])
    _mean_flux_rows(u, kf, axis, float(add), rows)
    return float(rows.sum()) / u.size


@njit(cache=True)
def _energy(u, kx, ky, kz, labels, vals, direction, nlab):
    """Energy of the converged field, split by phase and interface.

    On a face of resistance r = 1/(2k_a) + 1/(2k_b) + R the flux q dissipates
    q^2/(2k_a) in cell a, q^2/(2k_b) in cell b and q^2 R in the interface.
    Summed over all faces this is exactly sum q g = N k_eff (unit gradient).
    """
    n0, n1, n2 = u.shape
    E = np.zeros(nlab)
    e_int = 0.0
    for i in range(n0):
        ip = i + 1 if i + 1 < n0 else 0
        for j in range(n1):
            jp = j + 1 if j + 1 < n1 else 0
            for k in range(n2):
                kp = k + 1 if k + 1 < n2 else 0
                a = labels[i, j, k]
                c = u[i, j, k]
                for ax in range(3):
                    if ax == 0:
                        b = labels[ip, j, k]
                        g = u[ip, j, k] - c
                        kf = kx[i, j, k]
                    elif ax == 1:
                        b = labels[i, jp, k]
                        g = u[i, jp, k] - c
                        kf = ky[i, j, k]
                    else:
                        b = labels[i, j, kp]
                        g = u[i, j, kp] - c
                        kf = kz[i, j, k]
                    if kf == 0.0:
                        continue
                    if ax == direction:
                        g += 1.0
                    q = kf * g
                    q2 = q * q
                    E[a] += 0.5 * q2 / vals[a]
                    E[b] += 0.5 * q2 / vals[b]
                    # whatever resistance the face carries beyond its two
                    # half-cells is interface (filler-matrix or contact)
                    extra = 1.0 / kf - 0.5 / vals[a] - 0.5 / vals[b]
                    if extra > 0.0:
                        e_int += q2 * extra
    return E, e_int


# =========================================================================
# preconditioner and CG
# =========================================================================
class FFTPreconditioner:
    """Exact inverse of k0 * (-Laplacian_7pt) on a periodic grid.

    zbc selects the z boundary of a film: "periodic" (FFT), "neumann" -
    insulated faces, the cosine transform (DCT-II) - or "dirichlet" - faces
    at a fixed potential half a cell beyond the last cells, the sine transform
    (DST-II); x and y stay periodic (FFT)."""

    def __init__(self, shape, k0, workers=-1, zbc="periodic"):
        self.shape = shape
        self.workers = workers
        self.zbc = zbc
        n0, n1, n2 = shape
        l0 = 4.0 * np.sin(np.pi * np.arange(n0) / n0) ** 2
        if zbc == "periodic":
            l1 = 4.0 * np.sin(np.pi * np.arange(n1) / n1) ** 2
            l2 = 4.0 * np.sin(np.pi * np.arange(n2 // 2 + 1) / n2) ** 2
        else:
            l1 = 4.0 * np.sin(np.pi * np.arange(n1 // 2 + 1) / n1) ** 2
            m = np.arange(n2) + (1 if zbc == "dirichlet" else 0)
            l2 = 4.0 * np.sin(np.pi * m / (2.0 * n2)) ** 2
        lam = k0 * (l0[:, None, None] + l1[None, :, None] + l2[None, None, :])
        singular = zbc != "dirichlet"
        if singular:
            lam[0, 0, 0] = 1.0
        inv = 1.0 / lam
        if singular:
            inv[0, 0, 0] = 0.0
        self.inv = inv

    def __call__(self, r):
        # None: the threads of the moment (a parallel-solve worker may be given
        # more cores while it solves, when other solves have finished)
        w = self.workers if self.workers is not None else _threads()
        if self.zbc == "periodic":
            R = sfft.rfftn(r, workers=w)
            R *= self.inv
            return sfft.irfftn(R, s=self.shape, workers=w)
        tr, itr = (sfft.dct, sfft.idct) if self.zbc == "neumann" else (sfft.dst, sfft.idst)
        R = tr(r, type=2, axis=2, norm="ortho", workers=w)
        R = sfft.rfftn(R, axes=(0, 1), workers=w)
        R *= np.transpose(self.inv, (0, 1, 2))
        R = sfft.irfftn(R, s=self.shape[:2], axes=(0, 1), workers=w)
        return itr(R, type=2, axis=2, norm="ortho", workers=w)


# ---- the vector work of the conjugate gradients, threaded ------------------
# The stencil (_apply) and the FFT preconditioner run on all of the job's
# threads; the vector updates between them (means, dot products, axpy) were
# single-threaded NumPy, about half the time of a large solve. Fused here, one
# pass over memory each, so that one direction uses every core of the job.
# Sums are blocked - each grid line, then each slab, then NumPy's pairwise sum
# over the slabs - so that they are as accurate as NumPy's and do not depend
# on the number of threads: the same answer on 1 or 64 cores.
@njit(parallel=True, cache=True)
def _sums3_rows(a, b, out):
    """Per slab i0: (sum a, sum a*b, sum b) into out[:, i0]."""
    n0, n1, n2 = a.shape
    for i0 in prange(n0):
        sa = 0.0
        sab = 0.0
        sb = 0.0
        for i1 in range(n1):
            la = 0.0
            lab = 0.0
            lb = 0.0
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


def _sums3(a, b):
    """(sum a, sum a*b, sum b) over two arrays of one shape."""
    out = np.empty((3, a.shape[0]))
    _sums3_rows(a, b, out)
    s = out.sum(axis=1)
    return float(s[0]), float(s[1]), float(s[2])


@njit(parallel=True, cache=True)
def _cg_step_rows(u, r, p, Ap, alpha, shift, out):
    """u += alpha p;  r -= alpha (Ap - shift);  the new |r|^2 per slab."""
    n0, n1, n2 = u.shape
    for i0 in prange(n0):
        rr = 0.0
        for i1 in range(n1):
            lr = 0.0
            for i2 in range(n2):
                u[i0, i1, i2] += alpha * p[i0, i1, i2]
                v = r[i0, i1, i2] - alpha * (Ap[i0, i1, i2] - shift)
                r[i0, i1, i2] = v
                lr += v * v
            rr += lr
        out[i0] = rr


def _cg_step(u, r, p, Ap, alpha, shift):
    """u += alpha p;  r -= alpha (Ap - shift);  returns the new |r|^2."""
    out = np.empty(u.shape[0])
    _cg_step_rows(u, r, p, Ap, float(alpha), float(shift), out)
    return float(out.sum())


@njit(parallel=True, cache=True)
def _cg_direction(p, z, shift, beta):
    """p = (z - shift) + beta p, in place."""
    n0, n1, n2 = p.shape
    for i0 in prange(n0):
        for i1 in range(n1):
            for i2 in range(n2):
                p[i0, i1, i2] = (z[i0, i1, i2] - shift) + beta * p[i0, i1, i2]


def _threads():
    """The thread count the job was given (a parallel-solve worker
    MPSIM_THREADS, the job MPSIM_JOB_CORES - its numba pool, NUMBA_NUM_THREADS,
    is sized for every core when the queue may grant more); -1 (all cores)
    would ignore the machine setting."""
    import os
    try:
        return max(1, int(os.environ.get("MPSIM_THREADS") or os.environ.get("MPSIM_JOB_CORES")
                          or os.environ.get("NUMBA_NUM_THREADS") or os.cpu_count() or 1))
    except ValueError:
        return -1


def links_prep(links, scale):
    """The links from voxel to voxel of a solve (bridges.values "edges": contacts of the network joined across the
    resin, 5.17.2) as (i, j, d (n, 3) float, g over scale), or None."""
    if links is None or not len(links["i"]):
        return None
    return (np.ascontiguousarray(links["i"], np.int64), np.ascontiguousarray(links["j"], np.int64),
            np.ascontiguousarray(links["d"], np.float64), np.asarray(links["g"], np.float64) / scale)


def links_apply(L, p, out):
    """out += the links' part of A p: g (p_i - p_j) at i, the opposite at j."""
    i, j, _, g = L
    pf, of = p.reshape(-1), out.reshape(-1)
    t = g * (pf[i] - pf[j])
    np.add.at(of, i, t)
    np.add.at(of, j, -t)


def links_load(L, direction, b):
    """b += the links' load of a unit gradient along `direction`: g d at i, the opposite at j (d: j's position less
    i's along it, in voxels)."""
    i, j, d, g = L
    bf = b.reshape(-1)
    t = g * d[:, direction]
    np.add.at(bf, i, t)
    np.add.at(bf, j, -t)


def links_flux(L, u, direction):
    """The links' flux summed along each axis (g dphi d) and their energy (g dphi^2) for the field u plus the unit
    gradient along `direction` (None: u is the whole potential)."""
    i, j, d, g = L
    uf = u.reshape(-1)
    dphi = uf[j] - uf[i] + (d[:, direction] if direction is not None else 0.0)
    return (g * dphi) @ d, float((g * dphi * dphi).sum())


def solve_direction(labels, vals, direction, rpair=None, tol=1e-7, maxiter=20000,
                    callback=None, should_stop=None, workers=None, cmask=None, rcpair=None,
                    flux_h=None, film=False, aniso=None, links=None):
    """Periodic cell problem for a unit macroscopic gradient along `direction`.

    labels : (n0,n1,n2) uint8 phase map;  vals : value per label (> 0)
    rpair  : (nlab,nlab) interfacial resistance divided by the voxel size, in
             the same units as 1/vals (m K/W for thermal), or None.
    cmask  : uint8 bit mask of particle-particle contact faces (bit 0/1/2 =
             +x/+y/+z face), with rcpair the contact resistance / voxel size.
    flux_h : voxel size [m]; when given, the cell-centred flux vector for a
             1 K (1 V) drop across the RVE is returned as "q" (float32).
    film   : the grid is a film (periodic in x and y only). Through the
             thickness (direction 2) this calls solve_film_z; in-plane the
             faces between the top and bottom layers carry nothing, so the
             two film faces are insulated.
    aniso  : anisotropic materials, or None: {"aid": int32 map of the
             anisotropic particle in each cell (-1 none), "K": (n, 3, 3)
             tensor of each such particle in the box frame, "label_axes":
             {label: (kx, ky, kz)} for a material anisotropic along the box
             axes (the matrix)} - in the units of vals. For films only
             the label_axes count (the particles' turned tensors do not).
    links  : links from voxel to voxel (bridges.values "edges": {"i", "j",
             "d", "g"}, g in the units of vals) - contacts of the network
             joined across the resin; they run on the CPU.
    Returns a dict with the effective column, the energy split, the field and
    solver statistics.
    """
    if aniso is not None and film:
        # films: a material anisotropic along the box axes (a laminate matrix)
        # counts; the turned tensors of anisotropic particles do not
        aniso = ({"label_axes": aniso["label_axes"], "aid": None, "K": np.zeros((0, 3, 3))}
                 if aniso.get("label_axes") else None)
    if film and direction == 2:
        return solve_film_z(labels, vals, rpair=rpair, tol=tol, maxiter=maxiter, callback=callback,
                            should_stop=should_stop, workers=workers, cmask=cmask, rcpair=rcpair,
                            flux_h=flux_h, label_axes=(aniso or {}).get("label_axes"), links=links)
    labels = np.ascontiguousarray(labels, dtype=np.uint8)
    vals = np.asarray(vals, dtype=np.float64)
    nlab = len(vals)
    if np.any(vals <= 0):
        raise ValueError("Property values must be positive (apply the contrast limit first)")
    # work in O(1) numbers; everything is linear, so rescale at the end
    scale = math.sqrt(float(vals.min()) * float(vals.max()))
    v = vals / scale
    rp = (np.zeros((nlab, nlab)) if rpair is None
          else np.asarray(rpair, dtype=np.float64) * scale)
    use_c = cmask is not None and rcpair is not None and float(np.max(rcpair)) > 0.0
    rc = _rc3(rcpair, nlab, scale, use_c)
    cm = np.ascontiguousarray(cmask, dtype=np.uint8) if use_c else np.zeros((1, 1, 1), np.uint8)
    shape = labels.shape
    L = links_prep(links, scale)
    turned = aniso is not None and aniso.get("aid") is not None and len(aniso.get("K", []))
    if not film and not turned and (L is not None or GPU.usable(shape) is None):
        # (5.17.0) the periodic cell of materials constant in each region: the same steps without the arrays of the
        # face conductances, about 38 bytes per voxel instead of 130 (fvcg.py)
        vx = np.stack([v, v, v])
        for li, ax in ((aniso or {}).get("label_axes") or {}).items():
            vx[:, int(li)] = np.asarray(ax, float) / scale
        return FVCG.solve(labels, vx, direction, scale, rp, rc if use_c else None, cm if use_c else None, tol=tol,
                          maxiter=maxiter, callback=callback, should_stop=should_stop, workers=workers,
                          threads=_threads, flux_h=flux_h, links=L)
    kf = [np.empty(shape) for _ in range(3)]
    aid = koff = Fx = kv = None
    if aniso is not None:
        kv = aniso_axes(labels, v, aniso, scale)
        for ax in range(3):
            _faces_v(labels, kv[ax], rp, cm, rc, use_c, ax, kf[ax])
        if aniso.get("aid") is not None and len(aniso["K"]):
            K = np.asarray(aniso["K"], float) / scale
            koff = np.ascontiguousarray(np.stack([K[:, 0, 1], K[:, 0, 2], K[:, 1, 2]], axis=1))
            if np.any(koff != 0.0):
                aid = np.ascontiguousarray(aniso["aid"], dtype=np.int32)
                Fx = np.empty((6,) + shape)
    else:
        for ax in range(3):
            _faces(labels, v, rp, cm, rc, use_c, ax, kf[ax])
    if film:
        kf[2][:, :, -1] = 0.0              # the insulated film faces
    b = np.empty(shape)
    _rhs(kf[direction], direction, b)
    if aid is not None:
        # minus the cross terms of the unit gradient alone
        _cross_flux(np.zeros(shape), aid, koff, direction, 1.0, Fx)
        _cross_gather(Fx, b, -1.0)
    if L is not None:
        links_load(L, direction, b)
    b -= b.mean()

    fpos = [k[k > 0] for k in kf]
    fmin = min(float(k.min()) for k in fpos)
    fmax = max(float(k.max()) for k in fpos)
    k0 = math.sqrt(fmin * fmax)
    # the conjugate gradients on an NVIDIA GPU when there is one (gpu_fv.py: the same steps with CuPy); the cross
    # terms of turned anisotropic particles and a film's faces stay on the CPU
    gp = None if (film or aid is not None or L is not None) else GPU.usable(shape)
    if gp is not None:
        snap = getattr(callback, "snapshot", None)
        u, it, res, converged, history, secs = GPU.cg_periodic(kf, b, k0, tol, maxiter, gp, callback=callback,
                                                               should_stop=should_stop, snap=snap)
        t0 = time.time() - secs
    else:
        M = FFTPreconditioner(shape, k0, workers=workers,
                              zbc="neumann" if film else "periodic")

        u = np.zeros(shape)
        r = b.copy()
        z = M(r)
        z -= z.mean()
        p = z.copy()
        Ap = np.empty(shape)
        rz = float(np.vdot(r, z))
        bnorm = float(np.linalg.norm(b)) or 1.0
        t0 = time.time()
        it, res = 0, 0.0
        converged = bnorm == 1.0 and float(np.linalg.norm(b)) == 0.0
        history = []
        snap = getattr(callback, "snapshot", None)          # the live view (mpsim/live.py)
        ncell = float(u.size)
        if not converged:
            for it in range(1, maxiter + 1):
                _apply(p, kf[0], kf[1], kf[2], Ap)
                if aid is not None:
                    _cross_flux(p, aid, koff, direction, 0.0, Fx)
                    _cross_gather(Fx, Ap, 1.0)
                if L is not None:
                    links_apply(L, p, Ap)
                # the mean of Ap is taken out (the periodic problem fixes it) in
                # the same passes: p.(Ap - m) = p.Ap - m sum(p)
                s_ap, s_pap, s_p = _sums3(Ap, p)
                m_ap = s_ap / ncell
                pAp = s_pap - m_ap * s_p
                if pAp <= 0:
                    break
                alpha = rz / pAp
                res = math.sqrt(max(_cg_step(u, r, p, Ap, alpha, m_ap), 0.0)) / bnorm
                if it % 5 == 0 or it == 1:
                    history.append((it, res))
                if res < tol:
                    converged = True
                    break
                if callback is not None and it % 10 == 0:
                    callback(it, res)
                    if snap is not None:
                        snap(u, it, res)
                if should_stop is not None and it % 25 == 0 and should_stop():
                    raise InterruptedError
                z = M(r)
                s_z, s_rz, s_r = _sums3(z, r)
                m_z = s_z / ncell
                rz_new = s_rz - m_z * s_r
                _cg_direction(p, z, m_z, rz_new / rz)
                rz = rz_new
    u -= u.mean()
    if snap is not None:
        snap(u, it, res, True)

    col = np.array([_mean_flux(u, kf[ax], ax, 1.0 if ax == direction else 0.0)
                    for ax in range(3)]) * scale
    if kv is not None:
        E, e_int = _energy_v(u, kf[0], kf[1], kf[2], labels, kv[0], kv[1], kv[2], direction, nlab)
        del kv
        if aid is not None:
            # the cross terms' share of the mean flux and of the energy
            _cross_flux(u, aid, koff, direction, 1.0, Fx)
            col += np.array([float(Fx[2 * ax].sum() + Fx[2 * ax + 1].sum()) for ax in range(3)]) / u.size * scale
            E = E + _cross_energy(u, aid, Fx, labels, direction, nlab)
    else:
        E, e_int = _energy(u, kf[0], kf[1], kf[2], labels, v, direction, nlab)
    if L is not None:
        # the links' flux and energy (their dissipation counts with the interfaces)
        fl, el = links_flux(L, u, direction)
        col += fl / u.size * scale
        e_int += el
    q = None
    if flux_h is not None:
        # face flux k_f (du + unit gradient) averaged onto the cells; the RVE
        # drop is n voxel-gradients, so one voxel carries 1/n of 1 K
        n = labels.shape[direction]
        q = np.empty(shape + (3,), np.float32)
        for ax in range(3):
            g = np.roll(u, -1, axis=ax) - u
            if ax == direction:
                g += 1.0
            qf = kf[ax] * g
            q[..., ax] = -0.5 * (qf + np.roll(qf, 1, axis=ax)) * (scale / (n * flux_h))
            if aid is not None:
                q[..., ax] -= (Fx[2 * ax] + Fx[2 * ax + 1]) * (scale / (n * flux_h))
            del g, qf
    ncell = float(labels.size)
    E_total = (float(E.sum()) + e_int) / ncell            # = k_eff/scale
    energy_gap = abs(E_total - col[direction] / scale) / max(abs(col[direction] / scale), 1e-300)
    return {
        "column": col,
        "k_eff": float(col[direction]),
        "energy_frac": (E / max(E.sum() + e_int, 1e-300)).tolist(),
        "energy_frac_interface": float(e_int / max(E.sum() + e_int, 1e-300)),
        "hill_mandel_gap": float(energy_gap),
        "iterations": it, "residual": res, "converged": bool(converged),
        "seconds": time.time() - t0, "history": history,
        "device": ("cpu" if gp is None else "gpu" if gp is not np else "gpu-path on numpy"),
        "u": u, "q": q,
    }


@njit(parallel=True, cache=True, fastmath=True)
def _apply_film_z(u, kx, ky, kz, gb, gt, out):
    """The operator with the z faces of the film cut and each face tied to its
    plate through the half cell next to it (conductance gb, gt)."""
    _apply(u, kx, ky, kz, out)
    n0, n1, n2 = u.shape
    for i0 in prange(n0):
        i = np.int64(i0)
        for j in range(n1):
            out[i, j, 0] += gb[i, j] * u[i, j, 0]
            out[i, j, n2 - 1] += gt[i, j] * u[i, j, n2 - 1]


def solve_film_z(labels, vals, rpair=None, tol=1e-7, maxiter=20000, callback=None, should_stop=None,
                 workers=None, cmask=None, rcpair=None, flux_h=None, label_axes=None, kvox=None, source=None,
                 h_m=None, t_bottom=1.0, t_top=0.0, keep_faces=False, x0=None, links=None):
    """Through-thickness conduction of a film between two plates.

    x and y are periodic; the bottom face is held at 1, the top face at 0
    (a plate at each face, touching every cell of the layer next to it through
    that half cell). k_zz = (heat through the film per area) x thickness, for a
    unit drop across the film; the column also gives the x and y flux the
    drop drives. The potential itself is solved for (no periodic split), so
    "u" is the full field, 1 at the bottom face and 0 at the top.
    label_axes: {label: (kx, ky, kz)} of materials anisotropic along the box
    axes (a laminate matrix such as FR-4), in the units of vals.
    kvox: a value per voxel (isotropic) in place of the label's - a
    conductivity that depends on the local temperature; vals then only set
    the scale (and the size of the tables). Three arrays: the voxel's value
    along x, y and z (a gap voxel's along its axis, 5.17.2). source: heat (or current) generated per volume in each voxel,
    W/m^3, with h_m the voxel edge in m. t_bottom, t_top: the plates' values
    (a temperature or a potential); the field returned is absolute.
    keep_faces: also return the face conductances (W/K per voxel edge, kf x h)
    and the plates' half-cell conductances, for the dissipation of a field.
    x0: a first guess of the field (the solution of a nearby problem, such
    as the previous pass of a coupled iteration).
    links: links from voxel to voxel (solve_direction's), added to the
    operator; their energy counts with the interfaces.
    """
    labels = np.ascontiguousarray(labels, dtype=np.uint8)
    vals = np.asarray(vals, dtype=np.float64)
    nlab = len(vals)
    if np.any(vals <= 0):
        raise ValueError("Property values must be positive (apply the contrast limit first)")
    scale = math.sqrt(float(vals.min()) * float(vals.max()))
    v = vals / scale
    rp = (np.zeros((nlab, nlab)) if rpair is None
          else np.asarray(rpair, dtype=np.float64) * scale)
    use_c = cmask is not None and rcpair is not None and float(np.max(rcpair)) > 0.0
    rc = _rc3(rcpair, nlab, scale, use_c)
    cm = np.ascontiguousarray(cmask, dtype=np.uint8) if use_c else np.zeros((1, 1, 1), np.uint8)
    shape = labels.shape
    n0, n1, n2 = shape
    kf = [np.empty(shape) for _ in range(3)]
    if kvox is not None:
        if isinstance(kvox, (list, tuple)):
            kv = [np.ascontiguousarray(np.asarray(k_, dtype=np.float64) / scale) for k_ in kvox]
        else:
            kv1 = np.ascontiguousarray(np.asarray(kvox, dtype=np.float64) / scale)
            kv = [kv1, kv1, kv1]
        for ax in range(3):
            _faces_v(labels, kv[ax], rp, cm, rc, use_c, ax, kf[ax])
        kz = kv[2]
    elif label_axes:
        kv = aniso_axes(labels, v, {"label_axes": label_axes}, scale)
        for ax in range(3):
            _faces_v(labels, kv[ax], rp, cm, rc, use_c, ax, kf[ax])
        kz = kv[2]
    else:
        for ax in range(3):
            _faces(labels, v, rp, cm, rc, use_c, ax, kf[ax])
        kz = v[labels]
    kf[2][:, :, -1] = 0.0
    gb = 2.0 * kz[:, :, 0]                 # half a cell between the plate and the first layer
    gt = 2.0 * kz[:, :, -1]
    b = np.zeros(shape)
    b[:, :, 0] = gb * float(t_bottom)      # the plates' values (1 and 0 for a unit drop)
    b[:, :, -1] += gt * float(t_top)
    if source is not None:
        # sum_faces k (u_i - u_j) = S h^2 (scaled by the conductivity scale)
        b += np.asarray(source, dtype=np.float64) * (float(h_m) ** 2 / scale)

    fpos = [k[k > 0] for k in kf]
    k0 = math.sqrt(min(float(k.min()) for k in fpos) * max(float(k.max()) for k in fpos))
    M = FFTPreconditioner(shape, k0, workers=workers, zbc="dirichlet")
    L = links_prep(links, scale)
    # a good start: the given guess, or the constant-coefficient solution
    u = np.array(x0, dtype=np.float64, copy=True) if x0 is not None else M(b)
    Ap = np.empty(shape)
    _apply_film_z(u, kf[0], kf[1], kf[2], gb, gt, Ap)
    if L is not None:
        links_apply(L, u, Ap)
    r = b - Ap
    z = M(r)
    p = z.copy()
    rz = float(np.vdot(r, z))
    bnorm = float(np.linalg.norm(b)) or 1.0
    t0 = time.time()
    it, res = 0, float(np.linalg.norm(r)) / bnorm
    converged = res < tol
    history = []
    while not converged and it < maxiter:
        it += 1
        _apply_film_z(p, kf[0], kf[1], kf[2], gb, gt, Ap)
        if L is not None:
            links_apply(L, p, Ap)
        pAp = _sums3(p, Ap)[1]
        if pAp <= 0:
            break
        alpha = rz / pAp
        res = math.sqrt(max(_cg_step(u, r, p, Ap, alpha, 0.0), 0.0)) / bnorm
        if it % 5 == 0 or it == 1:
            history.append((it, res))
        if res < tol:
            converged = True
            break
        if callback is not None and it % 10 == 0:
            callback(it, res)
            if getattr(callback, "snapshot", None) is not None:
                callback.snapshot(u, it, res)
        if should_stop is not None and it % 25 == 0 and should_stop():
            raise InterruptedError
        z = M(r)
        rz_new = _sums3(r, z)[1]
        _cg_direction(p, z, 0.0, rz_new / rz)
        rz = rz_new

    if source is not None or kvox is not None or keep_faces or t_bottom != 1.0 or t_top != 0.0:
        # a general load: the field and the heat through each plate
        out = {"u": u, "iterations": it, "residual": res, "converged": bool(converged),
               "seconds": time.time() - t0, "history": history, "absolute_potential": True,
               # heat (or current) into each plate per area, W/m^2 (A/m^2) with h_m
               "q_bottom": float(np.sum(gb * (u[:, :, 0] - float(t_bottom)))) * scale / (n0 * n1) / float(h_m or 1.0),
               "q_top": float(np.sum(gt * (u[:, :, -1] - float(t_top)))) * scale / (n0 * n1) / float(h_m or 1.0)}
        if keep_faces:
            out["faces"] = [k * scale for k in kf]
            out["gb"], out["gt"] = gb * scale, gt * scale
        return out
    # flux through each z plane (all equal at convergence); the bottom plate's is used
    q_bottom = float(np.sum(gb * (1.0 - u[:, :, 0]))) / (n0 * n1)
    q_top = float(np.sum(gt * u[:, :, -1])) / (n0 * n1)
    kzz = q_bottom * n2
    # x and y flux driven by the drop (the off-diagonal terms), per unit gradient
    qx = -float(np.mean(kf[0] * (np.roll(u, -1, axis=0) - u))) * n2
    qy = -float(np.mean(kf[1] * (np.roll(u, -1, axis=1) - u))) * n2
    el = 0.0
    if L is not None:
        fl, el = links_flux(L, u, None)
        qx -= float(fl[0]) / u.size * n2
        qy -= float(fl[1]) / u.size * n2
    col = np.array([qx, qy, kzz]) * scale
    # energy by phase: the dissipation q^2 / k of every face, split between its
    # two half cells, plus the half cells next to the plates
    E = np.zeros(nlab)
    e_int = 0.0
    for ax in range(3):
        g = np.roll(u, -1, axis=ax) - u
        q = kf[ax] * g
        a_lab = labels
        b_lab = np.roll(labels, -1, axis=ax)
        live = kf[ax] > 0
        q2 = (q * q)[live]
        la, lb = a_lab[live], b_lab[live]
        E += np.bincount(la, weights=0.5 * q2 / v[la], minlength=nlab)
        E += np.bincount(lb, weights=0.5 * q2 / v[lb], minlength=nlab)
        extra = (1.0 / kf[ax][live]) - 0.5 / v[la] - 0.5 / v[lb]
        e_int += float(np.sum(q2 * np.maximum(extra, 0.0)))
    e_int += el
    qb = gb * (1.0 - u[:, :, 0])
    qt = gt * u[:, :, -1]
    E += np.bincount(labels[:, :, 0].ravel(), weights=(qb * qb / gb).ravel(), minlength=nlab)
    E += np.bincount(labels[:, :, -1].ravel(), weights=(qt * qt / gt).ravel(), minlength=nlab)
    # a unit drop over the film: total dissipation = k_zz / n2 per cell area
    E_total = (float(E.sum()) + e_int) / (n0 * n1)
    energy_gap = abs(E_total - q_bottom) / max(abs(q_bottom), 1e-300)
    q = None
    if flux_h is not None:
        # cell-centred flux for 1 K across the film, W/m^2 (V/m x S/m ...)
        q = np.empty(shape + (3,), np.float32)
        for ax in range(2):
            qf = -kf[ax] * (np.roll(u, -1, axis=ax) - u)
            q[..., ax] = 0.5 * (qf + np.roll(qf, 1, axis=ax)) * (scale / flux_h)
        fz = kf[2] * (u - np.roll(u, -1, axis=2))        # flux across each +z face
        below = np.concatenate([qb[:, :, None], fz[:, :, :-1]], axis=2)
        above = np.concatenate([fz[:, :, :-1], qt[:, :, None]], axis=2)
        q[..., 2] = 0.5 * (below + above) * (scale / flux_h)
    return {
        "column": col,
        "k_eff": float(col[2]),
        "energy_frac": (E / max(E.sum() + e_int, 1e-300)).tolist(),
        "energy_frac_interface": float(e_int / max(E.sum() + e_int, 1e-300)),
        "hill_mandel_gap": float(energy_gap),
        "plate_balance": abs(q_top - q_bottom) / max(abs(q_bottom), 1e-300),
        "iterations": it, "residual": res, "converged": bool(converged),
        "seconds": time.time() - t0, "history": history,
        "u": u, "q": q, "absolute_potential": True,
        **({"faces": [k * scale for k in kf], "gb": gb * scale, "gt": gt * scale} if keep_faces else {}),
    }


# =========================================================================
# percolation (periodic)
# =========================================================================
def wrapping_axes(mask, links=None):
    """Does a 6-connected cluster of `mask` wrap around the periodic cell?

    Returns [wrap_x, wrap_y, wrap_z]. Labels are computed without periodicity
    and then glued across the three periodic faces with union-find that tracks
    each cluster's offset in cell periods; a cycle whose net offset is non-zero
    along an axis is an infinite (percolating) cluster along that axis.
    links: (i, j, s) links from voxel to voxel that join clusters too - flat
    indices of two voxels of the mask and the periods j's joined image lies
    off (bridges, contacts of the network across the resin).
    """
    mask = np.asarray(mask, bool)
    lab, n = ndimage.label(mask)
    wraps = [False, False, False]
    if n == 0:
        return wraps
    parent = np.arange(n + 1)
    offset = np.zeros((n + 1, 3), np.int64)

    def find(x):
        path = []
        while parent[x] != x:
            path.append(x)
            x = parent[x]
        root = x
        acc = np.zeros(3, np.int64)
        for node in reversed(path):
            acc = acc + offset[node]
            offset[node] = acc
            parent[node] = root
        return root

    for ax in range(3):
        hi = np.take(lab, lab.shape[ax] - 1, axis=ax)
        lo = np.take(lab, 0, axis=ax)
        m = (hi > 0) & (lo > 0)
        if not m.any():
            continue
        pairs = np.unique(np.stack([hi[m], lo[m]], axis=1), axis=0)
        e = np.zeros(3, np.int64)
        e[ax] = 1
        for p, q in pairs:
            rp = find(p)
            rq = find(q)
            op = offset[p] if p != rp else np.zeros(3, np.int64)
            oq = offset[q] if q != rq else np.zeros(3, np.int64)
            if rp == rq:
                d = op + e - oq
                for k in range(3):
                    if d[k] != 0:
                        wraps[k] = True
            else:
                parent[rq] = rp
                offset[rq] = op + e - oq
    if links is not None and len(links[0]):
        lf = lab.reshape(-1)
        li, lj = lf[np.asarray(links[0], np.int64)], lf[np.asarray(links[1], np.int64)]
        ok = (li > 0) & (lj > 0)
        seen = set()
        for p, q, e in zip(li[ok], lj[ok], np.asarray(links[2], np.int64)[ok]):
            key = (int(p), int(q), int(e[0]), int(e[1]), int(e[2]))
            if key in seen:
                continue
            seen.add(key)
            rp = find(p)
            rq = find(q)
            op = offset[p] if p != rp else np.zeros(3, np.int64)
            oq = offset[q] if q != rq else np.zeros(3, np.int64)
            if rp == rq:
                d = op + e - oq
                for k in range(3):
                    if d[k] != 0:
                        wraps[k] = True
            else:
                parent[rq] = rp
                offset[rq] = op + e - oq
    return wraps


def spans_z(mask, links=None):
    """Does a 6-connected cluster of `mask` join the two faces of a film (z =
    0 and z = nz - 1)? x and y are periodic (clusters cut by those faces are
    one); z is not, so a film's conductor percolates through its thickness
    when it reaches from face to face - the periodic wrap of wrapping_axes
    asks for a cluster that continues through the z faces into its own image,
    which a film's particles never do."""
    mask = np.asarray(mask, bool)
    lab, n = ndimage.label(mask)
    if n == 0:
        return False
    parent = np.arange(n + 1)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for ax in (0, 1):
        hi = np.take(lab, lab.shape[ax] - 1, axis=ax)
        lo = np.take(lab, 0, axis=ax)
        m = (hi > 0) & (lo > 0)
        for p, q in np.unique(np.stack([hi[m], lo[m]], axis=1), axis=0) if m.any() else ():
            rp, rq = find(p), find(q)
            if rp != rq:
                parent[rp] = rq
    if links is not None and len(links[0]):
        lf = lab.reshape(-1)
        li, lj = lf[np.asarray(links[0], np.int64)], lf[np.asarray(links[1], np.int64)]
        for p, q in {(int(a), int(b)) for a, b in zip(li, lj) if a > 0 and b > 0}:
            rp, rq = find(p), find(q)
            if rp != rq:
                parent[rp] = rq
    bottom = {find(int(v)) for v in np.unique(lab[:, :, 0]) if v > 0}
    top = {find(int(v)) for v in np.unique(lab[:, :, -1]) if v > 0}
    return bool(bottom & top)


def contrast_policy(labels, vals, direction, cap, wraps_cache, film=False):
    """Limit the value contrast so CG converges, choosing the side that keeps
    the answer exact in the limit.

    If the high-value phases percolate along `direction`, the network carries
    the flux and the low values are raised to max/cap (their contribution is
    ~1/cap relative). Otherwise the low phase is continuous and the high values
    are lowered to min*cap - the perfectly-conducting-inclusion limit, which
    the true answer has already saturated to. Through a film (`film`, z) the
    high phase percolates when it joins the two faces (spans_z).
    """
    vals = np.asarray(vals, dtype=float).copy()
    vmax = float(vals.max())
    floor = vmax * 1e-30
    vals = np.maximum(vals, floor)
    vmin = float(vals.min())
    if vmax / vmin <= cap:
        return vals, "none"
    key = "wraps"
    if key not in wraps_cache:
        high = np.nonzero(vals >= vmax / 1e3)[0]
        hm = np.isin(labels, high)
        wr = wrapping_axes(hm)
        if film:
            wr[2] = spans_z(hm)
        wraps_cache[key] = wr
    if wraps_cache[key][direction]:
        return np.maximum(vals, vmax / cap), "network"
    return np.minimum(vals, vmin * cap), "dispersed"


def percolating_mask(mask):
    """Voxels of `mask` that belong to a cluster wrapping the periodic cell.

    Flow and diffusion can only use open porosity: a closed cavity (the core of
    a hollow particle, an isolated pore) carries no net transport but a Stokes
    solver still returns a recirculating field inside it. Same union-find with
    period offsets as `wrapping_axes`, but it remembers which clusters wrap.
    """
    mask = np.asarray(mask, bool)
    lab, n = ndimage.label(mask)
    if n == 0:
        return np.zeros(mask.shape, bool)
    parent = np.arange(n + 1)
    offset = np.zeros((n + 1, 3), np.int64)

    def find(x):
        path = []
        while parent[x] != x:
            path.append(x)
            x = parent[x]
        root = x
        acc = np.zeros(3, np.int64)
        for node in reversed(path):
            acc = acc + offset[node]
            offset[node] = acc
            parent[node] = root
        return root

    wrapping = []
    for ax in range(3):
        hi = np.take(lab, lab.shape[ax] - 1, axis=ax)
        lo = np.take(lab, 0, axis=ax)
        m = (hi > 0) & (lo > 0)
        if not m.any():
            continue
        e = np.zeros(3, np.int64)
        e[ax] = 1
        for p, q in np.unique(np.stack([hi[m], lo[m]], axis=1), axis=0):
            rp, rq = find(p), find(q)
            op = offset[p] if p != rp else np.zeros(3, np.int64)
            oq = offset[q] if q != rq else np.zeros(3, np.int64)
            if rp == rq:
                if np.any(op + e - oq != 0):
                    wrapping.append(rp)
            else:
                parent[rq] = rp
                offset[rq] = op + e - oq
    if not wrapping:
        return np.zeros(mask.shape, bool)
    roots = np.array([find(i) for i in range(n + 1)])
    keep = np.zeros(n + 1, bool)
    keep[np.unique([find(r) for r in wrapping])] = True
    keep[0] = False
    return keep[roots][lab]
