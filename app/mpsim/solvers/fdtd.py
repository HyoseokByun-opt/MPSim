"""A slab of voxels in a plane wave with Maxwell's equations in the time domain: the EMI analysis's full-wave check (5.18.0).

Yee's scheme (IEEE Trans. Antennas Propag. 14 (1966) 302-307, doi:10.1109/TAP.1966.1138693) for one RVE slab, on an NVIDIA
GPU or on all cores of the CPU:

* one voxel is one cell inside the slab, the cells grow outside it; leapfrog in time at 0.99 of the Courant limit, in single
  precision as openEMS;
* an edge's permittivity and conductivity are the means over the four cells around it by their share of its dual face, a
  face's permeability is the series mean of the two cells its normal passes through;
* perfectly conducting walls at x = 0, L and magnetic walls at y = 0, L (the RVE mirrored; E along x), G. Mur's first-order
  absorbing planes at both ends of z (IEEE Trans. Electromagn. Compat. 23 (1981) 377-382, doi:10.1109/TEMC.1981.303970),
  exact for the plane wave at normal incidence that is left there;
* a soft Gaussian source on a plane before the slab, the voltage across the cell recorded before and behind it. The
  incident wave - the same mesh without the slab, where the wave depends on z and t alone - is a line of cells.

On the CPU the planes across the wave are advanced several time steps at once: blocks of planes as trapezoids, handed to the
threads as they come free, then the wedges between them; the electric rows of a plane and the magnetic rows of the plane
before it in one pass. The values do not depend on the blocks (each cell's update is the same), so the number of steps at
once is chosen by the clock during the run. On an 80^3 RVE (1.6 million cells) a 14-core laptop updates some 900 million
cells a second, four times openEMS there. The GPU has the same scheme in Taichi kernels; before its first use a small
structure must give the CPU's voltages (self_check).

run() gives the voltages at the wanted frequencies as openEMS's probes do; fullwave.check makes S21 and S11 of them. The
self-test compares it with the exact transmission of a homogeneous slab and with openEMS on structures.

MPSIM_FDTD: "auto" (the GPU when one answers, else the CPU), "cpu", "taichi" (the GPU's kernels on the CPU, for the
self-test).
"""
# (no "from __future__ import annotations": Taichi reads the kernels' type annotations as objects)
import math
import os
import time

import numpy as np
from numba import njit, prange

C0 = 299792458.0
EPS0 = 8.8541878128e-12
MU0 = 1.0 / (EPS0 * C0 * C0)
GPU_MIN = 300_000               # cells: below, the CPU is done before the kernels have compiled
CHECK_TOL = 1e-5                # the GPU's voltages against the CPU's, of the largest (single precision)
_KERN = {"prog": None}
_STATE = {"checked": None, "why": ""}


def mesh(shape, h_um, gap_um):
    """(z lines in um, the line numbers of the slab's first and last face, of the source and of the two probes): the slab at
    0 .. n2 h, cells growing by 1.3 up to four voxels outside it (fullwave.write_model)."""
    T = shape[2] * h_um
    up, dz = [T], h_um
    while up[-1] < T + 2.0 * gap_um:
        dz = min(dz * 1.3, 4.0 * h_um)
        up.append(up[-1] + dz)
    dn, dz = [0.0], h_um
    while dn[-1] > -3.0 * gap_um:
        dz = min(dz * 1.3, 4.0 * h_um)
        dn.append(dn[-1] - dz)
    z = np.concatenate([dn[::-1], np.arange(1, shape[2]) * h_um, up])
    k0 = len(dn) - 1
    at = lambda v: int(np.argmin(np.abs(z - v)))                                   # noqa: E731
    return z, k0, k0 + shape[2], at(-2.0 * gap_um), at(-gap_um), at(T + gap_um)


def _coefficients(labels, props, dz_out, h, dt):
    """Ca, Cb of the three edge fields and Db of the three face fields (None where every cell is non-magnetic) of the slab's
    n2 + 1 planes of nodes and n2 of cells, arrays (planes, y, x) of the fields' full size; dz_out: the lengths of the cells
    outside its two faces. E = Ca E + Cb curl H, H = H - Db curl E, lengths in m."""
    n0, n1, n2 = labels.shape
    lab = np.ascontiguousarray(np.moveaxis(labels, 2, 0).transpose(0, 2, 1))          # (z, y, x)
    air = len(props["eps"])
    val = {q: np.append(np.asarray(props[q], np.float32), np.float32(0.0 if q == "sig" else 1.0))
           for q in ("eps", "sig", "mu")}
    cells = np.full((n2 + 2, n1, n0), air, np.int64)
    cells[1:-1] = lab
    # the lower cell's share of the dual cell at the nodes 0 .. n2
    w = np.full(n2 + 1, 0.5, np.float32)
    w[0], w[-1] = dz_out[0] / (dz_out[0] + h), h / (h + dz_out[1])
    w = w[:, None, None]

    def z_mean(q):                                   # cells -> the n2 + 1 nodes of the slab
        return q[:-1] * w + q[1:] * (1.0 - w)

    def in_plane(q, ax):                             # cells -> nodes along an axis, the wall's cell alone at a wall
        p = np.pad(q, [(1, 1) if a == ax else (0, 0) for a in range(3)], mode="edge")
        lo = np.take(p, np.arange(p.shape[ax] - 1), axis=ax)
        return 0.5 * (lo + np.take(p, np.arange(1, p.shape[ax]), axis=ax))

    def full(q):
        out = np.zeros((q.shape[0], n1 + 1, n0 + 1), np.float32)
        out[:, :q.shape[1], :q.shape[2]] = q
        return out
    eps, sig = val["eps"][cells], val["sig"][cells]
    ez, sz = z_mean(eps), z_mean(sig)
    mean = {0: (in_plane(ez, 1), in_plane(sz, 1)), 1: (in_plane(ez, 2), in_plane(sz, 2)),
            2: (in_plane(in_plane(eps[1:-1], 1), 2), in_plane(in_plane(sig[1:-1], 1), 2))}
    Ca, Cb = [], []
    for ax in range(3):
        e, s = mean[ax][0] * EPS0, mean[ax][1]
        t = 0.5 * dt * s / e
        Ca.append(full((1.0 - t) / (1.0 + t)))
        Cb.append(full(dt / e / (1.0 + t)))
    Db = None
    if np.any(val["mu"] != 1.0):
        r = 1.0 / val["mu"][cells]
        f = dt / MU0
        Db = [full(f * in_plane(r[1:-1], 2)), full(f * in_plane(r[1:-1], 1)), full(f * z_mean(r))]
    return Ca, Cb, Db


# ---- the CPU: planes across the wave, several time steps at once ----

_U, _F = np.uint64, np.float32


@njit(inline="always")
def _wall(j, n1, r, R):
    """The rows whose difference across the edge row j is taken and their factors: at a magnetic wall 2 H, 0 beyond it."""
    if j == 0:
        return r, r, _F(2.0), _F(0.0)
    if j == n1:
        return r - R, r - R, _F(0.0), _F(2.0)
    return r, r - R, _F(1.0), _F(1.0)


@njit(fastmath=True, cache=True)
def _planes(k, do_e, do_h, n0, n1, nz, ka, kb, Ex, Ey, Ez, Hx, Hy, Hz, Ax, Ay, Az, Bx, By, Bz, Dx, Dy, Dz, mag, idz,
            idd, be, db, m0, m1, ks, src, ki, ko, jm, half, rec, q):
    """E of plane k from H, then H of plane k-1. be, db, B, D: over the voxel; idz, idd: the voxel over the cell."""
    R, M, one, Z = _U(n0 + 1), _U(n1 + 1), _U(1), _U(0)
    P = R * M
    N0 = _U(n0)
    o = _U(k) * P
    inner = do_e and 0 < k < nz
    ez = do_e and k < nz
    slab, slabz = ka <= k < kb, ka <= k < kb - 1
    c = _U(k - ka) * P if slab else Z
    end = 1 if k == 1 else 2 if k == nz - 1 else 0
    w = idd[k]
    # the H plane k - 1
    p = o - P if k > 0 else Z
    wh = idz[k - 1] if k > 0 else _F(0.0)
    node = mag and ka <= k - 1 < kb
    cell = mag and ka <= k - 1 < kb - 1
    ch = _U(k - 1 - ka) * P if node else Z
    for j in range(n1 + 1):
        J = _U(j) * R
        r = o + J
        t = c + J
        if inner:
            a1, a0, c1, c0 = _wall(j, n1, r, R)
            if slab:
                if 0 < j < n1:
                    for i in range(Z, N0):
                        Ex[r + i] = Ax[t + i] * Ex[r + i] + Bx[t + i] * ((Hz[r + i] - Hz[r - R + i])
                                                                                  - (Hy[r + i] - Hy[r - P + i]) * w)
                else:
                    for i in range(Z, N0):
                        Ex[r + i] = Ax[t + i] * Ex[r + i] + Bx[t + i] * ((c1 * Hz[a1 + i] - c0 * Hz[a0 + i])
                                                                                  - (Hy[r + i] - Hy[r - P + i]) * w)
                if j < n1:
                    for i in range(one, N0):
                        Ey[r + i] = Ay[t + i] * Ey[r + i] + By[t + i] * ((Hx[r + i] - Hx[r - P + i]) * w
                                                                                  - (Hz[r + i] - Hz[r + i - one]))
            elif end:
                e = r - P if end == 1 else r + P
                m = m0 if end == 1 else m1
                for i in range(Z, N0):
                    old = Ex[r + i]
                    new = old + be * ((c1 * Hz[a1 + i] - c0 * Hz[a0 + i]) - (Hy[r + i] - Hy[r - P + i]) * w)
                    Ex[r + i] = new
                    Ex[e + i] = old + m * (new - Ex[e + i])
                if j < n1:
                    for i in range(one, N0):
                        old = Ey[r + i]
                        new = old + be * ((Hx[r + i] - Hx[r - P + i]) * w - (Hz[r + i] - Hz[r + i - one]))
                        Ey[r + i] = new
                        Ey[e + i] = old + m * (new - Ey[e + i])
            else:
                if 0 < j < n1:
                    for i in range(Z, N0):
                        Ex[r + i] += be * ((Hz[r + i] - Hz[r - R + i]) - (Hy[r + i] - Hy[r - P + i]) * w)
                else:
                    for i in range(Z, N0):
                        Ex[r + i] += be * ((c1 * Hz[a1 + i] - c0 * Hz[a0 + i]) - (Hy[r + i] - Hy[r - P + i]) * w)
                if j < n1:
                    for i in range(one, N0):
                        Ey[r + i] += be * ((Hx[r + i] - Hx[r - P + i]) * w - (Hz[r + i] - Hz[r + i - one]))
            if k == ks:
                for i in range(Z, N0):
                    Ex[r + i] += src
        if ez:
            a1, a0, c1, c0 = _wall(j, n1, r, R)
            if slabz:
                if 0 < j < n1:
                    for i in range(one, N0):
                        Ez[r + i] = Az[t + i] * Ez[r + i] + Bz[t + i] * ((Hy[r + i] - Hy[r + i - one])
                                                                                  - (Hx[r + i] - Hx[r - R + i]))
                else:
                    for i in range(one, N0):
                        Ez[r + i] = Az[t + i] * Ez[r + i] + Bz[t + i] * ((Hy[r + i] - Hy[r + i - one])
                                                                                  - (c1 * Hx[a1 + i] - c0 * Hx[a0 + i]))
            elif 0 < j < n1:
                for i in range(one, N0):
                    Ez[r + i] += be * ((Hy[r + i] - Hy[r + i - one]) - (Hx[r + i] - Hx[r - R + i]))
            else:
                for i in range(one, N0):
                    Ez[r + i] += be * ((Hy[r + i] - Hy[r + i - one]) - (c1 * Hx[a1 + i] - c0 * Hx[a0 + i]))
        if do_h:
            r = p + J
            t = ch + J
            if j < n1:
                if cell:
                    for i in range(Z, N0 + one):
                        Hx[r + i] -= Dx[t + i] * ((Ez[r + R + i] - Ez[r + i]) - (Ey[r + P + i] - Ey[r + i]) * wh)
                else:
                    for i in range(Z, N0 + one):
                        Hx[r + i] -= db * ((Ez[r + R + i] - Ez[r + i]) - (Ey[r + P + i] - Ey[r + i]) * wh)
            if cell:
                for i in range(Z, N0):
                    Hy[r + i] -= Dy[t + i] * ((Ex[r + P + i] - Ex[r + i]) * wh - (Ez[r + i + one] - Ez[r + i]))
            else:
                for i in range(Z, N0):
                    Hy[r + i] -= db * ((Ex[r + P + i] - Ex[r + i]) * wh - (Ez[r + i + one] - Ez[r + i]))
            if j < n1 and k > 1:
                if node:
                    for i in range(Z, N0):
                        Hz[r + i] -= Dz[t + i] * ((Ey[r + i + one] - Ey[r + i]) - (Ex[r + R + i] - Ex[r + i]))
                else:
                    for i in range(Z, N0):
                        Hz[r + i] -= db * ((Ey[r + i + one] - Ey[r + i]) - (Ex[r + R + i] - Ex[r + i]))
    if inner and (k == ki or k == ko):
        r = o + _U(jm) * R
        s = 0.0
        for i in range(Z, N0):
            s += Ex[r + i] if half == 0 else _F(0.5) * (Ex[r + i] + Ex[r + R + i])
        rec[q, 0 if k == ki else 1] = s


@njit(parallel=True, fastmath=True, cache=True)
def _steps(n0, n1, nz, ka, kb, Ex, Ey, Ez, Hx, Hy, Hz, Ax, Ay, Az, Bx, By, Bz, Dx, Dy, Dz, mag, idz, idd, be, db, m0, m1,
           ks, sig, ki, ko, jm, half, rec, cut, T):
    """len(sig) time steps, T at a time; cut: the first plane of every block (and nz + 1), each at least 2 T planes. With E
    of a plane needing the H of the plane before it and H the E of the plane after it, a block's planes shrink by one on both
    sides per step (first loop); the wedges left between the blocks grow by as much (second loop)."""
    nb = len(cut) - 1
    for q0 in range(0, len(sig), T):
        S = min(T, len(sig) - q0)
        for b in prange(nb):
            lo, hi = cut[b], cut[b + 1]
            for h in range(lo, hi + S):
                for s in range(S):
                    k = h - s
                    e0 = 0 if b == 0 else lo + s
                    e1 = hi if b == nb - 1 else hi - s
                    h1 = hi - 1 if b == nb - 1 else hi - s - 1
                    de, dh = e0 <= k < e1, e0 <= k - 1 < h1
                    if de or dh:
                        _planes(k, de, dh, n0, n1, nz, ka, kb, Ex, Ey, Ez, Hx, Hy, Hz, Ax, Ay, Az, Bx, By, Bz, Dx, Dy, Dz, mag,
                                idz, idd, be, db, m0, m1, ks, sig[q0 + s], ki, ko, jm, half, rec, q0 + s)
        for b in prange(1, nb):
            c = cut[b]
            for s in range(S):
                for k in range(c - s, c + s + 1):
                    _planes(k, k < c + s, True, n0, n1, nz, ka, kb, Ex, Ey, Ez, Hx, Hy, Hz, Ax, Ay, Az, Bx, By, Bz, Dx, Dy, Dz,
                            mag, idz, idd, be, db, m0, m1, ks, sig[q0 + s], ki, ko, jm, half, rec, q0 + s)


def _cuts(planes, threads):
    """The ways to advance the planes, tried by the clock: (steps at once, the first plane of every block and the end)."""
    out = []
    for T in (2, 4, 1, 3):
        nb = 1 if threads == 1 else max(1, min(planes // (2 * T), 3 * threads))
        out.append((T, np.linspace(0, planes, nb + 1).round().astype(np.int64)))
    return out


@njit(parallel=True, fastmath=True, cache=True)
def _energy(Ex, Hy, dz, P):
    """The energy of the wave's own two components, up to a factor (eps0 E^2 + mu0 H^2 over the volume)."""
    s = 0.0
    for k in prange(len(dz)):
        a = 0.0
        for i in range(k * P, (k + 1) * P):
            a += Ex[i] * Ex[i] + np.float32(141925.7) * Hy[i] * Hy[i]                 # mu0 / eps0
        s += a * dz[k]
    return s


# ---- the GPU ----

def _kernels():
    import taichi as ti
    f3 = ti.types.ndarray(dtype=ti.f32, ndim=3)
    f1 = ti.types.ndarray(dtype=ti.f32, ndim=1)

    @ti.kernel
    def steps(Ex: f3, Ey: f3, Ez: f3, Hx: f3, Hy: f3, Hz: f3, Ax: f3, Ay: f3, Az: f3, Bx: f3, By: f3, Bz: f3, Dx: f3, Dy: f3,
              Dz: f3, mag: ti.i32, idz: f1, idd: f1, ih: ti.f32, db: ti.f32, m0: ti.f32, m1: ti.f32, ks: ti.i32,
              src: ti.f32, k_in: ti.i32, k_out: ti.i32, jm: ti.i32, half: ti.i32, U: f1, q: ti.i32, old: f3):
        """One time step: E, the source, the absorbing planes, H, the voltages."""
        n0, n1, nz = Ex.shape[0], Ey.shape[1], Ez.shape[2]
        # the planes next to the ends before the step (Mur)
        for i, j in ti.ndrange(n0 + 1, n1 + 1):
            if i < n0:
                old[0, i, j], old[1, i, j] = Ex[i, j, 1], Ex[i, j, nz - 1]
                old[2, i, j], old[3, i, j] = Ex[i, j, 0], Ex[i, j, nz]
            if j < n1:
                old[4, i, j], old[5, i, j] = Ey[i, j, 1], Ey[i, j, nz - 1]
                old[6, i, j], old[7, i, j] = Ey[i, j, 0], Ey[i, j, nz]
        for i, j, k in ti.ndrange(n0, n1 + 1, (1, nz)):
            # a magnetic wall: no H beyond it, and half a dual cell
            hy = ti.cast(0.0, ti.f32)
            if j == 0:
                hy = 2.0 * Hz[i, 0, k]
            elif j == n1:
                hy = -2.0 * Hz[i, n1 - 1, k]
            else:
                hy = Hz[i, j, k] - Hz[i, j - 1, k]
            Ex[i, j, k] = Ax[i, j, k] * Ex[i, j, k] + Bx[i, j, k] * (hy * ih - (Hy[i, j, k] - Hy[i, j, k - 1]) * idd[k])
        for i, j, k in ti.ndrange((1, n0), n1, (1, nz)):
            Ey[i, j, k] = Ay[i, j, k] * Ey[i, j, k] + By[i, j, k] * ((Hx[i, j, k] - Hx[i, j, k - 1]) * idd[k]
                                                                    - (Hz[i, j, k] - Hz[i - 1, j, k]) * ih)
        for i, j, k in ti.ndrange((1, n0), n1 + 1, nz):
            hx = ti.cast(0.0, ti.f32)
            if j == 0:
                hx = 2.0 * Hx[i, 0, k]
            elif j == n1:
                hx = -2.0 * Hx[i, n1 - 1, k]
            else:
                hx = Hx[i, j, k] - Hx[i, j - 1, k]
            Ez[i, j, k] = Az[i, j, k] * Ez[i, j, k] + Bz[i, j, k] * ((Hy[i, j, k] - Hy[i - 1, j, k]) - hx) * ih
        for i, j in ti.ndrange(n0, n1 + 1):
            Ex[i, j, ks] += src
            Ex[i, j, 0] = old[0, i, j] + m0 * (Ex[i, j, 1] - old[2, i, j])
            Ex[i, j, nz] = old[1, i, j] + m1 * (Ex[i, j, nz - 1] - old[3, i, j])
        for i, j in ti.ndrange((1, n0), n1):
            Ey[i, j, 0] = old[4, i, j] + m0 * (Ey[i, j, 1] - old[6, i, j])
            Ey[i, j, nz] = old[5, i, j] + m1 * (Ey[i, j, nz - 1] - old[7, i, j])
        for i, j, k in ti.ndrange(n0 + 1, n1, nz):
            d = db
            if mag != 0:
                d = Dx[i, j, k]
            Hx[i, j, k] -= d * ((Ez[i, j + 1, k] - Ez[i, j, k]) * ih - (Ey[i, j, k + 1] - Ey[i, j, k]) * idz[k])
        for i, j, k in ti.ndrange(n0, n1 + 1, nz):
            d = db
            if mag != 0:
                d = Dy[i, j, k]
            Hy[i, j, k] -= d * ((Ex[i, j, k + 1] - Ex[i, j, k]) * idz[k] - (Ez[i + 1, j, k] - Ez[i, j, k]) * ih)
        for i, j, k in ti.ndrange(n0, n1, (1, nz)):
            d = db
            if mag != 0:
                d = Dz[i, j, k]
            Hz[i, j, k] -= d * ((Ey[i + 1, j, k] - Ey[i, j, k]) - (Ex[i, j + 1, k] - Ex[i, j, k])) * ih
        U[2 * q], U[2 * q + 1] = 0.0, 0.0
        for i in range(n0):
            # the line across the cell at the middle of y (between two lines of cells where their number is odd)
            U[2 * q] += Ex[i, jm, k_in] if half == 0 else 0.5 * (Ex[i, jm, k_in] + Ex[i, jm + 1, k_in])
            U[2 * q + 1] += Ex[i, jm, k_out] if half == 0 else 0.5 * (Ex[i, jm, k_out] + Ex[i, jm + 1, k_out])

    @ti.kernel
    def energy(Ex: f3, Hy: f3, dz: f1) -> ti.f32:
        """The energy of the wave's own two components, up to a factor (eps0 E^2 + mu0 H^2 over the volume)."""
        s = ti.cast(0.0, ti.f32)
        for i, j, k in ti.ndrange(Ex.shape[0], Ex.shape[1], Hy.shape[2]):
            s += (Ex[i, j, k] * Ex[i, j, k] + ti.cast(141925.7, ti.f32) * Hy[i, j, k] * Hy[i, j, k]) * dz[k]   # mu0 / eps0
        return s

    return {"steps": steps, "energy": energy}


# ---- the pulse and the incident wave ----

def _pulse(f0, fc, dt):
    """openEMS's Gaussian pulse: its values at every step and their number (9 / (2 pi fc) on both sides of its middle)."""
    n = int(math.ceil(2.0 * 9.0 / (2.0 * math.pi * fc) / dt))
    t = np.arange(n) * dt
    m = 9.0 / (2.0 * math.pi * fc)
    return np.cos(2.0 * math.pi * f0 * (t - m)) * np.exp(-(2.0 * math.pi * fc * t / 3.0 - 3.0) ** 2), n


@njit(cache=True)
def _line(dz, dzd, sg, ks, ki, ko, n, dt, ke, kh):
    nz = len(dz)
    E, H = np.zeros(nz + 1), np.zeros(nz)
    U = np.empty((n, 2))
    a, b = (C0 * dt - dz[0]) / (C0 * dt + dz[0]), (C0 * dt - dz[-1]) / (C0 * dt + dz[-1])
    for q in range(n):
        e1, e2, f1, f2 = E[1], E[nz - 1], E[0], E[nz]
        for k in range(1, nz):
            E[k] -= ke * (H[k] - H[k - 1]) / dzd[k]
        if q < len(sg):
            E[ks] += sg[q]
        E[0] = e1 + a * (E[1] - f1)
        E[nz] = e2 + b * (E[nz - 1] - f2)
        for k in range(nz):
            H[k] -= kh * (E[k + 1] - E[k]) / dz[k]
        U[q, 0], U[q, 1] = E[ki], E[ko]
    return U


def incident(z, dt, sig, ks, k_in, k_out, steps):
    """The wave without the slab: Ex and Hy on the line of cells z (m), (voltage per metre at the two probes) per step."""
    dz = np.diff(z)
    dzd = np.concatenate([[0.5 * dz[0]], 0.5 * (dz[1:] + dz[:-1]), [0.5 * dz[-1]]])
    return _line(dz, dzd, sig, ks, k_in, k_out, int(steps), dt, dt / EPS0, dt / MU0)


def _setup(labels, props, h_um, gap_um, f0, fc):
    """The mesh, the time step, the coefficients of the slab and the pulse, for either device."""
    labels = np.ascontiguousarray(labels, np.uint8)
    n0, n1, n2 = labels.shape
    zu, k0, k1, ks, ki, ko = mesh(labels.shape, h_um, gap_um)
    z, h = zu * 1e-6, h_um * 1e-6
    dz = np.diff(z)
    dzd = np.concatenate([[0.5 * dz[0]], 0.5 * (dz[1:] + dz[:-1]), [0.5 * dz[-1]]])           # the dual cells' lengths
    dt = 0.99 / (C0 * math.sqrt(2.0 / h ** 2 + 1.0 / dz.min() ** 2))
    Ca, Cb, Db = _coefficients(labels, props, (dz[k0 - 1], dz[k1]), h, dt)
    sig, n_exc = _pulse(f0, fc, dt)
    return {"n": (n0, n1, len(dz)), "k": (k0, k1, ks, ki, ko), "z": z, "h": h, "dz": dz, "dzd": dzd, "dt": dt, "Ca": Ca,
            "Cb": Cb, "Db": Db, "sig": sig, "n_exc": n_exc, "m": tuple((C0 * dt - d) / (C0 * dt + d) for d in (dz[0], dz[-1]))}


def _march(advance, energy, n_exc, sig, end_crit, max_steps, chunk, should_stop, progress):
    """The time loop: chunks of steps until the pulse is in and the energy down to end_crit of its largest."""
    out, step, top = [], 0, 0.0
    while step < max_steps:
        if should_stop is not None and should_stop():
            raise InterruptedError
        s = np.zeros(chunk, np.float32)
        m = max(min(chunk, n_exc - step), 0)
        s[:m] = sig[step:step + m]
        out.append(advance(s))
        step += chunk
        e = float(energy())
        if not math.isfinite(e):
            raise FloatingPointError("the time-domain simulation did not stay finite")
        top = max(top, e)
        if progress is not None:
            progress("slab", step, n_exc, 10.0 * math.log10(max(e, 1e-30) / top) if top > 0 else 0.0)
        if step > n_exc and e < end_crit * top:
            break
    return np.concatenate(out), step


def _on_cpu(S, end_crit, max_steps, should_stop, progress, plan=None):
    import numba
    n0, n1, nz = S["n"]
    k0, k1, ks, ki, ko = S["k"]
    f4, h, dt = np.float32, S["h"], S["dt"]
    size = (nz + 1) * (n1 + 1) * (n0 + 1)
    E, H = [np.zeros(size, f4) for _ in range(3)], [np.zeros(size, f4) for _ in range(3)]
    A, B = [a.ravel() for a in S["Ca"]], [(b / h).astype(f4).ravel() for b in S["Cb"]]
    mag = S["Db"] is not None
    D = [(d / h).astype(f4).ravel() for d in S["Db"]] if mag else [np.zeros(1, f4)] * 3
    if mag:                                                   # the cells' planes: one fewer than the nodes'
        D = [d if d.size == A[0].size else np.append(d, np.zeros(A[0].size - d.size, f4)) for d in D]
    dzr = (S["dz"] / S["dz"].min()).astype(f4)
    head = (n0, n1, nz, k0, k1 + 1, *E, *H, *A, *B, *D, mag, (h / S["dz"]).astype(f4), (h / S["dzd"]).astype(f4),
            f4(dt / EPS0 / h), f4(dt / MU0 / h), f4(S["m"][0]), f4(S["m"][1]), ks)
    threads = numba.get_num_threads()
    ways = [plan] if plan else _cuts(nz + 1, threads)
    best = {"t": [math.inf] * len(ways), "n": 0, "use": 0}
    part = 240                                                # steps timed in one go (a multiple of every T)
    was = numba.set_parallel_chunksize(1)                     # the blocks go to the threads as they come free

    def advance(s):
        rec = np.empty((len(s), 2))
        for a in range(0, len(s), part):
            # three rounds over the ways in the first steps, then the fastest; again after every 20,000 steps
            trial = len(ways) > 1 and best["n"] % (20_000 // part) < 3 * len(ways)
            if trial and best["n"] % (20_000 // part) == 0:
                best["t"] = [math.inf] * len(ways)
            q = best["n"] % len(ways) if trial else best["use"]
            T, cut = ways[q]
            t = time.perf_counter()
            _steps(*head, s[a:a + part], ki, ko, n1 // 2, n1 % 2, rec[a:a + part], cut, T)
            t = time.perf_counter() - t
            if trial and best["n"] >= len(ways):              # the first round holds the compilation
                best["t"][q] = min(best["t"][q], t / len(s[a:a + part]))
                best["use"] = int(np.argmin(best["t"]))
            best["n"] += 1
        return rec
    P = (n0 + 1) * (n1 + 1)
    try:
        u, step = _march(advance, lambda: _energy(E[0], H[1], dzr, P), S["n_exc"], S["sig"], end_crit, max_steps, 5 * part,
                         should_stop, progress)
    finally:
        numba.set_parallel_chunksize(was)
    return u * h, step, f"CPU, {threads} threads"


def _on_taichi(S, device, end_crit, max_steps, should_stop, progress):
    import taichi as ti
    from . import suspension as SU
    n0, n1, nz = S["n"]
    k0, k1, ks, ki, ko = S["k"]
    h, dt = S["h"], S["dt"]
    was = SU._TI.get("arch")
    got = SU.init_backend("cpu" if device == "taichi" else "auto", None)
    if device != "taichi" and got != "cuda":
        raise RuntimeError("no NVIDIA GPU with CUDA found")
    try:
        if _KERN["prog"] != SU._TI.get("starts", 0):
            _KERN.update(_kernels(), prog=SU._TI.get("starts", 0))

        def put(a):
            d = ti.ndarray(ti.f32, a.shape)
            d.from_numpy(np.ascontiguousarray(a, np.float32))
            return d

        def zero(*s):
            d = ti.ndarray(ti.f32, s)
            d.fill(0)
            return d

        def grid(q, air, shape):                              # the slab's planes in a field over the whole mesh, (x, y, z)
            a = np.full(shape, air, np.float32)
            a[:, :, k0:k0 + q.shape[0]] = q[:, :shape[1], :shape[0]].transpose(2, 1, 0)
            return put(a)
        se = [(n0, n1 + 1, nz + 1), (n0 + 1, n1, nz + 1), (n0 + 1, n1 + 1, nz)]
        sh = [(n0 + 1, n1, nz), (n0, n1 + 1, nz), (n0, n1, nz + 1)]
        E, H = [zero(*s) for s in se], [zero(*s) for s in sh]
        A = [grid(a, 1.0, s) for a, s in zip(S["Ca"], se)]
        B = [grid(b, dt / EPS0, s) for b, s in zip(S["Cb"], se)]
        mag = S["Db"] is not None
        D = [grid(d, dt / MU0, s) for d, s in zip(S["Db"], sh)] if mag else [zero(1, 1, 1) for _ in range(3)]
        idz, idd, dzn = put(1.0 / S["dz"]), put(1.0 / S["dzd"]), put(S["dz"] / S["dz"].min())
        old = zero(8, n0 + 1, n1 + 1)
        chunk = 2000
        U = zero(2 * chunk)

        def advance(s):
            for q in range(chunk):
                _KERN["steps"](*E, *H, *A, *B, *D, int(mag), idz, idd, 1.0 / h, dt / MU0, S["m"][0], S["m"][1], ks,
                               float(s[q]), ki, ko, n1 // 2, n1 % 2, U, q, old)
            return U.to_numpy().reshape(chunk, 2)
        u, step = _march(advance, lambda: _KERN["energy"](E[0], H[1], dzn), S["n_exc"], S["sig"], end_crit, max_steps, chunk,
                         should_stop, progress)
        return np.asarray(u, float) * h, step, "GPU" if got == "cuda" else "the GPU's kernels on the CPU"
    finally:
        if was is None:
            from .. import gpu_pack as GP
            try:
                if SU._TI.get("arch") == "cuda":
                    GP.release()
                else:
                    SU.release()
            except Exception:                                          # noqa: BLE001
                pass


def _mode():
    m = (os.environ.get("MPSIM_FDTD") or "auto").strip().lower()
    return m if m in ("auto", "cpu", "taichi") else "auto"


def where(cells):
    """The device a model of this size runs on: "gpu", "cpu" or "taichi" (nothing is started)."""
    mode = _mode()
    if mode != "auto":
        return mode
    if cells < GPU_MIN or _STATE["checked"] is False:
        return "cpu"
    from . import suspension as SU
    return "gpu" if SU.cuda_device_count() > 0 else "cpu"


def self_check(device="gpu", log=None):
    """A small structure for 2000 steps on the device: its voltages must be the CPU's within CHECK_TOL."""
    if _STATE["checked"] is None:
        t0, ok = time.time(), False
        try:
            lab = np.random.default_rng(1).integers(0, 3, (9, 8, 10)).astype(np.uint8)
            S = _setup(lab, {"eps": [3.5, 1.0, 9.0], "sig": [0.0, 2000.0, 10.0], "mu": [1.0, 1.0, 3.0]}, 1.0, 30.0, 55e9,
                       46e9)
            S["sig"], S["n_exc"] = _pulse(2e12, 1.5e12, S["dt"])                     # a short pulse
            a = _on_cpu(S, 0.0, 2000, None, None, plan=(2, _cuts(S["n"][2] + 1, 4)[0][1]))[0][:2000]
            b = _on_taichi(S, device, 0.0, 2000, None, None)[0][:2000]
            m = min(len(a), len(b))
            d = float(np.abs(a[:m] - b[:m]).max() / np.abs(a[:m]).max())
            ok, w = d < CHECK_TOL, f"the voltages agree within {d:.0e}"
        except Exception as e:                                         # noqa: BLE001
            w = f"the kernels failed: {type(e).__name__}: {str(e).splitlines()[0][:160] if str(e) else ''}"
        _STATE.update(checked=ok, why="" if ok else w)
        if log is not None:
            log(f"    time-domain simulation on the GPU: self-check {'passed' if ok else 'FAILED - the CPU from here'} "
                f"({w}; {time.time() - t0:.1f} s)")
    return _STATE["checked"]


def run(labels, props, h_um, gap_um, f0, fc, freqs, end_crit=1e-6, should_stop=None, progress=None, device=None, log=None,
        max_steps=3_000_000):
    """The slab in the plane wave: {"u_in", "u_out" (complex, at freqs) of the slab run, "ref_in", "ref_out" of the
    incident wave for the same cross-section, "steps", "cells", "seconds", "device"}. props: {"eps", "sig", "mu"} per
    label. progress(tag, step, pulse steps, energy_db). device: "gpu", "cpu", "taichi" or None (where())."""
    t0 = time.time()
    S = _setup(labels, props, h_um, gap_um, f0, fc)
    n0, n1, nz = S["n"]
    cells = (n0 + 1) * (n1 + 1) * (nz + 1)
    dev = device or where(cells)
    u = None
    if dev != "cpu" and (device is not None or self_check(dev, log)):
        slot = None
        try:
            if dev == "gpu":
                # a place in the ledger of the GPU's solves (gpu_morph._reserve): E, H, their coefficients and, with
                # magnetic materials, H's, in single precision
                from .. import gpu_morph as GM
                slot, why = GM._reserve(4.0 * cells * (15 if S["Db"] is not None else 12), log)
                if why:
                    raise MemoryError(why)
            u, step, name = _on_taichi(S, dev, end_crit, max_steps, should_stop, progress)
        except InterruptedError:
            raise
        except Exception as e:                                         # noqa: BLE001
            if device is not None:
                raise
            _STATE["why"] = f"{type(e).__name__}: {str(e).splitlines()[0][:160] if str(e) else ''}"
            if log is not None:
                log(f"    time-domain simulation: not on the GPU ({_STATE['why']}); on the CPU instead")
        finally:
            if slot is not None:
                slot.__exit__(None, None, None)
    if u is None:
        u, step, name = _on_cpu(S, end_crit, max_steps, should_stop, progress)
    ks, ki, ko = S["k"][2:]
    ref = incident(S["z"], S["dt"], S["sig"], ks, ki, ko, len(u)) * (n0 * S["h"])
    F = np.exp(-2j * np.pi * np.outer(np.asarray(freqs, float), np.arange(len(u)) * S["dt"])) * S["dt"]
    return {"u_in": F @ u[:, 0], "u_out": F @ u[:, 1], "ref_in": F @ ref[:, 0], "ref_out": F @ ref[:, 1], "steps": int(step),
            "cells": int(cells), "seconds": time.time() - t0, "device": name, "dt": S["dt"]}
