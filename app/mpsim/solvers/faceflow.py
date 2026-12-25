"""The velocities of a Stokes solve through the faces of the voxels, conserving mass in every one of them (5.19.0).

The flow elements conserve mass on the average of their neighbours only. In a pore a few voxels wide a voxel at the wall takes in
some per cent more than it lets out, and a line or a particle that follows the field ends in that wall. Here the velocity
through each face is the mean over it (the four corners of the flow elements), and the net outflow that remains in a voxel
is taken out by the gradient of a potential, solved on the pore voxels: every voxel then lets out what it takes in, no face
of the solid is crossed, and between two faces the velocity along their normal is linear, as in D. W. Pollock's tracking on
a finite-difference flow (Groundwater 26, 743 (1988), doi:10.1111/j.1745-6584.1988.tb00425.x)."""
from __future__ import annotations

import numpy as np
from numba import njit, prange


@njit(parallel=True, cache=True)
def _outflow(F, pore, out):
    nx, ny, nz = pore.shape
    for i in prange(nx):
        ii = i + 1 if i + 1 < nx else 0
        for j in range(ny):
            jj = j + 1 if j + 1 < ny else 0
            for k in range(nz):
                kk = k + 1 if k + 1 < nz else 0
                out[i, j, k] = (F[ii, j, k, 0] - F[i, j, k, 0] + F[i, jj, k, 1] - F[i, j, k, 1]
                                + F[i, j, kk, 2] - F[i, j, k, 2]) if pore[i, j, k] else 0.0


@njit(parallel=True, cache=True)
def _laplace(p, pore, out, deg):
    """out = sum over the pore neighbours of (p - p_neighbour); returns p . out."""
    nx, ny, nz = pore.shape
    row = np.zeros(nx)
    for i in prange(nx):
        im, ip = (i - 1 if i else nx - 1), (i + 1 if i + 1 < nx else 0)
        s = 0.0
        for j in range(ny):
            jm, jp = (j - 1 if j else ny - 1), (j + 1 if j + 1 < ny else 0)
            for k in range(nz):
                if not pore[i, j, k]:
                    out[i, j, k] = 0.0
                    continue
                km, kp = (k - 1 if k else nz - 1), (k + 1 if k + 1 < nz else 0)
                v = 0.0
                n = 0
                if pore[im, j, k]:
                    v += p[im, j, k]
                    n += 1
                if pore[ip, j, k]:
                    v += p[ip, j, k]
                    n += 1
                if pore[i, jm, k]:
                    v += p[i, jm, k]
                    n += 1
                if pore[i, jp, k]:
                    v += p[i, jp, k]
                    n += 1
                if pore[i, j, km]:
                    v += p[i, j, km]
                    n += 1
                if pore[i, j, kp]:
                    v += p[i, j, kp]
                    n += 1
                v = n * p[i, j, k] - v
                out[i, j, k] = v
                deg[i, j, k] = n
                s += v * p[i, j, k]
        row[i] = s
    return row.sum()


@njit(parallel=True, cache=True)
def _step(x, r, d, q, deg, pore, alpha):
    """x += alpha d, r -= alpha q; returns r . M r (M: one over the number of pore neighbours) and r . r."""
    nx = x.shape[0]
    a, b = np.zeros(nx), np.zeros(nx)
    for i in prange(nx):
        s = t = 0.0
        for j in range(x.shape[1]):
            for k in range(x.shape[2]):
                if pore[i, j, k] and deg[i, j, k]:
                    x[i, j, k] += alpha * d[i, j, k]
                    r[i, j, k] -= alpha * q[i, j, k]
                    s += r[i, j, k] * r[i, j, k] / deg[i, j, k]
                    t += r[i, j, k] * r[i, j, k]
        a[i], b[i] = s, t
    return a.sum(), b.sum()


@njit(parallel=True, cache=True)
def _direction(d, r, deg, pore, beta):
    for i in prange(d.shape[0]):
        for j in range(d.shape[1]):
            for k in range(d.shape[2]):
                if pore[i, j, k] and deg[i, j, k]:
                    d[i, j, k] = r[i, j, k] / deg[i, j, k] + beta * d[i, j, k]


@njit(parallel=True, cache=True)
def _correct(F, p, pore):
    nx, ny, nz = pore.shape
    for i in prange(nx):
        im = i - 1 if i else nx - 1
        for j in range(ny):
            jm = j - 1 if j else ny - 1
            for k in range(nz):
                km = k - 1 if k else nz - 1
                o = pore[i, j, k]
                F[i, j, k, 0] = F[i, j, k, 0] + (p[im, j, k] - p[i, j, k]) if o and pore[im, j, k] else 0.0
                F[i, j, k, 1] = F[i, j, k, 1] + (p[i, jm, k] - p[i, j, k]) if o and pore[i, jm, k] else 0.0
                F[i, j, k, 2] = F[i, j, k, 2] + (p[i, j, km] - p[i, j, k]) if o and pore[i, j, km] else 0.0


def faces(field, pore, corners=True, tol=1e-6, maxiter=4000):
    """Velocity through the lower face of every voxel along x, y and z (nx, ny, nz, 3), from the velocities at the voxels'
    corners (node i between the voxels i - 1 and i, periodic; corners=False: at their centres). Returns (F, {"iterations", "outflow", "outflow_before"}):
    the net outflow of the voxels over what passes through them."""
    w = np.asarray(field)
    pore = np.ascontiguousarray(np.asarray(pore, np.bool_))
    F = np.empty(w.shape, np.float64)
    for q in range(3):
        v = w[..., q].astype(np.float64)
        for a in range(3):
            if corners and a != q:
                v = 0.5 * (v + np.roll(v, -1, a))
        F[..., q] = v if corners else 0.5 * (v + np.roll(v, 1, q))
    _correct(F, np.zeros(pore.shape), pore)                         # nothing through a face of the solid
    r = np.empty(pore.shape)
    _outflow(F, pore, r)
    through = float(np.abs(F).sum()) or 1.0
    before = float(np.abs(r).sum()) / through
    r *= -1.0
    x, d, q, deg = np.zeros(pore.shape), np.zeros(pore.shape), np.zeros(pore.shape), np.zeros(pore.shape, np.int8)
    _laplace(x, pore, q, deg)
    rz, rr = _step(x, r, d, q, deg, pore, 0.0)
    r0, it = rr, 0
    _direction(d, r, deg, pore, 0.0)
    while rr > tol * tol * r0 and it < maxiter:
        dq = _laplace(d, pore, q, deg)
        if not dq > 0:
            break
        old = rz
        rz, rr = _step(x, r, d, q, deg, pore, rz / dq)
        _direction(d, r, deg, pore, rz / old)
        it += 1
    _correct(F, x, pore)
    _outflow(F, pore, r)
    return F, {"iterations": it, "outflow_before": before, "outflow": float(np.abs(r).sum()) / through}


@njit(cache=True)
def velocity(F, x, y, z, out):
    """The velocity at (x, y, z) in voxels (voxel i from i to i + 1), periodic; returns its magnitude."""
    s = 0.0
    n0, n1, n2 = F.shape[0], F.shape[1], F.shape[2]
    x -= n0 * np.floor(x / n0)
    y -= n1 * np.floor(y / n1)
    z -= n2 * np.floor(z / n2)
    i, j, k = min(int(x), n0 - 1), min(int(y), n1 - 1), min(int(z), n2 - 1)
    a, b, c = x - i, y - j, z - k
    out[0] = (1.0 - a) * F[i, j, k, 0] + a * F[i + 1 if i + 1 < n0 else 0, j, k, 0]
    out[1] = (1.0 - b) * F[i, j, k, 1] + b * F[i, j + 1 if j + 1 < n1 else 0, k, 1]
    out[2] = (1.0 - c) * F[i, j, k, 2] + c * F[i, j, k + 1 if k + 1 < n2 else 0, 2]
    for q in range(3):
        s += out[q] * out[q]
    return np.sqrt(s)
