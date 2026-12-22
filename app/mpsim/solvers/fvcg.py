"""The periodic finite volume of conduction.py without its arrays (5.17.0).

The same discretisation and the same conjugate-gradient method as before - a run gives the same field in as many
iterations, at tight tolerances up to a tenth more (the single-precision FFT, below) - with what a large grid cannot afford left out:

* no face conductances: a face's conductance depends only on the labels of its two cells and on its contact class, so
  it is read from a small table while the operator runs (three arrays of 8 bytes per voxel gone);
* A p is not stored: it is formed once for p.Ap and once more for the residual (one array gone; the stencil is a small
  part of an iteration, the FFT the large one);
* the preconditioner - the exact inverse of the constant-coefficient Laplacian by FFT - works in single precision. It
  only steers the iterations; the solution, the residual and the search direction stay in double precision, so the
  answer does not change.

Measured at 256^3 with 68 vol% filler: 32 bytes per voxel of working memory at the peak instead of 144,
3.0 s instead of 6.6 - 7.0 s, the fields equal to 4e-10. The GPU version of the same algorithm is amr/src/FvCg.cpp.

Links from voxel to voxel (5.17.2, bridges: contacts of the network joined across the resin) are a few hundred to a
few thousand pairs: the passes over the grid stay as they are and the links are added beside them - their load, their
share of p.Ap, the residual at their voxels after each step, their flux and energy at the end.
"""
from __future__ import annotations

import math
import time

import numpy as np
from numba import njit, prange
from scipy import fft as sfft

BYTES_PER_VOXEL = 38        # labels and contact mask 2, u r p 24, the single-precision FFT 12


def face_table(vx, rp, rc):
    """The conductance of a face along each axis by the labels a, b on its two sides and its contact code c:
    T[axis, (a * nlab + b) * m + c], c = 0 no contact face, 1 + class on a contact face (rc: (nlab, nlab, classes)
    or None). vx: (3, nlab) values along x, y, z."""
    nlab = vx.shape[1]
    ncls = 0 if rc is None else rc.shape[2]
    T = np.empty((3, nlab, nlab, ncls + 1))
    for ax in range(3):
        half = 0.5 / vx[ax]
        base = half[:, None] + half[None, :] + np.where(np.eye(nlab, dtype=bool), 0.0, rp)
        T[ax, :, :, 0] = 1.0 / base
        for c in range(ncls):
            T[ax, :, :, 1 + c] = 1.0 / (base + rc[:, :, c])
    return T.reshape(3, -1), ncls + 1


# ---- rows -----------------------------------------------------------------------------------------------------------
@njit(cache=True, fastmath=True)
def _row(T, nlab, m, la, lb, cm, ax, use_c, n, out):
    """The conductances of a line of +ax faces (ax = 0, 1) between the cells la and lb."""
    if use_c:
        one = m == 2
        for k in range(n):
            c = np.int64(cm[k])
            q = ((c >> ax) & 1) * (1 if one else (c >> 3) + 1)
            out[k] = T[(np.int64(la[k]) * nlab + lb[k]) * m + q]
    else:
        for k in range(n):
            out[k] = T[(np.int64(la[k]) * nlab + lb[k]) * m]


@njit(cache=True, fastmath=True)
def _row_z(T, nlab, m, la, cm, use_c, n, out):
    """The conductances of the +z faces along a line."""
    one = m == 2
    for k in range(n):
        b = la[k + 1] if k + 1 < n else la[0]
        q = np.int64(0)
        if use_c:
            c = np.int64(cm[k])
            q = ((c >> 2) & 1) * (1 if one else (c >> 3) + 1)
        out[k] = T[(np.int64(la[k]) * nlab + b) * m + q]


@njit(cache=True, fastmath=True)
def _ap_row(p, i, j, ip, im, jp, jm, n2, x1, x0, y1, y0, z1, f, ap):
    c = p[i, j]
    a, b, d, e = p[ip, j], p[im, j], p[i, jp], p[i, jm]
    for k in range(n2 - 1):
        f[k + 1] = z1[k] * (c[k + 1] - c[k])
    f[0] = z1[n2 - 1] * (c[0] - c[n2 - 1])
    f[n2] = f[0]
    for k in range(n2):
        ap[k] = (x1[k] * (c[k] - a[k]) + x0[k] * (c[k] - b[k]) + y1[k] * (c[k] - d[k]) + y0[k] * (c[k] - e[k])
                 + f[k] - f[k + 1])


@njit(cache=True, fastmath=True)
def _ap_line(p, labels, cmask, use_c, T, nlab, m, i, j, ip, im, jp, jm, n2, x1, x0, y1, y0, z1, f, ap):
    """A p along the line (i, j); y0 holds the conductances of the line's -y faces (the +y ones of the line before)."""
    la = labels[i, j]
    cm = cmask[i, j] if use_c else cmask[0, 0]
    _row(T[0], nlab, m, la, labels[ip, j], cm, 0, use_c, n2, x1)
    _row(T[0], nlab, m, labels[im, j], la, cmask[im, j] if use_c else cm, 0, use_c, n2, x0)
    _row(T[1], nlab, m, la, labels[i, jp], cm, 1, use_c, n2, y1)
    _row_z(T[2], nlab, m, la, cm, use_c, n2, z1)
    _ap_row(p, i, j, ip, im, jp, jm, n2, x1, x0, y1, y0, z1, f, ap)


# ---- passes over the grid: sums per line, then per slab, so that they do not depend on the number of threads. The work
# on a slab is a function of its own (see fanscg.py) ---------------------------------------------------------------------
@njit(cache=True, fastmath=True)
def _apply_dots_slab(i, p, labels, cmask, use_c, T, nlab, m, out):
    n0, n1, n2 = p.shape
    ip = i + 1 if i + 1 < n0 else 0
    im = i - 1 if i > 0 else n0 - 1
    x1, x0, y1, y0, z1 = np.empty(n2), np.empty(n2), np.empty(n2), np.empty(n2), np.empty(n2)
    f, ap = np.empty(n2 + 1), np.empty(n2)
    s1 = s2 = s3 = 0.0
    _row(T[1], nlab, m, labels[i, n1 - 1], labels[i, 0], cmask[i, n1 - 1] if use_c else cmask[0, 0], 1, use_c,
         n2, y0)
    for j in range(n1):
        _ap_line(p, labels, cmask, use_c, T, nlab, m, i, j, ip, im, j + 1 if j + 1 < n1 else 0,
                 j - 1 if j > 0 else n1 - 1, n2, x1, x0, y1, y0, z1, f, ap)
        c = p[i, j]
        a1 = a2 = a3 = 0.0
        for k in range(n2):
            a1 += ap[k]
            a2 += ap[k] * c[k]
            a3 += c[k]
        s1 += a1
        s2 += a2
        s3 += a3
        y0, y1 = y1, y0
    out[0, i], out[1, i], out[2, i] = s1, s2, s3


@njit(parallel=True, cache=True, fastmath=True)
def _apply_dots(p, labels, cmask, use_c, T, nlab, m, out):
    """Per slab: sum A p, sum p A p, sum p."""
    for i in prange(labels.shape[0]):
        _apply_dots_slab(np.int64(i), p, labels, cmask, use_c, T, nlab, m, out)


@njit(cache=True, fastmath=True)
def _step_slab(i, u, r, p, z, alpha, shift, labels, cmask, use_c, T, nlab, m, out):
    n0, n1, n2 = p.shape
    ip = i + 1 if i + 1 < n0 else 0
    im = i - 1 if i > 0 else n0 - 1
    x1, x0, y1, y0, z1 = np.empty(n2), np.empty(n2), np.empty(n2), np.empty(n2), np.empty(n2)
    f, ap = np.empty(n2 + 1), np.empty(n2)
    rr = 0.0
    _row(T[1], nlab, m, labels[i, n1 - 1], labels[i, 0], cmask[i, n1 - 1] if use_c else cmask[0, 0], 1, use_c,
         n2, y0)
    for j in range(n1):
        _ap_line(p, labels, cmask, use_c, T, nlab, m, i, j, ip, im, j + 1 if j + 1 < n1 else 0,
                 j - 1 if j > 0 else n1 - 1, n2, x1, x0, y1, y0, z1, f, ap)
        c, uu, ru, zu = p[i, j], u[i, j], r[i, j], z[i, j]
        a = 0.0
        for k in range(n2):
            uu[k] += alpha * c[k]
            v = ru[k] - alpha * (ap[k] - shift)
            ru[k] = v
            zu[k] = v
            a += v * v
        rr += a
        y0, y1 = y1, y0
    out[i] = rr


@njit(parallel=True, cache=True, fastmath=True)
def _step(u, r, p, z, alpha, shift, labels, cmask, use_c, T, nlab, m, out):
    """u += alpha p;  r -= alpha (A p - shift);  z = r in single precision;  |r|^2 per slab."""
    for i in prange(labels.shape[0]):
        _step_slab(np.int64(i), u, r, p, z, alpha, shift, labels, cmask, use_c, T, nlab, m, out)


@njit(cache=True, fastmath=True)
def _load_slab(i, r, labels, cmask, use_c, T, nlab, m, direction, out):
    n0, n1, n2 = r.shape
    ip = i + 1 if i + 1 < n0 else 0
    im = i - 1 if i > 0 else n0 - 1
    x1, y1, z1, a0 = np.empty(n2), np.empty(n2), np.empty(n2), np.empty(n2)
    s = 0.0
    lo, hi = np.inf, 0.0
    for j in range(n1):
        jp = j + 1 if j + 1 < n1 else 0
        jm = j - 1 if j > 0 else n1 - 1
        la = labels[i, j]
        cm = cmask[i, j] if use_c else cmask[0, 0]
        _row(T[0], nlab, m, la, labels[ip, j], cm, 0, use_c, n2, x1)
        _row(T[1], nlab, m, la, labels[i, jp], cm, 1, use_c, n2, y1)
        _row_z(T[2], nlab, m, la, cm, use_c, n2, z1)
        if direction == 0:
            _row(T[0], nlab, m, labels[im, j], la, cmask[im, j] if use_c else cm, 0, use_c, n2, a0)
        elif direction == 1:
            _row(T[1], nlab, m, labels[i, jm], la, cmask[i, jm] if use_c else cm, 1, use_c, n2, a0)
        else:
            for k in range(n2 - 1):
                a0[k + 1] = z1[k]
            a0[0] = z1[n2 - 1]
        for k in range(n2):
            v = (x1[k] if direction == 0 else y1[k] if direction == 1 else z1[k]) - a0[k]
            r[i, j, k] = v
            s += v
            lo = min(lo, x1[k], y1[k], z1[k])
            hi = max(hi, x1[k], y1[k], z1[k])
    out[0, i], out[1, i], out[2, i] = s, lo, hi


@njit(parallel=True, cache=True, fastmath=True)
def _load(r, labels, cmask, use_c, T, nlab, m, direction, out):
    """r = the load of a unit gradient along `direction` (the conductance of the + face less that of the - face);
    per slab its sum, the smallest and the largest conductance of the + faces of all three axes."""
    for i in prange(labels.shape[0]):
        _load_slab(np.int64(i), r, labels, cmask, use_c, T, nlab, m, direction, out)


@njit(parallel=True, cache=True, fastmath=True)
def _shift(r, z, m, out):
    """r -= m, z = r in single precision, |r|^2 per slab."""
    n0, n1, n2 = r.shape
    for i in prange(n0):
        s = 0.0
        for j in range(n1):
            a = 0.0
            for k in range(n2):
                v = r[i, j, k] - m
                r[i, j, k] = v
                z[i, j, k] = v
                a += v * v
            s += a
        out[i] = s


@njit(parallel=True, cache=True, fastmath=True)
def _zr(z, r, out):
    """Per slab: sum z, sum z r, sum r."""
    n0, n1, n2 = r.shape
    for i in prange(n0):
        s1 = s2 = s3 = 0.0
        for j in range(n1):
            a1 = a2 = a3 = 0.0
            for k in range(n2):
                a = np.float64(z[i, j, k])
                b = r[i, j, k]
                a1 += a
                a2 += a * b
                a3 += b
            s1 += a1
            s2 += a2
            s3 += a3
        out[0, i], out[1, i], out[2, i] = s1, s2, s3


@njit(parallel=True, cache=True, fastmath=True)
def _direction(p, z, shift, beta):
    """p = (z - shift) + beta p."""
    n0, n1, n2 = p.shape
    for i in prange(n0):
        for j in range(n1):
            for k in range(n2):
                p[i, j, k] = (z[i, j, k] - shift) + beta * p[i, j, k]


@njit(parallel=True, cache=True, fastmath=True)
def _scale_spec(R, l0, l1, l2, s):
    """The spectrum over k0 times the eigenvalues of the Laplacian (s = 1 / k0); the mean is dropped."""
    n0, n1, n2 = R.shape
    for i in prange(n0):
        for j in range(n1):
            a = l0[i] + l1[j]
            for k in range(n2):
                d = a + l2[k]
                R[i, j, k] *= np.float32(s / d) if d > 0.0 else np.float32(0.0)


@njit(cache=True)
def _finish_slab(i, u, labels, cmask, use_c, T, nlab, m, direction, half, q, qs, out, E):
    n0, n1, n2 = u.shape
    keep = q.shape[0] == n0
    ip = i + 1 if i + 1 < n0 else 0
    im = i - 1 if i > 0 else n0 - 1
    x1, x0, y1, y0, z1 = np.empty(n2), np.empty(n2), np.empty(n2), np.empty(n2), np.empty(n2)
    e = np.zeros(nlab + 1)
    s = np.zeros(3)
    g0, g1, g2 = (1.0 if direction == 0 else 0.0), (1.0 if direction == 1 else 0.0), (1.0 if direction == 2 else 0.0)
    _row(T[1], nlab, m, labels[i, n1 - 1], labels[i, 0], cmask[i, n1 - 1] if use_c else cmask[0, 0], 1, use_c,
         n2, y0)
    for j in range(n1):
        jp = j + 1 if j + 1 < n1 else 0
        jm = j - 1 if j > 0 else n1 - 1
        la, lx, ly = labels[i, j], labels[ip, j], labels[i, jp]
        cm = cmask[i, j] if use_c else cmask[0, 0]
        _row(T[0], nlab, m, la, lx, cm, 0, use_c, n2, x1)
        _row(T[0], nlab, m, labels[im, j], la, cmask[im, j] if use_c else cm, 0, use_c, n2, x0)
        _row(T[1], nlab, m, la, ly, cm, 1, use_c, n2, y1)
        _row_z(T[2], nlab, m, la, cm, use_c, n2, z1)
        l0 = l1 = l2 = 0.0
        for k in range(n2):
            kp = k + 1 if k + 1 < n2 else 0
            km = k - 1 if k > 0 else n2 - 1
            c = u[i, j, k]
            a = np.int64(la[k])
            fx = x1[k] * (u[ip, j, k] - c + g0)
            fy = y1[k] * (u[i, jp, k] - c + g1)
            fz = z1[k] * (u[i, j, kp] - c + g2)
            l0 += fx
            l1 += fy
            l2 += fz
            for ax in range(3):
                b = np.int64(lx[k] if ax == 0 else ly[k] if ax == 1 else la[kp])
                f, kf = (fx, x1[k]) if ax == 0 else (fy, y1[k]) if ax == 1 else (fz, z1[k])
                q2 = f * f
                e[a] += q2 * half[ax, a]
                e[b] += q2 * half[ax, b]
                extra = 1.0 / kf - half[ax, a] - half[ax, b]
                if extra > 0.0:
                    e[nlab] += q2 * extra
            if keep:
                q[i, j, k, 0] = -0.5 * qs * (fx + x0[k] * (c - u[im, j, k] + g0))
                q[i, j, k, 1] = -0.5 * qs * (fy + y0[k] * (c - u[i, jm, k] + g1))
                q[i, j, k, 2] = -0.5 * qs * (fz + z1[km] * (c - u[i, j, km] + g2))
        s[0] += l0
        s[1] += l1
        s[2] += l2
        y0, y1 = y1, y0
    out[:, i] = s
    E[:, i] = e


@njit(parallel=True, cache=True)
def _finish(u, labels, cmask, use_c, T, nlab, m, direction, half, q, qs, out, E):
    """Per slab of the converged field: the flux through the + faces of each axis (out), the energy of each label and
    of the interfaces (E, conduction._energy), and, when q has cells, the cell flux -(q- + q+) / 2 times qs.
    half: 0.5 / value (3, nlab)."""
    for i in prange(labels.shape[0]):
        _finish_slab(np.int64(i), u, labels, cmask, use_c, T, nlab, m, direction, half, q, qs, out, E)


def solve(labels, vx, direction, scale, rp, rc, cmask, tol=1e-7, maxiter=20000, callback=None, should_stop=None,
          workers=None, threads=None, flux_h=None, links=None):
    """The periodic cell problem of conduction.solve_direction. labels uint8 (n0, n1, n2); vx (3, nlab) the values
    along x, y, z over `scale`; rp (nlab, nlab) and rc (nlab, nlab, classes) or None the resistances times `scale`;
    cmask uint8 or None. threads: a function giving the FFT's threads of the moment when workers is None. links:
    (i, j, d, g over scale) from conduction.links_prep, or None. Returns conduction.solve_direction's dict."""
    nlab = vx.shape[1]
    use_c = cmask is not None and rc is not None
    T, m = face_table(vx, rp, rc if use_c else None)
    shape = labels.shape
    n0, n1, n2 = shape
    ncell = float(labels.size)
    cm = cmask if use_c else np.zeros((1, 1, n2), np.uint8)
    a3, a1 = np.empty((3, n0)), np.empty(n0)
    args = (labels, cm, use_c, T, nlab, m)

    r = np.empty(shape)
    _load(r, *args, direction, a3)
    if links is not None:
        li, lj, ld, lg = links
        rf = r.reshape(-1)
        t = lg * ld[:, direction]
        np.add.at(rf, li, t)                          # the links' load: their sum is zero, the mean stays
        np.add.at(rf, lj, -t)
        uv, inv = np.unique(np.concatenate([li, lj]), return_inverse=True)
        iu, ju = inv[:len(li)], inv[len(li):]
    k0 = math.sqrt(float(a3[1].min()) * float(a3[2].max()))
    z = np.empty(shape, np.float32)
    _shift(r, z, float(a3[0].sum()) / ncell, a1)
    bnorm = math.sqrt(float(a1.sum()))
    l0, l1 = (4.0 * np.sin(np.pi * np.arange(n) / n) ** 2 for n in (n0, n1))
    l2 = 4.0 * np.sin(np.pi * np.arange(n2 // 2 + 1) / n2) ** 2
    box = [z]
    del z

    def precond():
        """box[0] = M^-1 box[0]; one real and one complex array alive at a time."""
        w = workers if workers is not None else threads()
        z = box.pop()
        R = sfft.rfftn(z, workers=w)
        del z
        _scale_spec(R, l0, l1, l2, 1.0 / k0)
        R = sfft.ifftn(R, axes=(0, 1), workers=w, overwrite_x=True)
        box.append(sfft.irfft(R, n=n2, axis=2, workers=w))

    u = np.zeros(shape)
    t0 = time.time()
    it, res, history = 0, 0.0, []
    converged = bnorm == 0.0
    snap = getattr(callback, "snapshot", None)               # the live view (mpsim/live.py)
    if not converged:
        precond()
        _zr(box[0], r, a3)
        s_z, s_rz, s_r = (float(v) for v in a3.sum(axis=1))
        m_z = s_z / ncell
        rz = s_rz - m_z * s_r
        p = np.zeros(shape)
        _direction(p, box[0], m_z, 0.0)
        told = asked = time.time()
        for it in range(1, maxiter + 1):
            _apply_dots(p, *args, a3)
            # the mean of A p is taken out (the periodic problem fixes it): p.(Ap - m) = p.Ap - m sum(p)
            s_ap, s_pap, s_p = (float(v) for v in a3.sum(axis=1))
            if links is not None:
                pf = p.reshape(-1)
                dp = pf[li] - pf[lj]
                dl = lg * dp
                s_pap += float(dl @ dp)               # the links' share of p.Ap (their sum of A p is zero)
            m_ap = s_ap / ncell
            pap = s_pap - m_ap * s_p
            if not pap > 0:
                break
            _step(u, r, p, box[0], rz / pap, m_ap, *args, a1)
            rr = float(a1.sum())
            if links is not None:
                # the residual at the links' voxels: less alpha times their part of A p
                delta = np.zeros(len(uv))
                np.add.at(delta, iu, dl)
                np.add.at(delta, ju, -dl)
                rf = r.reshape(-1)
                old = rf[uv]
                new = old - (rz / pap) * delta
                rf[uv] = new
                box[0].reshape(-1)[uv] = new
                rr += float(new @ new - old @ old)
            res = math.sqrt(max(rr, 0.0)) / bnorm
            if it % 5 == 0 or it == 1:
                history.append((it, res))
            if res < tol:
                converged = True
                break
            now = time.time()
            if callback is not None and (it % 10 == 0 or now - told > 2.0):
                told = now
                callback(it, res)
                if snap is not None:
                    snap(u, it, res)
            if should_stop is not None and (it % 25 == 0 or now - asked > 1.0):
                asked = now
                if should_stop():
                    raise InterruptedError
            precond()
            _zr(box[0], r, a3)
            s_z, s_rz, s_r = (float(v) for v in a3.sum(axis=1))
            m_z = s_z / ncell
            rz_new = s_rz - m_z * s_r
            _direction(p, box[0], m_z, rz_new / rz)
            rz = rz_new
        del p
    seconds = time.time() - t0
    box.clear()
    del r
    _zr(u, u, a3)
    _direction(u, u, float(a3[0].sum()) / ncell, 0.0)        # the mean of the potential is zero
    if snap is not None:
        snap(u, it, res, True)

    # the fluxes, the energy split and the cell flux in one pass: 1 K (1 V) over the RVE is 1 / n per voxel
    n = shape[direction]
    q = np.empty(shape + (3,), np.float32) if flux_h is not None else np.empty((0, 1, 1, 3), np.float32)
    E = np.empty((nlab + 1, n0))
    _finish(u, *args, direction, 0.5 / vx, q, (scale / (n * flux_h)) if flux_h is not None else 0.0, a3, E)
    col = a3.sum(axis=1) / ncell
    E = E.sum(axis=1) / ncell
    if links is not None:
        # the links' flux and energy (their dissipation counts with the interfaces)
        uf = u.reshape(-1)
        dphi = uf[lj] - uf[li] + ld[:, direction]
        col += ((lg * dphi) @ ld) / ncell
        E[nlab] += float(lg @ (dphi * dphi)) / ncell
    tot = max(float(E.sum()), 1e-300)
    # the value along the gradient is the energy of the field, E: of the converged field the two are equal, and of one
    # stopped at `tol` the energy is off by the square of what the flux is off by (a laminate at 1e-6: 1e-13 against
    # 1e-7 - in exact conjugate gradients the two agree throughout, with the single-precision FFT they do not)
    gap = float(abs(tot - col[direction]) / max(abs(float(col[direction])), 1e-300))
    col[direction] = tot
    return {
        "column": col * scale, "k_eff": float(col[direction]) * scale,
        "energy_frac": (E[:nlab] / tot).tolist(), "energy_frac_interface": float(E[nlab] / tot),
        "hill_mandel_gap": gap,
        "iterations": it, "residual": res, "converged": bool(converged), "seconds": seconds, "history": history,
        "device": "cpu", "u": u, "q": q if flux_h is not None else None,
    }
