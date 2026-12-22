"""The periodic finite volume with turned anisotropic particles, without its arrays (5.18.0).

A particle whose material conducts differently along its axes (hBN and graphite platelets, carbon fibres) carries the tensor
turned with it. The diagonal in the box frame sits on the faces (harmonic, with the interface resistances). The off-diagonal
part k_de acts inside the particle only: with D_d+ = u(+d) - u and D_d- = u - u(-d) towards neighbours of the same particle,
each side weighted 1/2 (w+, w-), a cell adds the energy

    E = k_xy A_x A_y W_z + k_xz A_x A_z W_y + k_yz A_y A_z W_x,     A_d = w+ D_d+ + w- D_d-,   W_d = w+ + w-

With the diagonal of the same weighted sum this is a positive form, and no face carries more of it than the face term holds:
the operator stays symmetric positive definite whatever the tensor. A layer one cell thick has no difference across it, and
its cross terms with that direction drop out.

Up to 5.17.4 conduction.solve_direction held for this three face conductances, three values and six cross terms per voxel, and
one more field: 200 bytes per voxel at the peak, against 38 of a structure without turned particles, and the planning of the
solves side by side counted 40. Here

* a face's conductance is formed from the half resistances of its two cells while the operator runs, the cell's own from its
  label or from its particle;
* the six cross terms of a cell are added to the operator at once, at the cell and its six neighbours: parts of CHUNK slabs
  each, with the slab before and the slab after a part kept aside and added in a second pass. The parts are the same for any
  number of threads, and so are the sums;
* A p is stored (it holds the cross terms), the preconditioner is fvcg.py's, in single precision.

65 bytes per voxel at the peak (rve.FV_TURNED_BYTES), the same field in as many iterations as before, a sixth faster.
"""
from __future__ import annotations

import math
import time

import numpy as np
from numba import njit, prange
from scipy import fft as sfft

from . import fvcg as LEAN

CHUNK = 4                       # slabs of one part (two halo slabs each)


@njit(cache=True, fastmath=True)
def _half(la, aa, hl, hp, ax, out):
    """Half a cell's resistance along ax for a line of cells: of its particle (aa >= 0), or of its label."""
    for k in range(out.shape[0]):
        q = aa[k]
        out[k] = hp[q, ax] if q >= 0 else hl[ax, la[k]]


@njit(cache=True, fastmath=True)
def _cond(ha, hb, la, lb, cm, ax, use_c, use_r, rp, rc, out):
    """The conductances of a line of faces between the cells a and b."""
    n = out.shape[0]
    if not use_r and not use_c:
        for k in range(n):
            out[k] = 1.0 / (ha[k] + hb[k])
        return
    one = rc.shape[2] == 1
    for k in range(n):
        a, b = la[k], lb[k]
        res = ha[k] + hb[k]
        if a != b:
            res += rp[a, b]
        if use_c:
            c = np.int64(cm[k])
            if (c >> ax) & 1:
                res += rc[a, b, 0 if one else c >> 3]
        out[k] = 1.0 / res


@njit(cache=True, fastmath=True)
def _cond_z(h, la, cm, use_c, use_r, rp, rc, h2, l2, out):
    """The conductances of the +z faces along a line (h2, l2: work space)."""
    n = out.shape[0]
    for k in range(n - 1):
        h2[k], l2[k] = h[k + 1], la[k + 1]
    h2[n - 1], l2[n - 1] = h[0], la[0]
    _cond(h, h2, la, l2, cm, 2, use_c, use_r, rp, rc, out)


@njit(cache=True, fastmath=True)
def _base_slab(i, u, g0, g1, g2, labels, aid, hl, hp, rp, rc, cmask, use_c, use_r, out, lohi):
    """The faces' part of A (u + the unit gradient g) in slab i; lohi: the least and the largest conductance of the slab's
    + faces, when it has cells."""
    n0, n1, n2 = u.shape
    ip = i + 1 if i + 1 < n0 else 0
    im = i - 1 if i > 0 else n0 - 1
    h0, h1, h2 = np.empty(n2), np.empty(n2), np.empty(n2)
    hy, hn = np.empty(n2), np.empty(n2)
    x1, x0, y1, y0, z1, w = np.empty(n2), np.empty(n2), np.empty(n2), np.empty(n2), np.empty(n2), np.empty(n2)
    l2 = np.empty(n2, labels.dtype)
    f = np.empty(n2 + 1)
    no = cmask[0, 0]
    _half(labels[i, n1 - 1], aid[i, n1 - 1], hl, hp, 1, hn)
    _half(labels[i, 0], aid[i, 0], hl, hp, 1, hy)
    _cond(hn, hy, labels[i, n1 - 1], labels[i, 0], cmask[i, n1 - 1] if use_c else no, 1, use_c, use_r, rp, rc, y0)
    lo, hi = np.inf, 0.0
    for j in range(n1):
        jp = j + 1 if j + 1 < n1 else 0
        jm = j - 1 if j > 0 else n1 - 1
        la, aa = labels[i, j], aid[i, j]
        cm = cmask[i, j] if use_c else no
        _half(la, aa, hl, hp, 0, h0)
        _half(labels[ip, j], aid[ip, j], hl, hp, 0, h1)
        _half(labels[im, j], aid[im, j], hl, hp, 0, h2)
        _cond(h0, h1, la, labels[ip, j], cm, 0, use_c, use_r, rp, rc, x1)
        _cond(h2, h0, labels[im, j], la, cmask[im, j] if use_c else no, 0, use_c, use_r, rp, rc, x0)
        _half(labels[i, jp], aid[i, jp], hl, hp, 1, hn)
        _cond(hy, hn, la, labels[i, jp], cm, 1, use_c, use_r, rp, rc, y1)
        _half(la, aa, hl, hp, 2, h0)
        _cond_z(h0, la, cm, use_c, use_r, rp, rc, w, l2, z1)
        c, a, b, d, e, o = u[i, j], u[ip, j], u[im, j], u[i, jp], u[i, jm], out[i, j]
        for k in range(n2 - 1):
            f[k + 1] = z1[k] * (c[k + 1] - c[k] + g2)
        f[0] = z1[n2 - 1] * (c[0] - c[n2 - 1] + g2)
        f[n2] = f[0]
        for k in range(n2):
            o[k] = (x1[k] * (c[k] - a[k] - g0) + x0[k] * (c[k] - b[k] + g0) + y1[k] * (c[k] - d[k] - g1)
                    + y0[k] * (c[k] - e[k] + g1) + f[k] - f[k + 1])
        if lohi.shape[0] > 0:
            for k in range(n2):
                lo = min(lo, x1[k], y1[k], z1[k])
                hi = max(hi, x1[k], y1[k], z1[k])
        y0, y1 = y1, y0
        hy, hn = hn, hy
    if lohi.shape[0] > 0:
        lohi[0, i], lohi[1, i] = lo, hi


@njit(cache=True)
def _cross_slab(i, a, b, u, g0, g1, g2, aid, koff, out, lo, hi):
    """dE/du of the cross terms' energy of the turned cells of slab i (u with the unit gradient g) added to out; their
    neighbours outside the part [a, b) into lo (slab a - 1) and hi (slab b)."""
    n0, n1, n2 = u.shape
    ip = i + 1 if i + 1 < n0 else 0
    im = i - 1 if i > 0 else n0 - 1
    up = out[i + 1] if i + 1 < b else hi
    dn = out[i - 1] if i > a else lo
    for j in range(n1):
        jp = j + 1 if j + 1 < n1 else 0
        jm = j - 1 if j > 0 else n1 - 1
        for k in range(n2):
            p = aid[i, j, k]
            if p < 0:
                continue
            kp = k + 1 if k + 1 < n2 else 0
            km = k - 1 if k > 0 else n2 - 1
            c = u[i, j, k]
            wp0 = 0.5 if aid[ip, j, k] == p else 0.0
            wm0 = 0.5 if aid[im, j, k] == p else 0.0
            wp1 = 0.5 if aid[i, jp, k] == p else 0.0
            wm1 = 0.5 if aid[i, jm, k] == p else 0.0
            wp2 = 0.5 if aid[i, j, kp] == p else 0.0
            wm2 = 0.5 if aid[i, j, km] == p else 0.0
            a0 = wp0 * (u[ip, j, k] - c + g0) + wm0 * (c - u[im, j, k] + g0)
            a1 = wp1 * (u[i, jp, k] - c + g1) + wm1 * (c - u[i, jm, k] + g1)
            a2 = wp2 * (u[i, j, kp] - c + g2) + wm2 * (c - u[i, j, km] + g2)
            w0, w1, w2 = wp0 + wm0, wp1 + wm1, wp2 + wm2
            kxy, kxz, kyz = koff[p, 0], koff[p, 1], koff[p, 2]
            s0 = kxy * a1 * w2 + kxz * a2 * w1
            s1 = kxy * a0 * w2 + kyz * a2 * w0
            s2 = kxz * a0 * w1 + kyz * a1 * w0
            out[i, j, k] += (wm0 - wp0) * s0 + (wm1 - wp1) * s1 + (wm2 - wp2) * s2
            up[j, k] += wp0 * s0
            dn[j, k] -= wm0 * s0
            out[i, jp, k] += wp1 * s1
            out[i, jm, k] -= wm1 * s1
            out[i, j, kp] += wp2 * s2
            out[i, j, km] -= wm2 * s2


@njit(parallel=True, cache=True)
def _apply(u, g0, g1, g2, labels, aid, koff, hl, hp, rp, rc, cmask, use_c, use_r, edge, lo, hi, out, lohi):
    """out = A (u + the unit gradient): the parts, then the slabs they kept aside for their neighbours."""
    nc = len(edge) - 1
    for c in prange(nc):
        a, b = edge[c], edge[c + 1]
        lo[c] = 0.0
        hi[c] = 0.0
        _base_slab(a, u, g0, g1, g2, labels, aid, hl, hp, rp, rc, cmask, use_c, use_r, out, lohi)
        for i in range(a, b):
            if i + 1 < b:
                _base_slab(i + 1, u, g0, g1, g2, labels, aid, hl, hp, rp, rc, cmask, use_c, use_r, out, lohi)
            _cross_slab(i, a, b, u, g0, g1, g2, aid, koff, out, lo[c], hi[c])
    for c in prange(nc):
        out[edge[c]] += hi[c - 1 if c > 0 else nc - 1]
        out[edge[c + 1] - 1] += lo[c + 1 if c + 1 < nc else 0]


@njit(parallel=True, cache=True, fastmath=True)
def _dots(ap, p, out):
    """Per slab: sum A p, sum p A p, sum p."""
    n0, n1, n2 = p.shape
    for i in prange(n0):
        s1 = s2 = s3 = 0.0
        for j in range(n1):
            x, y = ap[i, j], p[i, j]
            a1 = a2 = a3 = 0.0
            for k in range(n2):
                a1 += x[k]
                a2 += x[k] * y[k]
                a3 += y[k]
            s1 += a1
            s2 += a2
            s3 += a3
        out[0, i], out[1, i], out[2, i] = s1, s2, s3


@njit(parallel=True, cache=True, fastmath=True)
def _step(u, r, p, ap, z, alpha, shift, out):
    """u += alpha p;  r -= alpha (A p - shift);  z = r in single precision;  |r|^2 per slab."""
    n0, n1, n2 = p.shape
    for i in prange(n0):
        rr = 0.0
        for j in range(n1):
            uu, ru, pu, au, zu = u[i, j], r[i, j], p[i, j], ap[i, j], z[i, j]
            a = 0.0
            for k in range(n2):
                uu[k] += alpha * pu[k]
            for k in range(n2):
                v = ru[k] - alpha * (au[k] - shift)
                ru[k] = v
                a += v * v
            for k in range(n2):
                zu[k] = ru[k]
            rr += a
        out[i] = rr


@njit(cache=True)
def _finish_slab(i, u, g, labels, aid, koff, hl, hp, rp, rc, cmask, use_c, use_r, q, qs, out, E):
    n0, n1, n2 = u.shape
    keep = q.shape[0] == n0
    nlab = E.shape[0] - 1
    ip = i + 1 if i + 1 < n0 else 0
    im = i - 1 if i > 0 else n0 - 1
    h0, h1, h2, h3, w = np.empty(n2), np.empty(n2), np.empty(n2), np.empty(n2), np.empty(n2)
    hy, hn, ho = np.empty(n2), np.empty(n2), np.empty(n2)
    x1, x0, y1, y0, z1 = np.empty(n2), np.empty(n2), np.empty(n2), np.empty(n2), np.empty(n2)
    l2 = np.empty(n2, labels.dtype)
    no = cmask[0, 0]
    e = np.zeros(nlab + 1)
    s = np.zeros(3)
    g0, g1, g2 = g[0], g[1], g[2]
    for j in range(n1):
        jp = j + 1 if j + 1 < n1 else 0
        jm = j - 1 if j > 0 else n1 - 1
        la, aa, lx, ly = labels[i, j], aid[i, j], labels[ip, j], labels[i, jp]
        cm = cmask[i, j] if use_c else no
        _half(la, aa, hl, hp, 0, h0)
        _half(lx, aid[ip, j], hl, hp, 0, h1)
        _half(labels[im, j], aid[im, j], hl, hp, 0, h2)
        _cond(h0, h1, la, lx, cm, 0, use_c, use_r, rp, rc, x1)
        _cond(h2, h0, labels[im, j], la, cmask[im, j] if use_c else no, 0, use_c, use_r, rp, rc, x0)
        _half(la, aa, hl, hp, 1, hy)
        _half(ly, aid[i, jp], hl, hp, 1, hn)
        _half(labels[i, jm], aid[i, jm], hl, hp, 1, ho)
        _cond(hy, hn, la, ly, cm, 1, use_c, use_r, rp, rc, y1)
        _cond(ho, hy, labels[i, jm], la, cmask[i, jm] if use_c else no, 1, use_c, use_r, rp, rc, y0)
        _half(la, aa, hl, hp, 2, h3)
        _cond_z(h3, la, cm, use_c, use_r, rp, rc, w, l2, z1)
        for k in range(n2):
            kp = k + 1 if k + 1 < n2 else 0
            km = k - 1 if k > 0 else n2 - 1
            c = u[i, j, k]
            a = np.int64(la[k])
            dx, dy, dz = u[ip, j, k] - c + g0, u[i, jp, k] - c + g1, u[i, j, kp] - c + g2
            bx, by, bz = c - u[im, j, k] + g0, c - u[i, jm, k] + g1, c - u[i, j, km] + g2
            fx, fy, fz = x1[k] * dx, y1[k] * dy, z1[k] * dz
            s[0] += fx
            s[1] += fy
            s[2] += fz
            for ax in range(3):
                if ax == 0:
                    b, f, kf, ra, rb = np.int64(lx[k]), fx, x1[k], h0[k], h1[k]
                elif ax == 1:
                    b, f, kf, ra, rb = np.int64(ly[k]), fy, y1[k], hy[k], hn[k]
                else:
                    b, f, kf, ra, rb = np.int64(la[kp]), fz, z1[k], h3[k], h3[kp]
                q2 = f * f
                e[a] += q2 * ra
                e[b] += q2 * rb
                extra = 1.0 / kf - ra - rb
                if extra > 0.0:
                    e[nlab] += q2 * extra
            c0 = c1 = c2 = 0.0
            p = aa[k]
            if p >= 0:
                wp0 = 0.5 if aid[ip, j, k] == p else 0.0
                wm0 = 0.5 if aid[im, j, k] == p else 0.0
                wp1 = 0.5 if aid[i, jp, k] == p else 0.0
                wm1 = 0.5 if aid[i, jm, k] == p else 0.0
                wp2 = 0.5 if aid[i, j, kp] == p else 0.0
                wm2 = 0.5 if aid[i, j, km] == p else 0.0
                a0, a1, a2 = wp0 * dx + wm0 * bx, wp1 * dy + wm1 * by, wp2 * dz + wm2 * bz
                w0, w1, w2 = wp0 + wm0, wp1 + wm1, wp2 + wm2
                kxy, kxz, kyz = koff[p, 0], koff[p, 1], koff[p, 2]
                s0 = kxy * a1 * w2 + kxz * a2 * w1
                s1 = kxy * a0 * w2 + kyz * a2 * w0
                s2 = kxz * a0 * w1 + kyz * a1 * w0
                c0, c1, c2 = w0 * s0, w1 * s1, w2 * s2                    # the cross terms' share of the cell's flux
                s[0] += c0
                s[1] += c1
                s[2] += c2
                e[a] += s0 * a0 + s1 * a1 + s2 * a2
            if keep:
                q[i, j, k, 0] = -qs * (0.5 * (fx + x0[k] * bx) + c0)
                q[i, j, k, 1] = -qs * (0.5 * (fy + y0[k] * by) + c1)
                q[i, j, k, 2] = -qs * (0.5 * (fz + z1[km] * bz) + c2)
    out[:, i] = s
    E[:, i] = e


@njit(parallel=True, cache=True)
def _finish(u, g, labels, aid, koff, hl, hp, rp, rc, cmask, use_c, use_r, q, qs, out, E):
    """Per slab of the converged field: the flux through the + faces and of the cross terms (out), the energy of every label
    and of the interfaces (E, twice the energy as conduction._energy counts it), and the cell flux times qs."""
    for i in prange(u.shape[0]):
        _finish_slab(np.int64(i), u, g, labels, aid, koff, hl, hp, rp, rc, cmask, use_c, use_r, q, qs, out, E)


def solve(labels, v, aniso, direction, scale, rp, rc, cmask, tol=1e-7, maxiter=20000, callback=None, should_stop=None,
          workers=None, threads=None, flux_h=None, links=None):
    """The periodic cell problem of conduction.solve_direction with turned particles (aniso: "aid", "K", "label_axes", in the
    units of the values). labels uint8 (n0, n1, n2); v the value of every label over `scale`; rp (nlab, nlab) and rc (nlab,
    nlab, classes) or None the resistances times `scale`; cmask uint8 or None. threads: a function giving the FFT's threads
    of the moment when workers is None. links: conduction.links_prep's, or None. Returns solve_direction's dict."""
    from . import conduction as CD
    shape = labels.shape
    n0, n1, n2 = shape
    nlab = len(v)
    ncell = float(labels.size)
    aid = np.ascontiguousarray(aniso["aid"], dtype=np.int32)
    K = np.asarray(aniso["K"], float) / scale
    vx = np.stack([v, v, v])
    for li, ax in (aniso.get("label_axes") or {}).items():
        vx[:, int(li)] = np.asarray(ax, float) / scale
    hl = 0.5 / vx
    hp = np.ascontiguousarray(0.5 / np.stack([K[:, 0, 0], K[:, 1, 1], K[:, 2, 2]], axis=1))
    koff = np.ascontiguousarray(np.stack([K[:, 0, 1], K[:, 0, 2], K[:, 1, 2]], axis=1))
    use_c, use_r = cmask is not None and rc is not None, bool(np.any(rp != 0.0))
    cm = cmask if use_c else np.zeros((1, 1, n2), np.uint8)
    rc3 = rc if use_c else np.zeros((nlab, nlab, 1))
    edge = np.append(np.arange(0, n0, CHUNK), n0).astype(np.int64)
    nc = len(edge) - 1
    lo, hi = np.empty((nc, n1, n2)), np.empty((nc, n1, n2))
    args = (labels, aid, koff, hl, hp, rp, rc3, cm, use_c, use_r, edge, lo, hi)
    a3, a1 = np.empty((3, n0)), np.empty(n0)
    g = np.zeros(3)
    g[direction] = 1.0
    none = np.empty((0, 1))

    # the load of the unit gradient: minus the operator on it
    u = np.zeros(shape)
    r = np.empty(shape)
    _apply(u, g[0], g[1], g[2], *args, r, a3)
    k0 = math.sqrt(float(a3[0].min()) * float(a3[1].max()))
    np.negative(r, out=r)
    if links is not None:
        CD.links_load(links, direction, r)
    z = np.empty(shape, np.float32)
    LEAN._zr(r, r, a3)
    LEAN._shift(r, z, float(a3[0].sum()) / ncell, a1)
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
        LEAN._scale_spec(R, l0, l1, l2, 1.0 / k0)
        R = sfft.ifftn(R, axes=(0, 1), workers=w, overwrite_x=True)
        box.append(sfft.irfft(R, n=n2, axis=2, workers=w))

    t0 = time.time()
    it, res, history = 0, 0.0, []
    converged = bnorm == 0.0
    snap = getattr(callback, "snapshot", None)               # the live view (mpsim/live.py)
    if not converged:
        precond()
        LEAN._zr(box[0], r, a3)
        s_z, s_rz, s_r = (float(x) for x in a3.sum(axis=1))
        m_z = s_z / ncell
        rz = s_rz - m_z * s_r
        p, ap = np.zeros(shape), np.empty(shape)
        LEAN._direction(p, box[0], m_z, 0.0)
        told = asked = time.time()
        for it in range(1, maxiter + 1):
            _apply(p, 0.0, 0.0, 0.0, *args, ap, none)
            if links is not None:
                CD.links_apply(links, p, ap)
            _dots(ap, p, a3)
            # the mean of A p is taken out (the periodic problem fixes it): p.(Ap - m) = p.Ap - m sum(p)
            s_ap, s_pap, s_p = (float(x) for x in a3.sum(axis=1))
            m_ap = s_ap / ncell
            pap = s_pap - m_ap * s_p
            if not pap > 0:
                break
            _step(u, r, p, ap, box[0], rz / pap, m_ap, a1)
            res = math.sqrt(max(float(a1.sum()), 0.0)) / bnorm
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
            LEAN._zr(box[0], r, a3)
            s_z, s_rz, s_r = (float(x) for x in a3.sum(axis=1))
            m_z = s_z / ncell
            rz_new = s_rz - m_z * s_r
            LEAN._direction(p, box[0], m_z, rz_new / rz)
            rz = rz_new
        del p, ap
    seconds = time.time() - t0
    box.clear()
    del r, lo, hi, args
    LEAN._zr(u, u, a3)
    LEAN._direction(u, u, float(a3[0].sum()) / ncell, 0.0)        # the mean of the potential is zero
    if snap is not None:
        snap(u, it, res, True)

    n = shape[direction]
    q = np.empty(shape + (3,), np.float32) if flux_h is not None else np.empty((0, 1, 1, 3), np.float32)
    E = np.empty((nlab + 1, n0))
    _finish(u, g, labels, aid, koff, hl, hp, rp, rc3, cm, use_c, use_r, q,
            (scale / (n * flux_h)) if flux_h is not None else 0.0, a3, E)
    col = a3.sum(axis=1) / ncell
    E = E.sum(axis=1) / ncell
    if links is not None:
        fl, el = CD.links_flux(links, u, direction)           # their dissipation counts with the interfaces
        col += fl / ncell
        E[nlab] += el / ncell
    tot = max(float(E.sum()), 1e-300)
    gap = float(abs(tot - col[direction]) / max(abs(float(col[direction])), 1e-300))
    col[direction] = tot                                      # from the energy of the field (fvcg.solve)
    return {
        "column": col * scale, "k_eff": float(col[direction]) * scale,
        "energy_frac": (E[:nlab] / tot).tolist(), "energy_frac_interface": float(E[nlab] / tot),
        "hill_mandel_gap": gap,
        "iterations": it, "residual": res, "converged": bool(converged), "seconds": seconds, "history": history,
        "device": "cpu", "u": u, "q": q if flux_h is not None else None,
    }
