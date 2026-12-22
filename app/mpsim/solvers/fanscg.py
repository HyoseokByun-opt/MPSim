"""The arithmetic of FANS (fans.py) for large grids (5.17.0): the element operator, the preconditioner's symbol and the
conjugate-gradient loop, with what a large grid cannot afford left out.

The discretisation is the same - one trilinear hexahedron per voxel, 2 x 2 x 2 Gauss points (with B-bar on request) -
and so is the preconditioner, the exact inverse of a homogeneous reference medium in Fourier space (Leuschner and
Fritzen, Comput. Mech. 62 (2018) 359-392). What changed is how they are evaluated:

* The operator works in the modes of the element instead of its 24 x 24 matrix. A trilinear field has the gradient
  g at the centre and the mixed terms xy, yz, xz, xyz; the monomials 1, x, y, z, xy, yz, xz that make up its strain
  are orthogonal over the voxel, so the stiffness falls apart into one small product per monomial (weights 1, 1/12 and
  1/144, the values of the 2 x 2 x 2 Gauss rule, which is exact for them). About 250 operations per voxel instead of
  1,150, and the same result to rounding.
* The symbol of the reference medium is real and symmetric (the voxel element has the symmetry of the cube): six
  numbers from cos and sin of the three angles instead of 27 complex 3 x 3 blocks.
* The search direction, the residual and the preconditioner are stored in single precision when the tolerance is 1e-6
  or larger, the displacement always in double; every product and sum is formed in double precision. The rounding of
  the residual is 1e-7 of the load, below such a tolerance; a tighter one keeps everything in double precision.
* K p is stored in the memory of the preconditioned residual, which is free at that moment.

The work on a slab is a function of its own, called from the parallel loop: with the line buffers allocated in the body
of that loop, Numba 0.64 compiled it to wrong sums (the self-test compares the operator with the element matrices).

About 70 bytes per voxel at the peak instead of 300. The GPU version of the same algorithm is amr/src/Fans.cpp.
"""
from __future__ import annotations

import math
import time

import numpy as np
from numba import get_num_threads, njit, prange
from scipy import fft as sfft

BYTES_PER_VOXEL = 70        # labels 1, x 24, r p 24, the spectrum and the preconditioned residual 12 + 4 (single)
SINGLE_TOL = 1e-6           # the smallest tolerance for which r, p and the preconditioner are in single precision


def lame_modes(lam, mu, bbar):
    """Per material: lambda, mu and the lambda of the strain modes beyond the centre's - the same, or -2 mu / 3 for
    B-bar elements, whose volumetric strain is the centre's at every Gauss point."""
    lam, mu = np.asarray(lam, float), np.asarray(mu, float)
    return np.ascontiguousarray(np.stack([lam, mu, -2.0 * mu / 3.0 if bbar else lam], axis=1))


@njit(cache=True, fastmath=True)
def _modes_in(u, i, ip, j, jp, n2, A, X, Y, Z):
    """Of the four node lines around an element line: their sum, the differences along x and y and the mixed one."""
    for c in range(3):
        a, b, d, e = u[c, i, j], u[c, ip, j], u[c, i, jp], u[c, ip, jp]
        Ac, Xc, Yc, Zc = A[c], X[c], Y[c], Z[c]
        for k in range(n2):
            s0, s1 = np.float64(a[k]) + b[k], np.float64(d[k]) + e[k]
            t0, t1 = np.float64(b[k]) - a[k], np.float64(e[k]) - d[k]
            Ac[k] = s0 + s1
            Yc[k] = s1 - s0
            Xc[k] = t0 + t1
            Zc[k] = t1 - t0
        Ac[n2], Xc[n2], Yc[n2], Zc[n2] = Ac[0], Xc[0], Yc[0], Zc[0]


@njit(cache=True, fastmath=True)
def _modes_out(FA, FX, FY, FZ, C, N, j, jp, n2):
    """The force modes of an element line added to its four node lines (C: this slab's nodes, N: the next one's)."""
    for c in range(3):
        f00, f01, f10, f11 = C[c, j], C[c, jp], N[c, j], N[c, jp]
        Ac, Xc, Yc, Zc = FA[c], FX[c], FY[c], FZ[c]
        for k in range(n2):
            s, t = Ac[k] - Xc[k], Yc[k] - Zc[k]
            f00[k] += s - t
            f01[k] += s + t
        for k in range(n2):
            s, t = Ac[k] + Xc[k], Yc[k] + Zc[k]
            f10[k] += s - t
            f11[k] += s + t


@njit(cache=True, fastmath=True)
def _element_line(la, P, n2, A, X, Y, Z, FA, FX, FY, FZ):
    """The force modes of every element of a line from its displacement modes."""
    A0, A1, A2 = A[0], A[1], A[2]
    X0, X1, X2 = X[0], X[1], X[2]
    Y0, Y1, Y2 = Y[0], Y[1], Y[2]
    Z0, Z1, Z2 = Z[0], Z[1], Z[2]
    W1, W2 = 1.0 / 12.0, 1.0 / 144.0
    a0 = a1 = a2 = x0 = x1 = x2 = y0 = y1 = y2 = z0 = z1 = z2 = 0.0       # what element k - 1 gives to node k
    for k in range(n2):
        m = la[k]
        lam, mu, lm = P[m, 0], P[m, 1], P[m, 2]
        q = k + 1
        # the gradient at the centre and the mixed modes of the three components
        gx0, gx1, gx2 = 0.25 * (X0[k] + X0[q]), 0.25 * (X1[k] + X1[q]), 0.25 * (X2[k] + X2[q])
        gy0, gy1, gy2 = 0.25 * (Y0[k] + Y0[q]), 0.25 * (Y1[k] + Y1[q]), 0.25 * (Y2[k] + Y2[q])
        gz0, gz1, gz2 = 0.25 * (A0[q] - A0[k]), 0.25 * (A1[q] - A1[k]), 0.25 * (A2[q] - A2[k])
        xy0, xy1, xy2 = 0.5 * (Z0[k] + Z0[q]), 0.5 * (Z1[k] + Z1[q]), 0.5 * (Z2[k] + Z2[q])
        xz0, xz1, xz2 = 0.5 * (X0[q] - X0[k]), 0.5 * (X1[q] - X1[k]), 0.5 * (X2[q] - X2[k])
        yz0, yz1, yz2 = 0.5 * (Y0[q] - Y0[k]), 0.5 * (Y1[q] - Y1[k]), 0.5 * (Y2[q] - Y2[k])
        h0, h1, h2 = Z0[q] - Z0[k], Z1[q] - Z1[k], Z2[q] - Z2[k]
        # monomial 1
        tr = lam * (gx0 + gy1 + gz2)
        s00, s11, s22 = tr + 2.0 * mu * gx0, tr + 2.0 * mu * gy1, tr + 2.0 * mu * gz2
        s01, s02, s12 = mu * (gy0 + gx1), mu * (gz0 + gx2), mu * (gz1 + gy2)
        # monomials x, y, z (weight 1/12)
        m1, l1 = W1 * mu, W1 * lm
        tr = l1 * (xy1 + xz2)
        fxy1, fxz2 = tr + 2.0 * m1 * xy1, tr + 2.0 * m1 * xz2
        t12 = m1 * (xz1 + xy2)
        fxy0, fxz0, fxy2, fxz1 = m1 * xy0, m1 * xz0, t12, t12
        tr = l1 * (xy0 + yz2)
        t02 = m1 * (yz0 + xy2)
        fxy0 += tr + 2.0 * m1 * xy0
        fxy1 += m1 * xy1
        fxy2 += t02
        fyz0, fyz1, fyz2 = t02, m1 * yz1, tr + 2.0 * m1 * yz2
        tr = l1 * (xz0 + yz1)
        t01 = m1 * (yz0 + xz1)
        fxz0 += tr + 2.0 * m1 * xz0
        fxz1 += t01
        fxz2 += m1 * xz2
        fyz0 += t01
        fyz1 += tr + 2.0 * m1 * yz1
        fyz2 += m1 * yz2
        # monomials yz, xz, xy (weight 1/144)
        w = W2 * (lm + 4.0 * mu)
        h0, h1, h2 = w * h0, w * h1, w * h2
        # to the modes of the node lines: node k takes the elements k - 1 and k
        u0, u1, u2 = 0.25 * s02, 0.25 * s12, 0.25 * s22
        FA[0, k], FA[1, k], FA[2, k] = a0 - u0, a1 - u1, a2 - u2
        a0, a1, a2 = u0, u1, u2
        u0, u1, u2 = 0.25 * s00, 0.25 * s01, 0.25 * s02
        v0, v1, v2 = 0.5 * fxz0, 0.5 * fxz1, 0.5 * fxz2
        FX[0, k], FX[1, k], FX[2, k] = x0 + u0 - v0, x1 + u1 - v1, x2 + u2 - v2
        x0, x1, x2 = u0 + v0, u1 + v1, u2 + v2
        u0, u1, u2 = 0.25 * s01, 0.25 * s11, 0.25 * s12
        v0, v1, v2 = 0.5 * fyz0, 0.5 * fyz1, 0.5 * fyz2
        FY[0, k], FY[1, k], FY[2, k] = y0 + u0 - v0, y1 + u1 - v1, y2 + u2 - v2
        y0, y1, y2 = u0 + v0, u1 + v1, u2 + v2
        u0, u1, u2 = 0.5 * fxy0, 0.5 * fxy1, 0.5 * fxy2
        FZ[0, k], FZ[1, k], FZ[2, k] = z0 + u0 - h0, z1 + u1 - h1, z2 + u2 - h2
        z0, z1, z2 = u0 + h0, u1 + h1, u2 + h2
    FA[0, 0] += a0
    FA[1, 0] += a1
    FA[2, 0] += a2
    FX[0, 0] += x0
    FX[1, 0] += x1
    FX[2, 0] += x2
    FY[0, 0] += y0
    FY[1, 0] += y1
    FY[2, 0] += y2
    FZ[0, 0] += z0
    FZ[1, 0] += z1
    FZ[2, 0] += z2


@njit(cache=True)
def _apply_slabs(u, labels, P, q0, q1, q2, lo, hi, out):
    """_apply for the node slabs lo .. hi - 1."""
    n0, n1, n2 = labels.shape
    A, X, Y, Z = np.empty((3, n2 + 1)), np.empty((3, n2 + 1)), np.empty((3, n2 + 1)), np.empty((3, n2 + 1))
    FA, FX, FY, FZ = np.empty((3, n2)), np.empty((3, n2)), np.empty((3, n2)), np.empty((3, n2))
    B = np.zeros((2, 3, n1, n2))
    for s in range(lo - 1, hi):
        C, N = B[s & 1], B[1 - (s & 1)]
        i = s if s >= 0 else n0 - 1
        ip = i + 1 if i + 1 < n0 else 0
        for j in range(n1):
            jp = j + 1 if j + 1 < n1 else 0
            _modes_in(u, i, ip, j, jp, n2, A, X, Y, Z)
            _element_line(labels[i, j], P, n2, A, X, Y, Z, FA, FX, FY, FZ)
            _modes_out(FA, FX, FY, FZ, C, N, j, jp, n2)
        if s >= lo:
            d = 0.0
            for c in range(3):
                q = q0 if c == 0 else q1 if c == 1 else q2
                for j in range(n1):
                    ql, cl, ul = q[i, j], C[c, j], u[c, i, j]
                    a = 0.0
                    for k in range(n2):
                        ql[k] = cl[k]
                        a += cl[k] * ul[k]
                    d += a
            out[i] = d
        C[:] = 0.0


@njit(parallel=True, cache=True)
def _apply(u, labels, P, q0, q1, q2, nchunk, out):
    """q = K u and, per slab, sum u q (out). A slab of nodes takes the forces of the element slabs before and after it,
    always in that order: the result does not depend on the number of threads."""
    n0 = labels.shape[0]
    for t in prange(nchunk):
        lo, hi = t * n0 // nchunk, (t + 1) * n0 // nchunk
        if hi > lo:
            _apply_slabs(u, labels, P, q0, q1, q2, lo, hi, out)


@njit(parallel=True, cache=True, fastmath=True)
def _axpy2(x, r, p, q0, q1, q2, a, out):
    """x += a p, r -= a q;  |r|^2 per slab."""
    n0, n1, n2 = q0.shape
    for i in prange(n0):
        s = 0.0
        for c in range(3):
            q = q0 if c == 0 else q1 if c == 1 else q2
            for j in range(n1):
                xl, rl, pl, ql = x[c, i, j], r[c, i, j], p[c, i, j], q[i, j]
                b = 0.0
                for k in range(n2):
                    xl[k] += a * pl[k]
                for k in range(n2):
                    v = rl[k] - a * ql[k]
                    rl[k] = v
                    b += v * v
                s += b
        out[i] = s


@njit(parallel=True, cache=True, fastmath=True)
def _dot_rz(r, z0, z1, z2, out):
    n0, n1, n2 = z0.shape
    for i in prange(n0):
        s = 0.0
        for c in range(3):
            z = z0 if c == 0 else z1 if c == 1 else z2
            for j in range(n1):
                rl, zl = r[c, i, j], z[i, j]
                b = 0.0
                for k in range(n2):
                    b += np.float64(rl[k]) * zl[k]
                s += b
        out[i] = s


@njit(parallel=True, cache=True, fastmath=True)
def _direction(p, z0, z1, z2, beta):
    """p = z + beta p"""
    n0, n1, n2 = z0.shape
    for i in prange(n0):
        for c in range(3):
            z = z0 if c == 0 else z1 if c == 1 else z2
            for j in range(n1):
                pl, zl = p[c, i, j], z[i, j]
                for k in range(n2):
                    pl[k] = zl[k] + beta * pl[k]


@njit(parallel=True, cache=True, fastmath=True)
def _load_residual(r, b0, b1, b2, sign, out):
    """r += sign b;  |r|^2 per slab."""
    n0, n1, n2 = b0.shape
    for i in prange(n0):
        s = 0.0
        for c in range(3):
            b = b0 if c == 0 else b1 if c == 1 else b2
            for j in range(n1):
                rl, bl = r[c, i, j], b[i, j]
                for k in range(n2):
                    v = rl[k] + sign * bl[k]
                    rl[k] = v
                    s += v * v
        out[i] = s


@njit(parallel=True, cache=True)
def _net_force(r, out):
    """Per slab the sum of each component."""
    _, n0, n1, n2 = r.shape
    for i in prange(n0):
        for c in range(3):
            s = 0.0
            for j in range(n1):
                a = 0.0
                for k in range(n2):
                    a += r[c, i, j, k]
                s += a
            out[i, c] = s


@njit(parallel=True, cache=True)
def _less(r, m):
    _, n0, n1, n2 = r.shape
    for i in prange(n0):
        for c in range(3):
            for j in range(n1):
                for k in range(n2):
                    r[c, i, j, k] -= m[c]


def symbol(M):
    """The reference operator's symbol from its stencil (fans.stencil), as polynomials of the cosines of the angles:
    D[a, p, q, s] for the diagonal entry a, sum D cos(x)^p cos(y)^q cos(z)^s, and O[c, p] for the entry of the two axes
    other than c, sin sin (O[c, 0] + O[c, 1] cos(angle c)). Raises ValueError when the stencil is not even and odd as
    the voxel element's is."""
    D, O = np.zeros((3, 2, 2, 2)), np.zeros((3, 2))
    for a in range(3):
        for p in range(2):
            for q in range(2):
                for s in range(2):
                    D[a, p, q, s] = M[1 + p, 1 + q, 1 + s, a, a] * 2 ** (p + q + s)
    for c in range(3):
        a, b = [x for x in range(3) if x != c]
        for p in range(2):
            i = [0, 0, 0]
            i[a] = i[b] = 2
            i[c] = 1 + p
            O[c, p] = -4.0 * M[i[0], i[1], i[2], a, b] * 2 ** p
    # checked at a few angles against the stencil itself
    rng = np.random.default_rng(0)
    for th in rng.uniform(0, 2 * np.pi, (4, 3)):
        w = np.exp(1j * np.add.outer(np.add.outer(th[0] * np.arange(-1, 2), th[1] * np.arange(-1, 2)),
                                     th[2] * np.arange(-1, 2)))
        full = np.einsum("pqs,pqsab->ab", w, M)
        co, si = np.cos(th), np.sin(th)
        S = np.zeros((3, 3))
        for a in range(3):
            S[a, a] = np.einsum("pqs,p,q,s->", D[a], [1, co[0]], [1, co[1]], [1, co[2]])
        for c in range(3):
            a, b = [x for x in range(3) if x != c]
            S[a, b] = S[b, a] = si[a] * si[b] * (O[c, 0] + O[c, 1] * co[c])
        if np.abs(full - S).max() > 1e-9 * np.abs(M).max():
            raise ValueError("the reference stencil has no real symmetric symbol")
    return D, O


@njit(parallel=True, cache=True, fastmath=True)
def _scale_spec(R0, R1, R2, D, O, c0, s0, c1, s1, c2, s2):
    """In place: the spectrum times the inverse of the symbol (the mean is dropped)."""
    n0, n1, n2 = R0.shape
    for i in prange(n0):
        x, sx = c0[i], s0[i]
        for j in range(n1):
            y, sy = c1[j], s1[j]
            a0 = D[0, 0, 0, 0] + x * D[0, 1, 0, 0] + y * D[0, 0, 1, 0] + x * y * D[0, 1, 1, 0]
            a1 = D[0, 0, 0, 1] + x * D[0, 1, 0, 1] + y * D[0, 0, 1, 1] + x * y * D[0, 1, 1, 1]
            b0 = D[1, 0, 0, 0] + x * D[1, 1, 0, 0] + y * D[1, 0, 1, 0] + x * y * D[1, 1, 1, 0]
            b1 = D[1, 0, 0, 1] + x * D[1, 1, 0, 1] + y * D[1, 0, 1, 1] + x * y * D[1, 1, 1, 1]
            g0 = D[2, 0, 0, 0] + x * D[2, 1, 0, 0] + y * D[2, 0, 1, 0] + x * y * D[2, 1, 1, 0]
            g1 = D[2, 0, 0, 1] + x * D[2, 1, 0, 1] + y * D[2, 0, 1, 1] + x * y * D[2, 1, 1, 1]
            d0, d1 = sx * sy * O[2, 0], sx * sy * O[2, 1]
            e = sx * (O[1, 0] + O[1, 1] * y)
            f = sy * (O[0, 0] + O[0, 1] * x)
            u, v, w = R0[i, j], R1[i, j], R2[i, j]
            first = 1 if (i == 0 and j == 0) else 0
            if first:
                u[0] = v[0] = w[0] = 0.0
            for k in range(first, n2):
                z, sz = c2[k], s2[k]
                a, b, g = a0 + a1 * z, b0 + b1 * z, g0 + g1 * z
                d, p, q = d0 + d1 * z, e * sz, f * sz                  # xy, xz, yz
                m00, m01, m02 = b * g - q * q, p * q - d * g, d * q - p * b
                m11, m12, m22 = a * g - p * p, d * p - a * q, a * b - d * d
                h = 1.0 / (a * m00 + d * m01 + p * m02)
                r0, r1, r2 = u[k].real, v[k].real, w[k].real
                i0, i1, i2 = u[k].imag, v[k].imag, w[k].imag
                u[k] = complex(h * (m00 * r0 + m01 * r1 + m02 * r2), h * (m00 * i0 + m01 * i1 + m02 * i2))
                v[k] = complex(h * (m01 * r0 + m11 * r1 + m12 * r2), h * (m01 * i0 + m11 * i1 + m12 * i2))
                w[k] = complex(h * (m02 * r0 + m12 * r1 + m22 * r2), h * (m02 * i0 + m12 * i1 + m22 * i2))


@njit(cache=True)
def _stress_slab(x, labels, C, th, eig, E, sig, eps, i, tot):
    n0, n1, n2 = labels.shape
    has, ws, we = eig.shape[0] == n0, sig.shape[1] == n0, eps.shape[1] == n0
    ip = i + 1 if i + 1 < n0 else 0
    A, X, Y, Z = np.empty((3, n2 + 1)), np.empty((3, n2 + 1)), np.empty((3, n2 + 1)), np.empty((3, n2 + 1))
    e, s = np.empty(6), np.empty(6)
    tot[:] = 0.0
    for j in range(n1):
        jp = j + 1 if j + 1 < n1 else 0
        _modes_in(x, i, ip, j, jp, n2, A, X, Y, Z)
        for k in range(n2):
            m = labels[i, j, k]
            e[0] = 0.25 * (X[0, k] + X[0, k + 1]) + E[0]
            e[1] = 0.25 * (Y[1, k] + Y[1, k + 1]) + E[1]
            e[2] = 0.25 * (A[2, k + 1] - A[2, k]) + E[2]
            e[3] = 0.25 * (A[1, k + 1] - A[1, k] + Y[2, k] + Y[2, k + 1]) + E[3]
            e[4] = 0.25 * (A[0, k + 1] - A[0, k] + X[2, k] + X[2, k + 1]) + E[4]
            e[5] = 0.25 * (Y[0, k] + Y[0, k + 1] + X[1, k] + X[1, k + 1]) + E[5]
            if we:
                for r in range(6):
                    eps[r, i, j, k] = e[r]
            t = th[m] + (eig[i, j, k] if has else 0.0)
            e[0] -= t
            e[1] -= t
            e[2] -= t
            for r in range(6):
                a = 0.0
                for c in range(6):
                    a += C[m, r, c] * e[c]
                s[r] = a
                tot[r] += a
            if ws:
                for r in range(6):
                    sig[r, i, j, k] = s[r]


@njit(parallel=True, cache=True)
def _stress(x, labels, C, th, eig, E, sig, eps, out):
    """Per slab the sum of the voxel stresses C (Bbar u + E - (th + eig) [1 1 1 0 0 0]) (out, n0 x 6); the stresses and
    the total strains of every voxel when sig and eps have its cells."""
    for i in prange(labels.shape[0]):
        _stress_slab(x, labels, C, th, eig, E, sig, eps, np.int64(i), out[i])


def real_type(tol):
    return np.float32 if tol >= SINGLE_TOL else np.float64


def apply(u, labels, P):
    """K u (3, n0, n1, n2), in the precision of u."""
    q = [np.empty(labels.shape, u.dtype) for _ in range(3)]
    _apply(u, labels, P, q[0], q[1], q[2], max(1, get_num_threads()), np.empty(labels.shape[0]))
    return np.stack(q)


class Preconditioner:
    """z = K0^-1 r by FFT; K0 the reference medium with the stencil M (fans.stencil)."""

    def __init__(self, shape, M, workers):
        self.shape, self.workers = shape, workers
        self.D, self.O = symbol(np.asarray(M, float))
        ang = [2.0 * np.pi * np.arange(m) / n for n, m in zip(shape, (shape[0], shape[1], shape[2] // 2 + 1))]
        self.cs = [f(t) for t in ang for f in (np.cos, np.sin)]
        for d, n in enumerate(shape):                                   # sin of the Nyquist angle: zero, not 1e-16
            if n % 2 == 0:
                self.cs[2 * d + 1][n // 2] = 0.0

    def __call__(self, r):
        """[z0, z1, z2] for r (3, n0, n1, n2); at most one component more than the spectrum alive at a time."""
        w = self.workers
        R = [sfft.rfftn(r[c], workers=w) for c in range(3)]
        _scale_spec(R[0], R[1], R[2], self.D, self.O, *self.cs)
        z = []
        for c in range(3):
            S = sfft.ifftn(R[c], axes=(0, 1), workers=w, overwrite_x=True)
            R[c] = None
            z.append(sfft.irfft(S, n=self.shape[2], axis=2, workers=w))
            del S
        return z


def solve(labels, P, pre, b, tol, maxiter, callback=None, should_stop=None, x0=None, bn_floor=0.0, extra=None):
    """The displacement fluctuation x (float64) of the nodal forces b (three components in a list, emptied here), by
    preconditioned conjugate gradients: (x, iterations, relative residual, |b|). bn_floor: a load no larger is the
    round-off of forces that cancel (a uniform material) - x = 0, |b| reported as 0; up to 5.17.1 such a load ran the
    whole maxiter on noise (a resin box compressed step by step took hours). extra: the elements with a material of
    their own beyond the labels' (elfilm.FilmOps, 5.17.3) - extra.apply_add(u, q0, q1, q2) adds their K u to q and
    returns u . (their K u)."""
    shape = labels.shape
    n0 = shape[0]
    T = b[0].dtype
    nch = max(1, get_num_threads())
    a1 = np.empty(n0)
    r = np.zeros((3,) + shape, T)
    _load_residual(r, b[0], b[1], b[2], 1.0, a1)
    bn = math.sqrt(float(a1.sum()))
    if bn <= bn_floor:
        bn = 0.0
    if bn > 0:
        # (5.18.0) the forces of a periodic cell sum to zero; what the round-off of their sum leaves is a net force that
        # no displacement balances, and the residual stopped at it: materials within about 1 % of each other ran the
        # whole maxiter at a tolerance of 1e-6 in single precision (their values were right). Taken out where it matters
        s3 = np.empty((n0, 3))
        _net_force(r, s3)
        net = s3.sum(axis=0) / r[0].size
        if math.sqrt(r[0].size) * float(np.linalg.norm(net)) > 0.05 * tol * bn:
            _less(r, net.astype(T))
    x = np.zeros((3,) + shape)
    it, res = 0, 0.0
    snap = getattr(callback, "snapshot", None)                          # the live view (mpsim/live.py)
    if bn > 0:
        if x0 is not None and np.shape(x0) == x.shape:
            x[...] = x0
            _apply(x, labels, P, b[0], b[1], b[2], nch, a1)
            if extra is not None:
                extra.apply_add(x, b[0], b[1], b[2])
            _load_residual(r, b[0], b[1], b[2], -1.0, a1)
        b.clear()
        z = pre(r)
        p = np.zeros(r.shape, r.dtype)
        _direction(p, z[0], z[1], z[2], 0.0)
        _dot_rz(r, z[0], z[1], z[2], a1)
        rz = float(a1.sum())
        told = asked = time.time()
        for it in range(1, maxiter + 1):
            _apply(p, labels, P, z[0], z[1], z[2], nch, a1)             # q = K p in z's memory
            pq = float(a1.sum())
            if extra is not None:
                pq += extra.apply_add(p, z[0], z[1], z[2])
            if not pq > 0:
                break
            _axpy2(x, r, p, z[0], z[1], z[2], rz / pq, a1)
            res = math.sqrt(max(float(a1.sum()), 0.0)) / bn
            now = time.time()
            if callback is not None and (it % 2 == 0 or res < tol or now - told > 2.0):
                told = now
                callback(it, res)
            if snap is not None and it % 4 == 0:
                snap(x, it, res)
            if res < tol:
                break
            if should_stop is not None and (it % 5 == 0 or now - asked > 1.0):
                asked = now
                if should_stop():
                    raise InterruptedError
            z.clear()
            z = pre(r)
            _dot_rz(r, z[0], z[1], z[2], a1)
            rz_new = float(a1.sum())
            _direction(p, z[0], z[1], z[2], rz_new / rz)
            rz = rz_new
    else:
        b.clear()
    if snap is not None:
        snap(x, it, res, True)
    return x, it, res, bn


def stress(x, labels, C, th, E, eig=None, keep_stress=False, keep_strain=False, dtype=np.float32):
    """(mean stress, stress field or None, total strain field or None) of the fluctuation x."""
    n0 = labels.shape[0]
    none = np.empty((6, 0, 1, 1), dtype)
    sig = np.empty((6,) + labels.shape, dtype) if keep_stress else none
    eps = np.empty((6,) + labels.shape, dtype) if keep_strain else none
    eig = np.ascontiguousarray(eig) if eig is not None else np.empty((0, 1, 1), np.float64)
    out = np.empty((n0, 6))
    _stress(x, labels, C, np.ascontiguousarray(th, float), eig, np.ascontiguousarray(E, float), sig, eps, out)
    return out.sum(axis=0) / labels.size, sig if keep_stress else None, eps if keep_strain else None
