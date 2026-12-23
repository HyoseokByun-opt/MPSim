"""The set-up of the FEM's multigrid on every core (5.18.0).

PyAMG builds the smoothed-aggregation hierarchy of the tetrahedral conduction and elasticity on one core: relaxation of the
near-null-space vectors, the spectral radius of every level, and the sparse products of the prolongation and of the
Galerkin operators - 49 s of a run's first 60 for 2.4 million unknowns, before a solve that then used every core. The
same algorithm here (P. Vanek, J. Mandel, M. Brezina, Computing 56 (1996) 179-196, doi:10.1007/BF02238511; the steps and
defaults of pyamg.smoothed_aggregation_solver): every connection of the node graph strong, PyAMG's standard aggregation and
its fit of the candidates (compiled, a few per cent of the time), the prolongation smoothed by one step of Jacobi,
P = T - 4/3 / rho(D^-1 A) D^-1 A T, and P^T A P - with the products and the relaxation in threaded kernels. The
candidates are relaxed by Chebyshev steps instead of Gauss-Seidel's, which run in order. The hierarchy steers the
iterations; the solution is the linear system's.

Strength of connection (5.18.1, theta > 0). With every connection strong an aggregate mixes a conductor with the insulation
around it, and the coarse levels hold no value of its own for a particle that touches nothing: copper particles loose in the
pore of a sintered paste (contrast 1e6) kept the FEM's solve at its 3000 iterations. With theta the connections
|a_ij| < theta sqrt(a_ii a_jj) are weak (Vanek et al., section 3): they join no aggregate, and the prolongation is smoothed with
the matrix without them (their sum on its diagonal); the Galerkin products keep the whole matrix.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
from numba import get_num_threads, njit, prange
from scipy import sparse


# ---------------------------------------------------------------- the product of two (block-)sparse matrices
@njit(cache=True, parallel=True)
def _count(Ap, Aj, Bp, Bj, ncol, edge, cnt):
    for q in prange(edge.shape[0] - 1):
        mark = np.full(ncol, -1, np.int64)
        for i in range(edge[q], edge[q + 1]):
            c = 0
            for a in range(Ap[i], Ap[i + 1]):
                j = Aj[a]
                for b in range(Bp[j], Bp[j + 1]):
                    k = Bj[b]
                    if mark[k] != i:
                        mark[k] = i
                        c += 1
            cnt[i] = c


@njit(cache=True, parallel=True)
def _fill(Ap, Aj, Ax, Bp, Bj, Bx, ncol, edge, Cp, Cj, Cx):
    br, bk, bc = Ax.shape[1], Ax.shape[2], Bx.shape[2]
    for q in prange(edge.shape[0] - 1):
        pos = np.full(ncol, -1, np.int64)
        for i in range(edge[q], edge[q + 1]):
            p0 = Cp[i]
            p = p0
            for a in range(Ap[i], Ap[i + 1]):
                j = Aj[a]
                for b in range(Bp[j], Bp[j + 1]):
                    k = Bj[b]
                    c = pos[k]
                    if c < p0:
                        c = p
                        pos[k] = p
                        Cj[p] = k
                        for r in range(br):
                            for s in range(bc):
                                Cx[p, r, s] = 0.0
                        p += 1
                    for r in range(br):
                        for t in range(bk):
                            v = Ax[a, r, t]
                            if v != 0.0:
                                for s in range(bc):
                                    Cx[c, r, s] += v * Bx[b, t, s]


def _edges(Ap, n):
    """Chunks of rows of about equal numbers of entries."""
    k = max(1, min(4 * get_num_threads(), n))
    e = np.searchsorted(Ap, np.linspace(0, Ap[-1], k + 1))
    e[0], e[-1] = 0, n
    return np.maximum.accumulate(e).astype(np.int64)


def product(A, B):
    """A B for matrices held as (indptr, indices, data (nnz, br, bc), number of block columns)."""
    Ap, Aj, Ax, _ = A
    Bp, Bj, Bx, nc = B
    n = len(Ap) - 1
    e = _edges(Ap, n)
    cnt = np.zeros(n, np.int64)
    _count(Ap, Aj, Bp, Bj, nc, e, cnt)
    Cp = np.zeros(n + 1, np.int64)
    np.cumsum(cnt, out=Cp[1:])
    Cj = np.empty(Cp[-1], np.int32)
    Cx = np.empty((Cp[-1], Ax.shape[1], Bx.shape[2]))
    _fill(Ap, Aj, Ax, Bp, Bj, Bx, nc, e, Cp, Cj, Cx)
    return Cp, Cj, Cx, nc


@njit(cache=True, parallel=True)
def _smooth_p(Cp, Cj, Cx, Tp, Tj, Tx, dinv, w):
    """C = T - w D^-1 C, in place (C = A T holds every entry of T: A has its diagonal)."""
    br, bc = Cx.shape[1], Cx.shape[2]
    for i in prange(Cp.shape[0] - 1):
        for p in range(Cp[i], Cp[i + 1]):
            for r in range(br):
                for s in range(bc):
                    Cx[p, r, s] *= -w * dinv[br * i + r]
        for t in range(Tp[i], Tp[i + 1]):
            for p in range(Cp[i], Cp[i + 1]):
                if Cj[p] == Tj[t]:
                    for r in range(br):
                        for s in range(bc):
                            Cx[p, r, s] += Tx[t, r, s]
                    break


def _arrays(M):
    """A scipy matrix as the arrays of the kernels (a CSR one as blocks of 1 x 1)."""
    if M.format == "bsr":
        return (np.asarray(M.indptr, np.int64), np.asarray(M.indices, np.int32), np.ascontiguousarray(M.data, float),
                M.shape[1] // M.blocksize[1])
    M = M.tocsr()
    return (np.asarray(M.indptr, np.int64), np.asarray(M.indices, np.int32),
            np.ascontiguousarray(M.data, float).reshape(-1, 1, 1), M.shape[1])


def _matrix(a, shape):
    """The arrays as a scipy matrix: BSR, or CSR for blocks of 1 x 1."""
    if a[2].shape[1:] == (1, 1):
        return sparse.csr_matrix((a[2].reshape(-1), a[1], a[0]), shape=shape)
    return sparse.bsr_matrix((a[2], a[1], a[0]), shape=shape)


@njit(cache=True, parallel=True)
def _strong_count(Ap, Aj, Ax, s, cnt):
    for i in prange(Ap.shape[0] - 1):
        c = 0
        for p in range(Ap[i], Ap[i + 1]):
            j = Aj[p]
            if j == i or abs(Ax[p, 0, 0]) >= s[i] * s[j]:
                c += 1
        cnt[i] = c


@njit(cache=True, parallel=True)
def _strong_fill(Ap, Aj, Ax, s, Fp, Fj, Fx, diag):
    for i in prange(Ap.shape[0] - 1):
        q, at, weak = Fp[i], -1, 0.0
        for p in range(Ap[i], Ap[i + 1]):
            j = Aj[p]
            v = Ax[p, 0, 0]
            if j == i or abs(v) >= s[i] * s[j]:
                if j == i:
                    at = q
                Fj[q], Fx[q, 0, 0] = j, v
                q += 1
            else:
                weak += v
        # the weak connections' sum on the diagonal keeps the row's sum; not where they were nearly all of the row
        if at >= 0:
            v = Fx[at, 0, 0]
            if v + weak > 1e-3 * v:
                Fx[at, 0, 0] = v + weak
            diag[i] = Fx[at, 0, 0]


def _strong(a, dg, theta):
    """The strong part of a scalar matrix held as arrays: (the matrix, its diagonal)."""
    s = np.sqrt(theta * np.abs(dg))
    n = len(dg)
    cnt = np.zeros(n, np.int64)
    _strong_count(a[0], a[1], a[2], s, cnt)
    Fp = np.zeros(n + 1, np.int64)
    np.cumsum(cnt, out=Fp[1:])
    Fj, Fx, diag = np.empty(Fp[-1], np.int32), np.empty((Fp[-1], 1, 1)), np.ones(n)
    _strong_fill(a[0], a[1], a[2], s, Fp, Fj, Fx, diag)
    return (Fp, Fj, Fx, n), diag


def _relax(op, dinv, rho, B, sweeps=4, degree=3):
    """The candidates relaxed towards A B = 0: Chebyshev steps on D^-1 A over [rho / 30, 1.1 rho]."""
    from . import mgsolve as MG
    X = np.ascontiguousarray(B, float).copy()
    zero, R, D = np.zeros_like(X), np.empty_like(X), np.zeros_like(X)
    hi, lo = 1.1 * rho, rho / 30.0
    theta, delta = 0.5 * (hi + lo), 0.5 * (hi - lo)
    sigma = theta / delta
    for _ in range(sweeps):
        r_old = 1.0 / sigma
        MG.resid(op, X, zero, R)
        MG._cheb_step(X, D, R, dinv, 0.0, 1.0 / theta)
        for _q in range(degree - 1):
            MG.resid(op, X, zero, R)
            r_new = 1.0 / (2.0 * sigma - r_old)
            MG._cheb_step(X, D, R, dinv, r_new * r_old, 2.0 * r_new / delta)
            r_old = r_new
    return X


def hierarchy(A, B=None, max_coarse=400, omega=4.0 / 3.0, max_levels=10, theta=0.0):
    """The levels of a smoothed-aggregation hierarchy of the symmetric matrix A (CSR, or BSR with square blocks), as
    PyAMG's solver holds them: .levels[q].A, .P, .R and operator_complexity(). B: the near-null-space vectors
    (constant when None). theta: the limit of a strong connection, for a scalar matrix (0: all are strong)."""
    from pyamg.aggregation.aggregate import standard_aggregation
    from pyamg.aggregation.tentative import fit_candidates
    from . import mgsolve as MG
    A = A if A.format == "bsr" else A.tocsr()
    B = np.ones((A.shape[0], 1)) if B is None else np.asarray(B, float)
    levels = [SimpleNamespace(A=A)]
    nnz = [A.nnz]
    while len(levels) < max_levels:
        A = levels[-1].A
        b = A.blocksize[0] if A.format == "bsr" else 1
        n = A.shape[0] // b
        if n <= max_coarse:
            break
        a = _arrays(A)
        dg = np.asarray(A.diagonal(), float)
        dg[dg == 0] = 1.0
        dinv = 1.0 / dg
        op = MG._op(A)
        rho = MG._rho_lanczos(op, dinv)
        f, finv, frho = a, dinv, rho
        if theta > 0 and b == 1:
            f, fd = _strong(a, dg, theta)
            finv = 1.0 / fd
            frho = MG._rho_lanczos((f[0], f[1], f[2].reshape(-1)), finv)
        graph = sparse.csr_matrix((np.ones(len(f[1])), f[1], np.asarray(f[0], np.int32 if len(f[1]) < 2 ** 31 else np.int64)),
                                  shape=(n, n))
        agg = standard_aggregation(graph)[0]
        del graph
        if len(levels) == 1:
            B = _relax(op, dinv, rho, B)
        T, B = fit_candidates(agg, B)
        t = _arrays(T)
        p = product(f, t)
        _smooth_p(p[0], p[1], p[2], t[0], t[1], t[2], finv, omega / frho)
        del f
        P = _matrix(p, (A.shape[0], T.shape[1]))
        R = P.T.tobsr(blocksize=(T.blocksize[1], b)) if T.format == "bsr" and T.blocksize != (1, 1) else P.T.tocsr()
        levels[-1].P, levels[-1].R, levels[-1].rho = P, R, rho
        c = product(_arrays(R), product(a, p))
        levels.append(SimpleNamespace(A=_matrix(c, (T.shape[1], T.shape[1]))))
        nnz.append(levels[-1].A.nnz)
        if levels[-1].A.shape[0] >= A.shape[0]:
            break
    return SimpleNamespace(levels=levels, operator_complexity=lambda: sum(nnz) / nnz[0])
