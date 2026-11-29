"""Conjugate gradients with an algebraic-multigrid V-cycle on all cores, for several right-hand sides at once (5.10.0).

PyAMG builds the smoothed-aggregation hierarchy (operators, prolongations); its own cycle and SciPy's products run
on one core. Here the cycle is run with kernels compiled for all cores (Numba), on a block of right-hand sides in
one pass over the matrices: Chebyshev smoothing on the diagonally scaled operator (three products, no ordering
dependence, so it is the same on any number of cores), a dense pseudo-inverse on the coarsest level, and
conjugate gradients with one step length per right-hand side.
"""
from __future__ import annotations

import time

import numpy as np
from numba import njit, prange
from scipy import sparse


@njit(cache=True, parallel=True)
def _mm(indptr, indices, data, X, Y):
    """Y = A X for a block X (n, k)."""
    k = X.shape[1]
    for i in prange(indptr.shape[0] - 1):
        for c in range(k):
            Y[i, c] = 0.0
        for p in range(indptr[i], indptr[i + 1]):
            a = data[p]
            j = indices[p]
            for c in range(k):
                Y[i, c] += a * X[j, c]


@njit(cache=True, parallel=True)
def _resid(indptr, indices, data, X, Bk, Rk):
    """R = B - A X."""
    k = X.shape[1]
    for i in prange(indptr.shape[0] - 1):
        for c in range(k):
            Rk[i, c] = Bk[i, c]
        for p in range(indptr[i], indptr[i + 1]):
            a = data[p]
            j = indices[p]
            for c in range(k):
                Rk[i, c] -= a * X[j, c]


@njit(cache=True, parallel=True)
def _cheb_step(X, D, Rk, dinv, a, b):
    """D = a D + b dinv R;  X += D."""
    k = X.shape[1]
    for i in prange(X.shape[0]):
        for c in range(k):
            D[i, c] = a * D[i, c] + b * dinv[i] * Rk[i, c]
            X[i, c] += D[i, c]


@njit(cache=True, parallel=True)
def _dots(A, Bm, out):
    k = A.shape[1]
    n = A.shape[0]
    nthr = 64
    acc = np.zeros((nthr, k))
    chunk = (n + nthr - 1) // nthr
    for t in prange(nthr):
        for i in range(t * chunk, min(n, (t + 1) * chunk)):
            for c in range(k):
                acc[t, c] += A[i, c] * Bm[i, c]
    for c in range(k):
        s = 0.0
        for t in range(nthr):
            s += acc[t, c]
        out[c] = s


@njit(cache=True, parallel=True)
def _axpy(Y, a, X):
    """Y += X * a (a per column)."""
    k = X.shape[1]
    for i in prange(X.shape[0]):
        for c in range(k):
            Y[i, c] += a[c] * X[i, c]


@njit(cache=True, parallel=True)
def _xpay(X, b, Y):
    """Y = X + Y * b (b per column)."""
    k = X.shape[1]
    for i in prange(X.shape[0]):
        for c in range(k):
            Y[i, c] = X[i, c] + b[c] * Y[i, c]


def _csr(A):
    A = sparse.csr_matrix(A)
    A.sort_indices()
    it = np.int32 if A.nnz < 2 ** 31 - 1 else np.int64             # the column indices: half the memory where they fit
    return A.indptr.astype(np.int64), A.indices.astype(it), np.ascontiguousarray(A.data, float)


@njit(cache=True, parallel=True)
def _mm_b(indptr, indices, data, X, Y):
    """Y = A X for a block-sparse A (BSR: data (nnzb, br, bc)) and a block of vectors X."""
    br, bc = data.shape[1], data.shape[2]
    k = X.shape[1]
    for i in prange(indptr.shape[0] - 1):
        for r in range(br):
            for c in range(k):
                Y[br * i + r, c] = 0.0
        for p in range(indptr[i], indptr[i + 1]):
            j = indices[p]
            for r in range(br):
                for t in range(bc):
                    a = data[p, r, t]
                    if a != 0.0:
                        for c in range(k):
                            Y[br * i + r, c] += a * X[bc * j + t, c]


@njit(cache=True, parallel=True)
def _resid_b(indptr, indices, data, X, Bk, Rk):
    """R = B - A X for a block-sparse A."""
    br, bc = data.shape[1], data.shape[2]
    k = X.shape[1]
    for i in prange(indptr.shape[0] - 1):
        for r in range(br):
            for c in range(k):
                Rk[br * i + r, c] = Bk[br * i + r, c]
        for p in range(indptr[i], indptr[i + 1]):
            j = indices[p]
            for r in range(br):
                for t in range(bc):
                    a = data[p, r, t]
                    if a != 0.0:
                        for c in range(k):
                            Rk[br * i + r, c] -= a * X[bc * j + t, c]


def _op(M):
    """A matrix as the arrays of the kernels: a BSR matrix keeps its blocks (no copy - the arrays are shared with
    the matrix given), any other as CSR."""
    if sparse.issparse(M) and M.format == "bsr" and M.blocksize != (1, 1):
        it = np.int32 if len(M.indices) < 2 ** 31 - 1 else np.int64
        return (np.asarray(M.indptr, np.int64), np.asarray(M.indices, it), np.ascontiguousarray(M.data, float))
    return _csr(M)


def mm(op, X, Y):
    """Y = A X (op: the arrays of _op or _csr)."""
    (_mm_b if op[2].ndim == 3 else _mm)(op[0], op[1], op[2], X, Y)


def resid(op, X, Bk, Rk):
    """R = B - A X."""
    (_resid_b if op[2].ndim == 3 else _resid)(op[0], op[1], op[2], X, Bk, Rk)


def _rho_lanczos(op, dinv, steps=12):
    """The largest eigenvalue of dinv A by Lanczos on dinv^1/2 A dinv^1/2 (the same spectrum), without forming the
    product (a second copy of the matrix) and from a fixed start (the same estimate every run)."""
    n = len(dinv)
    sq = np.sqrt(dinv)
    v = np.random.default_rng(20261128).random(n) + 0.5
    v /= np.linalg.norm(v)
    v_old = np.zeros(n)
    beta_old = 0.0
    al, be = [], []
    x = np.empty((n, 1))
    y = np.empty((n, 1))
    for _ in range(min(steps, n)):
        x[:, 0] = sq * v
        mm(op, x, y)
        w = sq * y[:, 0]
        a = float(v @ w)
        w -= a * v + beta_old * v_old
        b = float(np.linalg.norm(w))
        al.append(a)
        if b < 1e-14 * max(abs(a), 1e-300):
            break
        be.append(b)
        v_old, v, beta_old = v, w / b, b
    T = np.diag(al) + np.diag(be[:len(al) - 1], 1) + np.diag(be[:len(al) - 1], -1)
    return float(np.linalg.eigvalsh(T).max())


class Multigrid:
    """A PyAMG hierarchy as a preconditioner for blocks of vectors. degree: Chebyshev steps before and after."""

    def __init__(self, ml, degree=3):
        from pyamg.util.linalg import approximate_spectral_radius
        self.degree = int(degree)
        self.lv = []
        nlev = len(ml.levels)
        for q, lev in enumerate(ml.levels):
            block = sparse.issparse(lev.A) and lev.A.format == "bsr" and lev.A.blocksize != (1, 1)
            if q == nlev - 1:
                d = {"A": _op(lev.A), "n": lev.A.shape[0]}
                d["pinv"] = np.linalg.pinv(lev.A.toarray(), rcond=1e-10, hermitian=True)
            elif block:
                # a block hierarchy (elasticity, 5.13.0): its matrices are used as PyAMG made them - the CSR copies
                # of 5.10-5.12 doubled the finest operator while the hierarchy was copied - and the level is let go
                # of as soon as it is taken
                d = {"A": _op(lev.A), "n": lev.A.shape[0]}
                dg = np.asarray(lev.A.diagonal(), float)
                dg[dg == 0] = 1.0
                d["dinv"] = 1.0 / dg
                d["rho"] = _rho_lanczos(d["A"], d["dinv"])
                d["P"] = _op(lev.P)
                d["R"] = _op(lev.R)
            else:
                A = sparse.csr_matrix(lev.A)
                d = {"A": _csr(A), "n": A.shape[0]}
                dg = A.diagonal().astype(float)
                dg[dg == 0] = 1.0
                d["dinv"] = 1.0 / dg
                Dm = sparse.diags(d["dinv"])
                d["rho"] = float(approximate_spectral_radius(Dm @ A, tol=1e-2, maxiter=12, restart=1))
                d["P"] = _csr(lev.P)
                d["R"] = _csr(lev.R)
                del A, Dm
            for attr in ("A", "P", "R"):
                if hasattr(lev, attr):
                    setattr(lev, attr, None)
            self.lv.append(d)
        self.work = {}

    def _w(self, q, k, name):
        key = (q, k, name)
        if key not in self.work:
            self.work[key] = np.zeros((self.lv[q]["n"], k))
        return self.work[key]

    def _smooth(self, q, X, Bk, zero):
        """Chebyshev on dinv A, eigenvalues in [rho / 30, 1.1 rho]."""
        lv = self.lv[q]
        k = X.shape[1]
        Rk, D = self._w(q, k, "r"), self._w(q, k, "d")
        hi, lo = 1.1 * lv["rho"], lv["rho"] / 30.0
        theta, delta = 0.5 * (hi + lo), 0.5 * (hi - lo)
        sigma = theta / delta
        rho_old = 1.0 / sigma
        if zero:
            Rk[:] = Bk
        else:
            resid(lv["A"], X, Bk, Rk)
        D[:] = 0.0
        _cheb_step(X, D, Rk, lv["dinv"], 0.0, 1.0 / theta)
        for _ in range(self.degree - 1):
            resid(lv["A"], X, Bk, Rk)
            rho_new = 1.0 / (2.0 * sigma - rho_old)
            _cheb_step(X, D, Rk, lv["dinv"], rho_new * rho_old, 2.0 * rho_new / delta)
            rho_old = rho_new

    def _cycle(self, q, X, Bk):
        lv = self.lv[q]
        if q == len(self.lv) - 1:
            X[:] = lv["pinv"] @ Bk
            return
        k = X.shape[1]
        X[:] = 0.0
        self._smooth(q, X, Bk, True)
        Rk = self._w(q, k, "r2")
        resid(lv["A"], X, Bk, Rk)
        Bc, Xc = self._w(q + 1, k, "b"), self._w(q + 1, k, "x")
        mm(lv["R"], Rk, Bc)
        self._cycle(q + 1, Xc, Bc)
        mm(lv["P"], Xc, Rk)
        X += Rk
        self._smooth(q, X, Bk, False)

    def apply(self, Rk, Z):
        self._cycle(0, Z, Rk)


def pcg(A, Bm, M, tol=1e-8, maxiter=3000, callback=None, should_stop=None, X0=None):
    """A X = B for a block B (n, k): one conjugate-gradient recurrence per column, the products shared.
    A None: the operator of the hierarchy's finest level (no second copy).
    Returns (X, iterations per column, residuals, converged)."""
    t0 = time.time()
    a = M.lv[0]["A"] if A is None else _csr(A)
    Bm = np.ascontiguousarray(Bm, float)
    n, k = Bm.shape
    X = np.zeros((n, k)) if X0 is None else np.ascontiguousarray(X0, float).copy()
    Rk = np.empty((n, k))
    resid(a, X, Bm, Rk)
    Z = np.zeros((n, k))
    Pk = np.zeros((n, k))
    Q = np.zeros((n, k))
    bn = np.empty(k)
    _dots(Bm, Bm, bn)
    bn = np.sqrt(bn)
    bn[bn == 0] = 1.0
    rz = np.empty(k)
    rz_new = np.empty(k)
    pq = np.empty(k)
    rr = np.empty(k)
    its = np.zeros(k, np.int64)
    _dots(Rk, Rk, rr)
    res = np.sqrt(rr) / bn
    active = res > tol
    it = 0
    if active.any():
        M.apply(Rk, Z)
        Pk[:] = Z
        _dots(Rk, Z, rz)
    while active.any() and it < maxiter:
        if should_stop is not None and should_stop():
            raise InterruptedError
        mm(a, Pk, Q)
        _dots(Pk, Q, pq)
        alpha = np.where(active & (pq > 0), rz / np.where(pq > 0, pq, 1.0), 0.0)
        _axpy(X, alpha, Pk)
        _axpy(Rk, -alpha, Q)
        it += 1
        its[active] = it
        _dots(Rk, Rk, rr)
        res = np.where(active, np.sqrt(rr) / bn, res)
        active = active & (res > tol)
        if callback is not None and it % 5 == 0:
            callback(it, float(res.max()))
        if not active.any():
            break
        M.apply(Rk, Z)
        _dots(Rk, Z, rz_new)
        beta = np.where(active & (rz != 0), rz_new / np.where(rz != 0, rz, 1.0), 0.0)
        rz[:] = rz_new
        _xpay(Z, beta, Pk)
    resid(a, X, Bm, Rk)
    _dots(Rk, Rk, rr)
    res = np.sqrt(rr) / bn
    return X, its, res, res <= tol * 1.5, time.time() - t0
