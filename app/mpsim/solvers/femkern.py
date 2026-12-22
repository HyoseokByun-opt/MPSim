"""The passes of the tetrahedral finite elements over their mesh, on every core (5.18.0).

The solve of the tetrahedral FEM used every core since 5.10.0, what stands around it - the node graph, the stiffness
and its loads, the fields per tetrahedron, their transfer to the voxels - one. The same sums here:

* every vertex forms its own row: the tetrahedra around it are listed once (incidence), and the thread that holds a
  vertex adds up the element matrices of those tetrahedra in their order. No entry is written by two threads, and the
  result does not depend on their number. An element is evaluated four times, once per corner - a few dozen operations;
* sums over the mesh (volumes, mean fluxes, energies) are formed per chunk of a fixed number of chunks, then added;
* a voxel takes the last tetrahedron that holds its centre, as before: the tetrahedra are listed per layer of voxels, in
  their order, and the layers are filled at once.
"""
from __future__ import annotations

import math

import numpy as np
from numba import get_num_threads, njit, prange

CHUNKS = 128


@njit(cache=True)
def _grads(tets, t, points, per, L, e, g):
    """Gradients of the four hat functions of tetrahedron t into g; returns its volume."""
    v0 = tets[t, 0]
    for m in range(3):
        vm = tets[t, m + 1]
        for a in range(3):
            d = points[vm, a] - points[v0, a]
            if per[a]:
                d -= L[a] * math.floor(d / L[a] + 0.5)
            e[m, a] = d
    c0 = e[1, 1] * e[2, 2] - e[1, 2] * e[2, 1]
    c1 = e[1, 2] * e[2, 0] - e[1, 0] * e[2, 2]
    c2 = e[1, 0] * e[2, 1] - e[1, 1] * e[2, 0]
    det = e[0, 0] * c0 + e[0, 1] * c1 + e[0, 2] * c2
    vol = abs(det) / 6.0
    if vol <= 0.0:
        return 0.0
    inv = 1.0 / det
    g[1, 0], g[1, 1], g[1, 2] = c0 * inv, c1 * inv, c2 * inv
    g[2, 0] = (e[2, 1] * e[0, 2] - e[2, 2] * e[0, 1]) * inv
    g[2, 1] = (e[2, 2] * e[0, 0] - e[2, 0] * e[0, 2]) * inv
    g[2, 2] = (e[2, 0] * e[0, 1] - e[2, 1] * e[0, 0]) * inv
    g[3, 0] = (e[0, 1] * e[1, 2] - e[0, 2] * e[1, 1]) * inv
    g[3, 1] = (e[0, 2] * e[1, 0] - e[0, 0] * e[1, 2]) * inv
    g[3, 2] = (e[0, 0] * e[1, 1] - e[0, 1] * e[1, 0]) * inv
    for a in range(3):
        g[0, a] = -(g[1, a] + g[2, a] + g[3, a])
    return vol


def chunks(n, k=CHUNKS):
    """The borders of k even parts of n items."""
    return (np.arange(k + 1, dtype=np.int64) * int(n)) // k


# =========================================================================
# the node graph
# =========================================================================
@njit(cache=True, parallel=True)
def _count_inc(tets, nv, nq, ptr):
    for q in prange(nq):
        a, b = q * nv // nq, (q + 1) * nv // nq
        for t in range(tets.shape[0]):
            for m in range(4):
                v = tets[t, m]
                if a <= v and v < b:
                    ptr[v + 1] += 1


@njit(cache=True, parallel=True)
def _fill_inc(tets, nv, nq, at, inc):
    for q in prange(nq):
        a, b = q * nv // nq, (q + 1) * nv // nq
        for t in range(tets.shape[0]):
            for m in range(4):
                v = tets[t, m]
                if a <= v and v < b:
                    inc[at[v]] = 4 * t + m
                    at[v] += 1


def incidence(tets, nv):
    """For every vertex the tetrahedra around it: (ptr, tetrahedron * 4 + corner, ascending)."""
    nq = max(1, min(get_num_threads(), 32))
    ptr = np.zeros(nv + 1, np.int64)
    _count_inc(tets, nv, nq, ptr)
    np.cumsum(ptr, out=ptr)
    inc = np.empty(int(ptr[-1]), np.int32 if 4 * len(tets) < 2 ** 31 - 4 else np.int64)
    _fill_inc(tets, nv, nq, ptr[:-1].copy(), inc)
    return ptr, inc


@njit(cache=True)
def _put(buf, n, w):
    """w into the ascending list buf[:n] unless it is there; the new length."""
    lo, hi = 0, n
    while lo < hi:
        m = (lo + hi) >> 1
        if buf[m] < w:
            lo = m + 1
        else:
            hi = m
    if lo < n and buf[lo] == w:
        return n
    for s in range(n, lo, -1):
        buf[s] = buf[s - 1]
    buf[lo] = w
    return n + 1


@njit(cache=True, parallel=True)
def _rows(tets, ptr, inc, sptr, sidx, edge, cap, gp, gj):
    """The vertices each vertex is joined to, itself among them, ascending: counted into gp[v + 1] (gj empty), or
    written to gj from gp[v] on."""
    fill = gj.shape[0] > 0
    for q in prange(edge.shape[0] - 1):
        buf = np.empty(cap, np.int64)
        for v in range(edge[q], edge[q + 1]):
            buf[0] = v
            n = 1
            for s in range(ptr[v], ptr[v + 1]):
                t = inc[s] >> 2
                for m in range(4):
                    n = _put(buf, n, tets[t, m])
            for s in range(sptr[v], sptr[v + 1]):
                n = _put(buf, n, sidx[s])
            if fill:
                for s in range(n):
                    gj[gp[v] + s] = buf[s]
            else:
                gp[v + 1] = n


def graph(tets, nv, pairs=()):
    """The node graph of the mesh: every pair of vertices that share a tetrahedron, or are joined by one of `pairs`
    ((a, b) arrays: film springs, contacts, interface elements). Returns {"ptr", "inc" (incidence), "edge" (chunks of
    vertices of about equal work), "indptr", "indices"}."""
    ptr, inc = incidence(tets, nv)
    pr = [(np.asarray(a, np.int64), np.asarray(b, np.int64)) for a, b in pairs if len(a)]
    sptr = np.zeros(nv + 1, np.int64)
    sidx = np.zeros(1, np.int64)
    if pr:
        a = np.concatenate([x for p in pr for x in p])
        b = np.concatenate([x for p in pr for x in p[::-1]])
        sidx = b[np.argsort(a, kind="stable")]
        sptr[1:] = np.cumsum(np.bincount(a, minlength=nv))
    edge = np.searchsorted(ptr, np.linspace(0, int(ptr[-1]), CHUNKS + 1)).astype(np.int64)
    edge[0], edge[-1] = 0, nv
    edge = np.maximum.accumulate(edge)
    cap = int(4 * np.diff(ptr).max(initial=0) + np.diff(sptr).max(initial=0) + 2)
    gp = np.zeros(nv + 1, np.int64)
    it = np.int32 if nv < 2 ** 31 - 1 else np.int64
    _rows(tets, ptr, inc, sptr, sidx, edge, cap, gp, np.zeros(0, it))
    np.cumsum(gp, out=gp)
    gj = np.empty(int(gp[-1]), it)
    _rows(tets, ptr, inc, sptr, sidx, edge, cap, gp, gj)
    return {"ptr": ptr, "inc": inc, "edge": edge, "indptr": gp, "indices": gj}


@njit(cache=True)
def _at(gj, a, b, w):
    """Where w stands in the ascending gj[a:b] (it is there)."""
    lo, hi = a, b - 1
    while lo < hi:
        m = (lo + hi) >> 1
        if gj[m] < w:
            lo = m + 1
        else:
            hi = m
    return lo


# =========================================================================
# the stiffness matrices
# =========================================================================
@njit(cache=True, parallel=True)
def scalar(tets, points, kt, per, L, ptr, inc, edge, gp, gj, K, F):
    """The rows of k grad(u).grad(v) into K (CSR values on the graph) and F[v, d] = -sum k V dphi_v / dx_d."""
    for q in prange(edge.shape[0] - 1):
        e = np.empty((3, 3))
        g = np.empty((4, 3))
        for v in range(edge[q], edge[q + 1]):
            a, b = gp[v], gp[v + 1]
            for s in range(a, b):
                K[s] = 0.0
            for d in range(3):
                F[v, d] = 0.0
            for s in range(ptr[v], ptr[v + 1]):
                t, m = inc[s] >> 2, inc[s] & 3
                vol = _grads(tets, t, points, per, L, e, g)
                if vol <= 0.0:
                    continue
                kv = kt[t] * vol
                for d in range(3):
                    F[v, d] -= kv * g[m, d]
                for c in range(4):
                    K[_at(gj, a, b, tets[t, c])] += kv * (g[m, 0] * g[c, 0] + g[m, 1] * g[c, 1] + g[m, 2] * g[c, 2])


@njit(cache=True)
def add_pairs(gp, gj, K, a, b, c):
    """The elements of conductance c between the vertices a and b added to K."""
    for q in range(a.shape[0]):
        i, j, w = a[q], b[q], c[q]
        K[_at(gj, gp[i], gp[i + 1], i)] += w
        K[_at(gj, gp[j], gp[j + 1], j)] += w
        K[_at(gj, gp[i], gp[i + 1], j)] -= w
        K[_at(gj, gp[j], gp[j + 1], i)] -= w


@njit(cache=True, parallel=True)
def elastic(tets, points, per, L, lam, mu, bt, mat, ptr, inc, edge, gp, gj, data, F):
    """The 3 x 3 blocks of the stiffness into data (BSR values on the graph) and the loads F (nv, 3, 7) of the six unit
    strains (Voigt, engineering shear) and of the thermal strain (bt: (3 lam + 2 mu) alpha per material)."""
    for q in prange(edge.shape[0] - 1):
        e = np.empty((3, 3))
        g = np.empty((4, 3))
        for v in range(edge[q], edge[q + 1]):
            a, b = gp[v], gp[v + 1]
            data[a:b] = 0.0
            F[v] = 0.0
            for s in range(ptr[v], ptr[v + 1]):
                t, m = inc[s] >> 2, inc[s] & 3
                vol = _grads(tets, t, points, per, L, e, g)
                if vol <= 0.0:
                    continue
                la, m_ = lam[mat[t]], mu[mat[t]]
                for c in range(4):
                    pos = _at(gj, a, b, tets[t, c])
                    gg = g[m, 0] * g[c, 0] + g[m, 1] * g[c, 1] + g[m, 2] * g[c, 2]
                    for i in range(3):
                        for j in range(3):
                            data[pos, i, j] += vol * (la * g[m, i] * g[c, j] + m_ * g[m, j] * g[c, i])
                        data[pos, i, i] += vol * m_ * gg
                gx, gy, gz = g[m, 0], g[m, 1], g[m, 2]
                l2 = la + 2.0 * m_
                F[v, 0, 0] -= vol * (l2 * gx)
                F[v, 1, 0] -= vol * (la * gy)
                F[v, 2, 0] -= vol * (la * gz)
                F[v, 0, 1] -= vol * (la * gx)
                F[v, 1, 1] -= vol * (l2 * gy)
                F[v, 2, 1] -= vol * (la * gz)
                F[v, 0, 2] -= vol * (la * gx)
                F[v, 1, 2] -= vol * (la * gy)
                F[v, 2, 2] -= vol * (l2 * gz)
                F[v, 1, 3] -= vol * (m_ * gz)
                F[v, 2, 3] -= vol * (m_ * gy)
                F[v, 0, 4] -= vol * (m_ * gz)
                F[v, 2, 4] -= vol * (m_ * gx)
                F[v, 0, 5] -= vol * (m_ * gy)
                F[v, 1, 5] -= vol * (m_ * gx)
                bv = vol * bt[mat[t]]
                F[v, 0, 6] += bv * gx
                F[v, 1, 6] += bv * gy
                F[v, 2, 6] += bv * gz


@njit(cache=True, parallel=True)
def _volumes(tets, points, per, L, mat, edge, V):
    for q in prange(edge.shape[0] - 1):
        e = np.empty((3, 3))
        g = np.empty((4, 3))
        for t in range(edge[q], edge[q + 1]):
            V[q, mat[t]] += _grads(tets, t, points, per, L, e, g)


def volumes(mesh, nlab):
    """The volume of every material (µm³)."""
    V = np.zeros((CHUNKS, int(nlab)))
    _volumes(mesh["tets"], mesh["points"], mesh["per"], mesh["L"], mesh["mat"], chunks(len(mesh["tets"])), V)
    return V.sum(axis=0)


# =========================================================================
# the fields
# =========================================================================
def cell_chunks(cell, want):
    """Parts of the tetrahedra whose voxels do not overlap: the lattice mesh lists them voxel by voxel, so a part ends
    where the voxel changes. A list in another order stays one part (want: whether sums per voxel are asked for)."""
    n = len(cell)
    e = chunks(n)
    if not want or not n:
        return e
    if not _rising(cell):
        return np.array([0, n], np.int64)
    # every inner border moved to the first tetrahedron of its voxel
    e[1:-1] = np.searchsorted(cell, cell[np.minimum(e[1:-1], n - 1)], side="left")
    return np.maximum.accumulate(e)


@njit(cache=True)
def _rising(a):
    for i in range(1, a.shape[0]):
        if a[i] < a[i - 1]:
            return False
    return True


@njit(cache=True, parallel=True)
def _post(tets, points, kt, mat, u, per, L, G, cell, qcell, edge, qs, E, V):
    want = qcell.shape[0] > 1
    for q in prange(edge.shape[0] - 1):
        e = np.empty((3, 3))
        g = np.empty((4, 3))
        for t in range(edge[q], edge[q + 1]):
            vol = _grads(tets, t, points, per, L, e, g)
            if vol <= 0.0:
                continue
            gx, gy, gz = G[0], G[1], G[2]
            for m in range(4):
                um = u[tets[t, m]]
                gx += um * g[m, 0]
                gy += um * g[m, 1]
                gz += um * g[m, 2]
            kv = kt[t] * vol
            qs[q, 0] += kv * gx
            qs[q, 1] += kv * gy
            qs[q, 2] += kv * gz
            if want:
                c = cell[t]
                qcell[c, 0] += kv * gx
                qcell[c, 1] += kv * gy
                qcell[c, 2] += kv * gz
            E[q, mat[t]] += kv * (gx * gx + gy * gy + gz * gz)
            V[q, mat[t]] += vol


def post(tets, points, kt, mat, u, per, L, G, cell, qcell, nlab):
    """Volume integrals of k grad(T) with T = G.x + u: the total, per voxel (into qcell when it has cells), and the energy
    and the volume per material. Returns (total, energies, volumes)."""
    edge = cell_chunks(cell, qcell.shape[0] > 1)
    k = len(edge) - 1
    qs, E, V = np.zeros((k, 3)), np.zeros((k, int(nlab))), np.zeros((k, int(nlab)))
    _post(tets, points, kt, mat, np.ascontiguousarray(u), per, L, G, cell, qcell, edge, qs, E, V)
    return qs.sum(axis=0), E.sum(axis=0), V.sum(axis=0)


@njit(cache=True, parallel=True)
def tet_fields(tets, points, kt, u, per, L, G, val):
    """Per tetrahedron: k grad(T) (3) and T at its centre, T = G.x + u."""
    n = tets.shape[0]
    for q in prange(CHUNKS):
        e = np.empty((3, 3))
        g = np.empty((4, 3))
        for t in range(q * n // CHUNKS, (q + 1) * n // CHUNKS):
            vol = _grads(tets, t, points, per, L, e, g)
            gx, gy, gz = G[0], G[1], G[2]
            um = 0.0
            if vol > 0.0:
                for m in range(4):
                    w = u[tets[t, m]]
                    gx += w * g[m, 0]
                    gy += w * g[m, 1]
                    gz += w * g[m, 2]
            for m in range(4):
                um += 0.25 * u[tets[t, m]]
            v0 = tets[t, 0]
            xc = 0.0
            for a in range(3):
                xc += G[a] * (points[v0, a] + 0.25 * (e[0, a] + e[1, a] + e[2, a]))
            val[t, 0], val[t, 1], val[t, 2], val[t, 3] = kt[t] * gx, kt[t] * gy, kt[t] * gz, um + xc


@njit(cache=True, parallel=True)
def stress(tets, points, per, L, lam, mu, bt, mat, u, Ev, dT, out):
    """Stress per tetrahedron (xx yy zz yz xz xy) of E + grad_s(u) - alpha dT."""
    n = tets.shape[0]
    for q in prange(CHUNKS):
        e = np.empty((3, 3))
        g = np.empty((4, 3))
        H = np.empty((3, 3))
        for t in range(q * n // CHUNKS, (q + 1) * n // CHUNKS):
            vol = _grads(tets, t, points, per, L, e, g)
            for i in range(6):
                out[t, i] = 0.0
            if vol <= 0.0:
                continue
            for i in range(3):
                for j in range(3):
                    H[i, j] = 0.0
            for a in range(4):
                va = tets[t, a]
                for i in range(3):
                    for j in range(3):
                        H[i, j] += u[3 * va + i] * g[a, j]
            exx, eyy, ezz = Ev[0] + H[0, 0], Ev[1] + H[1, 1], Ev[2] + H[2, 2]
            gyz, gxz, gxy = Ev[3] + H[1, 2] + H[2, 1], Ev[4] + H[0, 2] + H[2, 0], Ev[5] + H[0, 1] + H[1, 0]
            la, m_ = lam[mat[t]], mu[mat[t]]
            tr = la * (exx + eyy + ezz) - bt[mat[t]] * dT
            out[t, 0] = tr + 2.0 * m_ * exx
            out[t, 1] = tr + 2.0 * m_ * eyy
            out[t, 2] = tr + 2.0 * m_ * ezz
            out[t, 3] = m_ * gyz
            out[t, 4] = m_ * gxz
            out[t, 5] = m_ * gxy


@njit(cache=True, parallel=True)
def tet_means(tets, points, per, L, u, cen, um):
    """The centroid of every tetrahedron (unwrapped about its first vertex) and the mean of its vertices' u."""
    for t in prange(tets.shape[0]):
        v0 = tets[t, 0]
        for a in range(3):
            sx = 0.0
            su = 0.0
            for m in range(4):
                v = tets[t, m]
                d = points[v, a] - points[v0, a]
                if per[a]:
                    d -= L[a] * math.floor(d / L[a] + 0.5)
                sx += points[v0, a] + d
                su += u[3 * v + a]
            cen[t, a] = 0.25 * sx
            um[t, a] = 0.25 * su


# =========================================================================
# from the tetrahedra to the voxels
# =========================================================================
@njit(cache=True)
def _corners(tets, t, points, per, L, X):
    for a in range(3):
        X[0, a] = points[tets[t, 0], a]
    for m in range(1, 4):
        for a in range(3):
            d = points[tets[t, m], a] - X[0, a]
            if per[a]:
                d -= L[a] * math.floor(d / L[a] + 0.5)
            X[m, a] = X[0, a] + d


@njit(cache=True)
def _span(X, a, h):
    """The first and the last voxel whose centre lies between the corners along axis a."""
    mn = min(X[0, a], X[1, a], X[2, a], X[3, a])
    mx = max(X[0, a], X[1, a], X[2, a], X[3, a])
    return int(math.ceil(mn / h - 0.5 - 1e-9)), int(math.floor(mx / h - 0.5 + 1e-9))


@njit(cache=True, parallel=True)
def _layers(tets, points, per, L, h, rng):
    """The layers of voxels along x every tetrahedron reaches (rng, unwrapped; none: 0, -1)."""
    n = tets.shape[0]
    for q in prange(CHUNKS):
        X = np.empty((4, 3))
        for t in range(q * n // CHUNKS, (q + 1) * n // CHUNKS):
            _corners(tets, t, points, per, L, X)
            a, b = _span(X, 0, h)
            c, d = _span(X, 1, h)
            e, f = _span(X, 2, h)
            if a > b or c > d or e > f:
                a, b = 0, -1
            rng[t, 0], rng[t, 1] = a, b


@njit(cache=True)
def _layer_lists(rng, n0, per0, ptr, idx):
    """The tetrahedra of every layer in their order: counted into ptr[i + 1] (idx empty), or written."""
    fill = idx.shape[0] > 0
    for t in range(rng.shape[0]):
        for i in range(rng[t, 0], rng[t, 1] + 1):
            if i < 0 or i >= n0:
                if not per0:
                    continue
            s = i % n0
            if fill:
                idx[ptr[s]] = t
                ptr[s] += 1
            else:
                ptr[s + 1] += 1


@njit(cache=True, parallel=True)
def _raster(tets, points, per, L, h, cells, val, out, hit, rng, ptr, idx):
    n0, n1, n2 = cells[0], cells[1], cells[2]
    for s in prange(n0):
        X = np.empty((4, 3))
        T = np.empty((3, 3))
        for z in range(ptr[s], ptr[s + 1]):
            t = idx[z]
            _corners(tets, t, points, per, L, X)
            for a in range(3):
                for m in range(3):
                    T[a, m] = X[m + 1, a] - X[0, a]
            det = (T[0, 0] * (T[1, 1] * T[2, 2] - T[1, 2] * T[2, 1]) - T[0, 1] * (T[1, 0] * T[2, 2] - T[1, 2] * T[2, 0])
                   + T[0, 2] * (T[1, 0] * T[2, 1] - T[1, 1] * T[2, 0]))
            if det == 0.0:
                continue
            inv = 1.0 / det
            j0, j1 = _span(X, 1, h)
            k0, k1 = _span(X, 2, h)
            for i in range(rng[t, 0], rng[t, 1] + 1):
                if i % n0 != s or (not per[0] and i != s):
                    continue
                for j in range(j0, j1 + 1):
                    for k in range(k0, k1 + 1):
                        rx, ry, rz = (i + 0.5) * h - X[0, 0], (j + 0.5) * h - X[0, 1], (k + 0.5) * h - X[0, 2]
                        b1 = (rx * (T[1, 1] * T[2, 2] - T[1, 2] * T[2, 1]) - T[0, 1] * (ry * T[2, 2] - T[1, 2] * rz)
                              + T[0, 2] * (ry * T[2, 1] - T[1, 1] * rz)) * inv
                        b2 = (T[0, 0] * (ry * T[2, 2] - T[1, 2] * rz) - rx * (T[1, 0] * T[2, 2] - T[1, 2] * T[2, 0])
                              + T[0, 2] * (T[1, 0] * rz - ry * T[2, 0])) * inv
                        b3 = (T[0, 0] * (T[1, 1] * rz - ry * T[2, 1]) - T[0, 1] * (T[1, 0] * rz - ry * T[2, 0])
                              + rx * (T[1, 0] * T[2, 1] - T[1, 1] * T[2, 0])) * inv
                        if b1 < -1e-9 or b2 < -1e-9 or b3 < -1e-9 or b1 + b2 + b3 > 1.0 + 1e-9:
                            continue
                        jj, kk = j, k
                        if jj < 0 or jj >= n1:
                            if not per[1]:
                                continue
                            jj %= n1
                        if kk < 0 or kk >= n2:
                            if not per[2]:
                                continue
                            kk %= n2
                        c = (s * n1 + jj) * n2 + kk
                        hit[c] = 1
                        for q in range(val.shape[1]):
                            out[c, q] = val[t, q]


def raster(tets, points, per, L, h, cells, val, out, hit):
    """val (per tetrahedron, k columns) at the voxel centres: every voxel takes the tetrahedron its centre lies in (the
    last one where it lies on a face they share)."""
    cells = np.asarray(cells, np.int64)
    rng = np.empty((len(tets), 2), np.int32)
    _layers(tets, points, per, L, float(h), rng)
    ptr = np.zeros(int(cells[0]) + 1, np.int64)
    _layer_lists(rng, int(cells[0]), bool(per[0]), ptr, np.zeros(0, np.int32))
    np.cumsum(ptr, out=ptr)
    idx = np.empty(max(int(ptr[-1]), 1), np.int32 if len(tets) < 2 ** 31 - 1 else np.int64)
    if ptr[-1]:
        _layer_lists(rng, int(cells[0]), bool(per[0]), ptr[:-1].copy(), idx)
    _raster(tets, points, per, L, float(h), cells, val, out, hit, rng, ptr, idx)
