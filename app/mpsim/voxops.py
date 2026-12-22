"""Connected components and the Euclidean distance transform of a voxel phase on every core (5.18.0).

scipy.ndimage.label and distance_transform_edt run on one core, and the percolation, the porosimetry, the filtration, the
morphology and the check of every conduction solve call them, some of them tens of times. These give SciPy's answers
exactly - the same component numbers (in the order of the components' first voxels) and the same distances - on the
job's threads.

* label: a union-find per chunk of slabs, each voxel joined to its neighbours before it in the grid's order, the chunks'
  borders joined after, every component's root its first voxel; the roots are then numbered in order.
* edt: the squared distance to the nearest voxel outside the phase, along z by two sweeps of every line, then along y and
  x by the lower envelope of the parabolas (A. Meijster, J. B. T. M. Roerdink, W. H. Hesselink, "A general algorithm for
  computing distance transforms in linear time", Mathematical Morphology and its Applications to Image and Signal
  Processing, Kluwer 2000, 331-340, doi:10.1007/0-306-47025-X_36), in integers, so it is exact.
* counts, profiles, chords, crossings, surface_area: what the structure analyses count in a label map (NumPy, PoreSpy's
  chords, PuMA's mean intercept length and marching-cubes area), in one pass over the grid each.
"""
from __future__ import annotations

import numpy as np
from numba import get_num_threads, njit, prange

SMALL = 40 ** 3                 # below this SciPy is as fast as starting the threads
_FAR = np.int32(1 << 29)


# ---------------------------------------------------------------- connected components
@njit(cache=True)
def _find(par, a):
    while par[a] != a:
        par[a] = par[par[a]]
        a = par[a]
    return a


@njit(cache=True)
def _join(par, a, b):
    a, b = _find(par, a), _find(par, b)
    if a < b:
        par[b] = a
    elif b < a:
        par[a] = b


@njit(cache=True)
def _slab_joins(mask, par, i, full, back):
    """Joins the voxels of slab i to their neighbours before them: in the slab itself (back False), or in slab i - 1."""
    n0, n1, n2 = mask.shape
    for j in range(n1):
        for k in range(n2):
            if not mask[i, j, k]:
                continue
            c = (i * n1 + j) * n2 + k
            if not back:
                if k > 0 and mask[i, j, k - 1]:
                    _join(par, c, c - 1)
                if j > 0:
                    if mask[i, j - 1, k]:
                        _join(par, c, c - n2)
                    if full:
                        if k > 0 and mask[i, j - 1, k - 1]:
                            _join(par, c, c - n2 - 1)
                        if k + 1 < n2 and mask[i, j - 1, k + 1]:
                            _join(par, c, c - n2 + 1)
            elif i > 0:
                if not full:
                    if mask[i - 1, j, k]:
                        _join(par, c, c - n1 * n2)
                else:
                    for dj in range(-1, 2):
                        jj = j + dj
                        if jj < 0 or jj >= n1:
                            continue
                        for dk in range(-1, 2):
                            kk = k + dk
                            if 0 <= kk < n2 and mask[i - 1, jj, kk]:
                                _join(par, c, ((i - 1) * n1 + jj) * n2 + kk)


@njit(parallel=True, cache=True)
def _label(mask, par, out, full, nch):
    n0, n1, n2 = mask.shape
    for i in prange(n0):
        c = np.int64(i) * n1 * n2
        for t in range(n1 * n2):
            par[c + t] = c + t
    edge = np.array([(q * n0) // nch for q in range(nch + 1)])
    for q in prange(nch):
        for i in range(edge[q], edge[q + 1]):
            _slab_joins(mask, par, i, full, False)
            if i > edge[q]:
                _slab_joins(mask, par, i, full, True)
    for q in range(1, nch):
        if edge[q] > 0:
            _slab_joins(mask, par, edge[q], full, True)
    # the components in the order of their roots, which are their first voxels
    cnt = np.zeros(n0 + 1, np.int64)
    for i in prange(n0):
        s = 0
        for j in range(n1):
            for k in range(n2):
                c = (np.int64(i) * n1 + j) * n2 + k
                if mask[i, j, k] and par[c] == c:
                    s += 1
        cnt[i + 1] = s
    for i in range(n0):
        cnt[i + 1] += cnt[i]
    for i in prange(n0):
        s = cnt[i]
        for j in range(n1):
            for k in range(n2):
                c = (np.int64(i) * n1 + j) * n2 + k
                if mask[i, j, k] and par[c] == c:
                    s += 1
                    out[i, j, k] = s
    fo = out.reshape(-1)
    for i in prange(n0):
        for j in range(n1):
            for k in range(n2):
                c = (np.int64(i) * n1 + j) * n2 + k
                if not mask[i, j, k]:
                    out[i, j, k] = 0
                elif par[c] != c:
                    r = np.int64(par[c])
                    while par[r] != r:
                        r = np.int64(par[r])
                    out[i, j, k] = fo[r]
    return cnt[n0]


def joined(mask, axes=(0, 1, 2), full=False):
    """The voxels of a phase that are connected with its voxels on the faces of the box normal to the axes given."""
    lab, n = label(mask, full)
    if not n:
        return np.zeros(lab.shape, bool)
    keep = np.zeros(n + 1, bool)
    for a in axes:
        for e in (0, -1):
            keep[np.unique(np.take(lab, e, axis=a))] = True
    keep[0] = False
    return take(keep, lab)


def label(mask, full=False):
    """(labels int32, number): scipy.ndimage.label(mask), its faces-only structure, or all 26 neighbours when full."""
    mask = np.ascontiguousarray(mask, dtype=bool)
    if mask.ndim != 3 or mask.size < SMALL:
        from scipy import ndimage
        return ndimage.label(mask, structure=np.ones((3, 3, 3), bool) if full else None)
    par = np.empty(mask.size, np.int32 if mask.size < 2 ** 31 else np.int64)
    out = np.empty(mask.shape, np.int32)
    n = _label(mask, par, out, bool(full), max(1, min(get_num_threads(), mask.shape[0])))
    return out, int(n)


@njit(parallel=True, cache=True)
def _take(lut, lab, out):
    for i in prange(lab.shape[0]):
        for j in range(lab.shape[1]):
            for k in range(lab.shape[2]):
                out[i, j, k] = lut[lab[i, j, k]]


def take(lut, lab):
    """lut[lab] of a 3D label map."""
    out = np.empty(lab.shape, lut.dtype)
    _take(lut, lab, out)
    return out


# ---------------------------------------------------------------- the distance transform
@njit(cache=True)
def _envelope(F, m, s, t, out):
    """out[x] = min over i of (x - i)^2 + F[i] of a line of m values (Meijster's second phase)."""
    q = 0
    s[0] = 0
    t[0] = 0
    for u in range(1, m):
        while q >= 0 and (t[q] - s[q]) ** 2 + F[s[q]] > (t[q] - u) ** 2 + F[u]:
            q -= 1
        if q < 0:
            q = 0
            s[0] = u
        else:
            i = s[q]
            w = 1 + (u * u - i * i + F[u] - F[i]) // (2 * (u - i))
            if w < m:
                q += 1
                s[q] = u
                t[q] = w
    for u in range(m - 1, -1, -1):
        out[u] = (u - s[q]) ** 2 + F[s[q]]
        if u == t[q]:
            q -= 1


@njit(parallel=True, cache=True)
def _edt2(mask, D):
    n0, n1, n2 = mask.shape
    far = np.int64(_FAR)
    for i in prange(n0):
        for j in range(n1):
            d = far
            for k in range(n2):
                d = 0 if not mask[i, j, k] else min(d + 1, far)
                D[i, j, k] = d
            d = far
            for k in range(n2 - 1, -1, -1):
                d = 0 if not mask[i, j, k] else min(d + 1, far)
                v = min(d, np.int64(D[i, j, k]))
                D[i, j, k] = v * v if v < 32768 else far
        m = n1
        F, o = np.empty(m, np.int64), np.empty(m, np.int64)
        s, t = np.empty(m, np.int64), np.empty(m, np.int64)
        for k in range(n2):
            for j in range(m):
                F[j] = D[i, j, k]
            _envelope(F, m, s, t, o)
            for j in range(m):
                D[i, j, k] = min(o[j], far)
    for j in prange(n1):
        m = n0
        F, o = np.empty(m, np.int64), np.empty(m, np.int64)
        s, t = np.empty(m, np.int64), np.empty(m, np.int64)
        for k in range(n2):
            for i in range(m):
                F[i] = D[i, j, k]
            _envelope(F, m, s, t, o)
            for i in range(m):
                D[i, j, k] = min(o[i], far)


@njit(parallel=True, cache=True)
def _root(D, out):
    for i in prange(D.shape[0]):
        for j in range(D.shape[1]):
            for k in range(D.shape[2]):
                out[i, j, k] = np.sqrt(np.float64(D[i, j, k]))


def edt2(mask):
    """The squared distance to the nearest voxel outside a 3D phase, in integers (0 outside; a phase without an outside:
    2^29)."""
    mask = np.ascontiguousarray(mask, dtype=bool)
    D = np.empty(mask.shape, np.int32)
    _edt2(mask, D)
    return D


def distinct(D):
    """The different values of a map of small non-negative integers, ascending."""
    top = int(D.max(initial=0))
    if top > 50_000_000:
        return np.unique(D)
    return np.flatnonzero(counts(D, top + 1))


def edt(mask):
    """scipy.ndimage.distance_transform_edt(mask) of a 3D phase (float64), the box not periodic."""
    mask = np.ascontiguousarray(mask, dtype=bool)
    if mask.ndim != 3 or mask.size < SMALL or mask.all():
        from scipy import ndimage
        return ndimage.distance_transform_edt(mask)
    D = np.empty(mask.shape, np.int32)
    _edt2(mask, D)
    out = np.empty(mask.shape)
    _root(D, out)
    return out


# ---------------------------------------------------------------- what the structure analyses count
@njit(parallel=True, cache=True)
def _isin(lab, lut, out):
    for i in prange(lab.shape[0]):
        for j in range(lab.shape[1]):
            for k in range(lab.shape[2]):
                out[i, j, k] = lut[lab[i, j, k]]


def isin(lab, ids):
    """np.isin(lab, ids) of a 3D map of small labels (uint8, uint16)."""
    lab = np.asarray(lab)
    if lab.ndim != 3 or lab.dtype not in (np.uint8, np.uint16):
        return np.isin(lab, ids)
    lut = np.zeros(256 if lab.dtype == np.uint8 else 65536, bool)
    v = np.asarray(list(np.atleast_1d(ids)), np.int64)
    lut[v[(v >= 0) & (v < len(lut))]] = True
    out = np.empty(lab.shape, bool)
    _isin(lab, lut, out)
    return out


@njit(parallel=True, cache=True)
def _counts(lab, edge, C):
    for q in prange(edge.shape[0] - 1):
        for i in range(edge[q], edge[q + 1]):
            for j in range(lab.shape[1]):
                for k in range(lab.shape[2]):
                    C[q, lab[i, j, k]] += 1


def counts(lab, n):
    """np.bincount(lab.ravel(), minlength=n) of a 3D map of labels 0 .. n - 1."""
    lab = np.asarray(lab)
    if lab.dtype == bool:
        lab = lab.view(np.uint8)
    n = int(n)
    k = max(1, min(get_num_threads(), lab.shape[0], int(2e9 // (8 * max(n, 1)))))
    if lab.ndim != 3 or lab.size < SMALL or k < 2:
        return np.bincount(lab.ravel(), minlength=n)
    C = np.zeros((k, n), np.int64)
    _counts(lab, np.array([(q * lab.shape[0]) // k for q in range(k + 1)]), C)
    return C.sum(axis=0)


@njit(parallel=True, cache=True)
def _profiles(lab, A, B, C):
    n0, n1, n2 = lab.shape
    for i in prange(n0):
        for j in range(n1):
            for k in range(n2):
                l = lab[i, j, k]
                A[i, l] += 1
                B[i, j, l] += 1
                C[i, k, l] += 1


def profiles(lab, n):
    """The number of voxels of every label 0 .. n - 1 in every slice along x, y and z: three arrays (slices, n)."""
    lab = np.asarray(lab)
    n0, n1, n2 = lab.shape
    A, B, C = np.zeros((n0, n), np.int64), np.zeros((n0, n1, n), np.int32), np.zeros((n0, n2, n), np.int32)
    _profiles(lab, A, B, C)
    return A, B.sum(axis=0, dtype=np.int64), C.sum(axis=0, dtype=np.int64)


@njit(cache=True)
def _line_runs(line, m, h):
    """The runs of a line that touch neither of its ends, counted by length into h."""
    c = 0
    inner = False                                   # whether the run in progress began after the line's first voxel
    for i in range(m):
        if line[i]:
            if c == 0:
                inner = i > 0
            c += 1
        else:
            if c > 0 and inner:
                h[c] += 1
            c = 0


@njit(parallel=True, cache=True)
def _chords(mask, ax, H):
    n = mask.shape
    b, c = (1, 2) if ax == 0 else (0, 2) if ax == 1 else (0, 1)
    nb, nc = (n[b] + 1) // 2, (n[c] + 1) // 2
    for p in prange(1, nb - 1):
        for q in range(1, nc - 1):
            if ax == 0:
                _line_runs(mask[:, 2 * p, 2 * q], n[0], H[p])
            elif ax == 1:
                _line_runs(mask[2 * p, :, 2 * q], n[1], H[p])
            else:
                _line_runs(mask[2 * p, 2 * q, :], n[2], H[p])


def chords(mask, ax):
    """How many chords of each length (voxels) the phase has along axis ax: PoreSpy's apply_chords(spacing=1,
    trim_edges=True) - straight runs on every second line both ways, those that touch a face of the box left out."""
    mask = np.asarray(mask, bool)
    m = [mask.shape[a] for a in range(3) if a != ax]
    H = np.zeros(((m[0] + 1) // 2, mask.shape[ax] + 1), np.int64)
    _chords(mask, int(ax), H)
    return H.sum(axis=0)


@njit(parallel=True, cache=True)
def _crossings(mask, C):
    n0, n1, n2 = mask.shape
    for i in prange(n0):
        a = b = c = 0
        for j in range(n1):
            for k in range(n2):
                if mask[i, j, k]:
                    a += i + 1 < n0 and not mask[i + 1, j, k]
                    b += j + 1 < n1 and not mask[i, j + 1, k]
                    c += k + 1 < n2 and not mask[i, j, k + 1]
        C[i, 0], C[i, 1], C[i, 2] = a, b, c


def crossings(mask):
    """How often a line along x, y and z leaves the phase within the box: three numbers."""
    mask = np.asarray(mask, bool)
    C = np.zeros((mask.shape[0], 3), np.int64)
    _crossings(mask, C)
    return C.sum(axis=0)


@njit(parallel=True, cache=True)
def _cubes(mask, H):
    """How many cubes of eight neighbouring voxels show each of the 256 patterns, per slab."""
    n0, n1, n2 = mask.shape
    for i in prange(n0 - 1):
        for j in range(n1 - 1):
            c = (mask[i, j, 0] * 1 + mask[i, j + 1, 0] * 4 + mask[i + 1, j, 0] * 16 + mask[i + 1, j + 1, 0] * 64)
            for k in range(1, n2):
                d = (mask[i, j, k] * 1 + mask[i, j + 1, k] * 4 + mask[i + 1, j, k] * 16 + mask[i + 1, j + 1, k] * 64)
                H[i, c + 2 * d] += 1
                c = d


_AREA = None


def surface_area(mask):
    """The area of the marching-cubes surface between a phase (1) and the rest (0) at the level 0.5, in voxel faces:
    scikit-image's marching_cubes and mesh_surface_area, whose triangles in a cube depend on its eight voxels alone - so
    the area of each of the 256 patterns is asked for once, and the patterns are counted."""
    global _AREA
    if _AREA is None:
        from skimage import measure
        t = np.zeros(256)
        for c in range(1, 255):
            v = np.array([(c >> b) & 1 for b in range(8)], np.float32).reshape(2, 2, 2)
            p, f = measure.marching_cubes(v, 0.5, allow_degenerate=False)[:2]
            p = np.asarray(p, float)
            t[c] = 0.5 * np.linalg.norm(np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]]), axis=1).sum()
        _AREA = t
    mask = np.asarray(mask, bool)
    H = np.zeros((mask.shape[0], 256), np.int64)
    _cubes(mask, H)
    return float(H.sum(axis=0) @ _AREA)
