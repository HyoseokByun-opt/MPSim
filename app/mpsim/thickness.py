"""Local thickness of a periodic voxel phase on every core, and the shells of its two-point correlation (5.17.0).

The definition is PoreSpy's (filters.local_thickness, method "dt", 25 sizes, smooth): for each of 25 radii r, spaced
evenly in the logarithm from the largest inscribed sphere down to one voxel, the voxels whose distance to the phase's
boundary is at least r are the centres of inscribed spheres; every voxel nearer to one of them than r takes the largest
such r. PoreSpy makes two Euclidean distance transforms of the box padded by its periodic images for every radius. Here
the spheres are drawn as a minimum over a window of r voxels along each axis in turn, on the periodic box itself:

    1. along z the distance to the nearest centre, by a sweep up and a sweep down;
    2. along y, then x, min over |d| <= r of (squared distance at the neighbour d away + d^2),

in squared integer distances, so the result is exact. A voxel near a face of the box sees the whole phase behind it
(the padded box ended there, and its distances were too long within the padding).
"""
from __future__ import annotations

import math

import numba as nb
import numpy as np

FAR = np.int32(1 << 29)
N_SIZES = 25                    # PoreSpy's default


@nb.njit(cache=True)
def _line(seed, out, R):
    """out[k] = squared periodic distance along the line to the nearest seed, FAR beyond R."""
    n = seed.shape[0]
    d = n + R + 1
    for k in range(max(n - R - 1, 0), n):           # what the sweep up knows when it enters at k = 0
        d = 0 if seed[k] else d + 1
    for k in range(n):
        d = 0 if seed[k] else d + 1
        out[k] = d
    d = n + R + 1
    for k in range(min(R + 1, n) - 1, -1, -1):
        d = 0 if seed[k] else d + 1
    for k in range(n - 1, -1, -1):
        d = 0 if seed[k] else d + 1
        m = min(d, out[k])
        out[k] = m * m if m <= R else FAR


@nb.njit(cache=True)
def _lower(a, b, q):
    """a = min(a, b + q), one row."""
    for k in range(a.shape[0]):
        v = b[k] + q
        a[k] = v if v < a[k] else a[k]


@nb.njit(cache=True)
def _window(T, S, R):
    """S[j, :] = min over |d| <= R of T[j + d, :] + d^2, periodic in j."""
    n = T.shape[0]
    h = min(R, n // 2)
    for j in range(n):
        s = S[j]
        s[:] = T[j]
        for d in range(1, h + 1):
            _lower(s, T[(j + d) % n], np.int32(d * d))
            _lower(s, T[(j - d) % n], np.int32(d * d))


@nb.njit(cache=True)
def _slab_zy(i, lim, above, D2, R, out):
    """Slab i of `out` after the passes along z and y. The seeds are the voxels with D2 >= lim (above) or D2 == 0."""
    n1, n2 = out.shape[1], out.shape[2]
    T = np.empty((n1, n2), np.int32)
    seed = np.empty(n2, np.bool_)
    some = False
    for j in range(n1):
        for k in range(n2):
            seed[k] = D2[i, j, k] >= lim if above else D2[i, j, k] == 0
        _line(seed, T[j], R)
        some = some or seed.any()
    if not some:
        out[i] = FAR
        return
    S = np.empty((n1, n2), np.int32)
    _window(T, S, R)
    out[i] = S


@nb.njit(cache=True)
def _slab_x(j, out, R):
    n0, n2 = out.shape[0], out.shape[2]
    T = np.empty((n0, n2), np.int32)
    S = np.empty((n0, n2), np.int32)
    low = FAR
    for i in range(n0):
        T[i] = out[i, j]
        for k in range(n2):
            low = min(low, T[i, k])
    if low >= FAR:
        return
    _window(T, S, R)
    for i in range(n0):
        out[i, j] = S[i]


@nb.njit(cache=True, parallel=True)
def _spread(lim, above, D2, R, out):
    """out = squared periodic distance to the nearest seed where it is <= R^2 (larger or FAR elsewhere)."""
    for i in nb.prange(out.shape[0]):
        _slab_zy(np.int64(i), lim, above, D2, R, out)
    for j in nb.prange(out.shape[1]):
        _slab_x(np.int64(j), out, R)


@nb.njit(cache=True, parallel=True)
def _top(a, R):
    """The largest value of `a`, FAR when one lies beyond R^2."""
    m = np.zeros(a.shape[0], np.int32)
    for i in nb.prange(a.shape[0]):
        m[i] = a[i].max()
    t = m.max()
    return FAR if t > R * R else t


@nb.njit(cache=True, parallel=True)
def _take(near, r2, code, c):
    """code = c where it is not set and the voxel lies nearer than r to a centre."""
    for i in nb.prange(near.shape[0]):
        for j in range(near.shape[1]):
            for k in range(near.shape[2]):
                if code[i, j, k] == 0 and near[i, j, k] < r2:
                    code[i, j, k] = c


def distance2(mask):
    """Squared periodic distance (voxels, int32) of every voxel of `mask` to the nearest voxel outside it."""
    mask = np.ascontiguousarray(mask, bool).view(np.uint8)
    out = np.empty(mask.shape, np.int32)
    if mask.all():
        raise ValueError("the phase fills the box: no boundary to measure a distance to")
    R, most = 8, int(sum((n // 2) ** 2 for n in mask.shape) ** 0.5) + 1
    while True:
        R = min(R, most)
        _spread(np.int32(0), False, mask, R, out)
        top = int(_top(out, R))
        if top < FAR or R >= most:
            return out, top
        R *= 2


def sizes(top2, n=N_SIZES):
    """The radii drawn, largest first (voxels)."""
    r = np.logspace(0.5 * math.log10(max(top2, 1)), 0.0, n)
    r[0] = math.sqrt(max(top2, 1))
    return r


def radii(mask, n=N_SIZES):
    """Radius (voxels) of the largest inscribed sphere that covers each voxel of `mask`, 0 outside it."""
    mask = np.ascontiguousarray(mask, bool)
    if not mask.any():
        return np.zeros(mask.shape, np.float32)
    from . import gpu_morph as GM
    if GM.wanted(mask.size):
        # (5.18.0) the same steps on the GPU, the same radii bit for bit (gpu_morph.py); None: it could not run there
        r = GM.radii(mask, n)
        if r is not None:
            return r
    D2, top = distance2(mask)
    near = np.empty(mask.shape, np.int32)
    code = np.zeros(mask.shape, np.uint8)
    rr = sizes(top, n)
    for c, r in enumerate(rr):
        r2 = r * r * (1.0 - 1e-12)                      # r itself counts as a centre, a voxel at r does not
        _spread(np.int32(math.ceil(r2)), True, D2, int(math.ceil(r)), near)
        _take(near, r2, code, np.uint8(c + 1))
    return np.concatenate([[0.0], rr]).astype(np.float32)[code]


@nb.njit(cache=True)
def _shell_slab(i, C, half, width, total, dist, count):
    n0, n1, n2 = C.shape
    a = min(i, n0 - i)
    for j in range(n1):
        b = min(j, n1 - j)
        ab = a * a + b * b
        if ab > half * half:
            continue
        for k in range(n2):
            c = min(k, n2 - k)
            d2 = ab + c * c
            if d2 <= half * half:
                d = math.sqrt(d2)
                s = int(math.ceil(d / width - 1e-9))
                total[s] += C[i, j, k]
                dist[s] += d
                count[s] += 1.0


@nb.njit(cache=True, parallel=True)
def _shells(C, half, width, n):
    total, dist, count = np.zeros((C.shape[0], n)), np.zeros((C.shape[0], n)), np.zeros((C.shape[0], n))
    for i in nb.prange(C.shape[0]):
        _shell_slab(np.int64(i), C, half, width, total[i], dist[i], count[i])
    return total, dist, count


def shells(C, half, width):
    """Mean distance (voxels) and mean of the periodic correlation C over the shells of distance (width * (s - 1),
    width * s], s = 0 the voxel itself, up to `half`."""
    t, d, c = (a.sum(axis=0) for a in _shells(C, int(half), int(width), int(half) // int(width) + 2))
    on = c > 0
    return d[on] / c[on], t[on] / c[on]
