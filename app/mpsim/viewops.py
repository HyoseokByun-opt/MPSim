"""The passes over the particle grid that the 3D view's surfaces need, on every core (5.18.0).

* touching: which particles have voxels next to each other, and their division into groups none of whose particles touch;
* side_voxels: the voxel just inside or just outside every point of a surface, where its colour is read.

They give what NumPy gave on one core (visual.py up to 5.17.4). A module of its own, so that the processes that only draw
figures do not load the compiler.
"""
from __future__ import annotations

import math

import numpy as np
from numba import njit, prange


@njit(cache=True, parallel=True)
def _pairs(ids, n, cnt, key):
    """The pairs of different particles in neighbouring voxels (26 neighbours, each once) as lower * (n + 1) + higher:
    counted per slab into cnt[i + 1] (key empty), or written from cnt[i] on. A pair met at the voxel before is not
    repeated."""
    n0, n1, n2 = ids.shape
    fill = key.shape[0] > 0
    for i in prange(n0):
        c = cnt[i] if fill else 0
        last = np.full(13, -1, np.int64)
        for j in range(n1):
            for k in range(n2):
                a = np.int64(ids[i, j, k])
                if a <= 0:
                    continue
                q = -1
                for dx in range(2):
                    for dy in range(-1, 2):
                        for dz in range(-1, 2):
                            if dx == 0 and (dy < 0 or (dy == 0 and dz <= 0)):
                                continue
                            q += 1
                            x, y, z = i + dx, j + dy, k + dz
                            if x >= n0 or y < 0 or y >= n1 or z < 0 or z >= n2:
                                continue
                            b = np.int64(ids[x, y, z])
                            if b <= 0 or b == a:
                                continue
                            w = min(a, b) * (n + 1) + max(a, b)
                            if w == last[q]:
                                continue
                            last[q] = w
                            if fill:
                                key[c] = w
                            c += 1
        if not fill:
            cnt[i + 1] = c


@njit(cache=True)
def _colour(ptr, dst, groups):
    """Greedy: every particle the lowest group none of its lower-numbered neighbours is in."""
    n = groups.shape[0] - 1
    used = np.zeros(64, np.int64)
    for i in range(1, n + 1):
        if ptr[i + 1] - ptr[i] + 1 > used.shape[0]:
            used = np.zeros(2 * int(ptr[i + 1] - ptr[i]) + 2, np.int64)
        m = 0
        for s in range(ptr[i], ptr[i + 1]):
            b = dst[s]
            if b < i:
                g = groups[b]
                if g < used.shape[0]:
                    used[g] = i
                m += 1
        if m == 0:
            continue
        g = 0
        while used[g] == i:
            g += 1
        groups[i] = g


def touch_groups(ids):
    """A group number for every particle number in `ids` (0 = none) such that no two particles of one group have voxels
    next to each other (26 neighbours): a greedy colouring of the contact graph. A dense packing of spheres needs a
    handful of groups."""
    ids = np.asarray(ids)
    n = int(ids.max()) if ids.size else 0
    groups = np.zeros(n + 1, np.int64)
    if n == 0:
        return groups
    cnt = np.zeros(ids.shape[0] + 1, np.int64)
    _pairs(ids, n, cnt, np.zeros(0, np.int64))
    cnt = np.cumsum(cnt)
    if not cnt[-1]:
        return groups
    key = np.empty(int(cnt[-1]), np.int64)
    _pairs(ids, n, cnt, key)
    k = np.unique(key)
    a, b = k // (n + 1), k % (n + 1)
    src, dst = np.concatenate([a, b]), np.concatenate([b, a])
    dst = dst[np.argsort(src, kind="stable")]
    ptr = np.concatenate([[0], np.cumsum(np.bincount(src, minlength=n + 1))])
    _colour(ptr, dst, groups)
    return groups


@njit(cache=True, parallel=True)
def _side(pts, nrm, grid, own, inside, h, d0, d1, d2, out):
    f = np.array([d0, d1, d2], np.float32)
    n0, n1, n2 = grid.shape
    for p in prange(pts.shape[0]):
        done = False
        for q in range(3):
            i = np.int64(math.floor((pts[p, 0] + f[q] * nrm[p, 0]) / h))
            j = np.int64(math.floor((pts[p, 1] + f[q] * nrm[p, 1]) / h))
            k = np.int64(math.floor((pts[p, 2] + f[q] * nrm[p, 2]) / h))
            i, j, k = min(max(i, 0), n0 - 1), min(max(j, 0), n1 - 1), min(max(k, 0), n2 - 1)
            here = own[grid[i, j, k]] == inside
            if q == 0 or (here and not done):
                out[p, 0], out[p, 1], out[p, 2] = i, j, k
            done = done or here
            if done:
                break


def side_voxels(pts, nrm, grid, own, h, inside):
    """The voxel of every surface point's own region (inside) or of another one (not inside): of the points half a
    voxel, one and one and a half along the normal the first on the wanted side, the first of them when none is."""
    lut = np.zeros(256, bool)
    lut[np.asarray(own, np.int64)] = True
    s = -1.0 if inside else 1.0
    out = np.empty((len(pts), 3), np.int32)
    _side(np.ascontiguousarray(pts, np.float32), np.ascontiguousarray(nrm, np.float32), np.asarray(grid, np.uint8), lut,
          bool(inside), np.float32(h), np.float32(s * 0.5 * h), np.float32(s * 1.0 * h), np.float32(s * 1.5 * h), out)
    return out
