"""Shortest paths through a voxel phase, on every core (5.18.0).

scikit-image's MCP_Geometric (Dijkstra's algorithm) gave the geodesic distances of the percolation analysis on one core.
The same distances here - 26 neighbours, steps of 1, sqrt 2 and sqrt 3 voxels, the box not periodic - from the front of all
voxels between k and k + 1 voxels away at once: no step is shorter than one voxel, so none of them can be reached through
another of the same front (Dial's algorithm with buckets one step wide; R. B. Dial, Commun. ACM 12 (1969) 632-633,
doi:10.1145/363269.363610), and a front is taken by layers, each core changing the distances of its own layers only. The
distances are the sums Dijkstra's algorithm forms, to the last bit.
"""
from __future__ import annotations

import math

import numpy as np
from numba import njit, prange

R2, R3 = math.sqrt(2.0), math.sqrt(3.0)


@njit(cache=True)
def _layer(s, k, D, at, lists, cnt, n0, n1, n2):
    """The voxels of layer s next to the front k (in the lists of the layers s - 1, s, s + 1) brought up to date."""
    for t in range(max(s - 1, 0), min(s + 2, n0)):
        dx = 1 if t != s else 0
        for q in range(cnt[t, k % 3]):
            u = lists[t, k % 3, q]
            j, l = u // n2, u % n2
            d0 = D[t, j, l]
            if int(d0) != k:
                continue                                   # found again since, on a shorter way
            for jj in range(max(j - 1, 0), min(j + 2, n1)):
                for ll in range(max(l - 1, 0), min(l + 2, n2)):
                    m = dx + (jj != j) + (ll != l)
                    if m == 0:
                        continue
                    old = D[s, jj, ll]
                    d = d0 + (1.0 if m == 1 else R2 if m == 2 else R3)
                    if not d < old:                        # NaN: not in the phase
                        continue
                    D[s, jj, ll] = d
                    b = int(d) % 3
                    if at[s, jj, ll] != b:
                        at[s, jj, ll] = b
                        lists[s, b, cnt[s, b]] = jj * n2 + ll
                        cnt[s, b] += 1


@njit(cache=True, parallel=True)
def _fronts(D, at, lists, cnt):
    n0, n1, n2 = D.shape
    k = 0
    while True:
        left = 0
        for s in range(n0):
            left += cnt[s, 0] + cnt[s, 1] + cnt[s, 2]
        if left == 0:
            break
        for s in prange(n0):
            _layer(s, k, D, at, lists, cnt, n0, n1, n2)
        for s in prange(n0):
            # the front is done: its voxels carry no list any more, so that the list can take the front k + 3
            for q in range(cnt[s, k % 3]):
                u = lists[s, k % 3, q]
                if at[s, u // n2, u % n2] == k % 3:
                    at[s, u // n2, u % n2] = 3
            cnt[s, k % 3] = 0
        k += 1


def distances(region, axis):
    """The length (voxels) of the shortest path to every voxel of the region from its voxels in the first slice along
    axis; inf where there is none and outside the region (skimage.graph.MCP_Geometric(...).find_costs)."""
    region = np.asarray(region, bool)
    # the fronts travel along axis: the layers are taken across it, so that every one holds a part of each front
    order = (1, 0, 2) if axis == 0 else (0, 1, 2)
    m = np.ascontiguousarray(region.transpose(order))
    ax = order.index(axis)
    D = np.where(m, np.inf, np.nan)
    n0, n1, n2 = m.shape
    at = np.full(m.shape, 3, np.int8)
    sl = [slice(None)] * 3
    sl[ax] = 0
    first = np.argwhere(m[tuple(sl)])
    full = np.zeros((len(first), 3), np.int64)
    full[:, [a for a in range(3) if a != ax]] = first
    lists = np.empty((n0, 3, n1 * n2), np.int32)
    cnt = np.zeros((n0, 3), np.int64)
    D[full[:, 0], full[:, 1], full[:, 2]] = 0.0
    at[full[:, 0], full[:, 1], full[:, 2]] = 0
    for s in range(n0):
        q = full[full[:, 0] == s]
        lists[s, 0, :len(q)] = q[:, 1] * n2 + q[:, 2]
        cnt[s, 0] = len(q)
    if len(first):
        _fronts(D, at, lists, cnt)
    D = D.transpose(np.argsort(order))
    return np.ascontiguousarray(np.where(region, D, np.inf))


def path_to(D, end):
    """A shortest path (voxel indices, from the first slice to `end`) read back from the distances: at every voxel the
    neighbour the distance came from, the first of them in the grid's order where several are as near."""
    p = [tuple(int(v) for v in end)]
    n = D.shape
    while D[p[-1]] > 0.0:
        c = p[-1]
        d = D[c]
        lo = [max(v - 1, 0) for v in c]
        box = D[tuple(slice(a, min(v + 2, m)) for a, v, m in zip(lo, c, n))]
        idx = np.argwhere(np.ones(box.shape, bool)) + lo
        k = np.abs(idx - np.array(c)).sum(axis=1)
        step = np.array([np.inf, 1.0, R2, R3])[k]
        q = np.flatnonzero(box.ravel() + step == d)
        if not len(q):
            break
        p.append(tuple(int(v) for v in idx[q[0]]))
    return np.array(p[::-1])
