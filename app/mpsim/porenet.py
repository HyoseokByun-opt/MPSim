"""The pore network from its watershed regions on every core (5.18.0).

PoreSpy's snow2 divides the pore space into regions (its own steps, on up to eight cores) and then reads the network from
them in a Python loop over the pores - PoreSpy's regions_to_network, on one core: 4.6 of 12.4 seconds on a 200^3 RVE, and it
grows with the voxels. The same numbers here in compiled passes, for the values poro.pore_network uses:

* a pore's volume, centroid and inscribed diameter: twice the largest distance of its voxels to a voxel outside the region;
* a throat between the pores a < b: the voxels of b with a face on a. Their number (its area), the largest distance to the
  solid among them (its inscribed diameter) and the first voxel that has it (the throat's place).

The self-test compares them with regions_to_network.
"""
from __future__ import annotations

import numpy as np
from numba import njit, prange

from . import voxops as VX


@njit(cache=True)
def _regions(reg, n, vol, s, box):
    """Per region 1 .. n: its voxels, the sums of their indices, its bounding box (first and last index per axis)."""
    n0, n1, n2 = reg.shape
    for q in range(n + 1):
        for a in range(3):
            box[q, a, 0], box[q, a, 1] = 1 << 40, -1
    for i in range(n0):
        for j in range(n1):
            for k in range(n2):
                q = reg[i, j, k]
                if q == 0:
                    continue
                vol[q] += 1
                s[q, 0] += i
                s[q, 1] += j
                s[q, 2] += k
                b = box[q]
                b[0, 0], b[0, 1] = min(b[0, 0], i), max(b[0, 1], i)
                b[1, 0], b[1, 1] = min(b[1, 0], j), max(b[1, 1], j)
                b[2, 0], b[2, 1] = min(b[2, 0], k), max(b[2, 1], k)


@njit(cache=True)
def _deepest(reg, q, box):
    """The largest squared distance of a voxel of region q to a voxel outside it (all voxels beyond its box are)."""
    a0, a1, a2 = box[0, 0], box[1, 0], box[2, 0]
    m0, m1, m2 = box[0, 1] - a0 + 3, box[1, 1] - a1 + 3, box[2, 1] - a2 + 3           # a layer outside all around
    far = np.int64(1 << 29)
    D = np.zeros((m0, m1, m2), np.int32)
    for i in range(1, m0 - 1):
        for j in range(1, m1 - 1):
            d = np.int64(0)
            for k in range(1, m2 - 1):
                d = d + 1 if reg[a0 + i - 1, a1 + j - 1, a2 + k - 1] == q else np.int64(0)
                D[i, j, k] = d
            d = np.int64(0)
            for k in range(m2 - 2, 0, -1):
                d = d + 1 if D[i, j, k] else np.int64(0)
                v = min(d, np.int64(D[i, j, k]))
                D[i, j, k] = min(v * v, far)
    m = max(m0, m1)
    F, o, s, t = np.empty(m, np.int64), np.empty(m, np.int64), np.empty(m, np.int64), np.empty(m, np.int64)
    for i in range(1, m0 - 1):
        for k in range(1, m2 - 1):
            for j in range(m1):
                F[j] = D[i, j, k]
            VX._envelope(F, m1, s, t, o)
            for j in range(m1):
                D[i, j, k] = o[j]
    best = np.int64(0)
    for j in range(1, m1 - 1):
        for k in range(1, m2 - 1):
            for i in range(m0):
                F[i] = D[i, j, k]
            VX._envelope(F, m0, s, t, o)
            for i in range(m0):
                best = max(best, o[i])
    return best


@njit(parallel=True, cache=True)
def _inscribed(reg, order, box, out):
    for w in prange(order.shape[0]):
        q = order[w]
        out[q] = _deepest(reg, q, box[q])


@njit(cache=True)
def _slab_faces(reg, d2, i, n, key, val, at, fill):
    """The voxels of slab i with a face on a region of a lower number, once per such region: counted, or listed (the pair,
    the squared distance to the solid, the voxel)."""
    n0, n1, n2 = reg.shape
    got = np.empty(6, np.int64)
    c = 0
    for j in range(n1):
        for k in range(n2):
            q = reg[i, j, k]
            if q == 0:
                continue
            m = 0
            for f in range(6):
                a, b, e = i, j, k
                if f == 0:
                    a -= 1
                elif f == 1:
                    a += 1
                elif f == 2:
                    b -= 1
                elif f == 3:
                    b += 1
                elif f == 4:
                    e -= 1
                else:
                    e += 1
                if a < 0 or b < 0 or e < 0 or a >= n0 or b >= n1 or e >= n2:
                    continue
                p = np.int64(reg[a, b, e])
                if p == 0 or p >= q:
                    continue
                new = True
                for g in range(m):
                    if got[g] == p:
                        new = False
                if new:
                    got[m] = p
                    m += 1
                    if fill:
                        key[c] = p * (n + 1) + q
                        val[c] = d2[i, j, k]
                        at[c] = (np.int64(i) * n1 + j) * n2 + k
                    c += 1
    return c


@njit(cache=True)
def _group(key, val, at, cnt, okey, ocnt, oval, oat):
    """The entries of equal keys together: their number, the largest value, the first place that has it. Returns how many."""
    order = np.argsort(key, kind="mergesort")
    m = 0
    for w in order:
        if m == 0 or key[w] != okey[m - 1]:
            okey[m], ocnt[m], oval[m], oat[m] = key[w], cnt[w], val[w], at[w]
            m += 1
        else:
            ocnt[m - 1] += cnt[w]
            if val[w] > oval[m - 1]:
                oval[m - 1], oat[m - 1] = val[w], at[w]
    return m


@njit(parallel=True, cache=True)
def _count_faces(reg, d2, n, cnt):
    e = np.empty(0, np.int64)
    for i in prange(reg.shape[0]):
        cnt[i] = _slab_faces(reg, d2, np.int64(i), n, e, e, e, False)


@njit(parallel=True, cache=True)
def _throats(reg, d2, n, ptr, key, num, val, at, made):
    """The faces of every slab grouped by their pair of regions, at ptr[slab] of the lists."""
    for i in prange(reg.shape[0]):
        m = ptr[i + 1] - ptr[i]
        k, v, w = np.empty(m, np.int64), np.empty(m, np.int64), np.empty(m, np.int64)
        _slab_faces(reg, d2, np.int64(i), n, k, v, w, True)
        a, b = ptr[i], ptr[i + 1]
        made[i] = _group(k, v, w, np.ones(m, np.int64), key[a:b], num[a:b], val[a:b], at[a:b])


def network(regions, void, voxel):
    """PoreSpy's regions_to_network(regions, phases=void, voxel_size=voxel) for the values listed in KEYS."""
    void = np.ascontiguousarray(void, bool)
    # numbers 1 .. n without gaps, in their order (make_contiguous)
    seen = np.bincount(np.asarray(regions).ravel())
    seen[0] = 0
    lut = np.zeros(len(seen), np.int32)
    ids = np.flatnonzero(seen)
    n = len(ids)
    lut[ids] = np.arange(1, n + 1)
    reg = VX.take(lut, np.ascontiguousarray(regions))
    d2 = VX.edt2(void)
    vol, s, box = np.zeros(n + 1, np.int64), np.zeros((n + 1, 3), np.int64), np.empty((n + 1, 3, 2), np.int64)
    _regions(reg, n, vol, s, box)
    deep = np.zeros(n + 1, np.int64)
    # the largest regions first, spread over the threads
    order = np.argsort(-vol[1:], kind="stable") + 1
    step = max(1, min(64, n))
    order = np.concatenate([order[q::step] for q in range(step)]) if n else order
    _inscribed(reg, order.astype(np.int64), box, deep)
    cnt = np.empty(reg.shape[0], np.int64)
    _count_faces(reg, d2, n, cnt)
    ptr = np.concatenate([[0], np.cumsum(cnt)]).astype(np.int64)
    key, num, val, at = (np.empty(ptr[-1], np.int64) for _ in range(4))
    made = np.empty(reg.shape[0], np.int64)
    _throats(reg, d2, n, ptr, key, num, val, at, made)
    pick = np.concatenate([np.arange(ptr[i], ptr[i] + made[i]) for i in range(len(made))]) if len(made) else np.zeros(0, int)
    out = [np.empty(len(pick), np.int64) for _ in range(4)]
    m = _group(key[pick], val[pick], at[pick], num[pick], out[0], out[1], out[2], out[3]) if len(pick) else 0
    key, num, val, at = (o[:m] for o in out)
    conns = np.stack([key // (n + 1) - 1, key % (n + 1) - 1], axis=1)
    cen = s[1:] / np.maximum(vol[1:, None], 1)
    place = np.stack(np.unravel_index(at, reg.shape), axis=1).astype(float).reshape(-1, 3)
    # distances as PoreSpy's: single precision
    dia = lambda q: 2.0 * np.sqrt(q.astype(float)).astype(np.float32).astype(float)              # noqa: E731
    P1 = np.sqrt((((cen[conns[:, 0]] - place) * voxel) ** 2).sum(axis=1))
    P2 = np.sqrt((((cen[conns[:, 1]] - place) * voxel) ** 2).sum(axis=1))
    V = vol[1:] * voxel ** 3
    return {"pore.coords": cen * voxel, "throat.conns": conns, "pore.inscribed_diameter": dia(deep[1:]) * voxel,
            "pore.region_volume": V, "pore.equivalent_diameter": 2.0 * (V / np.pi * 0.75) ** (1.0 / 3.0),
            "throat.inscribed_diameter": dia(val) * voxel, "throat.global_peak": place * voxel,
            "throat.cross_sectional_area": num * voxel ** 2.0,
            "throat.equivalent_diameter": (4.0 * num * voxel ** 2.0 / np.pi) ** 0.5, "throat.total_length": P1 + P2}


KEYS = ("pore.coords", "throat.conns", "pore.inscribed_diameter", "pore.region_volume", "pore.equivalent_diameter",
        "throat.inscribed_diameter", "throat.global_peak", "throat.cross_sectional_area", "throat.equivalent_diameter",
        "throat.total_length")


def snow2(ps, void, voxel):
    """The network (KEYS) of PoreSpy's snow2(void, voxel_size=voxel, boundary_width=0): its regions, network() from them."""
    import sys
    ps.networks.snow2                                        # PoreSpy imports its parts when asked for them
    mod = sys.modules[ps.networks.snow2.__module__]
    keep = mod.regions_to_network

    def own(regions, phases=None, accuracy="standard", voxel_size=1, porosity_map=None):
        return network(regions, np.asarray(phases) > 0, float(voxel_size))
    mod.regions_to_network = own
    try:
        return ps.networks.snow2(np.asarray(void).astype(np.int32), voxel_size=voxel, boundary_width=0).network
    finally:
        mod.regions_to_network = keep
