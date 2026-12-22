"""The arithmetic between a solve and its field files, on every core (5.17.0).

A field of 656^3 voxels is a gigabyte and more; NumPy takes its magnitude, its range and its 16-bit levels on one core,
half a minute for every field of a run. The same numbers here by rows in parallel: a magnitude to the last bit, a level
of the files as NumPy gives it.
"""
from __future__ import annotations

import math

import numpy as np
from numba import njit, prange


@njit(parallel=True, cache=True)
def _norm3(v, out):
    nx, ny, nz = out.shape
    for i in prange(nx):
        for j in range(ny):
            for k in range(nz):
                a, b, c = v[i, j, k, 0], v[i, j, k, 1], v[i, j, k, 2]
                out[i, j, k] = math.sqrt(a * a + b * b + c * c)


def norm3(v):
    """np.sqrt((v ** 2).sum(-1)) of an (nx, ny, nz, 3) field."""
    v = np.asarray(v)
    if v.ndim != 4 or v.shape[3] != 3 or v.dtype not in (np.float32, np.float64):
        return np.sqrt((v ** 2).sum(-1))
    out = np.empty(v.shape[:3], v.dtype)
    _norm3(v, out)
    return out


@njit(parallel=True, cache=True)
def _range(a, log):
    nx, ny, nz = a.shape
    lo, hi = np.full(nx, np.inf), np.full(nx, -np.inf)
    for i in prange(nx):
        l, h = np.inf, -np.inf
        for j in range(ny):
            for k in range(nz):
                x = float(a[i, j, k])
                if log and not x > 0.0:
                    continue
                if not math.isfinite(x):
                    continue
                if x < l:
                    l = x
                if x > h:
                    h = x
        lo[i], hi[i] = l, h
    return lo.min(), hi.max()


def value_range(a, log=False):
    """The least and the largest finite value (of the positive ones for a log field, as log10); (inf, -inf) when there
    is none."""
    lo, hi = _range(a, log)
    if log and np.isfinite(lo):
        lo, hi = np.log10(lo), np.log10(hi)
    return float(lo), float(hi)


@njit(parallel=True, cache=True)
def _levels(a, k0, lo, hi, log, out):
    nz, ny, nx = out.shape
    for j in prange(ny):
        for i in range(nx):
            for k in range(nz):
                x = float(a[i, j, k0 + k])
                if log:
                    x = math.log10(x) if x > 0.0 else np.nan
                out[k, j, i] = np.uint16(1.0 + np.rint((x - lo) / (hi - lo) * 65534.0)) if math.isfinite(x) else 0


def levels(a, k0, k1, lo, hi, log=False):
    """Slab k0:k1 of a field in 16-bit levels between lo and hi (0: undefined), as an array (z, y, x) - x fastest in
    the file."""
    nx, ny, nz = a.shape
    out = np.empty((min(k1, nz) - k0, ny, nx), np.uint16)
    _levels(a, k0, lo, hi, log, out)
    return out


# ---------------------------------------------------------------- means over blocks, order statistics (5.18.0)
@njit(parallel=True, cache=True)
def _block_mean(a, s, out):
    nx, ny, nz = out.shape
    for i in prange(nx):
        for j in range(ny):
            for k in range(nz):
                t = 0.0
                for p in range(i * s, (i + 1) * s):
                    for q in range(j * s, (j + 1) * s):
                        for r in range(k * s, (k + 1) * s):
                            t += a[p, q, r]
                out[i, j, k] = t / (s * s * s)


def block_mean(a, s):
    """The mean of every block of s x s x s voxels, as float32 (whole blocks only)."""
    a = np.asarray(a)
    if s == 1:
        return a.astype(np.float32)
    if a.ndim != 3 or a.dtype.kind not in "fiub" or a.dtype == np.float16:
        nx, ny, nz = (d // s for d in a.shape[:3])
        return a[:nx * s, :ny * s, :nz * s].reshape(nx, s, ny, s, nz, s).mean(axis=(1, 3, 5)).astype(np.float32)
    out = np.empty(tuple(d // s for d in a.shape), np.float32)
    _block_mean(a.view(np.uint8) if a.dtype == bool else a, int(s), out)
    return out


@njit(parallel=True, cache=True)
def _scan(a, lab, by, floor, out):
    """Per slab and label: the number of finite values above floor, their sum, least and largest."""
    n0, n1, n2 = a.shape
    for i in prange(n0):
        for l in range(out.shape[1]):
            out[i, l, 0] = out[i, l, 1] = 0.0
            out[i, l, 2], out[i, l, 3] = np.inf, -np.inf
        for j in range(n1):
            for k in range(n2):
                x = float(a[i, j, k])
                if not (math.isfinite(x) and x > floor):
                    continue
                l = np.int64(lab[i, j, k]) if by else 0
                if l >= out.shape[1]:
                    continue
                out[i, l, 0] += 1.0
                out[i, l, 1] += x
                if x < out[i, l, 2]:
                    out[i, l, 2] = x
                if x > out[i, l, 3]:
                    out[i, l, 3] = x


@njit(parallel=True, cache=True)
def _between(a, lab, by, floor, lo, hi, below, at, vals):
    """Per slab and label: how many finite values above floor lie below lo[label] (below) and in lo .. hi (at[i + 1]) - or, with
    vals given, those between written to vals from at[i, label] on."""
    n0, n1, n2 = a.shape
    nl = lo.shape[0]
    fill = vals.shape[0] > 0
    for i in prange(n0):
        c = np.zeros(nl, np.int64)
        d = np.zeros(nl, np.int64)
        if fill:
            for l in range(nl):
                c[l] = at[i, l]
        for j in range(n1):
            for k in range(n2):
                x = float(a[i, j, k])
                if not (math.isfinite(x) and x > floor):
                    continue
                l = np.int64(lab[i, j, k]) if by else 0
                if l >= nl:
                    continue
                if x < lo[l]:
                    d[l] += 1
                elif x <= hi[l]:
                    if fill:
                        vals[c[l]] = x
                    c[l] += 1
        if not fill:
            for l in range(nl):
                below[i, l], at[i + 1, l] = d[l], c[l]


def _lerp(a, b, t):
    """NumPy's interpolation between two order statistics."""
    return b - (b - a) * (1.0 - t) if t >= 0.5 else a + (b - a) * t


def summary(a, lab=None, nlab=1, qs=(), above=None):
    """Of the finite values of a 3D field - of every label, or of all (lab None): the number, the mean, the least, the
    largest, and the percentiles qs as np.percentile gives them. A percentile is found without sorting the field: a
    sample of its values brackets it, and only the values between the brackets are taken out and sorted. above: only
    values larger than this. Returns (n, mean, min, max, percentiles (nlab, len(qs))), NaN where there is no value."""
    a = np.asarray(a)
    by = lab is not None
    lab = np.asarray(lab) if by else np.zeros((1, 1, 1), np.uint8)
    nlab = int(nlab) if by else 1
    floor = -np.inf if above is None else float(above)
    S = np.empty((a.shape[0], nlab, 4))
    _scan(a, lab, by, floor, S)
    n = S[:, :, 0].sum(axis=0).astype(np.int64)
    some = n > 0
    mean = np.where(some, S[:, :, 1].sum(axis=0) / np.maximum(n, 1), np.nan)
    mn = np.where(some, S[:, :, 2].min(axis=0), np.nan)
    mx = np.where(some, S[:, :, 3].max(axis=0), np.nan)
    P = np.full((nlab, len(qs)), np.nan)
    if not len(qs) or not some.any():
        return n, mean, mn, mx, P
    flat = a.reshape(-1)
    step = max(1, a.size // 200_000) | 1
    smp = np.asarray(flat[step // 2::step], float)
    sl = lab.reshape(-1)[step // 2::step] if by else np.zeros(len(smp), np.uint8)
    ok = np.isfinite(smp) & (smp > floor)
    smp, sl = smp[ok], sl[ok]
    order = np.argsort(smp, kind="stable")
    smp, sl = smp[order], sl[order]
    sorted_ = [smp[sl == l] for l in range(nlab)]
    below = np.empty((a.shape[0], nlab), np.int64)
    for q, pc in enumerate(qs):
        r = (n - 1) * (float(pc) / 100.0)
        k0 = np.floor(np.maximum(r, 0)).astype(np.int64)
        k1 = np.minimum(k0 + 1, np.maximum(n - 1, 0))
        lo, hi = np.full(nlab, -np.inf), np.full(nlab, np.inf)
        for l in range(nlab):
            s = sorted_[l]
            m = len(s)
            if m < 1000 or n[l] < 100_000:
                continue                                       # few values: all of them are taken
            p, f = k0[l] / n[l] * m, float(pc) / 100.0
            w = 6.0 * math.sqrt(m * max(f * (1.0 - f), 1.0 / m)) + 20.0
            if p - w > 0:
                lo[l] = s[int(p - w)]
            if p + w < m - 1:
                hi[l] = s[int(p + w) + 1]
        lo[~some], hi[~some] = np.inf, -np.inf
        at = np.zeros((a.shape[0] + 1, nlab), np.int64)
        for again in range(2):
            _between(a, lab, by, floor, lo, hi, below, at, np.empty(0))
            nb, ni = below.sum(axis=0), at.sum(axis=0)
            miss = some & ((k0 < nb) | (k1 >= nb + ni))
            if not miss.any() or again:
                break
            lo[miss], hi[miss] = -np.inf, np.inf               # the sample misled (a field that repeats with its step)
            at[:] = 0
        # where each slab's values of each label go: the labels one after the other
        first = np.concatenate([[0], np.cumsum(ni)])
        at = np.cumsum(at, axis=0) + first[:-1][None, :]
        vals = np.empty(max(int(first[-1]), 1))
        _between(a, lab, by, floor, lo, hi, below, at[:-1].copy(), vals)
        for l in np.flatnonzero(some):
            v = vals[first[l]:first[l + 1]]
            i, j = int(k0[l] - nb[l]), int(k1[l] - nb[l])
            v.partition((i, j))
            P[l, q] = _lerp(v[i], v[j], float(r[l] - k0[l]))
    return n, mean, mn, mx, P


# ---------------------------------------------------------------- stresses
@njit(parallel=True, cache=True)
def _von_mises(sx, sy, sz, tyz, txz, txy, f, vm, hyd):
    n0, n1, n2 = sx.shape
    for i in prange(n0):
        for j in range(n1):
            for k in range(n2):
                a, b, c = f * sx[i, j, k], f * sy[i, j, k], f * sz[i, j, k]
                d, e, g = f * tyz[i, j, k], f * txz[i, j, k], f * txy[i, j, k]
                vm[i, j, k] = math.sqrt(0.5 * ((a - b) ** 2 + (b - c) ** 2 + (c - a) ** 2) + 3.0 * (d * d + e * e + g * g))
                hyd[i, j, k] = (a + b + c) / 3.0


def von_mises(s, f=1.0):
    """(von Mises, hydrostatic) of the six stress fields s = [xx, yy, zz, yz, xz, xy], times f, in single precision."""
    s = [np.asarray(x) for x in s]
    vm, hyd = np.empty(s[0].shape, np.float32), np.empty(s[0].shape, np.float32)
    _von_mises(s[0], s[1], s[2], s[3], s[4], s[5], float(f), vm, hyd)
    return vm, hyd


@njit(parallel=True, cache=True)
def _axial_strain(sa, sb, sc, lab, E, nu, out):
    n0, n1, n2 = sa.shape
    for i in prange(n0):
        for j in range(n1):
            for k in range(n2):
                l = lab[i, j, k]
                out[i, j, k] = (sa[i, j, k] - nu[l] * (sb[i, j, k] + sc[i, j, k])) / E[l]


def axial_strain(sa, sb, sc, lab, E, nu):
    """The strain along the stress sa of isotropic regions (E, nu per label), in single precision."""
    out = np.empty(sa.shape, np.float32)
    _axial_strain(sa, sb, sc, lab, np.ascontiguousarray(E, float), np.ascontiguousarray(nu, float), out)
    return out


@njit(parallel=True, cache=True)
def _over_value(q, lab, f, out):
    n0, n1, n2 = lab.shape
    for i in prange(n0):
        for j in range(n1):
            for k in range(n2):
                g = f[lab[i, j, k]]
                for c in range(3):
                    out[i, j, k, c] = q[i, j, k, c] * g


def over_value(q, lab, f):
    """A vector field times the factor f of each voxel's label, in the field's precision."""
    out = np.empty(q.shape, q.dtype)
    _over_value(q, lab, np.ascontiguousarray(f, float), out)
    return out


@njit(parallel=True, cache=True)
def _histogram(a, mask, f, edges, H):
    nb = edges.shape[0] - 1
    lo, w = edges[0], nb / (edges[nb] - edges[0])
    for i in prange(a.shape[0]):
        for j in range(a.shape[1]):
            for k in range(a.shape[2]):
                if not mask[i, j, k]:
                    continue
                x = float(a[i, j, k] * f)
                if not (x >= lo and x <= edges[nb]):
                    continue
                b = min(max(int((x - lo) * w), 0), nb - 1)
                while b > 0 and x < edges[b]:
                    b -= 1
                while b < nb - 1 and x >= edges[b + 1]:
                    b += 1
                H[i, b] += 1


def histogram(a, mask, f, edges):
    """np.histogram(a[mask] * f, bins=edges)[0] of evenly spaced edges."""
    H = np.zeros((a.shape[0], len(edges) - 1), np.int64)
    _histogram(np.asarray(a), np.asarray(mask, bool), np.asarray(a).dtype.type(f), np.ascontiguousarray(edges, float), H)
    return H.sum(axis=0)
