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
