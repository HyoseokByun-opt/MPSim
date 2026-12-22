"""Field lines of a vector field on the voxel grid.

A contour says how strong a field is somewhere; a field line says where the
transport actually goes - which channels carry the heat, the current or the
flow, and which parts of the structure are bypassed. The lines are integrated
here on the server so that one set of polylines feeds the interactive viewer,
the report figures and any later export; vtk.js has no stream tracer.

Integration is second order (midpoint rule) on the unit-direction field with
trilinear sampling of the components, which keeps a line inside a channel only
a few voxels wide. Lines start on the face where the field enters, and stop at
the far face, at a dead end (the local magnitude collapses), when they leave
the phase, or after a step budget.

Array convention as everywhere else: index [x, y, z], vectors as (nx, ny, nz, 3).
"""
from __future__ import annotations

import math

import numpy as np
from numba import njit, prange

from . import fieldops as FO


@njit(cache=True)
def _sample(vec, x, y, z, sign, out):
    """sign * the vector at voxel coordinates (x, y, z), trilinear, the edge value outside; returns its magnitude."""
    n0, n1, n2 = vec.shape[0], vec.shape[1], vec.shape[2]
    x, y, z = min(max(x, 0.0), n0 - 1.0), min(max(y, 0.0), n1 - 1.0), min(max(z, 0.0), n2 - 1.0)
    i, j, k = int(x), int(y), int(z)
    a, b, c = x - i, y - j, z - k
    ii, jj, kk = min(i + 1, n0 - 1), min(j + 1, n1 - 1), min(k + 1, n2 - 1)
    s = 0.0
    for q in range(3):
        v = ((1.0 - a) * ((1.0 - b) * ((1.0 - c) * vec[i, j, k, q] + c * vec[i, j, kk, q])
                          + b * ((1.0 - c) * vec[i, jj, k, q] + c * vec[i, jj, kk, q]))
             + a * ((1.0 - b) * ((1.0 - c) * vec[ii, j, k, q] + c * vec[ii, j, kk, q])
                    + b * ((1.0 - c) * vec[ii, jj, k, q] + c * vec[ii, jj, kk, q])))
        out[q] = sign * v
        s += v * v
    return math.sqrt(s)


@njit(parallel=True, cache=True)
def _follow(vec, mask, whole, start, sign, floor, step, max_steps, P, S, n):
    """The lines from the points `start`, each to its end (5.18.0: compiled, the lines side by side): their points in P
    (lines, max_steps + 1, 3), the magnitude there in S, the number of points in n. whole: every voxel conducts."""
    shape = np.array([vec.shape[0], vec.shape[1], vec.shape[2]])
    for l in prange(start.shape[0]):
        u, v, p, c = np.empty(3), np.empty(3), np.empty(3), np.empty(3)
        for q in range(3):
            p[q] = P[l, 0, q] = start[l, q]
        S[l, 0] = _sample(vec, p[0], p[1], p[2], 1.0, u)
        m = 1
        for _ in range(max_steps):
            n0 = _sample(vec, p[0], p[1], p[2], sign, u)
            f = 0.5 * step / n0 if n0 > floor else 0.0
            n1 = _sample(vec, p[0] + f * u[0], p[1] + f * u[1], p[2] + f * u[2], sign, v)
            if not (n0 > floor and n1 > floor):
                break
            for q in range(3):
                c[q] = p[q] + step * (v[q] / n1)
            # A streamline of an incompressible flow cannot cross a pore wall, and a flux line cannot leave its conducting
            # phase: where the discrete step would, the step is too long near the wall, so it is shortened rather than the
            # line being ended there. Leaving the box is different - that is the line reaching a face, and it ends.
            good = False
            for _h in range(4):
                inside = True
                for q in range(3):
                    if not (c[q] >= 0.0 and c[q] <= shape[q] - 1e-6):
                        inside = False
                if not inside:
                    break
                if whole or mask[int(c[0]), int(c[1]), int(c[2])]:
                    good = True
                    break
                for q in range(3):
                    c[q] = p[q] + 0.5 * (c[q] - p[q])
            if not good:
                break
            for q in range(3):
                p[q] = P[l, m, q] = c[q]
            S[l, m] = n1
            m += 1
        n[l] = m


@njit(parallel=True, cache=True)
def _mean_along(vec, mask, whole, axis, out):
    n0, n1, n2 = vec.shape[0], vec.shape[1], vec.shape[2]
    for i in prange(n0):
        s = 0.0
        for j in range(n1):
            for k in range(n2):
                if whole or mask[i, j, k]:
                    s += vec[i, j, k, axis]
        out[i] = s


def trace(vec, mask, voxel_um, axis, n_lines=40, step=0.6, max_steps=None,
          max_points=220, seed=0, seed_quantile=0.5):
    """Field lines through the sample along `axis`.

    Returns (lines, summary). Each line is {"points_um": [[x, y, z], ...],
    "speed": [...]}; the summary reports how many lines reached the far face
    and the mean line length divided by the straight distance - a tortuosity
    measured on the field rather than on the geometry.
    """
    vec = np.asarray(vec)                       # single precision stays: a copy in double took 24 bytes per voxel
    if vec.dtype not in (np.float32, np.float64):
        vec = vec.astype(float)
    if vec.ndim != 4 or vec.shape[-1] != 3:
        raise ValueError("a vector field of shape (nx, ny, nz, 3) is required")
    shape = np.array(vec.shape[:3])
    whole = mask is None
    mask = np.ones((1, 1, 1), bool) if whole else np.asarray(mask, bool)
    if not mask.any():
        return [], {}
    _, _, _, _, pc = FO.summary(FO.norm3(vec), None if whole else mask.view(np.uint8), 1 if whole else 2, (99,))
    scale = float(pc[-1, 0])
    if not np.isfinite(scale) or scale <= 0:
        return [], {}
    floor = 1e-4 * scale
    # follow the field in the direction of net transport: a unit gradient may
    # drive the flux either way, and the line should still cross the sample.
    # Lines follow sign * vec, whose net component along `axis` is positive,
    # so they always enter at index 0 and leave at the far face. (Seeding at
    # the far face for a negative field, as before, sent every line out of the
    # box on its first step: the finite-volume flux, whose sign convention is
    # the opposite of PuMA's, drew no lines at all.)
    s = np.empty(shape[0])
    _mean_along(vec, mask, whole, int(axis), s)
    sign = 1.0 if float(s.sum()) >= 0 else -1.0
    inlet = 0

    pg = np.sqrt((np.take(vec, inlet, axis=axis).astype(float) ** 2).sum(-1))
    pm = np.ones(pg.shape, bool) if whole else np.take(mask, inlet, axis=axis)
    if not pm.any():
        return [], {}
    # seed where the field enters strongly; in a composite the matrix carries
    # almost nothing and lines seeded there would die at once
    thr = max(floor, float(np.quantile(pg[pm], seed_quantile)))
    cand = np.argwhere(pm & (pg > thr))
    if cand.shape[0] < max(4, n_lines // 4):
        cand = np.argwhere(pm & (pg > floor))
    if cand.shape[0] == 0:
        return [], {}
    rng = np.random.default_rng(seed)
    if cand.shape[0] > n_lines:
        cand = cand[rng.choice(cand.shape[0], n_lines, replace=False)]
    other = [k for k in range(3) if k != axis]
    pos = np.zeros((cand.shape[0], 3))
    pos[:, other[0]] = cand[:, 0] + 0.5
    pos[:, other[1]] = cand[:, 1] + 0.5
    pos[:, axis] = inlet + 0.5

    if max_steps is None:
        max_steps = int(6 * shape[axis] / step)
    P, S = np.empty((len(pos), int(max_steps) + 1, 3)), np.empty((len(pos), int(max_steps) + 1))
    npt = np.zeros(len(pos), np.int64)
    _follow(vec, mask, whole, pos, sign, floor, float(step), int(max_steps), P, S, npt)
    tracks = [P[l, :m] for l, m in enumerate(npt)]
    speeds = [S[l, :m] for l, m in enumerate(npt)]

    straight = float((shape[axis] - 1) * voxel_um)
    lines, lengths, through = [], [], []
    far = shape[axis] - 1.0
    for tr, sp in zip(tracks, speeds):
        if len(tr) < 3:
            continue
        pts = np.asarray(tr) * voxel_um
        seg = float(np.sqrt(((pts[1:] - pts[:-1]) ** 2).sum(1)).sum())
        lengths.append(seg)
        # a line either crosses the sample or ends in a dead end; only the ones
        # that cross measure a transport path, so they are marked as such
        crossed = bool(abs(tr[-1][axis] - far) < 1.5)
        if crossed:
            through.append(seg)
        keep = slice(None) if len(pts) <= max_points else slice(0, None, int(np.ceil(len(pts) / max_points)))
        lines.append({"points_um": [[round(float(c), 4) for c in p] for p in pts[keep]],
                      "speed": [round(float(v), 6) for v in np.asarray(sp)[keep]],
                      "length_um": seg, "through": crossed})
    # only lines that cross measure a transport path; with none, a mean length
    # would read as a tortuosity below one, which is not a meaningful number
    summary = {"n_lines": len(lines), "n_through": len(through),
               "mean_length_um": float(np.mean(lengths)) if lengths else None,
               "tortuosity": float(np.mean(through) / straight) if through and straight else None,
               "straight_um": straight}
    return lines, summary
