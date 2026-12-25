"""Field lines of a vector field on the voxel grid.

A contour says how strong a field is somewhere; a field line says where the
transport actually goes - which channels carry the heat, the current or the
flow, and which parts of the structure are bypassed. The lines are integrated
here on the server so that one set of polylines feeds the interactive viewer,
the report figures and any later export; vtk.js has no stream tracer.

Integration is second order (midpoint rule) on the unit-direction field with
trilinear sampling of the components. Lines start on the face where the field
enters, and stop at the far face, at a dead end (the local magnitude
collapses), or after a step budget. The RVE is periodic: a line that leaves
through a side face comes back in through the opposite one and is drawn in
pieces (5.19.0; up to 5.18.2 it ended there and counted as not crossing, and
the field was read half a voxel beside the line).

Coordinates are in voxels, voxel i from i to i + 1 with its centre at i + 0.5.
A field given per voxel has its values at the centres; the flow of the Stokes
solve is given through the faces of the voxels (faces=True, solvers/faceflow.py),
so that a streamline does not end in a wall.

Array convention as everywhere else: index [x, y, z], vectors as (nx, ny, nz, 3).
"""
from __future__ import annotations

import math

import numpy as np
from numba import njit, prange

from . import fieldops as FO
from .solvers import faceflow as FF


@njit(cache=True)
def _ends(x, n, per):
    """The two values a coordinate lies between and the weight of the second: around the box where it is periodic, the
    edge value beyond the last centre where it is not."""
    x -= 0.5
    if per:
        x -= n * math.floor(x / n)
        i = min(int(x), n - 1)
        return i, (i + 1 if i + 1 < n else 0), x - i
    x = min(max(x, 0.0), n - 1.0)
    i = int(x)
    return i, min(i + 1, n - 1), x - i


@njit(cache=True)
def _sample(vec, x, y, z, sign, faces, per, out):
    """sign * the vector at (x, y, z) in voxels, trilinear between the voxel centres, or from the voxel's faces; returns its
    magnitude."""
    if faces:
        s = FF.velocity(vec, x, y, z, out)
        for q in range(3):
            out[q] *= sign
        return s
    i, ii, a = _ends(x, vec.shape[0], per[0])
    j, jj, b = _ends(y, vec.shape[1], per[1])
    k, kk, c = _ends(z, vec.shape[2], per[2])
    s = 0.0
    for q in range(3):
        v = ((1.0 - a) * ((1.0 - b) * ((1.0 - c) * vec[i, j, k, q] + c * vec[i, j, kk, q])
                          + b * ((1.0 - c) * vec[i, jj, k, q] + c * vec[i, jj, kk, q]))
             + a * ((1.0 - b) * ((1.0 - c) * vec[ii, j, k, q] + c * vec[ii, j, kk, q])
                    + b * ((1.0 - c) * vec[ii, jj, k, q] + c * vec[ii, jj, kk, q])))
        out[q] = sign * v
        s += v * v
    return math.sqrt(s)


@njit(cache=True)
def _open(mask, whole, c, shape, per, axis):
    """Whether a line may be at c: inside the box where a side is not periodic, and in its phase."""
    for q in range(3):
        if not per[q] and q != axis and not (c[q] >= 0.0 and c[q] <= shape[q] - 1e-6):
            return False
    if whole:
        return True
    i = int(math.floor(c[0])) % mask.shape[0]
    j = int(math.floor(c[1])) % mask.shape[1]
    k = int(math.floor(c[2])) % mask.shape[2]
    return bool(mask[i, j, k])


@njit(parallel=True, cache=True)
def _follow(vec, mask, whole, start, sign, floor, step, max_steps, axis, faces, per, P, S, n, far):
    """The lines from the points `start`, each to its end (5.18.0: compiled, the lines side by side): their points in P
    (lines, max_steps + 2, 3), the magnitude there in S, the number of points in n, whether it reached the far face in
    far. The coordinates run on beyond the box where it is periodic. whole: every voxel conducts."""
    shape = np.array([vec.shape[0], vec.shape[1], vec.shape[2]], np.float64)
    for l in prange(start.shape[0]):
        u, v, p, c, e = np.empty(3), np.empty(3), np.empty(3), np.empty(3), np.empty(3)
        for q in range(3):
            p[q] = P[l, 0, q] = start[l, q]
        S[l, 0] = _sample(vec, p[0], p[1], p[2], 1.0, faces, per, u)
        m = 1
        for _ in range(max_steps):
            n0 = _sample(vec, p[0], p[1], p[2], sign, faces, per, u)
            f = 0.5 * step / n0 if n0 > floor else 0.0
            n1 = _sample(vec, p[0] + f * u[0], p[1] + f * u[1], p[2] + f * u[2], sign, faces, per, v)
            if not (n0 > floor and n1 > floor):
                break
            for q in range(3):
                c[q] = p[q] + step * (v[q] / n1)
            # a face of the axis: the line ends on it
            if c[axis] < 0.0 or c[axis] >= shape[axis]:
                g = ((shape[axis] if c[axis] > 0.0 else 0.0) - p[axis]) / (c[axis] - p[axis])
                for q in range(3):
                    P[l, m, q] = p[q] + g * (c[q] - p[q])
                S[l, m] = n1
                m += 1
                far[l] = c[axis] > 0.0
                break
            # A streamline of an incompressible flow cannot cross a pore wall, and a flux line cannot leave its conducting
            # phase: where the discrete step would, it slides along the wall, and is shortened where it cannot.
            good = _open(mask, whole, c, shape, per, axis)
            h = 0
            while not good and h < 4:
                for q in range(3):
                    e[0], e[1], e[2] = p[0], p[1], p[2]
                    e[q] = c[q]
                    if not _open(mask, whole, e, shape, per, axis):
                        c[q] = p[q]
                w = abs(c[0] - p[0]) + abs(c[1] - p[1]) + abs(c[2] - p[2])
                good = w > 0.05 * step and _open(mask, whole, c, shape, per, axis)
                if not good:
                    h += 1
                    for q in range(3):
                        c[q] = p[q] + step * 0.5 ** h * (v[q] / n1)
                    good = _open(mask, whole, c, shape, per, axis)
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


def _pieces(pts, sp, shape, per, axis):
    """A line that runs on beyond the box, cut where it crosses a periodic side face, every piece moved into the box."""
    n = np.asarray(shape, float)
    side = np.array([bool(per[q]) and q != axis for q in range(3)])
    cell = np.where(side, np.floor(pts / n), 0.0)
    out, start, head, hs = [], 0, None, 0.0
    for i in np.nonzero((cell[1:] != cell[:-1]).any(1))[0]:
        a, b, ca, cb = pts[i], pts[i + 1], cell[i], cell[i + 1]
        q = int(np.nonzero(ca != cb)[0][0])
        t = (max(ca[q], cb[q]) * n[q] - a[q]) / (b[q] - a[q])
        m, ms = a + t * (b - a), sp[i] + t * (sp[i + 1] - sp[i])
        piece = pts[start:i + 1] - ca * n
        end = np.where(side, np.clip(m - ca * n, 0.0, n), m)
        out.append((np.vstack(([head] if head is not None else []) + [piece, end]),
                    np.concatenate(([hs] if head is not None else [], sp[start:i + 1], [ms]))))
        head, hs, start = np.where(side, np.clip(m - cb * n, 0.0, n), m), ms, i + 1
    piece = pts[start:] - cell[-1] * n
    out.append((np.vstack(([head] if head is not None else []) + [piece]),
                np.concatenate(([hs] if head is not None else [], sp[start:]))))
    return [(q, s) for q, s in out if len(q) > 1]


def trace(vec, mask, voxel_um, axis, n_lines=40, step=0.5, max_steps=None,
          max_points=220, seed=0, seed_quantile=0.5, faces=False, periodic=(True, True, True)):
    """Field lines through the sample along `axis`.

    Returns (lines, summary). Each line is {"points_um": [[x, y, z], ...],
    "speed": [...], "line": number, "through": whether it crosses}, one entry for
    every piece of a line that wraps around the box; the summary counts the
    lines, how many reached the far face, and the mean length of those divided
    by the straight distance - a tortuosity measured on the field rather than
    on the geometry. faces: vec holds the velocities through the lower faces of
    the voxels (faceflow.faces) instead of the values at their centres, and
    the lines start in proportion to the flow that enters (seed_quantile unused);
    periodic: the axes along which the field repeats (a film's faces do not).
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
    floor = (1e-10 if faces else 1e-4) * scale         # the flow through the faces has no dead end: slow lines go on
    # follow the field in the direction of net transport: a unit gradient may
    # drive the flux either way, and the line should still cross the sample.
    # Lines follow sign * vec, whose net component along `axis` is positive,
    # so they always enter at the first face and leave at the far one. (Seeding
    # at the far face for a negative field, as before, sent every line out of
    # the box on its first step: the finite-volume flux, whose sign convention
    # is the opposite of PuMA's, drew no lines at all.)
    s = np.empty(shape[0])
    _mean_along(vec, mask, whole, int(axis), s)
    sign = 1.0 if float(s.sum()) >= 0 else -1.0
    per = np.array([bool(v) for v in periodic])

    face = np.take(vec, 0, axis=axis).astype(float)
    pg = np.sqrt((face ** 2).sum(-1))
    pm = np.ones(pg.shape, bool) if whole else np.take(mask, 0, axis=axis)
    if not pm.any():
        return [], {}
    # seed where the field enters strongly; in a composite the matrix carries
    # almost nothing and lines seeded there would die at once
    other = [k for k in range(3) if k != axis]
    rng = np.random.default_rng(seed)
    if faces:
        # in proportion to the flow that enters: every line stands for the same share of it, and the mean length of the
        # lines over the straight one is the hydraulic tortuosity <|u|>/<u_axis> (Duda et al., Phys. Rev. E 84, 036319 (2011))
        w = np.maximum(sign * face[..., axis], 0.0)
        if not w.any():
            return [], {}
        cand = np.stack(np.unravel_index(rng.choice(w.size, int(n_lines), p=(w / w.sum()).ravel()), w.shape), 1)
        off = rng.random((len(cand), 2))
    else:
        thr = max(floor, float(np.quantile(pg[pm], seed_quantile)))
        cand = np.argwhere(pm & (pg > thr))
        if cand.shape[0] < max(4, n_lines // 4):
            cand = np.argwhere(pm & (pg > floor))
        if cand.shape[0] == 0:
            return [], {}
        if cand.shape[0] > n_lines:
            cand = cand[rng.choice(cand.shape[0], n_lines, replace=False)]
        off = np.full((len(cand), 2), 0.5)
    pos = np.zeros((cand.shape[0], 3))
    pos[:, other[0]] = cand[:, 0] + off[:, 0]
    pos[:, other[1]] = cand[:, 1] + off[:, 1]

    if max_steps is None:
        max_steps = int(8 * shape[axis] / step)
    P, S = np.empty((len(pos), int(max_steps) + 2, 3)), np.empty((len(pos), int(max_steps) + 2))
    npt, far = np.zeros(len(pos), np.int64), np.zeros(len(pos), np.bool_)
    _follow(vec, mask, whole, pos, sign, floor, float(step), int(max_steps), int(axis), bool(faces), per, P, S, npt, far)

    straight = float(shape[axis] * voxel_um)
    lines, lengths, through = [], [], []
    for l, m in enumerate(npt):
        if m < 3:
            continue
        tr, sp = P[l, :m], S[l, :m]
        seg = float(np.sqrt(((tr[1:] - tr[:-1]) ** 2).sum(1)).sum() * voxel_um)
        num = len(lengths)
        lengths.append(seg)
        # a line either crosses the sample or ends in a dead end; only the ones
        # that cross measure a transport path, so they are marked as such
        crossed = bool(far[l])
        if crossed:
            through.append(seg)
        every = max(1, int(np.ceil(m / max_points)))
        for q, v in _pieces(tr, sp, shape, per, axis):
            keep = np.unique(np.append(np.arange(0, len(q), every), len(q) - 1))
            lines.append({"points_um": [[round(float(c), 4) for c in w] for w in q[keep] * voxel_um],
                          "speed": [float(f"{float(w):.6g}") for w in v[keep]],   # six digits, not six decimals: 1e-8 A/m² is a value
                          "length_um": float(np.sqrt(((q[1:] - q[:-1]) ** 2).sum(1)).sum() * voxel_um), "through": crossed,
                          "line": num})
    # only lines that cross measure a transport path; with none, a mean length
    # would read as a tortuosity below one, which is not a meaningful number
    summary = {"n_lines": len(lengths), "n_through": len(through),
               "mean_length_um": float(np.mean(lengths)) if lengths else None,
               "tortuosity": float(np.mean(through) / straight) if through and straight else None,
               "straight_um": straight}
    return lines, summary
