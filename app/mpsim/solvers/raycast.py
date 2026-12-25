"""PuMA's ray casting of the pore space on every core (5.18.0).

NASA PuMA (pumapy.compute_radiation, physics_models/particle/raycasting.py) sends rays from the centres of random pore
voxels in directions spread evenly over the sphere, walks each from voxel face to voxel face until it enters the solid
(or has travelled twice the box's diagonal), and fits exp(-beta s) to the lengths' distribution along each axis. It
moves all the rays of a source together with NumPy masks, on one core: 170 s for 200 sources of 500 rays in the fibre
insulation example, most of the run beside it. Here each ray is a loop of its own with the same operations in the same
order, the sources side by side on every core; the lengths are PuMA's to the last bit. The extinction coefficients are
formed from them by puma_backend.extinction (5.19.0; PuMA's fit before, on lengths that are projections).

Kept from PuMA: a ray that has just crossed the box's face is not tested against the voxel it enters there, only from
its next face on.
"""
from __future__ import annotations

import math

import numpy as np
from numba import njit, prange


@njit(cache=True)
def _ray(matrix, sx, sy, sz, d, far, out):
    """One ray from the centre of voxel (sx, sy, sz) along d: its path along x, y, z into out (3)."""
    X, Y, Z = matrix.shape
    n = (X, Y, Z)
    vx, vy, vz = float(sx), float(sy), float(sz)
    px, py, pz = sx + 0.5, sy + 0.5, sz + 0.5
    dist = 0.0
    ax = ay = az = 0.0
    dx, dy, dz = d[0], d[1], d[2]
    while True:
        ox, oy, oz = px, py, pz
        fx = vx + 1.0 if dx > 0.0 else vx
        fy = vy + 1.0 if dy > 0.0 else vy
        fz = vz + 1.0 if dz > 0.0 else vz
        tx = (fx - px) / dx if dx != 0.0 else 1e10
        ty = (fy - py) / dy if dy != 0.0 else 1e10
        tz = (fz - pz) / dz if dz != 0.0 else 1e10
        # PuMA moves the rays whose nearest face is normal to x, then those of y (its test is made on the times alone,
        # so that a tie of x and y moves by both, from the moved position), then the others by z
        inx = tx <= ty and tx <= tz
        iny = ty <= tz and ty <= tx
        face = -1
        if inx:
            px, py, pz = fx, py + dy * tx, pz + dz * tx
            face = 0
        if iny:
            px, py, pz = px + dx * ty, fy, pz + dz * ty
            face = 1
        if not inx and not iny:
            px, py, pz = px + dx * tz, py + dy * tz, fz
            face = 2
        if face == 0:
            vx += 1.0 if dx > 0.0 else -1.0
        elif face == 1:
            vy += 1.0 if dy > 0.0 else -1.0
        else:
            vz += 1.0 if dz > 0.0 else -1.0
        ex, ey, ez = px - ox, py - oy, pz - oz
        dist += math.sqrt(ex * ex + ey * ey + ez * ez)
        ax += abs(ex)
        ay += abs(ey)
        az += abs(ez)
        outside = vx < 0 or vy < 0 or vz < 0 or vx > n[0] - 1 or vy > n[1] - 1 or vz > n[2] - 1
        if outside:
            vx, vy, vz = vx % X, vy % Y, vz % Z
        px = float(X) if px == 0.0 else px % X
        py = float(Y) if py == 0.0 else py % Y
        pz = float(Z) if pz == 0.0 else pz % Z
        if not outside and matrix[int(vx), int(vy), int(vz)] != 0:
            break
        if not dist < far:
            break
    out[0], out[1], out[2] = ax, ay, az


@njit(parallel=True, cache=True)
def _cast(matrix, sources, dirs, far, out):
    m = dirs.shape[0]
    for i in prange(sources.shape[0]):
        for r in range(m):
            _ray(matrix, sources[i, 0], sources[i, 1], sources[i, 2], dirs[r], far, out[i * m + r])


def directions(n):
    """PuMA's directions: a golden-ratio spiral over the sphere."""
    i = np.arange(0, n, dtype=float) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    theta = 2 * np.pi * i / ((1 + 5 ** 0.5) / 2)
    return np.ascontiguousarray(np.stack([np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)], axis=1))


def reach(shape):
    """The length in voxels at which a ray is given up: PuMA's, twice the box's diagonal."""
    return 2.0 * float(np.sqrt(shape[0] ** 2 + shape[1] ** 2 + shape[2] ** 2))


def lengths(solid, sources, rays):
    """(sources x rays, 3) path lengths along x, y, z in voxels. solid: 0 in the pores; sources (n, 3) pore voxels."""
    solid = np.ascontiguousarray(solid, np.uint8)
    far = reach(solid.shape)
    out = np.zeros((len(sources) * int(rays), 3))
    _cast(solid, np.ascontiguousarray(sources, np.int64), directions(int(rays)), float(far), out)
    return out
