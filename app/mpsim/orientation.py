"""Second-order orientation tensor <n n> of a phase read from its voxels by the structure tensor, block by block on every
core (5.17.0).

The definition is that of NASA PuMA (compute_orientation_st with edt=True, sigma 0.7 and rho 1.4 voxels): the gradient g
of the distance to the phase's boundary (Gaussian derivatives of width sigma), the products g_i g_j smoothed over rho,
and in every voxel of the phase the eigenvector of the smallest eigenvalue - the direction along which the distance
varies least: the axis of a fibre, a direction in the plane of a platelet. PuMA keeps the nine products and the vectors
of the whole box in double precision, some 200 bytes per voxel (55 GB at 656^3), and works on one core. The filters
reach a few voxels, so here the box is taken in blocks with that margin, each on its own core, and only the sum of n n
is kept. The distance and the blocks' margins are periodic, as the box is.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np

SIGMA, RHO = 0.7, 1.4
BLOCK = 64                      # voxels along an edge of a block


def _reach(s):
    return int(4.0 * s + 0.5)   # scipy's gaussian_filter cuts its kernel there


def structure_tensor_axes(mask, sigma=SIGMA, rho=RHO, workers=None, block=BLOCK):
    """(sum of n n over the voxels of the phase, their number)."""
    from scipy.ndimage import gaussian_filter
    from .thickness import distance2
    mask = np.ascontiguousarray(mask, bool)
    if not mask.any() or mask.all():
        return np.zeros((3, 3)), 0
    D2, _ = distance2(mask)
    if workers is None:
        import numba
        workers = numba.get_num_threads()
    m = _reach(sigma) + _reach(rho)

    def one(lo):
        hi = [min(a + block, s) for a, s in zip(lo, mask.shape)]
        core = mask[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
        if not core.any():
            return np.zeros((3, 3)), 0
        ix = [np.arange(a - m, b + m) % s for a, b, s in zip(lo, hi, mask.shape)]
        d = np.sqrt(D2[np.ix_(*ix)].astype(np.float64))
        g = [gaussian_filter(d, sigma, order=[int(a == k) for k in range(3)], mode="nearest") for a in range(3)]
        del d
        inner = tuple(slice(m, m + b - a) for a, b in zip(lo, hi))
        n = int(core.sum())
        S = np.empty((n, 3, 3))
        for a in range(3):
            for b in range(a, 3):
                S[:, a, b] = S[:, b, a] = gaussian_filter(g[a] * g[b], rho, mode="nearest")[inner][core]
        v = np.linalg.eigh(S)[1][:, :, 0]
        return v.T @ v, n

    starts = [(i, j, k) for i in range(0, mask.shape[0], block) for j in range(0, mask.shape[1], block)
              for k in range(0, mask.shape[2], block)]
    A, n = np.zeros((3, 3)), 0
    with ThreadPoolExecutor(max(1, int(workers))) as ex:
        for a, c in ex.map(one, starts):
            A += a
            n += c
    return A, n


def orientation_tensor(labels, phase_ids):
    """<n n> of a phase (3 x 3), or None when it holds no voxel or fills the box."""
    A, n = structure_tensor_axes(np.isin(labels, phase_ids))
    return A / n if n else None
