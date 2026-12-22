"""Structure analysis - porosity, pore and particle sizes, specific surface.

Everything here is computed by established open-source packages:

* PoreSpy (PMEAL, Gostick et al., JOSS 2019)
    the definitions of the chord lengths and of the local thickness (pore- and particle-size distribution)
* NASA PuMA
    specific surface area (the marching-cubes surface of scikit-image) and mean intercept length
* SciPy ndimage
    connected components

They run on one core each; MPSim computes the same numbers on every core (thickness.py, voxops.py; self-test).

The RVE is periodic, and so is the local-thickness map: a pore cut by the box
face is measured whole.
"""
from __future__ import annotations

import contextlib
import io
import math
import time
import warnings

import numpy as np

from . import fieldops as FO
from . import voxops as VX


@contextlib.contextmanager
def _quiet():
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf), \
            warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


def _ps():
    with _quiet():
        import porespy
        try:
            porespy.settings.tqdm["disable"] = True
        except Exception:                                       # noqa: BLE001
            pass
    return porespy


def available():
    try:
        _ps()
        return True
    except Exception:                                           # noqa: BLE001
        return False


def version():
    try:
        return _ps().__version__
    except Exception:                                           # noqa: BLE001
        return None


def local_thickness(mask):
    """Periodic local thickness (diameter of the largest inscribed sphere
    covering each voxel), in voxels. Zero outside the mask. PoreSpy's
    definition on the periodic box, on every core (thickness.py)."""
    from . import thickness as TH
    mask = np.asarray(mask, bool)
    if not mask.any():
        return np.zeros(mask.shape, np.float32)
    if mask.all():                      # no boundary: the box itself
        return np.full(mask.shape, float(min(mask.shape)), np.float32)
    lt = TH.radii(mask)
    # The inscribed radius is measured between voxel centres, which sits
    # half a voxel inside the real surface. Measured on voxelised
    # spheres of d = 12 / 20 / 30 voxels: raw 2r = 10.4 / 18.5 / 28.6,
    # with the half-voxel offset 11.4 / 19.5 / 29.6. Report the corrected
    # diameter.
    return np.where(mask, 2.0 * (lt + 0.5), 0.0).astype(np.float32)


def size_distribution(lt_vox, mask, voxel_um, bins=12):
    """Volume-weighted distribution of local thickness (diameter), in um."""
    lt, mask = np.asarray(lt_vox), np.asarray(mask, bool)
    n, mean, mn, mx, _ = FO.summary(lt, mask.view(np.uint8), 2)
    if n[1] == 0:
        return None
    f = lt.dtype.type(voxel_um)
    lo, hi = float(lt.dtype.type(mn[1]) * f), float(lt.dtype.type(mx[1]) * f)
    if hi <= lo:
        hi = lo + voxel_um
    edges = np.linspace(lo, hi, bins + 1)
    hist = FO.histogram(lt, mask, voxel_um, edges)
    frac = hist / hist.sum()
    centers = 0.5 * (edges[1:] + edges[:-1])
    cdf = np.cumsum(frac)
    d50 = float(np.interp(0.5, cdf, centers))
    d10 = float(np.interp(0.1, cdf, centers))
    d90 = float(np.interp(0.9, cdf, centers))
    return {"diameter_um": centers.tolist(), "volume_fraction": frac.tolist(),
            "cdf": cdf.tolist(), "d10_um": d10, "d50_um": d50, "d90_um": d90,
            "mean_um": float(mean[1]) * float(voxel_um)}


def chord_lengths(mask, voxel_um, bins=20):
    """Mean chord length along x, y and z (PoreSpy's apply_chords, counted on every core: voxops.chords)."""
    out = {}
    for ax in range(3):
        H = VX.chords(mask, ax)
        n = int(H.sum())
        if n == 0:
            out["xyz"[ax]] = None
            continue
        c = np.cumsum(H)
        median = 0.5 * (int(np.searchsorted(c, (n - 1) // 2, side="right")) + int(np.searchsorted(c, n // 2, side="right")))
        out["xyz"[ax]] = {"mean_um": float(H @ np.arange(len(H))) / n * voxel_um, "median_um": median * voxel_um, "n": n}
    return out


def two_point(mask, voxel_um, bins=60):
    """Two-point correlation S2(r) and the distance where it decays to within
    1/e of phi^2 - a correlation length for the microstructure. S2 is the
    periodic autocorrelation of the phase (FFT, every core), averaged over
    shells of distance and given at each shell's mean distance."""
    import numba
    from scipy import fft as sfft
    from . import thickness as TH
    mask = np.asarray(mask, bool)
    phi = float(np.mean(mask))
    nt = numba.get_num_threads()
    F = sfft.rfftn(mask.astype(np.float32), workers=nt)
    np.multiply(F, F.conj(), out=F)
    C = sfft.irfftn(F, s=mask.shape, workers=nt, overwrite_x=True)
    del F
    half = min(mask.shape) // 2
    r, p = TH.shells(C, half, max(int(math.ceil(half / bins)), 1))
    p = p / mask.size
    r = r * voxel_um
    s0, sinf = phi, phi * phi
    corr_len = None
    if p.size and s0 > sinf:
        target = sinf + (s0 - sinf) / math.e
        below = np.nonzero(p <= target)[0]
        if below.size:
            k = int(below[0])           # between the last shell above the target and the first below it
            corr_len = float(np.interp(target, [p[k], p[k - 1]], [r[k], r[k - 1]])) if k else float(r[0])
    return {"r_um": r.tolist(), "s2": p.tolist(), "correlation_length_um": corr_len}


def clusters(mask):
    """Connected components (6-connectivity) of a PERIODIC phase: a particle
    cut by a box face is one cluster, not two."""
    lab, n = VX.label(np.asarray(mask, bool))
    if n == 0:
        return {"n_clusters": 0, "largest_fraction": 0.0}
    parent = np.arange(n + 1)

    def find(x):
        root = x
        while parent[root] != root:
            root = parent[root]
        while parent[x] != root:
            parent[x], x = root, parent[x]
        return root
    for ax in range(3):
        hi = np.take(lab, lab.shape[ax] - 1, axis=ax)
        lo = np.take(lab, 0, axis=ax)
        m = (hi > 0) & (lo > 0)
        if m.any():
            for p, q in np.unique(np.stack([hi[m], lo[m]], axis=1), axis=0):
                rp, rq = find(p), find(q)
                if rp != rq:
                    parent[rq] = rp
    roots = np.array([find(i) for i in range(n + 1)])
    sizes = np.bincount(roots, weights=VX.counts(lab, n + 1), minlength=n + 1).astype(np.int64)
    sizes[0] = 0
    real = sizes[sizes > 0]
    return {"n_clusters": int(real.size), "largest_fraction": float(real.max() / real.sum())}


def analyse_phase(labels, phase_ids, voxel_um, want_psd=True, log=None):
    """Morphology of the union of `phase_ids` (e.g. all pores, or one filler)."""
    from .solvers.conduction import wrapping_axes
    t0 = time.time()
    mask = VX.isin(labels, phase_ids)
    res = {"volume_fraction": float(mask.mean())}
    res["clusters"] = clusters(mask)
    res["percolates"] = dict(zip("xyz", wrapping_axes(mask)))
    lt = None
    if want_psd and mask.any():
        lt = local_thickness(mask)
        res["size_distribution"] = size_distribution(lt, mask, voxel_um)
    try:
        res["chords"] = chord_lengths(mask, voxel_um)
    except Exception as e:                                          # noqa: BLE001
        res["chords"] = {"error": str(e)}
    try:
        res["two_point"] = two_point(mask, voxel_um)
    except Exception as e:                                          # noqa: BLE001
        res["two_point"] = {"error": str(e)}
    res["seconds"] = time.time() - t0
    return res, lt
