"""RVE microstructure generation on a periodic voxel grid (v4).

Placement routes, chosen per job:

* **growth with overlap relaxation + Monte-Carlo** - every particle phase is a
  non-overlapping sphere. The spheres start small and grow while overlaps are
  pushed apart (the force-biased / collective-rearrangement family), run by the
  compiled clump engine below; if they stall short of the target, Monte-Carlo
  compression (Metropolis sweeps, then inflation to the first contact) takes
  over. Equal spheres reach random close packing (~64 %), a size distribution
  more. A Metropolis pass then removes the "shrink-wrapped" artefact of every
  pair left at exactly contact.
* **voxel RSA** - any shape and any mixture, low to moderate loading. Each
  candidate is rasterised against the occupancy grid, so the overlap test is
  exact at the resolution the solver will see.
* **rigid clump relaxation** - when RSA jams before the target (it stalls near
  38 % for spheres and much earlier for elongated shapes). Every particle is
  represented for packing by a clump of spheres (the multi-sphere method of
  discrete-element codes); the clumps start small and grow while overlaps are
  pushed apart and the bodies are allowed to translate and rotate
  (orientation constraints of the phase are kept). The exact shapes are
  rasterised at the end and any residual voxel overlap is measured.
* **Gaussian random field** - the bicontinuous "network" phase, of any
  material (open porosity, a sintered skeleton, a foam's solid).

Particles keep their shape. Two particles whose surfaces come within a voxel
of each other become voxel neighbours, and a voxel solver then sees a contact
(the face-based FV solve conducts across a shared face; the voxel finite-element
solver even across a shared edge or corner: +27 % k at 30 vol % alumina in
epoxy). The contact modes:

* ``keep`` (the default of the spec) - particles never overlap but may touch
  wherever the packing puts them, as they do in a filled compound; the
  contacts are counted and can carry a contact resistance R_c.
* ``apart`` - particles are *moved*, never trimmed, so that their surfaces
  stay ``gap_vox`` voxels apart (the Structure tab's gap; 2 before 5.4): the
  packings keep the gap, RSA also rejects any voxel neighbour, and from
  sqrt(3) voxels on no two particles are even corner neighbours (spheres
  1 voxel apart: 1.01 voxels, 43 edge/corner pairs at 30 vol%; 2 voxels: 0). Where the target is
  too dense for it, the gap closes as far as the packing needs and the
  remaining contacts are counted as real ones.
* ``separate`` - v3: touching voxels are cleared to matrix, which trims the
  particles.
"""
from __future__ import annotations

import math
import time

import numpy as np
from scipy.spatial import cKDTree
from numba import get_num_threads, get_thread_id, njit, prange

from . import geometry as G
from . import shapes as SH

_NB26 = np.array([(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)
                  if (i, j, k) != (0, 0, 0)], dtype=np.int64)
_FWD26 = np.array([o for o in _NB26.tolist() if tuple(o) > (0, 0, 0)], dtype=np.int64)
_FWD6 = np.array([(1, 0, 0), (0, 1, 0), (0, 0, 1)], dtype=np.int64)


# =========================================================================
# rasterisation
# =========================================================================
@njit(cache=True)
def _place(owner, phase_of, overlap_of, net_of, h, code, cx, cy, cz, R, P, planes, nfaces,
           gap, inset, phase, pid, sep1, check, conflict, buf, zwall=False):
    """Rasterise one particle. Returns voxels written, or -1 on collision.

    check=True  : write nothing unless the whole particle (grown by `gap`) is free.
    check=False : write the free voxels; voxels already held by another
                  particle are counted in conflict[0] and left to their owner.
    `inset` shrinks the shape (a shell's inner boundary).
    zwall=True (a film): z does not wrap; a particle that reaches beyond the
    bottom or top face collides with it (check=True) or loses those voxels.
    """
    n0, n1, n2 = owner.shape
    hx, hy, hz = SH.local_half_extents(code, P, planes, nfaces)
    hx += gap
    hy += gap
    hz += gap
    ex = abs(R[0, 0]) * hx + abs(R[1, 0]) * hy + abs(R[2, 0]) * hz
    ey = abs(R[0, 1]) * hx + abs(R[1, 1]) * hy + abs(R[2, 1]) * hz
    ez = abs(R[0, 2]) * hx + abs(R[1, 2]) * hy + abs(R[2, 2]) * hz
    i0 = int(math.floor((cx - ex) / h - 0.5))
    i1 = int(math.ceil((cx + ex) / h - 0.5))
    j0 = int(math.floor((cy - ey) / h - 0.5))
    j1 = int(math.ceil((cy + ey) / h - 0.5))
    k0 = int(math.floor((cz - ez) / h - 0.5))
    k1 = int(math.ceil((cz + ez) / h - 0.5))
    n_in = 0
    same_ok = overlap_of[phase] == 1
    for i in range(i0, i1 + 1):
        dx = (i + 0.5) * h - cx
        ii = i % n0
        for j in range(j0, j1 + 1):
            dy = (j + 0.5) * h - cy
            jj = j % n1
            for k in range(k0, k1 + 1):
                dz = (k + 0.5) * h - cz
                lx = R[0, 0] * dx + R[0, 1] * dy + R[0, 2] * dz
                ly = R[1, 0] * dx + R[1, 1] * dy + R[1, 2] * dz
                lz = R[2, 0] * dx + R[2, 1] * dy + R[2, 2] * dz
                if not SH.inside_local(code, lx, ly, lz, P, planes, nfaces, -gap if gap > 0.0 else inset):
                    continue
                if zwall and (k < 0 or k >= n2):
                    if check:
                        return -1
                    continue
                kk = k % n2
                if check:
                    o = owner[ii, jj, kk]
                    if o != 0 and o != pid:
                        if not (same_ok and phase_of[o] == phase):
                            return -1
                if gap > 0.0:
                    if not SH.inside_local(code, lx, ly, lz, P, planes, nfaces, inset):
                        continue
                if check and sep1:
                    for nb in range(26):
                        ni = (ii + _NB26[nb, 0]) % n0
                        nj = (jj + _NB26[nb, 1]) % n1
                        nk = (kk + _NB26[nb, 2]) % n2
                        o = owner[ni, nj, nk]
                        if o != 0 and o != pid:
                            po = phase_of[o]
                            if net_of[po] == 0 and not (same_ok and po == phase):
                                return -1
                buf[n_in] = (ii * n1 + jj) * n2 + kk
                n_in += 1
    written = 0
    for m in range(n_in):
        idx = buf[m]
        kk = idx % n2
        t = idx // n2
        jj = t % n1
        ii = t // n1
        o = owner[ii, jj, kk]
        if o == 0:
            owner[ii, jj, kk] = pid
            written += 1
        elif o != pid and not check:
            if not (same_ok and phase_of[o] == phase):
                conflict[0] += 1
    return written


@njit(cache=True)
def _rsa(owner, phase_of, overlap_of, net_of, sep1_of, h, L, codes, Rs, Ps, planes, nfaces,
         gap_arr, phase_arr, target, count, n_placed, jammed, centers, placed_id,
         pid, max_attempts, jam_limit, seed, buf, zwall=False, rho=None, rho_max=0.0, nb_max=64, inset_test=0.0):
    """_rsa_serial on all cores, with the same result: the trial positions
    are drawn in the serial order (one random stream, as before) into a queue,
    and the next `nb` of them are tested at once in parallel; the first that
    fits is placed and the rest stay in the queue for the next particle, as
    the serial loop would have drawn them. nb follows how many trials the
    last particle needed (1 while the box is empty, up to nb_max: 4 per core).
    inset_test > 0 (progressive overlap): a position is tested with the shape
    drawn that much smaller, so that the full shape may overlap the others by
    up to twice it; the full shape is then drawn, a voxel already held staying
    with its owner."""
    np.random.seed(seed)
    fails = np.zeros(target.shape[0], np.int64)
    conflict = np.zeros(1, np.int64)
    Lz = owner.shape[2] * h
    qmax = 8192
    q = np.empty((qmax, 3))
    qh = 0
    qt = 0
    nb = 1
    res = np.empty(nb_max, np.int64)
    for m in range(codes.shape[0]):
        ph = phase_arr[m]
        if jammed[ph] or count[ph] >= target[ph]:
            continue
        ok = False
        tried = 0
        phase_of[pid] = ph
        sep1 = sep1_of[ph] == 1
        while tried < max_attempts and not ok:
            nt = min(nb, max_attempts - tried)
            if qh > qmax // 2:                       # keep the queue at the front
                q[:qt - qh] = q[qh:qt]
                qt -= qh
                qh = 0
            while qt - qh < nt:
                cx = np.random.random() * L
                cy = np.random.random() * L
                cz = np.random.random() * Lz
                if rho_max > 0.0:
                    while np.random.random() * rho_max > _rho_at(rho, cx, cy, cz, L, Lz):
                        cx = np.random.random() * L
                        cy = np.random.random() * L
                        cz = np.random.random() * Lz
                q[qt, 0] = cx
                q[qt, 1] = cy
                q[qt, 2] = cz
                qt += 1
            if nt == 1:
                res[0] = _fits(owner, phase_of, overlap_of, net_of, h, codes[m], q[qh, 0], q[qh, 1], q[qh, 2],
                               Rs[m], Ps[m], planes, nfaces, gap_arr[m], inset_test, ph, pid, sep1, zwall)
            else:
                _fits_batch(owner, phase_of, overlap_of, net_of, h, codes[m], Rs[m], Ps[m], planes, nfaces,
                            gap_arr[m], ph, pid, sep1, zwall, q[qh:qh + nt], nt, res, inset_test)
            s = -1
            for t in range(nt):
                if res[t] > 0:
                    s = t
                    break
            if s < 0:
                qh += nt
                tried += nt
                continue
            cx, cy, cz = q[qh + s, 0], q[qh + s, 1], q[qh + s, 2]
            qh += s + 1
            tried += s + 1
            w = _place(owner, phase_of, overlap_of, net_of, h, codes[m], cx, cy, cz, Rs[m], Ps[m],
                       planes, nfaces, gap_arr[m], 0.0, ph, pid, sep1, inset_test <= 0.0, conflict, buf, zwall)
            count[ph] += w
            n_placed[ph] += 1
            centers[m, 0] = cx
            centers[m, 1] = cy
            centers[m, 2] = cz
            placed_id[m] = pid
            pid += 1
            ok = True
        nb = min(nb_max, max(1, tried))
        if ok:
            fails[ph] = 0
        else:
            phase_of[pid] = -1
            fails[ph] += 1
            if fails[ph] >= jam_limit:
                jammed[ph] = True
    return pid


@njit(cache=True)
def _rsa_serial(owner, phase_of, overlap_of, net_of, sep1_of, h, L, codes, Rs, Ps, planes, nfaces,
                gap_arr, phase_arr, target, count, n_placed, jammed, centers, placed_id,
                pid, max_attempts, jam_limit, seed, buf, zwall=False, rho=None, rho_max=0.0):
    """rho, rho_max: a relative particle density on a grid over the box (an
    uneven dispersion); a trial position is kept with probability
    rho / rho_max. rho_max = 0: uniform."""
    np.random.seed(seed)
    fails = np.zeros(target.shape[0], np.int64)
    conflict = np.zeros(1, np.int64)
    for m in range(codes.shape[0]):
        ph = phase_arr[m]
        if jammed[ph] or count[ph] >= target[ph]:
            continue
        ok = False
        for _t in range(max_attempts):
            cx = np.random.random() * L
            cy = np.random.random() * L
            cz = np.random.random() * (owner.shape[2] * h)
            if rho_max > 0.0:
                while np.random.random() * rho_max > _rho_at(rho, cx, cy, cz, L, owner.shape[2] * h):
                    cx = np.random.random() * L
                    cy = np.random.random() * L
                    cz = np.random.random() * (owner.shape[2] * h)
            phase_of[pid] = ph
            w = _place(owner, phase_of, overlap_of, net_of, h, codes[m], cx, cy, cz, Rs[m], Ps[m],
                       planes, nfaces, gap_arr[m], 0.0, ph, pid, sep1_of[ph] == 1, True, conflict, buf,
                       zwall)
            if w > 0:
                count[ph] += w
                n_placed[ph] += 1
                centers[m, 0] = cx
                centers[m, 1] = cy
                centers[m, 2] = cz
                placed_id[m] = pid
                pid += 1
                ok = True
                break
        if ok:
            fails[ph] = 0
        else:
            phase_of[pid] = -1
            fails[ph] += 1
            if fails[ph] >= jam_limit:
                jammed[ph] = True
    return pid


@njit(cache=True)
def _rho_at(rho, x, y, z, L, Lz):
    """The relative density of the grid cell holding (x, y, z)."""
    nx, ny, nz = rho.shape
    i = int(x / L * nx) % nx
    j = int(y / L * ny) % ny
    k = int(z / Lz * nz) % nz
    return rho[i, j, k]


_RHO1 = np.ones((1, 1, 1))


def _rho_args(rho):
    """The density grid and its maximum for the kernels (a dummy and 0 when even)."""
    if rho is None:
        return _RHO1, 0.0
    return np.ascontiguousarray(rho, np.float64), float(rho.max())


def density_weight(rho, phi, r=0.0, box=None, film=False):
    """The Monte-Carlo weight exp(-U) that holds hard spheres at the relative
    density rho (mean 1) when their excluded volume fills the fraction phi of
    the box on average. Weighting moves by rho alone loses to crowding: the
    hard-sphere chemical potential at 47 vol% exceeds that at 13 vol% by about
    13 kT, a weight of 4 only by ln 4, and a 4x gradient at 30 vol% came out
    1.15x. U balances it in the local-density approximation, with the
    Carnahan-Starling excess chemical potential
    mu = (8 f - 9 f^2 + 3 f^3) / (1 - f)^3 of the local loading f = phi rho:
    the target profile is then what the moves hold. The crowding a sphere
    feels is that of its surroundings: the loading is averaged over the
    sphere radius r (box: the box edges; a film's z is not periodic). Taken
    point by point, the sharp edge of a cluster drew 62 % of the particles into
    clusters asked to hold 50 %, and a 3x gradient spanning seven diameters
    came out 5.9x."""
    rho = np.asarray(rho, float)
    lo = rho
    if r > 0.0 and box is not None:
        from scipy.ndimage import gaussian_filter
        sig = [r / (float(b) / n) for b, n in zip(box, rho.shape)]
        lo = gaussian_filter(rho, sig, mode=("wrap", "wrap", "nearest" if film else "wrap"))
    f = np.clip(phi * lo, 0.0, 0.6)
    mu = (8.0 * f - 9.0 * f * f + 3.0 * f ** 3) / (1.0 - f) ** 3
    return rho * np.exp(mu - mu.max())


def dispersion_field(disp, L, Lz=None, film=False, ng=48, seed=0):
    """The relative particle density (mean 1) of an uneven dispersion on an
    ng-cell grid over the box (L x L x Lz; a film's z is not periodic):
      gradient - linear along `axis`, `ratio` times as dense at the end of the
                 axis as at its start (a periodic box repeats the profile);
      clusters - `n_clusters` spheres together taking `cluster_vol` of the box
                 hold the share `share` of the particles, the rest is spread
                 evenly (share 0: particle-free pockets).
    Returns (rho, info) or (None, None) for an even dispersion or a region
    (built as a film, see _generate_region)."""
    mode = (disp or {}).get("mode", "uniform")
    if mode not in ("gradient", "clusters"):
        return None, None
    Lz = float(Lz or L)
    c = (np.arange(ng) + 0.5) / ng
    if mode == "gradient":
        r = float(disp.get("ratio", 3.0))
        ax = "xyz".index(disp.get("axis", "z"))
        prof = 1.0 + (r - 1.0) * c
        prof /= prof.mean()
        shp = [1, 1, 1]
        shp[ax] = ng
        rho = np.broadcast_to(prof.reshape(shp), (ng, ng, ng)).copy()
        return rho, {"mode": mode, "axis": disp.get("axis", "z"), "ratio": r, "peak": float(prof.max())}
    n_c = int(disp.get("n_clusters", 4))
    f_req = float(disp.get("cluster_vol", 0.3))
    share = float(disp.get("share", 0.45))
    ext = np.array([L, L, Lz])
    rc = (3.0 * f_req * L * L * Lz / (4.0 * math.pi * n_c)) ** (1.0 / 3.0)
    rng = np.random.default_rng(seed + 7919)

    def dist(a, b):
        d = np.abs(a - b)
        d[..., :2] = np.minimum(d[..., :2], ext[:2] - d[..., :2])
        if not film:
            d[..., 2] = np.minimum(d[..., 2], Lz - d[..., 2])
        return np.sqrt((d * d).sum(-1))

    centres = []
    for _ in range(n_c):
        # the candidate farthest from the clusters placed so far (of 64),
        # so that the clusters stay apart where the box allows
        cand = rng.random((64, 3)) * ext
        if film:
            cand[:, 2] = np.clip(cand[:, 2], min(rc, 0.5 * Lz), max(Lz - rc, 0.5 * Lz))
        if centres:
            far = np.min([dist(cand, o) for o in centres], axis=0)
            centres.append(cand[int(np.argmax(far))])
        else:
            centres.append(cand[0])
    X, Y, Z = np.meshgrid(c * L, c * L, c * Lz, indexing="ij")
    P = np.stack([X, Y, Z], -1)
    inside = np.zeros((ng, ng, ng), bool)
    for cc in centres:
        inside |= dist(P, cc) <= rc
    f_in = float(inside.mean())
    if f_in <= 0.0 or f_in >= 1.0:
        raise ValueError("the clusters must cover part of the box, not none or all of it")
    rho = np.where(inside, share / f_in, (1.0 - share) / (1.0 - f_in))
    return rho, {"mode": mode, "n_clusters": n_c, "cluster_d_um": 2.0 * rc, "share": share,
                 "cluster_vol": f_in, "peak": float(rho.max()),
                 "centres_um": [[float(v) for v in x] for x in centres], "inside": inside}


def dispersion_report(labels, phases, disp, field=None, nb=20, centres=None, vols=None):
    """What the generator made of an uneven dispersion, from the voxels:
    the loading profile along the axis (region, gradient) against the one
    asked for, or the share of the particles inside the clusters (by the
    volume of the particles whose centres lie in them - the clusters are
    defined for centres; a particle at the edge of a cluster reaches out of
    it) and the loading by voxels inside and outside them."""
    ids = [i + 1 for i, ph in enumerate(phases) if ph["shape"] != G.NETWORK]
    want = float(sum(float(ph["vf"]) for ph in phases if ph["shape"] != G.NETWORK))
    pm = np.isin(labels, np.array(ids, labels.dtype)) if ids else np.zeros(labels.shape, bool)
    out = {"mode": disp["mode"], "vf": float(pm.mean()), "vf_target": want}
    if disp["mode"] in ("region", "gradient"):
        ax = "xyz".index(disp.get("axis", "z"))
        prof = pm.mean(axis=tuple(a for a in range(3) if a != ax))
        n = len(prof)
        t = (np.arange(n) + 0.5) / n
        if disp["mode"] == "region":
            a, b = float(disp["from"]), float(disp["to"])
            tgt = np.where((t >= a) & (t < b), want / max(b - a, 1e-9), 0.0)
        else:
            r = float(disp["ratio"])
            tgt = want * (1.0 + (r - 1.0) * t) / (1.0 + 0.5 * (r - 1.0))
        e = np.linspace(0, n, min(nb, n) + 1).round().astype(int)
        out.update(axis=disp.get("axis", "z"),
                   x=[float(t[i:j].mean()) for i, j in zip(e[:-1], e[1:])],
                   realised=[float(prof[i:j].mean()) for i, j in zip(e[:-1], e[1:])],
                   target=[float(tgt[i:j].mean()) for i, j in zip(e[:-1], e[1:])])
        if disp["mode"] == "gradient":
            # the ratio realised: a straight line through the profile of the
            # inner 80 % of the box, taken to its ends (at the faces, the
            # particles of the dense end reach through into the sparse one)
            inner = (t >= 0.1) & (t <= 0.9)
            k, c0 = np.polyfit(t[inner], prof[inner], 1) if inner.sum() >= 4 else (0.0, 0.0)
            out["ratio"] = float((c0 + k) / c0) if c0 > 0 else None
            out["ratio_target"] = float(disp["ratio"])
        else:
            inr = (t >= float(disp["from"])) & (t < float(disp["to"]))
            out["share_in_region"] = float(prof[inr].sum() / max(prof.sum(), 1e-30))
            out["vf_in_region"] = float(prof[inr].mean()) if inr.any() else 0.0
    elif disp["mode"] == "clusters" and field is not None:
        ins = field["inside"]
        ng = ins.shape[0]
        idx = [np.minimum(((np.arange(m) + 0.5) / m * ng).astype(int), ng - 1) for m in labels.shape]
        full = ins[np.ix_(*idx)]
        f_in = float(full.mean())
        tot = float(pm.sum())
        n_in = float(pm[full].sum())
        sh = float(field["share"])
        share = n_in / tot if tot else 0.0
        if centres is not None and len(centres):
            box = np.array(labels.shape, float) * float(field["h"])
            ci = np.minimum((np.mod(centres, box) / box * ng).astype(int), ng - 1)
            sel = ins[ci[:, 0], ci[:, 1], ci[:, 2]]
            share = float(np.sum(vols[sel]) / max(np.sum(vols), 1e-30))
        out.update(n_clusters=field["n_clusters"], cluster_d_um=field["cluster_d_um"],
                   cluster_vol=f_in, share=sh, share_realised=share, share_voxels=n_in / tot if tot else 0.0,
                   vf_in=n_in / max(full.sum(), 1), vf_out=(tot - n_in) / max((~full).sum(), 1),
                   vf_in_target=want * sh / f_in if f_in > 0 else 0.0,
                   vf_out_target=want * (1.0 - sh) / (1.0 - f_in) if f_in < 1 else 0.0,
                   centres_um=field["centres_um"])
    return out


def _generate_region(N, h, phases, disp, **kw):
    """Particles only in a slab of the cube (rve.dispersion mode 'region'):
    built as a film of the slab's thickness - every particle wholly inside it
    - with the loading raised so that the cube keeps its volume fractions,
    padded with matrix and turned so that the slab lies across `axis`."""
    ax = "xyz".index(disp.get("axis", "z"))
    k0 = int(round(float(disp["from"]) * N))
    k1 = min(N, max(int(round(float(disp["to"]) * N)), k0 + 2))
    k0 = min(k0, k1 - 2)
    nzs = k1 - k0
    grow = float(N) / nzs
    log = kw.get("log") or (lambda *a: None)
    log(f"  particles only for {disp.get('axis', 'z')} from {k0 * h:.4g} to {k1 * h:.4g} µm ({nzs} of {N} voxel "
        f"layers, loaded {grow:.3g} x higher there); matrix elsewhere")
    lab, info = generate(N, h, [dict(ph, vf=float(ph["vf"]) * grow) for ph in phases], nz=nzs, skin=0, **kw)
    if lab is None:
        return None, info                          # short: packed again by the caller (_generate_kept)
    pad = ((0, 0), (0, 0), (k0, N - k1))
    lab = np.pad(lab, pad)
    cm = info.get("contact_mask")
    if cm is not None:
        cm = np.pad(cm, pad + ((0, 0),) * (cm.ndim - 3))
    parts = info.get("particles")
    if parts is not None and len(parts["centers"]):
        parts["centers"] = parts["centers"] + np.array([0.0, 0.0, k0 * h])
    if ax != 2:
        # new axis a = old axis perm[a]: a cyclic turn (a proper rotation)
        perm = (2, 0, 1) if ax == 0 else (1, 2, 0)
        lab = np.ascontiguousarray(np.transpose(lab, perm))
        if cm is not None:
            cmt = np.transpose(cm, perm + tuple(range(3, cm.ndim)))
            c2 = np.zeros(cmt.shape, cm.dtype)
            for a in range(3):
                c2 |= (((cmt >> perm[a]) & 1) << a).astype(cm.dtype)
            cm = np.ascontiguousarray(c2)
        if parts is not None and len(parts["centers"]):
            Pm = np.eye(3)[list(perm)]
            parts["centers"] = np.ascontiguousarray(parts["centers"][:, list(perm)])
            # R's rows are the particle axes in the box frame
            parts["R"] = np.ascontiguousarray(parts["R"] @ Pm.T)
            parts["axes"] = parts["R"][:, 2, :] if len(parts["R"]) else np.zeros((0, 3))
    info["contact_mask"] = cm
    for pi in info["phases"]:
        for k in ("vf_target", "vf_voxel"):
            if k in pi:
                pi[k] = float(pi[k]) / grow
    info["nz"], info["film"], info["T_um"] = N, False, N * h
    info["dispersion"] = dispersion_report(lab, phases, disp)
    return lab, info


def _generate_sections(N, h, phases, seed=0, log=print, **kw):
    """Fillers confined to slabs of the cube (a phase's 'section', fractions
    of the edge along one axis). Every group of fillers that shares a slab is
    generated in it as a 'region' dispersion is - a film of the slab's
    thickness, every particle wholly inside it, padded with matrix - and the
    groups, whose slabs do not overlap (spec), are merged: labels, particle
    lists (polyhedron plane tables with their template numbers moved on),
    contact masks and counts. Contacts between particles of two slabs that
    meet are not counted; each group counts its own."""
    log = log or (lambda *a: None)
    groups = []
    for i, ph in enumerate(phases):
        sec = ph.get("section")
        if not sec or ph["shape"] == G.NETWORK or float(ph["vf"]) <= 0.0:
            continue
        for g in groups:
            if g[0] == sec:
                g[1].append(i)
                break
        else:
            groups.append((sec, [i]))
    t0 = time.time()
    labels = np.zeros((N, N, N), np.uint8)
    info = {"route": None, "contacts_mode": kw.get("contacts"), "gap_vox": None,
            "phases": [{"name": ph.get("name", f"phase {i + 1}"), "vf_target": float(ph["vf"]), "vf_voxel": 0.0,
                        "n_particles": 0, "jammed": False, "surface_true_um2": None, "surface_voxel_um2": 0.0,
                        "octant_cov": 0.0} for i, ph in enumerate(phases)]}
    cat = {"codes": [], "P": [], "R": [], "phase": [], "centers": []}
    plane_sets, nf_sets, meta = [], [], []
    cm = None
    sums = {"contact_faces": 0, "touching_pairs": 0, "voxel_conflicts": 0, "contacts_removed": 0}
    routes, shr, scales, secs = [], None, [], []
    for gi, (sec, idx) in enumerate(groups):
        if kw.get("should_stop") is not None and kw["should_stop"]():
            raise InterruptedError
        log(f"  section {gi + 1}: {', '.join(phases[i].get('name', str(i)) for i in idx)} in "
            f"{sec['axis']} {100 * sec['from']:.4g}-{100 * sec['to']:.4g} % of the edge")
        sub = [dict(phases[i], section=None) for i in idx]
        lab_g, ig = _generate_region(N, h, sub, {"mode": "region", "axis": sec["axis"], "from": sec["from"],
                                                 "to": sec["to"]}, seed=seed + 7919 * gi, log=log, **kw)
        lut = np.zeros(len(idx) + 1, np.uint8)
        lut[1:] = [i + 1 for i in idx]
        m = lab_g > 0
        labels[m] = lut[lab_g[m]]
        del m
        for k, i in enumerate(idx):
            info["phases"][i] = dict(ig["phases"][k], name=phases[i].get("name", f"phase {i + 1}"))
        pl, nf = ig["planes"]
        off = sum(len(x) for x in nf_sets)
        p = ig["particles"]
        P = np.array(p["P"], float, copy=True)
        if len(P):
            poly = np.asarray(p["codes"]) == 6
            P[poly, 1] += off
        cat["codes"].append(np.asarray(p["codes"], np.int64))
        cat["P"].append(P)
        cat["R"].append(np.asarray(p["R"], float))
        cat["phase"].append(np.asarray([idx[int(k)] for k in p["phase"]], np.int64))
        cat["centers"].append(np.asarray(p["centers"], float))
        plane_sets.append(np.asarray(pl))
        nf_sets.append(np.asarray(nf))
        meta += list(ig.get("poly_meta") or [])
        if ig.get("contact_mask") is not None:
            cm = ig["contact_mask"] if cm is None else (cm | ig["contact_mask"])
        for k_ in sums:
            sums[k_] += int(ig.get(k_, 0) or 0)
        routes.append(ig.get("route") or "")
        if ig.get("pack_scale") is not None:
            scales.append(float(ig["pack_scale"]))
        s_ = ig.get("shrunk")
        if s_ and s_.get("n"):
            if shr is None:
                shr = dict(s_)
            else:
                tot = shr["n"] + s_["n"]
                shr = {"n": tot, "min": min(shr["min"], s_["min"]),
                       "mean": (shr["mean"] * shr["n"] + s_["mean"] * s_["n"]) / tot,
                       "below_90": int(shr.get("below_90", 0)) + int(s_.get("below_90", 0))}
        info["gap_vox"] = ig.get("gap_vox")
        info["overlap_vox"] = max(int(info.get("overlap_vox") or 0), int(ig.get("overlap_vox") or 0))
        info["overlap_steps"] = ig.get("overlap_steps")
        secs.append({"axis": sec["axis"], "from": sec["from"], "to": sec["to"],
                     "phases": [phases[i].get("name", str(i)) for i in idx],
                     "vf_in_section": float(sum(ig["phases"][k]["vf_voxel"] for k in range(len(idx))))
                     / max(float(sec["to"]) - float(sec["from"]), 1e-9)})
    if plane_sets:
        planes = np.concatenate(plane_sets, axis=0)
        nfaces = np.concatenate(nf_sets)
    else:
        planes, nfaces = SH.EMPTY_PLANES
    joined = {k: (np.concatenate(v) if v else None) for k, v in cat.items()}
    info["particles"] = {"codes": joined["codes"] if joined["codes"] is not None else np.zeros(0, np.int64),
                         "P": joined["P"] if joined["P"] is not None else np.zeros((0, 6)),
                         "R": joined["R"] if joined["R"] is not None else np.zeros((0, 3, 3)),
                         "phase": joined["phase"] if joined["phase"] is not None else np.zeros(0, np.int64),
                         "centers": joined["centers"] if joined["centers"] is not None else np.zeros((0, 3))}
    info["particles"]["axes"] = (info["particles"]["R"][:, 2, :] if len(info["particles"]["R"])
                                 else np.zeros((0, 3)))
    info["planes"] = (planes, nfaces)
    info["poly_meta"] = meta
    info["contact_mask"] = cm
    info.update(sums)
    info["route"] = "sections: " + "; ".join(dict.fromkeys(r for r in routes if r))
    info["sections"] = secs
    if shr is not None:
        info["shrunk"] = shr
    if scales:
        info["pack_scale"] = min(scales)
    info["seconds"] = time.time() - t0
    info["N"], info["h_um"], info["L_um"] = N, h, N * h
    info["nz"], info["film"], info["T_um"] = N, False, N * h
    return labels, info


def sample_positions(n, rho, L, Lz, rng):
    """n positions in the box drawn from the relative density rho (rejection)."""
    out = np.empty((0, 3))
    rmax = float(rho.max())
    while len(out) < n:
        cand = rng.random((2 * (n - len(out)) + 16, 3)) * np.array([L, L, Lz])
        nx, ny, nz = rho.shape
        r = rho[(cand[:, 0] / L * nx).astype(int) % nx, (cand[:, 1] / L * ny).astype(int) % ny,
                (cand[:, 2] / Lz * nz).astype(int) % nz]
        out = np.concatenate([out, cand[rng.random(len(cand)) * rmax <= r]])
    return out[:n]


@njit(cache=True)
def raster_all_serial(owner, phase_of, overlap_of, net_of, h, codes, centers, Rs, Ps, planes, nfaces,
                      insets, phase_arr, pid0, buf, zwall=False):
    """Rasterise a particle list without collision checks. Returns (next id, conflicts).
    The reference of raster_all (the same on all cores)."""
    pid = pid0
    conflict = np.zeros(1, np.int64)
    for m in range(codes.shape[0]):
        phase_of[pid] = phase_arr[m]
        _place(owner, phase_of, overlap_of, net_of, h, codes[m], centers[m, 0], centers[m, 1],
               centers[m, 2], Rs[m], Ps[m], planes, nfaces, 0.0, insets[m], phase_arr[m], pid,
               False, False, conflict, buf, zwall)
        pid += 1
    return pid, conflict[0]


@njit(cache=True)
def _raster_track(owner, phase_of, overlap_of, h, codes, centers, Rs, Ps, planes, nfaces,
                  phase_arr, pid0, csum, ccnt, fsum, tsum, size, fac, floor, loser, buf, zwall=False):
    """Rasterise all particles; for every voxel two particles both claim,
    add its position to both particles' conflict sums (for the repair step),
    and a unit push along the line between the two centres - with the torque
    it exerts at that voxel - to their force and torque sums. A voxel
    beyond a film face pushes back into the film. loser counts, per particle,
    the shared voxels it should give way on when pushing is not enough: the
    clearly smaller of the two (size, volume less than 2/3 of the other's),
    the later one when their sizes are alike - unless one more 2 % step would
    take it below `floor` of its size (fac, the size factor so far): then the
    other, and both when neither can."""
    n0, n1, n2 = owner.shape
    L0 = n0 * h
    Lz0 = n2 * h
    for m in range(codes.shape[0]):
        pid = pid0 + m
        phase_of[pid] = phase_arr[m]
    total = 0
    for m in range(codes.shape[0]):
        pid = pid0 + m
        code = codes[m]
        cx, cy, cz = centers[m, 0], centers[m, 1], centers[m, 2]
        R = Rs[m]
        P = Ps[m]
        hx, hy, hz = SH.local_half_extents(code, P, planes, nfaces)
        ex = abs(R[0, 0]) * hx + abs(R[1, 0]) * hy + abs(R[2, 0]) * hz
        ey = abs(R[0, 1]) * hx + abs(R[1, 1]) * hy + abs(R[2, 1]) * hz
        ez = abs(R[0, 2]) * hx + abs(R[1, 2]) * hy + abs(R[2, 2]) * hz
        same_ok = overlap_of[phase_arr[m]] == 1
        for i in range(int(math.floor((cx - ex) / h - 0.5)), int(math.ceil((cx + ex) / h - 0.5)) + 1):
            dx = (i + 0.5) * h - cx
            ii = i % n0
            for j in range(int(math.floor((cy - ey) / h - 0.5)), int(math.ceil((cy + ey) / h - 0.5)) + 1):
                dy = (j + 0.5) * h - cy
                jj = j % n1
                for k in range(int(math.floor((cz - ez) / h - 0.5)), int(math.ceil((cz + ez) / h - 0.5)) + 1):
                    dz = (k + 0.5) * h - cz
                    lx = R[0, 0] * dx + R[0, 1] * dy + R[0, 2] * dz
                    ly = R[1, 0] * dx + R[1, 1] * dy + R[1, 2] * dz
                    lz = R[2, 0] * dx + R[2, 1] * dy + R[2, 2] * dz
                    if not SH.inside_local(code, lx, ly, lz, P, planes, nfaces, 0.0):
                        continue
                    if zwall and (k < 0 or k >= n2):
                        # beyond the film face: a conflict with the wall, which
                        # pushes the particle back inside
                        total += 1
                        csum[m, 0] += dx
                        csum[m, 1] += dy
                        csum[m, 2] += dz
                        ccnt[m] += 1
                        loser[m] += 1
                        wz = 1.0 if k < 0 else -1.0
                        fsum[m, 2] += wz
                        tsum[m, 0] += dy * wz
                        tsum[m, 1] -= dx * wz
                        continue
                    kk = k % n2
                    o = owner[ii, jj, kk]
                    if o == 0:
                        owner[ii, jj, kk] = pid
                    elif o != pid:
                        if same_ok and phase_of[o] == phase_arr[m]:
                            continue
                        total += 1
                        # conflict: the voxel (as an offset from each centre)
                        om = o - pid0
                        csum[m, 0] += dx
                        csum[m, 1] += dy
                        csum[m, 2] += dz
                        ccnt[m] += 1
                        ox = (i + 0.5) * h - centers[om, 0]
                        oy = (j + 0.5) * h - centers[om, 1]
                        oz = (k + 0.5) * h - centers[om, 2]
                        ox -= L0 * math.floor(ox / L0 + 0.5)
                        oy -= L0 * math.floor(oy / L0 + 0.5)
                        if not zwall:
                            oz -= Lz0 * math.floor(oz / Lz0 + 0.5)
                        csum[om, 0] += ox
                        csum[om, 1] += oy
                        csum[om, 2] += oz
                        ccnt[om] += 1
                        can_m = fac[m] * 0.98 >= floor
                        can_o = fac[om] * 0.98 >= floor
                        if can_m != can_o:
                            if can_m:
                                loser[m] += 1
                            else:
                                loser[om] += 1
                        elif not can_m:
                            loser[m] += 1
                            loser[om] += 1
                        elif size[m] < 0.67 * size[om]:
                            loser[m] += 1
                        elif size[om] < 0.67 * size[m]:
                            loser[om] += 1
                        elif m > om:
                            loser[m] += 1
                        else:
                            loser[om] += 1
                        # unit push from the other centre towards this one
                        ux = cx - centers[om, 0]
                        uy = cy - centers[om, 1]
                        uz = cz - centers[om, 2]
                        ux -= L0 * math.floor(ux / L0 + 0.5)
                        uy -= L0 * math.floor(uy / L0 + 0.5)
                        if not zwall:
                            uz -= Lz0 * math.floor(uz / Lz0 + 0.5)
                        un = math.sqrt(ux * ux + uy * uy + uz * uz)
                        if un < 1e-12:
                            ux, uy, uz, un = 1.0, 0.0, 0.0, 1.0
                        ux /= un
                        uy /= un
                        uz /= un
                        fsum[m, 0] += ux
                        fsum[m, 1] += uy
                        fsum[m, 2] += uz
                        tsum[m, 0] += dy * uz - dz * uy
                        tsum[m, 1] += dz * ux - dx * uz
                        tsum[m, 2] += dx * uy - dy * ux
                        fsum[om, 0] -= ux
                        fsum[om, 1] -= uy
                        fsum[om, 2] -= uz
                        tsum[om, 0] -= oy * uz - oz * uy
                        tsum[om, 1] -= oz * ux - ox * uz
                        tsum[om, 2] -= ox * uy - oy * ux
    return total


@njit(cache=True)
def _touch_track(owner, phase_of, overlap_of, net_of, pid0, n, h, centers, csum, ccnt, fwd, zper=True):
    """For every pair of neighbouring voxels (26 directions) held by two
    different particles, add the contact point to both particles' sums."""
    n0, n1, n2 = owner.shape
    L0 = n0 * h
    total = 0
    for i in range(n0):
        for j in range(n1):
            for k in range(n2):
                o = owner[i, j, k]
                if o < pid0 or o >= pid0 + n:
                    continue
                po = phase_of[o]
                for nb in range(fwd.shape[0]):
                    ni = (i + fwd[nb, 0]) % n0
                    nj = (j + fwd[nb, 1]) % n1
                    kz = k + fwd[nb, 2]
                    if not zper and (kz < 0 or kz >= n2):
                        continue
                    nk = kz % n2
                    o2 = owner[ni, nj, nk]
                    if o2 == o or o2 < pid0 or o2 >= pid0 + n:
                        continue
                    p2 = phase_of[o2]
                    if net_of[p2] == 1 or (overlap_of[po] == 1 and p2 == po):
                        continue
                    total += 1
                    x = (i + 0.5 + 0.5 * fwd[nb, 0]) * h
                    y = (j + 0.5 + 0.5 * fwd[nb, 1]) * h
                    z = (k + 0.5 + 0.5 * fwd[nb, 2]) * h
                    for m in (o - pid0, o2 - pid0):
                        dx = x - centers[m, 0]
                        dy = y - centers[m, 1]
                        dz = z - centers[m, 2]
                        dx -= L0 * math.floor(dx / L0 + 0.5)
                        dy -= L0 * math.floor(dy / L0 + 0.5)
                        dz -= L0 * math.floor(dz / L0 + 0.5)
                        csum[m, 0] += dx
                        csum[m, 1] += dy
                        csum[m, 2] += dz
                        ccnt[m] += 1
    return total


# =========================================================================
# parallel rasterisation (5.5.1): the results of the serial loops above to the
# last bit, on all cores. The owner of a voxel is the particle of the lowest
# number that covers it - the one that claims it first in the serial loop -
# found plane by plane in parallel; the conflicts each particle meets are then
# collected in parallel, in its own voxel order, and added up serially in the
# order of the serial loop, so that every floating-point sum is formed exactly
# as before. The serial functions stay as the reference (self-test)
# =========================================================================
@njit(cache=True)
def _bbox(code, R, P, planes, nfaces, gap, h, cx, cy, cz):
    """The voxel index range a particle's box covers, as _place computes it."""
    hx, hy, hz = SH.local_half_extents(code, P, planes, nfaces)
    hx += gap
    hy += gap
    hz += gap
    ex = abs(R[0, 0]) * hx + abs(R[1, 0]) * hy + abs(R[2, 0]) * hz
    ey = abs(R[0, 1]) * hx + abs(R[1, 1]) * hy + abs(R[2, 1]) * hz
    ez = abs(R[0, 2]) * hx + abs(R[1, 2]) * hy + abs(R[2, 2]) * hz
    return (int(math.floor((cx - ex) / h - 0.5)), int(math.ceil((cx + ex) / h - 0.5)),
            int(math.floor((cy - ey) / h - 0.5)), int(math.ceil((cy + ey) / h - 0.5)),
            int(math.floor((cz - ez) / h - 0.5)), int(math.ceil((cz + ez) / h - 0.5)))


@njit(parallel=True, cache=True)
def _bboxes(h, codes, centers, Rs, Ps, planes, nfaces, bb):
    for m in prange(codes.shape[0]):
        b = _bbox(codes[m], Rs[m], Ps[m], planes, nfaces, 0.0, h, centers[m, 0], centers[m, 1], centers[m, 2])
        for q in range(6):
            bb[m, q] = b[q]


@njit(parallel=True, cache=True)
def _owner_min(owner, phase_of, overlap_of, phase_arr, h, codes, centers, Rs, Ps, planes, nfaces, insets, bb,
               pid0, zwall, wall_events, flag):
    """Every free voxel a particle covers goes to the particle of the lowest
    number among those covering it; one x plane of the grid per task, the
    particles in their order within it. A particle that finds a voxel taken
    (by a lower number: it is the later one, as in the serial loop) - or, with
    wall_events, a voxel beyond a film face - is flagged: only those have
    conflicts to collect."""
    n0, n1, n2 = owner.shape
    n = codes.shape[0]
    for ii in prange(n0):
        for m in range(n):
            i0 = bb[m, 0]
            i1 = bb[m, 1]
            i = i0 + (ii - i0) % n0
            if i > i1:
                continue
            cx, cy, cz = centers[m, 0], centers[m, 1], centers[m, 2]
            R = Rs[m]
            P = Ps[m]
            code = codes[m]
            ins = insets[m]
            pid = pid0 + m
            phase = phase_arr[m]
            same_ok = overlap_of[phase] == 1
            while i <= i1:
                dx = (i + 0.5) * h - cx
                for j in range(bb[m, 2], bb[m, 3] + 1):
                    dy = (j + 0.5) * h - cy
                    jj = j % n1
                    for k in range(bb[m, 4], bb[m, 5] + 1):
                        dz = (k + 0.5) * h - cz
                        lx = R[0, 0] * dx + R[0, 1] * dy + R[0, 2] * dz
                        ly = R[1, 0] * dx + R[1, 1] * dy + R[1, 2] * dz
                        lz = R[2, 0] * dx + R[2, 1] * dy + R[2, 2] * dz
                        if not SH.inside_local(code, lx, ly, lz, P, planes, nfaces, ins):
                            continue
                        if zwall and (k < 0 or k >= n2):
                            if wall_events:
                                flag[m] = 1
                            continue
                        kk = k % n2
                        o = owner[ii, jj, kk]
                        if o == 0:
                            owner[ii, jj, kk] = pid
                        elif o != pid and not (same_ok and phase_of[o] == phase):
                            flag[m] = 1
                i += n0


@njit(parallel=True, cache=True)
def _owner_rec(owner, phase_of, overlap_of, phase_arr, h, codes, centers, Rs, Ps, planes, nfaces, insets, bb,
               pid0, zwall, wall_events, rec, nrec):
    """_owner_min that also writes down the conflicts as it meets them. When a
    particle finds a voxel of its plane taken, the owner is final - the lower
    numbers of that plane came first, and no other task writes the plane - so
    the conflict is the one the serial loop meets. Each thread writes
    (particle, owner or -1, i, j, k) to its own rows of rec; nrec counts them
    (beyond the rows: rec was too small, the caller collects them again)."""
    n0, n1, n2 = owner.shape
    n = codes.shape[0]
    cap = rec.shape[1]
    for ii in prange(n0):
        tid = get_thread_id()
        for m in range(n):
            i0 = bb[m, 0]
            i1 = bb[m, 1]
            i = i0 + (ii - i0) % n0
            if i > i1:
                continue
            cx, cy, cz = centers[m, 0], centers[m, 1], centers[m, 2]
            R = Rs[m]
            P = Ps[m]
            code = codes[m]
            ins = insets[m]
            pid = pid0 + m
            phase = phase_arr[m]
            same_ok = overlap_of[phase] == 1
            while i <= i1:
                dx = (i + 0.5) * h - cx
                for j in range(bb[m, 2], bb[m, 3] + 1):
                    dy = (j + 0.5) * h - cy
                    jj = j % n1
                    for k in range(bb[m, 4], bb[m, 5] + 1):
                        dz = (k + 0.5) * h - cz
                        lx = R[0, 0] * dx + R[0, 1] * dy + R[0, 2] * dz
                        ly = R[1, 0] * dx + R[1, 1] * dy + R[1, 2] * dz
                        lz = R[2, 0] * dx + R[2, 1] * dy + R[2, 2] * dz
                        if not SH.inside_local(code, lx, ly, lz, P, planes, nfaces, ins):
                            continue
                        o = 0
                        if zwall and (k < 0 or k >= n2):
                            if not wall_events:
                                continue
                            o = -1
                        else:
                            kk = k % n2
                            o = owner[ii, jj, kk]
                            if o == 0:
                                owner[ii, jj, kk] = pid
                                continue
                            if o == pid or (same_ok and phase_of[o] == phase):
                                continue
                        p = nrec[tid]
                        if p < cap:
                            rec[tid, p, 0] = m
                            rec[tid, p, 1] = o
                            rec[tid, p, 2] = i
                            rec[tid, p, 3] = j
                            rec[tid, p, 4] = k
                        nrec[tid] = p + 1
                i += n0


@njit(cache=True)
def _conflicts_of(owner, phase_of, overlap_of, h, code, cx, cy, cz, R, P, planes, nfaces, ins, phase, pid,
                  b, zwall, wall_events, rec, p):
    """The conflicts one particle meets, in its voxel order: a voxel another
    particle owns (owner number, i, j, k) and, with wall_events, a voxel
    beyond a film face (-1, i, j, k). Written to rec from row p when rec has
    rows; returns the count."""
    n0, n1, n2 = owner.shape
    same_ok = overlap_of[phase] == 1
    c = 0
    fill = rec.shape[0] > 0
    for i in range(b[0], b[1] + 1):
        dx = (i + 0.5) * h - cx
        ii = i % n0
        for j in range(b[2], b[3] + 1):
            dy = (j + 0.5) * h - cy
            jj = j % n1
            for k in range(b[4], b[5] + 1):
                dz = (k + 0.5) * h - cz
                lx = R[0, 0] * dx + R[0, 1] * dy + R[0, 2] * dz
                ly = R[1, 0] * dx + R[1, 1] * dy + R[1, 2] * dz
                lz = R[2, 0] * dx + R[2, 1] * dy + R[2, 2] * dz
                if not SH.inside_local(code, lx, ly, lz, P, planes, nfaces, ins):
                    continue
                if zwall and (k < 0 or k >= n2):
                    if wall_events:
                        if fill:
                            rec[p + c, 0] = -1
                            rec[p + c, 1] = i
                            rec[p + c, 2] = j
                            rec[p + c, 3] = k
                        c += 1
                    continue
                o = owner[ii, jj, k % n2]
                if o == pid:
                    continue
                if same_ok and phase_of[o] == phase:
                    continue
                if fill:
                    rec[p + c, 0] = o
                    rec[p + c, 1] = i
                    rec[p + c, 2] = j
                    rec[p + c, 3] = k
                c += 1
    return c


@njit(parallel=True, cache=True)
def _conflict_count(owner, phase_of, overlap_of, h, codes, centers, Rs, Ps, planes, nfaces, insets, phase_arr,
                    bb, pid0, zwall, wall_events, ids, cnt):
    none = np.zeros((0, 4), np.int64)
    for t in prange(ids.shape[0]):
        m = ids[t]
        cnt[m] = _conflicts_of(owner, phase_of, overlap_of, h, codes[m], centers[m, 0], centers[m, 1],
                               centers[m, 2], Rs[m], Ps[m], planes, nfaces, insets[m], phase_arr[m], pid0 + m,
                               bb[m], zwall, wall_events, none, 0)


@njit(parallel=True, cache=True)
def _conflict_fill(owner, phase_of, overlap_of, h, codes, centers, Rs, Ps, planes, nfaces, insets, phase_arr,
                   bb, pid0, zwall, ids, start, rec):
    for t in prange(ids.shape[0]):
        m = ids[t]
        _conflicts_of(owner, phase_of, overlap_of, h, codes[m], centers[m, 0], centers[m, 1], centers[m, 2],
                      Rs[m], Ps[m], planes, nfaces, insets[m], phase_arr[m], pid0 + m, bb[m], zwall, True,
                      rec, start[t])


@njit(cache=True)
def _track_replay(rec_m, rec, h, centers, pid0, csum, ccnt, fsum, tsum, size, fac, floor, loser, L0, Lz0,
                  zwall):
    """The sums of _raster_track from the conflicts, added in its order."""
    total = 0
    for r in range(rec.shape[0]):
        m = rec_m[r]
        o = rec[r, 0]
        i, j, k = rec[r, 1], rec[r, 2], rec[r, 3]
        cx, cy, cz = centers[m, 0], centers[m, 1], centers[m, 2]
        dx = (i + 0.5) * h - cx
        dy = (j + 0.5) * h - cy
        dz = (k + 0.5) * h - cz
        if o < 0:
            total += 1
            csum[m, 0] += dx
            csum[m, 1] += dy
            csum[m, 2] += dz
            ccnt[m] += 1
            loser[m] += 1
            wz = 1.0 if k < 0 else -1.0
            fsum[m, 2] += wz
            tsum[m, 0] += dy * wz
            tsum[m, 1] -= dx * wz
            continue
        total += 1
        om = o - pid0
        csum[m, 0] += dx
        csum[m, 1] += dy
        csum[m, 2] += dz
        ccnt[m] += 1
        ox = (i + 0.5) * h - centers[om, 0]
        oy = (j + 0.5) * h - centers[om, 1]
        oz = (k + 0.5) * h - centers[om, 2]
        ox -= L0 * math.floor(ox / L0 + 0.5)
        oy -= L0 * math.floor(oy / L0 + 0.5)
        if not zwall:
            oz -= Lz0 * math.floor(oz / Lz0 + 0.5)
        csum[om, 0] += ox
        csum[om, 1] += oy
        csum[om, 2] += oz
        ccnt[om] += 1
        can_m = fac[m] * 0.98 >= floor
        can_o = fac[om] * 0.98 >= floor
        if can_m != can_o:
            if can_m:
                loser[m] += 1
            else:
                loser[om] += 1
        elif not can_m:
            loser[m] += 1
            loser[om] += 1
        elif size[m] < 0.67 * size[om]:
            loser[m] += 1
        elif size[om] < 0.67 * size[m]:
            loser[om] += 1
        elif m > om:
            loser[m] += 1
        else:
            loser[om] += 1
        ux = cx - centers[om, 0]
        uy = cy - centers[om, 1]
        uz = cz - centers[om, 2]
        ux -= L0 * math.floor(ux / L0 + 0.5)
        uy -= L0 * math.floor(uy / L0 + 0.5)
        if not zwall:
            uz -= Lz0 * math.floor(uz / Lz0 + 0.5)
        un = math.sqrt(ux * ux + uy * uy + uz * uz)
        if un < 1e-12:
            ux, uy, uz, un = 1.0, 0.0, 0.0, 1.0
        ux /= un
        uy /= un
        uz /= un
        fsum[m, 0] += ux
        fsum[m, 1] += uy
        fsum[m, 2] += uz
        tsum[m, 0] += dy * uz - dz * uy
        tsum[m, 1] += dz * ux - dx * uz
        tsum[m, 2] += dx * uy - dy * ux
        fsum[om, 0] -= ux
        fsum[om, 1] -= uy
        fsum[om, 2] -= uz
        tsum[om, 0] -= oy * uz - oz * uy
        tsum[om, 1] -= oz * ux - ox * uz
        tsum[om, 2] -= ox * uy - oy * ux
    return total


_REC_ROWS = [1 << 16]                # rows per thread for the conflicts (grows with the need)


def _conflict_records(owner, phase_of, overlap_of, h, codes, centers, Rs, Ps, planes, nfaces, insets, ph_arr,
                      pid0, zwall, wall_events):
    """Owner map (lowest number first) and every particle's conflicts in the
    serial order: (particle of each row, rows (owner or -1, i, j, k)).
    One pass when the conflicts fit the threads' rows (then sorted into the
    serial order: particle, then i, j, k); otherwise the owner map is kept and
    the conflicts are counted and collected particle by particle."""
    n = len(codes)
    bb = np.empty((n, 6), np.int64)
    _bboxes(float(h), codes, centers, Rs, Ps, planes, nfaces, bb)
    nt = get_num_threads()
    rows = _REC_ROWS[0]
    rec5 = np.empty((nt, rows, 5), np.int64)
    nrec = np.zeros(nt, np.int64)
    _owner_rec(owner, phase_of, overlap_of, ph_arr, float(h), codes, centers, Rs, Ps, planes, nfaces, insets, bb,
               pid0, zwall, wall_events, rec5, nrec)
    total = int(nrec.sum())
    # rows for the next call: room for all of them in one thread, within
    # about 192 MB for all threads (more conflicts take the second path)
    _REC_ROWS[0] = int(min(max(1 << 16, 2 * total), max(1 << 16, 192_000_000 // (40 * nt))))
    if nrec.max() <= rows:
        allr = np.concatenate([rec5[t, :nrec[t]] for t in range(nt)]) if total else np.zeros((0, 5), np.int64)
        order = np.lexsort((allr[:, 4], allr[:, 3], allr[:, 2], allr[:, 0]))
        allr = allr[order]
        return np.ascontiguousarray(allr[:, 0]), np.ascontiguousarray(allr[:, 1:])
    del rec5
    # more than the rows held: the owner map is final, collect particle by particle
    cnt = np.zeros(n, np.int64)
    _conflict_count(owner, phase_of, overlap_of, float(h), codes, centers, Rs, Ps, planes, nfaces, insets, ph_arr,
                    bb, pid0, zwall, wall_events, np.arange(n, dtype=np.int64), cnt)
    ids = np.flatnonzero(cnt).astype(np.int64)
    start = np.zeros(len(ids), np.int64)
    if len(ids):
        start[1:] = np.cumsum(cnt[ids])[:-1]
    rec = np.empty((int(cnt.sum()), 4), np.int64)
    if len(ids):
        _conflict_fill(owner, phase_of, overlap_of, float(h), codes, centers, Rs, Ps, planes, nfaces, insets,
                       ph_arr, bb, pid0, zwall, ids, start, rec)
    return np.repeat(ids, cnt[ids]), rec


def raster_track_par(owner, phase_of, overlap_of, h, codes, centers, Rs, Ps, planes, nfaces,
                     phase_arr, pid0, csum, ccnt, fsum, tsum, size, fac, floor, loser, buf, zwall=False, inset=0.0):
    """_raster_track on all cores: the same owner map, sums and count.
    inset > 0: every shape drawn that much smaller (an overlap of twice it
    allowed between the full shapes)."""
    n = len(codes)
    phase_of[pid0:pid0 + n] = phase_arr
    rec_m, rec = _conflict_records(owner, phase_of, overlap_of, h, codes, centers, Rs, Ps, planes, nfaces,
                                   np.full(n, float(inset)), phase_arr, pid0, zwall, True)
    return int(_track_replay(rec_m, rec, float(h), centers, pid0, csum, ccnt, fsum, tsum, size, fac, float(floor),
                             loser, owner.shape[0] * float(h), owner.shape[2] * float(h), zwall))


@njit(parallel=True, cache=True)
def _claims(cnt, phv, bad, a, n0x, h, codes, centers, Rs, Ps, planes, nfaces, bb, phase_arr, overlap_of, zwall):
    """The x planes a .. a + cnt.shape[0] of the grid: how many particles
    claim each voxel (cnt, at most 255), the phase of the first (phv), and
    whether two of them may not share it (bad: not two particles of one phase
    whose overlap is permitted). One x plane per task, every particle's exact
    shape tested at the voxel centres as the generator draws it."""
    ns, n1, n2 = cnt.shape
    n = codes.shape[0]
    for t in prange(ns):
        ii = a + t
        for m in range(n):
            i0 = bb[m, 0]
            i1 = bb[m, 1]
            # the periodic images of plane ii inside the particle's x range
            i = i0 + (ii - i0) % n0x[0]
            if i > i1:
                continue
            cx, cy, cz = centers[m, 0], centers[m, 1], centers[m, 2]
            R = Rs[m]
            P = Ps[m]
            code = codes[m]
            p = phase_arr[m]
            while i <= i1:
                dx = (i + 0.5) * h - cx
                for j in range(bb[m, 2], bb[m, 3] + 1):
                    dy = (j + 0.5) * h - cy
                    jj = j % n1
                    for k in range(bb[m, 4], bb[m, 5] + 1):
                        dz = (k + 0.5) * h - cz
                        lx = R[0, 0] * dx + R[0, 1] * dy + R[0, 2] * dz
                        ly = R[1, 0] * dx + R[1, 1] * dy + R[1, 2] * dz
                        lz = R[2, 0] * dx + R[2, 1] * dy + R[2, 2] * dz
                        if not SH.inside_local(code, lx, ly, lz, P, planes, nfaces, 0.0):
                            continue
                        if zwall and (k < 0 or k >= n2):
                            continue
                        kk = k % n2
                        c = cnt[t, jj, kk]
                        if c == 0:
                            phv[t, jj, kk] = p
                        elif not (overlap_of[p] == 1 and phv[t, jj, kk] == p):
                            bad[t, jj, kk] = 1
                        if c < 255:
                            cnt[t, jj, kk] = c + 1
                i += n0x[0]


def overlap_check(shape, h, info, phases, film=False, slab_bytes=256 * 2 ** 20):
    """An independent check of the structure, whatever made it: every
    particle's exact shape drawn on the grid once more, and the voxels that
    two particles claim counted. The labels hold one owner per voxel, so an
    overlap is invisible in them; this pass is not. Voxels shared by two
    particles of a phase whose overlap is permitted are counted apart
    (intended). The grid is visited in x slabs of at most slab_bytes for
    three bytes per voxel. Returns {particles, particle_voxels, shared,
    permitted, of_particles, of_rve, max_claims, seconds}."""
    t0 = time.time()
    parts = info.get("particles") or {}
    codes = np.ascontiguousarray(parts.get("codes", np.zeros(0)), np.int64)
    n = len(codes)
    n0, n1, n2 = (int(v) for v in shape)
    total = n0 * n1 * n2
    out = {"particles": n, "particle_voxels": 0, "shared": 0, "permitted": 0, "of_particles": 0.0, "of_rve": 0.0,
           "max_claims": 1 if n else 0, "seconds": 0.0}
    if n == 0 or "planes" not in info:
        return out
    planes, nfaces = info["planes"]
    C = np.ascontiguousarray(parts["centers"], float)
    R = np.ascontiguousarray(parts["R"], float)
    P = np.ascontiguousarray(parts["P"], float)
    ph = np.ascontiguousarray(parts["phase"], np.int64)
    overlap_of = np.array([1 if p.get("overlap") else 0 for p in phases] + [0] * 2, np.uint8)
    bb = np.empty((n, 6), np.int64)
    _bboxes(float(h), codes, C, R, P, planes, nfaces, bb)
    step = max(1, min(n0, int(slab_bytes // max(3 * n1 * n2, 1))))
    pv = shared = perm = 0
    mx = 0
    for a in range(0, n0, step):
        ns = min(step, n0 - a)
        cnt = np.zeros((ns, n1, n2), np.uint8)
        phv = np.zeros((ns, n1, n2), np.int64 if len(phases) > 250 else np.uint8)
        bad = np.zeros((ns, n1, n2), np.uint8)
        _claims(cnt, phv, bad, a, np.array([n0], np.int64), float(h), codes, C, R, P, planes, nfaces, bb, ph,
                overlap_of, bool(film))
        pv += int(np.count_nonzero(cnt))
        shared += int(np.count_nonzero(bad))
        perm += int(np.count_nonzero((cnt >= 2) & (bad == 0)))
        mx = max(mx, int(cnt.max()))
        del cnt, phv, bad
    out.update(particle_voxels=pv, shared=shared, permitted=perm, max_claims=mx,
               of_particles=shared / pv if pv else 0.0, of_rve=shared / total if total else 0.0,
               seconds=time.time() - t0)
    return out


def raster_all_par(owner, phase_of, overlap_of, net_of, h, codes, centers, Rs, Ps, planes, nfaces,
                   insets, phase_arr, pid0, buf, zwall=False):
    """raster_all on all cores: (next id, conflicts), the same owner map."""
    n = len(codes)
    if n == 0:
        return pid0, 0
    phase_of[pid0:pid0 + n] = phase_arr
    bb = np.empty((n, 6), np.int64)
    _bboxes(float(h), codes, centers, Rs, Ps, planes, nfaces, bb)
    ins = np.asarray(insets, float)
    flag = np.zeros(n, np.int8)
    _owner_min(owner, phase_of, overlap_of, phase_arr, float(h), codes, centers, Rs, Ps, planes, nfaces, ins, bb,
               pid0, zwall, False, flag)
    cnt = np.zeros(n, np.int64)
    _conflict_count(owner, phase_of, overlap_of, float(h), codes, centers, Rs, Ps, planes, nfaces, ins, phase_arr,
                    bb, pid0, zwall, False, np.flatnonzero(flag).astype(np.int64), cnt)
    return pid0 + n, int(cnt.sum())


@njit(cache=True)
def _fits(owner, phase_of, overlap_of, net_of, h, code, cx, cy, cz, R, P, planes, nfaces, gap, inset, phase,
          pid, sep1, zwall):
    """_place(check=True) without writing: the free voxels the particle would
    take (0: none - the serial loop then tries again), or -1 on a collision."""
    n0, n1, n2 = owner.shape
    b = _bbox(code, R, P, planes, nfaces, gap, h, cx, cy, cz)
    n_in = 0
    same_ok = overlap_of[phase] == 1
    for i in range(b[0], b[1] + 1):
        dx = (i + 0.5) * h - cx
        ii = i % n0
        for j in range(b[2], b[3] + 1):
            dy = (j + 0.5) * h - cy
            jj = j % n1
            for k in range(b[4], b[5] + 1):
                dz = (k + 0.5) * h - cz
                lx = R[0, 0] * dx + R[0, 1] * dy + R[0, 2] * dz
                ly = R[1, 0] * dx + R[1, 1] * dy + R[1, 2] * dz
                lz = R[2, 0] * dx + R[2, 1] * dy + R[2, 2] * dz
                if not SH.inside_local(code, lx, ly, lz, P, planes, nfaces, -gap if gap > 0.0 else inset):
                    continue
                if zwall and (k < 0 or k >= n2):
                    return -1
                kk = k % n2
                o = owner[ii, jj, kk]
                if o != 0 and o != pid:
                    if not (same_ok and phase_of[o] == phase):
                        return -1
                if gap > 0.0:
                    if not SH.inside_local(code, lx, ly, lz, P, planes, nfaces, inset):
                        continue
                if sep1:
                    for nb in range(26):
                        ni = (ii + _NB26[nb, 0]) % n0
                        nj = (jj + _NB26[nb, 1]) % n1
                        nk = (kk + _NB26[nb, 2]) % n2
                        o = owner[ni, nj, nk]
                        if o != 0 and o != pid:
                            po = phase_of[o]
                            if net_of[po] == 0 and not (same_ok and po == phase):
                                return -1
                if owner[ii, jj, kk] == 0:
                    n_in += 1
    return n_in


@njit(parallel=True, cache=True)
def _fits_batch(owner, phase_of, overlap_of, net_of, h, code, R, P, planes, nfaces, gap, phase, pid, sep1, zwall,
                cand, nc, res, inset=0.0):
    for t in prange(nc):
        res[t] = _fits(owner, phase_of, overlap_of, net_of, h, code, cand[t, 0], cand[t, 1], cand[t, 2], R, P,
                       planes, nfaces, gap, inset, phase, pid, sep1, zwall)


raster_all = raster_all_par


def _rotate_rows(Rs, idx, axis, ang):
    """Turn the particles idx by `ang` (radians, per particle) about `axis`
    (world, per particle): every row of Rs[idx] (a local axis in the world) is
    rotated, then the frame is made orthonormal again."""
    u = axis / np.linalg.norm(axis, axis=1, keepdims=True)
    K = np.zeros((len(idx), 3, 3))
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 2] = -u[:, 2], u[:, 1], -u[:, 0]
    K[:, 1, 0], K[:, 2, 0], K[:, 2, 1] = u[:, 2], -u[:, 1], u[:, 0]
    sa, oc = np.sin(ang)[:, None, None], (1.0 - np.cos(ang))[:, None, None]
    Q = np.eye(3)[None] + sa * K + oc * np.einsum("nij,njk->nik", K, K)
    R = np.einsum("nij,nkj->nik", Rs[idx], Q)
    z = R[:, 2] / np.linalg.norm(R[:, 2], axis=1, keepdims=True)
    x = R[:, 0] - np.sum(R[:, 0] * z, axis=1, keepdims=True) * z
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    Rs[idx] = np.stack([x, np.cross(z, x), z], axis=1)


# the size a particle keeps at least while the repair can shrink the other
# one of a pair: 0.98^4, a step above the 0.9 down to which the check
# 'Particles shrunk' warns (two particles both there still shrink once more)
SHRINK_FLOOR = 0.92


def repair_overlaps(owner, phase_of, overlap_of, h, codes, C, Rs, Ps, planes, nfaces, ph_arr, pid0,
                    log=None, max_rounds=160, net_of=None, apart=False, apart_rounds=300, zwall=False,
                    rotmode=None, shrink=True, names=None, inset=0.0, gain_stop=0.01):
    """Push and turn particles off the voxels they share until no voxel is
    claimed twice; what pushing cannot clear is cleared by shrinking.

    The clump approximation misses the corners, edges and rims of boxes,
    flakes, cylinders and polyhedra (a flake 8 x 8 x 1.5 um is covered to
    35 % by its 40 packing spheres, a cube to 82 %), so after the clump
    packing the exact shapes overlap there. Each round rasterises the exact
    shapes; every voxel two particles share pushes them apart along the line
    between their centres, and turns them by the torque that push exerts at
    the voxel (rotmode per particle: -1 none, 0 free, 1 about its own axis,
    2 also about z - the orientation the phase asks for is kept). Corners
    caught in each other come free by turning, which pushing alone could not
    do in a dense packing (cubes and flakes at 45 vol% kept 271 shared voxels).

    From max_rounds / 2 on, the pushing stops once 40 rounds have passed
    without lowering the fewest count of shared voxels by 1 % or more (5.9.0;
    a new fewest by a few voxels kept it going), at most four times
    max_rounds - all counted in rounds, not seconds. gain_stop: the gain that
    counts as progress; a caller that repairs again with an overlap of a voxel
    allowed (progressive overlap) gives 0.10 and the pushing stops from round
    40 on (irregular grains at 60 vol%: 513 rounds, 12 min, from 39,100 to
    8,800 shared voxels; with 1 voxel of overlap the rest went in 11 rounds).
    If voxels are still shared after that, the particles involved shrink
    in steps of 2 % - shape and orientation kept - until none is: particles
    never overlap and are never trimmed (v5.0 and earlier left the shared
    voxel to the first particle, cutting a corner off the other).

    apart=True goes on once the overlaps are gone: particles with a voxel next
    to another particle's voxel (26 directions) are pushed apart in smaller
    steps while the count keeps falling (it stops after 10 rounds without a new
    best: in a dense packing the pushes only trade contacts for overlaps), at
    most `apart_rounds` rounds (counted, not timed, so that the structure does
    not depend on the speed of the PC), and the overlap-free state with the
    fewest touching pairs is kept.
    inset > 0 (progressive overlap): the shapes are pushed apart as drawn
    `inset` smaller, so that the full shapes may overlap by up to twice it;
    the owner map then holds the smaller shapes (the caller draws the full ones).
    Returns (owner filled, remaining shared voxels, rounds, touching pairs or
    -1, shrink {"n": particles shrunk, "min": smallest size factor, "mean":
    mean factor of those shrunk})."""
    n = len(codes)
    L = owner.shape[0] * h
    Lz = owner.shape[2] * h
    ext = max(2.0 * SH.circumradius(int(c), P) for c, P in zip(codes, Ps))
    buf = np.empty(int(math.ceil(ext / h) + 4) ** 3, np.int64)
    rg = np.array([SH.circumradius(int(c), P) for c, P in zip(codes, Ps)])
    rot = np.full(n, -1, np.int64) if rotmode is None else np.asarray(rotmode, np.int64)
    no_shrink = {"n": 0, "min": 1.0, "mean": 1.0, "below_90": 0}
    conf = 0
    best = None                      # (touching pairs, C, Rs) of the best overlap-free state
    fewest = None                    # (shared voxels, C, Rs) while none is overlap-free
    since_clean = stale = 0
    touch = -1
    rnd = 0
    last_gain = 0
    sig = None                       # the fewest shared voxels at the last gain of 1 % or more

    # which of two particles gives way when pushing cannot clear a voxel:
    # the clearly smaller one (box volume of its shape, as generated)
    size = np.array([float(np.prod(SH.local_half_extents(int(c), P, planes, nfaces))) for c, P in zip(codes, Ps)])
    lost = [np.zeros(n, np.int64)]
    fac = np.ones(n)                 # size factor of every particle (shrinking below)

    def track():
        owner[:] = 0
        cs = np.zeros((n, 3))
        cc = np.zeros(n, np.int64)
        fs = np.zeros((n, 3))
        ts = np.zeros((n, 3))
        lo = np.zeros(n, np.int64)
        c_ = raster_track_par(owner, phase_of, overlap_of, float(h), codes, C, Rs, Ps, planes, nfaces,
                              ph_arr, pid0, cs, cc, fs, ts, size, fac, SHRINK_FLOOR, lo, buf, zwall, inset)
        lost[0] = lo
        return c_, cs, cc, fs, ts

    def push_step(conf, csum, ccnt, fsum, tsum, step_max):
        """One round: push the particles with shared (or touching) voxels apart
        and turn them by the torque of the push."""
        hit = ccnt > 0
        idx = np.flatnonzero(hit)
        away = -csum[hit] / ccnt[hit][:, None]
        if conf > 0:
            # shared voxels push along the lines between the centres
            fh = fsum[hit]
            strong = np.linalg.norm(fh, axis=1) > 0.2 * ccnt[hit]
            away[strong] = fh[strong]
        norm = np.linalg.norm(away, axis=1, keepdims=True)
        norm[norm < 1e-12] = 1.0
        stepl = np.minimum(step_max, 0.15 * np.sqrt(ccnt[hit])) * h
        moved = C[hit] + stepl[:, None] * away / norm
        moved[:, :2] = np.mod(moved[:, :2], L)
        if not zwall:
            moved[:, 2] = np.mod(moved[:, 2], Lz)
        C[hit] = moved
        if conf > 0:
            T = tsum[hit].copy()
            rm = rot[idx]
            zax = Rs[idx, 2, :]
            keep_ax = (rm == 1) | (rm == 2)
            if keep_ax.any():
                ka = np.flatnonzero(keep_ax)
                sp = np.sum(T[ka] * zax[ka], axis=1, keepdims=True)
                tz = T[ka, 2].copy()
                T[ka] = sp * zax[ka]
                m2 = rm[ka] == 2
                T[ka[m2], 2] += tz[m2]
            tn = np.linalg.norm(T, axis=1)
            lever = tn / (ccnt[hit] * np.maximum(rg[idx], 1e-30))
            ang = np.minimum(0.06, stepl / np.maximum(rg[idx], 1e-30) * np.minimum(1.0, 2.0 * lever))
            turn = (rm >= 0) & (tn > 1e-12) & (ang > 1e-5)
            if turn.any():
                _rotate_rows(Rs, idx[turn], T[turn], ang[turn])

    for rnd in range(4 * max_rounds + (apart_rounds if apart else 0)):
        conf, csum, ccnt, fsum, tsum = track()
        step_max = 0.5
        if conf == 0:
            if not apart:
                return owner, 0, rnd, -1, no_shrink
            touch = int(_touch_track(owner, phase_of, overlap_of, net_of, pid0, n, float(h), C, csum, ccnt,
                                     _FWD26, not zwall))
            if best is None or touch < best[0]:
                best = (touch, C.copy(), Rs.copy())
                stale = 0
            else:
                stale += 1
            if touch == 0 or since_clean >= apart_rounds or stale >= 10:
                break
            step_max = 0.25
        else:
            if best is None and (fewest is None or conf < fewest[0]):
                fewest = (conf, C.copy(), Rs.copy())
                if sig is None or conf < (1.0 - gain_stop) * sig:
                    # progress is a gain of 1 % or more: a new fewest by a few voxels is noise (irregular grains
                    # at 61 vol% sat at 96,600-100,300 shared voxels from round 50 to 171)
                    sig = conf
                    last_gain = rnd
            if best is not None:
                stale += 1
                if stale >= 10 or since_clean >= apart_rounds:
                    break
            elif rnd >= (40 if gain_stop >= 0.05 else max_rounds // 2) and (rnd - last_gain >= 40
                                                                           or rnd >= 4 * max_rounds - 1):
                break
        if best is not None:
            since_clean += 1
        push_step(conf, csum, ccnt, fsum, tsum, step_max)
        if log is not None and rnd % 10 == 9:
            log(f"    overlap repair round {rnd+1}: {conf:,} shared voxels"
                + (f", {touch:,} touching voxel pairs" if touch >= 0 else ""))
    if best is not None:
        if best[0] != touch or conf != 0:
            C[:] = best[1]
            Rs[:] = best[2]
            conf = track()[0]
        return owner, conf, rnd + 1, best[0], no_shrink
    if fewest is not None and fewest[0] < conf:
        C[:] = fewest[1]
        Rs[:] = fewest[2]
        conf = track()[0]
    if not (conf and shrink):
        return owner, conf, rnd + 1, touch, no_shrink
    # the last shared voxels: shrink the particles involved, 2 % a step, with
    # a few pushes after each step so that the smaller particles settle. Of
    # two particles only one shrinks, the clearly smaller one (or the later
    # one of two alike): shrinking both took a platelet stack 2 % for every
    # sphere caught on it, and the BN of the MUF example lost a tenth of its
    # volume (12.4 instead of 13.75 vol%) while the alumina lost 1.6 %. A
    # particle at SHRINK_FLOOR of its size gives way no further: the other
    # one then shrinks (alone, the smaller particles went down to 82 %)
    for _ in range(60):
        conf, csum, ccnt, fsum, tsum = track()
        if conf == 0:
            break
        for m in np.flatnonzero(lost[0] > 0):
            Ps[m, _linear_slots(int(codes[m]))] *= 0.98
            fac[m] *= 0.98
        for _k in range(4):
            conf, csum, ccnt, fsum, tsum = track()
            if conf == 0:
                break
            push_step(conf, csum, ccnt, fsum, tsum, 0.5)
    # ... and grow them back, 1 % a step, every particle as far as it goes
    # without a shared voxel. Shrinking every particle of a shared voxel until
    # none was left lost what the packing had won: 4-plate BN stacks with
    # alumina at 55 vol% came out at 47.7 vol%, three particles in four shrunk
    # Two particles that grow into each other both stay as they were, so the
    # larger particles take their turn first and each size class grows in two
    # random halves: a stack and the spheres beside it, or two spheres, do
    # not block each other for good
    if conf == 0 and (fac < 1.0).any():
        rng_g = np.random.default_rng(5)
        for _ in range(80):
            cand = np.flatnonzero(fac < 1.0)
            if not len(cand):
                break
            sz = size[cand]
            big = sz >= math.sqrt(sz.min() * sz.max()) if sz.max() > 1.5 * sz.min() else np.ones(len(cand), bool)
            grew = False
            for cls in (cand[big], cand[~big]):
                half = rng_g.random(len(cls)) < 0.5
                for grp in (cls[half], cls[~half]):
                    if not len(grp):
                        continue
                    g = np.minimum(1.0 / fac[grp], 1.01)
                    for m, gm in zip(grp, g):
                        Ps[m, _linear_slots(int(codes[m]))] *= gm
                    conf, csum, ccnt, fsum, tsum = track()
                    bad = ccnt[grp] > 0
                    for m, gm in zip(grp[bad], g[bad]):
                        Ps[m, _linear_slots(int(codes[m]))] /= gm
                    fac[grp[~bad]] *= g[~bad]
                    grew = grew or bool((~bad).any())
            if not grew:
                break
        conf = track()[0]
        if log is not None:
            shr_ = fac < 1.0 - 1e-9
            per = []
            for q in np.unique(ph_arr):
                sel = ph_arr == q
                if shr_[sel].any():
                    nm = names[int(q)] if names is not None and int(q) < len(names) else f"phase {int(q)}"
                    per.append(f"{nm}: {int(shr_[sel].sum())} of {int(sel.sum())}, volume "
                               f"{100 * float(np.sum(fac[sel] ** 3 * size[sel]) / np.sum(size[sel])):.1f} %")
            log(f"  particles shrunk to clear the last shared voxels grown back where they fit: {int(shr_.sum())} of "
                f"{n} stay smaller ({'; '.join(per)})")
    shr = fac < 1.0 - 1e-9
    return owner, conf, rnd + 1, touch, {"n": int(shr.sum()), "min": float(fac.min()),
                                         "mean": float(fac[shr].mean()) if shr.any() else 1.0,
                                         "below_90": int(np.sum(fac < 0.9 - 1e-9))}


@njit(cache=True)
def _cleanup(owner, phase_of, overlap_of, net_of, fwd):
    """v3 behaviour, kept as an option: clear one voxel at every contact between
    two different particles (3 offsets = faces only, 13 = faces, edges, corners)."""
    n0, n1, n2 = owner.shape
    removed = 0
    for i in range(n0):
        for j in range(n1):
            for k in range(n2):
                o = owner[i, j, k]
                if o == 0:
                    continue
                po = phase_of[o]
                if net_of[po] == 1:
                    continue
                for ax in range(fwd.shape[0]):
                    ni = (i + fwd[ax, 0]) % n0
                    nj = (j + fwd[ax, 1]) % n1
                    nk = (k + fwd[ax, 2]) % n2
                    o2 = owner[ni, nj, nk]
                    if o2 == 0 or o2 == o:
                        continue
                    p2 = phase_of[o2]
                    if net_of[p2] == 1:
                        continue
                    if overlap_of[po] == 1 and p2 == po:
                        continue
                    removed += 1
                    if o2 > o:
                        owner[ni, nj, nk] = 0
                    else:
                        owner[i, j, k] = 0
                        break
    return removed


@njit(parallel=True, cache=True)
def _contact_rows(owner, phase_of, net_of, out, rows, zper=True):
    n0, n1, n2 = owner.shape
    for i0 in prange(n0):
        i = np.int64(i0)
        cnt = 0
        for j in range(n1):
            for k in range(n2):
                o = owner[i, j, k]
                bits = 0
                if o != 0 and net_of[phase_of[o]] == 0:
                    for ax in range(3):
                        ni, nj, nk = i, j, k
                        if ax == 0:
                            ni = i + 1 if i + 1 < n0 else 0
                        elif ax == 1:
                            nj = j + 1 if j + 1 < n1 else 0
                        else:
                            if not zper and k + 1 >= n2:
                                continue
                            nk = k + 1 if k + 1 < n2 else 0
                        o2 = owner[ni, nj, nk]
                        if o2 != 0 and o2 != o and net_of[phase_of[o2]] == 0:
                            bits |= 1 << ax
                            cnt += 1
                out[i, j, k] = bits
        rows[i] = cnt


def contact_faces(owner, phase_of, net_of, out, zper=True):
    """Bit per +axis face (1 x, 2 y, 4 z) that separates two different particles.

    These faces are where two fillers touch; the thermal solve can give them a
    contact resistance. Returns the number of such faces."""
    rows = np.zeros(owner.shape[0], np.int64)
    _contact_rows(owner, phase_of, net_of, out, rows, zper)
    return int(rows.sum())


@njit(parallel=True, cache=True)
def _touch_rows(owner, phase_of, net_of, fwd, rows, zper=True):
    n0, n1, n2 = owner.shape
    for i0 in prange(n0):
        i = np.int64(i0)
        cnt = 0
        for j in range(n1):
            for k in range(n2):
                o = owner[i, j, k]
                if o == 0 or net_of[phase_of[o]] == 1:
                    continue
                for nb in range(fwd.shape[0]):
                    kz = k + fwd[nb, 2]
                    if not zper and (kz < 0 or kz >= n2):
                        continue
                    o2 = owner[(i + fwd[nb, 0]) % n0, (j + fwd[nb, 1]) % n1, kz % n2]
                    if o2 != 0 and o2 != o and net_of[phase_of[o2]] == 0:
                        cnt += 1
        rows[i] = cnt


def touching_pairs(owner, phase_of, net_of, zper=True):
    """Voxel pairs of two different particles that are neighbours in any of
    the 26 directions (faces, edges and corners)."""
    rows = np.zeros(owner.shape[0], np.int64)
    _touch_rows(owner, phase_of, net_of, _FWD26, rows, zper)
    return int(rows.sum())


SEP_APART = 2.0          # default surface gap, in voxels, of contacts="apart" (gap_vox)
# Packing budgets are counted in steps, never in seconds, so that the same
# inputs and seed give the same structure for any box size and on any PC.
# 250 nm spheres at 55 vol% reached full size in 31,000 relaxation steps in a
# 5 µm box; the limit leaves room for denser and larger packings, which
# otherwise end on their stall criterion.
MAX_RELAX_STEPS = 150_000
# progressive overlap places the rest of a random placement that jammed at
# most this share (relative) short of a phase's loading; a placement further
# off is packed again by clump relaxation
RSA_OVERLAP_SHORT = 0.05
# A loading of non-spherical particles at or above this (their non-overlapping phases together) goes straight to the
# dense packing (5.16.0): the random placement jams well below it - irregular grains of a log-normal size at 46 vol%
# when asked for 60 - and its particles were then all packed again from the start, so its rounds (197 of 243 s on
# 250^3) changed nothing in the structure. The dense packing draws the same particles to the same content.
DENSE_FIRST_PHI = 0.45
# flat or long particles (platelets, fibres): a random placement that the
# overlap steps brought this close (relative) to the loading is kept. Their
# clump relaxation reaches less, and slowly: random h-BN discs of aspect 10 at
# 17.4 vol% (Accurate, 332 discs of 245 spheres) were placed to 17.04 vol% and
# then relaxed to size scale 0.880 (11.8 vol%), still there after 6,600 steps
RSA_KEEP_SHORT = 0.03
# a particle is flat or long when its circumscribed sphere holds this many times its volume
# (a cube 2.7, a disc of aspect 0.25 4, of aspect 0.1 10)
SPARSE_SHAPE = 4.0
# with progressive overlap the packings stop creeping near the target (clump_pack);
# below g_min they stop once the size has not grown by `stall` (relative) over the same window.
CREEP = {"g_min": 0.97, "gain": 0.003, "min_steps": 2000, "frac": 0.25, "stall": 0.001}
# the clump relaxation of other shapes (5.9.0): above g_min a gain below 0.8 % over max(1000 steps, 15 % of the
# steps) ends the creep: irregular grains with fibres on 400³ took 41 min from 0.976 to 0.998 of their size, which
# one voxel of overlap (1.7 % of a 3 µm grain at 0.05 µm) closes in seconds. Spheres keep CREEP (with this one a
# 5:1 blend grown at once conducted 4 % less than with a full creep)
CREEP_CLUMP = {"g_min": 0.97, "gain": 0.008, "min_steps": 1000, "frac": 0.15, "stall": 0.001}
CREEP_MARGIN = 0.003


def creep_for(base, steps):
    """The creep stop of a packing under the overlap setting `steps`: none with overlap off (it creeps on to full
    size or until it jams); `base` with voxel steps (they close the rest); with the overlap Auto (grow_pct, no voxel
    steps) a creep is stopped only once growing in place can finish it (size >= 1 / (1 + GROW_PCT)) - below, the
    packing creeps on until it jams. Equal spheres at 63-64 vol% had stopped at 0.970-0.979 of their size with the
    voxel-step creep stop (g_min 0.97), just short of the 0.980 the growth reaches, and missed their loading."""
    if not steps:
        return None
    if int(steps.get("max_vox", 3) or 0) > 0:
        return base
    if not float(steps.get("grow_pct") or 0.0):
        return None                     # nothing finishes a creep: it creeps on, as with overlap off
    # CREEP_MARGIN above the limit: the size a relaxation reports carries its tolerance of overlap, and the
    # overlap-free size the compression finds can lie that much lower (equal spheres at 64 vol%: stopped at 0.9819,
    # overlap-free 0.98009 against the limit 0.98039)
    return dict(base, g_min=max(float(base["g_min"]),
                                1.0 / (1.0 + float(steps["grow_pct"]) / 100.0) + CREEP_MARGIN))
# spheres of very different sizes are packed largest first (pack_by_size): a new class of sizes starts below
# the largest of the class before it by this factor (None: every sphere grown at once, as up to 5.6.4)
STAGED_RATIO = 2.5
# the Monte-Carlo equilibration of a sphere packing: about this many moves in all, between 200 and the most sweeps
MC_SWEEP_MOVES = 3.0e6
MC_SWEEPS_MAX = 3000
# a packing by size gets this many times the moves: the small spheres are drawn beside the large ones only
# from 0.8 of their size, and with the usual moves fewer of them reached a large one than in the equilibrium of
# hard spheres (alumina 2.4-2.8 + 0.3-0.36 µm, 43-54 vol%: 17-19 % fewer, k_z 1.3-2.5 % low; ten times: 4-9 %
# fewer; three times: k_z within 1 % of ten). With the two cell grids of _mc_sweeps ten times cost 15-30 s there.
STAGED_SWEEPS = 10.0
# the Monte-Carlo moves keep spheres smaller than the largest by more than this factor in a cell grid of their own
MC_GRID_SPLIT = 2.5
# other shapes of very different sizes, packed by the clump relaxation, are packed largest first too only when
# this is set (off: grown at once, as up to 5.6.5). Packed by size, the smaller clumps stayed where they were
# drawn, outside the larger ones: irregular polyhedra 6 + 1.5 µm at 35 + 20 vol% had 26-34 voxel faces of small
# particles per large one, against 100 in a random placement and 124 grown at once; the Monte-Carlo moves of
# clump_equilibrate bring them to about 80, but at 0.17 ms a move (111 s for 639 particles) the packing by size is
# then no faster than growing all at once. Kept for further work.
CLUMP_STAGED = False
# with CLUMP_STAGED: the clumps' Monte-Carlo equilibration, about this many moves in all, between
# CLUMP_MC_SWEEPS_MIN and MC_SWEEPS_MAX sweeps
CLUMP_STAGED_MC = True
CLUMP_MC_MOVES = 3.0e7
CLUMP_MC_SWEEPS_MIN = 200
# a phase whose particles may overlap, packed by the clump relaxation beside others: packed again at most this
# many times with the volume drawn corrected until its voxels are 98.5-100.5 % of the loading, each time aimed at
# CLUMP_OVERLAP_AIM of it (the random placement tops up the rest)
CLUMP_OVERLAP_PASSES = 4
# the share of every sub-sphere push in the clump relaxation directed away from the other particle's centre (see
# _relax_step): 0 up to 5.8.0
CENTRE_PUSH = 0.25
# particles thinner than this many voxels lose voxels when drawn: after the clump relaxation (which draws a phase to
# its target volume) a phase of them that may not overlap is topped up at random to its voxel loading
THIN_VOX = 4.0
CLUMP_OVERLAP_AIM = 0.993
MAX_COMPRESS_ITER = 1_500
# a tighter budget for jamming_fraction, which only needs where the packing
# stops (set and reset around its call; None outside it)
_BUDGET = None
# random close packing of equal spheres (0.64) over the value this relaxation
# jams at with them (0.6117, 500 spheres, the stall rule of jamming_fraction):
# its scale. With it a lognormal size distribution of CV 0.5 gives 0.680.
JAM_CAL = 0.64 / 0.6117
# Equal spheres stall after about 30,000 steps (8 s). Rotating clumps (cubes)
# keep gaining 0.1 % every few rounds far longer; the step limit bounds the
# time, and a value that reached it is reported as a lower estimate.
JAM_MAX_STEPS = 60_000
# Excluded-volume fraction a packing reaches quickly (spheres: random close
# packing is ~0.64, reached in seconds up to ~0.60; boxes and polyhedra jam
# earlier). The separation gap is cut to fit under it, so the packing never
# spends its time budget on a gap that cannot fit.
_FAST_PACK = {"sphere": 0.60, "other": 0.50}


def apart_gap(vol, gap_user, h, box_vol, kind, sep=SEP_APART):
    """Surface gap for contacts="apart": `sep` voxels, reduced (not below
    the user's gap) so that the particles grown by half of it fill no more
    than the fast-packing fraction. vol: particle volumes; gap_user: per
    particle; returns an array."""
    vol = np.asarray(vol, float)
    d_eq = (6.0 * vol / math.pi) ** (1.0 / 3.0)
    tot = float(np.sum(vol))
    lim = _FAST_PACK["sphere" if kind == "sphere" else "other"]

    def frac(g):
        return float(np.sum(math.pi / 6.0 * (d_eq + g) ** 3))

    target_vol = lim * box_vol
    g_hi = float(sep) * h
    if frac(g_hi) <= target_vol:
        g = g_hi
    elif frac(0.0) >= target_vol or tot <= 0:
        g = 0.0
    else:
        lo, hi = 0.0, g_hi
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if frac(mid) <= target_vol else (lo, mid)
        g = lo
    return np.maximum(np.asarray(gap_user, float), g)



# =========================================================================
# sphere packing (force-biased + Monte-Carlo)
# =========================================================================
@njit(cache=True, fastmath=True)
def _cell_of(x, y, z, cs, nc):
    cx = int(x / cs) % nc
    cy = int(y / cs) % nc
    cz = int(z / cs) % nc
    return (cx * nc + cy) * nc + cz


@njit(cache=True, fastmath=True)
def _cell3(x, y, z, cs, nc, csz, ncz):
    cx = int(x / cs) % nc
    cy = int(y / cs) % nc
    cz = int(z / csz) % ncz
    return (cx * nc + cy) * ncz + cz


@njit(cache=True, fastmath=True)
def _mc_sweeps(pos, rad, L, n_sweeps, disp0, seed, Lz=0.0, Wt=0.0, rho=None, rho_max=0.0, p_jump=0.0):
    """Athermal hard-sphere Metropolis in a periodic box L x L x Lz (Lz = L
    when 0). Wt > 0: a film, whose spheres must stay within 0 <= z <= Wt.
    rho, rho_max > 0: an uneven dispersion - a move is accepted with
    probability min(1, rho(new) / rho(old)), so that the spheres settle into
    the density profile as far as they fit. p_jump: the share of moves that
    try a position anywhere in the box (a symmetric proposal, so the same
    acceptance keeps detailed balance): local moves alone spread a particle
    only about ten diameters in a few thousand sweeps, too little to build a
    profile across the box. The returned acceptance is that of local moves.

    Spheres of very different sizes are kept in two cell grids, the small ones
    (below the largest by more than MC_GRID_SPLIT) in cells of their own size:
    with one grid of the largest size a small sphere's move tested every small
    sphere within a large one's reach (alumina 2.6 + 0.35 µm: some 3,800 of
    them). Whether a move overlaps does not depend on the grid, so the moves
    and the packing are the same as with one grid."""
    np.random.seed(seed)
    if Lz <= 0.0:
        Lz = L
    zr = Wt if Wt > 0.0 else Lz
    n = pos.shape[0]
    rmax = rad.max()
    r_s = 0.0
    for i in range(n):
        if rad[i] * MC_GRID_SPLIT < rmax and rad[i] > r_s:
            r_s = rad[i]
    ng = 2 if r_s > 0.0 else 1
    if ng == 1:
        r_s = rmax
    grp = np.zeros(n, np.int64)
    for i in range(n):
        if rad[i] > r_s:
            grp[i] = 1
    rg = np.array([r_s, rmax])
    ncg = np.zeros(2, np.int64)
    nczg = np.zeros(2, np.int64)
    csg = np.zeros(2)
    cszg = np.zeros(2)
    off = np.zeros(3, np.int64)
    for g in range(ng):
        c0 = 2.0 * rg[g]
        if g == 0 and ng == 2:
            # small spheres few among many cells: no more cells than about 8 a sphere
            c0 = max(c0, (L * L * Lz / (8.0 * n)) ** (1.0 / 3.0))
        ncg[g] = max(int(L / c0), 3)
        csg[g] = L / ncg[g]
        nczg[g] = max(int(Lz / c0), 3)
        cszg[g] = Lz / nczg[g]
        off[g + 1] = off[g] + ncg[g] * ncg[g] * nczg[g]
    head = -np.ones(off[ng], np.int64)
    nxt = -np.ones(n, np.int64)
    for i in range(n):
        g = grp[i]
        c = off[g] + _cell3(pos[i, 0], pos[i, 1], pos[i, 2], csg[g], ncg[g], cszg[g], nczg[g])
        nxt[i] = head[c]
        head[c] = i
    disp = disp0
    acc_total = 0
    loc_total = 0
    half = 0.5 * L
    halfz = 0.5 * Lz
    for s in range(n_sweeps):
        acc = 0
        n_loc = 0
        for _ in range(n):
            i = np.random.randint(0, n)
            jump = p_jump > 0.0 and np.random.random() < p_jump
            if jump:
                x = np.random.random() * L
                y = np.random.random() * L
                if Wt > 0.0:
                    z = rad[i] + np.random.random() * max(Wt - 2.0 * rad[i], 0.0)
                else:
                    z = np.random.random() * Lz
            else:
                n_loc += 1
                x = (pos[i, 0] + (np.random.random() - 0.5) * 2.0 * disp) % L
                y = (pos[i, 1] + (np.random.random() - 0.5) * 2.0 * disp) % L
                z = pos[i, 2] + (np.random.random() - 0.5) * 2.0 * disp
            if Wt > 0.0:
                if z - rad[i] < 0.0 or z + rad[i] > Wt:
                    continue
            else:
                z = z % Lz
            hit = False
            for g in range(ng):
                if hit:
                    break
                nc = ncg[g]
                ncz = nczg[g]
                cs = csg[g]
                csz = cszg[g]
                cx = int(x / cs) % nc
                cy = int(y / cs) % nc
                cz = int(z / csz) % ncz
                # the cells within the largest contact distance with this grid's spheres; a reach that
                # spans the grid visits each cell once
                reach = int(math.ceil((rad[i] + rg[g]) / cs))
                reachz = int(math.ceil((rad[i] + rg[g]) / csz))
                lx, hx, bx = -reach, reach, cx
                ly, hy, by = -reach, reach, cy
                lz, hz, bz = -reachz, reachz, cz
                if 2 * reach + 1 >= nc:
                    lx, hx, bx = 0, nc - 1, 0
                    ly, hy, by = 0, nc - 1, 0
                if 2 * reachz + 1 >= ncz:
                    lz, hz, bz = 0, ncz - 1, 0
                for ox in range(lx, hx + 1):
                    if hit:
                        break
                    ax = (bx + ox) % nc
                    for oy in range(ly, hy + 1):
                        if hit:
                            break
                        ay = (by + oy) % nc
                        for oz in range(lz, hz + 1):
                            az = (bz + oz) % ncz
                            j = head[off[g] + (ax * nc + ay) * ncz + az]
                            while j != -1:
                                if j != i:
                                    dx = pos[j, 0] - x
                                    dy = pos[j, 1] - y
                                    dz = pos[j, 2] - z
                                    if dx > half:
                                        dx -= L
                                    elif dx < -half:
                                        dx += L
                                    if dy > half:
                                        dy -= L
                                    elif dy < -half:
                                        dy += L
                                    if dz > halfz:
                                        dz -= Lz
                                    elif dz < -halfz:
                                        dz += Lz
                                    sr = rad[i] + rad[j]
                                    if dx * dx + dy * dy + dz * dz < sr * sr:
                                        hit = True
                                        break
                                j = nxt[j]
                            if hit:
                                break
            if hit:
                continue
            if rho_max > 0.0:
                r_old = _rho_at(rho, pos[i, 0], pos[i, 1], pos[i, 2], L, zr)
                r_new = _rho_at(rho, x, y, z, L, zr)
                if r_new < r_old and np.random.random() * r_old > r_new:
                    continue
            g = grp[i]
            c_old = off[g] + _cell3(pos[i, 0], pos[i, 1], pos[i, 2], csg[g], ncg[g], cszg[g], nczg[g])
            c_new = off[g] + _cell3(x, y, z, csg[g], ncg[g], cszg[g], nczg[g])
            pos[i, 0] = x
            pos[i, 1] = y
            pos[i, 2] = z
            if c_new != c_old:
                j = head[c_old]
                if j == i:
                    head[c_old] = nxt[i]
                else:
                    while j != -1:
                        if nxt[j] == i:
                            nxt[j] = nxt[i]
                            break
                        j = nxt[j]
                nxt[i] = head[c_new]
                head[c_new] = i
            if not jump:
                acc += 1
        acc_total += acc
        loc_total += n_loc
        if s < n_sweeps // 2 and s % 20 == 19:
            rate = acc / max(n_loc, 1)
            if rate > 0.40:
                disp *= 1.08
            elif rate < 0.30:
                disp *= 0.93
            disp = min(disp, 0.25 * L)
            disp = max(disp, 1e-6 * L)
    return acc_total / max(1, loc_total)


# ---- the Monte-Carlo moves of a large packing on every core (5.15.0) -------------------------------------------
# A class of spheres of 2,000 and more is moved in blocks of the box: the blocks are coloured like a 3D chess board
# (2 colours along every axis that is split), and the blocks of one colour take their moves at the same time, one
# thread each. A block is at least 2 r + 3 cells wide (r the class's largest radius, a cell of its grid), so two
# spheres moving at once in blocks of one colour are never within reach of each other, nor of each other's cells;
# a move stays in its block (one that would leave it is refused, a symmetric proposal), and the blocks are shifted
# by a random offset every sweep, so no boundary stays put. The other classes stand still meanwhile. Every block
# draws its own random numbers from the seed, the sweep and its index, so the result does not depend on the number
# of threads. The moves are those of _mc_sweeps; their order differs, so a packing is another (equivalent) sample.
MC_PAR_MIN = 2000           # spheres of one class, at least, for the blocks (below: the serial moves, as before)
MC_PAR_BLOCKS = 4           # blocks of one colour, at least


@njit(cache=True)
def _mix64(z):
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return z ^ (z >> np.uint64(31))


@njit(cache=True)
def _urand(st):
    """A uniform number in [0, 1) from the xorshift64* state st[0]."""
    x = st[0]
    x ^= x >> np.uint64(12)
    x ^= x << np.uint64(25)
    x ^= x >> np.uint64(27)
    st[0] = x
    return float((x * np.uint64(0x2545F4914F6CDD1D)) >> np.uint64(11)) * (1.0 / 9007199254740992.0)


@njit(cache=True, fastmath=True)
def _mc_overlaps(i, x, y, z, pos, rad, L, Lz, ng, ncg, nczg, csg, cszg, off, rg, head, nxt):
    """Whether sphere i at (x, y, z) overlaps another (the cell search of _mc_sweeps)."""
    half = 0.5 * L
    halfz = 0.5 * Lz
    for g in range(ng):
        nc = ncg[g]
        ncz = nczg[g]
        cs = csg[g]
        csz = cszg[g]
        cx = int(x / cs) % nc
        cy = int(y / cs) % nc
        cz = int(z / csz) % ncz
        reach = int(math.ceil((rad[i] + rg[g]) / cs))
        reachz = int(math.ceil((rad[i] + rg[g]) / csz))
        lx, hx, bx = -reach, reach, cx
        ly, hy, by = -reach, reach, cy
        lz, hz, bz = -reachz, reachz, cz
        if 2 * reach + 1 >= nc:
            lx, hx, bx = 0, nc - 1, 0
            ly, hy, by = 0, nc - 1, 0
        if 2 * reachz + 1 >= ncz:
            lz, hz, bz = 0, ncz - 1, 0
        for ox in range(lx, hx + 1):
            ax = (bx + ox) % nc
            for oy in range(ly, hy + 1):
                ay = (by + oy) % nc
                for oz in range(lz, hz + 1):
                    az = (bz + oz) % ncz
                    j = head[off[g] + (ax * nc + ay) * ncz + az]
                    while j != -1:
                        if j != i:
                            dx = pos[j, 0] - x
                            dy = pos[j, 1] - y
                            dz = pos[j, 2] - z
                            if dx > half:
                                dx -= L
                            elif dx < -half:
                                dx += L
                            if dy > half:
                                dy -= L
                            elif dy < -half:
                                dy += L
                            if dz > halfz:
                                dz -= Lz
                            elif dz < -halfz:
                                dz += Lz
                            sr = rad[i] + rad[j]
                            if dx * dx + dy * dy + dz * dz < sr * sr:
                                return True
                        j = nxt[j]
    return False


@njit(cache=True, fastmath=True)
def _mc_relink(i, x, y, z, pos, grp, ncg, nczg, csg, cszg, off, head, nxt):
    """Sphere i moved to (x, y, z): its position and its place in its grid's cell lists."""
    g = grp[i]
    c_old = off[g] + _cell3(pos[i, 0], pos[i, 1], pos[i, 2], csg[g], ncg[g], cszg[g], nczg[g])
    c_new = off[g] + _cell3(x, y, z, csg[g], ncg[g], cszg[g], nczg[g])
    pos[i, 0] = x
    pos[i, 1] = y
    pos[i, 2] = z
    if c_new != c_old:
        j = head[c_old]
        if j == i:
            head[c_old] = nxt[i]
        else:
            while j != -1:
                if nxt[j] == i:
                    nxt[j] = nxt[i]
                    break
                j = nxt[j]
        nxt[i] = head[c_new]
        head[c_new] = i


@njit(cache=True, fastmath=True)
def _mc_block_of(x, y, z, sh, B, nb, L, Lz):
    bx = int(((x - sh[0]) % L) / B[0])
    by = int(((y - sh[1]) % L) / B[1])
    bz = int(((z - sh[2]) % Lz) / B[2])
    if bx >= nb[0]:
        bx = nb[0] - 1
    if by >= nb[1]:
        by = nb[1] - 1
    if bz >= nb[2]:
        bz = nb[2] - 1
    return (bx * nb[1] + by) * nb[2] + bz


@njit(cache=True, fastmath=True, parallel=True)
def _mc_colour(blocks, bstart, blist, pos, rad, grp, L, Lz, Wt, disp, sh, B, nb, seed64, ng, ncg, nczg, csg, cszg,
               off, rg, head, nxt, rho, rho_max, zr, acc_b, try_b):
    """One colour of blocks: in each block as many local moves as it holds spheres of the class, at once."""
    for t in prange(blocks.size):
        b = blocks[t]
        st = np.empty(1, np.uint64)
        st[0] = _mix64(seed64 ^ (np.uint64(b) * np.uint64(0x9E3779B97F4A7C15))) | np.uint64(1)
        m = bstart[b + 1] - bstart[b]
        acc = 0
        for _ in range(m):
            i = blist[bstart[b] + int(_urand(st) * m)]
            x = (pos[i, 0] + (_urand(st) - 0.5) * 2.0 * disp) % L
            y = (pos[i, 1] + (_urand(st) - 0.5) * 2.0 * disp) % L
            z = pos[i, 2] + (_urand(st) - 0.5) * 2.0 * disp
            u_rho = _urand(st)
            if Wt > 0.0:
                if z - rad[i] < 0.0 or z + rad[i] > Wt:
                    continue
            else:
                z = z % Lz
            if _mc_block_of(x, y, z, sh, B, nb, L, Lz) != b:
                continue
            if _mc_overlaps(i, x, y, z, pos, rad, L, Lz, ng, ncg, nczg, csg, cszg, off, rg, head, nxt):
                continue
            if rho_max > 0.0:
                r_old = _rho_at(rho, pos[i, 0], pos[i, 1], pos[i, 2], L, zr)
                r_new = _rho_at(rho, x, y, z, L, zr)
                if r_new < r_old and u_rho * r_old > r_new:
                    continue
            _mc_relink(i, x, y, z, pos, grp, ncg, nczg, csg, cszg, off, head, nxt)
            acc += 1
        acc_b[t] = acc
        try_b[t] = m


@njit(cache=True, fastmath=True)
def _mc_setup(pos, rad, L, Lz, n):
    """The two cell grids of _mc_sweeps: (grp, rg, ncg, nczg, csg, cszg, off, head, nxt, ng)."""
    rmax = rad.max()
    r_s = 0.0
    for i in range(n):
        if rad[i] * MC_GRID_SPLIT < rmax and rad[i] > r_s:
            r_s = rad[i]
    ng = 2 if r_s > 0.0 else 1
    if ng == 1:
        r_s = rmax
    grp = np.zeros(n, np.int64)
    for i in range(n):
        if rad[i] > r_s:
            grp[i] = 1
    rg = np.array([r_s, rmax])
    ncg = np.zeros(2, np.int64)
    nczg = np.zeros(2, np.int64)
    csg = np.zeros(2)
    cszg = np.zeros(2)
    off = np.zeros(3, np.int64)
    for g in range(ng):
        c0 = 2.0 * rg[g]
        if g == 0 and ng == 2:
            c0 = max(c0, (L * L * Lz / (8.0 * n)) ** (1.0 / 3.0))
        ncg[g] = max(int(L / c0), 3)
        csg[g] = L / ncg[g]
        nczg[g] = max(int(Lz / c0), 3)
        cszg[g] = Lz / nczg[g]
        off[g + 1] = off[g] + ncg[g] * ncg[g] * nczg[g]
    head = -np.ones(off[ng], np.int64)
    nxt = -np.ones(n, np.int64)
    for i in range(n):
        g = grp[i]
        c = off[g] + _cell3(pos[i, 0], pos[i, 1], pos[i, 2], csg[g], ncg[g], cszg[g], nczg[g])
        nxt[i] = head[c]
        head[c] = i
    return grp, rg, ncg, nczg, csg, cszg, off, head, nxt, ng


def _mc_blocks(L, Lz, Wt, rg, cs, csz):
    """Blocks of a class along x, y, z (even counts, or 1 where an axis is not split) and their sides."""
    nb = np.ones(3, np.int64)
    for a, (ext, c) in enumerate(((L, cs), (L, cs), (Lz, csz))):
        if a == 2 and Wt > 0.0:
            continue                                     # a film is not split through its thickness
        n = int(ext / (2.0 * rg + 3.0 * c) * (1.0 - 1e-9))
        n -= n % 2
        if n >= 4:
            nb[a] = n
    B = np.array([L / nb[0], L / nb[1], Lz / nb[2]])
    return nb, B


def mc_sweeps(pos, rad, L, n_sweeps, disp0, seed, Lz=0.0, Wt=0.0, rho=None, rho_max=0.0, p_jump=0.0):
    """The Monte-Carlo equilibration of a sphere packing (_mc_sweeps): a class of MC_PAR_MIN spheres or more in
    blocks on every core, the rest - and every packing with fewer spheres, so its result is unchanged - one move
    after the other. Returns the acceptance of the local moves."""
    pos = np.asarray(pos)
    rad = np.ascontiguousarray(rad, dtype=np.float64)
    n = pos.shape[0]
    Lz_ = float(Lz) if Lz > 0.0 else float(L)
    if rho_max <= 0.0 and p_jump <= 0.0:
        # a large packing on the GPU: the cells of a chess board, as HPMC moves them (gpu_pack.McEngine)
        from . import gpu_pack as GP
        eng = GP.mc_engine_for(n, float(L), Lz_, float(Wt))
        if eng is not None and eng.load(pos, rad):
            rate = eng.sweeps(n_sweeps, disp0, seed)
            pos[:] = eng.read()
            return rate
    if rho is None:
        rho = _RHO1
    grp, rg, ncg, nczg, csg, cszg, off, head, nxt, ng = _mc_setup(pos, rad, float(L), Lz_, n)
    par = []
    for g in range(ng):
        m = int((grp == g).sum())
        nb, B = _mc_blocks(float(L), Lz_, float(Wt), float(rg[g]), float(csg[g]), float(cszg[g]))
        ncol = 2 ** int((nb > 1).sum())
        if m >= MC_PAR_MIN and int(np.prod(nb)) // max(ncol, 1) >= MC_PAR_BLOCKS:
            nblk = int(np.prod(nb))
            bx, by, bz = np.unravel_index(np.arange(nblk), tuple(nb))
            colour = (bx % 2) * 4 + (by % 2) * 2 + (bz % 2)
            par.append((g, nb, B, np.nonzero(grp == g)[0], [np.nonzero(colour == c)[0].astype(np.int64) for c in range(8)]))
    if not par:
        return _mc_sweeps(pos, rad, float(L), n_sweeps, disp0, seed, Lz, Wt, rho, rho_max, p_jump)
    rng = np.random.default_rng(seed)
    zr = float(Wt) if Wt > 0.0 else Lz_
    par_g = {q[0] for q in par}
    serial_idx = np.nonzero(~np.isin(grp, list(par_g)))[0]
    disp = float(disp0)
    acc_total = loc_total = 0
    base = np.uint64(_mix64(np.uint64(seed & 0xFFFFFFFFFFFF)))
    for s in range(n_sweeps):
        acc = loc = 0
        for g, nb, B, members, of_colour in par:
            sh = np.where(nb > 1, rng.random(3) * B, 0.0)
            bid = _mc_block_ids(pos, members, sh, B, nb, float(L), Lz_)
            bstart, blist = _mc_block_lists(bid, members, int(np.prod(nb)))
            for c in range(8):
                blocks = of_colour[c]
                if blocks.size == 0:
                    continue
                acc_b = np.zeros(blocks.size, np.int64)
                try_b = np.zeros(blocks.size, np.int64)
                seed64 = np.uint64(_mix64(base ^ np.uint64((s * 16 + g * 8 + c) * 0x632BE59BD9B4E019 & 0xFFFFFFFFFFFFFFFF)))
                _mc_colour(blocks, bstart, blist, pos, rad, grp, float(L), Lz_, float(Wt), disp, sh, B, nb, seed64,
                           ng, ncg, nczg, csg, cszg, off, rg, head, nxt, rho, float(rho_max), zr, acc_b, try_b)
                acc += int(acc_b.sum())
                loc += int(try_b.sum())
        if serial_idx.size or p_jump > 0.0:
            a2, l2 = _mc_serial_moves(pos, rad, grp, serial_idx, float(L), Lz_, float(Wt), disp,
                                      int(rng.integers(1 << 62)), float(p_jump), n, ng, ncg, nczg, csg, cszg, off,
                                      rg, head, nxt, rho, float(rho_max), zr)
            acc += a2
            loc += l2
        acc_total += acc
        loc_total += loc
        if s < n_sweeps // 2 and s % 20 == 19:
            rate = acc / max(loc, 1)
            if rate > 0.40:
                disp *= 1.08
            elif rate < 0.30:
                disp *= 0.93
            disp = min(disp, 0.25 * L)
            disp = max(disp, 1e-6 * L)
    return acc_total / max(1, loc_total)


@njit(cache=True, parallel=True)
def _mc_block_ids(pos, members, sh, B, nb, L, Lz):
    out = np.empty(members.size, np.int64)
    for t in prange(members.size):
        i = members[t]
        out[t] = _mc_block_of(pos[i, 0], pos[i, 1], pos[i, 2], sh, B, nb, L, Lz)
    return out


@njit(cache=True)
def _mc_block_lists(bid, members, nblk):
    """Where the members of each block start, and the members by block, in their order within it."""
    start = np.zeros(nblk + 1, np.int64)
    for t in range(bid.size):
        start[bid[t] + 1] += 1
    for q in range(nblk):
        start[q + 1] += start[q]
    at = start[:-1].copy()
    out = np.empty(members.size, members.dtype)
    for t in range(bid.size):
        out[at[bid[t]]] = members[t]
        at[bid[t]] += 1
    return start, out


@njit(cache=True, fastmath=True)
def _mc_serial_moves(pos, rad, grp, idx, L, Lz, Wt, disp, seed, p_jump, n, ng, ncg, nczg, csg, cszg, off, rg, head,
                     nxt, rho, rho_max, zr):
    """The moves of the classes not in blocks (one after the other), then the jumps across the box (p_jump of
    every sphere's moves): (accepted local moves, local moves)."""
    st = np.empty(1, np.uint64)
    st[0] = _mix64(np.uint64(seed)) | np.uint64(1)
    acc = 0
    loc = 0
    n_jump = int(p_jump * n + _urand(st))
    for t in range(idx.size + n_jump):
        jump = t >= idx.size
        if jump:
            i = int(_urand(st) * n)
            x = _urand(st) * L
            y = _urand(st) * L
            if Wt > 0.0:
                z = rad[i] + _urand(st) * max(Wt - 2.0 * rad[i], 0.0)
            else:
                z = _urand(st) * Lz
        else:
            i = idx[int(_urand(st) * idx.size)]
            loc += 1
            x = (pos[i, 0] + (_urand(st) - 0.5) * 2.0 * disp) % L
            y = (pos[i, 1] + (_urand(st) - 0.5) * 2.0 * disp) % L
            z = pos[i, 2] + (_urand(st) - 0.5) * 2.0 * disp
        u_rho = _urand(st)
        if Wt > 0.0:
            if z - rad[i] < 0.0 or z + rad[i] > Wt:
                continue
        else:
            z = z % Lz
        if _mc_overlaps(i, x, y, z, pos, rad, L, Lz, ng, ncg, nczg, csg, cszg, off, rg, head, nxt):
            continue
        if rho_max > 0.0:
            r_old = _rho_at(rho, pos[i, 0], pos[i, 1], pos[i, 2], L, zr)
            r_new = _rho_at(rho, x, y, z, L, zr)
            if r_new < r_old and u_rho * r_old > r_new:
                continue
        _mc_relink(i, x, y, z, pos, grp, ncg, nczg, csg, cszg, off, head, nxt)
        if not jump:
            acc += 1
    return acc, loc


PAIR_CLASS_RATIO = 6.0      # spheres whose sizes differ more than this: pairs searched by size class (_sphere_pairs)
RELAX_GRID_SPLIT = 6.0      # sub-spheres below the largest by more than this: a cell grid of their own (_relax_step)


@njit(cache=True)
def _bin(p, ib, box, nc, start, order):
    """The particles ib sorted by the cell of a grid of nc cells they lie in, in their order within a cell."""
    c = np.empty(len(ib), np.int64)
    for t in range(len(ib)):
        q = np.int64(0)
        for a in range(3):
            q = q * nc[a] + min(int(p[ib[t], a] / box[a] * nc[a]), nc[a] - 1)
        c[t] = q
        start[q + 1] += 1
    for q in range(len(start) - 1):
        start[q + 1] += start[q]
    at = start[:-1].copy()
    for t in range(len(ib)):
        order[at[c[t]]] = ib[t]
        at[c[t]] += 1


@njit(cache=True, parallel=True)
def _near_pairs(p, pos, box, ia, same, R, nc, start, order, first, oi, oj, od):
    """The pairs of a particle of ia and one of the grid no further apart than R (nearest images; same: both of one set,
    each pair once, the lower number first): counted into first[t + 1] (oi empty), or written from first[t] on with the
    distance of their centres."""
    fill = oi.shape[0] > 0
    for t in prange(len(ia)):
        i = ia[t]
        lo, m = np.empty(3, np.int64), np.empty(3, np.int64)
        for a in range(3):
            reach = int(R / box[a] * nc[a]) + 1
            c = min(int(p[i, a] / box[a] * nc[a]), nc[a] - 1)
            m[a] = min(2 * reach + 1, nc[a])
            lo[a] = c - reach if m[a] < nc[a] else 0
        n = first[t] if fill else 0
        for x in range(m[0]):
            for y in range(m[1]):
                for z in range(m[2]):
                    q = (((lo[0] + x) % nc[0]) * nc[1] + (lo[1] + y) % nc[1]) * nc[2] + (lo[2] + z) % nc[2]
                    for s in range(start[q], start[q + 1]):
                        j = order[s]
                        if same and j <= i:
                            continue
                        r2 = 0.0
                        for a in range(3):
                            d = p[j, a] - p[i, a]
                            d -= box[a] * np.rint(d / box[a])
                            r2 += d * d
                        if r2 > R * R:
                            continue
                        if fill:
                            r2 = 0.0
                            for a in range(3):
                                d = pos[j, a] - pos[i, a]
                                d -= box[a] * np.rint(d / box[a])
                                r2 += d * d
                            oi[n], oj[n], od[n] = i, j, np.sqrt(r2)
                        n += 1
        if not fill:
            first[t + 1] = n


def _pairs_of(p, pos, box, ia, ib, R):
    """_near_pairs of the particles ia and ib (the same array: within one set) on a grid of cells about R wide."""
    nc = np.maximum(np.minimum((box / R).astype(np.int64), int(np.ceil((2.0 * len(ib)) ** (1.0 / 3.0))) + 1), 1)
    start = np.zeros(int(np.prod(nc)) + 1, np.int64)
    order = np.empty(len(ib), np.int64)
    _bin(p, ib, box, nc, start, order)
    first = np.zeros(len(ia) + 1, np.int64)
    none, nof = np.zeros(0, np.int64), np.zeros(0)
    _near_pairs(p, pos, box, ia, ia is ib, float(R), nc, start, order, first, none, none, nof)
    first = np.cumsum(first)
    m = int(first[-1])
    oi, oj, od = np.empty(m, np.int64), np.empty(m, np.int64), np.empty(m)
    if m:
        _near_pairs(p, pos, box, ia, ia is ib, float(R), nc, start, order, first, oi, oj, od)
    return oi, oj, od


def _sphere_pairs(pos, rad, box, factor=1.0, extra=0.0):
    """(i, j, centre distance) of every pair whose centres are closer than factor x (r_i + r_j) + extra - and
    possibly some pairs a little further (periodic in all three directions of `box`).

    The spheres are searched by size class (radii within a factor of two): each class against itself and against
    every other class to the sum of the two classes' largest radii. Up to 5.13.0 every pair within twice the
    largest radius was listed: 10,313 spheres of 2 µm among 27 of 20 µm (72 vol%) gave some 8 million pairs a
    pass, and the separation of the packing's last overlaps ran for more than 20 minutes."""
    box = np.asarray(box, float)
    n = len(rad)
    if n < 2:
        return np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0)
    pos = np.ascontiguousarray(pos, float)
    p = np.mod(pos, box)
    p[p >= box] = 0.0
    rad = np.asarray(rad, float)
    rmax = float(rad.max())
    if rmax <= PAIR_CLASS_RATIO * float(rad.min()):
        # sizes within PAIR_CLASS_RATIO: one search to the largest pair, as up to 5.13.0 (the same pairs; since 5.18.0 from
        # a grid of cells on every core and in its order - the search tree ran on one)
        every = np.arange(n)
        return _pairs_of(p, pos, box, every, every, factor * 2.0 * rmax + extra)
    k = np.minimum(np.floor(np.log2(rmax / np.maximum(rad, 1e-6 * rmax))), 20).astype(np.int64)
    cls = np.unique(k)
    idx = [np.flatnonzero(k == c) for c in cls]
    rm = [float(rad[ix].max()) for ix in idx]
    out = [_pairs_of(p, pos, box, idx[a], idx[b], factor * (rm[a] + rm[b]) + extra)
           for a in range(len(cls)) for b in range(a, len(cls))]
    return tuple(np.concatenate([o[c] for o in out]) for c in range(3))


def fabric(pos, rad, L, reach=0.05):
    """Orientation tensor <n n> of the pairs of near neighbours (surfaces
    closer than `reach` of the sum of their radii; periodic cube of edge L)
    and their number per sphere. A random packing gives 1/3 on the diagonal
    and 0 off it; shear flow tilts the close pairs towards the axis along
    which the flow compresses (x z off-diagonal below 0 for flow along x
    and its gradient along z)."""
    box = np.array([L, L, L], float)
    i, j, d = _sphere_pairs(pos, rad, box, factor=1.0 + reach)
    m = d < (rad[i] + rad[j]) * (1.0 + reach)
    if not m.any():
        return np.full((3, 3), np.nan), 0.0
    dv = pos[j[m]] - pos[i[m]]
    dv -= box * np.round(dv / box)
    nv = dv / np.linalg.norm(dv, axis=1)[:, None]
    return nv.T @ nv / len(nv), 2.0 * float(m.sum()) / len(pos)


def separate_spheres(pos, rad, L, Lz=None, Wt=0.0, max_iter=200, tol=1e-6):
    """Push the last overlaps of a sphere packing out.

    The relaxation stops at a relative overlap of 1e-3 of the smaller
    sphere, and a dense multimodal packing (8, 3 and 1.2 µm spheres at
    60 vol%) kept 23 pairs overlapping by up to 0.015 voxel. Each pass pushes
    every pair overlapping by more than `tol` (relative to the sum of radii)
    apart along its centre line to contact, inversely to the radii; a film
    keeps every sphere between its faces. In a jammed packing a push can
    press a sphere into a third one, so what is left is reported - the
    caller makes it exactly zero by the contact ratio (contact_ratio).
    Returns (positions, pairs left, largest relative overlap left)."""
    Lz = float(L if Lz is None else Lz)
    box = np.array([L, L, Lz])
    pos = pos.copy()
    left, worst = 0, 0.0
    for _ in range(max_iter):
        i, j, d = _sphere_pairs(pos, rad, box)
        need = rad[i] + rad[j]
        m = d < need * (1.0 - tol)
        left = int(m.sum())
        worst = float(np.max(1.0 - d[m] / need[m])) if left else 0.0
        if left == 0:
            break
        i, j, d, need = i[m], j[m], d[m], need[m]
        dv = pos[j] - pos[i]
        dv -= box * np.round(dv / box)
        bad = d < 1e-12 * need
        if bad.any():
            dv[bad] = np.random.default_rng(len(dv)).standard_normal((int(bad.sum()), 3))
            d[bad] = np.linalg.norm(dv[bad], axis=1)
        u = dv / d[:, None]
        gap = (need - d) * (1.0 + 1e-3)
        wi = rad[j] / need                       # the smaller sphere moves more
        disp = np.zeros_like(pos)
        np.add.at(disp, i, -(gap * wi)[:, None] * u)
        np.add.at(disp, j, (gap * (1.0 - wi))[:, None] * u)
        pos += disp
        pos[:, :2] = np.mod(pos[:, :2], L)
        if Wt > 0.0:
            pos[:, 2] = np.clip(pos[:, 2], rad, Wt - rad)
        else:
            pos[:, 2] = np.mod(pos[:, 2], Lz)
    return pos, left, worst


# =========================================================================
# jamming of spheres by energy minimisation (5.14.0)
# =========================================================================
# The growth with overlap relaxation stops a few per cent below random close packing: equal spheres at 0.620
# (0.64 measured, Scott & Kilgour 1969), a log-normal size of CV 0.5 cut at +-2 sigma at 0.650 (0.68). Its
# relaxation is a capped steepest descent that must clear every overlap within 300 steps at each size, and near
# jamming it does not. The jamming protocol of O'Hern et al. (Phys. Rev. E 68 (2003) 011306) finds the size at
# which a random arrangement of the spheres stops fitting: from random positions at full size the overlap energy is
# minimised (FIRE, Bitzek et al., Phys. Rev. Lett. 97 (2006) 170201); where it does not vanish the spheres are drawn
# smaller, by bisection, until it does. Measured: equal spheres 0.639 (256) and 0.646 (1,000); CV 0.5 0.680;
# CV 1.0 0.708 - the random close packings of the literature (Desmond & Weeks, Phys. Rev. E 90 (2014) 022204).
JAM_FIRE = True
FILM_FIT = 1.10               # particles at most this much thicker than a film are made more and thinner (generate)
JAM_FIRE_REL = 1e-4           # the bisection's last step, relative to the size
JAM_FIRE_STEPS = 50_000       # FIRE steps of one minimisation (a minimisation that does not end counts as jammed)
JAM_FIRE_SKIN = 0.3           # the neighbour list's skin, in mean radii
JAM_FIRE_UTOL = 1e-20         # cleared below this overlap energy per particle (mean radius^2): overlaps of 1e-10 of a
                              # radius, which the separation afterwards removes (1e-30 counted residues of 1e-12 that
                              # no longer moved as jammed)
JAM_FIRE_STEP = 0.005         # the size steps down from a jammed state before the bisection
JAM_FIRST = 0.97              # spheres at this share of their random close packing (Farr-Groot) and above: packed by
                              # the jamming protocol at once (the growth stops at about 0.97 of it). Below the jamming
                              # the protocol leaves every overlap it clears at exact contact (equal spheres at 60 vol%:
                              # 3.4 neighbours a sphere within 0.01 % of contact, none from the growth); the conductivity
                              # with resin films is the same (1.754 / 1.755 W/m.K, 3 x 2,238 spheres, FV) - a film is
                              # t0 thick at its thinnest either way. Packed 1 % larger and drawn at their size (tried in
                              # 5.16.0), the contacts became gaps and the conductivity fell 16 % (1.480)
JAM_FIRST_FILM = 0.90         # the same between walls (a film, a section, a region): the growth crept there to its step
                              # limit (60 vol% in a 5-diameter section: 150,000 steps, 7 min; the protocol 3 s)
# (5.14.0-5.15.0: also 20,000 spheres and more from 80 % of it - 150,000 at 60 vol% took the growth more than 20
# minutes, the protocol 70 s. 5.16.0: one route at every size, the growth - on a GPU where one answers; 143,239 spheres
# at 60 vol% took it 17 min on a 14-core CPU)


@njit(cache=True)
def _jam_cells(x, L, Lz, nc, ncz, head, nxt):
    for c in range(head.shape[0]):
        head[c] = -1
    cs = L / nc
    csz = Lz / ncz
    for i in range(x.shape[0]):
        cx = int((x[i, 0] % L) / cs) % nc
        cy = int((x[i, 1] % L) / cs) % nc
        cz = int((x[i, 2] % Lz) / csz) % ncz
        c = (cx * nc + cy) * ncz + cz
        nxt[i] = head[c]
        head[c] = i


@njit(parallel=True, cache=True)
def _jam_neighbours(x, r, L, Lz, nc, ncz, rmax, skin, head, nxt, cnt, only_count, start, lst):
    """Every j != i closer than r_i + r_j + skin (each row written by its own thread): counted into cnt, or
    written from start[i]."""
    n = x.shape[0]
    cs = L / nc
    csz = Lz / ncz
    for i in prange(n):
        k = 0
        cx = int((x[i, 0] % L) / cs) % nc
        cy = int((x[i, 1] % L) / cs) % nc
        cz = int((x[i, 2] % Lz) / csz) % ncz
        reach = r[i] + rmax + skin
        kx = int(math.ceil(reach / cs - 1e-9))
        kz = int(math.ceil(reach / csz - 1e-9))
        if 2 * kx + 1 >= nc:
            x0 = 0
            nx_ = nc
        else:
            x0 = cx - kx
            nx_ = 2 * kx + 1
        if 2 * kz + 1 >= ncz:
            z0 = 0
            nz_ = ncz
        else:
            z0 = cz - kz
            nz_ = 2 * kz + 1
        y0 = cy - kx if 2 * kx + 1 < nc else 0
        for jx in range(nx_):
            for jy in range(nx_):
                for jz in range(nz_):
                    j = head[(((x0 + jx) % nc) * nc + (y0 + jy) % nc) * ncz + (z0 + jz) % ncz]
                    while j != -1:
                        if j != i:
                            dx = x[i, 0] - x[j, 0]
                            dy = x[i, 1] - x[j, 1]
                            dz = x[i, 2] - x[j, 2]
                            dx -= L * math.floor(dx / L + 0.5)
                            dy -= L * math.floor(dy / L + 0.5)
                            dz -= Lz * math.floor(dz / Lz + 0.5)
                            s = r[i] + r[j] + skin
                            if dx * dx + dy * dy + dz * dz < s * s:
                                if not only_count:
                                    lst[start[i] + k] = j
                                k += 1
                        j = nxt[j]
        if only_count:
            cnt[i] = k


@njit(parallel=True, cache=True)
def _jam_forces(x, r, L, Lz, Wt, start, lst, F, Ui):
    """Forces of the overlap energy U = sum (r_i + r_j - d)^2 / 2 - the same stiffness for every pair, so large and
    small spheres relax at one rate - and of the film's faces (Wt > 0: walls at z = 0 and z = Wt)."""
    n = x.shape[0]
    for i in prange(n):
        fx = 0.0
        fy = 0.0
        fz = 0.0
        u = 0.0
        for q in range(start[i], start[i + 1]):
            j = lst[q]
            dx = x[i, 0] - x[j, 0]
            dy = x[i, 1] - x[j, 1]
            dz = x[i, 2] - x[j, 2]
            dx -= L * math.floor(dx / L + 0.5)
            dy -= L * math.floor(dy / L + 0.5)
            dz -= Lz * math.floor(dz / Lz + 0.5)
            s = r[i] + r[j]
            d2 = dx * dx + dy * dy + dz * dz
            if d2 < s * s:
                d = math.sqrt(d2)
                if d < 1e-9 * s:
                    dx = 1e-6 * s if i < j else -1e-6 * s
                    dy = 0.0
                    dz = 0.0
                    d = 1e-6 * s
                ov = s - d
                u += 0.25 * ov * ov
                f = ov / d
                fx += f * dx
                fy += f * dy
                fz += f * dz
        if Wt > 0.0:
            lo = r[i] - x[i, 2]
            if lo > 0.0:
                u += 0.5 * lo * lo
                fz += lo
            hi = x[i, 2] + r[i] - Wt
            if hi > 0.0:
                u += 0.5 * hi * hi
                fz -= hi
        F[i, 0] = fx
        F[i, 1] = fy
        F[i, 2] = fz
        Ui[i] = u


@njit(cache=True)
def _jam_fire(x, v, F, r, L, Lz, Wt, start, lst, Ui, x_ref, half_skin, st, max_steps, utol, ftol):
    """FIRE steps until the energy vanishes (0), the forces balance with overlap left (1: jammed), the step limit
    (2) or a sphere moved half the skin since the neighbour list was built (3). st = [dt, alpha, steps since the
    last uphill step] carries FIRE's state across list rebuilds. Returns (code, steps)."""
    n = x.shape[0]
    dt = st[0]
    a = st[1]
    since = st[2]
    for it in range(max_steps):
        P = 0.0
        vn = 0.0
        fn = 0.0
        for i in range(n):
            for k in range(3):
                P += F[i, k] * v[i, k]
                vn += v[i, k] * v[i, k]
                fn += F[i, k] * F[i, k]
        if P > 0.0:
            sc = math.sqrt(vn) / max(math.sqrt(fn), 1e-300)
            for i in range(n):
                for k in range(3):
                    v[i, k] = (1.0 - a) * v[i, k] + a * F[i, k] * sc
            if since > 5:
                dt = min(dt * 1.1, 0.25)
                a *= 0.99
            since += 1
        else:
            for i in range(n):
                for k in range(3):
                    v[i, k] = 0.0
            dt *= 0.5
            a = 0.1
            since = 0
        dmax2 = 0.0
        for i in range(n):
            for k in range(3):
                v[i, k] += F[i, k] * dt
                x[i, k] += v[i, k] * dt
            ex = x[i, 0] - x_ref[i, 0]
            ey = x[i, 1] - x_ref[i, 1]
            ez = x[i, 2] - x_ref[i, 2]
            e2 = ex * ex + ey * ey + ez * ez
            if e2 > dmax2:
                dmax2 = e2
        _jam_forces(x, r, L, Lz, Wt, start, lst, F, Ui)
        U = 0.0
        f2 = 0.0
        for i in range(n):
            U += Ui[i]
            fi = F[i, 0] ** 2 + F[i, 1] ** 2 + F[i, 2] ** 2
            if fi > f2:
                f2 = fi
        st[0] = dt
        st[1] = a
        st[2] = since
        if U / n < utol:
            return 0, it + 1
        # jammed: every sphere's forces balance with overlap left. The largest force, not the mean: among 150,000
        # spheres a few still pushing apart left the mean below the bound, and a packing that cleared was called jammed
        if math.sqrt(f2) < ftol:
            return 1, it + 1
        if math.sqrt(dmax2) > half_skin:
            return 3, it + 1
    return 2, max_steps


def _jam_minimise(x, r, L, Lz, Wt, max_steps=JAM_FIRE_STEPS, should_stop=None, progress=None):
    """Minimises the overlap energy of spheres of radii r in place. Returns (cleared, steps)."""
    n = len(r)
    rm = float(np.mean(r))
    rmax = float(np.max(r))
    skin = JAM_FIRE_SKIN * rm
    rc = max(rm, 0.25 * rmax)
    nc = max(int(L / (2.0 * rc)), 3)
    ncz = max(int(Lz / (2.0 * rc)), 3)
    while nc * nc * ncz > 60_000_000 and (nc > 3 or ncz > 3):
        nc, ncz = max(3, (nc * 7) // 8), max(3, (ncz * 7) // 8)
    head = np.empty(nc * nc * ncz, np.int64)
    nxt = np.empty(n, np.int64)
    cnt = np.zeros(n, np.int64)
    start = np.zeros(n + 1, np.int64)
    v = np.zeros_like(x)
    F = np.zeros_like(x)
    Ui = np.zeros(n)
    st = np.array([0.05, 0.1, 0.0])
    steps = 0
    while True:
        if should_stop is not None and should_stop():
            raise InterruptedError
        x[:, :2] %= L
        if Wt <= 0.0:
            x[:, 2] %= Lz
        _jam_cells(x, float(L), float(Lz), nc, ncz, head, nxt)
        _jam_neighbours(x, r, float(L), float(Lz), nc, ncz, rmax, skin, head, nxt, cnt, True, start, start)
        start[1:] = np.cumsum(cnt)
        lst = np.empty(int(start[-1]), np.int64)
        _jam_neighbours(x, r, float(L), float(Lz), nc, ncz, rmax, skin, head, nxt, cnt, False, start, lst)
        _jam_forces(x, r, float(L), float(Lz), float(Wt), start, lst, F, Ui)
        if float(Ui.sum()) / n < JAM_FIRE_UTOL * rm * rm:
            return True, steps
        if progress is not None:
            progress(steps, float(Ui.sum()) / n / (rm * rm))
        code, it = _jam_fire(x, v, F, r, float(L), float(Lz), float(Wt), start, lst, Ui, x.copy(), 0.5 * skin, st,
                             max_steps - steps, JAM_FIRE_UTOL * rm * rm, 1e-11 * rm)
        steps += it
        if code != 3 or steps >= max_steps:
            return code == 0, steps


def _jam_min(x, r, L, Lz, Wt, eng, should_stop=None, progress=None, log=None):
    """_jam_minimise, on the GPU when eng (gpu_pack.JamEngine, a one-element list) holds one: a failure there hands
    the rest to the CPU from where it stopped."""
    if eng and eng[0] is not None:
        try:
            return eng[0].minimise(x, r, JAM_FIRE_STEPS, JAM_FIRE_UTOL, JAM_FIRE_SKIN, should_stop=should_stop,
                                   progress=progress)
        except InterruptedError:
            raise
        except Exception as e:                                       # noqa: BLE001
            if log is not None:
                log(f"    (the GPU jamming failed: {type(e).__name__}: {str(e).splitlines()[0][:160] if str(e) else ''}"
                    f" - the CPU from here)")
            eng[0] = None
    return _jam_minimise(x, r, L, Lz, Wt, should_stop=should_stop, progress=progress)


def jam_spheres(d, L, Lz, Wt, rng, g_floor=0.0, log=None, should_stop=None):
    """Spheres of diameters d (exclusion diameters, gaps included) at random positions in the box L x L x Lz
    (Wt > 0: a film, walls at z = 0 and z = Wt), their overlap energy minimised; where it does not vanish at full
    size, the size scale where it does, by bisection to JAM_FIRE_REL. Returns (centres, scale) - or (None, scale)
    when no size above g_floor (what the growth reached) clears."""
    t0 = time.time()
    r = 0.5 * np.asarray(d, float)
    n = len(r)
    Lz = float(L if not Lz else Lz)
    x = rng.random((n, 3)) * np.array([L, L, Lz])
    if Wt > 0.0:
        x[:, 2] = np.minimum(r, 0.5 * Wt) + rng.random(n) * np.maximum(Wt - 2.0 * r, 0.0)
    x = np.ascontiguousarray(x)
    t_log = [time.time()]
    cur = {"g": 1.0}
    # the same minimisation on an NVIDIA GPU where one answers and passes its check (gpu_pack, 5.16.0)
    eng = [None]
    try:
        from . import gpu_pack as GP
        eng[0] = GP.jam_engine_for(n, float(L), float(Lz), float(Wt), r, log=log)
    except Exception:                                                # noqa: BLE001
        eng[0] = None

    def progress(st, e):
        if log is not None and time.time() - t_log[0] > 10.0:
            log(f"    jamming: size scale {cur['g']:.4f}, {st:,} steps, overlap energy {e:.3g}")
            t_log[0] = time.time()
    ok, steps = _jam_min(x, r, L, Lz, Wt, eng, should_stop=should_stop, progress=progress, log=log)
    rounds = 1
    if ok:
        out = (x, 1.0)
    else:
        hi, lo, x_hi, x_lo, g = 1.0, None, x, None, 1.0 - JAM_FIRE_STEP
        floor_tried = False
        while True:
            if g <= g_floor * (1.0 + JAM_FIRE_REL):
                # the steps passed what the growth reached: the size just above it once, then no gain
                if lo is not None or floor_tried or g_floor <= 0.0:
                    break
                g, floor_tried = g_floor * (1.0 + 2.0 * JAM_FIRE_REL), True
            # down from the jammed state until a size clears, then up from the clear state (a slight compression
            # of a clear arrangement clears whenever the size is below its jamming)
            xt = (x_lo if x_lo is not None else x_hi).copy()
            cur["g"] = g
            ok, it = _jam_min(xt, g * r, L, Lz, Wt, eng, should_stop=should_stop, progress=progress, log=log)
            steps += it
            rounds += 1
            if ok:
                lo, x_lo = g, xt
            else:
                hi, x_hi = g, xt
            if lo is None:
                if floor_tried:
                    break
                g *= 1.0 - JAM_FIRE_STEP
                continue
            if hi / lo - 1.0 < JAM_FIRE_REL:
                break
            g = 0.5 * (lo + hi)
        if lo is not None and hi >= 1.0 and lo >= 1.0 - 2.0 * JAM_FIRE_REL:
            lo = 1.0                    # within the bisection's last step of the full size: the full size
        out = (x_lo, lo if lo is not None else g_floor)
    if log is not None:
        log(f"  jamming by energy minimisation (O'Hern et al. 2003; FIRE): {n:,} spheres from random positions "
            + ("clear at their full size" if out[1] >= 1.0 else
               f"clear down to size scale {out[1]:.4f}" if out[0] is not None else
               f"do not clear above size scale {g_floor:.4f}")
            + f" ({rounds} minimisation(s), {steps:,} steps, {time.time() - t0:.1f} s"
            + (f"; on {'the NVIDIA GPU' if getattr(eng[0], 'arch', '') == 'cuda' else 'the CPU (Taichi kernels)'}"
               if eng[0] is not None else "") + ")")
    return out


def contact_ratio(pos, rad, L, Lz=None, slack=0.0):
    """Smallest centre distance (plus `slack`, an overlap allowed) over the
    sum of radii (inf with no pair in reach): the factor all spheres can grow
    by before two of them meet - or overlap by more than `slack`."""
    Lz = float(L if Lz is None else Lz)
    # the radius correction grows the spheres by up to 1.35 (generate): every pair that would meet by then
    i, j, d = _sphere_pairs(pos, rad, np.array([L, L, Lz]), factor=1.36, extra=slack)
    if d.size == 0:
        return math.inf
    return float(np.min((d + slack) / (rad[i] + rad[j])))


def _sparse(nom, poly_meta=None):
    """A flat or long particle: its circumscribed sphere holds SPARSE_SHAPE
    times its volume or more (see RSA_KEEP_SHORT)."""
    try:
        v = float(SH.volume(nom["code"], nom["P"], poly_meta))
        r = float(SH.circumradius(nom["code"], nom["P"]))
    except Exception:                                                # noqa: BLE001
        return False
    return v > 0 and 4.0 / 3.0 * math.pi * r ** 3 >= SPARSE_SHAPE * v


# The overlap Auto (5.12.0): a packing that stops short of its loading at a size scale s with 1/s - 1 <= GROW_PCT %
# is finished by drawing every particle at its full size where it is - touching neighbours then overlap by up to
# that share of their size, which the tetrahedral FEM meets as contacts (tet_overlap "separate"). Measured on 60 vol%
# of spheres grown in place from 57 and 58.5 % (1.7 and 0.85 %), 4 seeds each, alpha 150: the means -7.9 and -0.1 %
# against packings made without overlap (single structures -11..+5 %), where merged overlaps gave +55 and +75 % (the
# overlap review, 2026-11-26; separated with the exact pair depth and film widths). Beyond it the loading does not pack with these
# particles and is not forced: the content is reduced as without overlap, and a size distribution is advised.
GROW_PCT = 2.0


def grow_allowed(scale, steps):
    """Whether a packing stopped at size scale `scale` may be finished by growing in place (steps: overlap_steps)."""
    gp = float((steps or {}).get("grow_pct") or 0.0)
    return gp > 0.0 and 0.0 < scale < 1.0 and (1.0 / scale - 1.0) <= gp / 100.0 + 1e-12


def grow_in_place(scale, steps, log=None):
    """(new scale, record or None): the overlap Auto's finish of a packing that stopped at `scale` (see GROW_PCT)."""
    log = log or (lambda *a: None)
    gp = float((steps or {}).get("grow_pct") or 0.0)
    if gp <= 0.0 or scale >= 1.0 or scale <= 0.0:
        return scale, None
    depth = 1.0 / scale - 1.0
    if not grow_allowed(scale, steps):
        log(f"  the packing stopped at size scale {scale:.4f}: drawn at their full size the particles would overlap "
            f"by up to {100 * depth:.2f} % of their size, more than the {gp:g} % the overlap Auto allows - the loading "
            f"does not pack with these particles (a broader size distribution packs denser)")
        return scale, None
    log(f"  the packing stopped at size scale {scale:.4f}: every particle drawn at its full size where it is (grown in "
        f"place by {100 * depth:.2f} %; touching neighbours overlap by up to {100 * depth:.2f} % of their size, met as "
        f"contacts by the tetrahedral FEM)")
    return 1.0, {"scale": float(scale), "depth_pct": 100.0 * depth, "allowed_pct": gp}


def escalate_overlap(pack, scale, steps, log=None, should_stop=None):
    """Progressive overlap (Structure - Gap between particles): a packing
    that falls short of its target with no overlap is packed again with
    particles allowed to overlap by 1 voxel, then 2, ... up to
    steps["max_vox"], making steps["tries"] packings at each level - the first
    from the best state so far, the others from new random positions - until
    one reaches the target. pack(k, t) -> (state, size scale reached). Returns
    (state or None, scale, k): the first state that reached the target, else
    the one that came closest (k its level, None when no level beat the
    packing without overlap)."""
    log = log or (lambda *a: None)
    tries = max(1, int(steps.get("tries") or 2))
    kmax = max(1, int(steps.get("max_vox") or 3))
    best = (None, scale, 0)
    log(f"  the target packing was not reached without overlap (size scale {scale:.4f}): progressive overlap, "
        f"up to {kmax} voxel(s), {tries} tr{'y' if tries == 1 else 'ies'} per step")
    for k in range(1, kmax + 1):
        for t in range(tries):
            if should_stop is not None and should_stop():
                raise InterruptedError
            state, s = pack(k, t)
            log(f"  overlap up to {k} voxel{'s' if k > 1 else ''}, try {t + 1}/{tries}: size scale {s:.4f}")
            if s > best[1]:
                best = (state, s, k)
            if s >= 1.0:
                return state, 1.0, k
    return best



def mc_compress(pos, d_excl, L, scale, rng, max_iter=MAX_COMPRESS_ITER, log=None, should_stop=None, Lz=None,
                Wt=0.0, rho=None, rho_blur=True):
    """Monte-Carlo compression from an overlap-free packing.

    Alternate hard-sphere Metropolis sweeps (which spread the free volume
    evenly) with a uniform inflation to the first contact (the smallest
    centre distance over contact distance). Every state is overlap-free, and
    the loop is the classical route to random close packing, which the
    force-biased growth approaches but stalls short of.
    Returns (positions, scale). Lz, Wt: an L x L x Lz box with film walls.
    Ends at full size, after 40 rounds without progress or after max_iter
    rounds (of 20 sweeps each) - not on a clock, see clump_pack."""
    Lz = float(L if Lz is None else Lz)
    # an uneven dispersion: the weight for the loading of each round
    phi = float(np.sum(math.pi / 6.0 * np.asarray(d_excl, float) ** 3)) / (L * L * (Wt if Wt > 0 else Lz))
    rho_arr, rho_max = _rho_args(rho)
    if _BUDGET is not None:
        max_iter = min(max_iter, _BUDGET[1])
    t_log = time.time()
    stall = 0
    it = 0
    eng = None
    if rho is None and scale < 1.0:
        # a large packing on the GPU: the spheres stay on the device between the rounds (gpu_pack.McEngine)
        from . import gpu_pack as GP
        eng = GP.mc_engine_for(len(d_excl), float(L), Lz, float(Wt), log=log)
        if eng is not None and not eng.load(pos, 0.5 * scale * np.asarray(d_excl, float)):
            eng = None
    while scale < 1.0 and it < max_iter:
        it += 1
        if should_stop is not None and should_stop():
            raise InterruptedError
        r = 0.5 * scale * d_excl
        if eng is not None and not eng.set_radii(r):
            pos[:] = eng.read()
            eng = None
        if eng is not None:
            eng.sweeps(20, 0.02 * float(r.min()), int(rng.integers(1 << 30)))
            ratio = eng.ratio(scale)
        else:
            if rho is not None:
                rho_arr, rho_max = _rho_args(density_weight(rho, phi * scale ** 3, float(np.mean(r)) if rho_blur
                                                            else 0.0, (L, L, Wt if Wt > 0 else Lz), Wt > 0))
            mc_sweeps(pos, r, float(L), 20, 0.02 * float(r.min()), int(rng.integers(1 << 30)), Lz, float(Wt),
                       rho_arr, rho_max, 0.1 if rho is not None else 0.0)
            box = np.array([L, L, Lz])
            # every pair that would touch before full size limits the inflation:
            # search to the full-size contact distance. Searching only to the
            # current one found no pair whenever the sweeps had left a little room
            # everywhere, and the size then jumped to full in one step with the
            # spheres overlapping (equal spheres "reached" 82 vol%; v4 and earlier)
            ci, cj, cd = _sphere_pairs(pos, 0.5 * np.asarray(d_excl, float), box, factor=1.0 + 1e-9)
            if cd.size == 0:
                ratio = 1.0 / scale
            else:
                ratio = float(np.min(cd / (r[ci] + r[cj])))
            if Wt > 0.0:
                # a sphere may grow until it touches a face as well
                ratio = min(ratio, float(np.min(np.minimum(pos[:, 2], Wt - pos[:, 2]) / r)))
        new = min(1.0, scale * ratio * (1.0 - 1e-9))
        stall = stall + 1 if new - scale < 1e-5 * scale else 0
        scale = max(scale, new)
        if stall > 40:
            break
        if log is not None and time.time() - t_log > 5.0:
            log(f"    Monte-Carlo compression: size scale {scale:.4f}")
            t_log = time.time()
    if eng is not None:
        pos[:] = eng.read()
    return pos, float(scale)


# =========================================================================
# rigid clump relaxation (non-spherical dense packing)
# =========================================================================
@njit(cache=True, fastmath=True, parallel=True)
def _relax_step(C, Rm, s, tpl, toff, tcnt, tq, tr, gap, ph, same_ok, rotmode, L, g,
                wpos, wrad, wown, head, nxt, F, T, ncon, max_move, soff, wmax, rgv, rcap, Lz=0.0, Wt=0.0, split=0.0):
    """One steepest-descent step on the clump overlap energy.

    The box is periodic, L x L x Lz (Lz = L when 0). Wt > 0 is a film: walls
    at z = 0 and z = Wt push every sub-sphere back inside, and the centres do
    not wrap in z (Lz then exceeds Wt by more than a particle, so no
    particle meets another through the z period).

    Runs on all cores: each clump sums the pushes on its own sub-spheres
    (every overlapping pair is evaluated from both sides), so no two threads
    write the same clump and the sums do not depend on the thread count.
    On one core the cost grew with the particle count while the packing's
    time budget did not, and a 10 µm box of 250 nm spheres stopped short of
    the size a 5 µm box reached.
    soff (n + 1) and wmax (n) are work arrays. max_move, rgv, rcap: per
    particle the longest move, the radius of gyration (turns a torque into
    an angle) and the largest angle of one step.
    Returns the largest overlap relative to the smaller sub-sphere radius."""
    if Lz <= 0.0:
        Lz = L
    n = C.shape[0]
    soff[0] = 0
    for i in range(n):
        soff[i + 1] = soff[i] + tcnt[tpl[i]]
    m = soff[n]
    for i in prange(n):
        t = tpl[i]
        a = soff[i]
        for k in range(toff[t], toff[t] + tcnt[t]):
            qx = tq[k, 0] * g * s[i]
            qy = tq[k, 1] * g * s[i]
            qz = tq[k, 2] * g * s[i]
            wpos[a, 0] = C[i, 0] + Rm[i, 0, 0] * qx + Rm[i, 1, 0] * qy + Rm[i, 2, 0] * qz
            wpos[a, 1] = C[i, 1] + Rm[i, 0, 1] * qx + Rm[i, 1, 1] * qy + Rm[i, 2, 1] * qz
            wpos[a, 2] = C[i, 2] + Rm[i, 0, 2] * qx + Rm[i, 1, 2] * qy + Rm[i, 2, 2] * qz
            wrad[a] = tr[k] * g * s[i] + 0.5 * gap[i]
            wown[a] = i
            a += 1
    rmax = 0.0
    rsum = 0.0
    for a in range(m):
        rsum += wrad[a]
        if wrad[a] > rmax:
            rmax = wrad[a]
    # Two cell grids when the sub-spheres differ much in size (5.14.0; split > 0, the packing of spheres): those
    # below the largest by more than split in cells of their own size, searched to their own largest radius, the large ones in cells of
    # theirs. With one grid every sub-sphere searched as far as its radius plus the largest one: 10,313 spheres of
    # 2 um among 27 of 20 um tested some 2,000 candidates each a step. One grid (equal sizes, or a narrow spread):
    # cells of the mean sub-sphere diameter (at least a quarter of the largest radius) - with cells of the largest
    # diameter, a 5:1 bimodal mix put some 60 fines in every cell.
    r_s = 0.0
    n_s = 0
    s_sum = 0.0
    for a in range(m):
        if split > 0.0 and wrad[a] * split < rmax:
            n_s += 1
            s_sum += wrad[a]
            if wrad[a] > r_s:
                r_s = wrad[a]
    ng = 2 if (n_s > 0 and n_s < m) else 1
    if ng == 2:
        rc0 = max(s_sum / n_s, 0.25 * r_s)
        rc1 = max((rsum - s_sum) / (m - n_s), 0.25 * rmax)
    else:
        r_s = rmax
        rc0 = max(rsum / m, 0.25 * rmax)
        rc1 = rc0
    if rc0 <= 0.0:
        rc0 = 0.25 * L                      # no sub-sphere with a radius (see g_lo in clump_pack): a coarse grid
        rc1 = rc0
    nc = max(int(L / (2.0 * rc0)), 3)
    ncz = max(int(Lz / (2.0 * rc0)), 3)
    nc1 = max(int(L / (2.0 * rc1)), 3) if ng == 2 else 0
    ncz1 = max(int(Lz / (2.0 * rc1)), 3) if ng == 2 else 0
    while nc * nc * ncz + nc1 * nc1 * ncz1 > head.shape[0] and (nc > 3 or ncz > 3 or nc1 > 3 or ncz1 > 3):
        if nc * nc * ncz >= nc1 * nc1 * ncz1 and (nc > 3 or ncz > 3):
            nc = max(3, (nc * 7) // 8)
            ncz = max(3, (ncz * 7) // 8)
        else:
            nc1 = max(3, (nc1 * 7) // 8)
            ncz1 = max(3, (ncz1 * 7) // 8)
    cs = L / nc
    csz = Lz / ncz
    off1 = nc * nc * ncz
    cs1 = L / nc1 if ng == 2 else cs
    csz1 = Lz / ncz1 if ng == 2 else csz
    for c in range(off1 + nc1 * nc1 * ncz1):
        head[c] = -1
    for a in range(m):
        x = wpos[a, 0] % L
        y = wpos[a, 1] % L
        z = wpos[a, 2] % Lz
        if ng == 2 and wrad[a] * split >= rmax:
            c = off1 + (int(x / cs1) % nc1 * nc1 + int(y / cs1) % nc1) * ncz1 + int(z / csz1) % ncz1
        else:
            c = (int(x / cs) % nc * nc + int(y / cs) % nc) * ncz + int(z / csz) % ncz
        nxt[a] = head[c]
        head[c] = a
    for i in prange(n):
        f0 = 0.0
        f1 = 0.0
        f2 = 0.0
        t0 = 0.0
        t1 = 0.0
        t2 = 0.0
        cnt = 0
        worst_i = 0.0
        pi = ph[i]
        for a in range(soff[i], soff[i + 1]):
            x = wpos[a, 0] % L
            y = wpos[a, 1] % L
            z = wpos[a, 2] % Lz
            cx = int(x / cs) % nc
            cy = int(y / cs) % nc
            cz = int(z / csz) % ncz
            ra0 = wpos[a, 0] - C[i, 0]
            ra1 = wpos[a, 1] - C[i, 1]
            ra2 = wpos[a, 2] - C[i, 2]
            ra0 -= L * math.floor(ra0 / L + 0.5)
            ra1 -= L * math.floor(ra1 / L + 0.5)
            ra2 -= Lz * math.floor(ra2 / Lz + 0.5)
            if Wt > 0.0:
                # the film faces: overlap with a wall pushes the sub-sphere back
                lo = wrad[a] - wpos[a, 2]           # > 0: through the bottom face
                hi = wpos[a, 2] + wrad[a] - Wt      # > 0: through the top face
                for side in range(2):
                    dl = lo if side == 0 else -hi
                    if (side == 0 and lo > 0.0) or (side == 1 and hi > 0.0):
                        rel = abs(dl) / wrad[a]
                        if rel > worst_i:
                            worst_i = rel
                        f2 += dl
                        t0 += (wpos[a, 1] - C[i, 1]) * dl
                        t1 -= (wpos[a, 0] - C[i, 0]) * dl
                        cnt += 1
            for kg in range(ng):
                if kg == 0:
                    gnc, gncz, gcs, gcsz, goff, rfar = nc, ncz, cs, csz, 0, r_s
                else:
                    gnc, gncz, gcs, gcsz, goff, rfar = nc1, ncz1, cs1, csz1, off1, rmax
                cx = int(x / gcs) % gnc
                cy = int(y / gcs) % gnc
                cz = int(z / gcsz) % gncz
                # the cells within reach, each once even where the reach spans
                # the whole box
                reach = wrad[a] + rfar
                kx = int(math.ceil(reach / gcs - 1e-9))
                kz = int(math.ceil(reach / gcsz - 1e-9))
                if 2 * kx + 1 >= gnc:
                    x0 = 0
                    nx_ = gnc
                else:
                    x0 = cx - kx
                    nx_ = 2 * kx + 1
                if 2 * kz + 1 >= gncz:
                    z0 = 0
                    nz_ = gncz
                else:
                    z0 = cz - kz
                    nz_ = 2 * kz + 1
                y0 = cy - kx if 2 * kx + 1 < gnc else 0
                for jx in range(nx_):
                    for jy in range(nx_):
                        for jz in range(nz_):
                            b = head[goff + (((x0 + jx) % gnc) * gnc + (y0 + jy) % gnc) * gncz + (z0 + jz) % gncz]
                            while b != -1:
                                ib = wown[b]
                                if ib != i and not (same_ok[pi] == 1 and pi == ph[ib]):
                                    dx = wpos[b, 0] - wpos[a, 0]
                                    dy = wpos[b, 1] - wpos[a, 1]
                                    dz = wpos[b, 2] - wpos[a, 2]
                                    dx -= L * math.floor(dx / L + 0.5)
                                    dy -= L * math.floor(dy / L + 0.5)
                                    dz -= Lz * math.floor(dz / Lz + 0.5)
                                    d2 = dx * dx + dy * dy + dz * dz
                                    need = wrad[a] + wrad[b]
                                    if d2 < need * need:
                                        d = math.sqrt(d2)
                                        if d < 1e-12:
                                            # coincident centres: opposite pushes for the two
                                            dx = 1e-6 if a < b else -1e-6
                                            dy = 0.0
                                            dz = 0.0
                                            d = 1e-6
                                        dl = need - d
                                        rel = dl / min(wrad[a], wrad[b])
                                        if rel > worst_i:
                                            worst_i = rel
                                        # a is pushed away from b - and a share CENTRE_PUSH of it away from b's
                                        # particle centre: two particles lying in each other (a centre inside the
                                        # other) get sphere pushes from every side that cancel, and they never come
                                        # apart (6,049 irregular grains at 60 vol% placed at 0.55 of their size: no
                                        # overlap-free state in 9,000 steps); the centre share always separates them
                                        ex = C[ib, 0] - C[i, 0]
                                        ey = C[ib, 1] - C[i, 1]
                                        ez = C[ib, 2] - C[i, 2]
                                        ex -= L * math.floor(ex / L + 0.5)
                                        ey -= L * math.floor(ey / L + 0.5)
                                        ez -= Lz * math.floor(ez / Lz + 0.5)
                                        ed = math.sqrt(ex * ex + ey * ey + ez * ez)
                                        if ed < 1e-12:
                                            ex = 1.0 if i < ib else -1.0
                                            ey = 0.0
                                            ez = 0.0
                                            ed = 1.0
                                        fx = -0.5 * dl * ((1.0 - CENTRE_PUSH) * dx / d + CENTRE_PUSH * ex / ed)
                                        fy = -0.5 * dl * ((1.0 - CENTRE_PUSH) * dy / d + CENTRE_PUSH * ey / ed)
                                        fz = -0.5 * dl * ((1.0 - CENTRE_PUSH) * dz / d + CENTRE_PUSH * ez / ed)
                                        f0 += fx
                                        f1 += fy
                                        f2 += fz
                                        t0 += ra1 * fz - ra2 * fy
                                        t1 += ra2 * fx - ra0 * fz
                                        t2 += ra0 * fy - ra1 * fx
                                        cnt += 1
                                b = nxt[b]
        F[i, 0] = f0
        F[i, 1] = f1
        F[i, 2] = f2
        T[i, 0] = t0
        T[i, 1] = t1
        T[i, 2] = t2
        ncon[i] = cnt
        wmax[i] = worst_i
    worst = 0.0
    for i in range(n):
        if wmax[i] > worst:
            worst = wmax[i]
    # rigid-body update
    for i in prange(n):
        if ncon[i] == 0:
            continue
        w = 1.0 / math.sqrt(ncon[i])
        mx = F[i, 0] * w
        my = F[i, 1] * w
        mz = F[i, 2] * w
        mv = math.sqrt(mx * mx + my * my + mz * mz)
        if mv > max_move[i]:
            f = max_move[i] / mv
            mx *= f
            my *= f
            mz *= f
        C[i, 0] = (C[i, 0] + mx) % L
        C[i, 1] = (C[i, 1] + my) % L
        C[i, 2] = C[i, 2] + mz if Wt > 0.0 else (C[i, 2] + mz) % Lz
        if rotmode[i] < 0:
            continue
        rg = rgv[i]
        ax = T[i, 0] * w / (rg * rg)
        ay = T[i, 1] * w / (rg * rg)
        az = T[i, 2] * w / (rg * rg)
        if rotmode[i] == 1 or rotmode[i] == 2:
            # keep the particle axis: spin about it only (mode 2 also about world z)
            zx = Rm[i, 2, 0]
            zy = Rm[i, 2, 1]
            zz = Rm[i, 2, 2]
            sp = ax * zx + ay * zy + az * zz
            nx_ = sp * zx
            ny_ = sp * zy
            nz_ = sp * zz
            if rotmode[i] == 2:
                nz_ += az
            ax = nx_
            ay = ny_
            az = nz_
        ang = math.sqrt(ax * ax + ay * ay + az * az)
        if ang < 1e-12:
            continue
        if ang > rcap[i]:
            f = rcap[i] / ang
            ax *= f
            ay *= f
            az *= f
            ang = rcap[i]
        ux = ax / ang
        uy = ay / ang
        uz = az / ang
        ca = math.cos(ang)
        sa = math.sin(ang)
        oc = 1.0 - ca
        q00 = ca + ux * ux * oc
        q01 = ux * uy * oc - uz * sa
        q02 = ux * uz * oc + uy * sa
        q10 = uy * ux * oc + uz * sa
        q11 = ca + uy * uy * oc
        q12 = uy * uz * oc - ux * sa
        q20 = uz * ux * oc - uy * sa
        q21 = uz * uy * oc + ux * sa
        q22 = ca + uz * uz * oc
        for r in range(3):
            a0 = Rm[i, r, 0]
            a1 = Rm[i, r, 1]
            a2 = Rm[i, r, 2]
            Rm[i, r, 0] = q00 * a0 + q01 * a1 + q02 * a2
            Rm[i, r, 1] = q10 * a0 + q11 * a1 + q12 * a2
            Rm[i, r, 2] = q20 * a0 + q21 * a1 + q22 * a2
        # re-orthonormalise (Gram-Schmidt)
        nz0 = math.sqrt(Rm[i, 2, 0] ** 2 + Rm[i, 2, 1] ** 2 + Rm[i, 2, 2] ** 2)
        for c in range(3):
            Rm[i, 2, c] /= nz0
        dp = Rm[i, 0, 0] * Rm[i, 2, 0] + Rm[i, 0, 1] * Rm[i, 2, 1] + Rm[i, 0, 2] * Rm[i, 2, 2]
        for c in range(3):
            Rm[i, 0, c] -= dp * Rm[i, 2, c]
        nx0 = math.sqrt(Rm[i, 0, 0] ** 2 + Rm[i, 0, 1] ** 2 + Rm[i, 0, 2] ** 2)
        for c in range(3):
            Rm[i, 0, c] /= nx0
        Rm[i, 1, 0] = Rm[i, 2, 1] * Rm[i, 0, 2] - Rm[i, 2, 2] * Rm[i, 0, 1]
        Rm[i, 1, 1] = Rm[i, 2, 2] * Rm[i, 0, 0] - Rm[i, 2, 0] * Rm[i, 0, 2]
        Rm[i, 1, 2] = Rm[i, 2, 0] * Rm[i, 0, 1] - Rm[i, 2, 1] * Rm[i, 0, 0]
    return worst


# =========================================================================
# exact packing of ellipsoids (5.14.0)
# =========================================================================
# Spheroids went to the clump relaxation, whose clumps are spheres inside the shape: a platelet's thin rims are not
# covered, the exact shapes overlapped there once drawn, and the overlap repair shrank them - 1,063 of 1,134 random
# platelets (c/a 0.2) at 55 vol%, to 45.7 vol%. Ellipsoids (spheres, spheroids, triaxial) are packed instead with
# their exact contact function (Perram & Wertheim, J. Comput. Phys. 58 (1985) 409): F(lambda) = lambda (1 - lambda)
# r^T C^-1 r, C = (1 - lambda) M_a + lambda M_b with M the shape matrix (axes squared), mu = sqrt(max F) < 1 where two
# overlap. The energy s0^2 (1 - mu)^2 / 2 of every overlapping pair (spheres: the harmonic overlap of jam_spheres) is
# minimised over positions and orientations (FIRE), from random positions at full size, with the size bisected
# where it does not vanish. A particle drawn at random orientation keeps its axis within ELL_CONE degrees of it: free
# turns let random platelets lie down together while they were compressed (mean |cos| to z 0.88 from 0.50).
ELL_CONE = 30.0              # degrees a randomly oriented particle may turn from its drawn axis (random platelets
                             # c/a 0.2 jam at 0.555 / 0.590 within 20 / 40 degrees, mean |cos| to z 0.48 / 0.53 from 0.50;
                             # turning freely they lay down together: 0.665, 0.88)


@njit(cache=True)
def _ell_inv3(C):
    a, b, c = C[0, 0], C[0, 1], C[0, 2]
    d, e, f = C[1, 0], C[1, 1], C[1, 2]
    g, h, k = C[2, 0], C[2, 1], C[2, 2]
    A = e * k - f * h
    B = -(d * k - f * g)
    Cc = d * h - e * g
    det = a * A + b * B + c * Cc
    inv = np.empty((3, 3))
    inv[0, 0] = A / det
    inv[1, 0] = B / det
    inv[2, 0] = Cc / det
    inv[0, 1] = -(b * k - c * h) / det
    inv[1, 1] = (a * k - c * g) / det
    inv[2, 1] = -(a * h - b * g) / det
    inv[0, 2] = (b * f - c * e) / det
    inv[1, 2] = -(a * f - c * d) / det
    inv[2, 2] = (a * e - b * d) / det
    return inv


@njit(cache=True)
def _ell_pw(r, Ma, Mb):
    """(F*, lambda*, n = C^-1 r) of the Perram-Wertheim function: Newton on dF/dlambda (F is concave in lambda)."""
    lam = 0.5
    C = np.empty((3, 3))
    n = np.empty(3)
    Dn = np.empty(3)
    CiDn = np.empty(3)
    for it in range(40):
        for p in range(3):
            for q in range(3):
                C[p, q] = (1.0 - lam) * Ma[p, q] + lam * Mb[p, q]
        Ci = _ell_inv3(C)
        for p in range(3):
            n[p] = Ci[p, 0] * r[0] + Ci[p, 1] * r[1] + Ci[p, 2] * r[2]
        for p in range(3):
            Dn[p] = ((Mb[p, 0] - Ma[p, 0]) * n[0] + (Mb[p, 1] - Ma[p, 1]) * n[1] + (Mb[p, 2] - Ma[p, 2]) * n[2])
        for p in range(3):
            CiDn[p] = Ci[p, 0] * Dn[0] + Ci[p, 1] * Dn[1] + Ci[p, 2] * Dn[2]
        rn = r[0] * n[0] + r[1] * n[1] + r[2] * n[2]
        nDn = n[0] * Dn[0] + n[1] * Dn[1] + n[2] * Dn[2]
        DnCiDn = Dn[0] * CiDn[0] + Dn[1] * CiDn[1] + Dn[2] * CiDn[2]
        F1 = (1.0 - 2.0 * lam) * rn - lam * (1.0 - lam) * nDn
        F2 = -2.0 * rn - 2.0 * (1.0 - 2.0 * lam) * nDn + 2.0 * lam * (1.0 - lam) * DnCiDn
        if F2 >= 0.0:
            F2 = -1e-300
        new = lam - F1 / F2
        if new <= 0.0:
            new = 0.5 * lam
        elif new >= 1.0:
            new = 0.5 * (lam + 1.0)
        if abs(new - lam) < 1e-12:
            lam = new
            break
        lam = new
    for p in range(3):
        for q in range(3):
            C[p, q] = (1.0 - lam) * Ma[p, q] + lam * Mb[p, q]
    Ci = _ell_inv3(C)
    out = np.empty(3)
    for p in range(3):
        out[p] = Ci[p, 0] * r[0] + Ci[p, 1] * r[1] + Ci[p, 2] * r[2]
    F = lam * (1.0 - lam) * (r[0] * out[0] + r[1] * out[1] + r[2] * out[2])
    return F, lam, out


@njit(parallel=True, cache=True)
def _ell_mats(Q, ax2, M):
    for i in prange(Q.shape[0]):
        for p in range(3):
            for q in range(3):
                s = 0.0
                for k in range(3):
                    s += ax2[i, k] * Q[i, k, p] * Q[i, k, q]
                M[i, p, q] = s


@njit(parallel=True, cache=True)
def _ell_forces(x, M, Rb, L, Lz, Wt, start, lst, s0, F, T, Ui):
    """Forces, torques and energies of the overlaps, each particle summing its own pairs (Rb: bounding radii; Wt > 0:
    walls at z = 0 and z = Wt)."""
    n = x.shape[0]
    for i in prange(n):
        r = np.empty(3)
        fx = 0.0
        fy = 0.0
        fz = 0.0
        tx = 0.0
        ty = 0.0
        tz = 0.0
        u = 0.0
        Ma = M[i]
        for q in range(start[i], start[i + 1]):
            j = lst[q]
            dx = x[j, 0] - x[i, 0]
            dy = x[j, 1] - x[i, 1]
            dz = x[j, 2] - x[i, 2]
            dx -= L * math.floor(dx / L + 0.5)
            dy -= L * math.floor(dy / L + 0.5)
            dz -= Lz * math.floor(dz / Lz + 0.5)
            d2 = dx * dx + dy * dy + dz * dz
            sb = Rb[i] + Rb[j]
            if d2 >= sb * sb:
                continue
            if d2 < 1e-24 * sb * sb:
                dx = 1e-6 * sb if i < j else -1e-6 * sb
            r[0] = dx
            r[1] = dy
            r[2] = dz
            Fs, lam, nv = _ell_pw(r, Ma, M[j])
            if Fs >= 1.0:
                continue
            mu = math.sqrt(max(Fs, 1e-30))
            ov = 1.0 - mu
            u += 0.25 * s0 * s0 * ov * ov
            c = s0 * s0 * ov * lam * (1.0 - lam) / mu
            fx -= c * nv[0]
            fy -= c * nv[1]
            fz -= c * nv[2]
            mx = Ma[0, 0] * nv[0] + Ma[0, 1] * nv[1] + Ma[0, 2] * nv[2]
            my = Ma[1, 0] * nv[0] + Ma[1, 1] * nv[1] + Ma[1, 2] * nv[2]
            mz = Ma[2, 0] * nv[0] + Ma[2, 1] * nv[1] + Ma[2, 2] * nv[2]
            ct = s0 * s0 * ov / mu * lam * (1.0 - lam) * (1.0 - lam)
            tx -= ct * (my * nv[2] - mz * nv[1])
            ty -= ct * (mz * nv[0] - mx * nv[2])
            tz -= ct * (mx * nv[1] - my * nv[0])
        if Wt > 0.0:
            hz = math.sqrt(Ma[2, 2])                # half the particle's extent along z
            for side in range(2):
                ov = hz - x[i, 2] if side == 0 else x[i, 2] + hz - Wt
                if ov > 0.0:
                    u += 0.5 * ov * ov
                    fz += ov if side == 0 else -ov
                    tx -= ov * Ma[1, 2] / hz
                    ty += ov * Ma[0, 2] / hz
        F[i, 0] = fx
        F[i, 1] = fy
        F[i, 2] = fz
        T[i, 0] = tx
        T[i, 1] = ty
        T[i, 2] = tz
        Ui[i] = u


@njit(cache=True)
def _ell_rotate(Q, i, ax, ay, az):
    ang = math.sqrt(ax * ax + ay * ay + az * az)
    if ang < 1e-15:
        return
    ux = ax / ang
    uy = ay / ang
    uz = az / ang
    ca = math.cos(ang)
    sa = math.sin(ang)
    oc = 1.0 - ca
    q00 = ca + ux * ux * oc
    q01 = ux * uy * oc - uz * sa
    q02 = ux * uz * oc + uy * sa
    q10 = uy * ux * oc + uz * sa
    q11 = ca + uy * uy * oc
    q12 = uy * uz * oc - ux * sa
    q20 = uz * ux * oc - uy * sa
    q21 = uz * uy * oc + ux * sa
    q22 = ca + uz * uz * oc
    for r in range(3):
        a0 = Q[i, r, 0]
        a1 = Q[i, r, 1]
        a2 = Q[i, r, 2]
        Q[i, r, 0] = q00 * a0 + q01 * a1 + q02 * a2
        Q[i, r, 1] = q10 * a0 + q11 * a1 + q12 * a2
        Q[i, r, 2] = q20 * a0 + q21 * a1 + q22 * a2
    nz0 = math.sqrt(Q[i, 2, 0] ** 2 + Q[i, 2, 1] ** 2 + Q[i, 2, 2] ** 2)
    for c in range(3):
        Q[i, 2, c] /= nz0
    dp = Q[i, 0, 0] * Q[i, 2, 0] + Q[i, 0, 1] * Q[i, 2, 1] + Q[i, 0, 2] * Q[i, 2, 2]
    for c in range(3):
        Q[i, 0, c] -= dp * Q[i, 2, c]
    nx0 = math.sqrt(Q[i, 0, 0] ** 2 + Q[i, 0, 1] ** 2 + Q[i, 0, 2] ** 2)
    for c in range(3):
        Q[i, 0, c] /= nx0
    Q[i, 1, 0] = Q[i, 2, 1] * Q[i, 0, 2] - Q[i, 2, 2] * Q[i, 0, 1]
    Q[i, 1, 1] = Q[i, 2, 2] * Q[i, 0, 0] - Q[i, 2, 0] * Q[i, 0, 2]
    Q[i, 1, 2] = Q[i, 2, 0] * Q[i, 0, 1] - Q[i, 2, 1] * Q[i, 0, 0]


@njit(cache=True)
def _ell_cone(Q, z0, cosmax, i):
    """The axis turned back onto the edge of the cone about its drawn direction z0 where it left it."""
    zx = Q[i, 2, 0]
    zy = Q[i, 2, 1]
    zz = Q[i, 2, 2]
    c = zx * z0[i, 0] + zy * z0[i, 1] + zz * z0[i, 2]
    if c >= cosmax:
        return False
    ax = zy * z0[i, 2] - zz * z0[i, 1]
    ay = zz * z0[i, 0] - zx * z0[i, 2]
    az = zx * z0[i, 1] - zy * z0[i, 0]
    sn = math.sqrt(ax * ax + ay * ay + az * az)
    if sn < 1e-15:
        return False
    ang = math.atan2(sn, c) - math.acos(cosmax)
    _ell_rotate(Q, i, ax / sn * ang, ay / sn * ang, az / sn * ang)
    return True


@njit(cache=True)
def _ell_cone_push(T, w, Q, z0, cosmax, i):
    """At the cone's edge: the torque and the turning rate that would take the axis further out are removed (a
    constraint, so that the minimisation converges there instead of turning out and being set back every step)."""
    zx = Q[i, 2, 0]
    zy = Q[i, 2, 1]
    zz = Q[i, 2, 2]
    c = zx * z0[i, 0] + zy * z0[i, 1] + zz * z0[i, 2]
    if c > cosmax + 1e-9:
        return
    kx = z0[i, 1] * zz - z0[i, 2] * zy
    ky = z0[i, 2] * zx - z0[i, 0] * zz
    kz = z0[i, 0] * zy - z0[i, 1] * zx
    kn = math.sqrt(kx * kx + ky * ky + kz * kz)
    if kn < 1e-15:
        return
    kx /= kn
    ky /= kn
    kz /= kn
    tk = T[i, 0] * kx + T[i, 1] * ky + T[i, 2] * kz
    if tk > 0.0:
        T[i, 0] -= tk * kx
        T[i, 1] -= tk * ky
        T[i, 2] -= tk * kz
    wk = w[i, 0] * kx + w[i, 1] * ky + w[i, 2] * kz
    if wk > 0.0:
        w[i, 0] -= wk * kx
        w[i, 1] -= wk * ky
        w[i, 2] -= wk * kz


@njit(cache=True)
def _ell_torque_rule(T, Q, rotmode, i):
    """The part of the torque the orientation rule lets act (see _rotmode): -1 none, 0 all, 1 about the particle's
    own z axis, 2 about its own z axis and the box z axis."""
    m = rotmode[i]
    if m < 0:
        T[i, 0] = 0.0
        T[i, 1] = 0.0
        T[i, 2] = 0.0
    elif m == 1 or m == 2:
        zx = Q[i, 2, 0]
        zy = Q[i, 2, 1]
        zz = Q[i, 2, 2]
        sp = T[i, 0] * zx + T[i, 1] * zy + T[i, 2] * zz
        tz = T[i, 2]
        T[i, 0] = sp * zx
        T[i, 1] = sp * zy
        T[i, 2] = sp * zz
        if m == 2:
            T[i, 2] += tz - sp * zz * zz


@njit(cache=True)
def _ell_fire(x, Q, ax2, Rb, rg, rotmode, L, Lz, Wt, start, lst, s0, M, F, T, Ui, v, w, x_ref, half_skin, st,
              max_steps, utol, ftol, z0, cosmax):
    """FIRE on positions and orientations (the turn scaled by the radius of gyration rg); returns (code, steps) as
    _jam_fire."""
    n = x.shape[0]
    dt = st[0]
    a = st[1]
    since = st[2]
    for it in range(max_steps):
        P = 0.0
        vn = 0.0
        fn = 0.0
        for i in range(n):
            for k in range(3):
                P += F[i, k] * v[i, k] + T[i, k] / rg[i] * w[i, k]
                vn += v[i, k] * v[i, k] + w[i, k] * w[i, k]
                fn += F[i, k] * F[i, k] + (T[i, k] / rg[i]) ** 2
        if P > 0.0:
            sc = math.sqrt(vn) / max(math.sqrt(fn), 1e-300)
            for i in range(n):
                for k in range(3):
                    v[i, k] = (1.0 - a) * v[i, k] + a * F[i, k] * sc
                    w[i, k] = (1.0 - a) * w[i, k] + a * T[i, k] / rg[i] * sc
            if since > 5:
                dt = min(dt * 1.1, 0.25)
                a *= 0.99
            since += 1
        else:
            for i in range(n):
                for k in range(3):
                    v[i, k] = 0.0
                    w[i, k] = 0.0
            dt *= 0.5
            a = 0.1
            since = 0
        dmax2 = 0.0
        for i in range(n):
            for k in range(3):
                v[i, k] += F[i, k] * dt
                w[i, k] += T[i, k] / rg[i] * dt
                x[i, k] += v[i, k] * dt
            _ell_rotate(Q, i, w[i, 0] * dt / rg[i], w[i, 1] * dt / rg[i], w[i, 2] * dt / rg[i])
            if rotmode[i] == 0 and cosmax > -1.0:
                _ell_cone(Q, z0, cosmax, i)
            ex = x[i, 0] - x_ref[i, 0]
            ey = x[i, 1] - x_ref[i, 1]
            ez = x[i, 2] - x_ref[i, 2]
            e2 = ex * ex + ey * ey + ez * ez
            if e2 > dmax2:
                dmax2 = e2
        _ell_mats(Q, ax2, M)
        _ell_forces(x, M, Rb, L, Lz, Wt, start, lst, s0, F, T, Ui)
        for i in range(n):
            _ell_torque_rule(T, Q, rotmode, i)
            if rotmode[i] == 0 and cosmax > -1.0:
                _ell_cone_push(T, w, Q, z0, cosmax, i)
        U = 0.0
        f2 = 0.0
        for i in range(n):
            U += Ui[i]
            fi = F[i, 0] ** 2 + F[i, 1] ** 2 + F[i, 2] ** 2 + (T[i, 0] ** 2 + T[i, 1] ** 2 + T[i, 2] ** 2) / rg[i] ** 2
            if fi > f2:
                f2 = fi
        st[0] = dt
        st[1] = a
        st[2] = since
        if U / n < utol:
            return 0, it + 1
        if math.sqrt(f2) < ftol:                    # the largest, as _jam_fire
            return 1, it + 1
        if math.sqrt(dmax2) > half_skin:
            return 3, it + 1
    return 2, max_steps


def _ell_minimise(x, Q, semi, rotmode, L, Lz, Wt, z0, cosmax, max_steps=JAM_FIRE_STEPS, should_stop=None,
                  progress=None):
    """Minimises the overlap energy of ellipsoids (semi-axes along their own x, y, z) in place: (cleared, steps). On
    an NVIDIA GPU where one answers and passes its check: the same steps there (gpu_pack.EllJamEngine, 5.16.0)."""
    n = len(x)
    try:
        from . import gpu_pack as GP
        eng = GP.ell_engine_for(n)
    except Exception:                                                # noqa: BLE001
        eng = None
    if eng is not None:
        try:
            return eng.minimise(x, Q, semi, rotmode, float(L), float(Lz), float(Wt), z0, cosmax, max_steps,
                                JAM_FIRE_UTOL, JAM_FIRE_SKIN, should_stop=should_stop, progress=progress)
        except InterruptedError:
            raise
        except Exception:                                            # noqa: BLE001
            pass
    ax2 = np.ascontiguousarray(semi ** 2)
    Rb = np.ascontiguousarray(semi.max(axis=1))
    rg = np.sqrt(np.mean(semi ** 2, axis=1))
    s0 = float(np.mean(2.0 * np.cbrt(semi.prod(axis=1))))
    rmax = float(Rb.max())
    skin = JAM_FIRE_SKIN * float(np.mean(semi.min(axis=1)))
    rc = max(float(np.mean(Rb)), 0.25 * rmax)
    nc = max(int(L / (2.0 * rc)), 3)
    ncz = max(int(Lz / (2.0 * rc)), 3)
    while nc * nc * ncz > 60_000_000 and (nc > 3 or ncz > 3):
        nc, ncz = max(3, (nc * 7) // 8), max(3, (ncz * 7) // 8)
    head = np.empty(nc * nc * ncz, np.int64)
    nxt = np.empty(n, np.int64)
    cnt = np.zeros(n, np.int64)
    start = np.zeros(n + 1, np.int64)
    M = np.empty((n, 3, 3))
    F = np.zeros((n, 3))
    T = np.zeros((n, 3))
    Ui = np.zeros(n)
    v = np.zeros((n, 3))
    w = np.zeros((n, 3))
    st = np.array([0.05, 0.1, 0.0])
    steps = 0
    utol, ftol = JAM_FIRE_UTOL * s0 * s0, 1e-11 * s0
    while True:
        if should_stop is not None and should_stop():
            raise InterruptedError
        x[:, :2] %= L
        if Wt <= 0.0:
            x[:, 2] %= Lz
        _jam_cells(x, float(L), float(Lz), nc, ncz, head, nxt)
        _jam_neighbours(x, Rb, float(L), float(Lz), nc, ncz, rmax, skin, head, nxt, cnt, True, start, start)
        start[1:] = np.cumsum(cnt)
        lst = np.empty(int(start[-1]), np.int64)
        _jam_neighbours(x, Rb, float(L), float(Lz), nc, ncz, rmax, skin, head, nxt, cnt, False, start, lst)
        _ell_mats(Q, ax2, M)
        _ell_forces(x, M, Rb, float(L), float(Lz), float(Wt), start, lst, s0, F, T, Ui)
        for i in range(n):
            _ell_torque_rule(T, Q, rotmode, i)
            if rotmode[i] == 0 and cosmax > -1.0:
                _ell_cone_push(T, w, Q, z0, cosmax, i)
        if float(Ui.sum()) / n < utol:
            return True, steps
        if progress is not None:
            progress(steps, float(Ui.sum()) / n / (s0 * s0))
        code, it = _ell_fire(x, Q, ax2, Rb, rg, rotmode, float(L), float(Lz), float(Wt), start, lst, s0, M, F, T, Ui,
                             v, w, x.copy(), 0.5 * skin, st, max_steps - steps, utol, ftol, z0, cosmax)
        steps += it
        if code != 3 or steps >= max_steps:
            return code == 0, steps


def ellipsoid_semi(codes, Ps):
    """(n, 3) semi-axes along each particle's own x, y, z when every particle is a sphere or a spheroid (an
    ellipsoid), else None."""
    codes = np.asarray(codes)
    if len(codes) == 0 or not np.all((codes == 0) | (codes == 1)):
        return None
    P = np.asarray(Ps, float)
    a = P[:, 0]
    b = np.where((codes == 1) & (P[:, 2] > 0.0), P[:, 2], a)
    c = np.where(codes == 1, P[:, 1], a)
    return np.ascontiguousarray(np.column_stack([a, b, c]))


def jam_ellipsoids(C, Rs, semi, rotmode, L, Lz, Wt, g_floor=0.0, log=None, should_stop=None):
    """Ellipsoids from the centres C and orientations Rs (rows: their axes) at full size, packed by minimising their
    overlap energy (_ell_minimise), the size bisected where it does not vanish (as jam_spheres). Returns
    (centres, orientations, size scale)."""
    t0 = time.time()
    x = np.ascontiguousarray(C, float).copy()
    Q = np.ascontiguousarray(Rs, float).copy()
    z0 = Q[:, 2, :].copy()
    cosmax = math.cos(math.radians(ELL_CONE)) if ELL_CONE < 180.0 else -2.0
    t_log = [time.time()]
    cur = {"g": 1.0}

    def progress(st, e):
        if log is not None and time.time() - t_log[0] > 10.0:
            log(f"    exact packing: size scale {cur['g']:.4f}, {st:,} steps, overlap energy {e:.3g}")
            t_log[0] = time.time()
    ok, steps = _ell_minimise(x, Q, semi, rotmode, L, Lz, Wt, z0, cosmax, should_stop=should_stop, progress=progress)
    rounds = 1
    if ok:
        out = (x, Q, 1.0)
    else:
        hi, lo, st_hi, st_lo, g = 1.0, None, (x, Q), None, 1.0 - JAM_FIRE_STEP
        floor_tried = False
        while True:
            if g <= g_floor * (1.0 + JAM_FIRE_REL):
                if lo is not None or floor_tried or g_floor <= 0.0:
                    break
                g, floor_tried = g_floor * (1.0 + 2.0 * JAM_FIRE_REL), True
            base = st_lo if st_lo is not None else st_hi
            xt, Qt = base[0].copy(), base[1].copy()
            cur["g"] = g
            ok, it = _ell_minimise(xt, Qt, g * semi, rotmode, L, Lz, Wt, z0, cosmax, should_stop=should_stop,
                                   progress=progress)
            steps += it
            rounds += 1
            if ok:
                lo, st_lo = g, (xt, Qt)
            else:
                hi, st_hi = g, (xt, Qt)
            if lo is None:
                if floor_tried:
                    break
                g *= 1.0 - JAM_FIRE_STEP
                continue
            if hi / lo - 1.0 < JAM_FIRE_REL:
                break
            g = 0.5 * (lo + hi)
        if lo is not None and hi >= 1.0 and lo >= 1.0 - 2.0 * JAM_FIRE_REL:
            lo = 1.0
        out = (st_lo[0], st_lo[1], lo) if st_lo is not None else (None, None, g_floor)
    if log is not None:
        iso = bool(np.any(np.asarray(rotmode) == 0))
        log(f"  exact packing of {len(semi):,} ellipsoids (Perram-Wertheim contact, FIRE on positions and orientations"
            + (f"; random orientations kept within {ELL_CONE:g} degrees of their draw" if iso else "") + "): "
            + ("clear at their full size" if out[2] >= 1.0 else f"clear down to size scale {out[2]:.4f}")
            + f" ({rounds} minimisation(s), {steps:,} steps, {time.time() - t0:.1f} s)")
    return out


# ---- aligned cylinders (5.14.0) -------------------------------------------------------------------------------
# Rods all along one box axis went to the clump relaxation, which crept: L/d 10 at 60 vol% stood at 0.94 of the size
# after 23,000 steps (20 minutes). Two cylinders with parallel axes overlap where their cross-sections (discs) overlap
# and their spans along the axis overlap too, and the least shift that parts them is the smaller of the two overlaps -
# radial (r_i + r_j - distance of the axes) or axial (half lengths - axial distance). The energy minimised here (FIRE,
# translations only, the size bisected as for spheres) is m^2 / 2 with m = radial x axial / (radial + axial): the
# smaller overlap where the two differ much, smooth between, zero exactly where the cylinders part.
@njit(parallel=True, cache=True)
def _cyl_forces(x, rad, hl, L, Lz, Wt, wall_h, start, lst, F, Ui):
    """Forces of the overlap energy of cylinders along z (radii rad, half lengths hl): per pair
    min(radial, axial overlap)^2 / 2, pushed along the cheaper direction. Wt > 0: walls at z = 0 and Wt meet the
    particle's half extent wall_h along z."""
    n = x.shape[0]
    for i in prange(n):
        fx = 0.0
        fy = 0.0
        fz = 0.0
        u = 0.0
        for q in range(start[i], start[i + 1]):
            j = lst[q]
            dx = x[i, 0] - x[j, 0]
            dy = x[i, 1] - x[j, 1]
            dz = x[i, 2] - x[j, 2]
            dx -= L * math.floor(dx / L + 0.5)
            dy -= L * math.floor(dy / L + 0.5)
            dz -= Lz * math.floor(dz / Lz + 0.5)
            rp = math.sqrt(dx * dx + dy * dy)
            orr = rad[i] + rad[j] - rp
            oz = hl[i] + hl[j] - abs(dz)
            if orr <= 0.0 or oz <= 0.0:
                continue
            # m = orr oz / (orr + oz): the smaller overlap where the two differ much (the shift that parts them),
            # smooth where they are alike; energy m^2 / 2, pushed radially by m (oz / (orr + oz))^2, axially by
            # m (orr / (orr + oz))^2 (a plain min of the two left frustrated minima: discs jammed at 16 vol%)
            ssum = orr + oz
            m = orr * oz / ssum
            u += 0.25 * m * m
            fr = m * (oz / ssum) ** 2
            fa = m * (orr / ssum) ** 2
            if rp < 1e-12 * (rad[i] + rad[j]):
                dx = 1e-6 if i < j else -1e-6
                dy = 0.0
                rp = 1e-6
            fx += fr * dx / rp
            fy += fr * dy / rp
            if dz > 0.0:
                fz += fa
            elif dz < 0.0:
                fz -= fa
            else:
                fz += fa if i < j else -fa
        if Wt > 0.0:
            lo = wall_h[i] - x[i, 2]
            if lo > 0.0:
                u += 0.5 * lo * lo
                fz += lo
            hi = x[i, 2] + wall_h[i] - Wt
            if hi > 0.0:
                u += 0.5 * hi * hi
                fz -= hi
        F[i, 0] = fx
        F[i, 1] = fy
        F[i, 2] = fz
        Ui[i] = u


@njit(cache=True)
def _cyl_fire(x, v, F, rad, hl, L, Lz, Wt, wall_h, start, lst, Ui, x_ref, half_skin, st, max_steps, utol, ftol):
    n = x.shape[0]
    dt = st[0]
    a = st[1]
    since = st[2]
    for it in range(max_steps):
        P = 0.0
        vn = 0.0
        fn = 0.0
        for i in range(n):
            for k in range(3):
                P += F[i, k] * v[i, k]
                vn += v[i, k] * v[i, k]
                fn += F[i, k] * F[i, k]
        if P > 0.0:
            sc = math.sqrt(vn) / max(math.sqrt(fn), 1e-300)
            for i in range(n):
                for k in range(3):
                    v[i, k] = (1.0 - a) * v[i, k] + a * F[i, k] * sc
            if since > 5:
                dt = min(dt * 1.1, 0.25)
                a *= 0.99
            since += 1
        else:
            for i in range(n):
                for k in range(3):
                    v[i, k] = 0.0
            dt *= 0.5
            a = 0.1
            since = 0
        dmax2 = 0.0
        for i in range(n):
            for k in range(3):
                v[i, k] += F[i, k] * dt
                x[i, k] += v[i, k] * dt
            ex = x[i, 0] - x_ref[i, 0]
            ey = x[i, 1] - x_ref[i, 1]
            ez = x[i, 2] - x_ref[i, 2]
            e2 = ex * ex + ey * ey + ez * ez
            if e2 > dmax2:
                dmax2 = e2
        _cyl_forces(x, rad, hl, L, Lz, Wt, wall_h, start, lst, F, Ui)
        U = 0.0
        f2 = 0.0
        for i in range(n):
            U += Ui[i]
            fi = F[i, 0] ** 2 + F[i, 1] ** 2 + F[i, 2] ** 2
            if fi > f2:
                f2 = fi
        st[0] = dt
        st[1] = a
        st[2] = since
        if U / n < utol:
            return 0, it + 1
        if math.sqrt(f2) < ftol:
            return 1, it + 1
        if math.sqrt(dmax2) > half_skin:
            return 3, it + 1
    return 2, max_steps


def _cyl_minimise(x, rad, hl, L, Lz, Wt, wall_h, max_steps=JAM_FIRE_STEPS, should_stop=None, progress=None):
    n = len(x)
    # the same steps on an NVIDIA GPU where one answers and passes its check (gpu_pack.CylJamEngine, 5.16.0)
    try:
        from . import gpu_pack as GP
        eng = GP.cyl_engine_for(n)
    except Exception:                                                # noqa: BLE001
        eng = None
    if eng is not None:
        try:
            return eng.minimise(x, rad, hl, float(L), float(Lz), float(Wt), wall_h, max_steps, JAM_FIRE_UTOL,
                                JAM_FIRE_SKIN, should_stop=should_stop, progress=progress)
        except InterruptedError:
            raise
        except Exception:                                            # noqa: BLE001
            pass
    rb = np.ascontiguousarray(np.sqrt(rad * rad + hl * hl))      # bounding spheres for the neighbour list
    rm = float(np.mean(rad))
    rmax = float(rb.max())
    skin = JAM_FIRE_SKIN * rm
    rc = max(float(np.mean(rb)), 0.25 * rmax)
    nc = max(int(L / (2.0 * rc)), 3)
    ncz = max(int(Lz / (2.0 * rc)), 3)
    while nc * nc * ncz > 60_000_000 and (nc > 3 or ncz > 3):
        nc, ncz = max(3, (nc * 7) // 8), max(3, (ncz * 7) // 8)
    head = np.empty(nc * nc * ncz, np.int64)
    nxt = np.empty(n, np.int64)
    cnt = np.zeros(n, np.int64)
    start = np.zeros(n + 1, np.int64)
    v = np.zeros_like(x)
    F = np.zeros_like(x)
    Ui = np.zeros(n)
    st = np.array([0.05, 0.1, 0.0])
    steps = 0
    while True:
        if should_stop is not None and should_stop():
            raise InterruptedError
        x[:, :2] %= L
        if Wt <= 0.0:
            x[:, 2] %= Lz
        _jam_cells(x, float(L), float(Lz), nc, ncz, head, nxt)
        _jam_neighbours(x, rb, float(L), float(Lz), nc, ncz, rmax, skin, head, nxt, cnt, True, start, start)
        start[1:] = np.cumsum(cnt)
        lst = np.empty(int(start[-1]), np.int64)
        _jam_neighbours(x, rb, float(L), float(Lz), nc, ncz, rmax, skin, head, nxt, cnt, False, start, lst)
        _cyl_forces(x, rad, hl, float(L), float(Lz), float(Wt), wall_h, start, lst, F, Ui)
        if float(Ui.sum()) / n < JAM_FIRE_UTOL * rm * rm:
            return True, steps
        if progress is not None:
            progress(steps, float(Ui.sum()) / n / (rm * rm))
        code, it = _cyl_fire(x, v, F, rad, hl, float(L), float(Lz), float(Wt), wall_h, start, lst, Ui, x.copy(),
                             0.5 * skin, st, max_steps - steps, JAM_FIRE_UTOL * rm * rm, 1e-11 * rm)
        steps += it
        if code != 3 or steps >= max_steps:
            return code == 0, steps


def aligned_cylinder_axis(codes, Rs, gap):
    """The box axis every cylinder lies along (orientation x, y or z with no spread), or None."""
    if len(codes) == 0 or np.any(np.asarray(codes) != 2) or np.any(np.abs(np.asarray(gap)) > 0.0):
        return None
    zax = Rs[:, 2, :]
    ax = int(np.argmax(np.abs(zax[0])))
    if np.any(np.abs(np.abs(zax[:, ax]) - 1.0) > 1e-9):
        return None
    return ax


def pack_aligned_cylinders(Ps, ax, L, T, film, rng, log=None, should_stop=None):
    """Cylinders (radius P[0], half length P[1]) all along box axis ax packed with their exact overlap (see above):
    from random positions at full size, the size bisected where the overlap energy does not vanish. The box axis ax is
    the packing's z (a film: rods along z only - those in its plane go to the clump relaxation). Returns (centres,
    size scale)."""
    t0 = time.time()
    rad0 = np.ascontiguousarray(np.asarray(Ps[:, 0], float))
    hl0 = np.ascontiguousarray(np.asarray(Ps[:, 1], float))
    n = len(rad0)
    perm = [k for k in range(3) if k != ax] + [ax]           # packing coordinates: the rod axis last (a film: z)
    box = np.array([L, L, T])[perm]
    Lp, Lz = float(box[0]), float(box[2])
    Wt = Lz if film else 0.0
    rad, hl, wall_h = rad0, hl0, hl0
    Lz_pack = Lz + 2.0 * float(hl.max()) + 1e-9 if film else Lz
    x = rng.random((n, 3)) * np.array([Lp, Lp, Lz_pack])
    if film:
        x[:, 2] = np.minimum(wall_h, 0.5 * Wt) + rng.random(n) * np.maximum(Wt - 2.0 * wall_h, 0.0)
    x = np.ascontiguousarray(x)
    t_log = [time.time()]
    cur = {"g": 1.0}

    def progress(st, e):
        if log is not None and time.time() - t_log[0] > 10.0:
            log(f"    aligned cylinders: size scale {cur['g']:.4f}, {st:,} steps, overlap energy {e:.3g}")
            t_log[0] = time.time()
    ok, steps = _cyl_minimise(x, rad, hl, Lp, Lz_pack, Wt, wall_h, should_stop=should_stop, progress=progress)
    rounds, lo, x_lo = 1, (1.0 if ok else None), (x if ok else None)
    if not ok:
        hi, x_hi, g = 1.0, x, 1.0 - JAM_FIRE_STEP
        while True:
            xt = (x_lo if x_lo is not None else x_hi).copy()
            cur["g"] = g
            ok, it = _cyl_minimise(xt, g * rad0, g * hl0, Lp, Lz_pack, Wt, g * hl0, should_stop=should_stop,
                                   progress=progress)
            steps += it
            rounds += 1
            if ok:
                lo, x_lo = g, xt
            else:
                hi, x_hi = g, xt
            if lo is None:
                g *= 1.0 - JAM_FIRE_STEP
                continue
            if hi / lo - 1.0 < JAM_FIRE_REL:
                break
            g = 0.5 * (lo + hi)
        if hi >= 1.0 and lo >= 1.0 - 2.0 * JAM_FIRE_REL:
            lo = 1.0
    C = np.empty_like(x_lo)
    for k_box, k_pack in zip(perm, range(3)):
        C[:, k_box] = x_lo[:, k_pack]
    C[:, [k for k in range(3) if not (film and k == 2)]] %= L
    if log is not None:
        log(f"  {n:,} cylinders along {'xyz'[ax]} packed with their exact overlap (cross-section and span): "
            + ("clear at their full size" if lo >= 1.0 else f"clear down to size scale {lo:.4f}")
            + f" ({rounds} minimisation(s), {steps:,} steps, {time.time() - t0:.1f} s)")
    return C, float(lo)


# =========================================================================
# exact packing of convex polyhedra (5.14.0)
# =========================================================================
# Real fillers are closer to polyhedra than to spheres: crushed silica and alumina, cubic and octahedral crystals. Up to
# 5.13.0 they were packed as rigid clumps of spheres inside the shape, which miss its corners and edges: the exact shapes
# overlapped there once drawn and the overlap repair shrank them - tetrahedra at 55 vol%: 50.9, 1,307 of 1,852 shrunk;
# log-normal irregular grains at 62 vol%: 59.9, 721 shrunk. They are now packed with their exact overlap: two convex
# polyhedra are apart exactly when one axis among their face normals and the cross products of their edges separates
# their projections (the separating axis theorem); where none does, the smallest projected overlap is the depth they
# overlap by (the exact penetration depth: checked against the Minkowski difference), along that axis. The overlap
# energy is half the sum of the squared depths of the corners that lie beyond the other particle's extent along it -
# a face pressed on a face pushes at every corner - and its pushes move and turn the particles (FIRE) as they are grown
# from half their size, with Monte-Carlo moves between the steps (jam_polyhedra). Two edges crossing push at the ends
# of the edge pressed in: the closest points of the two edges, the exact gradient of that energy, packed random cubes
# to 0.57 and octahedra to 0.54 instead of 0.65 and 0.64 (the depth is not smooth where the contact changes kind, and
# the exact gradient catches there); the push at the ends lets them pass.
POLY_FLAT = 2.0              # a box flatter or longer than this keeps its random axis within ELL_CONE (as spheroids)


def _hull_edges(v, fn):
    """The edges of the convex hull of v: unit directions and the two faces (rows of fn, the outward face normals)
    that meet at each - what the separating axis test needs to take an edge pair only where it can separate."""
    from scipy.spatial import ConvexHull
    h = ConvexHull(v)
    tn = h.equations[:, :3]
    by_edge = {}
    for ti, sx in enumerate(h.simplices):
        for a, b in ((sx[0], sx[1]), (sx[1], sx[2]), (sx[2], sx[0])):
            by_edge.setdefault((min(a, b), max(a, b)), []).append(ti)
    dirs, faces = [], []
    for (a, b), tis in by_edge.items():
        if len(tis) != 2:
            continue
        n0, n1 = tn[tis[0]], tn[tis[1]]
        if float(n0 @ n1) > 1.0 - 1e-9:
            continue                                  # a diagonal inside a face split into triangles
        d = v[b] - v[a]
        d = d / np.linalg.norm(d)
        dirs.append(d)
        faces.append((int(np.argmax(fn @ n0)), int(np.argmax(fn @ n1))))
    return np.array(dirs), np.array(faces, np.int64)


def polyhedron_geometry(codes, Ps, planes, nfaces, poly_meta):
    """Every particle as a convex polyhedron at full size, in its own frame - vertices, face normals and the faces'
    distances from the centre, edge directions, bounding radius - when every particle is a polyhedron (code 6) or a
    box (code 4); else None."""
    codes = np.asarray(codes)
    if len(codes) == 0 or not np.all((codes == 4) | (codes == 6)):
        return None
    P = np.asarray(Ps, float)
    tmpl = {}

    def tdata(t):
        if t not in tmpl:
            v = np.asarray(poly_meta[t]["vertices"], float)
            nf = int(nfaces[t])
            fn = np.array(planes[t, :nf, :3])
            e, ef = _hull_edges(v, fn)
            tmpl[t] = (v, fn, np.array(planes[t, :nf, 3]), e, ef)
        return tmpl[t]
    box_v = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], float)
    box_n = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], float)
    box_e, box_ef = _hull_edges(box_v, box_n)
    rows = []
    for c, p in zip(codes, P):
        if c == 6:
            v, fn, fd, e, ef = tdata(int(p[1]))
            rows.append((v * p[0], fn, fd * p[0], e, ef))
        else:
            h = np.array([p[0], p[1], p[2]])
            rows.append((box_v * h, box_n, np.array([h[0], h[0], h[1], h[1], h[2], h[2]]), box_e, box_ef))
    n = len(rows)
    VM = max(len(r[0]) for r in rows)
    FM = max(len(r[1]) for r in rows)
    EM = max(len(r[3]) for r in rows)
    lv = np.zeros((n, VM, 3))
    ln = np.zeros((n, FM, 3))
    lo = np.zeros((n, FM))
    le = np.zeros((n, EM, 3))
    lef = np.zeros((n, EM, 2), np.int64)
    nv = np.zeros(n, np.int64)
    nf = np.zeros(n, np.int64)
    ne = np.zeros(n, np.int64)
    for i, (v, fn, fd, e, ef) in enumerate(rows):
        lv[i, :len(v)] = v
        ln[i, :len(fn)] = fn
        lo[i, :len(fd)] = fd
        le[i, :len(e)] = e
        lef[i, :len(ef)] = ef
        nv[i], nf[i], ne[i] = len(v), len(fn), len(e)
    Rb = np.sqrt((lv ** 2).sum(axis=2)).max(axis=1)
    ext = np.abs(lv).max(axis=1)                                  # half extents along the particle's own axes
    flat = ext.max(axis=1) / np.maximum(ext.min(axis=1), 1e-300)
    return {"lv": lv, "ln": ln, "lo": lo, "le": le, "lef": lef, "nv": nv, "nf": nf, "ne": ne, "Rb": Rb, "flat": flat,
            "rg": np.sqrt(np.mean((lv ** 2).sum(axis=2), axis=1) * 0.6 + 1e-300)}


@njit(parallel=True, cache=True)
def _poly_world(Q, lv, nv, ln, nf, le, ne, g, wv, wn, we):
    """The vertices (scaled by g), face normals and edges of every particle in the box frame."""
    for i in prange(Q.shape[0]):
        for k in range(nv[i]):
            for c in range(3):
                wv[i, k, c] = g * (lv[i, k, 0] * Q[i, 0, c] + lv[i, k, 1] * Q[i, 1, c] + lv[i, k, 2] * Q[i, 2, c])
        for k in range(nf[i]):
            for c in range(3):
                wn[i, k, c] = ln[i, k, 0] * Q[i, 0, c] + ln[i, k, 1] * Q[i, 1, c] + ln[i, k, 2] * Q[i, 2, c]
        for k in range(ne[i]):
            for c in range(3):
                we[i, k, c] = le[i, k, 0] * Q[i, 0, c] + le[i, k, 1] * Q[i, 1, c] + le[i, k, 2] * Q[i, 2, c]


@njit(cache=True)
def _poly_proj(wv, i, n, ax, ay, az):
    lo = 1e300
    hi = -1e300
    klo = 0
    khi = 0
    for k in range(n):
        p = wv[i, k, 0] * ax + wv[i, k, 1] * ay + wv[i, k, 2] * az
        if p < lo:
            lo = p
            klo = k
        if p > hi:
            hi = p
            khi = k
    return lo, hi, klo, khi


@njit(cache=True)
def _poly_sat(i, j, rx, ry, rz, wv, nv, wn, nf, we, ne, ef):
    """Separating axis test of particles i and j (j's centre at r from i's): (depth, axis, kind, vertex of i,
    vertex of j) - depth <= 0 where an axis separates them; else the least overlap of their projections, the axis
    the way j moves out of i, kind 0 / 1 / 2 for a face of i / a face of j / two edges, and the vertices that
    bound the overlap."""
    best = 1e300
    bx = 0.0
    by = 0.0
    bz = 0.0
    bkind = 0
    bvi = 0
    bvj = 0
    i = np.int64(i)
    j = np.int64(j)
    for side in range(2):
        a = i
        if side == 1:
            a = j
        for f in range(nf[a]):
            ax = wn[a, f, 0]
            ay = wn[a, f, 1]
            az = wn[a, f, 2]
            ilo, ihi, kilo, kihi = _poly_proj(wv, i, nv[i], ax, ay, az)
            jlo, jhi, kjlo, kjhi = _poly_proj(wv, j, nv[j], ax, ay, az)
            rn = rx * ax + ry * ay + rz * az
            o1 = ihi - (rn + jlo)                   # j out along +axis
            o2 = (rn + jhi) - ilo                   # j out along -axis
            if o1 <= 0.0 or o2 <= 0.0:
                return 0.0, 0.0, 0.0, 0.0, 0, 0, 0
            if o1 < best:
                best, bx, by, bz, bkind, bvi, bvj = o1, ax, ay, az, side, kihi, kjlo
            if o2 < best:
                best, bx, by, bz, bkind, bvi, bvj = o2, -ax, -ay, -az, side, kilo, kjhi
    for p in range(ne[i]):
        # the edge of i between faces with normals a, b; of j between c, d (negated: the Minkowski difference). An
        # edge pair can give the separating axis only where the arcs a-b and c-d cross on the sphere of directions
        # (D. Gregorius, "The separating axis test between convex polyhedra", GDC 2013)
        a0 = wn[i, ef[i, p, 0], 0]
        a1 = wn[i, ef[i, p, 0], 1]
        a2 = wn[i, ef[i, p, 0], 2]
        b0 = wn[i, ef[i, p, 1], 0]
        b1 = wn[i, ef[i, p, 1], 1]
        b2 = wn[i, ef[i, p, 1], 2]
        bxa0 = b1 * a2 - b2 * a1
        bxa1 = b2 * a0 - b0 * a2
        bxa2 = b0 * a1 - b1 * a0
        for q in range(ne[j]):
            c0 = -wn[j, ef[j, q, 0], 0]
            c1 = -wn[j, ef[j, q, 0], 1]
            c2 = -wn[j, ef[j, q, 0], 2]
            d0 = -wn[j, ef[j, q, 1], 0]
            d1 = -wn[j, ef[j, q, 1], 1]
            d2 = -wn[j, ef[j, q, 1], 2]
            cba = c0 * bxa0 + c1 * bxa1 + c2 * bxa2
            dba = d0 * bxa0 + d1 * bxa1 + d2 * bxa2
            if cba * dba >= 0.0:
                continue
            dxc0 = d1 * c2 - d2 * c1
            dxc1 = d2 * c0 - d0 * c2
            dxc2 = d0 * c1 - d1 * c0
            adc = a0 * dxc0 + a1 * dxc1 + a2 * dxc2
            bdc = b0 * dxc0 + b1 * dxc1 + b2 * dxc2
            if adc * bdc >= 0.0 or cba * bdc <= 0.0:
                continue
            ax = we[i, p, 1] * we[j, q, 2] - we[i, p, 2] * we[j, q, 1]
            ay = we[i, p, 2] * we[j, q, 0] - we[i, p, 0] * we[j, q, 2]
            az = we[i, p, 0] * we[j, q, 1] - we[i, p, 1] * we[j, q, 0]
            nn = math.sqrt(ax * ax + ay * ay + az * az)
            if nn < 1e-6:
                continue
            ax /= nn
            ay /= nn
            az /= nn
            ilo, ihi, kilo, kihi = _poly_proj(wv, i, nv[i], ax, ay, az)
            jlo, jhi, kjlo, kjhi = _poly_proj(wv, j, nv[j], ax, ay, az)
            rn = rx * ax + ry * ay + rz * az
            o1 = ihi - (rn + jlo)
            o2 = (rn + jhi) - ilo
            if o1 <= 0.0 or o2 <= 0.0:
                return 0.0, 0.0, 0.0, 0.0, 0, 0, 0
            if o1 < best:
                best, bx, by, bz, bkind, bvi, bvj = o1, ax, ay, az, 2, kihi, kjlo
            if o2 < best:
                best, bx, by, bz, bkind, bvi, bvj = o2, -ax, -ay, -az, 2, kilo, kjhi
    return best, bx, by, bz, bkind, bvi, bvj


@njit(parallel=True, cache=True)
def _poly_forces(x, wv, nv, wn, nf, we, ne, ef, Rb, g, L, Lz, Wt, start, lst, F, T, Ui):
    """Forces, torques and energies of the overlaps of convex polyhedra (each particle its own pairs, half the energy
    each): along the separating test's axis of least overlap, half the sum of the squared depths of the corners that
    lie beyond the other particle's extent, each pushing where it lies."""
    n = x.shape[0]
    for i in prange(n):
        fx = 0.0
        fy = 0.0
        fz = 0.0
        tx = 0.0
        ty = 0.0
        tz = 0.0
        u = 0.0
        for q in range(start[i], start[i + 1]):
            j = lst[q]
            rx = x[j, 0] - x[i, 0]
            ry = x[j, 1] - x[i, 1]
            rz = x[j, 2] - x[i, 2]
            rx -= L * math.floor(rx / L + 0.5)
            ry -= L * math.floor(ry / L + 0.5)
            rz -= Lz * math.floor(rz / Lz + 0.5)
            sb = g * (Rb[i] + Rb[j])
            if rx * rx + ry * ry + rz * rz >= sb * sb:
                continue
            d, ax, ay, az, kind, vi, vj = _poly_sat(np.int64(i), np.int64(j), rx, ry, rz, wv, nv, wn, nf, we, ne, ef)
            if d <= 0.0:
                continue
            # (ax, ay, az): the way j moves out of i. Energy: half the sum of the squared depths of the vertices that
            # lie beyond the other particle's extent along it - of j beyond i (a face of i, two edges) or of i beyond j
            # (a face of j). Its gradient is the force and the torque at each such vertex; a face pressed on a face
            # pushes at all its corners, which balance where the faces lie flat (a single deepest vertex turned the
            # particle to and fro, and the packing jammed early)
            if kind == 1:
                jmin = 1e300
                for k in range(nv[j]):
                    pk = (rx + wv[j, k, 0]) * ax + (ry + wv[j, k, 1]) * ay + (rz + wv[j, k, 2]) * az
                    if pk < jmin:
                        jmin = pk
                for k in range(nv[i]):
                    sk = wv[i, k, 0] * ax + wv[i, k, 1] * ay + wv[i, k, 2] * az - jmin
                    if sk > 0.0:
                        u += 0.25 * sk * sk
                        gx = -sk * ax
                        gy = -sk * ay
                        gz = -sk * az
                        px = wv[i, k, 0]
                        py = wv[i, k, 1]
                        pz = wv[i, k, 2]
                        fx += gx
                        fy += gy
                        fz += gz
                        tx += py * gz - pz * gy
                        ty += pz * gx - px * gz
                        tz += px * gy - py * gx
            else:
                imax = -1e300
                for k in range(nv[i]):
                    pk = wv[i, k, 0] * ax + wv[i, k, 1] * ay + wv[i, k, 2] * az
                    if pk > imax:
                        imax = pk
                for k in range(nv[j]):
                    px = rx + wv[j, k, 0]
                    py = ry + wv[j, k, 1]
                    pz = rz + wv[j, k, 2]
                    sk = imax - (px * ax + py * ay + pz * az)
                    if sk > 0.0:
                        u += 0.25 * sk * sk
                        gx = -sk * ax
                        gy = -sk * ay
                        gz = -sk * az
                        fx += gx
                        fy += gy
                        fz += gz
                        tx += py * gz - pz * gy
                        ty += pz * gx - px * gz
                        tz += px * gy - py * gx
        if Wt > 0.0:
            lo, hi, klo, khi = _poly_proj(wv, i, nv[i], 0.0, 0.0, 1.0)
            ov = -(x[i, 2] + lo)
            if ov > 0.0:
                u += 0.5 * ov * ov
                fz += ov
                tx += wv[i, klo, 1] * ov
                ty -= wv[i, klo, 0] * ov
            ov = x[i, 2] + hi - Wt
            if ov > 0.0:
                u += 0.5 * ov * ov
                fz -= ov
                tx -= wv[i, khi, 1] * ov
                ty += wv[i, khi, 0] * ov
        F[i, 0] = fx
        F[i, 1] = fy
        F[i, 2] = fz
        T[i, 0] = tx
        T[i, 1] = ty
        T[i, 2] = tz
        Ui[i] = u


@njit(cache=True)
def _poly_fire(x, Q, lv, nv, ln, nf, le, ne, ef, Rb, rg, rotmode, cone_on, g, L, Lz, Wt, start, lst, wv, wn, we,
               F, T, Ui, v, w, x_ref, half_skin, st, max_steps, utol, ftol, z0, cosmax):
    """FIRE on positions and orientations of polyhedra (as _ell_fire). Returns (code, steps)."""
    n = x.shape[0]
    dt = st[0]
    a = st[1]
    since = st[2]
    for it in range(max_steps):
        P = 0.0
        vn = 0.0
        fn = 0.0
        for i in range(n):
            for k in range(3):
                P += F[i, k] * v[i, k] + T[i, k] / rg[i] * w[i, k]
                vn += v[i, k] * v[i, k] + w[i, k] * w[i, k]
                fn += F[i, k] * F[i, k] + (T[i, k] / rg[i]) ** 2
        if P > 0.0:
            sc = math.sqrt(vn) / max(math.sqrt(fn), 1e-300)
            for i in range(n):
                for k in range(3):
                    v[i, k] = (1.0 - a) * v[i, k] + a * F[i, k] * sc
                    w[i, k] = (1.0 - a) * w[i, k] + a * T[i, k] / rg[i] * sc
            if since > 5:
                dt = min(dt * 1.1, 0.25)
                a *= 0.99
            since += 1
        else:
            for i in range(n):
                for k in range(3):
                    v[i, k] = 0.0
                    w[i, k] = 0.0
            dt *= 0.5
            a = 0.1
            since = 0
        dmax2 = 0.0
        for i in range(n):
            for k in range(3):
                v[i, k] += F[i, k] * dt
                w[i, k] += T[i, k] / rg[i] * dt
                x[i, k] += v[i, k] * dt
            _ell_rotate(Q, i, w[i, 0] * dt / rg[i], w[i, 1] * dt / rg[i], w[i, 2] * dt / rg[i])
            if cone_on[i] and cosmax > -1.0:
                _ell_cone(Q, z0, cosmax, i)
            ex = x[i, 0] - x_ref[i, 0]
            ey = x[i, 1] - x_ref[i, 1]
            ez = x[i, 2] - x_ref[i, 2]
            e2 = ex * ex + ey * ey + ez * ez
            if e2 > dmax2:
                dmax2 = e2
        _poly_world(Q, lv, nv, ln, nf, le, ne, g, wv, wn, we)
        _poly_forces(x, wv, nv, wn, nf, we, ne, ef, Rb, g, L, Lz, Wt, start, lst, F, T, Ui)
        for i in range(n):
            _ell_torque_rule(T, Q, rotmode, i)
            if cone_on[i] and cosmax > -1.0:
                _ell_cone_push(T, w, Q, z0, cosmax, i)
        U = 0.0
        f2 = 0.0
        for i in range(n):
            U += Ui[i]
            fi = F[i, 0] ** 2 + F[i, 1] ** 2 + F[i, 2] ** 2 + (T[i, 0] ** 2 + T[i, 1] ** 2 + T[i, 2] ** 2) / rg[i] ** 2
            if fi > f2:
                f2 = fi
        st[0] = dt
        st[1] = a
        st[2] = since
        if U / n < utol:
            return 0, it + 1
        if math.sqrt(f2) < ftol:
            return 1, it + 1
        if math.sqrt(dmax2) > half_skin:
            return 3, it + 1
    return 2, max_steps


@njit(cache=True)
def _poly_mc(x, Q, lv, nv, ln, nf, le, ne, ef, Rb, g, L, Lz, Wt, rotmode, cone_on, z0, cosmax, start, lst, wv, wn,
             we, x_ref, half_skin, step_t, step_r, trials, seed, pick):
    """Monte-Carlo moves of polyhedra: a particle (of pick) shifted - and turned, where its orientation rule lets
    it - stays between the film's walls and within the skin of the neighbour lists, and is moved where the sum of
    its squared overlap depths (separating axes) does not grow: in a clear packing a move into no overlap; particles
    that still overlap wander along the directions in which their overlap does not change - the sideways directions
    of faces pressed flat on faces, which a gradient never takes. Row n of Q, wv, wn, we, nv, nf, ne and ef holds the
    trial. Returns the moves taken."""
    np.random.seed(seed)
    n = x.shape[0]
    m = n
    acc = 0
    for _t in range(trials):
        i = pick[np.random.randint(len(pick))]
        # the overlap energy before the move (a packing taken as clear keeps depths of about 1e-10 at its contacts:
        # a hard test would hold every particle that touches another; a move may keep or lessen them)
        e_old = 0.0
        for q in range(start[i], start[i + 1]):
            j = lst[q]
            rx = x[j, 0] - x[i, 0]
            ry = x[j, 1] - x[i, 1]
            rz = x[j, 2] - x[i, 2]
            rx -= L * math.floor(rx / L + 0.5)
            ry -= L * math.floor(ry / L + 0.5)
            rz -= Lz * math.floor(rz / Lz + 0.5)
            sb = g * (Rb[i] + Rb[j])
            if rx * rx + ry * ry + rz * rz >= sb * sb:
                continue
            d = _poly_sat(np.int64(i), np.int64(j), rx, ry, rz, wv, nv, wn, nf, we, ne, ef)[0]
            if d > 0.0:
                e_old += d * d
        # half the moves along one box axis: a particle held between flat faces along one axis (a column) can still
        # slide along the others, which a move in all three at once nearly never allows
        px = x[i, 0]
        py = x[i, 1]
        pz = x[i, 2]
        if np.random.random() < 0.5:
            k = np.random.randint(3)
            dd = (2.0 * np.random.random() - 1.0) * step_t
            if k == 0:
                px += dd
            elif k == 1:
                py += dd
            else:
                pz += dd
        else:
            px += (2.0 * np.random.random() - 1.0) * step_t
            py += (2.0 * np.random.random() - 1.0) * step_t
            pz += (2.0 * np.random.random() - 1.0) * step_t
        ex = px - x_ref[i, 0]
        ey = py - x_ref[i, 1]
        ez = pz - x_ref[i, 2]
        if ex * ex + ey * ey + ez * ez > half_skin * half_skin:
            continue
        for r in range(3):
            for c in range(3):
                Q[m, r, c] = Q[i, r, c]
        md = rotmode[i]
        if md >= 0 and step_r > 0.0:
            ang = (2.0 * np.random.random() - 1.0) * step_r
            if md == 0:
                ux = np.random.normal()
                uy = np.random.normal()
                uz = np.random.normal()
                un = math.sqrt(ux * ux + uy * uy + uz * uz) + 1e-300
                _ell_rotate(Q, m, ux / un * ang, uy / un * ang, uz / un * ang)
            elif md == 2 and np.random.random() < 0.5:
                _ell_rotate(Q, m, 0.0, 0.0, ang)
            else:
                _ell_rotate(Q, m, Q[i, 2, 0] * ang, Q[i, 2, 1] * ang, Q[i, 2, 2] * ang)
            if cone_on[i] and cosmax > -1.0:
                if Q[m, 2, 0] * z0[i, 0] + Q[m, 2, 1] * z0[i, 1] + Q[m, 2, 2] * z0[i, 2] < cosmax:
                    continue
        nv[m] = nv[i]
        nf[m] = nf[i]
        ne[m] = ne[i]
        for k in range(nv[i]):
            for c in range(3):
                wv[m, k, c] = g * (lv[i, k, 0] * Q[m, 0, c] + lv[i, k, 1] * Q[m, 1, c] + lv[i, k, 2] * Q[m, 2, c])
        for k in range(nf[i]):
            for c in range(3):
                wn[m, k, c] = ln[i, k, 0] * Q[m, 0, c] + ln[i, k, 1] * Q[m, 1, c] + ln[i, k, 2] * Q[m, 2, c]
        for k in range(ne[i]):
            ef[m, k, 0] = ef[i, k, 0]
            ef[m, k, 1] = ef[i, k, 1]
            for c in range(3):
                we[m, k, c] = le[i, k, 0] * Q[m, 0, c] + le[i, k, 1] * Q[m, 1, c] + le[i, k, 2] * Q[m, 2, c]
        if Wt > 0.0:
            lo, hi, klo, khi = _poly_proj(wv, m, nv[m], 0.0, 0.0, 1.0)
            if pz + lo < 0.0 or pz + hi > Wt:
                continue
        clear = True
        e_new = 0.0
        for q in range(start[i], start[i + 1]):
            j = lst[q]
            rx = x[j, 0] - px
            ry = x[j, 1] - py
            rz = x[j, 2] - pz
            rx -= L * math.floor(rx / L + 0.5)
            ry -= L * math.floor(ry / L + 0.5)
            rz -= Lz * math.floor(rz / Lz + 0.5)
            sb = g * (Rb[i] + Rb[j])
            if rx * rx + ry * ry + rz * rz >= sb * sb:
                continue
            d = _poly_sat(np.int64(m), np.int64(j), rx, ry, rz, wv, nv, wn, nf, we, ne, ef)[0]
            if d > 0.0:
                e_new += d * d
                if e_new > e_old * (1.0 + 1e-12):
                    clear = False
                    break
        if not clear:
            continue
        x[i, 0] = px
        x[i, 1] = py
        x[i, 2] = pz
        for r in range(3):
            for c in range(3):
                Q[i, r, c] = Q[m, r, c]
        for k in range(nv[i]):
            for c in range(3):
                wv[i, k, c] = wv[m, k, c]
        for k in range(nf[i]):
            for c in range(3):
                wn[i, k, c] = wn[m, k, c]
        for k in range(ne[i]):
            for c in range(3):
                we[i, k, c] = we[m, k, c]
        acc += 1
    return acc


@njit(cache=True)
def _poly_trial(i, m, x, Q, lv, nv, ln, nf, le, ne, ef, Rb, g, L, Lz, Wt, rotmode, cone_on, z0, cosmax, start, lst,
                wv, wn, we, x_ref, half_skin, step_t, step_r, u, sh, B, nb, b):
    """One move of polyhedron i as _poly_mc makes it, from the twelve numbers u of the board's draws (5.16.0); row m
    holds the trial, and a move must stay in board cell b. Returns 1 when the move is taken."""
    e_old = 0.0
    for q in range(start[i], start[i + 1]):
        j = lst[q]
        rx = x[j, 0] - x[i, 0]
        ry = x[j, 1] - x[i, 1]
        rz = x[j, 2] - x[i, 2]
        rx -= L * math.floor(rx / L + 0.5)
        ry -= L * math.floor(ry / L + 0.5)
        rz -= Lz * math.floor(rz / Lz + 0.5)
        sb = g * (Rb[i] + Rb[j])
        if rx * rx + ry * ry + rz * rz >= sb * sb:
            continue
        d = _poly_sat(np.int64(i), np.int64(j), rx, ry, rz, wv, nv, wn, nf, we, ne, ef)[0]
        if d > 0.0:
            e_old += d * d
    px = x[i, 0]
    py = x[i, 1]
    pz = x[i, 2]
    if u[1] < 0.5:
        k = min(int(u[2] * 3.0), 2)
        dd = (2.0 * u[3] - 1.0) * step_t
        if k == 0:
            px += dd
        elif k == 1:
            py += dd
        else:
            pz += dd
    else:
        px += (2.0 * u[3] - 1.0) * step_t
        py += (2.0 * u[4] - 1.0) * step_t
        pz += (2.0 * u[5] - 1.0) * step_t
    ex = px - x_ref[i, 0]
    ey = py - x_ref[i, 1]
    ez = pz - x_ref[i, 2]
    if ex * ex + ey * ey + ez * ez > half_skin * half_skin:
        return 0
    if b >= 0 and _mc_block_of(px, py, pz, sh, B, nb, L, Lz) != b:
        return 0
    for r in range(3):
        for c in range(3):
            Q[m, r, c] = Q[i, r, c]
    md = rotmode[i]
    if md >= 0 and step_r > 0.0:
        ang = (2.0 * u[6] - 1.0) * step_r
        if md == 0:
            a1 = math.sqrt(-2.0 * math.log(1.0 - u[8]))
            ux = a1 * math.cos(2.0 * math.pi * u[9])
            uy = a1 * math.sin(2.0 * math.pi * u[9])
            uz = math.sqrt(-2.0 * math.log(1.0 - u[10])) * math.cos(2.0 * math.pi * u[11])
            un = math.sqrt(ux * ux + uy * uy + uz * uz) + 1e-300
            _ell_rotate(Q, m, ux / un * ang, uy / un * ang, uz / un * ang)
        elif md == 2 and u[7] < 0.5:
            _ell_rotate(Q, m, 0.0, 0.0, ang)
        else:
            _ell_rotate(Q, m, Q[i, 2, 0] * ang, Q[i, 2, 1] * ang, Q[i, 2, 2] * ang)
        if cone_on[i] and cosmax > -1.0:
            if Q[m, 2, 0] * z0[i, 0] + Q[m, 2, 1] * z0[i, 1] + Q[m, 2, 2] * z0[i, 2] < cosmax:
                return 0
    nv[m] = nv[i]
    nf[m] = nf[i]
    ne[m] = ne[i]
    for k in range(nv[i]):
        for c in range(3):
            wv[m, k, c] = g * (lv[i, k, 0] * Q[m, 0, c] + lv[i, k, 1] * Q[m, 1, c] + lv[i, k, 2] * Q[m, 2, c])
    for k in range(nf[i]):
        for c in range(3):
            wn[m, k, c] = ln[i, k, 0] * Q[m, 0, c] + ln[i, k, 1] * Q[m, 1, c] + ln[i, k, 2] * Q[m, 2, c]
    for k in range(ne[i]):
        ef[m, k, 0] = ef[i, k, 0]
        ef[m, k, 1] = ef[i, k, 1]
        for c in range(3):
            we[m, k, c] = le[i, k, 0] * Q[m, 0, c] + le[i, k, 1] * Q[m, 1, c] + le[i, k, 2] * Q[m, 2, c]
    if Wt > 0.0:
        lo, hi, klo, khi = _poly_proj(wv, m, nv[m], 0.0, 0.0, 1.0)
        if pz + lo < 0.0 or pz + hi > Wt:
            return 0
    e_new = 0.0
    for q in range(start[i], start[i + 1]):
        j = lst[q]
        rx = x[j, 0] - px
        ry = x[j, 1] - py
        rz = x[j, 2] - pz
        rx -= L * math.floor(rx / L + 0.5)
        ry -= L * math.floor(ry / L + 0.5)
        rz -= Lz * math.floor(rz / Lz + 0.5)
        sb = g * (Rb[i] + Rb[j])
        if rx * rx + ry * ry + rz * rz >= sb * sb:
            continue
        d = _poly_sat(np.int64(m), np.int64(j), rx, ry, rz, wv, nv, wn, nf, we, ne, ef)[0]
        if d > 0.0:
            e_new += d * d
            if e_new > e_old * (1.0 + 1e-12):
                return 0
    x[i, 0] = px
    x[i, 1] = py
    x[i, 2] = pz
    for r in range(3):
        for c in range(3):
            Q[i, r, c] = Q[m, r, c]
    for k in range(nv[i]):
        for c in range(3):
            wv[i, k, c] = wv[m, k, c]
    for k in range(nf[i]):
        for c in range(3):
            wn[i, k, c] = wn[m, k, c]
    for k in range(ne[i]):
        for c in range(3):
            we[i, k, c] = we[m, k, c]
    return 1


# ---- the Monte-Carlo moves of polyhedra on the cells of a chess board (5.16.0) -----------------------------------
# As the spheres' (gpu_pack.McEngine, after HPMC): cells at least as wide as the largest pair distance g (Rb_i + Rb_j)
# - two particles moving at once in cells of one colour never meet - each cell's moves one thread, a move staying in
# its cell, the board shifted every sweep, a cell's draws from the sweep's seed and the cell's number (xorshift64*).
# The same moves on the CPU (every core) and on the GPU (gpu_pack.PolyJamEngine.mc_sweeps): one result. Up to 5.15.0
# the moves ran one after the other on one core - 350 sweeps of 100,000 polyhedra, some ten minutes.
POLY_BOARD_SALT = 0x632BE59BD9B4E019


def poly_board(L, Lz, Wt, reach):
    """(cells along x, y, z; their sides) of the board for pair distances up to reach, or None for a box under
    four cells along x or y (or z, outside a film)."""
    nb = np.ones(3, np.int64)
    for a, ext in enumerate((L, L, Lz)):
        if a == 2 and Wt > 0.0:
            continue
        k = int(ext / reach * (1.0 - 1e-9))
        k -= k % 2
        if k < 4:
            return None
        nb[a] = k
    return nb, np.array([L / nb[0], L / nb[1], Lz / nb[2]])


def poly_board_draws(rng, nb, B):
    """The board's shift and the colours' seeds of one sweep (the CPU and the GPU take them alike)."""
    sh = np.where(nb > 1, rng.random(3) * B, 0.0)
    base = int(rng.integers(1 << 62))
    seeds = [int(_mix64(np.uint64((base ^ ((c + 1) * POLY_BOARD_SALT)) & 0xFFFFFFFFFFFFFFFF))) for c in range(8)]
    return sh, seeds


@njit(cache=True, parallel=True)
def _poly_mc_colour(blocks, bstart, blist, x, Q, lv, nv, ln, nf, le, ne, ef, Rb, g, L, Lz, Wt, rotmode, cone_on, z0,
                    cosmax, start, lst, wv, wn, we, x_ref, half_skin, step_t, step_r, sh, B, nb, seed64, n, acc_b):
    """One colour of board cells: in each as many moves as it holds particles of the pick, at the same time; row
    n + t holds thread t's trial."""
    for t in prange(blocks.size):
        b = blocks[t]
        st = np.empty(1, np.uint64)
        st[0] = _mix64(seed64 ^ (np.uint64(b) * np.uint64(0x9E3779B97F4A7C15))) | np.uint64(1)
        lo = bstart[b]
        cnt = bstart[b + 1] - lo
        u = np.empty(12)
        a = 0
        for _ in range(cnt):
            for q in range(12):
                u[q] = _urand(st)
            i = blist[lo + int(u[0] * cnt)]
            a += _poly_trial(i, n + t, x, Q, lv, nv, ln, nf, le, ne, ef, Rb, g, L, Lz, Wt, rotmode, cone_on, z0,
                             cosmax, start, lst, wv, wn, we, x_ref, half_skin, step_t, step_r, u, sh, B, nb, b)
        acc_b[t] = a


def poly_board_sweep(pick, x, nb, B, sh, L, Lz):
    """The cells of the pick's particles (ascending numbers in each) and the cells of each colour."""
    bid = np.empty(len(pick), np.int64)
    for t, i in enumerate(pick):
        bid[t] = _mc_block_of(x[i, 0], x[i, 1], x[i, 2], sh, B, nb, L, Lz)
    order = np.argsort(bid, kind="stable")
    blist = np.ascontiguousarray(pick[order])
    nblk = int(np.prod(nb))
    bstart = np.zeros(nblk + 1, np.int64)
    np.add.at(bstart, bid + 1, 1)
    bstart = np.cumsum(bstart)
    bx, by, bz = np.unravel_index(np.arange(nblk), tuple(nb))
    colour = (bx % 2) * 4 + (by % 2) * 2 + (bz % 2)
    return blist, bstart, [np.nonzero(colour == c)[0].astype(np.int64) for c in range(8)]


@njit(cache=True)
def _poly_relocate(x, Q, lv, nv, ln, nf, le, ne, ef, Rb, g, L, Lz, Wt, rotmode, nc, ncz, head, nxt, wv, wn, we, pick,
                   tries, seed):
    """Each particle of pick moved to a random free place in the box - the first of tries places where it overlaps
    nothing (turned at random about its own axis where its orientation rule lets it spin). head / nxt: the cell
    lists of the positions before; the particles moved are checked besides. Row n of Q, wv, wn, we, nv, nf, ne and
    ef holds the trial. Returns the particles moved."""
    np.random.seed(seed)
    n = x.shape[0]
    m = n
    moved = np.empty(len(pick), np.int64)
    nm = 0
    cs = L / nc
    csz = Lz / ncz
    rmax = 0.0
    for k in range(n):
        if Rb[k] > rmax:
            rmax = Rb[k]
    for pi in range(len(pick)):
        i = pick[pi]
        nv[m] = nv[i]
        nf[m] = nf[i]
        ne[m] = ne[i]
        for k in range(ne[i]):
            ef[m, k, 0] = ef[i, k, 0]
            ef[m, k, 1] = ef[i, k, 1]
        for _t in range(tries):
            for r in range(3):
                for c in range(3):
                    Q[m, r, c] = Q[i, r, c]
            if rotmode[i] >= 1:
                ang = np.random.random() * 2.0 * math.pi
                _ell_rotate(Q, m, Q[i, 2, 0] * ang, Q[i, 2, 1] * ang, Q[i, 2, 2] * ang)
            for k in range(nv[i]):
                for c in range(3):
                    wv[m, k, c] = g * (lv[i, k, 0] * Q[m, 0, c] + lv[i, k, 1] * Q[m, 1, c] + lv[i, k, 2] * Q[m, 2, c])
            px = np.random.random() * L
            py = np.random.random() * L
            if Wt > 0.0:
                lo, hi, klo, khi = _poly_proj(wv, m, nv[m], 0.0, 0.0, 1.0)
                if hi - lo > Wt:
                    continue
                pz = -lo + np.random.random() * (Wt - (hi - lo))
            else:
                pz = np.random.random() * Lz
            for k in range(nf[i]):
                for c in range(3):
                    wn[m, k, c] = ln[i, k, 0] * Q[m, 0, c] + ln[i, k, 1] * Q[m, 1, c] + ln[i, k, 2] * Q[m, 2, c]
            for k in range(ne[i]):
                for c in range(3):
                    we[m, k, c] = le[i, k, 0] * Q[m, 0, c] + le[i, k, 1] * Q[m, 1, c] + le[i, k, 2] * Q[m, 2, c]
            reach = g * (Rb[i] + rmax)
            kx = int(math.ceil(reach / cs - 1e-9))
            kz = int(math.ceil(reach / csz - 1e-9))
            cx = int(px / cs) % nc
            cy = int(py / cs) % nc
            cz = int((pz % Lz) / csz) % ncz
            nx_ = nc if 2 * kx + 1 >= nc else 2 * kx + 1
            x0 = 0 if 2 * kx + 1 >= nc else cx - kx
            y0 = 0 if 2 * kx + 1 >= nc else cy - kx
            nz_ = ncz if 2 * kz + 1 >= ncz else 2 * kz + 1
            zz0 = 0 if 2 * kz + 1 >= ncz else cz - kz
            free = True
            for jx in range(nx_):
                for jy in range(nx_):
                    for jz in range(nz_):
                        j = head[(((x0 + jx) % nc) * nc + (y0 + jy) % nc) * ncz + (zz0 + jz) % ncz]
                        while j != -1 and free:
                            if j != i:
                                rx = x[j, 0] - px
                                ry = x[j, 1] - py
                                rz = x[j, 2] - pz
                                rx -= L * math.floor(rx / L + 0.5)
                                ry -= L * math.floor(ry / L + 0.5)
                                rz -= Lz * math.floor(rz / Lz + 0.5)
                                sb = g * (Rb[i] + Rb[j])
                                if rx * rx + ry * ry + rz * rz < sb * sb:
                                    if _poly_sat(np.int64(m), np.int64(j), rx, ry, rz, wv, nv, wn, nf, we, ne,
                                                 ef)[0] > 0.0:
                                        free = False
                            j = nxt[j]
                        if not free:
                            break
                    if not free:
                        break
                if not free:
                    break
            if free:
                for q in range(nm):
                    j = moved[q]
                    rx = x[j, 0] - px
                    ry = x[j, 1] - py
                    rz = x[j, 2] - pz
                    rx -= L * math.floor(rx / L + 0.5)
                    ry -= L * math.floor(ry / L + 0.5)
                    rz -= Lz * math.floor(rz / Lz + 0.5)
                    sb = g * (Rb[i] + Rb[j])
                    if rx * rx + ry * ry + rz * rz < sb * sb:
                        if _poly_sat(np.int64(m), np.int64(j), rx, ry, rz, wv, nv, wn, nf, we, ne, ef)[0] > 0.0:
                            free = False
                            break
            if not free:
                continue
            x[i, 0] = px
            x[i, 1] = py
            x[i, 2] = pz
            for r in range(3):
                for c in range(3):
                    Q[i, r, c] = Q[m, r, c]
            for k in range(nv[i]):
                for c in range(3):
                    wv[i, k, c] = wv[m, k, c]
            for k in range(nf[i]):
                for c in range(3):
                    wn[i, k, c] = wn[m, k, c]
            for k in range(ne[i]):
                for c in range(3):
                    we[i, k, c] = we[m, k, c]
            moved[nm] = i
            nm += 1
            break
    return nm


POLY_RELOC_TRIES = 3000     # random places tried for each particle moved out of a structure that holds the growth


def _poly_relocate_run(x, Q, geo, g, rotmode, L, Lz, Wt, pick, rng):
    """Moves the particles of pick (in place) to free places at size scale g (_poly_relocate): the particles a
    growth step left overlapping, in columns or layers that span the periodic box and fill it - a structure no local
    move takes apart (z-aligned cubes turned at random about z stack in 8 layers where only 7 fit at full size).
    Returns the particles moved."""
    n = len(x)
    if len(pick) == 0:
        return 0
    Rb = geo["Rb"]
    rmax = float(Rb.max()) * g
    rc = max(float(np.mean(Rb)) * g, 0.25 * rmax)
    nc = max(int(L / (2.0 * rc)), 3)
    ncz = max(int(Lz / (2.0 * rc)), 3)
    while nc * nc * ncz > 60_000_000 and (nc > 3 or ncz > 3):
        nc, ncz = max(3, (nc * 7) // 8), max(3, (ncz * 7) // 8)
    head = np.empty(nc * nc * ncz, np.int64)
    nxt = np.empty(n, np.int64)
    x[:, :2] %= L
    if Wt <= 0.0:
        x[:, 2] %= Lz
    _jam_cells(x, float(L), float(Lz), nc, ncz, head, nxt)

    def ext(a):
        return np.concatenate([a, a[:1]], axis=0)
    Qe = np.ascontiguousarray(ext(Q))
    lv, ln, le = geo["lv"], geo["ln"], geo["le"]
    nv, nf, ne, ef = ext(geo["nv"]), ext(geo["nf"]), ext(geo["ne"]), np.ascontiguousarray(ext(geo["lef"]))
    wv = np.zeros((n + 1,) + lv.shape[1:])
    wn = np.zeros((n + 1,) + ln.shape[1:])
    we = np.zeros((n + 1,) + le.shape[1:])
    _poly_world(Qe[:n], lv, nv, ln, nf, le, ne, g, wv, wn, we)
    nm = _poly_relocate(x, Qe, lv, nv, ln, nf, le, ne, ef, Rb, g, float(L), float(Lz), float(Wt), rotmode, nc, ncz,
                        head, nxt, wv, wn, we, np.ascontiguousarray(pick, np.int64), POLY_RELOC_TRIES,
                        int(rng.integers(2 ** 31)))
    Q[:] = Qe[:n]
    return nm


POLY_BOARD = True           # the moves on the cells of a chess board, on every core or the GPU (5.16.0)
POLY_MC_SWEEPS = 100        # Monte-Carlo sweeps after a growth step that does not clear
POLY_MC_STEP = 10           # and after each that does
POLY_SOFT_TRIES = 4         # rounds of soft moves of the particles a growth step leaves overlapping
POLY_SOFT_SWEEPS = 200      # moves of each per round


def _poly_mc_run(x, Q, geo, g, rotmode, cone_on, L, Lz, Wt, z0, cosmax, sweeps, rng, should_stop=None, pick=None):
    """Monte-Carlo sweeps of polyhedra (in place, _poly_mc), the step tuned to take 20-50 % of the moves: of every
    particle of a clear packing, as thermal motion moves them - random cubes then jam at 0.653 instead of 0.645 - or,
    with pick, of the particles a growth step left overlapping, at that size. Gradient minimisation alone leaves
    particles with parallel faces (aligned boxes, every particle sharing an axis) in columns that span the periodic
    box: the pushes of flat faces have no sideways part, so a column holds - balanced - once its particles fill the
    box length (aligned cubes at 0.808 of their size, 34 vol%); random moves shift them sideways off one another.
    Returns the moves taken."""
    n = len(x)
    Rb = geo["Rb"]
    rmax = float(Rb.max()) * g
    s0 = float(np.mean(Rb)) * g
    skin = JAM_FIRE_SKIN * s0
    rc = max(s0, 0.25 * rmax)
    nc = max(int(L / (2.0 * rc)), 3)
    ncz = max(int(Lz / (2.0 * rc)), 3)
    while nc * nc * ncz > 60_000_000 and (nc > 3 or ncz > 3):
        nc, ncz = max(3, (nc * 7) // 8), max(3, (ncz * 7) // 8)
    head = np.empty(nc * nc * ncz, np.int64)
    nxt = np.empty(n, np.int64)
    cnt = np.zeros(n, np.int64)
    start = np.zeros(n + 1, np.int64)
    rb_g = np.ascontiguousarray(Rb * g)

    def ext(a):
        return np.concatenate([a, a[:1]], axis=0)
    Qe = np.ascontiguousarray(ext(Q))
    lv, ln, le = geo["lv"], geo["ln"], geo["le"]
    nv, nf, ne, ef = ext(geo["nv"]), ext(geo["nf"]), ext(geo["ne"]), np.ascontiguousarray(ext(geo["lef"]))
    wv = np.zeros((n + 1,) + lv.shape[1:])
    wn = np.zeros((n + 1,) + ln.shape[1:])
    we = np.zeros((n + 1,) + le.shape[1:])
    _poly_world(Qe[:n], lv, nv, ln, nf, le, ne, g, wv, wn, we)
    step_t = 0.1 * s0
    step_r = 0.1
    taken = 0
    pick = np.arange(n, dtype=np.int64) if pick is None else np.ascontiguousarray(np.sort(pick), np.int64)
    if len(pick) == 0:
        return 0
    bd = poly_board(float(L), float(Lz), float(Wt), 2.0 * rmax) if POLY_BOARD else None
    if bd is not None:
        nb_, B_ = bd
        try:
            from . import gpu_pack as GP
            eng = GP.poly_engine_for(n)
        except Exception:                                            # noqa: BLE001
            eng = None
        if eng is not None:
            return eng.mc_sweeps(x, Q, geo, g, rotmode, cone_on, float(L), float(Lz), float(Wt), z0, cosmax, sweeps,
                                 rng, pick, nb_, B_, JAM_FIRE_SKIN, should_stop=should_stop)
        # a trial row for every thread of a colour
        more = int(np.prod(nb_))
        Qe = np.ascontiguousarray(np.concatenate([Q, np.repeat(Q[:1], more, axis=0)], axis=0))
        nv, nf, ne = (np.concatenate([geo[k], np.repeat(geo[k][:1], more)]) for k in ("nv", "nf", "ne"))
        ef = np.ascontiguousarray(np.concatenate([geo["lef"], np.repeat(geo["lef"][:1], more, axis=0)], axis=0))
        wv = np.zeros((n + more,) + lv.shape[1:])
        wn = np.zeros((n + more,) + ln.shape[1:])
        we = np.zeros((n + more,) + le.shape[1:])
        _poly_world(Qe[:n], lv, nv, ln, nf, le, ne, g, wv, wn, we)
    for _s in range(sweeps):
        if should_stop is not None and should_stop():
            raise InterruptedError
        x[:, :2] %= L
        if Wt <= 0.0:
            x[:, 2] %= Lz
        _jam_cells(x, float(L), float(Lz), nc, ncz, head, nxt)
        _jam_neighbours(x, rb_g, float(L), float(Lz), nc, ncz, rmax, skin, head, nxt, cnt, True, start, start)
        start[1:] = np.cumsum(cnt)
        lst = np.empty(int(start[-1]), np.int64)
        _jam_neighbours(x, rb_g, float(L), float(Lz), nc, ncz, rmax, skin, head, nxt, cnt, False, start, lst)
        if bd is not None:
            sh, seeds = poly_board_draws(rng, nb_, B_)
            blist, bstart, cols = poly_board_sweep(pick, x, nb_, B_, sh, float(L), float(Lz))
            x_ref = x.copy()
            acc = 0
            for c in range(8):
                blocks = cols[c]
                if blocks.size == 0:
                    continue
                acc_b = np.zeros(blocks.size, np.int64)
                _poly_mc_colour(blocks, bstart, blist, x, Qe, lv, nv, ln, nf, le, ne, ef, Rb, g, float(L), float(Lz),
                                float(Wt), rotmode, cone_on, z0, cosmax, start, lst, wv, wn, we, x_ref, 0.5 * skin,
                                step_t, step_r, sh, B_, nb_, np.uint64(seeds[c]), n, acc_b)
                acc += int(acc_b.sum())
        else:
            acc = _poly_mc(x, Qe, lv, nv, ln, nf, le, ne, ef, Rb, g, float(L), float(Lz), float(Wt), rotmode, cone_on,
                           z0, cosmax, start, lst, wv, wn, we, x.copy(), 0.5 * skin, step_t, step_r, len(pick),
                           int(rng.integers(2 ** 31)), pick)
        taken += acc
        rate = acc / max(len(pick), 1)
        if rate > 0.5:
            step_t, step_r = min(step_t * 1.3, 0.5 * skin), min(step_r * 1.3, 0.5)
        elif rate < 0.2:
            step_t, step_r = step_t * 0.7, step_r * 0.7
    Q[:] = Qe[:n]
    return taken


def _poly_minimise(x, Q, geo, g, rotmode, cone_on, L, Lz, Wt, z0, cosmax, max_steps=JAM_FIRE_STEPS,
                   should_stop=None, progress=None, ui_out=None):
    """Minimises the overlap energy of the polyhedra at size scale g in place: (cleared, steps); each particle's
    energy left into ui_out. On an NVIDIA GPU where one answers and passes its check: the same steps there
    (gpu_pack.PolyJamEngine, 5.16.0); a failure there leaves the rest to the CPU from where it stopped."""
    n = len(x)
    try:
        from . import gpu_pack as GP
        eng = GP.poly_engine_for(n)
    except Exception:                                                # noqa: BLE001
        eng = None
    if eng is not None:
        try:
            return eng.minimise(x, Q, geo, g, rotmode, cone_on, float(L), float(Lz), float(Wt), z0, cosmax,
                                max_steps, JAM_FIRE_UTOL, JAM_FIRE_SKIN, should_stop=should_stop, progress=progress,
                                ui_out=ui_out)
        except InterruptedError:
            raise
        except Exception:                                            # noqa: BLE001
            pass
    Rb = geo["Rb"]
    rg = geo["rg"]
    rmax = float(Rb.max()) * g
    s0 = float(np.mean(Rb)) * g
    skin = JAM_FIRE_SKIN * s0
    rc = max(float(np.mean(Rb)) * g, 0.25 * rmax)
    nc = max(int(L / (2.0 * rc)), 3)
    ncz = max(int(Lz / (2.0 * rc)), 3)
    while nc * nc * ncz > 60_000_000 and (nc > 3 or ncz > 3):
        nc, ncz = max(3, (nc * 7) // 8), max(3, (ncz * 7) // 8)
    head = np.empty(nc * nc * ncz, np.int64)
    nxt = np.empty(n, np.int64)
    cnt = np.zeros(n, np.int64)
    start = np.zeros(n + 1, np.int64)
    wv = np.zeros_like(geo["lv"])
    wn = np.zeros_like(geo["ln"])
    we = np.zeros_like(geo["le"])
    F = np.zeros((n, 3))
    T = np.zeros((n, 3))
    Ui = np.zeros(n)
    v = np.zeros((n, 3))
    w = np.zeros((n, 3))
    st = np.array([0.05, 0.1, 0.0])
    steps = 0
    utol, ftol = JAM_FIRE_UTOL * s0 * s0, 1e-11 * s0
    rb_g = np.ascontiguousarray(Rb * g)
    rg_g = np.ascontiguousarray(rg * g)
    while True:
        if should_stop is not None and should_stop():
            raise InterruptedError
        x[:, :2] %= L
        if Wt <= 0.0:
            x[:, 2] %= Lz
        _jam_cells(x, float(L), float(Lz), nc, ncz, head, nxt)
        _jam_neighbours(x, rb_g, float(L), float(Lz), nc, ncz, rmax, skin, head, nxt, cnt, True, start, start)
        start[1:] = np.cumsum(cnt)
        lst = np.empty(int(start[-1]), np.int64)
        _jam_neighbours(x, rb_g, float(L), float(Lz), nc, ncz, rmax, skin, head, nxt, cnt, False, start, lst)
        _poly_world(Q, geo["lv"], geo["nv"], geo["ln"], geo["nf"], geo["le"], geo["ne"], g, wv, wn, we)
        _poly_forces(x, wv, geo["nv"], wn, geo["nf"], we, geo["ne"], geo["lef"], Rb, g, float(L), float(Lz),
                     float(Wt), start, lst, F, T, Ui)
        for i in range(n):
            _ell_torque_rule(T, Q, rotmode, i)
            if cone_on[i] and cosmax > -1.0:
                _ell_cone_push(T, w, Q, z0, cosmax, i)
        if ui_out is not None:
            ui_out[:] = Ui
        if float(Ui.sum()) / n < utol:
            return True, steps
        if progress is not None:
            progress(steps, float(Ui.sum()) / n / (s0 * s0))
        code, it = _poly_fire(x, Q, geo["lv"], geo["nv"], geo["ln"], geo["nf"], geo["le"], geo["ne"], geo["lef"], Rb, rg_g,
                              rotmode, cone_on, g, float(L), float(Lz), float(Wt), start, lst, wv, wn, we, F, T, Ui,
                              v, w, x.copy(), 0.5 * skin, st, max_steps - steps, utol, ftol, z0, cosmax)
        steps += it
        if ui_out is not None:
            ui_out[:] = Ui
        if code != 3 or steps >= max_steps:
            return code == 0, steps


POLY_G0 = 0.5               # the size the growth of polyhedra starts from
POLY_DG = 0.02              # its step (relative), halved after a step that does not clear
POLY_DG_MIN = 2e-4          # the growth ends once the step is this small
POLY_ROUND_STEPS = 4000     # FIRE steps a growth step may take to clear
POLY_ROUNDS_MAX = 600       # growth steps at most (the step grows back by half after each that clears)
POLY_EXTEND = 16            # more minimisations of POLY_ROUND_STEPS / 4 for a step whose energy still falls
POLY_EXTEND_DROP = 2.0 / 3.0  # ... by a third or more in each


def jam_polyhedra(C, Rs, geo, rotmode, L, Lz, Wt, g_floor=0.0, log=None, should_stop=None, rng=None):
    """Convex polyhedra (polyhedron_geometry) packed with their exact overlap (separating axes; see above) by growth:
    from random positions and the orientations drawn at POLY_G0 of their size, grown step by step - each step's overlaps
    removed by minimising the overlap energy over positions and orientations, POLY_MC_STEP Monte-Carlo sweeps after
    it - and the step halved where it does not clear (POLY_MC_SWEEPS sweeps of the last clear packing then), to full
    size or to the size where the packing jams. Dropped at full size, as spheres are, random polyhedra locked into one
    another and jammed early (cubes at 0.53 against 0.67 measured for random cubes, Baker & Kudrolli 2010); grown, they
    turn their faces together as they meet. Particles that keep an axis also get, where a step does not clear, rounds
    of sideways moves of those left overlapping, half of them moved to free places, and a step grown back after one
    that clears (see _poly_mc_run, _poly_relocate_run). Returns (centres, orientations, size scale)."""
    t0 = time.time()
    x = np.ascontiguousarray(C, float).copy()
    Q = np.ascontiguousarray(Rs, float).copy()
    z0 = Q[:, 2, :].copy()
    rotmode = np.asarray(rotmode, np.int64)
    cone_on = np.ascontiguousarray((rotmode == 0) & (geo["flat"] >= POLY_FLAT))
    cosmax = math.cos(math.radians(ELL_CONE)) if ELL_CONE < 180.0 else -2.0
    t_log = [time.time()]
    cur = {"g": POLY_G0}

    def progress(st, e):
        if log is not None and time.time() - t_log[0] > 10.0:
            log(f"    exact packing: size scale {cur['g']:.4f}, overlap energy {e:.3g}")
            t_log[0] = time.time()
    g = POLY_G0
    steps = 0
    rounds = 0
    while True:                                 # a clear start (random positions at half size nearly always are)
        ok, it = _poly_minimise(x, Q, geo, g, rotmode, cone_on, L, Lz, Wt, z0, cosmax, should_stop=should_stop,
                                progress=progress)
        steps += it
        rounds += 1
        if ok or g < 0.05:
            break
        g *= 0.8
    best = (x.copy(), Q.copy(), g)
    dg = POLY_DG
    mc_moves = 0
    mc_sweeps = 0
    extended = 0
    soft_moves = 0
    soft_rounds = 0
    relocated = 0
    ui = np.zeros(len(x))
    utol_p = JAM_FIRE_UTOL * (float(np.mean(geo["Rb"])) * 0.5) ** 2
    if rng is None:
        rng = np.random.default_rng(1)
    # particles that keep an axis share the directions of their faces: they stack in columns that span the box,
    # which the sideways moves, the moves to free places and a step grown back after a clear one take apart.
    # Particles at random orientations do not: the growth as it was, with the Monte-Carlo moves
    aligned = bool(np.any(rotmode != 0))
    while best[2] < 1.0 and dg >= POLY_DG_MIN and rounds < POLY_ROUNDS_MAX:
        gn = min(1.0, best[2] * (1.0 + dg))
        xt, Qt = best[0].copy(), best[1].copy()
        cur["g"] = gn
        ok, it = _poly_minimise(xt, Qt, geo, gn, rotmode, cone_on, L, Lz, Wt, z0, cosmax,
                                max_steps=POLY_ROUND_STEPS, should_stop=should_stop, progress=progress, ui_out=ui)
        steps += it
        rounds += 1
        # 5.16.0: a step that ran out of minimisation steps is not a jam while its overlap energy still falls: more
        # steps, POLY_ROUND_STEPS / 4 at a time, as long as each takes off a third of the energy or more
        k_ext = 0
        e_prev = float(ui.sum())
        while not ok and k_ext < POLY_EXTEND:
            ok, it = _poly_minimise(xt, Qt, geo, gn, rotmode, cone_on, L, Lz, Wt, z0, cosmax,
                                    max_steps=POLY_ROUND_STEPS // 4, should_stop=should_stop, progress=progress,
                                    ui_out=ui)
            steps += it
            k_ext += 1
            e_now = float(ui.sum())
            if ok or e_now > POLY_EXTEND_DROP * e_prev:
                break
            e_prev = e_now
        extended += k_ext
        for _p in range(POLY_SOFT_TRIES if (aligned and not ok) else 0):
            # the overlaps left are held by flat faces in balance: let those particles wander sideways (soft
            # moves) and minimise again
            pick = np.nonzero(ui > utol_p)[0]
            soft_moves += _poly_mc_run(xt, Qt, geo, gn, rotmode, cone_on, L, Lz, Wt, z0, cosmax, POLY_SOFT_SWEEPS,
                                       rng, should_stop=should_stop, pick=pick)
            soft_rounds += 1
            ok, it = _poly_minimise(xt, Qt, geo, gn, rotmode, cone_on, L, Lz, Wt, z0, cosmax,
                                    max_steps=POLY_ROUND_STEPS, should_stop=should_stop, progress=progress, ui_out=ui)
            steps += it
            if ok:
                break
        if ok:
            if POLY_MC_STEP > 0 and gn < 1.0:
                mc_moves += _poly_mc_run(xt, Qt, geo, gn, rotmode, cone_on, L, Lz, Wt, z0, cosmax, POLY_MC_STEP,
                                         rng, should_stop=should_stop)
                mc_sweeps += POLY_MC_STEP
            best = (xt, Qt, gn)
            # (5.16.0: every particle, not only those that keep an axis - the step only shrinking, some seven steps
            # that did not clear anywhere in the growth ended it, however far from the particles' jamming)
            dg = min(POLY_DG, dg * 1.5)
        else:
            # the step did not clear: halve it, move half the particles it left overlapping to free places of
            # the last clear packing, and let that packing move (hard-particle Monte-Carlo) so that columns and
            # cages of flat faces come apart before the next try
            dg *= 0.5
            xm, Qm = best[0].copy(), best[1].copy()
            stuck = np.nonzero(ui > utol_p)[0] if aligned else np.zeros(0, np.int64)
            if len(stuck):
                sel = rng.permutation(stuck)[:max(1, len(stuck) // 2)]
                relocated += _poly_relocate_run(xm, Qm, geo, best[2], rotmode, L, Lz, Wt, sel, rng)
            mc_moves += _poly_mc_run(xm, Qm, geo, best[2], rotmode, cone_on, L, Lz, Wt, z0, cosmax, POLY_MC_SWEEPS,
                                     rng, should_stop=should_stop)
            mc_sweeps += POLY_MC_SWEEPS
            best = (xm, Qm, best[2])
        if log is not None and time.time() - t_log[0] > 10.0:
            log(f"    exact packing: size scale {best[2]:.4f} (step {100 * dg:.3g} %), {rounds} growth steps")
            t_log[0] = time.time()
    out = best
    if log is not None:
        log(f"  exact packing of {len(x):,} polyhedra (separating axes of faces and edges; grown from {POLY_G0:g} of the "
            f"size, FIRE on positions and orientations): "
            + ("full size reached" if out[2] >= 1.0 else f"jammed at size scale {out[2]:.4f}")
            + f" ({rounds} steps of growth, {steps:,} FIRE steps"
            + (f", {mc_sweeps} Monte-Carlo sweeps ({mc_moves:,} moves)" if mc_sweeps else "")
            + (f", {soft_rounds} rounds of sideways moves ({soft_moves:,} taken)" if soft_rounds else "")
            + (f", {relocated:,} particles moved to free places" if relocated else "")
            + (f", {extended} more minimisations of steps still clearing" if extended else "")
            + f", {time.time() - t0:.1f} s)")
    return out


def affine_axis(codes, Ps, Rs, gap, film):
    """(axis, c/a) when every particle is a spheroid of revolution with one aspect ratio, its axis along one box axis
    (orientation x, y or z with no spread) and no gap kept between particles: such spheroids are spheres stretched
    along that axis, so they pack exactly as spheres do in the box stretched by a / c (pack_affine). None otherwise
    - and for an axis in the plane of a film, whose stretched box would not be square."""
    if len(codes) == 0 or np.any(np.asarray(codes) != 1) or np.any(np.abs(np.asarray(gap)) > 0.0):
        return None
    a, c, b = Ps[:, 0], Ps[:, 1], Ps[:, 2]
    if np.any(np.abs(b - a) > 1e-9 * a):
        return None
    ratio = c / a
    if float(ratio.max() - ratio.min()) > 1e-9 * float(ratio.max()):
        return None
    zax = Rs[:, 2, :]
    ax = int(np.argmax(np.abs(zax[0])))
    if np.any(np.abs(np.abs(zax[:, ax]) - 1.0) > 1e-9) or (film and ax != 2):
        return None
    return ax, float(ratio[0])


def _sphere_sweeps(d, V, wide):
    """Moves of every sphere after its packing (5.20.0): more where the packing is crowded (equilibrate.sweeps_for). 150 equal
    spheres at 58 vol% got 3,000 moves each and conducted 1.39 W/m·K; four times as many bring them to 1.28, where they stay."""
    from . import equilibrate as EQ
    from .solvers.viscosity import rcp_farr_groot
    d = np.asarray(d, float)
    q = np.sort(d)[:: max(1, len(d) // 4000)]
    crowd = float(np.sum(math.pi / 6.0 * d ** 3)) / float(V) / float(rcp_farr_groot(q))
    return EQ.sweeps_for(len(d), crowd, wide) if crowd > 0.86 else 0             # below that the number of 5.19.0 is enough


def _flatness(code, P):
    """The longest over the shortest extent of a particle (a polyhedron counts as round)."""
    if code in (0, 6):
        return 1.0
    if code == 1:
        e = (P[0], P[1], P[2] if P[2] > 0.0 else P[0])
    elif code in (2, 3):
        e = (P[0], P[1] + (P[0] if code == 3 else 0.0))
    else:
        e = (P[0], P[1], P[2])
    return float(max(e) / max(min(e), 1e-300))


def pack_affine(Ps, ax, cr, L, T, film, rng, log=None, should_stop=None):
    """Spheroids of revolution of one aspect ratio cr = c/a, all with their axis along box axis ax (affine_axis): the
    box stretched by 1 / cr along ax turns them into spheres of diameter 2a, which are packed as spheres are - the
    jamming protocol (jam_spheres) and the hard-sphere Monte-Carlo equilibration - and the centres are mapped back.
    Exact: two spheroids overlap where their spheres do, so the packing reaches what the spheres reach (random close
    packing, 0.64 for equal sizes) with no clump approximation and no overlap repair. Up to 5.13.0 these went to the
    clump relaxation: 1,279 aligned platelets (c/a 0.2) at 55 and 62 vol% took 120 spheres a clump and did not finish
    in 20 minutes. Returns (centres, size scale)."""
    t0 = time.time()
    d = 2.0 * np.asarray(Ps[:, 0], float)
    n = len(d)
    Ls = (T if ax == 2 else L) / cr                        # the stretched edge
    Wt = Ls if film else 0.0
    Lz_pack = Ls + 1.5 * float(d.max()) if film else Ls
    x, scale = jam_spheres(d, float(L), float(Lz_pack), float(Wt), rng, log=log, should_stop=should_stop)
    r = 0.5 * d * scale * (1.0 - 1e-9)
    sweeps = int(min(MC_SWEEPS_MAX, max(200, MC_SWEEP_MOVES / n)))
    sweeps = max(sweeps, _sphere_sweeps(d, float(L) * float(L) * Ls, float(d.max()) >= STAGED_RATIO * float(d.min())))
    rho_arr, rho_max = _rho_args(None)
    x = np.ascontiguousarray(x)
    rate = mc_sweeps(x, r, float(L), sweeps, 0.05 * float(r.min()), int(rng.integers(1 << 30)), float(Lz_pack),
                      float(Wt), rho_arr, rho_max, 0.0)
    C = np.empty_like(x)
    other = [k for k in range(3) if k != ax]
    C[:, other[0]] = np.mod(x[:, 0], L)
    C[:, other[1]] = np.mod(x[:, 1], L)
    C[:, ax] = (x[:, 2] if film else np.mod(x[:, 2], Ls)) * cr
    if log is not None:
        log(f"  {n:,} spheroids aligned along {'xyz'[ax]} (c/a {cr:.4g}) packed as spheres in the box stretched by "
            f"{1.0 / cr:.4g} along {'xyz'[ax]}: size scale {scale:.4f}, Monte-Carlo equilibration {sweeps} sweeps "
            f"(acceptance {100 * rate:.0f} %), {time.time() - t0:.1f} s")
    return C, float(scale)


def size_classes(d, ratio=None):
    """Indices of the spheres by classes of size, largest first: a class ends where a sphere is smaller than its
    largest by `ratio`. One class (None) when the sizes are within it."""
    ratio = ratio or STAGED_RATIO
    order = np.argsort(-d, kind="stable")
    out, cur, top = [], [], None
    for i in order:
        if top is not None and d[i] < top / ratio:
            out.append(np.array(cur, np.int64))
            cur, top = [], None
        if top is None:
            top = float(d[i])
        cur.append(int(i))
    out.append(np.array(cur, np.int64))
    return out if len(out) > 1 else None


def _free_centres(placed_c, placed_d, d_new, L, T, Lz, film, rng, tries=60):
    """Centres for spheres of diameters d_new outside every placed sphere (at full size), drawn at random; the new
    ones may overlap one another (the relaxation separates them). A sphere that finds no free place in `tries`
    draws keeps its last one."""
    n = len(d_new)
    out = np.empty((n, 3))
    box = np.array([L, L, 3.0 * Lz if film else Lz])    # a film: no wrap across its faces
    tree = cKDTree(np.mod(placed_c, box), boxsize=box) if len(placed_c) else None
    rmax = 0.5 * float(placed_d.max()) if len(placed_d) else 0.0
    todo = np.arange(n)
    for _ in range(tries):
        if not len(todo):
            break
        c = rng.random((len(todo), 3)) * np.array([L, L, Lz])
        r = 0.5 * d_new[todo]
        if film:
            c[:, 2] = r + rng.random(len(todo)) * np.maximum(T - 2.0 * r, 0.0)
        ok = np.ones(len(todo), bool)
        if tree is not None:
            near = tree.query_ball_point(np.mod(c, box), r + rmax)
            for k, js in enumerate(near):
                if js:
                    dv = placed_c[js] - c[k]
                    dv[:, :2] -= L * np.round(dv[:, :2] / L)
                    if not film:
                        dv[:, 2] -= Lz * np.round(dv[:, 2] / Lz)
                    if np.any(np.sqrt((dv ** 2).sum(1)) < r[k] + 0.5 * placed_d[js]):
                        ok[k] = False
        out[todo] = c
        todo = todo[~ok]
    return out


def _clump_spheres(C, Rm, s, tpl, templates, gap):
    """World centres and diameters of the spheres that make up placed clumps (as _relax_step places them)."""
    cs, ds = [], []
    for i in range(len(C)):
        q, r = templates[int(tpl[i])]
        cs.append(C[i] + (np.asarray(q, float).reshape(-1, 3) * s[i]) @ Rm[i])
        ds.append(2.0 * (np.asarray(r, float) * s[i] + 0.5 * gap[i]))
    if not cs:
        return np.zeros((0, 3)), np.zeros(0)
    return np.concatenate(cs), np.concatenate(ds)


def pack_by_size(L, C0, d, ph, same_ok, T, Lz, Wt, rng, log=None, should_stop=None, creep=None):
    """Spheres of very different sizes packed largest first (a bimodal blend, a wide distribution): grown all at
    once, every large sphere had to clear its room among thousands of small ones as they all grew, near the end
    the growth crept by 0.1 % a round, and the small spheres it pushed stayed jammed against it - twice the
    hard-sphere equilibrium of them at a large one, k_z 6 % high (alumina 2.4-2.8 and 0.3-0.36 µm, 43-54 vol%
    in a 10 µm film: 1,000-3,800 s). Near the film's jamming (3 µm at 57.9 vol% with 1.8 vol% of 0.29 µm) it
    stopped at 0.969 of the size, 9 % short. Packed by size (pack_clumps_by_size, a sphere being a clump of one):
    45-215 s for the same cases with the equilibration of STAGED_SWEEPS, and 0.994-1 of the size near the
    jamming. Returns (centres, size scale reached) or None for sizes within one class."""
    n = len(d)
    out = pack_clumps_by_size(L, C0, np.tile(np.eye(3), (n, 1, 1)), np.asarray(d, float), np.zeros(n, np.int64),
                              [(np.zeros((1, 3)), np.array([0.5]))], np.zeros(n), ph, same_ok,
                              np.full(n, -1, np.int64), np.full(n, 0.5), T, Lz, Wt, rng, log=log,
                              should_stop=should_stop, creep=creep, tol=1e-3, what="spheres")
    return None if out is None else (out[0], out[2])


def pack_clumps_by_size(L, C0, Rm0, s, tpl, templates, gap, ph, same_ok, rotmode, circ, T, Lz, Wt, rng, log=None,
                        should_stop=None, creep=None, tol=0.01, what="particles"):
    """Particles of very different sizes packed largest first, whatever their shape (spheres, or rigid clumps of
    spheres for polyhedra, cubes, platelets, fibres and blends of shapes): classes by the circumscribed diameter
    (size_classes); the largest class is grown alone in the empty box; each smaller class is drawn in the room
    the placed particles leave - outside every sphere of their clumps at full size - and all of them relaxed
    together from 0.8 of their size to full size. A class of thin particles (platelets, rods) starts as small as
    clump_pack starts them; otherwise the placed ones keep their arrangement. Returns (centres, rotations, size
    scale reached) or None for sizes within one class; a scale below 1 is finished by the usual packing from
    there. creep: the stop of a creeping packing (CREEP, with progressive overlap), for every class as for the
    growth at once - a wide distribution puts most particles in the largest class."""
    size = 2.0 * circ * s + gap
    classes = size_classes(size)
    if classes is None:
        return None
    film = T is not None
    thick = np.array([float(np.max(templates[int(t)][1])) for t in tpl])
    pos = np.array(C0, float)
    rot = np.array(Rm0, float)
    placed = np.zeros(0, np.int64)
    for k, cl in enumerate(classes):
        if k:
            wc, wd = _clump_spheres(pos[placed], rot[placed], s[placed], tpl[placed], templates, gap[placed])
            pos[cl] = _free_centres(wc, wd, size[cl], L, T, Lz, film, rng)
        placed = np.concatenate([placed, cl])
        # from a size where the class just drawn hardly overlaps (the placed ones shrink with it and have room)
        g0 = 0.55 if k == 0 else 0.8
        p, r_, g = clump_pack(float(L), np.ascontiguousarray(pos[placed]), np.ascontiguousarray(rot[placed]),
                              s[placed].copy(), tpl[placed], templates, gap[placed], ph[placed], same_ok,
                              rotmode[placed], circ[placed], log=None, should_stop=should_stop, tol=tol, Lz=Lz,
                              Wt=Wt, g0=g0, recover=True, creep=creep,
                              thin_start=k == 0 or bool(np.any(circ[cl] > 4.0 * thick[cl])))
        pos[placed], rot[placed] = p, r_
        if log is not None:
            log(f"    sizes {float(size[cl].min()):.3g}-{float(size[cl].max()):.3g} µm ({len(cl):,} {what}) packed "
                f"{'alone' if k == 0 else 'into the room of the larger ones'}: size scale {g:.4f}")
        if g < 1.0:
            if log is not None:
                log("    the packing by size stops there; the usual growth finishes it")
            if k < len(classes) - 1:
                # the smaller classes still to come: drawn in the room left, the growth starts a little lower
                rest = np.concatenate(classes[k + 1:])
                wc, wd = _clump_spheres(pos[placed], rot[placed], s[placed] * g, tpl[placed], templates, gap[placed])
                pos[rest] = _free_centres(wc, wd, size[rest], L, T, Lz, film, rng)
                return pos, rot, 0.8 * float(g)
            return pos, rot, float(g)
    return pos, rot, 1.0


@njit(cache=True)
def _clump_cell(x, y, z, g, csg, ncg, cszg, nczg, off):
    return off[g] + _cell3(x, y, z, csg[g], ncg[g], cszg[g], nczg[g])


@njit(cache=True, fastmath=True)
def _mc_clump_sweeps(C, Rm, s, tpl, toff, tcnt, tq, tr, gap, ph, same_ok, rotmode, L, Lz, Wt, n_sweeps,
                     disp0, ang0, tol, seed):
    """Athermal hard-body Metropolis moves of rigid clumps of spheres: a clump is moved by a random step and
    turned by a random small angle (about any axis when free, about its own axis when it keeps it, about its
    own axis or the world z when it keeps it in the xy plane - rotmode as in _relax_step); the move stands
    when none of its spheres then overlaps a sphere of another clump (or a film face, Wt > 0) by more than
    tol of the smaller radius, the tolerance clump_pack leaves. The proposals are symmetric, so the moves
    sample the arrangements of the clumps evenly. The spheres sit in two cell grids by their radius, as in
    _mc_sweeps. Returns the acceptance."""
    np.random.seed(seed)
    if Lz <= 0.0:
        Lz = L
    n = C.shape[0]
    soff = np.zeros(n + 1, np.int64)
    for i in range(n):
        soff[i + 1] = soff[i] + tcnt[tpl[i]]
    m = soff[n]
    wpos = np.zeros((m, 3))
    wrad = np.zeros(m)
    wown = np.zeros(m, np.int64)
    kmax = 0
    for i in range(n):
        t = tpl[i]
        if tcnt[t] > kmax:
            kmax = tcnt[t]
        a = soff[i]
        for k in range(toff[t], toff[t] + tcnt[t]):
            qx = tq[k, 0] * s[i]
            qy = tq[k, 1] * s[i]
            qz = tq[k, 2] * s[i]
            wpos[a, 0] = C[i, 0] + Rm[i, 0, 0] * qx + Rm[i, 1, 0] * qy + Rm[i, 2, 0] * qz
            wpos[a, 1] = C[i, 1] + Rm[i, 0, 1] * qx + Rm[i, 1, 1] * qy + Rm[i, 2, 1] * qz
            wpos[a, 2] = C[i, 2] + Rm[i, 0, 2] * qx + Rm[i, 1, 2] * qy + Rm[i, 2, 2] * qz
            wrad[a] = tr[k] * s[i] + 0.5 * gap[i]
            wown[a] = i
            a += 1
    # two cell grids by sphere radius
    rmax = wrad.max()
    r_s = 0.0
    for a in range(m):
        if wrad[a] * MC_GRID_SPLIT < rmax and wrad[a] > r_s:
            r_s = wrad[a]
    ng = 2 if r_s > 0.0 else 1
    if ng == 1:
        r_s = rmax
    rg = np.array([r_s, rmax])
    ncg = np.zeros(2, np.int64)
    nczg = np.zeros(2, np.int64)
    csg = np.zeros(2)
    cszg = np.zeros(2)
    off = np.zeros(3, np.int64)
    for g in range(ng):
        c0 = 2.0 * rg[g]
        if g == 0 and ng == 2:
            c0 = max(c0, (L * L * Lz / (8.0 * m)) ** (1.0 / 3.0))
        ncg[g] = max(int(L / c0), 3)
        csg[g] = L / ncg[g]
        nczg[g] = max(int(Lz / c0), 3)
        cszg[g] = Lz / nczg[g]
        off[g + 1] = off[g] + ncg[g] * ncg[g] * nczg[g]
    grp = np.zeros(m, np.int64)
    for a in range(m):
        if wrad[a] > r_s:
            grp[a] = 1
    head = -np.ones(off[ng], np.int64)
    nxt = -np.ones(m, np.int64)
    for a in range(m):
        c = _clump_cell(wpos[a, 0] % L, wpos[a, 1] % L, wpos[a, 2] % Lz, grp[a], csg, ncg, cszg, nczg, off)
        nxt[a] = head[c]
        head[c] = a
    tp = np.zeros((kmax, 3))
    R2 = np.zeros((3, 3))
    disp = disp0
    ang_max = ang0
    acc_total = 0
    tries_total = 0
    half = 0.5 * L
    halfz = 0.5 * Lz
    for sw in range(n_sweeps):
        acc = 0
        for _ in range(n):
            i = np.random.randint(0, n)
            dx = (np.random.random() - 0.5) * 2.0 * disp
            dy = (np.random.random() - 0.5) * 2.0 * disp
            dz = (np.random.random() - 0.5) * 2.0 * disp
            # the turn: an axis and an angle
            ux, uy, uz, an = 0.0, 0.0, 1.0, 0.0
            if rotmode[i] >= 0:
                an = (np.random.random() - 0.5) * 2.0 * ang_max
                if rotmode[i] == 0:
                    ux = np.random.normal()
                    uy = np.random.normal()
                    uz = np.random.normal()
                    nu = math.sqrt(ux * ux + uy * uy + uz * uz)
                    ux /= nu
                    uy /= nu
                    uz /= nu
                elif rotmode[i] == 1 or np.random.random() < 0.5:
                    ux = Rm[i, 2, 0]
                    uy = Rm[i, 2, 1]
                    uz = Rm[i, 2, 2]
            ca = math.cos(an)
            sa = math.sin(an)
            oc = 1.0 - ca
            q00 = ca + ux * ux * oc
            q01 = ux * uy * oc - uz * sa
            q02 = ux * uz * oc + uy * sa
            q10 = uy * ux * oc + uz * sa
            q11 = ca + uy * uy * oc
            q12 = uy * uz * oc - ux * sa
            q20 = uz * ux * oc - uy * sa
            q21 = uz * uy * oc + ux * sa
            q22 = ca + uz * uz * oc
            for r in range(3):
                a0 = Rm[i, r, 0]
                a1 = Rm[i, r, 1]
                a2 = Rm[i, r, 2]
                R2[r, 0] = q00 * a0 + q01 * a1 + q02 * a2
                R2[r, 1] = q10 * a0 + q11 * a1 + q12 * a2
                R2[r, 2] = q20 * a0 + q21 * a1 + q22 * a2
            cx = (C[i, 0] + dx) % L
            cy = (C[i, 1] + dy) % L
            cz = C[i, 2] + dz if Wt > 0.0 else (C[i, 2] + dz) % Lz
            t = tpl[i]
            kk = tcnt[t]
            hit = False
            for k in range(kk):
                qx = tq[toff[t] + k, 0] * s[i]
                qy = tq[toff[t] + k, 1] * s[i]
                qz = tq[toff[t] + k, 2] * s[i]
                tp[k, 0] = cx + R2[0, 0] * qx + R2[1, 0] * qy + R2[2, 0] * qz
                tp[k, 1] = cy + R2[0, 1] * qx + R2[1, 1] * qy + R2[2, 1] * qz
                tp[k, 2] = cz + R2[0, 2] * qx + R2[1, 2] * qy + R2[2, 2] * qz
                ra = wrad[soff[i] + k]
                if Wt > 0.0 and (tp[k, 2] - ra < -tol * ra or tp[k, 2] + ra > Wt + tol * ra):
                    hit = True
                    break
                x = tp[k, 0] % L
                y = tp[k, 1] % L
                z = tp[k, 2] % Lz
                for g in range(ng):
                    if hit:
                        break
                    nc = ncg[g]
                    ncz = nczg[g]
                    cs = csg[g]
                    csz = cszg[g]
                    gx = int(x / cs) % nc
                    gy = int(y / cs) % nc
                    gz = int(z / csz) % ncz
                    reach = int(math.ceil((ra + rg[g]) / cs))
                    reachz = int(math.ceil((ra + rg[g]) / csz))
                    lx, hx, bx = -reach, reach, gx
                    ly, hy, by = -reach, reach, gy
                    lz, hz, bz = -reachz, reachz, gz
                    if 2 * reach + 1 >= nc:
                        lx, hx, bx = 0, nc - 1, 0
                        ly, hy, by = 0, nc - 1, 0
                    if 2 * reachz + 1 >= ncz:
                        lz, hz, bz = 0, ncz - 1, 0
                    for ox in range(lx, hx + 1):
                        if hit:
                            break
                        ax_ = (bx + ox) % nc
                        for oy in range(ly, hy + 1):
                            if hit:
                                break
                            ay_ = (by + oy) % nc
                            for oz in range(lz, hz + 1):
                                az_ = (bz + oz) % ncz
                                b = head[off[g] + (ax_ * nc + ay_) * ncz + az_]
                                while b != -1:
                                    ib = wown[b]
                                    if ib != i and not (same_ok[ph[i]] == 1 and ph[i] == ph[ib]):
                                        ex = wpos[b, 0] - tp[k, 0]
                                        ey = wpos[b, 1] - tp[k, 1]
                                        ez = wpos[b, 2] - tp[k, 2]
                                        if ex > half:
                                            ex -= L
                                        elif ex < -half:
                                            ex += L
                                        if ey > half:
                                            ey -= L
                                        elif ey < -half:
                                            ey += L
                                        if ez > halfz:
                                            ez -= Lz
                                        elif ez < -halfz:
                                            ez += Lz
                                        need = ra + wrad[b] - tol * min(ra, wrad[b])
                                        if ex * ex + ey * ey + ez * ez < need * need:
                                            hit = True
                                            break
                                    b = nxt[b]
                                if hit:
                                    break
                if hit:
                    break
            tries_total += 1
            if hit:
                continue
            # the move stands: its spheres change cells where they moved out of theirs
            for k in range(kk):
                a = soff[i] + k
                c_old = _clump_cell(wpos[a, 0] % L, wpos[a, 1] % L, wpos[a, 2] % Lz, grp[a], csg, ncg, cszg, nczg, off)
                c_new = _clump_cell(tp[k, 0] % L, tp[k, 1] % L, tp[k, 2] % Lz, grp[a], csg, ncg, cszg, nczg, off)
                wpos[a, 0] = tp[k, 0]
                wpos[a, 1] = tp[k, 1]
                wpos[a, 2] = tp[k, 2]
                if c_new != c_old:
                    b = head[c_old]
                    if b == a:
                        head[c_old] = nxt[a]
                    else:
                        while b != -1:
                            if nxt[b] == a:
                                nxt[b] = nxt[a]
                                break
                            b = nxt[b]
                    nxt[a] = head[c_new]
                    head[c_new] = a
            C[i, 0] = cx
            C[i, 1] = cy
            C[i, 2] = cz
            for r in range(3):
                for c in range(3):
                    Rm[i, r, c] = R2[r, c]
            acc += 1
        acc_total += acc
        if sw < n_sweeps // 2 and sw % 20 == 19:
            rate = acc / n
            if rate > 0.40:
                disp *= 1.08
                ang_max *= 1.08
            elif rate < 0.30:
                disp *= 0.93
                ang_max *= 0.93
            disp = min(disp, 0.25 * L)
            ang_max = min(ang_max, 0.5)
    return acc_total / max(1, tries_total)


def clump_equilibrate(L, C, Rm, s, tpl, templates, gap, ph, same_ok, rotmode, circ, Lz, Wt, sweeps, rng, tol=0.01):
    """Monte-Carlo equilibration of a packing of rigid clumps (_mc_clump_sweeps), the clumps' counterpart of
    the spheres' equilibration: a packing by size leaves the smaller particles where they were drawn, outside
    the larger ones, and the relaxation does not bring them to them. Returns (C, Rm, acceptance); the rotations
    are made orthonormal again at the end."""
    toff = np.zeros(len(templates), np.int64)
    tcnt = np.zeros(len(templates), np.int64)
    tq_l, tr_l = [], []
    o = 0
    for t, (q, r) in enumerate(templates):
        toff[t], tcnt[t] = o, len(r)
        tq_l.append(np.asarray(q, float).reshape(-1, 3))
        tr_l.append(np.asarray(r, float))
        o += len(r)
    C = np.ascontiguousarray(C, float).copy()
    Rm = np.ascontiguousarray(Rm, float).copy()
    size = 2.0 * np.asarray(circ, float) * np.asarray(s, float)
    rate = _mc_clump_sweeps(C, Rm, np.ascontiguousarray(s, float), np.ascontiguousarray(tpl, np.int64), toff, tcnt,
                            np.concatenate(tq_l), np.concatenate(tr_l), np.ascontiguousarray(gap, float),
                            np.ascontiguousarray(ph, np.int64), np.ascontiguousarray(same_ok, np.int64),
                            np.ascontiguousarray(rotmode, np.int64), float(L), float(Lz), float(Wt), int(sweeps),
                            0.05 * float(size.min()), 0.05, float(tol), int(rng.integers(1 << 30)))
    u, _, vt = np.linalg.svd(Rm)
    Rm = u @ vt
    return C, Rm, float(rate)


def clump_pack(L, C, Rm, s, tpl, templates, gap, ph, same_ok, rotmode, circ,
               log=None, should_stop=None, max_steps=MAX_RELAX_STEPS, tol=0.01, Lz=None, Wt=0.0, g0=0.55,
               stall_window=0, stall_gain=0.0, recover=False, creep=None, thin_start=True):
    """Grow and relax rigid clumps until they reach full size without overlap.

    templates : list of (centres (k,3), radii (k,)) at nominal size
    circ      : circumradius per particle at nominal size (sets the step size)
    g0        : starting size scale (a packing that is already clean at some
                scale starts there)
    stall_window, stall_gain: also stop once the best size grew by less than
                stall_gain (relative) over the last stall_window rounds - for
                finding where a packing jams, not for building a structure
    creep     : None, or {"g_min", "gain", "min_steps", "frac"} - stop once the
                best size is at least g_min and grew by less than `gain`
                (relative) over the last max(min_steps, frac x steps so far)
                steps. Near jamming the size creeps (dense cubes: 0.962 of full
                size after 10 % of the steps, the rest spent on the last 4 %);
                with progressive overlap the rest is reached by allowing a
                voxel of overlap instead.
    recover   : the growth per round, cut after a failed round, comes back
                after clean ones (to the first 2 % at most). For building a
                structure: thin platelets otherwise crept on at 0.5 % a round
                after their first failure. jamming_fraction keeps it off - its
                calibration (JAM_CAL) was measured without it.
    thin_start: thin particles start smaller (below); off where they are
                already placed apart and only smaller ones were added.
    Returns (C, Rm, scale) of the best overlap-free state; scale < 1 means the
    target size (and so the target fraction) was not reached.

    The packing ends when it reaches full size, when it stalls, or after
    max_steps relaxation steps - never on a clock. With a time budget the
    result depended on the particle count and on the PC: a 10 µm box of
    250 nm spheres at 55 vol% ran out of time short of the size a 5 µm box
    reached with the same spheres, and the same seed could give another
    structure on a slower or busier PC.
    """
    if _BUDGET is not None:
        max_steps = min(max_steps, _BUDGET[0])
    toff = np.zeros(len(templates), np.int64)
    tcnt = np.zeros(len(templates), np.int64)
    tq_l, tr_l = [], []
    off = 0
    for t, (q, r) in enumerate(templates):
        toff[t], tcnt[t] = off, len(r)
        tq_l.append(np.asarray(q, float).reshape(-1, 3))
        tr_l.append(np.asarray(r, float))
        off += len(r)
    tq = np.concatenate(tq_l)
    tr = np.concatenate(tr_l)
    # two cell grids for spheres of very different sizes (one sub-sphere a clump: the packing of spheres); the clumps
    # of other shapes keep one grid, as up to 5.13.0, so that their packings stay the same structures
    split = RELAX_GRID_SPLIT if int(tcnt.max()) == 1 else 0.0
    # the thickest sub-sphere of each particle at nominal size: its thickness scale
    thick = np.array([float(templates[t][1].max()) for t in range(len(templates))])[tpl]
    # thin particles start smaller: platelets or rods dropped at random at
    # half their size cross each other, and crossed plates lock (2 um x 50 nm
    # BN with alumina at 55 vol% found no clean state below 0.55); at a size
    # where they are short against their spacing they rarely cross, and they
    # grow from there
    asp = float(np.max(circ / np.maximum(thick, 1e-300)))
    if thin_start and asp > 4.0:
        g0 = min(g0, max(0.1, 2.2 / asp))
    msub = int(sum(tcnt[t] for t in tpl))
    wpos = np.zeros((msub, 3))
    wrad = np.zeros(msub)
    wown = np.zeros(msub, np.int64)
    rmin = float(np.min([tr[toff[t]:toff[t] + tcnt[t]].max() for t in range(len(templates))]) * s.min())
    Lz = float(L if Lz is None else Lz)
    ncell = max(int(L / (2.0 * rmin * 0.3)), 3) ** 2 * max(int(Lz / (2.0 * rmin * 0.3)), 3)
    head = np.empty(min(ncell, 60_000_000) + 64, np.int64)      # + 64: two grids of 3 x 3 x 3 cells at least
    nxt = np.empty(msub, np.int64)
    n = len(s)
    soff = np.empty(n + 1, np.int64)
    wmax = np.empty(n)
    F = np.zeros((n, 3))
    T = np.zeros((n, 3))
    ncon = np.zeros(n, np.int64)
    g = float(min(max(g0, 0.05), 1.0))
    # a gap below zero (progressive overlap) shrinks every sub-sphere by half of it: at a small size the smaller
    # sub-spheres would have no radius left (irregular grains restarted thin at 0.3 of their size with a gap of
    # -1 voxel: every radius <= 0, a cell size of 0 and a division by zero in the step), so the size stays where
    # the smallest sub-sphere keeps a fifth of its radius
    g_lo = 0.0
    if np.any(gap < 0.0):
        rsub = np.array([float(np.min(templates[t_][1])) for t_ in range(len(templates))])[tpl] * s
        neg = gap < 0.0
        g_lo = float(min(1.0, 1.25 * np.max(-0.5 * gap[neg] / np.maximum(rsub[neg], 1e-300))))
        g = max(g, g_lo)
    best_g, best = 0.0, (C.copy(), Rm.copy())
    growth = 1.02
    t0 = t_log = time.time()
    stuck = 0
    it_total = 0
    hist = []
    hist_s = []
    # The clumps are kept in the order of the cells they sit in, so that the
    # neighbours a step reads lie close together in memory: in random order
    # nearly every neighbour was a cache miss. perm maps back to the order
    # the caller gave; the sums of every clump do not depend on it.
    perm = np.arange(n)
    cs_sort = 2.0 * float(np.max(circ * s)) + 1e-12
    ncs = max(int(L / cs_sort), 1)
    ncz_s = max(int(Lz / cs_sort), 1)

    def in_caller_order(a):
        out = np.empty_like(a)
        out[perm] = a
        return out
    # the same steps on an NVIDIA GPU where one answers and passes its check (gpu_pack, 5.16.0)
    eng = None
    try:
        from . import gpu_pack as GP
        eng = GP.engine_for(toff, tcnt, tq, tr, same_ok, CENTRE_PUSH, head.shape[0], msub, log=log)
    except Exception:                                                # noqa: BLE001
        eng = None
    while True:
        if should_stop is not None and should_stop():
            raise InterruptedError
        cxyz = np.floor(np.mod(C, [L, L, Lz]) / [L / ncs, L / ncs, Lz / ncz_s]).astype(np.int64)
        o = np.argsort((cxyz[:, 0] * ncs + cxyz[:, 1]) * ncz_s + cxyz[:, 2], kind="stable")
        C, Rm = np.ascontiguousarray(C[o]), np.ascontiguousarray(Rm[o])
        s, tpl, gap, ph, rotmode, circ, thick = s[o], tpl[o], gap[o], ph[o], rotmode[o], circ[o], thick[o]
        perm = perm[o]
        # a step moves a particle by at most an eighth of its size, and turns
        # it by at most 0.08 rad - or, for a thin one (a platelet, a rod:
        # its thickest sub-sphere well below its size), so little that no
        # part moves more than half its thickness: steps on its own scale
        # threw a 2 um x 50 nm platelet past every overlap it had to clear
        size = g * s * np.minimum(circ, 4.0 * thick)
        max_move = 0.125 * size
        rgv = 0.5 * g * s * circ
        rcap = np.minimum(0.08, max_move / np.maximum(g * s * circ, 1e-300))
        clean = False
        done = False
        if eng is not None:
            it0 = it_total
            try:
                eng.round(C, Rm, s, tpl, gap, ph, rotmode, max_move, rgv, rcap, g, float(L), Lz, float(Wt), split)
                for _ in range(300):
                    w = eng.step()
                    it_total += 1
                    if w < tol:
                        clean = True
                        break
                C, Rm = eng.read()
                done = True
            except Exception as e:                                   # noqa: BLE001
                # the round again on the CPU from where it started (C, Rm on the host are its start)
                if log is not None:
                    log(f"    (the GPU relaxation failed: {type(e).__name__}: {str(e).splitlines()[0][:160] if str(e) else ''}"
                        f" - the CPU from here)")
                it_total, clean, eng = it0, False, None
        if not done:
            for _ in range(300):
                w = _relax_step(C, Rm, s, tpl, toff, tcnt, tq, tr, gap, ph, same_ok, rotmode, float(L), g,
                                wpos, wrad, wown, head, nxt, F, T, ncon, max_move, soff, wmax, rgv, rcap, Lz,
                                float(Wt), split)
                it_total += 1
                if w < tol:
                    clean = True
                    break
        if clean:
            # a clean state counts as progress only if it beats the best size;
            # near jamming the size otherwise oscillates just below the best
            # (5 spheres in a 2-diameter box sat at 0.946-0.947 until the time
            # budget ran out), which is a stall as much as a failed step
            if g > best_g * (1.0 + 1e-4):
                stuck = 0
            else:
                stuck += 1
            if g > best_g:
                best_g, best = g, (in_caller_order(C), in_caller_order(Rm))
            if g >= 1.0:
                break
            g = min(1.0, g * growth)
            if recover:
                growth = min(1.02, 1.0 + 1.15 * (growth - 1.0))
        else:
            stuck += 1
            g = max(best_g, g_lo, g / (1.0 + 0.5 * (growth - 1.0)))
            growth = max(1.001, 1.0 + 0.7 * (growth - 1.0))
        if stuck > 60:
            break
        hist.append(best_g)
        hist_s.append((it_total, best_g))
        if creep is not None and best_g >= creep["g_min"]:
            back = it_total - max(creep["min_steps"], creep["frac"] * it_total)
            old = next((b for st, b in reversed(hist_s) if st <= back), None)
            if old is not None and best_g - old < creep["gain"] * best_g:
                if log is not None:
                    log(f"    clump relaxation: creeping ({100 * (best_g - old) / best_g:.2f} % in the last "
                        f"{it_total - back:.0f} steps) - stopped at size scale {best_g:.4f} after {it_total:,} steps")
                break
        elif creep is not None and creep.get("stall"):
            # jammed below the target: the size has stopped growing (thin platelets sat at 0.880
            # for thousands of steps and would have run to the step limit)
            back = it_total - max(creep["min_steps"], creep["frac"] * it_total)
            old = next((b for st, b in reversed(hist_s) if st <= back), None)
            if old is not None and best_g - old < creep["stall"] * best_g:
                if log is not None:
                    log(f"    clump relaxation: jammed ({100 * (best_g - old) / best_g:.2f} % in the last "
                        f"{it_total - back:.0f} steps) - stopped at size scale {best_g:.4f} after {it_total:,} steps")
                break
        if stall_window and len(hist) > stall_window and                 hist[-1] - hist[-1 - stall_window] < stall_gain * max(hist[-1], 1e-12):
            break
        if it_total >= max_steps:
            if log is not None:
                log(f"    clump relaxation: step limit ({max_steps:,}) reached at size scale {best_g:.4f}")
            break
        if log is not None and time.time() - t_log > 5.0:
            log(f"    clump relaxation: size scale {g:.3f} (best {best_g:.3f}, {it_total} steps)")
            t_log = time.time()
    if eng is not None and log is not None and eng.steps:
        log(f"    clump relaxation on {'the NVIDIA GPU' if getattr(eng, 'arch', '') == 'cuda' else 'the CPU (Taichi kernels)'}"
            f": {eng.steps:,} steps in {eng.seconds:.1f} s ({1000.0 * eng.seconds / eng.steps:.2f} ms a step)")
    return best[0], best[1], float(best_g)


# =========================================================================
# network phase
# =========================================================================
def random_field(shape, h, pore_size, rng):
    """Band-limited periodic Gaussian field; thresholding it gives a
    bicontinuous structure whose features are ~pore_size wide."""
    from scipy import fft as sfft
    nx, ny, nz = shape
    lam = 2.0 * pore_size
    k0 = 2.0 * math.pi / lam
    kx = 2.0 * math.pi * np.fft.fftfreq(nx, d=h)
    ky = 2.0 * math.pi * np.fft.fftfreq(ny, d=h)
    kz = 2.0 * math.pi * np.fft.rfftfreq(nz, d=h)
    K = np.sqrt(kx[:, None, None] ** 2 + ky[None, :, None] ** 2 + kz[None, None, :] ** 2)
    filt = np.exp(-0.5 * ((K - k0) / (0.3 * k0)) ** 2)
    filt[0, 0, 0] = 0.0
    from .solvers.conduction import _threads
    w = _threads()
    F = sfft.rfftn(rng.standard_normal(shape), workers=w)
    F *= filt
    return sfft.irfftn(F, s=shape, workers=w)


# =========================================================================
# orchestration
# =========================================================================
def _phase_arrays(phases, contacts):
    nph = len(phases)
    overlap_of = np.zeros(nph + 1, np.uint8)
    net_of = np.zeros(nph + 1, np.uint8)
    sep1_of = np.zeros(nph + 1, np.uint8)
    for i, ph in enumerate(phases):
        net_of[i] = 1 if ph["shape"] == G.NETWORK else 0
        overlap_of[i] = 1 if ph.get("overlap") else 0
        sep1_of[i] = 1 if (contacts in ("apart", "separate") and not ph.get("overlap")) else 0
    return overlap_of, net_of, sep1_of


def _rotmode(mode, spread):
    """-1 no rotation needed (sphere), 0 free, 1 keep the axis, 2 keep it in the xy plane."""
    if mode == "iso":
        return 0
    return 2 if mode == "xy" else 1


UNIQUE_GRAINS_MAX = 20000


def phase_templates(phases, rng, V=None):
    """Nominal (code, P) per phase, plus the shared polyhedron plane table.

    Irregular grains come from `variants` random convex shapes that the
    particles share; variants 0 gives every grain its own shape - as many
    shapes as the box volume V (µm³) can hold particles of the phase, from
    the mean volume of the first 16 (at most UNIQUE_GRAINS_MAX; beyond, or
    without V, shapes are reused)."""
    table = SH.PolyTable()
    nominal = []
    for ph in phases:
        if ph["shape"] == G.NETWORK:
            nominal.append(None)
            continue
        size = ph["size_um"]
        ids = None
        unique = False
        if ph["shape"] == "polyhedron":
            kind = size.get("poly", "icosahedron")
            nv = int(size.get("variants", 8))
            unique = kind == "irregular" and nv == 0
            ids = table.add(kind, n_vertices=int(size.get("n_vertices", 14)), rng=rng,
                            n_variants=16 if unique else nv)
            if unique and V:
                # how many grains the phase can hold: its volume over the
                # mean grain volume (circumradius d/2, the size distribution's
                # mean of s^3), 20 % to spare
                v_unit = float(np.mean([table.meta[t]["volume"] for t in ids]))
                s3 = float(np.mean(G.sample_scales(4000, ph.get("dist"), np.random.default_rng(3)) ** 3))
                n_est = float(ph["vf"]) * V / (v_unit * (0.5 * float(size["d"])) ** 3 * s3)
                more = min(UNIQUE_GRAINS_MAX, int(1.2 * n_est) + 16) - len(ids)
                if more > 0:
                    ids += table.add(kind, n_vertices=int(size.get("n_vertices", 14)), rng=rng, n_variants=more)
        code, P = SH.params(ph["shape"], size, ids)
        nominal.append({"code": code, "P": P, "poly_ids": ids, "unique": unique, "next": 0})
    planes, nfaces = table.arrays()
    return nominal, planes, nfaces, table.meta


def _draw(ph, nom, n, rng, poly_meta):
    """n particles of one phase: scaled P, rotations, the size factors of d. The sizes are those of
    shapes.sample_params (every dimension with a distribution of its own where it has one, 5.6.6) and, for a
    size read as a volume-equivalent diameter, the dimensions that follow d scaled to it. Without own
    distributions the random numbers are drawn as up to 5.6.5, so the structures are the same."""
    Ps, s = SH.sample_params(ph["shape"], nom["P"], n, ph.get("dist"), ph.get("dists"), rng)
    ori = ph.get("orientation") or {}
    Rs = SH.sample_rotations(n, ori.get("mode", "iso"), ori.get("spread_deg", 0.0), rng)
    if nom["code"] == 6 and nom["poly_ids"] and len(nom["poly_ids"]) > 1:
        if nom.get("unique"):
            # one shape per grain: the shapes in turn (reused only when the
            # particles drawn outnumber them)
            ids = np.asarray(nom["poly_ids"])
            Ps[:, 1] = ids[(nom["next"] + np.arange(n)) % len(ids)]
            nom["next"] += n
        else:
            Ps[:, 1] = rng.choice(nom["poly_ids"], n)
    if ph.get("size_basis") == "volume":
        SH.to_volume_basis(ph["shape"], Ps, float(ph["size_um"]["d"]) * s, ph.get("dists"), poly_meta)
    return Ps, Rs, s


def varied_proportions(ph):
    """Whether a phase's particles differ in proportions, not only in size: a dimension with a distribution
    of its own (a fibre's length, a spheroid's aspect ratios), or sizes read as volume-equivalent diameters."""
    return ph.get("size_basis") == "volume" or any(SH.has_own(ph.get("dists"), k) for k in SH.SECONDARY.get(ph["shape"], ()))


def proportioned(code, P_nom, P, varied):
    """(Pn, key): the nominal particle with P's proportions to 5 % (its clump template, scaled by P[0] / Pn[0],
    then has P's shape), and the key of those proportions; the nominal particle itself when the phase's
    proportions do not vary (the clump of every particle, as up to 5.6.5)."""
    Pn = np.array(P_nom, float)
    if code == 6:
        Pn[1] = P[1]
    if not varied:
        return Pn, ()
    prop = []
    for j in {1: [1, 2], 2: [1], 3: [1], 4: [1, 2], 5: [1, 2]}.get(int(code), []):
        ratio = (P[j] / P[0]) / max(P_nom[j] / P_nom[0], 1e-12)
        qj = int(round(math.log(max(ratio, 1e-9)) / math.log(1.05)))
        prop.append(qj)
        Pn[j] = P_nom[j] * 1.05 ** qj
    return Pn, tuple(prop)


def _mean_volume(ph, nom, poly_meta, n_draw, n_use):
    """The mean particle volume of a phase, from what _draw draws (a random stream of its own, so the
    estimate does not move the structure's)."""
    Ps, s = SH.sample_params(ph["shape"], nom["P"], n_draw, ph.get("dist"), ph.get("dists"), np.random.default_rng(7))
    Ps, s = Ps[:n_use], s[:n_use]
    if ph.get("size_basis") == "volume":
        SH.to_volume_basis(ph["shape"], Ps, float(ph["size_um"]["d"]) * s, ph.get("dists"), poly_meta)
    return float(np.mean([SH.volume(nom["code"], P, poly_meta) for P in Ps]))


def _count_to_volume(vols, target):
    """How many of the particles drawn (volumes in drawing order) make up the
    target volume best: the first k, with k the count whose total lies nearest
    to it. The sizes stay as drawn; the caller corrects the small remainder
    with a common factor (below half a particle's volume). Rescaling a fixed
    count instead let a few large particles of a broad distribution shrink
    every particle - a volume D50 came out 6 % low."""
    cum = np.cumsum(vols)
    k = int(np.searchsorted(cum, target))
    if k >= len(cum):
        return len(cum)
    if k > 0 and abs(cum[k - 1] - target) <= abs(cum[k] - target):
        return k
    return k + 1


def _linear_slots(code):
    """Indices of P that are lengths (scale with the particle size)."""
    return {0: [0], 1: [0, 1, 2], 2: [0, 1], 3: [0, 1], 4: [0, 1, 2], 5: [0, 1, 2], 6: [0]}[code]


def rasterize(N, h, info, phases, nz=None):
    """The particles of a generated structure drawn on another grid: the same
    centres, sizes and orientations, in the order they were placed (the first
    particle keeps a shared voxel, as in generation). Returns labels with
    0 = matrix and i + 1 = phase i, or None when a network phase is present
    (a random field is made on its own grid and has no particle list)."""
    if any(ph["shape"] == G.NETWORK and ph.get("vf", 0) > 0 for ph in phases):
        return None
    owner, phase_of = rasterize_owner(N, h, info, phases, nz)
    lut = np.zeros(len(phase_of), np.uint8)
    valid = phase_of >= 0
    lut[valid] = (phase_of[valid] + 1).astype(np.uint8)
    return lut[owner]


def rasterize_owner(N, h, info, phases, nz=None, offset_um=0.0, shape=None, necks=True):
    """The particle each voxel belongs to (0 where none is), and the phase of
    every particle number, on a grid of N x N x nz voxels of size h. Network
    phases have no particle list and stay 0 here. The viewer draws a separate
    surface per particle from this, so that touching particles of one phase
    are not merged into one skin.
    offset_um: the particles are drawn this much towards the origin, so that
    a coarse grid samples the points another grid's pick does.
    shape: a periodic box of these voxels (a compressed structure) in place
    of N x N x nz. A sintered structure (info["necks"], solvers/sinter.py): its spheres receded by what their
    surfaces gave to the necks, and the necks drawn, each voxel to the nearer particle (necks False: the spheres
    of the contact law alone, for the mesh that cuts the necks itself)."""
    parts = info["particles"]
    planes, nfaces = info["planes"]
    n = len(parts["codes"])
    nk = info.get("necks") if necks else None
    P_ = np.ascontiguousarray(parts["P"])
    if nk is not None:
        P_ = np.array(P_, float)
        P_[:, 0] -= np.asarray(nk["rec"], float)
    film = bool(info.get("film"))
    if nz is None:
        nz = N if not film else int(round(info["T_um"] / h))
    owner = np.zeros(tuple(int(v) for v in shape) if shape is not None else (N, N, nz), np.int32)
    phase_of = np.full(n + 2, -1, np.int32)
    if n:
        overlap_of, net_of, _ = _phase_arrays(phases, "keep")
        ext = max(2.0 * SH.circumradius(int(c), P) for c, P in zip(parts["codes"], parts["P"]))
        buf = np.empty(int(math.ceil(ext / h) + 6) ** 3, np.int64)
        raster_all(owner, phase_of, overlap_of, net_of, float(h), parts["codes"].astype(np.int64),
                   np.ascontiguousarray(parts["centers"] - float(offset_um)), np.ascontiguousarray(parts["R"]),
                   P_, planes, nfaces, np.zeros(n),
                   parts["phase"].astype(np.int64), 1, buf, film)
        if nk is not None and nk["grow"] > 0:
            from .solvers import sinter as SI
            SI.paint_necks(owner, h, info, offset_um)
    return owner, phase_of


REPACK_ROUNDS = 3          # packings again with less content before the particles are drawn smaller
# 5.16.0: a packing that stops short of the full size is not given up on its first try. Up to RESTARTS fresh random
# starts follow (drawn from the run's random numbers, so one seed still gives one structure), the densest kept; they
# stop once a start gains less than RESTART_GAIN of the size - the particles are then at their jamming, and that
# packing is the estimate of the loading they hold. Spheres start again only while the loading lies below their
# random close packing (Farr-Groot, RCP_RESTART_TOL above it at most): beyond it no arrangement without overlap holds
# it. Up to 5.15.0 one start decided (and from 5.9.0 a miss stopped the run).
RESTARTS = 2
RESTART_BELOW = 0.999      # size scales below this start again - below 1 - GROW_PCT where the overlap Auto grows a
                           # packing within GROW_PCT in place (polyhedra at 68 vol% stopped at 0.996-0.997 of the size;
                           # 2-3 starts gained 0.01-0.17 % at 2-3 times the time, and the growth in place finished it)


def restart_below(overlap_steps):
    """The size scale below which a packing starts again (RESTART_BELOW, or the reach of the growth in place)."""
    gp = float((overlap_steps or {}).get("grow_pct") or 0.0)
    return min(RESTART_BELOW, 1.0 - gp / 100.0) if gp > 0.0 else RESTART_BELOW
RESTART_GAIN = 1e-3        # a start that gains less than this (relative size) ends the starts
RCP_RESTART_TOL = 0.005
REPACK_MARGIN = 0.995      # the content of the next packing: what the last reached (scale^3) times this


def _generate_kept(N, h, phases, **kw):
    """A packing with the sizes entered kept. A loading that does not pack (the growth stops at a size scale s
    below 1 without overlap, or with all the overlap allowed, or the largest share of voxels in two particles
    turned every overlap down) is packed again from scratch with the content of every particle phase s^3 x
    0.995 of its last one - the particles keep their sizes, fewer of them are drawn and the phases keep their
    shares - up to REPACK_ROUNDS times; only a loading still short after that is drawn smaller, as every short
    packing was up to 5.6.6. The first try is the whole packing, overlap tries included; when a largest share
    ended it without overlap, the later tries are without overlap too (s was reached without it).

    Drawing every particle s times smaller moved every size off the one entered (3 um alumina with 0.5 % fines
    at 62 vol% in a 10 um film: 3.6 % small) and fitted more than particles of the sizes entered hold (2.9 um
    with 3 % fines: 60.8 vol%, 0.7 % small; at their size 57.2 vol%), so a design study whose size is a factor
    read the factor wrong. Leaving the deepest-overlapping spheres out of the packing reached instead held about
    as much (57.0 vol%) in twice the time and shifted the shares. info["left_out"] reports the size scale the
    first packing stopped at and the factor on the contents."""
    log = kw.get("log") or (lambda *a: None)
    vf0 = [float(ph["vf"]) for ph in phases]
    packed = [ph["shape"] != G.NETWORK and not ph.get("overlap") for ph in phases]
    f, first, r = 1.0, None, 0
    t0 = time.time()
    jam = False
    est = {}
    for r in range(REPACK_ROUNDS + 1):
        last = r == REPACK_ROUNDS
        # a packing the jamming protocol had to finish: the later ones start with it (jam_spheres)
        ph_r = [dict(ph, vf=v * f, **({"_jam_first": True} if jam else {}), **({"_no_restarts": True} if r > 0 else {}))
                if pk else ph for ph, v, pk in zip(phases, vf0, packed)]
        lab, info = generate(N, h, ph_r, keep_sizes=False if last else "core", **kw)
        if lab is not None:
            break
        jam = jam or bool(info.get("jam_used"))
        if r == 0:
            est = {k_: info[k_] for k_ in ("rcp", "starts") if info.get(k_) is not None}
        o = kw.get("overlap_steps")
        if o and o.get("max_pct") is not None:
            kw = dict(kw, overlap_steps=None)
        sc = float(info["short_scale"])
        first = sc if first is None else first
        # the margin below what the packing reached grows as the particles get few: the jamming of a random
        # arrangement scatters by about 1 % with 100 particles (90 flakes in a film reached 0.999 / 0.996 / 0.997 of
        # the size in three packings at 0.995 of the first one's)
        npk = int(info.get("n_packed") or 0)
        margin = min(REPACK_MARGIN, 1.0 - 0.2 / math.sqrt(npk)) if npk > 0 else REPACK_MARGIN
        f *= sc ** 3 * margin
        log(f"  the loading does not pack without overlap (size scale {sc:.4f}): packed again with the sizes entered "
            f"and {100 * f:.2f} % of every particle phase's content" + (" (the last try; a packing still short of it "
                                                                         "is drawn smaller)" if r + 1 == REPACK_ROUNDS else ""))
    if r > 0:
        info["seconds"] = time.time() - t0            # every packing, not the last one only
    if f < 1.0:
        info["left_out"] = {"scale_reached": first, "content_factor": f, "repacks": r, **est}
        for pi, v, pk in zip(info["phases"], vf0, packed):
            pi["vf_target"] = v
            if pk:
                pi["jammed"] = True
        log(f"  every particle has the size entered; the loading is {100 * f:.2f} % of the target content "
            f"(the packing stopped at a size scale of {first:.4f} at the full content)")
    return lab, info


def _misses_loading(info, tol=0.05):
    """Whether a build misses its loading by much: a phase's voxels more than tol (relative) below its target, or
    particles shrunk to clear overlaps by more than 3 % of their volume on average. A smaller loss is the price of
    a share entered (spheres at 66 vol% within 2.5 %: 64.53 vol%, kept as before)."""
    for p in info.get("phases") or []:
        t = float(p.get("vf_target") or 0.0)
        if t > 0 and float(p.get("vf_voxel") or 0.0) < (1.0 - tol) * t:
            return True
    shr = info.get("shrunk") or {}
    return bool(shr.get("n")) and float(shr.get("mean", 1.0)) ** 3 < 0.97


def _generate_share_limited(N, h, phases, overlap_steps, **kw):
    """Progressive overlap with a largest share: overlap_steps["max_pct"] % of
    the particle voxels may lie in two particles. The structure is built with
    the overlap allowed and every particle drawn again (overlap_check); when
    more than that share lies in two particles, it is built again with one
    voxel less of overlap allowed, down to none - where the loading is packed
    as with progressive overlap off (particles kept apart; a loading that does
    not pack is packed again with less content, _generate_kept). A try that
    falls short of the loading goes on with less overlap in the same way.
    The seed gives the same draws to every build."""
    log = kw.get("log") or (lambda *a: None)
    lim = float(overlap_steps["max_pct"])
    steps = {k: v for k, v in overlap_steps.items() if k in ("tries", "max_vox")}
    builds = []
    t0 = time.time()
    if lim <= 0.0:
        # no share allowed: as with progressive overlap off
        log("  progressive overlap: no voxel in two particles allowed"
            + (f" (Auto: {overlap_steps['auto']})" if overlap_steps.get("auto") else "") + " - packed without overlap")
        steps = None
    n_builds = 0
    # the last build over the share that reached the loading: kept should less overlap miss it (5.9.0; platelets at
    # 50 vol% reached it with 1.423 % of their voxels in two particles, 1.39 % allowed, and built again without
    # overlap 3,073 of 3,456 were shrunk to 94 % - 42.95 vol%, every size 5 % small)
    over = None
    while True:
        lab, info = generate(N, h, phases, overlap_steps=steps, **kw)
        n_builds += 1
        if over is not None and (lab is None or _misses_loading(info)):
            lab, info, share_o, k_o = over
            log(f"  !! with less overlap the loading is missed: the build with an overlap of up to {k_o} voxel"
                f"{'s' if k_o > 1 else ''} is kept, {share_o:.3f} % of its particle voxels in two particles - above the "
                f"{lim:g} % allowed (the check reports it)")
            info["overlap_over_share"] = {"share_pct": share_o, "max_pct": lim, "max_vox": k_o}
            steps = {"max_vox": k_o}
            k = k_o
            break
        if lab is None:
            # (keep_sizes "core") this try fell short of the loading: with less overlap, and without any, the
            # caller packs again with less content (_generate_kept)
            if steps is None:
                return None, info
            k = int(steps.get("max_vox") or 1)
            log(f"  !! with an overlap of up to {k} voxel{'s' if k > 1 else ''} the loading is not reached: built "
                + (f"again with up to {k - 1} voxel{'s' if k > 2 else ''}" if k > 1 else "again without overlap"))
            steps = dict(steps, max_vox=k - 1) if k > 1 else None
            continue
        k = int(info.get("overlap_vox") or 0)
        if steps is None or k == 0:
            break
        oc = overlap_check(lab.shape, h, info, phases, film=kw.get("nz") is not None)
        share = 100.0 * float(oc["of_particles"])
        builds.append({"max_vox": k, "share_pct": share})
        if share <= lim:
            log(f"  {share:.3f} % of the particle voxels lie in two particles: within the {lim:g} % allowed")
            break
        if not _misses_loading(info):
            over = (lab, info, share, k)
            s0 = info.get("scale_no_overlap")
            if k == 1 and s0 is not None and s0 ** 3 < 0.97:
                # without overlap this packing stopped at s0 of the size: built again without it the particles would
                # be shrunk by 1 - s0^3 of their volume, more than the loading may lose - the build is kept at once
                # (a 30 µm box of 11,633 irregular grains: 3 h of packing again to end the same way)
                log(f"  !! {share:.3f} % of the particle voxels lie in two particles at an overlap of 1 voxel, more than "
                    f"the {lim:g} % allowed; without overlap the packing stopped at {s0:.3f} of the size ({100 * (1 - s0 ** 3):.1f} % "
                    f"of the volume short), so this build is kept (the check reports its share)")
                info["overlap_over_share"] = {"share_pct": share, "max_pct": lim, "max_vox": k, "scale_no_overlap": s0}
                break
        if k > 1:
            log(f"  !! {share:.3f} % of the particle voxels lie in two particles, more than the {lim:g} % allowed: "
                f"built again with an overlap of up to {k - 1} voxel{'s' if k > 2 else ''}")
            steps = dict(steps, max_vox=k - 1)
        else:
            log(f"  !! {share:.3f} % of the particle voxels lie in two particles at an overlap of 1 voxel, more than "
                f"the {lim:g} % allowed: built again without overlap (as with progressive overlap off)")
            steps = None
    info["overlap_limit"] = {"max_pct": lim, "auto": overlap_steps.get("auto"), "builds": builds, "n_builds": n_builds,
                             "without_overlap": steps is None or (n_builds > 1 and k == 0)}
    if isinstance(info.get("overlap_steps"), dict):
        info["overlap_steps"]["max_pct"] = lim
    if n_builds > 1:
        info["seconds"] = time.time() - t0
    return lab, info


def generate(N, h, phases, seed=0, log=print, should_stop=None, contacts="apart",
             want_contact_faces=False, nz=None, skin=0, shear=None, dispersion=None, gap_vox=SEP_APART,
             overlap_steps=None, keep_sizes=True):
    """Build one realisation.

    `phases` items: shape, size_um, dist, vf, orientation {mode, spread_deg},
    overlap (bool), gap_frac. Returns (labels uint8 with 0 = matrix and i+1 =
    phase i, info dict).

    nz: a film of nz voxels in z (x and y stay periodic, N voxels each). Every
    particle then lies wholly inside 0 <= z <= nz h - none is cut by the
    faces or wraps through them. The packings run in a box whose z period
    exceeds the film by more than the largest particle, with walls at the two
    faces; RSA rejects a position that crosses a face.

    shear: spheres only (not a film) - a function (centres µm, radii µm,
    phase of each, box µm) -> (centres, info) that shears the packing in the
    resin (pipeline.shear_packing); the spheres are drawn where the flow
    leaves them, kept apart as the packing keeps them.

    dispersion: how evenly the particles fill the box (spec rve.dispersion):
    None or mode 'uniform' as always; 'region' - particles only in a slab
    (_generate_region); 'gradient', 'clusters' - a relative density
    (dispersion_field) that biases the initial positions, the RSA and the
    Monte-Carlo moves; info['dispersion'] reports what was realised.

    gap_vox: the surface gap, in voxels, that contacts="apart" keeps between
    particles wherever the loading allows.

    overlap_steps: {"tries", "max_vox"[, "max_pct"]} or None - progressive
    overlap. A loading the packing cannot reach with no overlap is packed
    again with an overlap of 1 voxel allowed, then 2, ... (escalate_overlap)
    instead of drawing every particle smaller; info["overlap_vox"] is the
    overlap the structure needed (0: none). max_pct: the largest share of the
    particle voxels that may lie in two particles (_generate_share_limited).

    skin: voxels of matrix kept at each face of a film. A particle that
    touches a face touches the electrode plate there, through a contact whose
    area is set by the voxel size: on one 40 vol% film, 0.6 % of the face
    voxels in particles raised the through-thickness k by 25 %, and the
    contact vanished (with the excess) on a 1.5x finer grid. The film is
    built inside the skin and padded with matrix, for every packing route.

    keep_sizes: True - a loading that does not pack without overlap is packed again with less content and the
    sizes entered (_generate_kept); "core" - one packing that returns (None, {"short_scale": s}) when it falls
    short; False - the particles are drawn smaller instead (as up to 5.6.6).
    """
    if keep_sizes is True:
        return _generate_kept(N, h, phases, seed=seed, log=log, should_stop=should_stop, contacts=contacts,
                              want_contact_faces=want_contact_faces, nz=nz, skin=skin, shear=shear,
                              dispersion=dispersion, gap_vox=gap_vox, overlap_steps=overlap_steps)
    if overlap_steps and overlap_steps.get("max_pct") is not None:
        return _generate_share_limited(N, h, phases, overlap_steps, seed=seed, log=log, should_stop=should_stop,
                                       contacts=contacts, want_contact_faces=want_contact_faces, nz=nz, skin=skin,
                                       shear=shear, dispersion=dispersion, gap_vox=gap_vox, keep_sizes=keep_sizes)
    if (dispersion or {}).get("mode", "uniform") == "uniform":
        dispersion = None
    if nz is None and any(ph.get("section") for ph in phases):
        return _generate_sections(N, h, phases, seed=seed, log=log, should_stop=should_stop, contacts=contacts,
                                  want_contact_faces=want_contact_faces, gap_vox=gap_vox, overlap_steps=overlap_steps)
    if dispersion is not None and dispersion["mode"] == "region" and nz is None:
        return _generate_region(N, h, phases, dispersion, seed=seed, log=log, should_stop=should_stop,
                                contacts=contacts, want_contact_faces=want_contact_faces, gap_vox=gap_vox,
                                overlap_steps=overlap_steps, keep_sizes=keep_sizes)
    if nz is not None and skin and int(nz) - 2 * int(skin) >= 2:
        ks = int(skin)
        inner = int(nz) - 2 * ks
        grow = float(nz) / inner                       # the fractions refer to the whole film
        lab, info = generate(N, h, [dict(ph, vf=float(ph["vf"]) * grow) for ph in phases], seed=seed,
                             log=log, should_stop=should_stop, contacts=contacts,
                             want_contact_faces=want_contact_faces, nz=inner, skin=0, dispersion=dispersion,
                             gap_vox=gap_vox, overlap_steps=overlap_steps, keep_sizes=keep_sizes)
        if lab is None:
            return None, info                      # short: packed again by the caller (_generate_kept)
        pad = ((0, 0), (0, 0), (ks, ks))
        lab = np.pad(lab, pad)
        if info.get("contact_mask") is not None:
            cm = info["contact_mask"]
            info["contact_mask"] = np.pad(cm, pad + ((0, 0),) * (cm.ndim - 3))
        parts = info.get("particles")
        if parts is not None and len(parts["centers"]):
            parts["centers"] = parts["centers"] + np.array([0.0, 0.0, ks * h])
        for pi in info["phases"]:
            for k in ("vf_target", "vf_voxel"):
                if k in pi:
                    pi[k] = float(pi[k]) / grow
        info["nz"], info["T_um"], info["skin_um"] = int(nz), int(nz) * h, ks * h
        log(f"  matrix skin of {ks} voxel(s) ({ks * h:.3g} µm) at each face of the film")
        return lab, info
    t0 = time.time()
    L = N * h
    film = nz is not None
    nz = int(nz) if film else N
    T = nz * h                           # film thickness (= L for a cube)
    V = L * L * T
    rng = np.random.default_rng(seed)
    shape = (N, N, nz)
    nvox = N * N * nz
    rho, rho_info = (None, None)
    if dispersion is not None and dispersion["mode"] in ("gradient", "clusters"):
        rho, rho_info = dispersion_field(dispersion, L, T, film=film, seed=seed)
        if rho_info["mode"] == "gradient":
            log(f"  graded dispersion along {rho_info['axis']}: {rho_info['ratio']:.3g} x as many particles at the "
                f"end of the axis as at its start")
        else:
            log(f"  clustered dispersion: {rho_info['n_clusters']} clusters of {rho_info['cluster_d_um']:.4g} µm "
                f"({100 * rho_info['cluster_vol']:.1f} % of the box) hold {100 * rho_info['share']:.0f} % of the "
                f"particles")
    rho_arr, rho_max = _rho_args(rho)
    box = np.array([L, L, T])
    owner = np.zeros(shape, np.int32)
    nph = len(phases)
    overlap_of, net_of, sep1_of = _phase_arrays(phases, contacts)
    target = np.array([int(round(ph["vf"] * nvox)) for ph in phases] + [0], np.int64)
    count = np.zeros(nph + 1, np.int64)
    n_placed = np.zeros(nph + 1, np.int64)
    jammed = np.zeros(nph + 1, np.bool_)
    sep = float(gap_vox) if contacts == "apart" else 0.0          # voxels
    info = {"route": None, "phases": [dict() for _ in phases], "contacts_mode": contacts, "gap_vox": sep,
            "overlap_vox": 0, "overlap_steps": dict(overlap_steps) if overlap_steps else None}
    ov_k = 0                                  # the overlap the packing needed, in voxels
    nominal, planes, nfaces, poly_meta = phase_templates(phases, rng, V=V)
    info["poly_meta"] = poly_meta

    part_idx = [i for i, ph in enumerate(phases) if ph["shape"] != G.NETWORK and target[i] > 0]
    mean_vol = {i: _mean_volume(phases[i], nominal[i], poly_meta, 4000, 400) for i in part_idx}
    cap = 2 + sum(int(3.0 * phases[i]["vf"] * V / mean_vol[i]) + 64 for i in part_idx)
    phase_of = np.full(cap + nph + 16, -1, np.int32)
    pid = 1
    conflicts = 0

    parts = {"codes": [], "P": [], "R": [], "centers": [], "phase": []}

    def keep(codes, Ps, Rs, cen, pha):
        parts["codes"].append(np.asarray(codes, np.int64))
        parts["P"].append(np.asarray(Ps, float))
        parts["R"].append(np.asarray(Rs, float))
        parts["centers"].append(np.asarray(cen, float))
        parts["phase"].append(np.asarray(pha, np.int64))

    def buffer_for(Ps, codes):
        ext = max(2.0 * SH.circumradius(int(c), P) for c, P in zip(codes, Ps)) if len(codes) else h
        return np.empty(int(math.ceil(ext / h) + 4) ** 3, np.int64)

    sphere_route = (bool(part_idx) and all(phases[i]["shape"] == "sphere" and not phases[i].get("overlap")
                                           for i in part_idx))
    if sphere_route:
        info["route"] = "growth with overlap relaxation + Monte-Carlo (spheres)"
        diam, ph_of, d_ex = [], [], []
        for i in part_idx:
            ph = phases[i]
            d0 = float(ph["size_um"]["d"])
            n = max(1, int(round(ph["vf"] * V / mean_vol[i])))
            target_v = ph["vf"] * V
            s = G.sample_scales(2 * n + 64, ph.get("dist"), rng)
            while np.sum(math.pi * (d0 * s) ** 3 / 6.0) < target_v:
                s = np.concatenate([s, G.sample_scales(n + 64, ph.get("dist"), rng)])
            s = s[:max(1, _count_to_volume(math.pi * (d0 * s) ** 3 / 6.0, target_v))]
            s *= (target_v / np.sum(math.pi * (d0 * s) ** 3 / 6.0)) ** (1.0 / 3.0)
            d = d0 * s
            gap = float(ph.get("gap_frac", 0.0) or 0.0) * d
            if contacts == "separate":
                gap = np.maximum(gap, 0.5 * h)
            diam.append(d)
            ph_of.append(np.full(len(d), i))
            d_ex.append(d + gap)
        diam = np.concatenate(diam)
        ph_arr = np.concatenate(ph_of).astype(np.int64)
        d_base = np.concatenate(d_ex)
        n = len(diam)
        if film:
            # A film may hold only two or three particles across its
            # thickness. The film, not the size distribution, then sets the
            # largest size: a particle the film cannot hold (with its own gap)
            # is made as thick as the film allows, and the others of its phase
            # grow slightly so that the phase keeps its volume fraction.
            room = T - (d_base - diam)
            over = diam > room
            if over.all() and float(np.min(diam / room)) <= FILM_FIT:
                # every particle a little thicker than the film - equal spheres as thick as it (a monolayer), made
                # 0.2 % larger by the count that sets the volume: up to 5.13.0 "particles of 10.02 um do not fit in
                # a film of 10 um" - more particles of the phase instead, each as thick as the film allows
                d_new, ph_new, db_new = [], [], []
                for i in np.unique(ph_arr):
                    m = ph_arr == i
                    r_i = float(room[m].min())
                    v_i = float(np.sum(diam[m] ** 3))
                    k_i = max(int(math.ceil(v_i / r_i ** 3 * (1.0 - 1e-12))), int(m.sum()))
                    d_i = (v_i / k_i) ** (1.0 / 3.0)
                    d_new.append(np.full(k_i, d_i))
                    ph_new.append(np.full(k_i, i))
                    db_new.append(np.full(k_i, d_i + float(np.max(d_base[m] - diam[m]))))
                log(f"  the particles are {100 * (float(np.max(diam / room)) - 1):.2f} % thicker than the {T:.4g} µm "
                    f"film holds: {sum(len(x) for x in d_new) - n} more of them, each as thick as the film")
                diam, ph_arr, d_base = np.concatenate(d_new), np.concatenate(ph_new).astype(np.int64), np.concatenate(db_new)
                n = len(diam)
                room = T - (d_base - diam)
                over = diam > room * (1.0 + 1e-12)
            if over.all():
                raise ValueError(f"particles of {float(diam.min()):.4g} µm do not fit in a film of {T:.4g} µm")
            if over.any():
                d_new = diam.copy()
                for i in np.unique(ph_arr[over]):
                    m = ph_arr == i
                    v_want = float(np.sum(diam[m] ** 3))
                    d_i = np.minimum(diam[m], room[m])
                    for _ in range(50):
                        free = d_i < room[m] * (1.0 - 1e-12)
                        rest = v_want - float(np.sum(d_i[~free] ** 3))
                        if not free.any() or rest <= 0.0:
                            break
                        d_i[free] = np.minimum(d_i[free] * (rest / float(np.sum(d_i[free] ** 3))) ** (1.0 / 3.0),
                                               room[m][free])
                        if abs(float(np.sum(d_i ** 3)) / v_want - 1.0) < 1e-9:
                            break
                    d_new[m] = d_i
                log(f"  {int(over.sum())} of {n} particles are larger than the {T:.4g} µm film can hold; they are drawn "
                    f"{float(room[over].min()):.4g} µm across, the others of their phase slightly larger to keep the fraction")
                d_base = d_base - diam + d_new
                diam = d_new
        if contacts == "apart":
            # an uneven dispersion: the gap that fits where the particles are
            # densest (the box volume over the peak of the density)
            g_sep = apart_gap(math.pi / 6.0 * diam ** 3, d_base - diam, h, V / (float(rho.max()) if rho is not None
                                                                              else 1.0), "sphere", sep)
            d_excl = diam + g_sep
            g_med = float(np.median(g_sep)) / h
            if g_med < sep - 1e-6:
                log(f"  a {sep:g}-voxel gap between all particles does not fit at this loading; "
                    f"particles kept {g_med:.2f} voxels apart where the packing allows")
            else:
                log(f"  particles kept {sep:g} voxels apart (gap between particles)")
        else:
            d_excl = d_base.copy()
        # Growth with overlap relaxation, run by the compiled clump engine with
        # one sphere per clump. Measured against the vectorised force-biased
        # loop of v3 on 250 spheres: 60 % in 3.5 s instead of 21 s, and 0.997 of
        # the size at 64 % (random close packing) instead of 0.971.
        log(f"  packing {n:,} spherical particles (growth with overlap relaxation)")
        # a film packs in a z period longer than the film by more than a
        # particle, with walls at the faces: nothing meets through the period
        Lz_pack = T + 1.5 * float(d_excl.max()) if film else T
        Wt = T if film else 0.0
        if film:
            # the separation gap is wanted, not required: a particle as thick
            # as the film keeps what gap the film leaves it
            d_excl = np.minimum(d_excl, T)
            Lz_pack = T + 1.5 * float(d_excl.max())
        if rho is not None:
            C0 = sample_positions(n, rho, L, T, rng)
            if film:
                C0[:, 2] = np.clip(C0[:, 2], 0.5 * d_excl, T - 0.5 * d_excl)
        else:
            C0 = rng.random((n, 3)) * box
            if film:
                C0[:, 2] = 0.5 * d_excl + rng.random(n) * (T - d_excl)
        staged = None
        restarts = 0 if any(phases[i].get("_no_restarts") for i in part_idx) else RESTARTS
        # near random close packing (JAM_FIRST of the Farr-Groot value of the spheres drawn) or packed again after
        # the jamming protocol finished the first packing: straight to it - the growth stops below it and its
        # creeping steps would be spent in vain
        jam_now = False
        if JAM_FIRE and rho is None:
            jam_now = any(phases[i].get("_jam_first") for i in part_idx)
            if not jam_now:
                from .solvers.viscosity import rcp_farr_groot
                phi_x = float(np.sum(math.pi / 6.0 * d_excl ** 3)) / V
                rcp_x = float(rcp_farr_groot(d_excl))
                jam_now = phi_x >= (JAM_FIRST_FILM if film else JAM_FIRST) * rcp_x
                if jam_now:
                    log(f"  {n:,} spheres at {100 * phi_x:.1f} vol%, {100 * phi_x / rcp_x:.0f} % of their random close "
                        f"packing ({100 * rcp_x:.1f} vol%, Farr-Groot): packed by the jamming protocol")
        if rho is not None:
            # An uneven dispersion. The growth's overlap relaxation has no
            # reason to keep particles where they were put and evens them out
            # (a 4x gradient came out flat). Start at half size from centres
            # drawn from the density, push the few overlaps apart (a local
            # motion) and compress by Monte-Carlo moves biased by the density.
            g0 = 0.5
            pos, _, worst = separate_spheres(np.ascontiguousarray(C0, float), 0.5 * g0 * d_excl, float(L),
                                             float(Lz_pack), float(Wt))
            # the crowding a sphere feels averaged over its radius (density_weight)
            blur = True
            # at most 300 rounds: near the dense end the biased compression only
            # creeps (a 3x gradient at 35 vol% crept from 0.85 to 0.97 of the
            # size); the growth below finishes it
            pos, scale = mc_compress(pos, d_excl, L, 0.999 * g0 / (1.0 + max(worst, 0.0)), rng, max_iter=300,
                                     log=log, should_stop=should_stop, Lz=Lz_pack, Wt=Wt, rho=rho, rho_blur=blur)
            log(f"  Monte-Carlo compression biased by the dispersion: size scale {scale:.4f}")
            if scale < 1.0:
                # the rest of the size by the growth with overlap relaxation,
                # the particles still kept apart: from here its moves are small
                # against the box and keep the profile (it is the growth from
                # half size that evens it out); the gap is given up below only
                # where it does not fit, as for an even packing
                s0 = scale
                pos, _, scale = clump_pack(float(L), np.ascontiguousarray(pos), np.tile(np.eye(3), (n, 1, 1)),
                                           d_excl.copy(), np.zeros(n, np.int64),
                                           [(np.zeros((1, 3)), np.array([0.5]))], np.zeros(n), ph_arr,
                                           overlap_of.astype(np.int64), np.full(n, -1, np.int64), np.full(n, 0.5),
                                           log=log, should_stop=should_stop, tol=1e-3, Lz=Lz_pack, Wt=Wt,
                                           g0=0.999 * s0)
                log(f"  growth with overlap relaxation from size scale {s0:.4f}: {scale:.4f}")
        elif jam_now:
            pos, scale = jam_spheres(d_excl, float(L), float(Lz_pack), float(Wt), rng, log=log, should_stop=should_stop)
            info["jam_used"] = True
            info["route"] = "jamming by energy minimisation (O'Hern protocol, FIRE) + Monte-Carlo (spheres)"
        else:
            if STAGED_RATIO:
                staged = pack_by_size(float(L), C0, d_excl, ph_arr, overlap_of.astype(np.int64), T if film else None,
                                      Lz_pack, Wt, rng, log=log, should_stop=should_stop,
                                      creep=creep_for(CREEP, overlap_steps))
            if staged is not None and staged[1] >= 1.0:
                pos, scale = staged
            else:
                pos, _, scale = clump_pack(float(L), C0 if staged is None else staged[0], np.tile(np.eye(3), (n, 1, 1)),
                                           d_excl.copy(), np.zeros(n, np.int64), [(np.zeros((1, 3)), np.array([0.5]))],
                                           np.zeros(n), ph_arr, overlap_of.astype(np.int64), np.full(n, -1, np.int64),
                                           np.full(n, 0.5), log=log, should_stop=should_stop, tol=1e-3, Lz=Lz_pack, Wt=Wt,
                                           g0=0.55 if staged is None else 0.999 * staged[1],
                                           creep=creep_for(CREEP, overlap_steps))
        pos = np.ascontiguousarray(pos)
        if scale < 1.0 and contacts == "apart" and np.any(d_excl > d_base):
            # The separation gap does not fit at this loading. Keep the gap the
            # packing did reach (a uniform fraction of it) and let the rest
            # close: particles touch only where the target needs it.
            d_prev = scale * d_excl                    # clean at these sizes
            d_excl = np.maximum(d_base, d_prev)
            left = float(np.median((d_excl - diam) / h))
            log(f"  the {sep:g}-voxel separation does not fit at this loading (size scale {scale:.4f}); "
                f"median gap kept {max(left, 0.0):.2f} voxels, contacts allowed where needed")
            if np.all(d_excl > d_base):
                scale = 1.0
            else:
                pos, _, scale = clump_pack(float(L), pos, np.tile(np.eye(3), (n, 1, 1)), d_excl.copy(),
                                           np.zeros(n, np.int64), [(np.zeros((1, 3)), np.array([0.5]))],
                                           np.zeros(n), ph_arr, overlap_of.astype(np.int64),
                                           np.full(n, -1, np.int64), np.full(n, 0.5),
                                           log=log, should_stop=should_stop, tol=1e-3,
                                           Lz=Lz_pack, Wt=Wt, g0=0.999 * float(np.min(d_prev / d_excl)))
                pos = np.ascontiguousarray(pos)
        vox_steps = bool(overlap_steps) and int(overlap_steps.get("max_vox", 3) or 0) > 0
        if scale < 1.0 and rho is None and not jam_now and not (vox_steps and scale >= CREEP["g_min"]):
            s0 = scale
            # the relaxation leaves a tolerance's worth of overlap; start the
            # compression from a strictly overlap-free size (with progressive
            # overlap a packing this close is finished by it instead). The
            # overlap Auto compresses first too - equal spheres at 62 vol% that
            # crept to 0.984 reach full size without overlap - and grows in
            # place only what the compression leaves within GROW_PCT
            scale *= 0.999
            pos, scale = mc_compress(pos, d_excl, L, scale, rng, log=log, should_stop=should_stop,
                                     Lz=Lz_pack, Wt=Wt, rho=rho)
            log(f"  growth stopped at size scale {s0:.4f}; Monte-Carlo compression reached {scale:.4f}")
        if scale < 1.0 and rho is None and JAM_FIRE and not jam_now:
            # the growth stopped short of the size: the jamming protocol from random positions packs to random
            # close packing (jam_spheres) - kept where it reaches a larger size
            pos_j, s_j = jam_spheres(d_excl, float(L), float(Lz_pack), float(Wt), rng, g_floor=scale, log=log,
                                     should_stop=should_stop)
            info["jam_used"] = True
            if pos_j is not None and s_j > scale:
                pos, scale = np.ascontiguousarray(pos_j), float(s_j)
                info["route"] = "jamming by energy minimisation (O'Hern protocol, FIRE) + Monte-Carlo (spheres)"
        if scale < restart_below(overlap_steps) and rho is None and JAM_FIRE and restarts > 0:
            # fresh random starts of the jamming protocol (RESTARTS), while the loading lies below the random close
            # packing of the spheres drawn
            from .solvers.viscosity import rcp_farr_groot
            phi_x = float(np.sum(math.pi / 6.0 * d_excl ** 3)) / V
            rcp_x = float(rcp_farr_groot(d_excl))
            info["rcp"] = rcp_x
            if phi_x > rcp_x * (1.0 + RCP_RESTART_TOL):
                log(f"  {100 * phi_x:.1f} vol% of spheres lies above their random close packing ({100 * rcp_x:.1f} "
                    f"vol%, Farr-Groot): no arrangement without overlap holds it - no further starts")
            else:
                n_st = 1
                for k_ in range(restarts):
                    if should_stop is not None and should_stop():
                        raise InterruptedError
                    log(f"  a fresh random start ({k_ + 2} of up to {restarts + 1}): the packing stopped at size scale "
                        f"{scale:.4f}, {100 * phi_x * scale ** 3:.2f} of {100 * phi_x:.2f} vol%, "
                        + ("below" if phi_x <= rcp_x else "within 0.5 % of")
                        + f" the random close packing of these spheres ({100 * rcp_x:.1f} vol%)")
                    pos_j, s_j = jam_spheres(d_excl, float(L), float(Lz_pack), float(Wt), rng, g_floor=scale,
                                             log=log, should_stop=should_stop)
                    n_st += 1
                    gain = float(s_j) - scale if pos_j is not None else 0.0
                    if pos_j is not None and s_j > scale:
                        pos, scale = np.ascontiguousarray(pos_j), float(s_j)
                        info["jam_used"] = True
                        info["route"] = "jamming by energy minimisation (O'Hern protocol, FIRE) + Monte-Carlo (spheres)"
                    if scale >= 1.0 or gain < RESTART_GAIN * scale:
                        break
                info["starts"] = n_st
        grown_ip = None
        if scale < 1.0 and overlap_steps and overlap_steps.get("grow_pct"):
            scale, grown_ip = grow_in_place(scale, overlap_steps, log)
            if grown_ip is not None:
                info["grown_in_place"] = grown_ip
        if scale < 1.0 and vox_steps:
            # progressive overlap: the exclusion diameters k voxels smaller,
            # so that two spheres may overlap by up to k voxels
            d_ex0, pos0_, sc0 = d_excl.copy(), pos.copy(), scale

            def pack_k(k, t):
                d_k = np.maximum(d_ex0 - k * h, 0.5 * diam)
                # every try from the best state so far (a fresh random start
                # was a whole packing again, minutes to hours for a large
                # RVE); a later try with the centres jittered by a tenth of
                # their size, from a size that is clean for it
                p0, g = pos0_, 0.999 * sc0 * float(np.min(d_ex0 / d_k))
                if t > 0:
                    p0 = pos0_ + rng.normal(0.0, 0.1, pos0_.shape) * d_k[:, None]
                    p0[:, :2] = np.mod(p0[:, :2], L)
                    p0[:, 2] = (np.clip(p0[:, 2], 0.5 * d_k, T - 0.5 * d_k) if film else np.mod(p0[:, 2], Lz_pack))
                    g = 0.9 * g
                p, _, s_ = clump_pack(float(L), np.ascontiguousarray(p0, float), np.tile(np.eye(3), (n, 1, 1)),
                                      d_k.copy(), np.zeros(n, np.int64), [(np.zeros((1, 3)), np.array([0.5]))],
                                      np.zeros(n), ph_arr, overlap_of.astype(np.int64), np.full(n, -1, np.int64),
                                      np.full(n, 0.5), log=log, should_stop=should_stop, tol=1e-3, Lz=Lz_pack,
                                      Wt=Wt, g0=min(max(g, 0.05), 0.999), creep=CREEP)
                p = np.ascontiguousarray(p)
                if s_ < 1.0 and rho is None:
                    p, s_ = mc_compress(p, d_k, L, 0.999 * s_, rng, should_stop=should_stop, Lz=Lz_pack, Wt=Wt)
                return (np.ascontiguousarray(p), d_k), float(s_)

            st_, sc_, k_ = escalate_overlap(pack_k, scale, overlap_steps, log=log, should_stop=should_stop)
            if st_ is not None:
                pos, d_excl = st_
                scale, ov_k = sc_, k_
                log(f"  particles may overlap by up to {k_} voxel{'s' if k_ > 1 else ''} ({k_ * h:.3g} µm): "
                    + ("the target loading is reached" if scale >= 1.0
                       else f"the closest the packing came (size scale {scale:.4f})"))
        if scale < 1.0 and keep_sizes == "core":
            # packed again with less content and the sizes entered (_generate_kept)
            info["short_scale"] = scale
            info["n_packed"] = int(n)
            return None, info
        if scale < 1.0:
            log(f"  !! the target packing fraction was not reached; packing stopped at a size scale of {scale:.3f}")
            diam *= scale
            d_excl *= scale
        if grown_ip is None:
            pos, left, worst = separate_spheres(pos, 0.5 * d_excl, float(L), float(Lz_pack), float(Wt))
            if worst > 1e-3:
                log(f"  !! {left} sphere pairs still overlap after the separation (up to {100 * worst:.2f} % of the "
                    f"contact distance); the spheres are drawn smaller by that much so that none overlaps")
            wide = jam_now and float(diam.max()) >= STAGED_RATIO * float(diam.min())
            sweeps = int(min(MC_SWEEPS_MAX, max(200, MC_SWEEP_MOVES * (STAGED_SWEEPS if (staged is not None or wide)
                                                                       else 1.0) / n)))
            sweeps = max(sweeps, _sphere_sweeps(d_excl, V, wide or staged is not None))
            if rho is not None:
                # an uneven dispersion settles into its profile by the biased moves
                # (with jumps across the box): more sweeps where they are cheap
                sweeps = int(min(20000, max(sweeps, 1.0e7 / n)))
            if rho is not None:
                phi_x = float(np.sum(math.pi / 6.0 * d_excl ** 3)) / V
                rho_arr, rho_max = _rho_args(density_weight(rho, phi_x, 0.5 * float(np.mean(d_excl)), box, film))
            rate = mc_sweeps(pos, 0.5 * d_excl, float(L), sweeps, 0.05 * float(d_excl.min()),
                              int(rng.integers(1 << 30)), float(Lz_pack), float(Wt), rho_arr, rho_max,
                              0.1 if rho is not None else 0.0)
            log(f"  Monte-Carlo equilibration: {sweeps} sweeps (acceptance {100*rate:.0f} %)")
        else:
            # grown in place: the packing the relaxation left (random, as packed); an equilibration or a separation
            # would push the grown particles apart again
            log("  (grown in place: no separation and no Monte-Carlo equilibration at the full size)")
        if shear is not None and not film and grown_ip is not None:
            log("  (grown in place: the arrangement after shear flow is not applied - it would push the grown "
                "particles apart again)")
        if shear is not None and not film and grown_ip is None:
            # the arrangement the flow leaves: the packing sheared in the resin
            # as it was packed - each sphere with half the packing's gap around
            # it, so that the flow arranges the spheres as they are drawn and
            # only the last contact overlaps are pushed out afterwards
            pos0 = np.mod(pos, float(L))
            pos, sh = shear(pos0, 0.5 * d_excl, ph_arr, float(L))
            pos = np.ascontiguousarray(np.mod(pos, float(L)), float)
            p_sh = pos.copy()
            fd, nd = fabric(pos, 0.5 * d_excl, float(L))          # as the flow left them
            # the packing's gap restored by the least motion: every pair closer
            # than it pushed apart along its centre line (a regrowth from a
            # smaller size would rearrange the packing)
            pos, left, worst = separate_spheres(pos, 0.5 * d_excl, float(L), float(Lz_pack), float(Wt), max_iter=4000)
            if left:
                log(f"  {left} sphere pairs keep less than the packing's gap after the shear (up to "
                    f"{100 * worst:.2f} % of their distance)")
            dmov = pos - p_sh
            dmov -= float(L) * np.round(dmov / float(L))
            sh["separation_um"] = float(np.mean(np.linalg.norm(dmov, axis=1)))
            # how the flow arranged the close pairs: the structure as drawn
            # (with the packing's gap) against the random packing it started from
            f0, n0 = fabric(pos0, 0.5 * d_excl, float(L))
            f1, n1 = fabric(pos, 0.5 * d_excl, float(L))
            sh["fabric"] = {"random": f0.tolist(), "flow": fd.tolist(), "sheared": f1.tolist(),
                            "pairs_per_sphere": [n0, nd, n1]}
            log(f"  close pairs (surfaces within 5 % of their radii) and their tilt <n_x n_z> - 0 when random, below 0 "
                f"when the flow presses pairs along its compression axis: random packing {n0:.2f} per sphere, "
                f"{f0[0, 2]:+.3f}; as the flow left them {nd:.2f}, {fd[0, 2]:+.3f}; drawn {n1:.2f}, {f1[0, 2]:+.3f}")
            info["sheared"] = sh
            info["route"] += (f", then sheared in the resin to a strain of {sh['strain']:.3g} (particle dynamics: "
                              f"flow x, gradient z)")
            log(f"  kept apart again by the packing's gap: the spheres moved {sh['separation_um']:.3g} µm on average "
                f"({sh['separation_um'] / h:.2f} voxels)")
        info["pack_scale"] = scale
        codes = np.zeros(n, np.int64)
        Rs = np.tile(np.eye(3), (n, 1, 1))
        buf = np.empty((int(math.ceil(diam.max() / h)) + 6) ** 3, np.int64)
        want = float(sum(target[i] for i in part_idx))
        # the radius correction below may grow the spheres only until two of
        # them would touch: never into each other
        f = None
        # grown in place: the radii may reach the full size through the overlap the growth left
        slack_g = (grown_ip["depth_pct"] / 100.0 * float(diam.max())) if grown_ip is not None else 0.0
        while True:
            f_cap = contact_ratio(pos, 0.5 * diam, float(L), float(Lz_pack), slack=ov_k * h + slack_g) * (1.0 - 1e-9)
            f = min(1.0, f_cap) if f is None else min(max(f, min(1.0, f_cap)), f_cap)
            # A sphere a few voxels across rasterises to less than its analytic
            # volume; scale the radius until the voxel fraction (what the solvers
            # see) matches the target.
            for it in range(8):
                owner[owner >= pid] = 0
                Ps = np.zeros((n, 6))
                Ps[:, 0] = 0.5 * diam * f
                _, conf = raster_all(owner, phase_of, overlap_of, net_of, float(h), codes, pos, Rs, Ps,
                                     planes, nfaces, np.zeros(n), ph_arr, pid, buf, film)
                got = float(np.count_nonzero(owner >= pid))
                if want <= 0 or abs(got / want - 1.0) < 0.002:
                    break
                f *= (want / max(got, 1.0)) ** (1.0 / 3.0)
                # when the packing fell short, growing the radii to make up the
                # fraction would push the spheres into each other: only the
                # discretisation correction is allowed then
                f = min(max(f, 0.75), 1.35 if scale >= 1.0 else 1.0, max(f_cap, 0.75))
            # overlapping spheres share voxels, so the loading in voxels comes
            # out short of the packed one: one voxel more of overlap lets the
            # radii make it up (the positions stay; they are clean for it)
            if (ov_k and overlap_steps and want > 0 and got < 0.998 * want
                    and ov_k < int(overlap_steps.get("max_vox") or 3)):
                ov_k += 1
                log(f"  the shared voxels leave the loading {100 * (1 - got / want):.2f} % short: overlap up to "
                    f"{ov_k} voxels for the radii to make it up")
                continue
            break
        conflicts = int(conf)
        info["radius_factor"] = f
        if want > 0 and got < 0.998 * want and f >= f_cap * (1.0 - 1e-6) and f_cap < 1.349:
            log(f"  !! the voxel fraction is {100 * (1 - got / want):.2f} % short of the target: growing the radii "
                f"to make it up would push touching spheres into each other (a finer voxel size closes it)")
        if f >= 1.349 or f <= 0.751:
            log(f"  !! the voxel volume fraction could not be matched (radius factor {f:.3f}); "
                f"the voxel size is too coarse for these particles")
        for m in range(n):
            n_placed[ph_arr[m]] += 1
        keep(codes, Ps, Rs, pos, ph_arr)
        pid += n
    elif part_idx:
        # ---- 1. voxel RSA ---------------------------------------------------
        info["route"] = "voxel random sequential addition (arbitrary shapes)"
        rounds = 0
        remaining = {i: True for i in part_idx}
        phi_solid = float(sum(target[i] for i in part_idx if not phases[i].get("overlap"))) / float(nvox)
        dense_first = DENSE_FIRST_PHI is not None and rho is None and phi_solid >= DENSE_FIRST_PHI
        if dense_first:
            # far beyond what a random placement reaches: straight to the dense packing (DENSE_FIRST_PHI)
            log(f"  {100 * phi_solid:.1f} vol% of non-spherical particles: beyond the reach of random placement "
                f"(it jams near 40-46 vol%), packed densely at once")
            remaining = {}
        rsa_parts = {"codes": [], "P": [], "R": [], "centers": [], "phase": []}
        rsa_ov = 0
        carry = {}                        # per phase: the particles drawn and not yet placed (P, R)

        def may_mix():
            """Whether this packing can be mixed: not beside networks drawn on the voxels, nor in an uneven dispersion, whose
            places are meant; a phase whose particles may overlap keeps its places (its necks) and the others move around it."""
            return (rho is None and not any(p_["shape"] == G.NETWORK for p_ in phases)
                    and not any(p_.get("_no_mixing") for p_ in phases)
                    and any(not phases[i_].get("overlap") for i_ in part_idx))

        def mix(codes_, P_, R_, C_, ph_, rot_, gap_, Lz_, drawn_=None):
            """equilibrate.equilibrate for the particles of this generation. Returns (centres, orientations, sizes of P_'s)."""
            from . import equilibrate as EQ
            vol_ = np.array([SH.volume(int(c_), p_, poly_meta) for c_, p_ in zip(codes_, P_)])
            mob = np.array([not phases[int(q_)].get("overlap") for q_ in ph_])
            ext = np.array([_flatness(int(c_), p_) for c_, p_ in zip(codes_, P_)])
            C2_, R2_, inf = EQ.equilibrate(C_, R_, codes_, P_, poly_meta, rot_, float(L), float(Lz_), float(T) if film else 0.0, gap=gap_, mobile=mob,
                                           cone=(np.asarray(rot_) == 0) & (ext >= POLY_FLAT), cone_deg=ELL_CONE, volumes=vol_, rng=rng, log=log,
                                           should_stop=should_stop, drawn=drawn_)
            size_ = inf.pop("_size")
            info["equilibration"] = inf
            return C2_, R2_, size_

        def rsa_round(label, inset_test=0.0, gap_on=True):
            """One RSA round for the phases still short: the particles drawn and
            not yet placed, and new ones drawn for the rest of the deficit,
            largest first - all of them placed. Up to 5.6.6 a round drew 30 %
            more than the deficit and stopped at the loading, so the smallest
            particles of every round were dropped: log-normal sizes of CV 0.34
            came out with CV 0.15-0.20 and a number mean 9-50 % high
            (spheroids, cylinders, cuboids, irregular polyhedra at 20 vol%).
            The particles drawn now make up the deficit's volume (the first of
            a sample, as the clump relaxation draws them), so the sizes placed
            are the distribution's. A particle that does not fit is not
            replaced by a new draw (which would favour the small ones that fit)
            but tried again in the next round - with overlap allowed in the
            overlap steps - and a round of such particles tries every one of
            them rather than stopping after 25 failures in a row: the first
            round stops there and left the smaller particles behind it untried
            (irregular grains at 60 vol% stalled at 55.6 % and went to the
            clump relaxation)."""
            nonlocal pid, phase_of
            cl, Pl, Rl, gl, phl = [], [], [], [], []
            tgt_round = target.copy()
            retry = False
            for i in list(remaining):
                ph = phases[i]
                code_i = nominal[i]["code"]
                deficit = max(target[i] - count[i], 0) * h ** 3
                if ph.get("overlap"):
                    # particles that may overlap their own phase fall partly on it: a new one adds on average (1 - its
                    # fraction) of its volume, so that much more is drawn (overlapping spheres asked at 95 vol% crept
                    # by 0.1 % a round and stopped at 93.8)
                    deficit /= max(1.0 - float(count[i]) / nvox, 0.05)
                cP, cR = carry.pop(i, (None, None))
                have = 0.0
                if cP is not None and len(cP):
                    retry = True
                    have = float(sum(SH.volume(code_i, P, poly_meta) for P in cP))
                rest = deficit - have
                if cP is None or rest > 0.5 * mean_vol[i]:
                    # new particles for the deficit the carried ones leave
                    n = int(math.ceil(rest / mean_vol[i])) + 1
                    Ps, Rs, s = _draw(ph, nominal[i], 2 * n + 16, rng, poly_meta)
                    v = np.array([SH.volume(code_i, P, poly_meta) for P in Ps])
                    while v.sum() < rest:
                        P2, R2, _ = _draw(ph, nominal[i], n + 16, rng, poly_meta)
                        Ps, Rs = np.concatenate([Ps, P2]), np.concatenate([Rs, R2])
                        v = np.concatenate([v, [SH.volume(code_i, P, poly_meta) for P in P2]])
                    k = max(1, _count_to_volume(v, rest))
                    Ps, Rs = Ps[:k], Rs[:k]
                    if cP is not None and len(cP):
                        Ps, Rs = np.concatenate([cP, Ps]), np.concatenate([cR, Rs])
                else:
                    Ps, Rs = cP, cR
                n = len(Ps)
                v_all = float(sum(SH.volume(code_i, P, poly_meta) for P in Ps))
                # every particle drawn is placed (the loading follows from their volume); the target
                # stops a phase only beyond what they hold
                tgt_round[i] = max(target[i], count[i] + int(math.ceil(2.0 * v_all / h ** 3)) + 1)
                jammed[i] = False
                gap = float(ph.get("gap_frac", 0.0) or 0.0) * np.array(
                    [2.0 * SH.circumradius(code_i, P) for P in Ps])
                if sep > 0.0 and not ph.get("overlap"):
                    # the separation of contacts = "apart": a position is taken
                    # only with the particle grown by the gap free
                    gap = np.maximum(gap, sep * h)
                if not gap_on:
                    gap = np.zeros(n)
                cl.append(np.full(n, code_i))
                Pl.append(Ps)
                Rl.append(Rs)
                gl.append(gap)
                phl.append(np.full(n, i))
            codes = np.concatenate(cl).astype(np.int64)
            Ps = np.concatenate(Pl)
            Rs = np.ascontiguousarray(np.concatenate(Rl))
            gap = np.concatenate(gl)
            ph_arr = np.concatenate(phl).astype(np.int64)
            vol = np.array([SH.volume(int(c), P, poly_meta) for c, P in zip(codes, Ps)])
            order = np.argsort(-vol, kind="stable")
            codes, Ps, Rs, gap, ph_arr = codes[order], Ps[order], Rs[order], gap[order], ph_arr[order]
            buf = buffer_for(Ps, codes)
            need = pid + len(codes) + 8
            if need > len(phase_of):
                grown = np.full(int(need * 1.5), -1, np.int32)
                grown[:len(phase_of)] = phase_of
                phase_of = grown
            centers = np.zeros((len(codes), 3))
            placed_id = np.zeros(len(codes), np.int64)
            # the first round stops a phase after 25 failures in a row (the box is full); a round of carried
            # particles tries every one of them
            pid = _rsa(owner, phase_of, overlap_of, net_of, sep1_of, float(h), float(L), codes, Rs, Ps,
                       planes, nfaces, gap, ph_arr, tgt_round, count, n_placed, jammed, centers, placed_id,
                       pid, 400, (1 << 30) if retry else 25, int(rng.integers(1 << 30)), buf, film, rho_arr, rho_max,
                       4 * get_num_threads(), float(inset_test))
            ok = placed_id > 0
            for key, arr in (("codes", codes), ("P", Ps), ("R", Rs), ("centers", centers), ("phase", ph_arr)):
                rsa_parts[key].append(arr[ok])
            placed_now = np.bincount(ph_arr[ok], minlength=nph + 1)
            for i in list(remaining):
                left = (~ok) & (ph_arr == i)
                if left.any():
                    carry[i] = (Ps[left], Rs[left])
                # done within half a mean particle: another round would add a whole one
                if count[i] >= target[i] - 0.5 * mean_vol[i] / h ** 3:
                    del remaining[i]
                    carry.pop(i, None)
                elif placed_now[i] == 0 and retry:
                    # a round that places none of them: jammed
                    jammed[i] = True
                    del remaining[i]
                else:
                    jammed[i] = False
            log(f"  RSA {label}: " + ", ".join(
                f"{phases[i].get('name', i+1)} {100*count[i]/nvox:.2f}/{100*target[i]/nvox:.2f} %"
                for i in part_idx))

        def topup_overlap(thin=()):
            """A phase whose particles may overlap one another, placed beside other phases: where its particles
            overlap they share voxels, so its voxel fraction comes out short of the target unless more of them
            are placed (up to 5.7 the random placement stopped after 6 rounds and the clump relaxation drew only
            the target volume: Cu spheres at 45 vol% beside fused silica gave 43.3 % with 10 vol% of silica and
            31.9 % with 20). More are placed at random - overlapping only their own phase - until the voxels
            reach the target or two rounds in a row add less than 0.1 % of it (no room left). Returns {phase:
            reached fraction} for the phases it topped up.
            thin: phases that may not overlap but whose particles are thinner than a few voxels - drawn to the target
            volume by the clump relaxation, their voxels come out short (cylinders 0.1 µm across on a 0.05 µm grid:
            0.54 of 0.62 vol%); more of them are placed the same way, in the room the packing left."""
            ov = [i for i in part_idx if (phases[i].get("overlap") or i in thin) and count[i] < 0.995 * target[i]]
            if not ov:
                return {}
            log("  " + ", ".join(f"{phases[i].get('name', i + 1)} {100 * count[i] / nvox:.2f} of "
                                 f"{100 * target[i] / nvox:.2f} vol%" for i in ov)
                + (": overlapping particles share voxels" if any(phases[i].get("overlap") for i in ov) else "")
                + (", " if any(phases[i].get("overlap") for i in ov) and any(i in thin for i in ov) else ": ")
                + ("particles a few voxels thin lose voxels when drawn" if any(i in thin for i in ov) else "")
                + " - more are placed at random until the voxels reach the loading")
            remaining.clear()
            for i in ov:
                remaining[i] = True
                jammed[i] = False
            k_up, stall = 0, 0
            while remaining and k_up < 40 and stall < 2:
                if should_stop is not None and should_stop():
                    raise InterruptedError
                k_up += 1
                before = {i: int(count[i]) for i in ov}
                rsa_round(f"top-up, round {k_up}", gap_on=False)
                gain = max((count[i] - before[i]) / max(target[i], 1) for i in ov)
                stall = stall + 1 if gain < 1e-3 else 0
                for i in ov:
                    if count[i] < 0.995 * target[i] and i not in remaining and stall < 2:
                        remaining[i] = True                  # a round that placed few is not the end
                        jammed[i] = False
            for i in ov:
                carry.pop(i, None)
                jammed[i] = count[i] < 0.995 * target[i]
            return {int(i): float(count[i] / max(target[i], 1)) for i in ov}

        while remaining and rounds < 6:
            if should_stop is not None and should_stop():
                raise InterruptedError
            rounds += 1
            before_ = {i: int(count[i]) for i in remaining}
            rsa_round(f"round {rounds}")
            # far short and closing little of it: the clump relaxation packs it (irregular grains at 60 vol%: rounds
            # 3-6 added 1.2 % of the 17 % missing, a minute each on 256³)
            far = [i for i in before_ if count[i] < (1.0 - RSA_OVERLAP_SHORT) * target[i]]
            if (rounds >= 2 and far and len(far) == len([i for i in remaining if i in before_])
                    and all(count[i] - before_[i] < 0.1 * (target[i] - count[i]) for i in far)):
                log("  the random placement closes less than a tenth of what is missing per round: jammed")
                for i in far:
                    jammed[i] = True
                remaining.clear()
                break
        short = [i for i in part_idx if not phases[i].get("overlap") and count[i] < 0.995 * target[i]]
        if short and overlap_steps and int(overlap_steps.get("max_vox", 3) or 0) > 0 \
                and all(count[i] >= (1.0 - RSA_OVERLAP_SHORT) * target[i] for i in short):
            # progressive overlap in the random placement: the placement fell
            # only a little short, so the particles placed stay and the rest
            # are placed with an overlap of 1 voxel allowed, then 2, ... -
            # `tries` rounds at each step - instead of packing every particle
            # again by clump relaxation, which takes minutes to hours for a
            # large RVE and, near jamming, depends on the seed by tens of times
            # (log-normal irregular grains at 60 vol%: 4 s for the seeds whose
            # placement reached the loading, 220 s for those that fell 2 %
            # short, and still 1.3 % short after it)
            tries = max(1, int(overlap_steps.get("tries") or 2))
            kmax = max(1, int(overlap_steps.get("max_vox") or 3))
            log(f"  the random placement jammed {100 * max(1 - count[i] / target[i] for i in short):.2f} % short of the "
                f"loading: the rest placed with overlap allowed step by step (up to {kmax} voxels, {tries} rounds a step)")
            for k in range(1, kmax + 1):
                for t in range(tries):
                    if should_stop is not None and should_stop():
                        raise InterruptedError
                    for i in short:
                        if count[i] < target[i]:
                            jammed[i] = False
                            remaining[i] = True
                    if not remaining:
                        break
                    rsa_round(f"overlap up to {k} voxel{'s' if k > 1 else ''}, round {t + 1}", inset_test=0.5 * k * h,
                              gap_on=False)
                    ov_k = k
                if all(count[i] >= 0.995 * target[i] for i in short):
                    break
            short = [i for i in part_idx if not phases[i].get("overlap") and count[i] < 0.995 * target[i]]
            sparse = [i for i in short if nominal[i] is not None and _sparse(nominal[i], poly_meta)]
            if short and sparse == short and all(count[i] >= (1.0 - RSA_KEEP_SHORT) * target[i] for i in short):
                # flat or long particles this close: the placement stays (see RSA_KEEP_SHORT)
                for i in short:
                    jammed[i] = True
                    log(f"  !! {phases[i].get('name', i + 1)}: placed to {100 * count[i] / nvox:.2f} of "
                        f"{100 * target[i] / nvox:.2f} vol% ({100 * (1 - count[i] / target[i]):.2f} % short) and kept - "
                        f"packing flat or long particles again by clump relaxation reaches less; the volume-fraction "
                        f"check reports the difference")
                info["kept_short"] = {int(i): float(count[i] / target[i]) for i in short}
                short = []
            if short:
                # not reached: back to the packing without overlap below
                log("  the overlap steps did not reach the loading either; the clump relaxation packs it again")
                rsa_ov, ov_k = ov_k, 0
        short = [i for i in part_idx if not phases[i].get("overlap") and count[i] < 0.995 * target[i]
                 and int(i) not in (info.get("kept_short") or {})]
        if not short:
            topped = topup_overlap()
            if topped:
                info["overlap_topup"] = topped
            r_ = {k_: np.concatenate(v_) for k_, v_ in rsa_parts.items() if len(v_)}
            if len(r_.get("codes", ())) > 1 and may_mix():
                # 5.20.0: the placement mixed as a resin holds the particles (equilibrate.py)
                rot_ = np.array([-1 if nominal[int(p_)]["code"] == 0 else _rotmode(
                    (phases[int(p_)].get("orientation") or {}).get("mode", "iso"),
                    (phases[int(p_)].get("orientation") or {}).get("spread_deg", 0)) for p_ in r_["phase"]], np.int64)
                gap_ = np.array([max(float(phases[int(p_)].get("gap_frac", 0.0) or 0.0) * 2.0 * SH.circumradius(int(c_), P_), sep * h)
                                 for p_, c_, P_ in zip(r_["phase"], r_["codes"], r_["P"])])
                # (a film: its period one particle longer than it is thick, so that no particle meets another through the walls)
                Lz_ = T + 3.0 * max(SH.circumradius(int(c_), P_) for c_, P_ in zip(r_["codes"], r_["P"])) if film else T
                C_, R_, _ = mix(r_["codes"].astype(np.int64), r_["P"], r_["R"], r_["centers"], r_["phase"].astype(np.int64), rot_, gap_, Lz_)
                owner[:] = 0
                pid = 1
                buf = buffer_for(r_["P"], r_["codes"])
                ph_ = r_["phase"].astype(np.int64)
                _, shared = raster_all(owner, phase_of, overlap_of, net_of, float(h), r_["codes"].astype(np.int64), np.ascontiguousarray(C_),
                                       np.ascontiguousarray(R_), r_["P"], planes, nfaces, np.zeros(len(ph_)), ph_, pid, buf, film)
                pid += len(ph_)
                rsa_parts = {"codes": [r_["codes"]], "P": [r_["P"]], "R": [R_], "centers": [C_], "phase": [r_["phase"]]}
                lab_now = np.where(owner > 0, phase_of[np.maximum(owner, 0)], -1)
                for i in part_idx:
                    count[i] = int(np.count_nonzero(lab_now == i))
                del lab_now
            for key in parts:
                parts[key].extend(rsa_parts[key])
            for i, (cP, _) in carry.items():
                # drawn but never placed: the loading was reached without them (the largest, as a rule)
                if len(cP):
                    v_c = sum(SH.volume(nominal[i]["code"], P, poly_meta) for P in cP)
                    log(f"  {phases[i].get('name', i + 1)}: {len(cP)} particle(s) drawn and not placed "
                        f"({100 * v_c / max(target[i] * h ** 3, 1e-300):.2f} % of its volume, "
                        f"{2 * float(np.max([P[0] for P in cP])):.3g} µm the largest)")
        else:
            # ---- 2. rigid clump relaxation ------------------------------------
            if not dense_first:
                log("  RSA jammed below the target for " + ", ".join(phases[i].get("name", str(i + 1)) for i in short)
                    + " -> dense packing")
            info["route"] = "rigid clump relaxation (multi-sphere, translation + rotation)"
            # flat or long particles: their random placement is kept aside, to be drawn instead
            # should the relaxation end with less of them (see RSA_KEEP_SHORT)
            rsa_keep = None
            if rsa_parts["codes"] and all(nominal[i] is not None and _sparse(nominal[i], poly_meta) for i in short):
                rsa_keep = {k_: np.concatenate(v_) for k_, v_ in rsa_parts.items()}
                rsa_keep["frac"] = {int(i): float(count[i] / max(target[i], 1)) for i in short}
                rsa_keep["ov"] = rsa_ov
            owner[:] = 0
            count[:] = 0
            n_placed[:] = 0
            jammed[:] = False
            pid = 1
            cl, Pl, Rl, sl, tpl_l, phl, gl, rot_l, circ_l = [], [], [], [], [], [], [], [], []
            templates, tkey = [], {}
            for i in part_idx:
                ph = phases[i]
                nom = nominal[i]
                # a phase whose particles may overlap: drawn to the volume that leaves its voxels at the
                # loading once they overlap (clump_vf, see the end of this route)
                vf_draw = float(ph.get("clump_vf") or ph["vf"])
                n = max(1, int(round(vf_draw * V / mean_vol[i])))
                target_v = vf_draw * V
                # as many of the drawn particles as make up the target volume,
                # then the small remainder by a common factor
                # every particle of the same volume: the count from the mean volume (as before). A phase whose size
                # has no distribution but another dimension has (a fibre's length), or irregular grains of several
                # shapes, has particles of different volumes: drawn to the volume as a distributed phase is - with the
                # count from a mean volume of 400 draws, the common factor that met the target scaled every dimension
                # (fibres of length CV 0.5: every diameter 1.6 % small, 1.0 µm entered)
                mono = ((ph.get("dist") or {}).get("type") not in ("lognormal", "normal", "table")
                        and not varied_proportions(ph)
                        and not (nom["code"] == 6 and len(nom.get("poly_ids") or ()) > 1))
                Ps, Rs, s = _draw(ph, nom, n if mono else 2 * n + 16, rng, poly_meta)
                v = np.array([SH.volume(nom["code"], P, poly_meta) for P in Ps])
                while not mono and v.sum() < target_v:
                    P2, R2, s2 = _draw(ph, nom, n + 16, rng, poly_meta)
                    Ps, Rs, s = np.concatenate([Ps, P2]), np.concatenate([Rs, R2]), np.concatenate([s, s2])
                    v = np.concatenate([v, [SH.volume(nom["code"], P, poly_meta) for P in P2]])
                k = len(v) if mono else max(1, _count_to_volume(v, target_v))   # equal sizes: as before
                Ps, Rs, s, v = Ps[:k], Rs[:k], s[:k], v[:k]
                corr = (target_v / v.sum()) ** (1.0 / 3.0)
                lin = _linear_slots(nom["code"])
                Ps[:, lin] *= corr
                s = s * corr
                # each particle's clump: the nominal shape's, scaled (as up to 5.6.5). A phase whose dimensions
                # vary on their own (a fibre's length, a spheroid's aspect ratios) or that is sized by volume
                # (5.6.6) has particles of other proportions: a clump per proportion, in steps of 5 %
                varied = varied_proportions(ph)
                if varied:
                    s = Ps[:, 0] / nom["P"][0]
                tids, circ_i = [], []
                for P in Ps:
                    Pn, prop = proportioned(nom["code"], nom["P"], P, varied)
                    t_id = int(P[1]) if nom["code"] == 6 else -1
                    key = (i, t_id, prop)
                    if key not in tkey:
                        q, r = SH.dem_template(nom["code"], Pn, planes, nfaces, contain=True)
                        tkey[key] = len(templates)
                        templates.append((q, r))
                    tids.append(tkey[key])
                    circ_i.append(SH.circumradius(nom["code"], Pn))
                circ_i = np.array(circ_i)
                gap_i = float(ph.get("gap_frac", 0.0) or 0.0) * 2.0 * circ_i * s
                ori = ph.get("orientation") or {}
                rm = -1 if nom["code"] == 0 else _rotmode(ori.get("mode", "iso"), ori.get("spread_deg", 0))
                k = len(Ps)                          # drawn to the target volume, not n
                cl.append(np.full(k, nom["code"]))
                Pl.append(Ps)
                Rl.append(Rs)
                sl.append(s)
                tpl_l.append(np.array(tids))
                phl.append(np.full(k, i))
                gl.append(gap_i)
                rot_l.append(np.full(k, rm))
                circ_l.append(circ_i)
            codes = np.concatenate(cl).astype(np.int64)
            Ps = np.concatenate(Pl)
            Rs = np.ascontiguousarray(np.concatenate(Rl))
            s = np.concatenate(sl)
            tpl = np.concatenate(tpl_l).astype(np.int64)
            ph_arr = np.concatenate(phl).astype(np.int64)
            gap = np.concatenate(gl)
            rotm = np.concatenate(rot_l).astype(np.int64)
            circ = np.concatenate(circ_l)
            C = sample_positions(len(codes), rho, L, T, rng) if rho is not None else rng.random((len(codes), 3)) * box
            # the film: pack in a z period one particle longer than the film,
            # with walls at the faces; start every centre inside the film
            ext_max = float(max(2.0 * c_ * s_ for c_, s_ in zip(circ, s))) if len(s) else 0.0
            Lz_pack = T + 1.5 * ext_max if film else T
            Wt = T if film else 0.0
            if film:
                half_ext = 0.5 * circ * s
                if float(2.0 * half_ext.max()) > T:
                    log(f"  !! the largest particle ({float(2 * half_ext.max()):.4g} µm across) is thicker than the "
                        f"film ({T:.4g} µm); it can only fit if oriented flat")
                if rho is not None:
                    C[:, 2] = np.clip(C[:, 2], np.minimum(half_ext, 0.5 * T), np.maximum(T - half_ext, 0.5 * T))
                else:
                    C[:, 2] = (np.minimum(half_ext, 0.5 * T)
                               + rng.random(len(codes)) * np.maximum(T - 2.0 * half_ext, 0.0))

            gap_user = gap.copy()
            if contacts == "apart":
                vols = np.array([SH.volume(int(c), P, poly_meta) for c, P in zip(codes, Ps)])
                gap = apart_gap(vols, gap_user, h, V / (float(rho.max()) if rho is not None else 1.0), "other", sep)
                g_med = float(np.median(gap)) / h
                if g_med < sep - 1e-6:
                    log(f"  a {sep:g}-voxel gap between all particles does not fit at this loading; "
                        f"particles kept {g_med:.2f} voxels apart where the packing allows")
            # spheroids aligned along one axis: packed exactly as spheres in the stretched box (pack_affine)
            aff = (affine_axis(codes, Ps, Rs, gap, film) if JAM_FIRE and rho is None
                   and not any(phases[i].get("overlap") for i in part_idx) else None)
            # particles of very different sizes, of any shape: largest first when CLUMP_STAGED is set
            staged = None
            ell = (ellipsoid_semi(codes, Ps) if JAM_FIRE and aff is None and rho is None and not np.any(gap != 0.0)
                   and not any(phases[i].get("overlap") for i in part_idx) else None)
            cyl_ax = (aligned_cylinder_axis(codes, Rs, gap) if JAM_FIRE and aff is None and ell is None and rho is None
                      and not any(phases[i].get("overlap") for i in part_idx) else None)
            if cyl_ax is not None and film and cyl_ax != 2:
                cyl_ax = None                    # rods in the plane of a film: the clump relaxation
            poly = (polyhedron_geometry(codes, Ps, planes, nfaces, poly_meta)
                    if JAM_FIRE and aff is None and ell is None and cyl_ax is None and rho is None
                    and not np.any(gap != 0.0) and not any(phases[i].get("overlap") for i in part_idx) else None)
            Rs_draw = Rs.copy()                  # the orientations drawn (a fresh start begins with them)
            if aff is not None:
                C, scale = pack_affine(Ps, aff[0], aff[1], float(L), float(T), film, rng, log=log,
                                       should_stop=should_stop)
                info["route"] = ("aligned spheroids packed as spheres in the stretched box (jamming by energy "
                                 "minimisation, FIRE) + Monte-Carlo")
            elif poly is not None:
                C_j, Rs_j, scale = jam_polyhedra(C, Rs, poly, rotm, float(L), float(Lz_pack), float(Wt), log=log,
                                                 should_stop=should_stop, rng=rng)
                C, Rs = np.ascontiguousarray(C_j), np.ascontiguousarray(Rs_j)
                info["route"] = ("polyhedra packed exactly (separating axes of faces and edges, energy minimisation "
                                 "on positions and orientations, Monte-Carlo)")
            elif cyl_ax is not None:
                C, scale = pack_aligned_cylinders(Ps, cyl_ax, float(L), float(T), film, rng, log=log,
                                                  should_stop=should_stop)
                info["route"] = "aligned cylinders packed with their exact overlap (energy minimisation, FIRE)"
            elif ell is not None:
                C_j, Rs_j, scale = jam_ellipsoids(C, Rs, ell, rotm, float(L), float(Lz_pack), float(Wt), log=log,
                                                  should_stop=should_stop)
                C, Rs = np.ascontiguousarray(C_j), np.ascontiguousarray(Rs_j)
                info["route"] = ("ellipsoids packed exactly (Perram-Wertheim contact function, energy minimisation on "
                                 "positions and orientations)")
            else:
                log(f"  clump packing of {len(codes):,} particles ({len(templates)} clump templates, "
                    f"{sum(len(templates[t][1]) for t in tpl):,} spheres)")
            if aff is not None or ell is not None or cyl_ax is not None or poly is not None:
                pass
            elif STAGED_RATIO and CLUMP_STAGED and rho is None:
                staged = pack_clumps_by_size(float(L), C, Rs, s, tpl, templates, gap, ph_arr,
                                             overlap_of.astype(np.int64), rotm, circ, T if film else None, Lz_pack,
                                             Wt, rng, log=log, should_stop=should_stop,
                                             creep=creep_for(CREEP_CLUMP, overlap_steps))
            if aff is not None or ell is not None or cyl_ax is not None or poly is not None:
                pass
            elif staged is not None and staged[2] >= 1.0:
                C, Rs, scale = staged
            else:
                C, Rs, scale = clump_pack(float(L), C if staged is None else staged[0],
                                          Rs if staged is None else staged[1], s, tpl, templates, gap, ph_arr,
                                          overlap_of.astype(np.int64), rotm, circ, log=log, should_stop=should_stop,
                                          Lz=Lz_pack, Wt=Wt, g0=0.55 if staged is None else 0.999 * staged[2],
                                          recover=True, creep=creep_for(CREEP_CLUMP, overlap_steps))
            restarts = 0 if any(phases[i].get("_no_restarts") for i in part_idx) else RESTARTS
            if scale < restart_below(overlap_steps) and restarts > 0 and staged is None and rho is None:
                # fresh random starts (RESTARTS): positions drawn again, the orientations drawn; the densest kept
                n_st = 1
                for k_ in range(restarts):
                    if should_stop is not None and should_stop():
                        raise InterruptedError
                    log(f"  a fresh random start ({k_ + 2} of up to {restarts + 1}): the packing stopped at size scale "
                        f"{scale:.4f}")
                    C0 = rng.random((len(codes), 3)) * box
                    if film:
                        half_ext = 0.5 * circ * s
                        C0[:, 2] = np.minimum(half_ext, 0.5 * T) + rng.random(len(codes)) * np.maximum(T - 2.0 * half_ext,
                                                                                                         0.0)
                    R2 = Rs
                    if aff is not None:
                        C2, s2 = pack_affine(Ps, aff[0], aff[1], float(L), float(T), film, rng, log=log,
                                             should_stop=should_stop)
                    elif poly is not None:
                        C2, R2, s2 = jam_polyhedra(C0, Rs_draw, poly, rotm, float(L), float(Lz_pack), float(Wt), log=log,
                                                   should_stop=should_stop, rng=rng)
                    elif cyl_ax is not None:
                        C2, s2 = pack_aligned_cylinders(Ps, cyl_ax, float(L), float(T), film, rng, log=log,
                                                        should_stop=should_stop)
                    elif ell is not None:
                        C2, R2, s2 = jam_ellipsoids(C0, Rs_draw, ell, rotm, float(L), float(Lz_pack), float(Wt), log=log,
                                                    should_stop=should_stop)
                    else:
                        C2, R2, s2 = clump_pack(float(L), C0, Rs_draw.copy(), s, tpl, templates, gap, ph_arr,
                                                overlap_of.astype(np.int64), rotm, circ, log=log, should_stop=should_stop,
                                                Lz=Lz_pack, Wt=Wt, g0=0.55, recover=True,
                                                creep=creep_for(CREEP_CLUMP, overlap_steps))
                    n_st += 1
                    gain = float(s2) - scale if C2 is not None else 0.0
                    if C2 is not None and float(s2) > scale:
                        C, Rs, scale = np.ascontiguousarray(C2), np.ascontiguousarray(R2), float(s2)
                    if scale >= 1.0 or gain < RESTART_GAIN * scale:
                        break
                info["starts"] = n_st
                log(f"  {n_st} random starts: the densest reached size scale {scale:.4f}"
                    + ("" if scale >= 1.0 else " - the particles' jamming as far as these starts find it"))
            if staged is not None and CLUMP_STAGED_MC:
                # packed by size: the smaller particles brought to the larger ones by Monte-Carlo moves, as the
                # spheres' equilibration does (left where they were drawn, they kept a layer of matrix around
                # the larger particles)
                sweeps = int(min(MC_SWEEPS_MAX, max(CLUMP_MC_SWEEPS_MIN, CLUMP_MC_MOVES / len(s))))
                t_mc = time.time()
                C, Rs, rate = clump_equilibrate(float(L), C, Rs, s * scale, tpl, templates, gap, ph_arr,
                                                overlap_of.astype(np.int64), rotm, circ, Lz_pack, Wt, sweeps, rng)
                log(f"  Monte-Carlo equilibration of the clumps: {sweeps} sweeps (acceptance {100 * rate:.0f} %, "
                    f"{time.time() - t_mc:.1f} s)")
            if scale < 1.0 and np.any(gap > gap_user):
                # the separation gap does not fit: continue from this state
                # without it, so particles touch only where the target needs it
                log(f"  the {sep:g}-voxel separation does not fit at this loading (size scale "
                    f"{scale:.4f}); packing on with contacts allowed where needed")
                C, Rs, scale = clump_pack(float(L), C, Rs, s, tpl, templates, gap_user, ph_arr,
                                          overlap_of.astype(np.int64), rotm, circ, log=log,
                                          should_stop=should_stop, Lz=Lz_pack, Wt=Wt, recover=True,
                                          g0=0.999 * scale, thin_start=False,
                                          creep=creep_for(CREEP_CLUMP, overlap_steps))
            grown_ip = None
            if scale < 1.0 and overlap_steps and overlap_steps.get("grow_pct"):
                # the overlap Auto: a packing within GROW_PCT of its size finished at the full size where it is
                scale, grown_ip = grow_in_place(scale, overlap_steps, log)
                if grown_ip is not None:
                    info["grown_in_place"] = grown_ip
            if scale < 1.0 and overlap_steps and int(overlap_steps.get("max_vox", 3) or 0) > 0:
                # progressive overlap: the clump spheres' gap k voxels below
                # the gap asked for (never below half the smallest sphere of
                # a clump), so that two particles may overlap by up to k voxels
                C0_, Rs0_, sc0 = C.copy(), Rs.copy(), scale
                # the size the packing reached without overlap: a build without it would end there (see
                # _generate_share_limited)
                info["scale_no_overlap"] = float(scale)
                rmin = np.array([float(np.min(templates[t_][1])) for t_ in tpl]) * s

                def pack_k(k, t):
                    g_k = np.maximum(gap_user - k * h, -rmin)
                    # every try from the best state (a fresh random start was
                    # a whole packing again); a later one jittered
                    c0, r0, g = C0_, Rs0_, 0.999 * sc0
                    if t > 0:
                        he = 0.5 * circ * s
                        c0 = C0_ + rng.normal(0.0, 0.1, C0_.shape) * (2.0 * he)[:, None]
                        c0[:, :2] = np.mod(c0[:, :2], L)
                        c0[:, 2] = (np.clip(c0[:, 2], np.minimum(he, 0.5 * T), np.maximum(T - he, 0.5 * T)) if film
                                    else np.mod(c0[:, 2], Lz_pack))
                        r0, g = Rs0_.copy(), 0.9 * g
                    c_, r_, s_ = clump_pack(float(L), np.ascontiguousarray(c0, float), np.ascontiguousarray(r0), s, tpl,
                                            templates, g_k, ph_arr, overlap_of.astype(np.int64), rotm, circ, log=log,
                                            should_stop=should_stop, Lz=Lz_pack, Wt=Wt, recover=True, g0=g,
                                            thin_start=False, creep=CREEP_CLUMP)
                    return (c_, r_), float(s_)

                st_, sc_, k_ = escalate_overlap(pack_k, scale, overlap_steps, log=log, should_stop=should_stop)
                if st_ is not None:
                    (C, Rs), scale, ov_k = st_, sc_, k_
                    log(f"  particles may overlap by up to {k_} voxel{'s' if k_ > 1 else ''} ({k_ * h:.3g} µm) at "
                        f"their packing spheres; corners the spheres do not cover may overlap more, and a voxel "
                        f"two particles share belongs to the first")
            info["pack_scale"] = scale
            if rsa_keep is not None and scale < 1.0 and all(scale ** 3 < f_ for f_ in rsa_keep["frac"].values()):
                log(f"  !! the clump relaxation reached size scale {scale:.3f} (volume x {scale ** 3:.3f}), less than "
                    f"the random placement ({min(rsa_keep['frac'].values()):.3f} of the loading): the random placement "
                    f"is kept, and the volume-fraction check reports the difference")
                codes, Ps, Rs, C, ph_arr = (rsa_keep["codes"], rsa_keep["P"], rsa_keep["R"], rsa_keep["centers"],
                                            rsa_keep["phase"])
                rotm = np.array([-1 if nominal[int(p_)]["code"] == 0 else _rotmode(
                    (phases[int(p_)].get("orientation") or {}).get("mode", "iso"),
                    (phases[int(p_)].get("orientation") or {}).get("spread_deg", 0)) for p_ in ph_arr], np.int64)
                ov_k = rsa_keep["ov"]
                for i_ in rsa_keep["frac"]:
                    jammed[i_] = True
                info["kept_short"] = rsa_keep["frac"]
                scale = 1.0
            if scale < 1.0 and keep_sizes == "core":
                # packed again with less content and the sizes entered (_generate_kept)
                info["short_scale"] = scale
                info["n_packed"] = int(len(codes))
                return None, info
            if scale < 1.0:
                log(f"  !! the target could not be packed without overlap; particles are {scale:.3f} x the "
                    f"requested size (volume fraction x {scale**3:.3f})")
            for c in set(codes.tolist()):
                sel = codes == c
                Ps[np.ix_(sel, _linear_slots(c))] *= scale
            P_full = Ps.copy()                       # before the repair on the voxels, which may shrink particles
            buf = buffer_for(Ps, codes)
            need = pid + len(codes) + 8
            if need > len(phase_of):
                grown = np.full(int(need * 1.5), -1, np.int32)
                grown[:len(phase_of)] = phase_of
                phase_of = grown
            exact_pack = aff is not None or ell is not None or cyl_ax is not None or poly is not None
            if ov_k or (grown_ip is not None and exact_pack):
                # overlap allowed: drawn where the packing put them, no repair. A clump packing grown in place is
                # repaired: the clump spheres cover 35-82 % of a shape, so its corners can reach far deeper into a
                # neighbour than the 2 % of the size the growth allows - those are pushed and turned apart as without
                # overlap. An exact packing grown in place is not: its shapes overlap by the growth at most, as
                # spheres grown in place (the repair shrank 84 of 333 cubes at 65 vol% that overlapped by 0.62 %)
                _, conflicts = raster_all(owner, phase_of, overlap_of, net_of, float(h), codes, C, Rs, Ps, planes,
                                          nfaces, np.zeros(len(codes)), ph_arr, pid, buf, film)
                shr = {"n": 0, "min": 1.0, "mean": 1.0, "below_90": 0}
                if ov_k:
                    log(f"  drawn with the overlap allowed: {conflicts:,} voxels shared by two particles")
                else:
                    log(f"  drawn at full size where the exact packing put them: {conflicts:,} voxels shared by two "
                        f"particles (touching neighbours overlap by up to {grown_ip['depth_pct']:.2f} % of their size)")
            else:
                names_ = [ph.get("name") or f"phase {i}" for i, ph in enumerate(phases)]
                C_pre, Rs_pre, Ps_pre = C.copy(), Rs.copy(), Ps.copy()
                # voxel steps of overlap only with a share or a value given (the overlap Auto grows in place instead)
                vox_ok = bool(overlap_steps) and int(overlap_steps.get("max_vox", 3) or 0) > 0
                owner, conflicts, rounds, touch, shr = repair_overlaps(
                    owner, phase_of, overlap_of, float(h), codes, C, Rs, Ps, planes, nfaces, ph_arr, pid, log=log,
                    net_of=net_of, apart=contacts == "apart", zwall=film, rotmode=rotm,
                    names=names_, shrink=not vox_ok, gain_stop=0.10 if vox_ok else 0.01)
                log(f"  exact-shape overlap repair (push and turn): {rounds} round(s), {conflicts:,} shared voxels "
                    f"left" + (f", {touch:,} touching voxel pairs" if touch >= 0 else ""))
                if vox_ok and conflicts:
                    # progressive overlap: pushing and turning could not clear
                    # every shared voxel, which would otherwise shrink the
                    # particles involved - repaired again from the packing with
                    # an overlap of 1 voxel allowed, then 2, ... (shapes drawn
                    # half of it smaller while they are pushed); the last step
                    # shrinks what is still caught
                    kmax = max(1, int(overlap_steps.get("max_vox") or 3))
                    for k in range(1, kmax + 1):
                        log(f"  {conflicts:,} shared voxels could not be cleared by pushing and turning: repaired "
                            f"again with an overlap of up to {k} voxel{'s' if k > 1 else ''} allowed")
                        C, Rs, Ps = C_pre.copy(), Rs_pre.copy(), Ps_pre.copy()
                        owner, conflicts, rounds, touch, shr = repair_overlaps(
                            owner, phase_of, overlap_of, float(h), codes, C, Rs, Ps, planes, nfaces, ph_arr, pid,
                            log=log, net_of=net_of, apart=False, zwall=film, rotmode=rotm, names=names_,
                            shrink=k == kmax, inset=0.5 * k * h, gain_stop=0.10 if k < kmax else 0.01)
                        log(f"  overlap up to {k} voxel{'s' if k > 1 else ''}: {rounds} round(s), {conflicts:,} shared "
                            f"voxels left")
                        if conflicts == 0:
                            break
                    ov_k = k
                    # the full shapes, a voxel two of them share to the first
                    owner[:] = 0
                    _, conflicts = raster_all(owner, phase_of, overlap_of, net_of, float(h), codes, C, Rs, Ps, planes,
                                              nfaces, np.zeros(len(codes)), ph_arr, pid, buf, film)
                    log(f"  particles may overlap by up to {k} voxel{'s' if k > 1 else ''} ({k * h:.3g} µm): "
                        f"{conflicts:,} voxels shared by two particles, each given to one of them")
            if len(codes) > 1 and may_mix():
                # 5.20.0: every dense packing of shapes other than spheres is mixed as spheres always were (equilibrate.py); what the
                # repair shrank grows back to its size while the particles move
                fac_ = np.array([P_[0] / F_[0] for P_, F_ in zip(Ps, P_full)])
                C, Rs, fac_ = mix(codes, P_full, Rs, C, ph_arr, rotm, gap if np.any(gap) else gap_user, Lz_pack, fac_ if (fac_ < 1.0 - 1e-9).any() else None)
                if shr["n"]:
                    for c in set(codes.tolist()):
                        sel = np.flatnonzero(codes == c)
                        slots = _linear_slots(c)
                        Ps[np.ix_(sel, slots)] = P_full[np.ix_(sel, slots)] * fac_[sel][:, None]
                    small_ = fac_ < 1.0 - 1e-9
                    shr = {"n": int(small_.sum()), "min": float(fac_.min()), "mean": float(fac_[small_].mean()) if small_.any() else 1.0,
                           "below_90": int(np.sum(fac_ < 0.9 - 1e-9))}
                C, Rs = np.ascontiguousarray(C), np.ascontiguousarray(Rs)
                owner[:] = 0
                _, conflicts = raster_all(owner, phase_of, overlap_of, net_of, float(h), codes, C, Rs, Ps, planes, nfaces,
                                          np.zeros(len(codes)), ph_arr, pid, buf, film)
            info["shrunk"] = shr
            if shr["n"]:
                log(f"  !! {shr['n']} of {len(codes)} particles were caught in each other at their corners and "
                    f"were shrunk (shape kept) to clear the overlap: to {100 * shr['min']:.0f} % of their size at "
                    f"most, {100 * shr['mean']:.1f} % on average, {shr.get('below_90', 0)} below 90 %")
            pid += len(codes)
            for i in part_idx:
                n_placed[i] = int(np.count_nonzero(ph_arr == i))
            keep(codes, Ps, Rs, C, ph_arr)
            if conflicts and not ov_k:
                log(f"  !! {conflicts:,} voxels claimed by two particles (corners the clumps do not cover) "
                    f"were kept by the first particle")
            # an overlapping phase packed beside others: drawn to the target volume, its particles overlap as
            # they were drawn (necks, as in the random placement) and the voxels they share leave it short (Cu 40 +
            # SiO2 20 vol%: Cu 29.4 %). Packing them apart instead reached the loading but changed the structure
            # with the route (Cu 45 vol% + SiO2: 6.1 MS/m at 10 %, 3.2 MS/m at 15 %). Packed again with the volume
            # drawn corrected - first as for overlapping spheres, 1 - exp(-v), then by the secant - up to
            # CLUMP_OVERLAP_PASSES times; the random placement tops up what is left (topup_overlap)
            lab_now = np.where(owner > 0, phase_of[np.maximum(owner, 0)], -1)
            for i in part_idx:
                count[i] = int(np.count_nonzero(lab_now == i))
            del lab_now
            # phases that may not overlap, whose particles are under THIN_VOX voxels across, short of the loading
            thin = [i for i in part_idx if not phases[i].get("overlap") and nominal[i] is not None
                    and count[i] < 0.99 * target[i]
                    and 2.0 * float(np.min(SH.local_half_extents(nominal[i]["code"], nominal[i]["P"], planes, nfaces)))
                    < THIN_VOX * h]
            if any(phases[i].get("overlap") for i in part_idx) or thin:
                ov_i = [i for i in part_idx if phases[i].get("overlap")]
                # aimed a little below the loading, which the random placement then tops up (it only adds)
                off = [i for i in ov_i if not 0.985 <= count[i] / max(target[i], 1) <= 1.005]
                passes = len(phases[ov_i[0]].get("clump_hist") or []) if ov_i else 0
                if off and passes < CLUMP_OVERLAP_PASSES and not (should_stop and should_stop()):
                    ph_new = [dict(ph_) for ph_ in phases]
                    for i in ov_i:
                        vf_t = float(phases[i]["vf"])
                        aim = CLUMP_OVERLAP_AIM * vf_t
                        drawn = float(phases[i].get("clump_vf") or vf_t)
                        u = count[i] / nvox
                        hist = list(phases[i].get("clump_hist") or []) + [(drawn, u)]
                        if len(hist) >= 2 and abs(hist[-1][1] - hist[-2][1]) > 1e-6:
                            (d0, u0), (d1, u1) = hist[-2], hist[-1]
                            nxt = d1 + (aim - u1) * (d1 - d0) / (u1 - u0)
                        else:
                            kk = -math.log(max(1.0 - u, 1e-9)) / max(drawn, 1e-9)
                            nxt = -math.log(max(1.0 - aim, 1e-9)) / max(kk, 1e-9)
                        ph_new[i]["clump_vf"] = float(min(max(nxt, vf_t), 3.0 * vf_t))
                        ph_new[i]["clump_hist"] = hist
                        log(f"  {phases[i].get('name', i + 1)}: {100 * u:.2f} of {100 * vf_t:.2f} vol% with "
                            f"{100 * drawn:.2f} vol% drawn - its particles overlap as they were drawn; packed again "
                            f"with {100 * ph_new[i]['clump_vf']:.2f} vol% drawn")
                    lab2, info2 = generate(N, h, ph_new, seed=seed, log=log, should_stop=should_stop,
                                           contacts=contacts, want_contact_faces=want_contact_faces,
                                           nz=nz if film else None, skin=skin, shear=shear, dispersion=dispersion,
                                           gap_vox=gap_vox, overlap_steps=overlap_steps, keep_sizes=keep_sizes)
                    if lab2 is not None:
                        info2["seconds"] = time.time() - t0
                    return lab2, info2
                if passes:
                    info["overlap_drawn"] = {int(i): float(phases[i].get("clump_vf") or phases[i]["vf"]) for i in ov_i}
                rsa_parts = {"codes": [], "P": [], "R": [], "centers": [], "phase": []}
                carry.clear()
                topped = topup_overlap(thin)
                if topped:
                    info["overlap_topup"] = topped
                    for key in parts:
                        parts[key].extend(rsa_parts[key])
    else:
        info["route"] = "random-field network" if any(net_of[:nph]) else "matrix only"
    info["voxel_conflicts"] = int(conflicts)
    info["overlap_vox"] = int(ov_k)

    # ---- v3-style separation (option) ------------------------------------
    removed = 0
    if contacts == "separate" and part_idx and any(not phases[i].get("overlap") for i in part_idx):
        removed = int(_cleanup(owner, phase_of, overlap_of, net_of, _FWD26))
        if removed:
            log(f"  {removed:,} particle contacts separated by matrix voxels (contacts = separate)")
    info["contacts_removed"] = removed

    # ---- contacts (geometry kept) -----------------------------------------
    cf = None
    if part_idx:
        cf = np.zeros(shape, np.uint8)
        n_contact = int(contact_faces(owner, phase_of, net_of, cf, not film))
        info["contact_faces"] = n_contact
        n_touch = touching_pairs(owner, phase_of, net_of, not film)
        info["touching_pairs"] = n_touch
        if n_touch and contacts != "separate":
            log(f"  particles touch at {n_touch:,} voxel neighbour pairs, {n_contact:,} of them across a face "
                f"(geometry kept; a contact resistance can be set on the faces)")
        elif contacts == "apart":
            log("  no two particles touch (no voxel of one is a neighbour of a voxel of another)")
        if not want_contact_faces:
            cf = None
    info["contact_mask"] = cf

    # ---- network phases in the remaining space -----------------------------
    for i, ph in enumerate(phases):
        if ph["shape"] != G.NETWORK or target[i] == 0:
            continue
        if should_stop is not None and should_stop():
            raise InterruptedError
        width = float(ph["size_um"]["d"])
        field = random_field(shape, h, width, rng)
        free = owner == 0
        vals = field[free]
        if vals.size == 0:
            continue
        kth = min(int(target[i]), vals.size) - 1
        thr = np.partition(vals, kth)[kth]
        mask = free & (field <= thr)
        del field, vals, free
        phase_of[pid] = i
        owner[mask] = pid
        count[i] = int(mask.sum())
        n_placed[i] = 1
        pid += 1
        log(f"  bicontinuous network '{ph.get('name', i+1)}': "
            f"{100*count[i]/nvox:.2f} vol % (characteristic width {width:g} µm)")

    # ---- labels and statistics ----------------------------------------------
    lut = np.zeros(len(phase_of), np.uint8)
    valid = phase_of >= 0
    lut[valid] = (phase_of[valid] + 1).astype(np.uint8)
    lut[0] = 0
    labels = lut[owner]
    owner = None                     # freed (a closure above refers to the name)

    counts = np.bincount(labels.ravel(), minlength=nph + 1)
    cat = lambda lst, shp: (np.concatenate(lst) if lst else np.zeros(shp))
    p_codes = cat(parts["codes"], (0,)).astype(np.int64)
    p_P = cat(parts["P"], (0, 6))
    p_R = cat(parts["R"], (0, 3, 3))
    p_phase = cat(parts["phase"], (0,)).astype(np.int64)
    p_centers = cat(parts["centers"], (0, 3))

    for i, ph in enumerate(phases):
        pi = info["phases"][i]
        pi["name"] = ph.get("name", f"phase {i+1}")
        pi["vf_target"] = float(ph["vf"])
        pi["vf_voxel"] = float(counts[i + 1] / nvox)
        pi["n_particles"] = int(n_placed[i])
        pi["jammed"] = bool(jammed[i])
        sel = p_phase == i
        if ph["shape"] != G.NETWORK and sel.any():
            pi["surface_true_um2"] = float(sum(SH.surface(int(c), P, poly_meta)
                                               for c, P in zip(p_codes[sel], p_P[sel])))
        else:
            pi["surface_true_um2"] = None
        m = labels == (i + 1)
        faces = 0
        for ax in range(3):
            faces += int(np.count_nonzero(m != np.roll(m, -1, axis=ax)))
        pi["surface_voxel_um2"] = faces * h * h
        hN, hZ = N // 2, max(nz // 2, 1)
        occ = [float(m[x0:x0 + hN, y0:y0 + hN, z0:z0 + hZ].mean())
               for x0 in (0, hN) for y0 in (0, hN) for z0 in (0, hZ)]
        mean_o = float(np.mean(occ))
        pi["octant_cov"] = float(np.std(occ) / mean_o) if mean_o > 0 else 0.0
        del m

    info["particles"] = {"codes": p_codes, "P": p_P, "R": p_R, "phase": p_phase, "centers": p_centers,
                         "axes": p_R[:, 2, :] if len(p_R) else np.zeros((0, 3))}
    info["planes"] = (planes, nfaces)
    if (info.get("equilibration") or {}).get("sweeps") and not info["equilibration"].get("kept") and info.get("route"):
        info["route"] += ", then mixed (random moves of every particle)"
    info["seconds"] = time.time() - t0
    info["N"], info["h_um"], info["L_um"] = N, h, L
    info["nz"], info["film"], info["T_um"] = nz, film, T
    if rho_info is not None:
        vols = np.array([SH.volume(int(c), P, poly_meta) for c, P in zip(p_codes, p_P)]) if len(p_codes) else None
        info["dispersion"] = dispersion_report(labels, phases, dispersion, dict(rho_info, h=h),
                                               centres=p_centers if len(p_codes) else None, vols=vols)
        d_ = info["dispersion"]
        if d_["mode"] == "gradient":
            log(f"  realised gradient: {d_.get('ratio') or 0:.3g} x along {d_['axis']} (asked {dispersion['ratio']:.3g} x)")
        else:
            log(f"  realised clusters: {100 * d_['share_realised']:.1f} % of the particle volume inside them (asked "
                f"{100 * d_['share']:.0f} %), {100 * d_['vf_in']:.1f} vol% inside and {100 * d_['vf_out']:.1f} vol% "
                f"outside")
    return labels, info


def jamming_fraction(phases, n_target=500, seed=11, log=None, should_stop=None, max_particles=4000,
                     target=0.80):
    """Maximum (random jammed) packing fraction of these particles - their
    shapes, size distributions and relative amounts - packed as the generator
    packs them (rigid clumps, growth with overlap relaxation, rotation for
    non-spheres) from a loading no packing reaches, without any voxel grid:
    the size scale where the growth stops gives phi_m = target x scale^3. The
    growth stops when it gains less than 0.05 % over 30 rounds.

    The relaxation jams a little below the random close packing of the
    literature (equal spheres 0.612 against 0.64; a lognormal size
    distribution of CV 0.5, 0.650 against about 0.68), so the value is
    scaled by JAM_CAL = 0.64 / 0.6117 and both are returned. At least 40 of the
    largest particles are packed (a bimodal or wide distribution has many
    small ones per large one), at most max_particles. Returns (phi_m, info)."""
    parts = [dict(ph) for ph in phases if ph["shape"] != G.NETWORK and float(ph.get("vf", 0)) > 0]
    if not parts:
        raise ValueError("no particle phase to pack")
    t0 = time.time()
    tot = sum(float(p["vf"]) for p in parts)
    rng = np.random.default_rng(seed)
    nominal, planes, nfaces, poly_meta = phase_templates(parts, rng)
    mean_vol = []
    for i, p in enumerate(parts):
        p["vf"] = float(p["vf"]) * target / tot
        mean_vol.append(_mean_volume(p, nominal[i], poly_meta, 2000, 300))
    dens = sum(p["vf"] / mv for p, mv in zip(parts, mean_vol))
    # rotating clumps cost some 40 sub-spheres each and creep toward jamming
    # for many more steps (500 cubes: 60,000 steps took 18 min): fewer of them
    # and half the steps, the value then a lower estimate
    clumps = any(nominal[i]["code"] != 0 for i in range(len(parts)))
    steps = JAM_MAX_STEPS // 2 if clumps else JAM_MAX_STEPS
    if clumps:
        n_target = min(n_target, 250)
    k_big = int(np.argmax(mean_vol))
    n_tot = int(min(max_particles, max(n_target, 40.0 * dens / (parts[k_big]["vf"] / mean_vol[k_big]))))
    V = n_tot / dens
    L = V ** (1.0 / 3.0)
    Cl, Rl, sl, tpl_l, phl, rot_l, circ_l = [], [], [], [], [], [], []
    templates, tkey = [], {}
    for i, p in enumerate(parts):
        nom = nominal[i]
        n = max(1, int(round(p["vf"] * V / mean_vol[i])))
        Ps, Rs, s_ = _draw(p, nom, n, rng, poly_meta)
        v = np.array([SH.volume(nom["code"], P, poly_meta) for P in Ps])
        corr = (p["vf"] * V / v.sum()) ** (1.0 / 3.0)
        s_ = s_ * corr
        tids = []
        for P in Ps:
            t_id = int(P[1]) if nom["code"] == 6 else -1
            key = (i, t_id)
            if key not in tkey:
                if nom["code"] == 0:
                    q, r = np.zeros((1, 3)), np.array([0.5 * float(nom["P"][0]) * 2.0 / max(float(nom["P"][0]) * 2.0, 1e-30)])
                else:
                    Pn = nom["P"].copy()
                    if nom["code"] == 6:
                        Pn[1] = t_id
                    q, r = SH.dem_template(nom["code"], Pn, planes, nfaces)
                tkey[key] = len(templates)
                templates.append((q, r))
            tids.append(tkey[key])
        ori = p.get("orientation") or {}
        rm = -1 if nom["code"] == 0 else _rotmode(ori.get("mode", "iso"), ori.get("spread_deg", 0))
        circ = SH.circumradius(nom["code"], nom["P"])
        if nom["code"] == 0:
            # a sphere clump is one sphere of radius 0.5 at scale = diameter
            s_ = s_ * 2.0 * circ
            circ = 0.5
        Rl.append(Rs)
        sl.append(s_)
        tpl_l.append(np.array(tids))
        phl.append(np.full(n, i))
        rot_l.append(np.full(n, rm))
        circ_l.append(np.full(n, circ))
    Rs = np.ascontiguousarray(np.concatenate(Rl))
    s_all = np.concatenate(sl)
    tpl = np.concatenate(tpl_l).astype(np.int64)
    ph_arr = np.concatenate(phl).astype(np.int64)
    rotm = np.concatenate(rot_l).astype(np.int64)
    circ = np.concatenate(circ_l)
    C = rng.random((len(s_all), 3)) * L
    said = []
    _, _, scale = clump_pack(float(L), C, Rs, s_all, tpl, templates, np.zeros(len(s_all)), ph_arr,
                             np.zeros(len(parts) + 1, np.int64), rotm, circ, log=said.append, should_stop=should_stop,
                             tol=1e-3, stall_window=30, stall_gain=5e-4, max_steps=steps)
    limited = any("step limit" in m for m in said)
    phi_raw = target * scale ** 3
    phi_m = min(0.95, phi_raw * JAM_CAL)
    out = {"phi_m": phi_m, "phi_m_raw": phi_raw, "calibration": JAM_CAL, "target": target, "scale": float(scale),
           "n_particles": int(len(s_all)), "L_um": L, "seconds": time.time() - t0,
           "route": "rigid clumps, growth with overlap relaxation", "step_limited": limited}
    if log:
        log(f"    maximum packing fraction: {phi_m:.4f} (jammed {phi_raw:.4f} x {JAM_CAL:.4f}; "
            f"{len(s_all)} particles, {out['seconds']:.0f} s" + ("; step limit reached: a lower estimate" if limited else "") + ")")
    return phi_m, out
