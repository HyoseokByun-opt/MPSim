"""Sub-voxel bridges of the voxel conduction solves (5.17.2): the gap voxels and the contact links.

The finite volume sees a particle as the voxels whose centres it holds. Two things that decide the conduction of a
dense packing happen below the voxel, and both are given back here as materials of the solve - extra labels whose
value along one axis carries what the voxel cannot draw - so that every finite-volume path (the CPU's conjugate
gradients, the GPU's, AMReX's grid) solves them without a change: they read labels, a value per label and per axis
(label_axes) and the contact tables, as before. The contacts of the network across resin are the exception: they are
links from voxel to voxel, which the CPU's solvers add to their operator (below).

Gap voxels. Where two particles come closer than a voxel but a voxel centre falls in the resin between them, the
voxels along an axis read particle a - resin m - particle b: no face is shared and no film is drawn, and the heat
crosses a whole voxel of resin, h / k_m, where the true resin layer along that axis is d_a + d_b thick (d_a, d_b the
distances from m's centre to the two surfaces along the axis, by bisection on the exact shapes). The voxel m takes a
label whose value along that axis makes the chain a - m - b carry the true layers:

    1 / k_axis = (1/2 - d_a / h) / k_a + (1/2 - d_b / h) / k_b + max(t0 / n, d_a + d_b + delta_ab / n) / (h k_m)

(delta_ab the pair's overlap on the line of its centres, by which the pair is moved apart as on the FEM; t0 the
thinnest film; n = |n_ax|, the film normal's component along the axis: both are measured square to the film, and
the axis crosses them 1 / n as long - films.AXIAL, 5.17.2; up to 5.17.1 n = 1) and across it the resin's own value. A simple cubic block of alumina spheres in epoxy (150:1) with a
gap of 1 % of the diameter between neighbours converges to 1.25 W/mK (finite volume at 120 voxels a diameter, the
FEM at 50); at 10 voxels a diameter the voxels gave 0.994 (-20 %) and give 1.18 (-5 %) with the gap voxels, at 20
voxels 1.07 (-14 %) and 1.21 (-3 %); with a gap of 3 % -2 % at 10 voxels (the FEM at the same grid: +10 % and +9 %).
A pair of fillers less than GAP_CONTRAST times the matrix keeps the resin as drawn.

Contact links. The contact network of conductive fillers (pipeline.contact_network) joins the particles of each
contact through a spot of radius a = sqrt(2 R_eff t0) - Holm's constriction 1 / (4 k a) on each side, the contact
resistance R_c / (pi a^2) in series, and around it, for a pair drawn apart, the closing of the gap through the
resin (contacts.annulus) - as the FEM joins them (contacts.conduction_links). The FEM shares that conductance over
the vertices of a patch around the contact point and takes the mesh's own spreading from the patch off the spot's
resistance; the voxels do the same with a patch of faces or columns within r_p = max(0.3 R, 1.5 h, 1.5 a) of the
contact point (R the smaller particle's radius there):

- where the two particles share voxel faces there, those faces carry the contact: their voxels take labels of their
  own with the filler's values, and the contact table gives each face the share of the spot's conductance beside
  its film (rcpair[a', b', c] for every film class c), so the voxels on either side keep their material;
- where they share none, the contact is a set of links from voxel to voxel, as the FEM joins the vertices of its two
  patches (contacts.conduction_links): up to EDGE_SIDE voxels of each particle nearest its own surface point of the
  contact (the contact point moved half the gap towards it), within r_p (else 2 r_p, 4 r_p), every voxel of a
  joined to every voxel of b, the spot's conductance shared over the pairs. A link crosses the resin whatever its
  length or its slant, and the periodic faces: the solvers add sum g (u_i - u_j) to their operator, g d to their
  load (d the link's length along the gradient, in voxels) and the links' flux and energy to the result
  (conduction.solve_direction, solve_film_z, fvcg.solve, and the GPU's conjugate gradients amr/src/FvCg.cpp once its
  check with links has passed - amr_fv.cg_links_on_gpu; the adaptive grid has none).

  Up to 5.17.1 these contacts were columns of resin voxels along one axis, each carrying at most a filler voxel face
  through its ends: a contact of the network across a gap of several voxels carried n sigma h^2 / gap, a share that
  fell with the square of the voxel, and a slanted gap had no column at all. Nickel rods 12 vol% (Auto contacts,
  gaps up to 3 um) read 4.8e4, 4.6e4, 4.3e4 and 0.74e4 S/m on voxels of 0.3, 0.2, 0.15 and 0.1 um; with the links
  3.9e4 to 4.1e4 against the FEM's 4.07e4 and 4.04e4 (cells of 0.3 and 0.2 um).

The lattice's spreading from a patch of n faces or voxels into each particle, C_VOX / (k h sqrt(n)) a side (C_VOX
twice Watson's integral 0.2527 of the simple cubic lattice: a surface voxel of a half-space; a patch as a disc of
its area), is taken off the spot's resistance, so that the contact does not follow the grid. The other faces two
particles of a contact share keep their films, as the FEM's mesh keeps the films of a pair drawn touching.

Limits, stated: a shared face carries at most the conductance of a voxel face of the filler (counted where the share
would exceed it); a voxel between particles along two or three axes takes its class from the thinnest gap and carries
the others' gaps as the means of its class (5.17.2; up to 5.17.1 those axes were resin: a simple cubic lattice turned by
53 deg read 5.7 % below the aligned one at 20 voxels a diameter, now 3.6 %), or the thinnest alone where the labels
have no room for the arrangements; a contact with no voxel of one
of its particles within 4 r_p of its surface point stays unjoined (counted). The values of the labels are quantised in
classes (labels are one byte): the gap's resin length in up to GAP_BINS logarithmic classes per axis and pair of
materials, the spot radius in up to SPOT_BINS, the patch size in powers of two; the links carry their own values.
"""
from __future__ import annotations

import math

import numpy as np
from numba import njit, prange

from . import films as FL

C_VOX = 0.505            # spreading resistance of a surface voxel into a half-space of the voxel lattice, x 1/(k h)
GAP_BINS = 24            # classes of the gap voxels' resin length (logarithmic), per axis and pair of materials
GAP_BINS_MIN = 6         # fewer than this and the gap voxels are left out (the labels are full)
SPOT_BINS = 8            # classes of the contacts' spot radius (logarithmic)
MAX_CHAIN = 6            # chains of resin voxels a contact link may cross: at least this long, and
W_MAX = 8                # the search for shared faces reaches at most this many voxels from the contact point
EDGE_SIDE = 24           # voxels a side of a contact joined from voxel to voxel (the nearest to its surface point;
                         # nickel rods at 0.15 um: 2, 8, 24, 64 a side 4.19, 4.11, 4.09, 4.09e4 S/m)
EDGE_GROW = (1.0, 2.0, 4.0)  # within these multiples of r_p
LABEL_LIMIT = 255        # labels are one byte
GAP_CONTRAST = 2.0       # gap voxels where both particles are at least this times the matrix's value
MAX_PATCH = 32           # faces or columns of a contact's patch (the nearest kept)
PATCH_R = 0.3            # patch radius: this share of the smaller particle's radius (the FEM's), at least
PATCH_H = 1.5            # this many voxels and
PATCH_A = 1.5            # this many spot radii


# ---------------------------------------------------------------------------------------------------------------
# gap voxels
# ---------------------------------------------------------------------------------------------------------------
@njit(cache=True)
def _gap_pair(owner, solid, i, j, k, ax, n0, n1, n2, zper):
    """The two particles (1-based) on either side of voxel (i, j, k) along ax, or (0, 0)."""
    if ax == 0:
        a = owner[(i - 1) % n0, j, k]
        b = owner[(i + 1) % n0, j, k]
    elif ax == 1:
        a = owner[i, (j - 1) % n1, k]
        b = owner[i, (j + 1) % n1, k]
    else:
        if not zper and (k == 0 or k == n2 - 1):
            return 0, 0
        a = owner[i, j, (k - 1) % n2]
        b = owner[i, j, (k + 1) % n2]
    if a > 0 and b > 0 and a != b and solid[a - 1] == 1 and solid[b - 1] == 1:
        return a, b
    return 0, 0


@njit(parallel=True, cache=True)
def _count_gaps(owner, is_res, solid, zper, cnt):
    """Resin voxels between two different solid particles along an axis, counted per x-slab."""
    n0, n1, n2 = owner.shape
    for i in prange(n0):
        c = 0
        for j in range(n1):
            for k in range(n2):
                if owner[i, j, k] != 0 or is_res[i, j, k] == 0:
                    continue
                for ax in range(3):
                    a, b = _gap_pair(owner, solid, i, j, k, ax, n0, n1, n2, zper)
                    if a > 0:
                        c += 1
        cnt[i] = c


@njit(parallel=True, cache=True)
def _list_gaps(owner, is_res, solid, zper, start, gv, gax, ga, gb):
    n0, n1, n2 = owner.shape
    for i in prange(n0):
        q = start[i]
        for j in range(n1):
            for k in range(n2):
                if owner[i, j, k] != 0 or is_res[i, j, k] == 0:
                    continue
                for ax in range(3):
                    a, b = _gap_pair(owner, solid, i, j, k, ax, n0, n1, n2, zper)
                    if a > 0:
                        gv[q] = (i * n1 + j) * n2 + k
                        gax[q] = ax
                        ga[q] = a - 1
                        gb[q] = b - 1
                        q += 1


@njit(cache=True)
def _axial(p0, p1, p2, i, ax, sgn, h, codes, centers, Rs, Ps, planes, nfaces, Lx, Ly, Lz, zper):
    """Distance from p along sgn * e_ax to the surface of particle i, by bisection on its signed distance (positive
    outside): 0 where p is inside it, h where the voxel centre one step on is not (raster and shape disagree)."""
    if FL._sd_world(p0, p1, p2, i, codes, centers, Rs, Ps, planes, nfaces, Lx, Ly, Lz, zper) <= 0.0:
        return 0.0
    e0 = sgn * h if ax == 0 else 0.0
    e1 = sgn * h if ax == 1 else 0.0
    e2 = sgn * h if ax == 2 else 0.0
    if FL._sd_world(p0 + e0, p1 + e1, p2 + e2, i, codes, centers, Rs, Ps, planes, nfaces, Lx, Ly, Lz, zper) > 0.0:
        return h
    lo = 0.0
    hi = 1.0
    for _ in range(40):
        t = 0.5 * (lo + hi)
        if FL._sd_world(p0 + t * e0, p1 + t * e1, p2 + t * e2, i, codes, centers, Rs, Ps, planes, nfaces,
                        Lx, Ly, Lz, zper) > 0.0:
            lo = t
        else:
            hi = t
    return 0.5 * (lo + hi) * h


@njit(parallel=True, cache=True)
def _gap_lengths(gv, gax, ga, gb, n1, n2, h, codes, centers, Rs, Ps, planes, nfaces, Lx, Ly, Lz, zper, da, db, nx):
    """Per gap voxel: the distances along its axis to the two surfaces (da, db) and |n_ax| of the film there (nx: n
    the unit normal, grad sd_a - grad sd_b at the voxel's centre by central differences, as films._face_gaps)."""
    e = 1e-4 * h
    for q in prange(gv.shape[0]):
        v = gv[q]
        k = v % n2
        j = (v // n2) % n1
        i = v // (n1 * n2)
        p0 = (i + 0.5) * h
        p1 = (j + 0.5) * h
        p2 = (k + 0.5) * h
        da[q] = _axial(p0, p1, p2, ga[q], gax[q], -1.0, h, codes, centers, Rs, Ps, planes, nfaces, Lx, Ly, Lz, zper)
        db[q] = _axial(p0, p1, p2, gb[q], gax[q], 1.0, h, codes, centers, Rs, Ps, planes, nfaces, Lx, Ly, Lz, zper)
        gn2 = 0.0
        gax2 = 0.0
        for ax in range(3):
            e0 = e if ax == 0 else 0.0
            e1 = e if ax == 1 else 0.0
            e2 = e if ax == 2 else 0.0
            g = ((FL._sd_world(p0 + e0, p1 + e1, p2 + e2, ga[q], codes, centers, Rs, Ps, planes, nfaces, Lx, Ly, Lz, zper)
                  - FL._sd_world(p0 - e0, p1 - e1, p2 - e2, ga[q], codes, centers, Rs, Ps, planes, nfaces, Lx, Ly, Lz,
                                 zper))
                 - (FL._sd_world(p0 + e0, p1 + e1, p2 + e2, gb[q], codes, centers, Rs, Ps, planes, nfaces, Lx, Ly, Lz,
                                 zper)
                    - FL._sd_world(p0 - e0, p1 - e1, p2 - e2, gb[q], codes, centers, Rs, Ps, planes, nfaces, Lx, Ly, Lz,
                                   zper)))
            gn2 += g * g
            if ax == gax[q]:
                gax2 = g * g
        nx[q] = math.sqrt(gax2 / gn2) if gn2 > 0.0 else 1.0


# ---------------------------------------------------------------------------------------------------------------
# contact links: a patch of faces or resin columns per contact
# ---------------------------------------------------------------------------------------------------------------
@njit(cache=True)
def _find_links(owner, is_res, used, pa, pb, px, pu, rp, h, zper, max_chain, maxf, kind, lax, lsg, ln, nf, fa, fb,
                n1c, c1v, c1x):
    """Per contact q (particles pa, pb - 0-based -, contact point px, unit vector pu from a to b, patch radius rp)
    where the voxels join it. kind 1: the faces a and b share within rp of the contact point (fa: the voxel in a,
    fb: the one in b; nf of them) and beside them the single resin voxels between a and b along an axis there (c1v,
    along c1x; n1c of them) - the nearest maxf of the two; kind 2 (no shared face there): the resin columns between
    them along lax within rp of the contact point across the axis, the shortest there (ln voxels each, fa: the first
    resin voxel of each, b at +lsg); 0 none. The voxels a patch takes are marked used (one link a voxel)."""
    n0, n1, n2 = owner.shape
    NB = 1024
    cand_a = np.empty(NB, np.int64)
    cand_b = np.empty(NB, np.int64)
    cand_d = np.empty(NB)
    cand_t = np.empty(NB, np.int64)
    for q in range(pa.shape[0]):
        a = pa[q] + 1
        b = pb[q] + 1
        ci = int(math.floor(px[q, 0] / h))
        cj = int(math.floor(px[q, 1] / h))
        ck = int(math.floor(px[q, 2] / h))
        W = min(int(math.ceil(rp[q] / h)) + 1, W_MAX)
        r2 = rp[q] * rp[q]
        # 1. the faces the two share within rp, and the single resin voxels between them there
        nc = 0
        n_face = 0
        for di in range(-W, W + 1):
            for dj in range(-W, W + 1):
                for dk in range(-W, W + 1):
                    kk = ck + dk
                    if not zper and (kk < 0 or kk >= n2):
                        continue
                    i = (ci + di) % n0
                    j = (cj + dj) % n1
                    k = kk % n2
                    o0 = owner[i, j, k]
                    v1 = (i * n1 + j) * n2 + k
                    if o0 == 0 and is_res[i, j, k] == 1 and not used[v1]:
                        c0 = (ci + di + 0.5) * h - px[q, 0]
                        c1 = (cj + dj + 0.5) * h - px[q, 1]
                        c2 = (ck + dk + 0.5) * h - px[q, 2]
                        d2 = c0 * c0 + c1 * c1 + c2 * c2
                        if d2 <= r2:
                            for ax in range(3):
                                if ax == 0:
                                    om = owner[(i - 1) % n0, j, k]
                                    op = owner[(i + 1) % n0, j, k]
                                elif ax == 1:
                                    om = owner[i, (j - 1) % n1, k]
                                    op = owner[i, (j + 1) % n1, k]
                                else:
                                    if not zper and (k == 0 or k == n2 - 1):
                                        continue
                                    om = owner[i, j, (k - 1) % n2]
                                    op = owner[i, j, (k + 1) % n2]
                                if ((om == a and op == b) or (om == b and op == a)) and nc < NB:
                                    cand_a[nc] = v1
                                    cand_b[nc] = ax
                                    cand_d[nc] = d2
                                    cand_t[nc] = 1
                                    nc += 1
                                    break
                        continue
                    if o0 != a or used[v1]:
                        continue
                    for dd in range(6):
                        ax = dd // 2
                        sg = 1 if dd % 2 == 0 else -1
                        ii = i
                        jj = j
                        k2 = k
                        if ax == 0:
                            ii = (i + sg) % n0
                        elif ax == 1:
                            jj = (j + sg) % n1
                        else:
                            k2 = kk + sg
                            if not zper and (k2 < 0 or k2 >= n2):
                                continue
                            k2 = k2 % n2
                        if owner[ii, jj, k2] != b:
                            continue
                        v2 = (ii * n1 + jj) * n2 + k2
                        if used[v2]:
                            continue
                        f0 = (ci + di + 0.5) * h - px[q, 0] + (0.5 * sg * h if ax == 0 else 0.0)
                        f1 = (cj + dj + 0.5) * h - px[q, 1] + (0.5 * sg * h if ax == 1 else 0.0)
                        f2 = (ck + dk + 0.5) * h - px[q, 2] + (0.5 * sg * h if ax == 2 else 0.0)
                        d2 = f0 * f0 + f1 * f1 + f2 * f2
                        if d2 <= r2 and nc < NB:
                            cand_a[nc] = v1
                            cand_b[nc] = v2
                            cand_d[nc] = d2
                            cand_t[nc] = 0
                            nc += 1
                            n_face += 1
        if n_face > 0:
            order = np.argsort(cand_d[:nc])
            m = 0
            m1 = 0
            # (the candidates were free when gathered; a voxel may serve several faces of this patch)
            for t in range(min(nc, maxf)):
                c = order[t]
                if cand_t[c] == 0:
                    fa[q, m] = cand_a[c]
                    fb[q, m] = cand_b[c]
                    m += 1
                else:
                    c1v[q, m1] = cand_a[c]
                    c1x[q, m1] = cand_b[c]
                    m1 += 1
            if m == 0:
                # the nearest maxf were all resin voxels: the nearest face joins them in place of the farthest
                for t in range(nc):
                    c = order[t]
                    if cand_t[c] == 0:
                        fa[q, 0] = cand_a[c]
                        fb[q, 0] = cand_b[c]
                        m = 1
                        break
                if m1 >= maxf:
                    m1 = maxf - 1
                    c1v[q, m1] = -1
            for t in range(m):
                used[fa[q, t]] = True
                used[fb[q, t]] = True
            for t in range(m1):
                used[c1v[q, t]] = True
            kind[q] = 1
            nf[q] = m
            n1c[q] = m1
            continue
        # 2. resin columns between the two along an axis, the axes by how close they lie to the line of the centres
        order3 = np.argsort(-np.abs(pu[q]))
        for oi in range(3):
            if kind[q] != 0:
                break
            ax = order3[oi]
            sg = 1 if pu[q, ax] >= 0.0 else -1
            nc = 0
            nmin = max_chain + 1
            for o1 in range(-W, W + 1):
                for o2 in range(-W, W + 1):
                    si = ci
                    sj = cj
                    sk = ck
                    if ax == 0:
                        sj += o1
                        sk += o2
                        l1 = (sj + 0.5) * h - px[q, 1]
                        l2 = (sk + 0.5) * h - px[q, 2]
                    elif ax == 1:
                        si += o1
                        sk += o2
                        l1 = (si + 0.5) * h - px[q, 0]
                        l2 = (sk + 0.5) * h - px[q, 2]
                    else:
                        si += o1
                        sj += o2
                        l1 = (si + 0.5) * h - px[q, 0]
                        l2 = (sj + 0.5) * h - px[q, 1]
                    d2 = l1 * l1 + l2 * l2
                    if d2 > r2:
                        continue
                    # back from the contact point's layer to the last voxel of a, then forward through resin to b
                    for back in range(0, max_chain + 3):
                        i = si - (sg * back if ax == 0 else 0)
                        j = sj - (sg * back if ax == 1 else 0)
                        kk = sk - (sg * back if ax == 2 else 0)
                        if not zper and (kk < 0 or kk >= n2):
                            break
                        i %= n0
                        j %= n1
                        kk %= n2
                        ob = owner[i, j, kk]
                        if ob == a:
                            nres = 0
                            first = -1
                            ok = False
                            for fw in range(1, max_chain + 2):
                                i2 = i + (sg * fw if ax == 0 else 0)
                                j2 = j + (sg * fw if ax == 1 else 0)
                                k2 = kk + (sg * fw if ax == 2 else 0)
                                if not zper and (k2 < 0 or k2 >= n2):
                                    break
                                i2 %= n0
                                j2 %= n1
                                k2 %= n2
                                o = owner[i2, j2, k2]
                                if o == b:
                                    ok = nres >= 1
                                    break
                                v = (i2 * n1 + j2) * n2 + k2
                                if o != 0 or is_res[i2, j2, k2] == 0 or used[v]:
                                    break
                                if nres == 0:
                                    first = v
                                nres += 1
                            if ok and nc < NB:
                                cand_a[nc] = first
                                cand_b[nc] = nres
                                cand_d[nc] = d2
                                nc += 1
                                if nres < nmin:
                                    nmin = nres
                            break
                        if ob != 0 and ob != b:
                            break
            if nc == 0:
                continue
            # the shortest columns, the nearest first
            m = 0
            order = np.argsort(cand_d[:nc])
            for t in range(nc):
                c = order[t]
                if cand_b[c] != nmin or m >= maxf:
                    continue
                fa[q, m] = cand_a[c]
                m += 1
            kind[q] = 2
            lax[q] = ax
            lsg[q] = sg
            ln[q] = nmin
            nf[q] = m
            for t in range(m):
                v0 = fa[q, t]
                k0 = v0 % n2
                j0 = (v0 // n2) % n1
                i0 = v0 // (n1 * n2)
                for st in range(nmin):
                    i2 = (i0 + (sg * st if ax == 0 else 0)) % n0
                    j2 = (j0 + (sg * st if ax == 1 else 0)) % n1
                    k2 = (k0 + (sg * st if ax == 2 else 0)) % n2
                    used[(i2 * n1 + j2) * n2 + k2] = True


def _step(v, ax, s, shape):
    """The flat index s voxels from v along ax (periodic)."""
    n0, n1, n2 = shape
    i, j, k = (int(x) for x in np.unravel_index(int(v), shape))
    if ax == 0:
        i = (i + s) % n0
    elif ax == 1:
        j = (j + s) % n1
    else:
        k = (k + s) % n2
    return (i * n1 + j) * n2 + k


def _bins(x, nb):
    """Logarithmic class of every x (> 0) among nb classes over the data's range."""
    x = np.maximum(np.asarray(x, float), 1e-300)
    lo, hi = float(x.min()), float(x.max())
    if nb <= 1 or hi <= lo * (1 + 1e-9):
        return np.zeros(len(x), np.int64)
    t = np.log(x / lo) / math.log(hi / lo)
    return np.clip((t * nb).astype(np.int64), 0, nb - 1)


def _pbin(n):
    """The class of a patch of n faces or columns: 1, 2, 3-4, 5-8, ..."""
    return int(math.ceil(math.log2(max(int(n), 1))))


# ---------------------------------------------------------------------------------------------------------------
# the bridges of a realisation
# ---------------------------------------------------------------------------------------------------------------
def build(own, labels, table, ginfo, h, t0_um, solid, net=None, cmask=None, zper=True, aid=None, log=None):
    """The bridges of one realisation: {"labels": the labels of the conduction solves (a copy with the bridge
    labels), "desc": per bridge label (index nbase + i) what it stands for, "nbase", "stats", ...} or None when
    there is nothing to bridge. own: the particle (1-based, 0 none) of every voxel (pipeline.full_owner); solid: per
    particle whether it takes part; net: the contact network (pipeline.contact_network) or None; cmask: the contact
    mask (films.film_mask; read only); aid: the map of turned anisotropic particles (left as they are)."""
    say = log or (lambda *a, **k: None)
    parts = (ginfo or {}).get("particles") or {}
    n_p = len(parts.get("codes", []))
    nbase = len(table)
    if n_p == 0 or own is None or tuple(own.shape) != tuple(labels.shape) or nbase >= LABEL_LIMIT:
        return None
    shape = labels.shape
    n0, n1, n2 = shape
    is_mat_lab = np.array([t["kind"] == "matrix" for t in table], bool)
    is_res = np.ascontiguousarray(is_mat_lab[labels].astype(np.int8))
    sol = np.ascontiguousarray(np.asarray(solid, np.int8)[:n_p])
    own = np.ascontiguousarray(own)
    codes = np.asarray(parts["codes"]).astype(np.int64)
    centers = np.ascontiguousarray(parts["centers"], float)
    Rs = np.ascontiguousarray(parts["R"], float)
    Ps = np.ascontiguousarray(parts["P"], float)
    planes, nfaces = ginfo["planes"]
    Lx, Ly, Lz = n0 * h, n1 * h, n2 * h
    used = np.zeros(own.size, np.bool_)
    if aid is not None:
        used |= (np.asarray(aid).reshape(-1) >= 0)
    stats = {"links": 0, "links_face": 0, "links_edge": 0, "links_missed": 0, "patch_faces": 0, "patch_columns": 0,
             "edge_pairs": 0, "gap_voxels": 0, "gap_pairs": 0}
    lab_flat = labels.reshape(-1)
    # ---- contact links: the patch of each contact of the network ------------------------------------------------
    links = []
    edge_c = []
    if net is not None and len(net.get("sel", [])):
        pr = net["pairs"]
        sel = np.asarray(net["sel"], np.int64)
        pa = np.asarray(pr["a"], np.int64)[sel]
        pb = np.asarray(pr["b"], np.int64)[sel]
        px = np.asarray(pr["point"], float)[sel].copy()
        for ax, L in enumerate((Lx, Ly, Lz)):
            if ax < 2 or zper:
                px[:, ax] = np.mod(px[:, ax], L)
            else:
                px[:, ax] = np.clip(px[:, ax], 0.0, L * (1 - 1e-12))
        dv = np.asarray(pr["dvec"], float)[sel]
        pu = np.ascontiguousarray(dv / np.maximum(np.linalg.norm(dv, axis=1), 1e-300)[:, None])
        ra = np.asarray(pr["ra"], float)[sel]
        rb = np.asarray(pr["rb"], float)[sel]
        reff = ra * rb / np.maximum(ra + rb, 1e-300)
        spot = np.sqrt(2.0 * reff * float(t0_um))
        gap = np.asarray(pr["gap"], float)[sel]
        rp = np.maximum(np.maximum(PATCH_R * np.minimum(ra, rb), PATCH_H * h), PATCH_A * spot)
        m = len(sel)
        kind = np.zeros(m, np.int64)
        lax = np.zeros(m, np.int64)
        lsg = np.ones(m, np.int64)
        ln = np.zeros(m, np.int64)
        nf = np.zeros(m, np.int64)
        fa = np.full((m, MAX_PATCH), -1, np.int64)
        fb = np.full((m, MAX_PATCH), -1, np.int64)
        n1c = np.zeros(m, np.int64)
        c1v = np.full((m, MAX_PATCH), -1, np.int64)
        c1x = np.zeros((m, MAX_PATCH), np.int64)
        px = np.ascontiguousarray(px)
        _find_links(own, is_res, used, pa, pb, px, pu, np.ascontiguousarray(rp), float(h), bool(zper), MAX_CHAIN,
                    MAX_PATCH, kind, lax, lsg, ln, nf, fa, fb, n1c, c1v, c1x)
        half = 0.5 * np.maximum(gap, 0.0)
        for q in range(m):
            k_ = int(nf[q])
            if kind[q] == 1:
                A, Bv = fa[q, :k_], fb[q, :k_]
                la, lb = int(lab_flat[A[0]]), int(lab_flat[Bv[0]])
                ok = (lab_flat[A] == la) & (lab_flat[Bv] == lb)          # one material a side
                if ok.any():
                    A, Bv = A[ok], Bv[ok]
                    # the single resin voxels between the two beside the faces: their axis and resin
                    cols = {}
                    for v_, ax_ in zip(c1v[q, :int(n1c[q])], c1x[q, :int(n1c[q])]):
                        v_, ax_ = int(v_), int(ax_)
                        if {int(lab_flat[_step(v_, ax_, -1, shape)]), int(lab_flat[_step(v_, ax_, 1, shape)])} != {la, lb}:
                            continue
                        cols.setdefault((ax_, int(lab_flat[v_])), []).append(v_)
                    links.append({"kind": 1, "la": la, "lb": lb, "va": np.unique(A), "vb": np.unique(Bv),
                                  "faces": int(ok.sum()), "cols": cols,
                                  "n": int(ok.sum()) + sum(len(c) for c in cols.values()),
                                  "a": float(spot[q]), "reff": float(reff[q]), "gap": float(gap[q])})
                    continue
            # no face shared near the contact: links from voxel to voxel across the resin (5.17.2)
            sides, grow = _edge_sides(own, lab_flat, int(pa[q]), int(pb[q]), px[q] - pu[q] * half[q],
                                      px[q] + pu[q] * half[q], float(rp[q]), float(h), bool(zper), shape)
            if sides is None:
                stats["links_missed"] += 1
                continue
            if grow > 1.0:
                stats["links_far"] = stats.get("links_far", 0) + 1
            edge_c.append((sides, float(spot[q]), float(reff[q]), float(gap[q])))
    # ---- gap voxels -------------------------------------------------------------------------------------------
    cnt = np.zeros(n0, np.int64)
    _count_gaps(own, is_res, sol, bool(zper), cnt)
    start = np.zeros(n0 + 1, np.int64)
    start[1:] = np.cumsum(cnt)
    mg = int(start[-1])
    gap_rec = None
    if mg:
        gv = np.empty(mg, np.int64)
        gax = np.empty(mg, np.int64)
        ga = np.empty(mg, np.int64)
        gb = np.empty(mg, np.int64)
        _list_gaps(own, is_res, sol, bool(zper), start[:-1].copy(), gv, gax, ga, gb)
        keep = ~used[gv]
        gv, gax, ga, gb = gv[keep], gax[keep], ga[keep], gb[keep]
        if len(gv):
            da = np.empty(len(gv))
            db = np.empty(len(gv))
            nx = np.ones(len(gv))
            _gap_lengths(gv, gax, ga, gb, n1, n2, float(h), codes, centers, Rs, Ps, planes, nfaces, float(Lx),
                         float(Ly), float(Lz), bool(zper), da, db, nx)
            nx = np.maximum(nx, FL.NAX_MIN) if FL.AXIAL else np.ones(len(gv))
            # the pair's overlap on the line of its centres: moved apart by it, as the films and the FEM
            key = np.minimum(ga, gb) * (n_p + 1) + np.maximum(ga, gb)
            uk, inv = np.unique(key, return_inverse=True)
            inv = np.asarray(inv).reshape(-1)
            dep = FL.line_depths(ginfo, uk // (n_p + 1), uk % (n_p + 1), (Lx, Ly, Lz), zper)[inv]
            # along the axis (films.AXIAL): the thinnest film t0 and the overlap are normal to the film, t0 / |n_ax|
            # and delta / |n_ax| along the axis (up to 5.17.1 as if the film were square to the axis)
            s = np.maximum(float(t0_um) / nx, da + db + dep / nx) / h
            # a voxel between particles along more than one axis (a slanted gap): its class is the thinnest gap's,
            # and the other axes carry their own gaps beside it (gap_all, cand; up to 5.17.1 they were resin)
            order = np.lexsort((s, gv))
            first = np.ones(len(order), bool)
            first[1:] = gv[order][1:] != gv[order][:-1]
            pick = order[first]
            stats["gap_multi_axis"] = int(len(np.unique(gv[order][~first])))
            ii, jj, kk = np.unravel_index(gv, shape)

            def side(sg_):
                i2, j2, k2 = ii.copy(), jj.copy(), kk.copy()
                for ax in range(3):
                    m_ = gax == ax
                    if ax == 0:
                        i2[m_] = (i2[m_] + sg_) % n0
                    elif ax == 1:
                        j2[m_] = (j2[m_] + sg_) % n1
                    else:
                        k2[m_] = (k2[m_] + sg_) % n2
                return lab_flat[(i2 * n1 + j2) * n2 + k2].astype(np.int64)
            gap_all = {"s": s, "ua": 0.5 - da / h, "ub": 0.5 - db / h, "nx": nx, "la": side(-1), "lb": side(1)}
            vox_of = np.empty(len(gv), np.int64)
            vox_of[order] = np.cumsum(first) - 1
            cand = np.full((len(pick), 3), -1, np.int64)                # per voxel and axis: its candidate
            cand[vox_of, gax] = np.arange(len(gv))
            gap_rec = {"v": gv[pick], "ax": gax[pick], "s": s[pick], "ua": gap_all["ua"][pick],
                       "ub": gap_all["ub"][pick], "nx": nx[pick], "la": gap_all["la"][pick], "lb": gap_all["lb"][pick],
                       "lm": lab_flat[gv[pick]].astype(np.int64), "cand": cand}
            stats["gap_pairs"] = int(len(np.unique(key[pick])))
    # ---- the label budget: the gap voxels' classes keep at least GAP_BINS_MIN, the links take what is left -----
    room = LABEL_LIMIT - nbase
    n_combo = 0
    if gap_rec is not None:
        n_combo = len(np.unique(np.stack([gap_rec["ax"], gap_rec["lm"], gap_rec["la"], gap_rec["lb"]], 1), axis=0))
    desc, assign_v, assign_l = [], [], []
    keyed = {}

    def label_of(key, info):
        if key not in keyed:
            keyed[key] = len(desc)
            desc.append(dict(info, members=0, rows=[], lids=[]))
        return keyed[key]

    def link_keys(lk, sb):
        pid = ("patch", lk["la"], lk["lb"], int(sb), _pbin(lk["n"]))
        ks = [pid + (0,)] if lk["la"] == lk["lb"] else [pid + (0,), pid + (1,)]
        return pid, ks + [("chain", ax_, lm_, lk["la"], lk["lb"], int(sb), _pbin(lk["n"]), 1)
                          for ax_, lm_ in lk["cols"]]
    stats["links_missed"] += sum(1 for lk in links if lk["n"] == 0)
    links = [lk for lk in links if lk["n"] > 0]
    if links:
        room_links = room - (GAP_BINS_MIN * n_combo if n_combo * GAP_BINS_MIN <= room // 2 else 0)
        sp = np.array([lk["a"] for lk in links])
        nb_spot = SPOT_BINS
        while True:
            sbin = _bins(sp, nb_spot)
            keys = set()
            for lk, sb in zip(links, sbin):
                keys.update(link_keys(lk, sb)[1])
            if len(keys) <= room_links or nb_spot == 1:
                break
            nb_spot = max(1, nb_spot // 2)
        if len(keys) > room_links:
            say(f"    contact links: {len(keys)} classes do not fit in the {room_links} labels left; none drawn")
            stats["links_missed"] += len(links)
            links = []
        for q_, (lk, sb) in enumerate(zip(links, sbin)):
            pid, ks = link_keys(lk, sb)
            row = (lk["a"], lk["reff"], lk["gap"], lk["n"])
            for (ax_, lm_), vv in lk["cols"].items():
                k_ = ("chain", ax_, lm_, lk["la"], lk["lb"], int(sb), _pbin(lk["n"]), 1)
                li = label_of(k_, {"kind": "chain", "axis": ax_, "lat": lm_, "la": lk["la"], "lb": lk["lb"],
                                   "len": 1, "pid": k_})
                desc[li]["rows"].append(row)
                desc[li]["lids"].append(q_)
                desc[li]["members"] += len(vv)
                assign_v.extend(vv)
                assign_l.extend([li] * len(vv))
            ks = [k_ for k_ in ks if k_[0] == "patch"]
            for side_, k_ in enumerate(ks):
                lat = lk["la"] if side_ == 0 else lk["lb"]
                li = label_of(k_, {"kind": "patch", "lat": lat, "la": lk["la"], "lb": lk["lb"], "pid": pid,
                                   "side": side_})
                if side_ == 0:
                    desc[li]["rows"].append(row)
                    desc[li]["lids"].append(q_)
                vv = lk["va"] if side_ == 0 else lk["vb"]
                if len(ks) == 1:
                    vv = np.concatenate([lk["va"], lk["vb"]])
                desc[li]["members"] += len(vv)
                assign_v.extend(vv.tolist())
                assign_l.extend([li] * len(vv))
    stats["links_face"] = len(links)
    stats["links_edge"] = len(edge_c)
    stats["links"] = len(links) + len(edge_c)
    stats["patch_faces"] = int(sum(lk["faces"] for lk in links))
    stats["patch_columns"] = int(sum(lk["n"] - lk["faces"] for lk in links))
    edges = _edge_arrays(edge_c, shape)
    stats["edge_pairs"] = 0 if edges is None else int(len(edges["i"]))
    for d in desc:
        d["rows"] = np.asarray(d["rows"], float).reshape(-1, 4)
    # ---- gap voxels: the classes of their resin length, where the links left the voxel and the labels room -----
    if gap_rec is not None and len(gap_rec["v"]):
        free = np.ones(len(gap_rec["v"]), bool)
        if assign_v:
            free = ~np.isin(gap_rec["v"], np.asarray(assign_v, np.int64))
        g = {k: v[free] for k, v in gap_rec.items()}
        room_g = LABEL_LIMIT - nbase - len(desc)
        nbg = min(GAP_BINS, room_g // max(n_combo, 1))
        # the other axes of a voxel between particles along several: their materials join the key, so that a class
        # holds one arrangement; where the labels have no room for that, the thinnest gap alone (as up to 5.17.1)
        cn = g["cand"]
        oth = np.full((len(g["v"]), 6), -1, np.int64)
        for ax in range(3):
            has = cn[:, ax] >= 0
            oth[has, 2 * ax] = gap_all["la"][cn[has, ax]]
            oth[has, 2 * ax + 1] = gap_all["lb"][cn[has, ax]]
        multi = (cn >= 0).sum(axis=1) > 1
        if multi.any():
            n_m = len(np.unique(np.concatenate([np.stack([g["ax"], g["lm"], g["la"], g["lb"]], 1), oth], 1), axis=0))
            nbg_m = min(GAP_BINS, room_g // max(n_m, 1))
            if nbg_m >= GAP_BINS_MIN:
                nbg = nbg_m
            else:
                oth[:] = -1
                multi[:] = False
                stats["gap_multi_dropped"] = int((cn >= 0).sum(axis=1).__gt__(1).sum())
        if nbg >= GAP_BINS_MIN and len(g["v"]):
            sb = _bins(g["s"], nbg)
            key5 = np.concatenate([np.stack([g["ax"], g["lm"], g["la"], g["lb"], sb], axis=1), oth], axis=1)
            uk5, inv5 = np.unique(key5, axis=0, return_inverse=True)
            inv5 = np.asarray(inv5).reshape(-1)
            base = len(desc)
            cnt5 = np.bincount(inv5, minlength=len(uk5)).astype(float)
            ms = np.bincount(inv5, weights=g["s"], minlength=len(uk5)) / cnt5
            mua = np.bincount(inv5, weights=g["ua"], minlength=len(uk5)) / cnt5
            mub = np.bincount(inv5, weights=g["ub"], minlength=len(uk5)) / cnt5
            # the factor of the resistances in series with the film (values: film_r), 1 / mean |n_ax| of the class
            mrn = cnt5 / np.bincount(inv5, weights=g["nx"], minlength=len(uk5))
            # the other axes: their means over the class's voxels - the resin length as the harmonic mean (the
            # voxels conduct side by side), the parts of the particle voxels as the mean
            more = {}
            for ax in range(3):
                q_ = np.flatnonzero(multi & (cn[:, ax] >= 0) & (g["ax"] != ax))
                if not len(q_):
                    continue
                cq = cn[q_, ax]
                c_ = inv5[q_]
                nq = np.bincount(c_, minlength=len(uk5)).astype(float)
                ok = nq > 0
                inv_s = np.bincount(c_, weights=1.0 / np.maximum(gap_all["s"][cq], 1e-12), minlength=len(uk5))
                more[ax] = {"ok": ok, "s": np.where(ok, nq / np.maximum(inv_s, 1e-300), 0.0),
                            "ua": np.bincount(c_, weights=gap_all["ua"][cq], minlength=len(uk5)) / np.maximum(nq, 1),
                            "ub": np.bincount(c_, weights=gap_all["ub"][cq], minlength=len(uk5)) / np.maximum(nq, 1),
                            "rn": nq / np.maximum(np.bincount(c_, weights=gap_all["nx"][cq], minlength=len(uk5)), 1e-300)}
            for c in range(len(uk5)):
                ax, lm, la, lb = (int(x) for x in uk5[c][:4])
                d_ = {"kind": "gap", "axis": ax, "lat": lm, "la": la, "lb": lb, "s": float(ms[c]),
                      "ua": float(mua[c]), "ub": float(mub[c]), "members": int(cnt5[c]), "rn": float(mrn[c])}
                o_ = [{"axis": a2, "la": int(uk5[c][5 + 2 * a2]), "lb": int(uk5[c][6 + 2 * a2]),
                       "s": float(m2["s"][c]), "ua": float(m2["ua"][c]), "ub": float(m2["ub"][c]),
                       "rn": float(m2["rn"][c])} for a2, m2 in more.items() if m2["ok"][c]]
                if o_:
                    d_["more"] = o_
                desc.append(d_)
            assign_v.extend(g["v"].tolist())
            assign_l.extend((base + inv5).tolist())
            stats["gap_voxels"] = int(len(g["v"]))
            stats["gap_multi_axis"] = int(multi.sum())
            stats["gap_classes"] = int(len(uk5))
            stats["gap_s_median"] = float(np.median(g["s"]))
        elif len(g["v"]):
            say(f"    gap voxels: {n_combo} pairs of materials leave {room_g} labels, too few for their classes; "
                f"the resin between particles stays as drawn")
    if not desc and edges is None:
        return None
    lab_c = labels.copy()
    if assign_v:
        lab_c.reshape(-1)[np.asarray(assign_v, np.int64)] = (nbase + np.asarray(assign_l, np.int64)).astype(lab_c.dtype)
    stats["labels"] = len(desc)
    return {"labels": lab_c, "desc": desc, "nbase": nbase, "stats": stats, "t0_um": float(t0_um), "h_um": float(h),
            "edges": edges}


def _edge_sides(own, lab_flat, a, b, pA, pB, rp, h, zper, shape):
    """The voxels of a contact's two particles it is joined by across the resin: per side up to EDGE_SIDE voxels of
    the particle nearest its surface point (pA for a, pB for b; um, in the box), of one material, within rp (else
    2 rp, 4 rp). Returns ([(X unwrapped (n, 3) voxel coordinates, flat indices, label)] * 2, multiple of rp) or
    (None, None)."""
    nn = np.asarray(shape, np.int64)
    of = own.reshape(-1)
    for grow in EDGE_GROW:
        R = rp * grow
        W = int(math.ceil(R / h)) + 1
        off = np.arange(-W, W + 2)
        sides = []
        for p, who in ((pA, a), (pB, b)):
            c = np.floor(np.asarray(p) / h - 0.5).astype(np.int64)
            X = np.stack(np.meshgrid(c[0] + off, c[1] + off, c[2] + off, indexing="ij"), -1).reshape(-1, 3)
            if not zper:
                X = X[(X[:, 2] >= 0) & (X[:, 2] < nn[2])]
            dd = np.sqrt((((X + 0.5) * h - np.asarray(p)) ** 2).sum(1))
            w = np.mod(X, nn)
            fl = (w[:, 0] * nn[1] + w[:, 1]) * nn[2] + w[:, 2]
            m = (of[fl] == who + 1) & (dd <= R)
            if not m.any():
                break
            X, fl, dd = X[m], fl[m], dd[m]
            o = np.argsort(dd, kind="stable")
            X, fl = X[o], fl[o]
            lab0 = int(lab_flat[fl[0]])
            k = lab_flat[fl] == lab0
            sides.append((X[k][:EDGE_SIDE], fl[k][:EDGE_SIDE], lab0))
        if len(sides) == 2:
            return sides, grow
    return None, None


def _edge_arrays(edge_c, shape):
    """The links from voxel to voxel of the contacts joined across the resin: {"i", "j" (flat voxel indices), "d"
    (j's position less i's, unwrapped, voxels), "s" (the periods j's image lies off: for the percolation test), "c"
    (the contact of each link), "con" (per contact: la, lb, a and reff (um), gap (um), na, nb)} or None."""
    if not edge_c:
        return None
    nn = np.asarray(shape, np.int64)
    I, J, D, S, C = [], [], [], [], []
    con = {k: [] for k in ("la", "lb", "a", "reff", "gap", "na", "nb")}
    for q, (sides, a, reff, gap) in enumerate(edge_c):
        (Xa, fa, la), (Xb, fb, lb) = sides
        na, nb = len(fa), len(fb)
        I.append(np.repeat(fa, nb))
        J.append(np.tile(fb, na))
        Xa2, Xb2 = np.repeat(Xa, nb, axis=0), np.tile(Xb, (na, 1))
        D.append(Xb2 - Xa2)
        S.append(np.floor_divide(Xb2, nn) - np.floor_divide(Xa2, nn))
        C.append(np.full(na * nb, q, np.int64))
        for k, v in (("la", la), ("lb", lb), ("a", a), ("reff", reff), ("gap", gap), ("na", na), ("nb", nb)):
            con[k].append(v)
    return {"i": np.concatenate(I).astype(np.int64), "j": np.concatenate(J).astype(np.int64),
            "d": np.concatenate(D).astype(np.int32), "s": np.concatenate(S).astype(np.int32),
            "c": np.concatenate(C), "con": {k: np.asarray(v, np.int64 if k in ("la", "lb", "na", "nb") else float)
                                             for k, v in con.items()}}


def describe(B):
    """One line for the run's log."""
    if B is None:
        return "none"
    st = B["stats"]
    parts = []
    if st.get("links") or st.get("links_missed"):
        parts.append(f"{st['links']:,} contact links ({st['links_face']:,} where the two share voxel faces, patches of "
                     f"{st['patch_faces']:,} faces and {st['patch_columns']:,} resin voxels; {st['links_edge']:,} "
                     f"across the resin from voxel to voxel, {st['edge_pairs']:,} pairs of voxels"
                     + (f"; {st['links_far']:,} reached beyond r_p" if st.get("links_far") else "")
                     + (f"; {st['links_missed']:,} contacts the voxels could not join" if st["links_missed"] else "")
                     + ")")
    if st.get("gap_voxels"):
        parts.append(f"{st['gap_voxels']:,} gap voxels between {st['gap_pairs']:,} pairs of particles (median resin "
                     f"length {st['gap_s_median']:.2f} voxel"
                     + (f"; {st['gap_multi_axis']:,} between particles along more than one axis, each axis with its own "
                        f"gap" if st.get("gap_multi_axis") else "") + ")")
    return "; ".join(parts) + f"; {st['labels']} solver labels"


# ---------------------------------------------------------------------------------------------------------------
# the values of one property
# ---------------------------------------------------------------------------------------------------------------
def _link_g(rows, ka, kb, k_m, rc, h_m, t0):
    """Per contact of a class its conductance (W/K, S) through the voxels' patch: the spot (Holm, R_c over it) less
    the lattice's spreading from the patch, and the annulus of a pair drawn apart (contacts.conduction_links)."""
    from .solvers import contacts as CT
    a = rows[:, 0] * 1e-6
    n = np.maximum(rows[:, 3], 1.0)
    r_spot = 1.0 / (4.0 * ka * a) + 1.0 / (4.0 * kb * a) + rc / (math.pi * a * a)
    r_lat = C_VOX * (1.0 / ka + 1.0 / kb) / (h_m * np.sqrt(n))
    g = 1.0 / np.maximum(r_spot - r_lat, 0.05 * r_spot)
    return g + 1e-6 * np.asarray(CT.annulus(k_m, min(ka, kb), rows[:, 1], rows[:, 2], t0, k_m * rc * 1e6), float)


def _edge_g(con, ka, kb, k_m, rc, h_m, t0):
    """Per contact joined across the resin its conductance (W/K, S): the spot (Holm, R_c over it) less the lattice's
    spreading from the na and nb voxels of its two sides, and the annulus of a pair drawn apart."""
    from .solvers import contacts as CT
    a = con["a"] * 1e-6
    r_spot = 1.0 / (4.0 * ka * a) + 1.0 / (4.0 * kb * a) + rc / (math.pi * a * a)
    r_lat = C_VOX * (1.0 / (ka * np.sqrt(con["na"])) + 1.0 / (kb * np.sqrt(con["nb"]))) / h_m
    g = 1.0 / np.maximum(r_spot - r_lat, 0.05 * r_spot)
    return g + 1e-6 * np.asarray(CT.annulus(k_m, np.minimum(ka, kb), con["reff"], con["gap"], t0, k_m * rc * 1e6),
                                 float)


def values(B, v, rc_lab=None, contrast=2.0, aniso=None, rcpair=None, film_r=None):
    """The solver's inputs of one property with the bridges B: {"vals" (per label; a bridge label's along its axis),
    "axes" (label_axes of the bridge labels merged with aniso's), "links" (the link labels that take part), "sat"
    (contacts whose faces or columns carry their share at the cap), "patch_rc" ({patch class: the contact table's
    row over the film classes}), "gaps" (the gap labels that carry film_r), "edges" (the links from voxel to voxel
    that take part: {"i", "j", "d", "s", "g"}, g per link in the units of v - its conductance over the voxel edge -
    or None), "edge_contacts" (how many contacts they join)}. v: the base labels' values (before the contrast policy); rc_lab(la, lb): the
    contact resistance per area between two particle labels (m^2K/W, ohm m^2) or None; contrast: from which ratio of
    particle to matrix a contact takes part (pipeline.CONTACT_CONTRAST); rcpair: the solve's three-index contact
    table (films.rc_table) - the films the patches' faces keep beside the spot; film_r (thermal solves): per pair of
    base labels what a resin film adds in series on the FEM, R_c + R_int,a + R_int,b (m^2K/W, tetfem.assemble) - a
    gap voxel carries it along its axis, R / |n_ax| (the mean of its class: d["rn"]), as its resin (its faces with the
    two particles then carry none of their own)."""
    v = np.asarray(v, float)
    nb = B["nbase"]
    h_m = B["h_um"] * 1e-6
    t0 = B["t0_um"]
    desc = B["desc"]
    out = np.zeros(nb + len(desc))
    out[:nb] = v
    axes0 = {int(k): tuple(float(x) for x in t) for k, t in ((aniso or {}).get("label_axes") or {}).items()}
    axes = dict(axes0)
    link_labels = set()
    gaps = set()
    patch_rc = {}
    sat = set()
    k_m0 = float(v[0])
    rc3 = rcpair is not None and np.ndim(rcpair) == 3
    for i, d in enumerate(desc):
        li = nb + i
        lat = float(v[d["lat"]])
        ka, kb = float(v[d["la"]]), float(v[d["lb"]])
        uses = ka >= contrast * max(k_m0, 1e-300) and kb >= contrast * max(k_m0, 1e-300)
        out[li] = lat
        t = list(axes0.get(int(d["lat"]), (lat, lat, lat)))
        if d["kind"] == "gap":
            t = [lat, lat, lat]
            for e in [d] + d.get("more", []):
                ka_, kb_ = float(v[e["la"]]), float(v[e["lb"]])
                if ka_ >= GAP_CONTRAST * lat and kb_ >= GAP_CONTRAST * lat:
                    fr = float(film_r[e["la"], e["lb"]]) * float(e.get("rn", 1.0)) if film_r is not None else 0.0
                    t[e["axis"]] = 1.0 / max(e["ua"] / ka_ + e["ub"] / kb_ + e["s"] / lat + fr / h_m, 1e-300)
                    if film_r is not None:
                        gaps.add(li)
            out[li] = t[d["axis"]]
        elif d["kind"] == "patch":
            if uses and rc3:
                link_labels.add(li)
                if d["side"] == 0:
                    rows = d["rows"]
                    rc = float(rc_lab(d["la"], d["lb"])) if rc_lab is not None else 0.0
                    g = _link_g(rows, ka, kb, k_m0, rc, h_m, t0)
                    share = float(g.sum() / rows[:, 3].sum())                # W/K per face
                    base = 0.5 / ka + 0.5 / kb
                    if share >= h_m / base:
                        sat.update(d.get("lids", ()))                        # more than a filler face carries
                    g_film = h_m / (base + np.asarray(rcpair, float)[d["la"], d["lb"], :])
                    patch_rc[d["pid"]] = np.maximum(h_m / (share + g_film) - base, 0.0)
        else:                                                                  # chain
            if uses:
                rows = d["rows"]
                rc = float(rc_lab(d["la"], d["lb"])) if rc_lab is not None else 0.0
                g = _link_g(rows, ka, kb, lat, rc, h_m, t0)
                share = float(g.sum() / rows[:, 3].sum())                    # W/K per column
                r = (h_m / share - 0.5 / ka - 0.5 / kb) / int(d["len"])
                floor = 1.0 / max(ka, kb)
                if r < floor:
                    r = floor
                    sat.update(d.get("lids", ()))
                out[li] = 1.0 / r
                link_labels.add(li)
            t = [lat, lat, lat]
            t[d["axis"]] = float(out[li])
        if d["kind"] != "patch" or int(d["lat"]) in axes0:
            axes[li] = tuple(t)
    edges, n_edge = None, 0
    E = B.get("edges")
    if E is not None and len(E["i"]):
        con = E["con"]
        ka_c, kb_c = v[con["la"]], v[con["lb"]]
        on = (ka_c >= contrast * max(k_m0, 1e-300)) & (kb_c >= contrast * max(k_m0, 1e-300))
        if on.any():
            rc_c = np.array([float(rc_lab(int(x), int(y))) if rc_lab is not None else 0.0
                             for x, y in zip(con["la"], con["lb"])])
            g_c = np.where(on, _edge_g(con, ka_c, kb_c, k_m0, rc_c, h_m, t0), 0.0) / (con["na"] * con["nb"])
            ge = g_c[E["c"]]
            k = ge > 0
            edges = {"i": E["i"][k], "j": E["j"][k], "d": E["d"][k], "s": E["s"][k], "g": ge[k] / h_m}
            n_edge = int(on.sum())
    return {"vals": out, "axes": axes, "links": link_labels, "sat": len(sat), "patch_rc": patch_rc, "gaps": gaps,
            "edges": edges, "edge_contacts": n_edge}


def _floor_c(r_spot, r_lat):
    """r_spot - r_lat, not below 5 % of r_spot (by magnitude), for complex values (_link_g)."""
    d = r_spot - r_lat
    return np.where(np.abs(d) < 0.05 * np.abs(r_spot), 0.05 * r_spot, d)


def _annulus_c(k_m, k_p, reff, gap, t0, rc):
    """contacts.annulus for a complex matrix admittivity: its magnitude's, turned to the matrix's phase."""
    from .solvers import contacts as CT
    am = abs(complex(k_m))
    if am == 0.0:
        return 0.0
    return (np.asarray(CT.annulus(am, np.abs(k_p), reff, gap, t0, am * rc * 1e6), float) * (complex(k_m) / am))


def values_c(B, kap, rc_lab=None, contrast=1e3, rcpair=None):
    """values() at one frequency of the EMI sweep (complex_cond, 5.17.2): kap the complex admittivity of every base
    label, rcpair the complex three-index table of the films (pipeline.emi_inputs). Every value is the one the
    electrical conductivity's solve takes, in complex arithmetic - a gap voxel the gap's layers in series, a
    contact the spot (Holm, R_c,e over it) less the lattice's spreading plus the annulus; the choices that compare
    two values (which contacts take part, which gaps are bridged, the floor of a spot) are made on their
    magnitudes. Returns {"vx" (3, labels) each label's value along x, y and z, "links", "patch_rc", "gaps",
    "edges" (g complex), "edge_contacts", "sat"}."""
    kap = np.asarray(kap, np.complex128)
    nb = B["nbase"]
    h_m = B["h_um"] * 1e-6
    t0 = B["t0_um"]
    desc = B["desc"]
    vx = np.zeros((3, nb + len(desc)), np.complex128)
    vx[:, :nb] = kap[None, :]
    link_labels, gaps, patch_rc, sat = set(), set(), {}, set()
    k_m0 = complex(kap[0])
    am0 = max(abs(k_m0), 1e-300)
    rc3 = rcpair is not None and np.ndim(rcpair) == 3
    for i, d in enumerate(desc):
        li = nb + i
        lat = complex(kap[d["lat"]])
        ka, kb = complex(kap[d["la"]]), complex(kap[d["lb"]])
        uses = abs(ka) >= contrast * am0 and abs(kb) >= contrast * am0
        vx[:, li] = lat
        if d["kind"] == "gap":
            for e in [d] + d.get("more", []):
                ka_, kb_ = complex(kap[e["la"]]), complex(kap[e["lb"]])
                if abs(ka_) >= GAP_CONTRAST * abs(lat) and abs(kb_) >= GAP_CONTRAST * abs(lat):
                    vx[e["axis"], li] = 1.0 / (e["ua"] / ka_ + e["ub"] / kb_ + e["s"] / lat)
        elif d["kind"] == "patch":
            if uses and rc3:
                link_labels.add(li)
                if d["side"] == 0:
                    rows = d["rows"]
                    rc = float(rc_lab(d["la"], d["lb"])) if rc_lab is not None else 0.0
                    a = rows[:, 0] * 1e-6
                    n = np.maximum(rows[:, 3], 1.0)
                    r_spot = 1.0 / (4.0 * ka * a) + 1.0 / (4.0 * kb * a) + rc / (math.pi * a * a)
                    r_lat = C_VOX * (1.0 / ka + 1.0 / kb) / (h_m * np.sqrt(n))
                    g = 1.0 / _floor_c(r_spot, r_lat) + 1e-6 * _annulus_c(k_m0, min(abs(ka), abs(kb)), rows[:, 1],
                                                                           rows[:, 2], t0, rc)
                    share = complex(np.sum(g) / rows[:, 3].sum())
                    base = 0.5 / ka + 0.5 / kb
                    g_film = h_m / (base + np.asarray(rcpair, np.complex128)[d["la"], d["lb"], :])
                    tot = share + g_film
                    row = h_m / tot - base
                    full = np.abs(h_m / tot) <= abs(base)          # more than a filler face carries
                    if full.any():
                        sat.update(d.get("lids", ()))
                    patch_rc[d["pid"]] = np.where(full, 0.0, row)
        else:                                                                  # a resin voxel of a patch
            if uses:
                rows = d["rows"]
                rc = float(rc_lab(d["la"], d["lb"])) if rc_lab is not None else 0.0
                a = rows[:, 0] * 1e-6
                n = np.maximum(rows[:, 3], 1.0)
                r_spot = 1.0 / (4.0 * ka * a) + 1.0 / (4.0 * kb * a) + rc / (math.pi * a * a)
                r_lat = C_VOX * (1.0 / ka + 1.0 / kb) / (h_m * np.sqrt(n))
                g = 1.0 / _floor_c(r_spot, r_lat) + 1e-6 * _annulus_c(lat, min(abs(ka), abs(kb)), rows[:, 1],
                                                                       rows[:, 2], t0, rc)
                share = complex(np.sum(g) / rows[:, 3].sum())
                r = (h_m / share - 0.5 / ka - 0.5 / kb) / int(d["len"])
                big = ka if abs(ka) >= abs(kb) else kb
                if abs(r) < 1.0 / abs(big):
                    r = 1.0 / big
                    sat.update(d.get("lids", ()))
                vx[d["axis"], li] = 1.0 / r
                link_labels.add(li)
    edges, n_edge = None, 0
    E = B.get("edges")
    if E is not None and len(E["i"]):
        con = E["con"]
        ka_c, kb_c = kap[con["la"]], kap[con["lb"]]
        on = (np.abs(ka_c) >= contrast * am0) & (np.abs(kb_c) >= contrast * am0)
        if on.any():
            rc_c = np.array([float(rc_lab(int(x), int(y))) if rc_lab is not None else 0.0
                             for x, y in zip(con["la"], con["lb"])])
            a = con["a"] * 1e-6
            r_spot = 1.0 / (4.0 * ka_c * a) + 1.0 / (4.0 * kb_c * a) + rc_c / (math.pi * a * a)
            r_lat = C_VOX * (1.0 / (ka_c * np.sqrt(con["na"])) + 1.0 / (kb_c * np.sqrt(con["nb"]))) / h_m
            g = 1.0 / _floor_c(r_spot, r_lat) + 1e-6 * _annulus_c(k_m0, np.minimum(np.abs(ka_c), np.abs(kb_c)),
                                                                   con["reff"], con["gap"], t0, rc_c)
            g_c = np.where(on, g, 0.0) / (con["na"] * con["nb"])
            ge = g_c[E["c"]]
            k = np.abs(ge) > 0
            edges = {"i": E["i"][k], "j": E["j"][k], "d": E["d"][k], "s": E["s"][k], "g": ge[k] / h_m}
            n_edge = int(on.sum())
    return {"vx": vx, "links": link_labels, "sat": len(sat), "patch_rc": patch_rc, "gaps": gaps, "edges": edges,
            "edge_contacts": n_edge}


def fold(B, per_label):
    """A per-label quantity of a bridged solve (energy shares) on the base labels: each bridge label counts as the
    material it stands for (a gap voxel and a resin column as the resin, a patch voxel as its particle)."""
    x = np.asarray(per_label, float)
    nb = B["nbase"]
    if len(x) <= nb:
        return list(x)
    out = np.zeros(nb)
    out[:nb] = x[:nb]
    for i, d in enumerate(B["desc"]):
        if nb + i < len(x):
            out[int(d["lat"])] += x[nb + i]
    return out.tolist()


def extend_pairs(B, rpair, rcpair, link_labels, patch_rc, gaps=()):
    """The interface (rpair, per voxel size) and contact tables (rcpair, two or three indices) of a solve, grown to
    the bridge labels: a bridge label takes the rows of the material it stands for; the faces of a patch whose
    contact takes part carry the spot's share beside their film (patch_rc), and a column's voxels meet the two
    particles without an interface resistance (the spot carries what lies between), and so do the gap voxels that
    carry the film's interfaces along their axis (gaps; on their sides as well - a gap voxel meets the particles it
    joins mostly along its axis)."""
    nb = B["nbase"]
    desc = B["desc"]
    nn = nb + len(desc)
    src = np.arange(nn)
    for i, d in enumerate(desc):
        src[nb + i] = d["lat"]
    rp = None
    if rpair is not None:
        rp = np.asarray(rpair, float)[np.ix_(src, src)].copy()
        for i, d in enumerate(desc):
            li = nb + i
            if (li in link_labels and d["kind"] == "chain") or li in gaps:
                for lab in {d["la"], d["lb"], *(x for e in d.get("more", ()) for x in (e["la"], e["lb"]))}:
                    rp[li, lab] = rp[lab, li] = 0.0
    rc = None
    if rcpair is not None:
        rcpair = np.asarray(rcpair, np.complex128 if np.iscomplexobj(rcpair) else float)
        rc = (rcpair[np.ix_(src, src)] if rcpair.ndim == 2
              else rcpair[np.ix_(src, src, np.arange(rcpair.shape[2]))]).copy()
        if rc.ndim == 3:
            sides = {}
            for i, d in enumerate(desc):
                if d["kind"] == "patch" and nb + i in link_labels:
                    sides.setdefault(d["pid"], {})[d["side"]] = nb + i
            for pid, sd in sides.items():
                row = patch_rc.get(pid)
                if row is None:
                    continue
                x = sd.get(0)
                y = sd.get(1, x)
                rc[x, y, :] = row
                rc[y, x, :] = row
    return rp, rc


def contrast(labels_c, v_ext, axes, link_labels, direction, cap, cache, film=False, edges=None):
    """conduction.contrast_policy with the bridges: the high phases percolate through the link voxels and the links
    from voxel to voxel (edges, values()) too, and every axis value of label_axes is limited as the values are.
    Where they do not percolate the links are limited with the conductors they join: a link left at the metal's
    conductance beside the metal lowered to cap x the matrix made the operator singular in practice (silver flakes
    through their plane: 2.8e-7 S/m instead of the resin's few 1e-13). Returns (values, label_axes, policy, edges -
    the links the solve takes)."""
    from .solvers import conduction as CD
    v = np.asarray(v_ext, float)
    ax_vals = np.array([x for t in axes.values() for x in t], float) if axes else np.zeros(0)
    allv = np.concatenate([v, ax_vals])
    vmax = float(allv.max())
    vmin = float(allv[allv > 0].min())
    v = np.maximum(v, vmin)
    if vmax / vmin <= cap:
        return v, axes, "none", edges
    if "wraps" not in cache:
        high = set(np.nonzero(v >= vmax / 1e3)[0].tolist()) | set(int(x) for x in link_labels)
        hm = np.isin(labels_c, np.array(sorted(high), np.int64))
        lk = None
        if edges is not None and len(edges["i"]):
            hf = hm.reshape(-1)
            k = hf[edges["i"]] & hf[edges["j"]]
            lk = (edges["i"][k], edges["j"][k], edges["s"][k])
        wr = list(CD.wrapping_axes(hm, links=lk))
        if film:
            wr[2] = CD.spans_z(hm, links=lk)
        cache["wraps"] = wr
    if cache["wraps"][direction]:
        lo = vmax / cap
        return np.maximum(v, lo), {k: tuple(max(x, lo) for x in t) for k, t in axes.items()}, "network", edges
    hi = vmin * cap
    if edges is not None and len(edges["i"]):
        edges = dict(edges, g=np.minimum(np.asarray(edges["g"], float), hi))
    return np.minimum(v, hi), {k: tuple(min(x, hi) for x in t) for k, t in axes.items()}, "dispersed", edges
