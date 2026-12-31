"""Contacts between particles on the tetrahedral mesh (5.13.0): one network of the structure for every property
solved there - the thermal and electrical conductivity, the permittivity, the permeability and the elasticity.

Why. Electrons cross from one particle to the next only where the two touch; a resin film of a few nanometres
already insulates. A structure drawn by the generator keeps its particles apart - random placement and the
relaxation of overlaps leave almost every pair a resin gap apart: silver spheres of 5 um at 45 vol% have 0.10
pairs per particle closer than 7.5 nm, and their contact network does not cross the cell. A cured composite of
micrometre particles is not like that: the particles flocculate in the uncured resin (van der Waals attraction
between metal particles across a polymer is thousands of kT at these sizes) and the cure shrinkage presses them
together - the conductivity of isotropic conductive adhesives appears with the cure, not before. On the voxels the
same structure conducts only because two particles in neighbouring voxels share a face: the contact distance is the
voxel, and the conductivity falls from 8.9e5 S/m (48^3) to 1.0e5 (96^3) to 1e-12 (192^3) on one and the same
arrangement. The contacts are a property of the structure, not of the property solved: the heat, the flux of a
permittivity or a permeability and the load cross the same contacts.

What. The contacts are taken from the particles' exact shapes, not from the grid:

* every pair of particles is measured along the line of its centres on the exact shapes (exact for spheres; for
  other shapes the centre-line gap, at least the narrowest one);
* the contacts of the cured part are the closest pairs (relative to their size), as many as the rule asks:
  - "auto": the mean number of contacts per particle Z = Z_max phi / phi_m (Bueche 1972, J. Appl. Phys. 43,
    4837; Janzen 1975, J. Appl. Phys. 46, 966), Z_max the contacts of the jammed packing - 6 for spheres, up to
    10 for elongated or flat particles (Donev et al. 2004) - and phi_m the maximum packing of the filler (the random
    close packing of spheres, Farr-Groot; the jammed packing of other shapes), so that the network forms at Cp = 1.5
    contacts per particle - the value Gurland measured for random dispersions of spheres (Trans. Metall. Soc. AIME
    236 (1966) 642) - at phi_c = 1.5 phi_m / 6 = 0.159 for equal spheres (Sancaktar and Bai, Polymers 3 (2011)
    427, doi:10.3390/polym3010427, eqs. 1-3);
  - "touching": only the pairs the structure has touching (a film at the thinnest width t0, 1.5 t0 at most);
  - a number: that many contacts per particle;
* a contact is a spot of radius a = sqrt(2 R_eff t0) - where two surfaces of radii R_a, R_b
  (R_eff = R_a R_b / (R_a + R_b)) that touch are closer than the thinnest film - in which the two particles meet:
  - conduction (conduction_links): the constriction resistance of Holm, 1 / (4 k a) on each side, and the contact
    resistance per area (R_c,e electrical, R_c thermal) over pi a^2 in series (R. Holm, Electric Contacts, 4th ed.,
    Springer 1967, doi:10.1007/978-3-662-06688-1);
  - elasticity (elastic_links): bonded at small strain (the cure presses the particles together), the incremental
    stiffness of the spot, 2 E* a along the normal and 8 G* a across it (K. L. Johnson, Contact Mechanics,
    Cambridge University Press 1985, doi:10.1017/CBO9781139171731; R. D. Mindlin, J. Appl. Mech. 16, 259 (1949),
    doi:10.1115/1.4009973) - the normal one the analogue of Holm's constriction (J. R. Barber, Proc. R. Soc. Lond.
    A 459, 53 (2003), doi:10.1098/rspa.2002.1038);
  - around the spot the gap the structure has drawn closes through the matrix film (annulus): 2 pi k_m R_eff
    ln((g0 + c) / (t0 + c)) for a film that conducts k_m / (g + c) per area - (lambda + 2 mu) / g and mu / g for the
    elasticity, as the mesh's films - limited where the particles' own constriction governs (G. K. Batchelor,
    R. W. O'Brien, Proc. R. Soc. Lond. A 355, 313 (1977), doi:10.1098/rspa.1977.0100). Nil for the electrical
    conductivity (the resin insulates) and for a pair drawn touching (the mesh has its films). Checked: a simple
    cubic cell of spheres drawn 50 nm apart with all six neighbours as contacts conducts within 3-3.5 % of the same
    spheres drawn touching (alumina, iron in epoxy) and is within 1.3 % as stiff (alumina in a soft matrix);
* the particles that form contacts are the conductive fillers (metals, carbon: an electrical conductivity of at
  least 100 S/m and 1e3 x the matrix's), which flocculate in the uncured resin - the case the model was derived and measured for - and,
  on request, every filler (a pressed or sintered powder); the others keep the arrangement as drawn (glass spheres
  in a cast epoxy: Smith's measured 7.94 GPa is met as drawn, 8.15, and missed with Auto contacts among them, 10.9);
* in a property a pair takes part where both values are at least twice the matrix's (a thousand times for the
  electrical conductivity, whose matrix insulates);
* on the mesh a contact joins the vertices of particle a near the contact point to those of particle b; the
  spreading the mesh adds from that patch (about 1 / (2 pi k r_p) a side, and its elastic analogue) is taken off the
  spot, so that the contact does not depend on the grid.

Reductions: the contacts are the closest pairs of the structure as drawn (the particles are not moved: the drawn
gap of a contact is closed through the film around it, not by moving the particles); the spot radius is geometric
(no contact force; at the cure's shrinkage stress the Hertz radius of micrometre particles is of the same order);
the annulus takes the two surfaces as spheres of the particles' local radius (flat faces in contact are carried
as spheres of their thickness - an underestimate); a network the closest pairs do not describe (aligned fibres,
segregated networks) takes a number of contacts, or a calibration to a measurement.
"""
from __future__ import annotations

import math

import numpy as np
from numba import njit

from .. import shapes as SH
from . import tetfem as TF

Z_MAX = 6.0          # contacts per particle at the random close packing (Bueche 1972, Janzen 1975)
CP_GURLAND = 1.5     # contacts per particle at the onset of the network, random dispersion of spheres (Gurland 1966)
PATCH_H = float(__import__("os").environ.get("MPSIM_PATCHH", "2.5"))  # the patch radius in lattice spacings
PATCH_R = float(__import__("os").environ.get("MPSIM_PATCHR", "0.3"))  # ... and in particle radii
C_MESH = float(__import__("os").environ.get("MPSIM_CMESH", "1.0"))   # the mesh's spreading from a patch, x 1/(2 pi sigma rp)


@njit(cache=True)
def _exit_at(m, cx, cy, cz, ax, ay, az, bx, by, bz, codes, R, P, planes, nfaces):
    """Where the segment a -> b leaves particle m drawn at the centre (cx, cy, cz) - no periodic wrap, so that a
    particle and its own image are two shapes: the share of the way, by bisection on the exact shape."""
    lo, hi = 0.0, 1.0
    for _ in range(24):
        t = 0.5 * (lo + hi)
        dx = ax + t * (bx - ax) - cx
        dy = ay + t * (by - ay) - cy
        dz = az + t * (bz - az) - cz
        lx = R[m, 0, 0] * dx + R[m, 0, 1] * dy + R[m, 0, 2] * dz
        ly = R[m, 1, 0] * dx + R[m, 1, 1] * dy + R[m, 1, 2] * dz
        lz = R[m, 2, 0] * dx + R[m, 2, 1] * dy + R[m, 2, 2] * dz
        if SH.inside_local(codes[m], lx, ly, lz, P[m], planes, nfaces, 0.0):
            lo = t
        else:
            hi = t
    return 0.5 * (lo + hi)


@njit(cache=True)
def _line_gaps(pa, pb, dvec, codes, centers, R, P, planes, nfaces, Lg, gper, nk, gap, frac):
    """The gap of every pair along the line of its centres on the exact shapes (negative: an overlap), and where
    on the line (share of the way from a's centre) the gap's middle lies. b is drawn at a's centre + dvec."""
    for q in range(len(pa)):
        a, b = pa[q], pb[q]
        ax, ay, az = centers[a, 0], centers[a, 1], centers[a, 2]
        bx, by, bz = ax + dvec[q, 0], ay + dvec[q, 1], az + dvec[q, 2]
        D = math.sqrt(dvec[q, 0] ** 2 + dvec[q, 1] ** 2 + dvec[q, 2] ** 2)
        if D <= 0.0:
            gap[q] = 0.0
            frac[q] = 0.5
            continue
        t1 = _exit_at(a, ax, ay, az, ax, ay, az, bx, by, bz, codes, R, P, planes, nfaces)
        t2 = 1.0 - _exit_at(b, bx, by, bz, bx, by, bz, ax, ay, az, codes, R, P, planes, nfaces)
        gap[q] = (t2 - t1) * D
        frac[q] = 0.5 * (t1 + t2)


def pairs(ginfo, Lg, gper, conductive, reach=0.5):
    """The pairs of conductive particles whose bounding spheres come within `reach` x the smaller particle's
    smallest dimension of each other, with their centre-line gap (um, negative: overlap), the contact point (um),
    the vector between the centres (b from a, nearest image) and the local radii of the two surfaces (um).
    conductive: per particle, whether it takes part."""
    from scipy.spatial import cKDTree
    parts = ginfo["particles"]
    n = len(parts["codes"])
    meta = ginfo.get("poly_meta")
    rmin = np.array([0.5 * SH.min_dim(int(c), P, meta) for c, P in zip(parts["codes"], parts["P"])], float)
    rc = np.array([SH.circumradius(int(c), P) for c, P in zip(parts["codes"], parts["P"])], float)
    box = np.array([Lg[a] if gper[a] else 1e9 * max(Lg) for a in range(3)])
    cen = np.asarray(parts["centers"], float)
    c = np.column_stack([np.mod(cen[:, a], box[a]) if gper[a] else cen[:, a] for a in range(3)])
    idx = np.flatnonzero(np.asarray(conductive, bool))
    empty = {"a": np.zeros(0, np.int64), "b": np.zeros(0, np.int64), "gap": np.zeros(0), "point": np.zeros((0, 3)),
             "dvec": np.zeros((0, 3)), "ra": np.zeros(0), "rb": np.zeros(0), "n": int(len(idx))}
    if len(idx) < 1:
        return empty
    rmax = float(rc[idx].max())
    rr = 2.0 * rmax + reach * 2.0 * float(rmin[idx].max())
    small = any(gper[ax_] and box[ax_] < 2.0 * rr for ax_ in range(3))
    if len(idx) < 2 and not small:
        return empty
    if small:
        # a cell that holds few particles: a particle can meet its own periodic image, or another particle through
        # more than one image - every image within reach is listed (a and -a once each)
        sh = [np.arange(-1, 2) if gper[ax_] else np.zeros(1, int) for ax_ in range(3)]
        shifts = np.array([[i, j, k] for i in sh[0] for j in sh[1] for k in sh[2]], float)
        al, bl, dl, order = [], [], [], []
        here = cKDTree(c[idx])
        for m_, s_ in enumerate(shifts):
            # the particles of the cell against those of one image of it (up to 5.19.0 a loop over every pair and image in
            # Python: 5 min for 2,500 polyhedra)
            q = here.sparse_distance_matrix(cKDTree(c[idx] + s_ * box), rr, output_type="ndarray")
            i, j = q["i"].astype(np.int64), q["j"].astype(np.int64)
            ok = (i < j) if (not s_.any() or tuple(s_) < (0, 0, 0)) else (i <= j)
            i, j = i[ok], j[ok]
            al.append(i)
            bl.append(j)
            dl.append(c[idx[j]] + s_ * box - c[idx[i]])
            order.append(np.full(len(i), m_, np.int64))
        i, j, m_ = np.concatenate(al), np.concatenate(bl), np.concatenate(order)
        if not len(i):
            return empty
        o_ = np.lexsort((m_, j, i))
        al, bl, dl = idx[i[o_]], idx[j[o_]], np.concatenate(dl)[o_]
        a, b, d = np.array(al, np.int64), np.array(bl, np.int64), np.array(dl, float)
    else:
        tree = cKDTree(c[idx], boxsize=box)
        cand = tree.query_pairs(rr, output_type="ndarray")
        if not len(cand):
            return empty
        a, b = idx[cand[:, 0]], idx[cand[:, 1]]
        d = c[b] - c[a]
        for ax_ in range(3):
            if gper[ax_]:
                d[:, ax_] -= box[ax_] * np.round(d[:, ax_] / box[ax_])
    dist = np.sqrt((d * d).sum(1))
    keep = dist <= rc[a] + rc[b] + reach * 2.0 * np.minimum(rmin[a], rmin[b])
    a, b, d = a[keep], b[keep], d[keep]
    gap = np.zeros(len(a))
    frac = np.zeros(len(a))
    planes, nfaces = ginfo["planes"]
    nk = TF.no_necks(n)
    _line_gaps(a.astype(np.int64), b.astype(np.int64), np.ascontiguousarray(d), parts["codes"].astype(np.int64), cen,
               np.ascontiguousarray(parts["R"], float), np.ascontiguousarray(parts["P"], float), planes, nfaces,
               np.asarray(Lg, float), np.asarray(gper, np.bool_), nk, gap, frac)
    point = cen[a] + d * frac[:, None]
    for ax_ in range(3):
        if gper[ax_]:
            point[:, ax_] = np.mod(point[:, ax_], box[ax_])
    return {"a": a.astype(np.int64), "b": b.astype(np.int64), "gap": gap, "point": point, "dvec": d,
            "ra": rmin[a], "rb": rmin[b], "n": int(len(idx))}


def z_max(codes, P, planes, nfaces):
    """The contacts per particle of a jammed packing of these shapes: 6 for spheres, about 10 for elongated or flat
    particles - Donev et al. measured Z ~ 10 for jammed spheroids against 6 for spheres (Science 303, 990 (2004),
    doi:10.1126/science.1093010; 10 is the isostatic count of a particle with five degrees of freedom) - rising from
    6 to 10 as the longest over the shortest dimension goes from 1 to 1.5. The mean over the particles."""
    out = []
    for c, p_ in zip(codes, P):
        if int(c) == 0:
            out.append(6.0)
            continue
        h = np.asarray(SH.local_half_extents(int(c), p_, planes, nfaces), float)
        alpha = float(h.max() / max(h.min(), 1e-12))
        out.append(6.0 + 4.0 * min(1.0, max(alpha - 1.0, 0.0) / 0.5))
    return float(np.mean(out)) if out else Z_MAX


def choose(pr, rule, t0_um, phi, phi_m, joined=0, zmax=Z_MAX):
    """The contacts of the cured part among the pairs: rule "auto" (Z = 6 phi / phi_m), "touching" (gap <= 1.5 t0)
    or a number of contacts per particle. The closest pairs first, relative to their size (the gap over
    2 R_eff - flocculation and shrinkage close the narrowest gaps first). Returns (selected indices, info)."""
    n = pr["n"]
    m = len(pr["gap"])
    reff = pr["ra"] * pr["rb"] / np.maximum(pr["ra"] + pr["rb"], 1e-300)
    rel = pr["gap"] / np.maximum(2.0 * reff, 1e-300)
    order = np.argsort(rel, kind="stable")
    touching = int(np.count_nonzero(pr["gap"] <= 1.5 * t0_um))
    info = {"rule": rule, "n_particles": int(n), "touching": touching, "pairs_measured": int(m)}
    if rule == "touching":
        k = touching
        info["Z_target"] = 2.0 * k / max(n, 1)
        sel = np.flatnonzero(pr["gap"] <= 1.5 * t0_um)
    else:
        if rule == "auto":
            zt = float(zmax) * float(phi) / max(float(phi_m), 1e-9)
            info.update({"Z_max": float(zmax), "phi": float(phi), "phi_m": float(phi_m),
                         "phi_c": CP_GURLAND * phi_m / float(zmax)})
        else:
            zt = float(rule)
        info["Z_target"] = zt
        # the pairs the mesh joins already (overlap permitted, bonded) count towards the number asked
        k = max(int(round(0.5 * zt * n)) - int(joined), 0)
        # the pairs the structure has touching are contacts whatever the rule
        k = max(k, touching)
        sel = order[:min(k, m)]
    info["n_contacts"] = int(len(sel))
    info["joined"] = int(joined)
    info["Z"] = 2.0 * (len(sel) + int(joined)) / max(n, 1)
    if len(sel):
        info["gap_max_um"] = float(pr["gap"][sel].max())
        info["gap_rel_max"] = float(rel[sel].max())
    info["short"] = bool(len(sel) < k)
    return sel, info


def spans(n_all, a, b, dvec, Lg, gper):
    """Per axis, whether the contact network wraps the periodic cell (a path for the current across it): union-find
    with the displacement to the root; a loop that closes with a net shift of a cell length wraps."""
    par = np.arange(n_all)
    off = np.zeros((n_all, 3))

    def find(i):
        path = []
        o = np.zeros(3)
        while par[i] != i:
            path.append(i)
            i = par[i]
        root = i
        # compress: every node on the path gets its offset to the root
        acc = np.zeros(3)
        for j in reversed(path):
            acc = acc + off[j]
            off[j] = acc.copy()
            par[j] = root
        return root
    wraps = [False, False, False]
    for q in range(len(a)):
        i, j = int(a[q]), int(b[q])
        ri, rj = find(i), find(j)
        oi = off[i] if i != ri else np.zeros(3)
        oj = off[j] if j != rj else np.zeros(3)
        if ri != rj:
            par[rj] = ri
            off[rj] = oi + dvec[q] - oj
        else:
            loop = oi + dvec[q] - oj
            for ax_ in range(3):
                if gper[ax_] and abs(loop[ax_]) > 0.5 * Lg[ax_]:
                    wraps[ax_] = True
    return wraps


def network_sigma(pr, sel, sig_part, rc_pair, t0_um):
    """A lower estimate of the conductivity the contact network carries (S/m): its weakest contact over the mean
    particle size - the resin, raised for the solver, is held far below it."""
    if not len(sel):
        return 0.0
    rmax = 0.0
    dsum = 0.0
    for q in sel:
        a, b = int(pr["a"][q]), int(pr["b"][q])
        aa = _spot(pr, q, t0_um)
        r = (1.0 / (4.0 * sig_part[a] * aa * 1e-6) + 1.0 / (4.0 * sig_part[b] * aa * 1e-6)
             + float(rc_pair(a, b)) / (math.pi * (aa * 1e-6) ** 2))
        rmax = max(rmax, r)
        dsum += float(pr["ra"][q] + pr["rb"][q])
    return 1.0 / (rmax * (dsum / len(sel)) * 1e-6)


def _spot(pr, q, t0_um):
    """The spot radius of pair q: its own where the structure brings it (pr["spot"], the neck of a sintered contact),
    the closest approach's otherwise."""
    return float(pr["spot"][q]) if pr.get("spot") is not None else float(spot_radius(pr["ra"][q], pr["rb"][q], t0_um))


def spot_radius(ra, rb, t0_um):
    """The radius (um) of the spot where two surfaces of radii ra, rb that touch are closer than t0."""
    reff = ra * rb / np.maximum(ra + rb, 1e-300)
    return np.sqrt(2.0 * reff * t0_um)


def patches(mesh, ginfo, pr, sel, t0_um, patch_h=None):
    """Per contact (the pairs sel), where it joins the mesh: (the vertices of a near the contact point, those of b,
    the patch radius rp in um), or None where a side found no vertex. The patch of a particle is its vertices within
    rp of its own surface point of the contact - the contact point (the middle of the gap on the line of the
    centres) moved half the gap towards the particle - 0.3 of the smaller particle's radius (where the spreading of a
    hemisphere meets the exact result of touching spheres within 2 %, self-test), at least 2.5 lattice spacings and
    1.5 spot radii - inside the particle and on its side of the contact point. The same for every property: kept
    with the mesh. (Up to 5.17.1 both sides were looked for around the middle of the gap: a contact of the network
    across a gap wider than about 2 rp found no vertex there, depending on the mesh - nickel rods 12 vol% kept 28 of
    their 29 contacts on cells of 0.3 um and 16 on cells of 0.2 um, an insulator of 1.3 S/m against 3e4.)"""
    from scipy.spatial import cKDTree
    pts = np.asarray(mesh["points"], float)
    per, L = mesh["per"], np.asarray(mesh["L"], float)
    box = np.array([L[a] if per[a] else 1e9 * max(L) for a in range(3)])
    p_in = np.column_stack([np.mod(pts[:, a], box[a]) if per[a] else pts[:, a] for a in range(3)])
    tree = cKDTree(p_in, boxsize=box)
    parts = ginfo["particles"]
    codes = parts["codes"].astype(np.int64)
    cen = np.asarray(parts["centers"], float)
    Rm = np.ascontiguousarray(parts["R"], float)
    Pm = np.ascontiguousarray(parts["P"], float)
    planes, nfaces = ginfo["planes"]
    Lg = np.asarray(mesh["L"], float)
    gper = np.asarray(per, np.bool_)
    h = float(mesh["h"])
    out = []
    for q in sel:
        a, b = int(pr["a"][q]), int(pr["b"][q])
        x = pr["point"][q]
        aa = _spot(pr, q, t0_um)
        rp = max((PATCH_H if patch_h is None else patch_h) * h, PATCH_R * min(float(pr["ra"][q]), float(pr["rb"][q])),
                 1.5 * aa)
        dv = np.asarray(pr["dvec"][q], float)
        u_ = dv / max(float(np.linalg.norm(dv)), 1e-300)
        margin = max(3.0 * t0_um, 0.05 * h)
        half = 0.5 * max(float(pr["gap"][q]), 0.0)
        sides = []
        for m, sgn in ((a, -1.0), (b, 1.0)):
            # the vertices of this side of the contact: in the particle, on its side of the contact point (a
            # particle can meet its own periodic image); a point on the surface counts, tested a hair inwards.
            # Looked for around the particle's own surface point, half the gap from the contact point.
            xs = x + sgn * u_ * half
            mine = []
            cand = tree.query_ball_point(np.mod(xs, box), rp)
            for attempt in range(2):
                for v in cand:
                    y = pts[v]
                    rel = y - x
                    for ax_ in range(3):
                        if per[ax_]:
                            rel[ax_] -= box[ax_] * math.floor(rel[ax_] / box[ax_] + 0.5)
                    # only vertices a little into the particle: at a film of zero width the two particles'
                    # surface vertices lie at the same point
                    if sgn * float(rel @ u_) < margin:
                        continue
                    yy = y + sgn * u_ * 1e-5 * max(float(np.linalg.norm(rel)), 1e-3)
                    if TF._inside_by(m, yy[0], yy[1], yy[2], codes, cen, Rm, Pm, planes, nfaces, Lg, gper, 0.0):
                        mine.append(int(v))
                if mine or attempt:
                    break
                _, vv = tree.query(np.mod(xs + sgn * u_ * rp, box), k=min(64, len(pts)))
                cand = [int(v) for v in np.atleast_1d(vv)]
            sides.append(np.asarray(mine[:1] if attempt and mine else mine, np.int64))
        out.append((sides[0], sides[1], rp) if len(sides[0]) and len(sides[1]) else None)
    return out


def annulus(k_m, k_p, reff_um, gap_um, t0_um, c_um=0.0):
    """What closing a pair's gap adds through the matrix around the contact (in k x um): the film between two
    surfaces of radius R_eff conducts k_m / (g + c) per area (c = k_m R_c), g = g0 + r^2 / 2 R_eff - closing the gap
    from its drawn g0 to the thinnest film t0 adds 2 pi k_m R_eff ln((g0 + c) / (t0 + c)). The particles limit it:
    a film thinner than 2 R_eff / alpha^2 (alpha = k_p / k_m) conducts no more, as their own constriction then
    governs (G. K. Batchelor, R. W. O'Brien, Proc. R. Soc. Lond. A 355, 313 (1977), doi:10.1098/rspa.1977.0100).
    Arrays or numbers; 0 where the pair was drawn touching or the particles conduct no better than the matrix."""
    k_m = np.asarray(k_m, float)
    alpha = np.asarray(k_p, float) / np.maximum(k_m, 1e-300)
    reff = np.asarray(reff_um, float)
    gs = 2.0 * reff / np.maximum(alpha, 1e-300) ** 2
    g_hi = np.maximum(np.minimum(np.asarray(gap_um, float), reff) + c_um, gs)
    g_lo = np.maximum(t0_um + np.asarray(c_um, float), gs)
    out = 2.0 * math.pi * k_m * reff * np.log(np.maximum(g_hi / g_lo, 1.0))
    return np.where(alpha > 1.0, out, 0.0)


def _share(A, B, w, cap=None):
    """A contact's conductance (or stiffness) w shared over every pair of its two patches' vertices: (a, b, w each)."""
    if cap is not None:
        # a patch of many vertices sampled evenly over the list (the ball query's order, spread over the volume)
        if len(A) > cap:
            A = A[np.linspace(0, len(A) - 1, cap).round().astype(int)]
        if len(B) > cap:
            B = B[np.linspace(0, len(B) - 1, cap).round().astype(int)]
    return np.repeat(A, len(B)), np.tile(B, len(A)), np.full(len(A) * len(B), w / (len(A) * len(B)))


def conduction_links(pr, sel, pats, k_part, k_m, rc_pair, t0_um, rc_scale=1.0, use=None, cap=96):
    """The contact elements of a conduction property on the mesh: (vertex of a, vertex of b, conductance in the
    stiffness' units k x um), the per-contact resistances (1/k x 1/m: ohm for the electrical conductivity, K/W for
    the thermal) and the contacts not meshed. k_part: per particle its value; k_m the matrix's; rc_pair(a, b): the
    contact resistance per area (ohm m^2, m^2K/W; 0 none); use: per contact of sel whether it takes part.

    A contact is a spot of radius a = sqrt(2 R_eff t0) - Holm's constriction 1 / (4 k a) on each side and R_c / pi a^2
    in series (R. Holm, Electric Contacts, 4th ed., Springer 1967) - and around it the closing of the drawn gap
    through the matrix (annulus); the mesh's own spreading from the patches, about 1 / (2 pi k rp) a side, is taken
    off the spot's resistance, so that the contact does not depend on the grid."""
    va, vb, g = [], [], []
    res = []
    n_short = 0
    for i, q in enumerate(sel):
        if use is not None and not use[i]:
            continue
        if pats[i] is None:
            n_short += 1
            continue
        a, b = int(pr["a"][q]), int(pr["b"][q])
        aa = _spot(pr, q, t0_um)
        rp = pats[i][2]
        sa, sb = float(k_part[a]), float(k_part[b])
        rc = float(rc_pair(a, b)) * float(rc_scale)
        r_spot = 1.0 / (4.0 * sa * aa * 1e-6) + 1.0 / (4.0 * sb * aa * 1e-6) + rc / (math.pi * (aa * 1e-6) ** 2)
        r_mesh = C_MESH * (1.0 / (2.0 * math.pi * sa * rp * 1e-6) + 1.0 / (2.0 * math.pi * sb * rp * 1e-6))
        g_spot = 1.0 / max(r_spot - r_mesh, 0.05 * r_spot)
        reff = float(pr["ra"][q] * pr["rb"][q] / max(pr["ra"][q] + pr["rb"][q], 1e-300))
        g_ann = 1e-6 * float(annulus(k_m, min(sa, sb), reff, float(pr["gap"][q]), t0_um, float(k_m) * rc * 1e6))
        res.append(1.0 / (1.0 / r_spot + g_ann))
        # up to `cap` vertices a side (a fine or graded mesh puts hundreds in a patch: the pairs grow as their square)
        x, y, w = _share(pats[i][0], pats[i][1], (g_spot + g_ann) * 1e6, cap=cap)    # S -> S/m x um
        va.append(x)
        vb.append(y)
        g.append(w)
    cat = (lambda x, t: np.concatenate(x).astype(t) if x else np.zeros(0, t))
    return cat(va, np.int64), cat(vb, np.int64), cat(g, float), np.asarray(res, float), n_short


def elastic_links(pr, sel, pats, E_part, nu_part, E_m, nu_m, t0_um, use=None, cap=32):
    """The contact elements of the elasticity: (vertex of a, vertex of b, normal and tangential stiffness in the
    stiffness' units GPa x um, the contact normal) and the contacts not meshed. A contact is the spot of the
    conduction, bonded at small strain (the cure presses the particles together): its normal stiffness 2 E* a
    (Hertz; 1/E* = (1 - nu_a^2)/E_a + (1 - nu_b^2)/E_b) and tangential 8 G* a (Mindlin, no slip; 1/G* = (2 - nu_a)/G_a +
    (2 - nu_b)/G_b) - the normal one the analogue of Holm's constriction (Barber 2003) - with the mesh's spreading
    from the patches taken off as in the conduction, and the closing of the drawn gap through the matrix film (normal
    stiffness (lambda + 2 mu) / g per area, tangential mu / g, as the mesh's films). Up to `cap` vertices a side."""
    lam_m = E_m * nu_m / ((1 + nu_m) * (1 - 2 * nu_m))
    mu_m = E_m / (2 * (1 + nu_m))
    M_m = lam_m + 2 * mu_m
    va, vb, kn, kt, nv = [], [], [], [], []
    n_short = 0
    for i, q in enumerate(sel):
        if use is not None and not use[i]:
            continue
        if pats[i] is None:
            n_short += 1
            continue
        a, b = int(pr["a"][q]), int(pr["b"][q])
        aa = _spot(pr, q, t0_um)
        rp = pats[i][2]
        Ea, Eb, na, nb = float(E_part[a]), float(E_part[b]), float(nu_part[a]), float(nu_part[b])
        Ga, Gb = Ea / (2 * (1 + na)), Eb / (2 * (1 + nb))
        cn = (1 - na * na) / (2 * Ea * aa) + (1 - nb * nb) / (2 * Eb * aa)
        ct = (2 - na) / (8 * Ga * aa) + (2 - nb) / (8 * Gb * aa)
        cn_m = C_MESH * ((1 - na * na) / (math.pi * Ea * rp) + (1 - nb * nb) / (math.pi * Eb * rp))
        ct_m = C_MESH * ((2 - na) / (4 * math.pi * Ga * rp) + (2 - nb) / (4 * math.pi * Gb * rp))
        reff = float(pr["ra"][q] * pr["rb"][q] / max(pr["ra"][q] + pr["rb"][q], 1e-300))
        gap = float(pr["gap"][q])
        # the particles' "conductivity" in the analogy: E / 2 (1 - nu^2) against the film's lambda + 2 mu, and
        # 2 G / (2 - nu) against its mu
        pn = min(Ea / (2 * (1 - na * na)), Eb / (2 * (1 - nb * nb)))
        pt = min(2 * Ga / (2 - na), 2 * Gb / (2 - nb))
        k_n = 1.0 / max(cn - cn_m, 0.05 * cn) + float(annulus(M_m, pn, reff, gap, t0_um))
        k_t = 1.0 / max(ct - ct_m, 0.05 * ct) + float(annulus(mu_m, pt, reff, gap, t0_um))
        dv = np.asarray(pr["dvec"][q], float)
        n_ = dv / max(float(np.linalg.norm(dv)), 1e-300)
        x, y, w = _share(pats[i][0], pats[i][1], k_n, cap=cap)
        va.append(x)
        vb.append(y)
        kn.append(w)
        kt.append(w * (k_t / k_n))
        nv.append(np.tile(n_, (len(w), 1)))
    cat = (lambda x, t: np.concatenate(x).astype(t) if x else np.zeros(0, t))
    return (cat(va, np.int64), cat(vb, np.int64), cat(kn, float), cat(kt, float),
            np.concatenate(nv) if nv else np.zeros((0, 3))), n_short
