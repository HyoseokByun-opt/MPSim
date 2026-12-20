"""Resin films between touching particles on the voxels (5.16.0): the voxel counterpart of the FEM's separated
contacts.

On the voxels two particles that touch - or overlap by the little the overlap Auto allows - share voxel faces, and
up to 5.15.0 they conducted through them as one solid. The FEM (tet_overlap "separate", 5.12.0) separates every such
pair by a resin film: the thinnest film t0 at the closest point, and beside it the gap the two curved surfaces open,
each pair moved apart by its deepest overlap so that no film is thinner than t0. Its conduction through the film is
then that of the film (k_m / gap), and away from the contact the gap is resolved by the mesh.

The voxel version does the same on the faces two particles share. Every such face carries the resistance of the
resin its axis crosses, film / k_film, with

    film = max(t0, gap) / |n_ax|,    gap = sd_a(p) + sd_b(p) + shift_ab

sd the signed distance of the face centre p to each particle's surface (exact for spheres and capsules, the first
order of the shape function near the surface for the others), shift_ab the pair's deepest overlap: on the line
of the two centres, by bisection on the exact shapes, as the FEM moves the pair apart (tetfem._line_depths), and at
least the overlap the face centres see (-min over its faces of sd_a + sd_b) where the shapes overlap off that line;
and n the unit normal of the film at p (grad sd_a - grad sd_b), n_ax its component along the face's axis (AXIAL,
5.17.2). (Up to 5.17.1 the shift was the face centres' alone: a pair grown into its neighbour by less than a voxel
kept a film of t0 on its central faces and conducted as if joined - simple cubic spheres 1 % into each other at 10
voxels a diameter: 3.30 against 1.50 touching.) The film never thins below t0 - the closest approach the surfaces'
roughness allows - and is otherwise the gap itself: max(t0, gap), the FEM's rule (tetfem._tri_film). (Up to 5.17.1
it was t0 + gap, a film t0 thicker everywhere.)

Along the axis: across a film of normal n the faces of axis i number |n_i| / h^2 per unit of film area, so a face
that carries k_film |n_i| / gap gives the staircase sum_i n_i^2 k_film / gap = k_film / gap - the film's conductance,
whatever its slope, in the limit of perfectly conducting particles. With the normal gap on every face (up to 5.17.1)
a slanted film conducted sum_i |n_i| (up to 1.73) times too well as the grid resolved it: a simple cubic lattice of
touching alumina spheres in epoxy turned by atan(4/3) read +6 / +7 / +3 % above the same lattice aligned at 10 / 15 /
20 voxels a diameter; now -3 / 0 / -4 / -1 / -1 % at 10 / 15 / 20 / 30 / 40 (the FEM: 1.86-1.90 W/mK either way
from 20 cells). The resistances in series with a film (the two particles' R_int, R_c: rc_table) are crossed along the
axis alike, R / |n_ax|, by the mean of each class (stats["rn"]): with R_int 2e-7 m^2K/W the turned lattice read +1 /
+4 / +4 / +7 % above the aligned one with R on every face as if the film were square to it, now -4 / -2 / -2 / -1 %
(10 / 15 / 20 / 30). The gap voxels of bridges.py cross their gaps along the axis too.

The finite volume approaches the converged value from below, the FEM from above. Touching alumina spheres (60
vol%, t0 5 nm) give 2.00 / 2.05 / 2.08 / 2.10 / 2.12 W/mK at 10 / 15 / 20 / 30 / 45 voxels a diameter against the
FEM's 2.25 / 2.23 / 2.22 / 2.21 / 2.20 at 10 / 15 / 20 / 25 / 30; irregular polyhedra (55 vol%) 1.40 / 1.50 / 1.55 /
1.60 / 1.63 against 1.81 / 1.81 / 1.79 / 1.78 / 1.76 - their flat faces meet over areas whose thin resin the voxels
resolve slowly. The same particles 3 % of their size apart, where PuMA's plain voxels converge (1.130 and 1.119 at 100
voxels a diameter), read 1.00 / 1.06 / 1.08 / 1.11 / 1.12 (polyhedra) and 1.10 / 1.12 / 1.13 / 1.13 / 1.13 (spheres).
The normal gap read closer on a coarse grid (touching spheres 2.20 at 10 voxels) only because its over-count of
slanted films made up for the grid's deficit, and it read a structure differently when the structure was turned; the
planner therefore puts 20 voxels across a particle (Standard; Fast 10, Accurate 30) where touching particles conduct
through these films (rve.QUALITY res_film).
Away from the contact the gap grows past a voxel and the faces end; there the matrix voxels between the particles
carry the conduction, as the FEM's mesh does, and where a matrix voxel sits in a gap thinner than a voxel between two
particles its true resin length along the axis is given by bridges.py (gap voxels). The conductance of a contact
then follows the film, not the voxel size: for two touching spheres the faces sum to 2 pi R_eff k_m (1 + ln(h_n / t0))
(h_n the gap where they end), and the matrix voxels add the rest.

The film of a face is stored in the upper five bits of the contact mask (class 1..31 on a logarithmic scale of
gap / h from G_MIN to G_MAX; 0 = no film), so the mask stays one byte a voxel, and the solvers' contact resistance
table gains a third index, the class: rcpair[a, b, c] = film_c / k_film for c >= 1 and the contact resistance of
the pair of regions for c = 0 (a true contact). A voxel holds one class for its up to three contact faces (+x, +y,
+z): the geometric mean of their gaps.

Pairs without a film: particles of a phase whose overlap is permitted where they overlap (one solid there, as the
FEM's mesh joins them) and bonded necks - as on the FEM. Such particles that only come close keep a film like any
other pair: up to 5.17.1 they were joined wherever their voxels met, so a near miss under a voxel conducted as a joint
on the voxels and not on the FEM (nickel rods 12 vol%: 4.8e4 S/m on voxels of 0.3 um, 0.74e4 on 0.1 um). The contacts of the contact network of conductive fillers (pipeline.contact_network: metals
and carbons flocculate and touch) keep their films where they share faces, as the FEM's mesh keeps the films of a
pair drawn touching, and their contact spot (Holm's constriction and R_c / R_c,e over the spot, contacts.py) is
added beside them by bridges.py - on the voxels too, whether or not the pair shares a voxel face. (Up to 5.17.1 a
network contact conducted through the faces it happened to share, R_c over the voxel faces' area, and not at all
where it shared none: silver spheres of 5 um at 35 vol% on 8 voxels a diameter shared none and came out an
insulator, 9e-13 S/m against the FEM's 7.7e5; with the contact links 7.6e5.)
"""
import math

import numpy as np
from numba import njit, prange

NCLS = 32
AXIAL = True        # the film along the face's axis (5.17.2); False: the normal gap on every face (up to 5.17.1)
NAX_MIN = 1e-3      # |n_ax| floor: a face whose axis lies in the film's plane carries (almost) nothing across it
G_MIN = 1e-4
G_MAX = 4.0
_LQ = math.log(G_MAX / G_MIN) / (NCLS - 2)


def class_gaps():
    """gap / h of every class (index 0: no film)."""
    g = np.zeros(NCLS)
    g[1:] = G_MIN * np.exp(_LQ * np.arange(NCLS - 1))
    return g


def rc_table(rcpair, nlab, v_film, rfilm=None, rc_film=False, rn=None):
    """The three-index contact table of a solve: [a, b, 0] the contact resistance of the regions (rcpair, divided
    by the voxel size; zeros when None), [a, b, c] the film of class c (gap_c / v_film, per voxel size) plus
    rfilm[a, b] (per voxel size): the two filler-resin interfaces of the film, R_int of a + R_int of b, through
    which heat crosses a resin film as it crosses every other filler-resin surface (5.17.1; before, a film
    conducted as resin alone, so a filler's R_int left the heat its films carry untouched). rc_film (thermal
    solves): the contact resistance R_c in series with the film too, as on the FEM (tetfem.assemble: the film
    conducts k_m / (g + k_m (R_c + R_int,a + R_int,b))); before 5.17.2 the voxel solvers dropped R_c on a film.
    rn (film_mask's stats["rn"]): per class the factor of those resistances on its faces, 1 / mean |n_ax| of the
    faces of the class - a face crosses the film along its axis, where an interface of R per its own area is R / |n_ax|
    per face area, as the film's resin is gap / |n_ax| (AXIAL); the mean over a class keeps the class's total
    conductance where the resistances rule (5.17.2; before, R on every face as if the film were square to it)."""
    t = np.zeros((nlab, nlab, NCLS))
    if rcpair is not None:
        t[:, :, 0] = np.asarray(rcpair, float)
    t[:, :, 1:] = (class_gaps()[1:] / float(v_film))[None, None, :]
    f = np.ones(NCLS - 1) if rn is None else np.asarray(rn, float)[1:NCLS]
    if rfilm is not None:
        t[:, :, 1:] += np.asarray(rfilm, float)[:, :, None] * f[None, None, :]
    if rc_film and rcpair is not None:
        t[:, :, 1:] += np.asarray(rcpair, float)[:, :, None] * f[None, None, :]
    return t


@njit(cache=True, fastmath=True)
def _sd_local(code, x, y, z, P, planes, nfaces):
    """Signed distance of a point in the particle's frame to its surface (negative inside): exact for spheres and
    capsules, the faces' planes for polyhedra and the largest of the faces for cuboids and cylinders, and the first
    order of the shape function, (F - 1) / |grad F|, for ellipsoids and superellipsoids."""
    if code == 0:
        return math.sqrt(x * x + y * y + z * z) - P[0]
    if code == 1:
        a = P[0]
        c = P[1]
        b = P[2] if P[2] > 0.0 else P[0]
        F = math.sqrt(x * x / (a * a) + y * y / (b * b) + z * z / (c * c))
        if F < 1e-12:
            return -min(a, min(b, c))
        gx = x / (a * a * F)
        gy = y / (b * b * F)
        gz = z / (c * c * F)
        return (F - 1.0) / max(math.sqrt(gx * gx + gy * gy + gz * gz), 1e-300)
    if code == 2:
        return max(math.sqrt(x * x + y * y) - P[0], abs(z) - P[1])
    if code == 3:
        zc = min(max(z, -P[1]), P[1])
        dz = z - zc
        return math.sqrt(x * x + y * y + dz * dz) - P[0]
    if code == 4:
        return max(abs(x) - P[0], max(abs(y) - P[1], abs(z) - P[2]))
    if code == 5:
        a = P[0]
        b = P[1]
        c = P[2]
        n = P[3]
        ux = abs(x) / a
        uy = abs(y) / b
        uz = abs(z) / c
        S = ux ** n + uy ** n + uz ** n
        if S < 1e-300:
            return -min(a, min(b, c))
        F = S ** (1.0 / n)
        # dF/dx_i = F^(1-n) u_i^(n-1) / a_i
        q = F ** (1.0 - n)
        gx = q * ux ** (n - 1.0) / a
        gy = q * uy ** (n - 1.0) / b
        gz = q * uz ** (n - 1.0) / c
        return (F - 1.0) / max(math.sqrt(gx * gx + gy * gy + gz * gz), 1e-300)
    if code == 6:
        s = P[0]
        t = int(P[1])
        best = -1e300
        for f in range(nfaces[t]):
            d = planes[t, f, 0] * x + planes[t, f, 1] * y + planes[t, f, 2] * z - s * planes[t, f, 3]
            if d > best:
                best = d
        return best
    return 0.0


@njit(cache=True)
def _sd_world(p0, p1, p2, i, codes, centers, Rs, Ps, planes, nfaces, Lx, Ly, Lz, zper):
    dx = p0 - centers[i, 0]
    dy = p1 - centers[i, 1]
    dz = p2 - centers[i, 2]
    dx -= Lx * math.floor(dx / Lx + 0.5)
    dy -= Ly * math.floor(dy / Ly + 0.5)
    if zper:
        dz -= Lz * math.floor(dz / Lz + 0.5)
    R = Rs[i]
    x = R[0, 0] * dx + R[0, 1] * dy + R[0, 2] * dz
    y = R[1, 0] * dx + R[1, 1] * dy + R[1, 2] * dz
    z = R[2, 0] * dx + R[2, 1] * dy + R[2, 2] * dz
    return _sd_local(codes[i], x, y, z, Ps[i], planes, nfaces)


@njit(parallel=True, cache=True)
def _count_faces(owner, solid, zper, cnt):
    """Faces between two different solid particles, counted per x-slab and axis."""
    n0, n1, n2 = owner.shape
    for i in prange(n0):
        c0 = 0
        c1 = 0
        c2 = 0
        for j in range(n1):
            for k in range(n2):
                a = owner[i, j, k]
                if a <= 0 or solid[a - 1] == 0:
                    continue
                b = owner[(i + 1) % n0, j, k]
                if b > 0 and b != a and solid[b - 1] == 1:
                    c0 += 1
                b = owner[i, (j + 1) % n1, k]
                if b > 0 and b != a and solid[b - 1] == 1:
                    c1 += 1
                if k + 1 < n2 or zper:
                    b = owner[i, j, (k + 1) % n2]
                    if b > 0 and b != a and solid[b - 1] == 1:
                        c2 += 1
        cnt[i] = c0 + c1 + c2


@njit(parallel=True, cache=True)
def _list_faces(owner, solid, zper, start, fv, fax, fa, fb):
    n0, n1, n2 = owner.shape
    for i in prange(n0):
        q = start[i]
        for j in range(n1):
            for k in range(n2):
                a = owner[i, j, k]
                if a <= 0 or solid[a - 1] == 0:
                    continue
                for ax in range(3):
                    if ax == 0:
                        b = owner[(i + 1) % n0, j, k]
                    elif ax == 1:
                        b = owner[i, (j + 1) % n1, k]
                    else:
                        if k + 1 >= n2 and not zper:
                            continue
                        b = owner[i, j, (k + 1) % n2]
                    if b > 0 and b != a and solid[b - 1] == 1:
                        fv[q] = (i * n1 + j) * n2 + k
                        fax[q] = ax
                        fa[q] = a - 1
                        fb[q] = b - 1
                        q += 1


@njit(parallel=True, cache=True)
def _face_gaps(fv, fax, fa, fb, n1, n2, h, codes, centers, Rs, Ps, planes, nfaces, Lx, Ly, Lz, zper, out, nax):
    """Per face: sd_a + sd_b at its centre (out) and |n_ax| (nax), n the unit normal of the film there,
    grad sd_a - grad sd_b by central differences (the faces' planes for polyhedra)."""
    d = 1e-4 * h
    for f in prange(fv.shape[0]):
        v = fv[f]
        k = v % n2
        j = (v // n2) % n1
        i = v // (n1 * n2)
        p0 = (i + 0.5) * h
        p1 = (j + 0.5) * h
        p2 = (k + 0.5) * h
        if fax[f] == 0:
            p0 += 0.5 * h
        elif fax[f] == 1:
            p1 += 0.5 * h
        else:
            p2 += 0.5 * h
        out[f] = (_sd_world(p0, p1, p2, fa[f], codes, centers, Rs, Ps, planes, nfaces, Lx, Ly, Lz, zper)
                  + _sd_world(p0, p1, p2, fb[f], codes, centers, Rs, Ps, planes, nfaces, Lx, Ly, Lz, zper))
        g0 = ((_sd_world(p0 + d, p1, p2, fa[f], codes, centers, Rs, Ps, planes, nfaces, Lx, Ly, Lz, zper)
               - _sd_world(p0 - d, p1, p2, fa[f], codes, centers, Rs, Ps, planes, nfaces, Lx, Ly, Lz, zper))
              - (_sd_world(p0 + d, p1, p2, fb[f], codes, centers, Rs, Ps, planes, nfaces, Lx, Ly, Lz, zper)
                 - _sd_world(p0 - d, p1, p2, fb[f], codes, centers, Rs, Ps, planes, nfaces, Lx, Ly, Lz, zper)))
        g1 = ((_sd_world(p0, p1 + d, p2, fa[f], codes, centers, Rs, Ps, planes, nfaces, Lx, Ly, Lz, zper)
               - _sd_world(p0, p1 - d, p2, fa[f], codes, centers, Rs, Ps, planes, nfaces, Lx, Ly, Lz, zper))
              - (_sd_world(p0, p1 + d, p2, fb[f], codes, centers, Rs, Ps, planes, nfaces, Lx, Ly, Lz, zper)
                 - _sd_world(p0, p1 - d, p2, fb[f], codes, centers, Rs, Ps, planes, nfaces, Lx, Ly, Lz, zper)))
        g2 = ((_sd_world(p0, p1, p2 + d, fa[f], codes, centers, Rs, Ps, planes, nfaces, Lx, Ly, Lz, zper)
               - _sd_world(p0, p1, p2 - d, fa[f], codes, centers, Rs, Ps, planes, nfaces, Lx, Ly, Lz, zper))
              - (_sd_world(p0, p1, p2 + d, fb[f], codes, centers, Rs, Ps, planes, nfaces, Lx, Ly, Lz, zper)
                 - _sd_world(p0, p1, p2 - d, fb[f], codes, centers, Rs, Ps, planes, nfaces, Lx, Ly, Lz, zper)))
        gn = math.sqrt(g0 * g0 + g1 * g1 + g2 * g2)
        if gn <= 0.0:
            nax[f] = 1.0
        elif fax[f] == 0:
            nax[f] = abs(g0) / gn
        elif fax[f] == 1:
            nax[f] = abs(g1) / gn
        else:
            nax[f] = abs(g2) / gn


def line_depths(ginfo, a, b, L, zper):
    """The overlap of every pair (a[q], b[q]) on the line of their centres (um, >= 0; the nearest images), by bisection
    on the exact shapes - the FEM's (tetfem._line_depths), so that both move a pair apart by the same depth."""
    from .solvers import tetfem as TF
    a = np.asarray(a, np.int64)
    b = np.asarray(b, np.int64)
    if not len(a):
        return np.zeros(0)
    parts = ginfo["particles"]
    n = len(parts["codes"])
    C = np.ascontiguousarray(parts["centers"], float)
    dvec = C[b] - C[a]
    per = np.array([True, True, bool(zper)])
    for ax in range(3):
        if per[ax]:
            dvec[:, ax] -= L[ax] * np.floor(dvec[:, ax] / L[ax] + 0.5)
    planes, nfaces = ginfo["planes"]
    no_necks = (np.zeros(n + 1, np.int64), np.zeros(1, np.int64), np.zeros(1))
    return TF._line_depths(a, b, np.ascontiguousarray(dvec), np.asarray(parts["codes"], np.int64), C,
                           np.ascontiguousarray(parts["R"], float), np.ascontiguousarray(parts["P"], float), planes,
                           nfaces, np.asarray(L, float), per, no_necks)


def film_mask(owner, ginfo, h, t0_um, solid, no_film_pairs=None, merged_pairs=None, merged_phase=None, zper=True):
    """The contact mask with films (uint8, the shape of owner): bit 0/1/2 the +x/+y/+z face of a voxel is a face
    between two different solid particles, bits 3-7 the film class of the voxel's faces (0: no film - a pair in
    no_film_pairs, a set of (a, b) particle indices with a < b: a true contact, which keeps its contact resistance);
    stats["rn"]: per class the factor of the resistances in series with its films (rc_table).
    merged_pairs: pairs that are one solid (overlap permitted, bonded necks) - their faces are no contact at all;
    merged_phase: per particle its phase where particles of that phase are joined where they overlap (a face of the
    pair inside both, or an overlap on the line of their centres), else -1.
    solid: per particle, whether it takes part (pores drawn as particles do not). Returns (mask, stats)."""
    parts = ginfo["particles"]
    n = len(parts["codes"])
    n0, n1, n2 = owner.shape
    mask = np.zeros(owner.shape, np.uint8)
    stats = {"faces": 0, "film_faces": 0, "pairs": 0, "film_pairs": 0, "t0_um": float(t0_um), "rn": np.ones(NCLS)}
    if n == 0:
        return mask, stats
    sol = np.ascontiguousarray(np.asarray(solid, np.int8)[:n])
    cnt = np.zeros(n0, np.int64)
    _count_faces(owner, sol, bool(zper), cnt)
    start = np.zeros(n0 + 1, np.int64)
    start[1:] = np.cumsum(cnt)
    m = int(start[-1])
    stats["faces"] = m
    if m == 0:
        return mask, stats
    fv = np.empty(m, np.int64)
    fax = np.empty(m, np.int8)
    fa = np.empty(m, np.int64)
    fb = np.empty(m, np.int64)
    _list_faces(owner, sol, bool(zper), start, fv, fax, fa, fb)
    planes, nfaces = ginfo["planes"]
    geo = np.empty(m)
    nax = np.ones(m)
    Lx, Ly, Lz = n0 * h, n1 * h, n2 * h
    _face_gaps(fv, fax, fa, fb, n1, n2, float(h), parts["codes"].astype(np.int64),
               np.ascontiguousarray(parts["centers"], float), np.ascontiguousarray(parts["R"], float),
               np.ascontiguousarray(parts["P"], float), planes, nfaces, float(Lx), float(Ly), float(Lz), bool(zper), geo,
               nax)
    lo = np.minimum(fa, fb)
    hi = np.maximum(fa, fb)
    key = lo * (n + 1) + hi
    uk, inv = np.unique(key, return_inverse=True)
    stats["pairs"] = int(len(uk))
    pmin = np.full(len(uk), np.inf)
    np.minimum.at(pmin, inv, geo)
    # the pair's deepest overlap: on the line of its centres (the FEM's separation), the face centres' at least
    dl = line_depths(ginfo, uk // (n + 1), uk % (n + 1), (Lx, Ly, Lz), zper)
    shift = np.maximum(np.maximum(0.0, -pmin), dl)
    stats["line_shift_pairs"] = int((dl > np.maximum(0.0, -pmin) + 1e-12).sum())
    gap = np.maximum(float(t0_um), geo + shift[inv])               # um: the gap, never below t0 (the FEM's rule)
    film_pair = np.ones(len(uk), bool)
    if no_film_pairs:
        nf = np.array([a * (n + 1) + b for a, b in no_film_pairs], np.int64)
        film_pair = ~np.isin(uk, nf)
    keep_pair = np.ones(len(uk), bool)
    if merged_pairs:
        mg = np.array([a * (n + 1) + b for a, b in merged_pairs], np.int64)
        keep_pair = ~np.isin(uk, mg)
        film_pair &= keep_pair
    keep = keep_pair[inv]
    if merged_phase is not None:
        mp = np.asarray(merged_phase, np.int64)
        ovl = (pmin < 0) | (dl > 0)
        same = (mp[fa] >= 0) & (mp[fa] == mp[fb]) & ovl[inv]
        keep &= ~same
        film_pair[np.unique(inv[same])] = False
    is_film = film_pair[inv] & keep
    stats["film_pairs"] = int(film_pair.sum())
    stats["film_faces"] = int(is_film.sum())
    stats["overlap_pairs"] = int(((pmin < 0) | (dl > 0)).sum())
    # the film along the face's axis: a face carries the resin length its axis crosses, gap / |n_ax| (AXIAL)
    g = np.maximum((gap / np.maximum(nax, NAX_MIN) if AXIAL else gap) / float(h), 1e-300)
    # per voxel: the geometric mean of the gaps of its film faces, and the contact bits of all its faces
    flat = mask.reshape(-1)
    bits = (np.uint8(1) << fax.astype(np.uint8))
    np.bitwise_or.at(flat, fv[keep], bits[keep])
    if is_film.any():
        vf = fv[is_film]
        lg = np.log(g[is_film])
        uv, iv = np.unique(vf, return_inverse=True)
        s = np.zeros(len(uv))
        c = np.zeros(len(uv))
        np.add.at(s, iv, lg)
        np.add.at(c, iv, 1.0)
        mean_g = np.exp(s / c)
        cls = 1 + np.clip(np.rint(np.log(mean_g / G_MIN) / _LQ), 0, NCLS - 2).astype(np.int64)
        flat[uv] |= (cls.astype(np.uint8) << np.uint8(3))
        if AXIAL:
            # per class: faces / sum |n_ax| of its faces - the factor of R_int, R_c in series with its films
            fc = cls[iv]
            na = np.maximum(nax[is_film], NAX_MIN)
            cnt_c = np.bincount(fc, minlength=NCLS).astype(float)
            sn_c = np.bincount(fc, weights=na, minlength=NCLS)
            rn = np.ones(NCLS)
            ok = sn_c > 0
            rn[ok] = cnt_c[ok] / sn_c[ok]
            stats["rn"] = rn
            stats["nax_mean"] = float(na.mean())
        stats["gap_median_um"] = float(np.median(gap[is_film]))
        stats["gap_min_um"] = float(np.min(gap[is_film]))
    return mask, stats


# ------------------------------------------------------------------ the films of the voxel elasticity (5.17.3)
@njit(cache=True)
def _nb_owners(owner, labels, solid, i, j, k, zper, buf, lbuf):
    """The distinct solid particles (owner numbers) among the 26 neighbours of voxel (i, j, k) into buf, the label of
    one of their voxels into lbuf; returns how many."""
    n0, n1, n2 = owner.shape
    m = 0
    for a in range(-1, 2):
        ii = (i + a) % n0
        for b in range(-1, 2):
            jj = (j + b) % n1
            for c in range(-1, 2):
                if a == 0 and b == 0 and c == 0:
                    continue
                kk = k + c
                if kk < 0 or kk >= n2:
                    if not zper:
                        continue
                    kk = kk % n2
                o = owner[ii, jj, kk]
                if o <= 0 or solid[o - 1] == 0:
                    continue
                new = True
                for q in range(m):
                    if buf[q] == o:
                        new = False
                        break
                if new:
                    buf[m] = o
                    lbuf[m] = labels[ii, jj, kk]
                    m += 1
    return m


@njit(parallel=True, cache=True)
def _count_band(owner, labels, solid, res_lab, zper, cnt):
    """Per x-slab the entries of the films of the elasticity: (element of a solid particle, another solid particle
    among its 26 neighbours) and (resin voxel, pair of solid particles among its 26 neighbours)."""
    n0, n1, n2 = owner.shape
    for i in prange(n0):
        buf = np.empty(26, np.int64)
        lbuf = np.empty(26, np.int64)
        c = 0
        for j in range(n1):
            for k in range(n2):
                a = owner[i, j, k]
                if a > 0:
                    if solid[a - 1] == 0:
                        continue
                    m = _nb_owners(owner, labels, solid, i, j, k, zper, buf, lbuf)
                    for q in range(m):
                        if buf[q] != a:
                            c += 1
                elif res_lab[labels[i, j, k]] == 1:
                    m = _nb_owners(owner, labels, solid, i, j, k, zper, buf, lbuf)
                    c += m * (m - 1) // 2
        cnt[i] = c


@njit(parallel=True, cache=True)
def _list_band(owner, labels, solid, res_lab, zper, start, pv, pa, pb, pk, pla, plb):
    n0, n1, n2 = owner.shape
    for i in prange(n0):
        buf = np.empty(26, np.int64)
        lbuf = np.empty(26, np.int64)
        q = start[i]
        for j in range(n1):
            for k in range(n2):
                a = owner[i, j, k]
                v = (i * n1 + j) * n2 + k
                if a > 0:
                    if solid[a - 1] == 0:
                        continue
                    m = _nb_owners(owner, labels, solid, i, j, k, zper, buf, lbuf)
                    for r in range(m):
                        if buf[r] != a:
                            pv[q] = v
                            pa[q] = a - 1
                            pb[q] = buf[r] - 1
                            pk[q] = 0
                            pla[q] = labels[i, j, k]
                            plb[q] = lbuf[r]
                            q += 1
                elif res_lab[labels[i, j, k]] == 1:
                    m = _nb_owners(owner, labels, solid, i, j, k, zper, buf, lbuf)
                    for r in range(m):
                        for s in range(r + 1, m):
                            pv[q] = v
                            pa[q] = buf[r] - 1
                            pb[q] = buf[s] - 1
                            pk[q] = 1
                            pla[q] = lbuf[r]
                            plb[q] = lbuf[s]
                            q += 1


@njit(parallel=True, cache=True)
def _centre_gaps(pv, pa, pb, n1, n2, h, codes, centers, Rs, Ps, planes, nfaces, Lx, Ly, Lz, zper, out, dif, nrm):
    """Per entry: sd_a + sd_b (out) and sd_a - sd_b (dif) at the voxel's centre, and the unit normal of the film there
    (nrm, the gradient of sd_a - sd_b by central differences: from a towards b)."""
    d = 1e-4 * h
    for f in prange(pv.shape[0]):
        v = pv[f]
        k = v % n2
        j = (v // n2) % n1
        i = v // (n1 * n2)
        p0 = (i + 0.5) * h
        p1 = (j + 0.5) * h
        p2 = (k + 0.5) * h
        a, b = pa[f], pb[f]
        sa = _sd_world(p0, p1, p2, a, codes, centers, Rs, Ps, planes, nfaces, Lx, Ly, Lz, zper)
        sb = _sd_world(p0, p1, p2, b, codes, centers, Rs, Ps, planes, nfaces, Lx, Ly, Lz, zper)
        out[f] = sa + sb
        dif[f] = sa - sb
        g0 = ((_sd_world(p0 + d, p1, p2, a, codes, centers, Rs, Ps, planes, nfaces, Lx, Ly, Lz, zper)
               - _sd_world(p0 + d, p1, p2, b, codes, centers, Rs, Ps, planes, nfaces, Lx, Ly, Lz, zper))
              - (_sd_world(p0 - d, p1, p2, a, codes, centers, Rs, Ps, planes, nfaces, Lx, Ly, Lz, zper)
                 - _sd_world(p0 - d, p1, p2, b, codes, centers, Rs, Ps, planes, nfaces, Lx, Ly, Lz, zper)))
        g1 = ((_sd_world(p0, p1 + d, p2, a, codes, centers, Rs, Ps, planes, nfaces, Lx, Ly, Lz, zper)
               - _sd_world(p0, p1 + d, p2, b, codes, centers, Rs, Ps, planes, nfaces, Lx, Ly, Lz, zper))
              - (_sd_world(p0, p1 - d, p2, a, codes, centers, Rs, Ps, planes, nfaces, Lx, Ly, Lz, zper)
                 - _sd_world(p0, p1 - d, p2, b, codes, centers, Rs, Ps, planes, nfaces, Lx, Ly, Lz, zper)))
        g2 = ((_sd_world(p0, p1, p2 + d, a, codes, centers, Rs, Ps, planes, nfaces, Lx, Ly, Lz, zper)
               - _sd_world(p0, p1, p2 + d, b, codes, centers, Rs, Ps, planes, nfaces, Lx, Ly, Lz, zper))
              - (_sd_world(p0, p1, p2 - d, a, codes, centers, Rs, Ps, planes, nfaces, Lx, Ly, Lz, zper)
                 - _sd_world(p0, p1, p2 - d, b, codes, centers, Rs, Ps, planes, nfaces, Lx, Ly, Lz, zper)))
        gn = math.sqrt(g0 * g0 + g1 * g1 + g2 * g2)
        if gn > 0.0:
            nrm[f, 0] = g0 / gn
            nrm[f, 1] = g1 / gn
            nrm[f, 2] = g2 / gn
        else:
            nrm[f, 0] = 1.0
            nrm[f, 1] = 0.0
            nrm[f, 2] = 0.0


def elastic_films(owner, labels, ginfo, h, t0_um, solid, res_label=0, merged_pairs=None, merged_phase=None,
                  zper=True, resin_voxels=False):
    """The resin films of the voxel elasticity (solvers/elfilm.py): the elements of a solid particle that share a node
    with an element of another solid particle and the resin voxels (label res_label) with two solid particles among
    their 26 neighbours, each with the film of the pair at its centre - the gap g = max(t0, sd_a + sd_b + shift), the
    shift the pair's overlap as in film_mask (on the line of the centres, at least the face centres'), the offset of
    the centre from the film's middle s = (sd_a - sd_b) / 2 and the unit normal n from a towards b (the gradient of
    sd_a - sd_b) - g and s in voxels. A resin voxel keeps the pair of least gap (resin_voxels: listed only on
    request - elfilm's gap voxels, off). merged_pairs, merged_phase: as film_mask - pairs that are one solid keep no
    film. Returns a dict for elfilm.Films: p_* the particles' elements
    (v, la its label, lb the partner's, g, s, n), g_* the resin voxels (v, la, lb the two particles' labels, g, s,
    n), stats."""
    parts = ginfo["particles"]
    n = len(parts["codes"])
    n0, n1, n2 = owner.shape
    z0 = np.zeros(0)
    empty = {"p_v": np.zeros(0, np.int64), "p_la": np.zeros(0, np.int64), "p_lb": np.zeros(0, np.int64), "p_g": z0,
             "p_s": z0, "p_n": np.zeros((0, 3)), "g_v": np.zeros(0, np.int64), "g_la": np.zeros(0, np.int64),
             "g_lb": np.zeros(0, np.int64), "g_g": z0, "g_s": z0, "g_n": np.zeros((0, 3)),
             "stats": {"entries": 0, "elements": 0, "resin_voxels": 0, "t0_um": float(t0_um)}}
    if n == 0:
        return empty
    own = np.ascontiguousarray(owner)
    lab = np.ascontiguousarray(labels)
    sol = np.ascontiguousarray(np.asarray(solid, np.int8)[:n])
    nlab = int(lab.max()) + 1
    res_lab = np.zeros(max(nlab, res_label + 1), np.int8)
    if resin_voxels:
        res_lab[res_label] = 1
    cnt = np.zeros(n0, np.int64)
    _count_band(own, lab, sol, res_lab, bool(zper), cnt)
    start = np.zeros(n0 + 1, np.int64)
    start[1:] = np.cumsum(cnt)
    m = int(start[-1])
    if m == 0:
        return empty
    pv = np.empty(m, np.int64)
    pa = np.empty(m, np.int64)
    pb = np.empty(m, np.int64)
    pk = np.empty(m, np.int8)
    pla = np.empty(m, np.int64)
    plb = np.empty(m, np.int64)
    _list_band(own, lab, sol, res_lab, bool(zper), start, pv, pa, pb, pk, pla, plb)
    planes, nfaces = ginfo["planes"]
    Lx, Ly, Lz = n0 * h, n1 * h, n2 * h
    codes = parts["codes"].astype(np.int64)
    centers = np.ascontiguousarray(parts["centers"], float)
    Rs = np.ascontiguousarray(parts["R"], float)
    Ps = np.ascontiguousarray(parts["P"], float)
    geo = np.empty(m)
    dif = np.empty(m)
    nrm = np.empty((m, 3))
    _centre_gaps(pv, pa, pb, n1, n2, float(h), codes, centers, Rs, Ps, planes, nfaces, float(Lx), float(Ly), float(Lz),
                 bool(zper), geo, dif, nrm)
    # the pairs: their overlap on the line of the centres and at the face centres they share (film_mask's shift)
    lo = np.minimum(pa, pb)
    hi = np.maximum(pa, pb)
    key = lo * (n + 1) + hi
    uk, inv = np.unique(key, return_inverse=True)
    dl = line_depths(ginfo, uk // (n + 1), uk % (n + 1), (Lx, Ly, Lz), zper)
    pmin = np.full(len(uk), np.inf)
    fcnt = np.zeros(n0, np.int64)
    _count_faces(own, sol, bool(zper), fcnt)
    fstart = np.zeros(n0 + 1, np.int64)
    fstart[1:] = np.cumsum(fcnt)
    mf = int(fstart[-1])
    if mf:
        fv = np.empty(mf, np.int64)
        fax = np.empty(mf, np.int8)
        fa = np.empty(mf, np.int64)
        fb = np.empty(mf, np.int64)
        _list_faces(own, sol, bool(zper), fstart, fv, fax, fa, fb)
        fgeo = np.empty(mf)
        fnax = np.ones(mf)
        _face_gaps(fv, fax, fa, fb, n1, n2, float(h), codes, centers, Rs, Ps, planes, nfaces, float(Lx), float(Ly),
                   float(Lz), bool(zper), fgeo, fnax)
        fkey = np.minimum(fa, fb) * (n + 1) + np.maximum(fa, fb)
        pos = np.searchsorted(uk, fkey)
        ok = (pos < len(uk)) & (uk[np.minimum(pos, len(uk) - 1)] == fkey)
        np.minimum.at(pmin, pos[ok], fgeo[ok])
        del fv, fax, fa, fb, fgeo, fnax
    shift = np.maximum(np.maximum(0.0, -np.where(np.isfinite(pmin), pmin, 0.0)), dl)
    gap = np.maximum(float(t0_um), geo + shift[inv]) / float(h)
    off = 0.5 * dif / float(h)
    film_pair = np.ones(len(uk), bool)
    if merged_pairs:
        mg = np.array([a * (n + 1) + b for a, b in merged_pairs], np.int64)
        film_pair &= ~np.isin(uk, mg)
    if merged_phase is not None:
        mp = np.asarray(merged_phase, np.int64)
        ua, ub = uk // (n + 1), uk % (n + 1)
        film_pair &= ~((mp[ua] >= 0) & (mp[ua] == mp[ub]) & ((pmin < 0) | (dl > 0)))
    keep = film_pair[inv]
    out = dict(empty)
    bsel = np.flatnonzero(keep & (pk == 0))
    out.update(p_v=pv[bsel], p_la=pla[bsel], p_lb=plb[bsel], p_g=gap[bsel], p_s=off[bsel], p_n=nrm[bsel])
    gsel = np.flatnonzero(keep & (pk == 1))
    if len(gsel):
        o = np.lexsort((gap[gsel], pv[gsel]))
        gs = gsel[o]
        first = np.ones(len(gs), bool)
        first[1:] = pv[gs][1:] != pv[gs][:-1]
        gs = gs[first]
        out.update(g_v=pv[gs], g_la=pla[gs], g_lb=plb[gs], g_g=gap[gs], g_s=off[gs], g_n=nrm[gs])
    st = {"entries": int(len(bsel)), "elements": int(len(np.unique(pv[bsel]))) if len(bsel) else 0,
          "resin_voxels": int(len(out["g_v"])), "pairs": int(film_pair.sum()),
          "pairs_joined": int((~film_pair).sum()), "t0_um": float(t0_um),
          "gap_median_um": float(np.median(gap[bsel]) * h) if len(bsel) else None}
    out["stats"] = st
    return out
