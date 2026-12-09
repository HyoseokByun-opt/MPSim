"""Resin films between touching particles on the voxels (5.16.0): the voxel counterpart of the FEM's separated
contacts.

On the voxels two particles that touch - or overlap by the little the overlap Auto allows - share voxel faces, and
up to 5.15.0 they conducted through them as one solid. The FEM (tet_overlap "separate", 5.12.0) separates every such
pair by a resin film: the thinnest film t0 at the closest point, and beside it the gap the two curved surfaces open,
each pair moved apart by its deepest overlap so that no film is thinner than t0. Its conduction through the film is
then that of the film (k_m / gap), and away from the contact the gap is resolved by the mesh.

The voxel version does the same on the faces two particles share. Every such face carries the resistance of the
resin film at its place, gap / k_film, with

    gap = t0 + sd_a(p) + sd_b(p) + shift_ab

sd the signed distance of the face centre p to each particle's surface (exact for spheres and capsules, the first
order of the shape function near the surface for the others), and shift_ab the pair's deepest overlap
(-min(0, min over its faces of sd_a + sd_b)). Away from the contact the gap grows past a voxel and the faces end;
there the matrix voxels between the particles carry the conduction, as the FEM's mesh does. The conductance of a
contact then follows the film, not the voxel size: for two spheres it sums to the lubrication result
2 pi R_eff k_m ln(1 + h_n / t0) over the faces (h_n the gap where they end), and the matrix voxels add the rest.

The film of a face is stored in the upper five bits of the contact mask (class 1..31 on a logarithmic scale of
gap / h from G_MIN to G_MAX; 0 = no film), so the mask stays one byte a voxel, and the solvers' contact resistance
table gains a third index, the class: rcpair[a, b, c] = film_c / k_film for c >= 1 and the contact resistance of
the pair of regions for c = 0 (a true contact). A voxel holds one class for its up to three contact faces (+x, +y,
+z): the geometric mean of their gaps.

Pairs without a film: particles of a phase whose overlap is permitted (they are meant to be joined), bonded necks,
and the contacts of the contact network of conductive fillers (pipeline.contact_network: metals and carbons
flocculate and touch, with the contact resistance R_c / R_c,e) - as on the FEM.
"""
import math

import numpy as np
from numba import njit, prange

NCLS = 32
G_MIN = 1e-4
G_MAX = 4.0
_LQ = math.log(G_MAX / G_MIN) / (NCLS - 2)


def class_gaps():
    """gap / h of every class (index 0: no film)."""
    g = np.zeros(NCLS)
    g[1:] = G_MIN * np.exp(_LQ * np.arange(NCLS - 1))
    return g


def rc_table(rcpair, nlab, v_film):
    """The three-index contact table of a solve: [a, b, 0] the contact resistance of the regions (rcpair, divided
    by the voxel size; zeros when None), [a, b, c] the film of class c (gap_c / v_film, per voxel size)."""
    t = np.zeros((nlab, nlab, NCLS))
    if rcpair is not None:
        t[:, :, 0] = np.asarray(rcpair, float)
    t[:, :, 1:] = (class_gaps()[1:] / float(v_film))[None, None, :]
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
def _face_gaps(fv, fax, fa, fb, n1, n2, h, codes, centers, Rs, Ps, planes, nfaces, Lx, Ly, Lz, zper, out):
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


def film_mask(owner, ginfo, h, t0_um, solid, no_film_pairs=None, merged_pairs=None, merged_phase=None, zper=True):
    """The contact mask with films (uint8, the shape of owner): bit 0/1/2 the +x/+y/+z face of a voxel is a face
    between two different solid particles, bits 3-7 the film class of the voxel's faces (0: no film - a pair in
    no_film_pairs, a set of (a, b) particle indices with a < b: a true contact, which keeps its contact resistance).
    merged_pairs: pairs that are one solid (overlap permitted, bonded necks) - their faces are no contact at all;
    merged_phase: per particle its phase where particles of that phase are joined wherever they meet, else -1.
    solid: per particle, whether it takes part (pores drawn as particles do not). Returns (mask, stats)."""
    parts = ginfo["particles"]
    n = len(parts["codes"])
    n0, n1, n2 = owner.shape
    mask = np.zeros(owner.shape, np.uint8)
    stats = {"faces": 0, "film_faces": 0, "pairs": 0, "film_pairs": 0, "t0_um": float(t0_um)}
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
    Lx, Ly, Lz = n0 * h, n1 * h, n2 * h
    _face_gaps(fv, fax, fa, fb, n1, n2, float(h), parts["codes"].astype(np.int64),
               np.ascontiguousarray(parts["centers"], float), np.ascontiguousarray(parts["R"], float),
               np.ascontiguousarray(parts["P"], float), planes, nfaces, float(Lx), float(Ly), float(Lz), bool(zper), geo)
    lo = np.minimum(fa, fb)
    hi = np.maximum(fa, fb)
    key = lo * (n + 1) + hi
    uk, inv = np.unique(key, return_inverse=True)
    stats["pairs"] = int(len(uk))
    pmin = np.full(len(uk), np.inf)
    np.minimum.at(pmin, inv, geo)
    shift = np.maximum(0.0, -pmin)
    gap = float(t0_um) + geo + shift[inv]                          # um, never below t0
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
        same = (mp[fa] >= 0) & (mp[fa] == mp[fb])
        keep &= ~same
        film_pair[np.unique(inv[same])] = False
    is_film = film_pair[inv] & keep
    stats["film_pairs"] = int(film_pair.sum())
    stats["film_faces"] = int(is_film.sum())
    stats["overlap_pairs"] = int((pmin < 0).sum())
    g = np.maximum(gap / float(h), 1e-300)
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
        stats["gap_median_um"] = float(np.median(gap[is_film]))
        stats["gap_min_um"] = float(np.min(gap[is_film]))
    return mask, stats
