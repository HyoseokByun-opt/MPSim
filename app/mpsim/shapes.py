"""Particle shapes (v4): one rigid-body description for every shape.

A particle is a shape code, six shape parameters P, a rotation R and a centre.
R holds the particle's local axes as rows, so local = R @ (x - c) and a world
direction of local axis j is R[j]. Every shape is tested point-by-point in its
local frame, which lets one rasteriser and one packing engine handle them all:

    code  shape            P[0]        P[1]         P[2]        P[3]
    0     sphere           r
    1     spheroid         semi x (a)  semi z (c)   semi y (b)           (b = a when P[2] is 0)
    2     cylinder         r           half length
    3     spherocylinder   r           half straight length
    4     cuboid           half x      half y       half z               (cube: equal)
    5     superellipsoid   semi x      semi y       semi z      exponent n
    6     polyhedron       circumradius template id

A spheroid is an ellipsoid of three semi-axes (5.6.6; up to 5.6.5 a
spheroid of revolution, b = a, which P[2] = 0 still means); z is its
symmetry or thickness axis, c/a its aspect ratio and b/a the second one.
The helix of v4-5.6.5 was removed in 5.6.6.

The superellipsoid |x/a|^n + |y/b|^n + |z/c|^n <= 1 is the "meta-particle" of
DEM codes: n = 2 is an ellipsoid, larger n rounds towards a box with soft
edges. A polyhedron is the intersection of half-spaces n.x <= d (convex); its
planes live in a template table so particles of one phase can share a set of
irregular shapes.

`inset` shrinks a shape by a normal distance (a shell's inner boundary) and a
negative inset grows it (a separation gap). All lengths are micrometres.
"""
from __future__ import annotations

import math

import numpy as np
from numba import njit

from . import geometry as G

CODES = {"sphere": 0, "spheroid": 1, "cylinder": 2, "spherocylinder": 3,
         "cube": 4, "cuboid": 4, "superellipsoid": 5, "polyhedron": 6}
USER_SHAPES = ["sphere", "spheroid", "cylinder", "spherocylinder", "cube", "cuboid",
               "superellipsoid", "polyhedron"]
POLY_KINDS = ["tetrahedron", "octahedron", "dodecahedron", "icosahedron", "irregular"]
MAX_FACES = 64


# =========================================================================
# point tests (numba)
# =========================================================================
@njit(cache=True, fastmath=True)
def inside_local(code, x, y, z, P, planes, nfaces, inset):
    if code == 0:
        r = P[0] - inset
        return r > 0.0 and x * x + y * y + z * z <= r * r
    if code == 1:
        a = P[0] - inset
        c = P[1] - inset
        b = (P[2] if P[2] > 0.0 else P[0]) - inset
        if a <= 0.0 or b <= 0.0 or c <= 0.0:
            return False
        return x * x / (a * a) + y * y / (b * b) + z * z / (c * c) <= 1.0
    if code == 2:
        r = P[0] - inset
        hl = P[1] - inset
        if r <= 0.0 or hl <= 0.0 or z > hl or z < -hl:
            return False
        return x * x + y * y <= r * r
    if code == 3:
        r = P[0] - inset
        if r <= 0.0:
            return False
        zc = z
        if zc > P[1]:
            zc = P[1]
        elif zc < -P[1]:
            zc = -P[1]
        dz = z - zc
        return x * x + y * y + dz * dz <= r * r
    if code == 4:
        return abs(x) <= P[0] - inset and abs(y) <= P[1] - inset and abs(z) <= P[2] - inset
    if code == 5:
        a = P[0] - inset
        b = P[1] - inset
        c = P[2] - inset
        if a <= 0.0 or b <= 0.0 or c <= 0.0:
            return False
        n = P[3]
        return (abs(x) / a) ** n + (abs(y) / b) ** n + (abs(z) / c) ** n <= 1.0
    if code == 6:
        s = P[0]
        t = int(P[1])
        for f in range(nfaces[t]):
            if planes[t, f, 0] * x + planes[t, f, 1] * y + planes[t, f, 2] * z > s * planes[t, f, 3] - inset:
                return False
        return True
    return False


@njit(cache=True, fastmath=True)
def local_half_extents(code, P, planes, nfaces):
    """Half extents of the particle's box in its own frame."""
    if code == 0:
        return P[0], P[0], P[0]
    if code == 1:
        return P[0], (P[2] if P[2] > 0.0 else P[0]), P[1]
    if code == 2:
        return P[0], P[0], P[1]
    if code == 3:
        return P[0], P[0], P[1] + P[0]
    if code == 4 or code == 5:
        return P[0], P[1], P[2]
    if code == 6:
        return P[0], P[0], P[0]
    return P[0], P[0], P[0]


# =========================================================================
# polyhedron templates
# =========================================================================
def _platonic_vertices(kind):
    p = (1 + 5 ** 0.5) / 2
    if kind == "tetrahedron":
        v = [(1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)]
    elif kind == "octahedron":
        v = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
    elif kind == "icosahedron":
        v = [(0, s1, s2 * p) for s1 in (-1, 1) for s2 in (-1, 1)] + \
            [(s1, s2 * p, 0) for s1 in (-1, 1) for s2 in (-1, 1)] + \
            [(s2 * p, 0, s1) for s1 in (-1, 1) for s2 in (-1, 1)]
    elif kind == "dodecahedron":
        v = [(a, b, c) for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)] + \
            [(0, s1 / p, s2 * p) for s1 in (-1, 1) for s2 in (-1, 1)] + \
            [(s1 / p, s2 * p, 0) for s1 in (-1, 1) for s2 in (-1, 1)] + \
            [(s2 * p, 0, s1 / p) for s1 in (-1, 1) for s2 in (-1, 1)]
    else:
        raise ValueError(kind)
    v = np.array(v, float)
    return v / np.linalg.norm(v, axis=1).max()


def hull_planes(vertices, with_vertices=False):
    """Unique outward planes (n, d) of the convex hull, scaled to circumradius 1 (and, with_vertices, the
    hull's vertices in the same frame: the shape's local coordinates at circumradius 1)."""
    from scipy.spatial import ConvexHull
    v = np.asarray(vertices, float)
    v = v - v.mean(axis=0)
    v /= np.linalg.norm(v, axis=1).max()
    hull = ConvexHull(v)
    eq = hull.equations                        # n.x + e <= 0 inside, |n| = 1
    # coplanar facets (a platonic face split into triangles) give one plane:
    # the first of each, in hull order
    _, first = np.unique(np.round(eq, 7), axis=0, return_index=True)
    eq = eq[np.sort(first)]
    planes = np.column_stack([eq[:, :3], -eq[:, 3]])
    if with_vertices:
        return planes, float(hull.volume), float(hull.area), v[hull.vertices]
    return planes, float(hull.volume), float(hull.area)


def irregular_vertices(n_vertices, rng, jitter=0.35):
    """Random convex polyhedron: points on a sphere with radial jitter, like a
    crushed-grain template. More vertices -> rounder grain."""
    v = rng.standard_normal((max(4, int(n_vertices)), 3))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    v *= (1.0 - jitter * rng.random((len(v), 1)))
    return v


class PolyTable:
    """Plane table shared by all polyhedral particles of one structure."""

    def __init__(self):
        self.planes = []
        self.meta = []

    def add(self, kind, n_vertices=12, rng=None, n_variants=1):
        ids = []
        for k in range(n_variants if kind == "irregular" else 1):
            v = (irregular_vertices(n_vertices, rng) if kind == "irregular" else _platonic_vertices(kind))
            pl, vol, area, verts = hull_planes(v, with_vertices=True)
            if len(pl) > MAX_FACES:
                raise ValueError(f"a polyhedron with {len(pl)} faces exceeds the limit of {MAX_FACES}")
            self.planes.append(pl)
            # the vertices (local frame, circumradius 1) let another program draw the same grain
            self.meta.append({"kind": kind, "volume": vol, "area": area,
                              "inradius": float(pl[:, 3].min()), "faces": len(pl), "vertices": verts.tolist()})
            ids.append(len(self.planes) - 1)
        return ids

    def arrays(self):
        T = max(1, len(self.planes))
        arr = np.zeros((T, MAX_FACES, 4))
        nf = np.zeros(T, np.int64)
        for t, pl in enumerate(self.planes):
            arr[t, :len(pl)] = pl
            nf[t] = len(pl)
        return arr, nf


EMPTY_PLANES = (np.zeros((1, MAX_FACES, 4)), np.zeros(1, np.int64))


# =========================================================================
# shape parameters from a size spec
# =========================================================================
def params(shape, size, poly_ids=None):
    """(code, P) of the nominal particle from a size dict in um."""
    d = float(size["d"])
    P = np.zeros(6)
    if shape in ("sphere", "spheroid", "cylinder", "spherocylinder"):
        a, b = G.semi_axes(shape, size)
        P[0], P[1] = a, b
        if shape == "spheroid":
            # the second aspect ratio b/a (1: a spheroid of revolution)
            P[2] = a * float(size.get("aspect_y", 1.0) or 1.0)
    elif shape == "cube":
        P[0] = P[1] = P[2] = 0.5 * d
    elif shape == "cuboid":
        P[0], P[1], P[2] = 0.5 * d, 0.5 * float(size["ly"]), 0.5 * float(size["lz"])
    elif shape == "superellipsoid":
        P[0], P[1], P[2] = 0.5 * d, 0.5 * float(size["ly"]), 0.5 * float(size["lz"])
        P[3] = float(size.get("n", 4.0))
    elif shape == "polyhedron":
        P[0] = 0.5 * d
        P[1] = float((poly_ids or [0])[0])
    else:
        raise ValueError(f"Unknown shape: {shape}")
    return CODES[shape], P


def validate(shape, size):
    """Raise ValueError on sizes that do not describe a solid."""
    d = float(size["d"])
    if d <= 0:
        raise ValueError("The size must be greater than zero")
    if shape in ("sphere", "spheroid", "cylinder", "spherocylinder"):
        G.semi_axes(shape, size)
        if shape == "spheroid" and float(size.get("aspect_y", 1.0) or 1.0) <= 0:
            raise ValueError("The second aspect ratio must be greater than zero")
    elif shape in ("cuboid", "superellipsoid"):
        if float(size.get("ly", 0)) <= 0 or float(size.get("lz", 0)) <= 0:
            raise ValueError("All three edge lengths must be greater than zero")
        if shape == "superellipsoid" and not (2.0 <= float(size.get("n", 4)) <= 40.0):
            raise ValueError("The blockiness exponent must lie between 2 (ellipsoid) and 40 (almost a box)")


# ---------------------------------------------------------------- measures
def _gamma(x):
    return math.gamma(x)


def _semi_b(P):
    """The second equatorial semi-axis b of a spheroid (a when P[2] is 0)."""
    return P[2] if P[2] > 0.0 else P[0]


def _ellipsoid_area(a, b, c):
    """Surface of an ellipsoid: exact for a spheroid of revolution, the Knud Thomsen approximation
    (p = 1.6075, within 1.1 %) for three different semi-axes."""
    if abs(a - b) <= 1e-12 * max(a, b):
        return float(G.surface(1, a, c))
    p = 1.6075
    return 4.0 * math.pi * (((a * b) ** p + (a * c) ** p + (b * c) ** p) / 3.0) ** (1.0 / p)


def volume(code, P, poly_meta=None):
    """Analytic volume of one particle (P already scaled)."""
    if code == 1:
        return 4.0 / 3.0 * math.pi * P[0] * _semi_b(P) * P[1]
    if code in (0, 2, 3):
        return float(G.volume(code, P[0], P[1]))
    if code == 4:
        return 8.0 * P[0] * P[1] * P[2]
    if code == 5:
        n = P[3]
        return 8.0 * P[0] * P[1] * P[2] * _gamma(1 + 1 / n) ** 3 / _gamma(1 + 3 / n)
    if code == 6:
        return poly_meta[int(P[1])]["volume"] * P[0] ** 3
    raise ValueError(code)


def surface(code, P, poly_meta=None):
    if code == 1:
        return _ellipsoid_area(P[0], _semi_b(P), P[1])
    if code in (0, 2, 3):
        return float(G.surface(code, P[0], P[1]))
    if code == 4:
        return 8.0 * (P[0] * P[1] + P[1] * P[2] + P[0] * P[2])
    if code == 5:
        return _superellipsoid_area(P[0], P[1], P[2], P[3])
    if code == 6:
        return poly_meta[int(P[1])]["area"] * P[0] ** 2
    raise ValueError(code)


def _superellipsoid_area(a, b, c, n, m=240):
    """Surface area by quadrature over the parametric form (Barr)."""
    e = 2.0 / n
    u = np.linspace(-math.pi / 2, math.pi / 2, m)
    v = np.linspace(-math.pi, math.pi, 2 * m)
    U, V = np.meshgrid(u, v, indexing="ij")
    sp = lambda w, p: np.sign(np.sin(w)) * np.abs(np.sin(w)) ** p
    cp = lambda w, p: np.sign(np.cos(w)) * np.abs(np.cos(w)) ** p
    X = a * cp(U, e) * cp(V, e)
    Y = b * cp(U, e) * sp(V, e)
    Z = c * sp(U, e)
    Xu, Xv = np.gradient(X, u, v)
    Yu, Yv = np.gradient(Y, u, v)
    Zu, Zv = np.gradient(Z, u, v)
    cr = np.sqrt((Yu * Zv - Zu * Yv) ** 2 + (Zu * Xv - Xu * Zv) ** 2 + (Xu * Yv - Yu * Xv) ** 2)
    return float(np.trapz(np.trapz(cr, v, axis=1), u))


def min_dim(code, P, poly_meta=None):
    if code == 0 or code == 3:
        return 2.0 * P[0]
    if code == 1:
        return 2.0 * min(P[0], _semi_b(P), P[1])
    if code == 2:
        return 2.0 * min(P[0], P[1])
    if code in (4, 5):
        return 2.0 * min(P[0], P[1], P[2])
    if code == 6:
        return 2.0 * P[0] * poly_meta[int(P[1])]["inradius"]
    raise ValueError(code)


def circumradius(code, P):
    if code == 0:
        return P[0]
    if code == 1:
        return max(P[0], _semi_b(P), P[1])
    if code == 2:
        return math.hypot(P[0], P[1])
    if code == 3:
        return P[0] + P[1]
    if code == 4:
        return math.sqrt(P[0] ** 2 + P[1] ** 2 + P[2] ** 2)
    if code == 5:
        # the corner of the rounded box: along (1,1,1)/sqrt3 scaled by the axes
        n = P[3]
        t = 3.0 ** (-1.0 / n)
        return max(max(P[0], P[1], P[2]), math.sqrt((P[0] * t) ** 2 + (P[1] * t) ** 2 + (P[2] * t) ** 2))
    if code == 6:
        return P[0]
    raise ValueError(code)


def aspect(code, P, poly_meta=None):
    """Longest over shortest extent (1 for spheres)."""
    return max(1.0, 2.0 * circumradius(code, P) / max(min_dim(code, P, poly_meta), 1e-30))


# ---------------------------------------------------------------- rotations
def sample_rotations(n, mode, spread_deg, rng):
    """Rotation matrices (rows = local axes in the world). The local z axis
    follows the orientation mode; the spin about it is uniform, so 'iso' is a
    uniformly random rotation."""
    z = G.sample_axes(n, mode, spread_deg, rng)
    tmp = rng.standard_normal((n, 3))
    x = tmp - np.sum(tmp * z, axis=1, keepdims=True) * z
    bad = np.linalg.norm(x, axis=1) < 1e-8
    x[bad] = np.cross(z[bad], [1.0, 0.0, 0.0])
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    y = np.cross(z, x)
    return np.stack([x, y, z], axis=1)


# ---------------------------------------------------------------- templates
def clump_template(code, P, planes, nfaces, max_spheres=40, coverage=0.975, res=44):
    """Spheres whose union approximates the shape (for packing only).

    The shape is sampled on a fine grid in its own frame; spheres are picked
    greedily at the deepest uncovered point with the distance to the surface
    as radius, until `coverage` of the volume is covered. The spherocylinder
    is a chain of spheres along its axis, which is exact.
    """
    from scipy import ndimage
    if code == 0:
        return np.zeros((1, 3)), np.array([P[0]])
    if code == 3:
        r, hl = P[0], P[1]
        m = max(2, int(math.ceil(2 * hl / (0.5 * r))) + 1)
        zs = np.linspace(-hl, hl, m)
        return np.column_stack([np.zeros(m), np.zeros(m), zs]), np.full(m, r)
    hx, hy, hz = local_half_extents(code, P, planes, nfaces)
    ext = max(hx, hy, hz)
    h = 2.0 * ext / res
    ax = [np.arange(-e + 0.5 * h, e, h) for e in (hx, hy, hz)]
    X, Y, Z = np.meshgrid(*ax, indexing="ij")
    ins = _inside_grid(code, X.ravel(), Y.ravel(), Z.ravel(), P, planes, nfaces).reshape(X.shape)
    if not ins.any():
        return np.zeros((1, 3)), np.array([0.5 * min_dim(code, P, [{"inradius": 0.5}])])
    edt = ndimage.distance_transform_edt(np.pad(ins, 1)) [1:-1, 1:-1, 1:-1] * h
    pts = np.column_stack([X[ins], Y[ins], Z[ins]])
    depth = edt[ins]
    covered = np.zeros(len(pts), bool)
    cen, rad = [], []
    while len(cen) < max_spheres and covered.mean() < coverage:
        cand = np.where(~covered, depth, -1.0)
        k = int(np.argmax(cand))
        if cand[k] <= 0.5 * h:
            break
        cen.append(pts[k])
        rad.append(depth[k])
        covered |= np.sum((pts - pts[k]) ** 2, axis=1) <= depth[k] ** 2
    return np.array(cen), np.array(rad)


CONTAIN_SPACING = 0.4      # bead spacing of a rod's containing chain, in radii (dem_template contain=True)


def dem_template(code, P, planes, nfaces, max_spheres=256, contain=False):
    """Spheres whose union is the particle, for the particle dynamics: its
    lubrication and contacts act between them (multi-sphere particles).

    Compact shapes (longest over shortest extent below 2) and the
    spherocylinder use the packing template, clump_template.
    Flat and slender shapes - platelets, flakes, rods, fibres - are spheres
    of half their thickness on a lattice through their middle, one radius
    apart (the surface then undulates by 13 % of the radius); when that
    would take more than max_spheres the lattice widens, up to touching
    beads two radii apart. A cuboid's lattice reaches its edges exactly;
    other shapes take the deepest point of every lattice cell of their
    middle region, with the depth there as the radius.

    contain (the packing of a structure, 5.13.0): a rod (cylinder longer than wide) as a chain that holds the whole
    rod - rims and faces included - so that two rods whose chains do not overlap do not overlap either."""
    if code == 0:
        return np.zeros((1, 3)), np.array([P[0]])
    hx, hy, hz = local_half_extents(code, P, planes, nfaces)
    half = np.array([hx, hy, hz], float)
    t = float(half.min())
    if code == 3 or float(half.max()) < 2.0 * t:
        return clump_template(code, P, planes, nfaces, max_spheres=40, coverage=0.98)
    if code == 4 or code == 2:
        if code == 2:                                     # cylinder: a disc or a rod
            r = min(P[0], P[1])
            span = np.array([P[0] - r, P[0] - r, P[1] - r]) if P[1] < P[0] else np.array([0.0, 0.0, P[1] - r])
        else:
            # a thin plate: spheres of its half thickness. A thick ribbon (its
            # cross-section less than 3:1) would leave its four long edges
            # uncovered by such spheres - a 300 x 200 nm stack of platelets
            # lost a fifth of its cross-section there, and the exact-shape
            # repair shrank 761 of 970 particles - so it takes two layers of
            # spheres of a quarter of its thickness
            mid = float(np.sort(half)[1])
            r = t if mid >= 3.0 * t else 0.5 * t
            span = np.maximum(half - r, 0.0)
        sp = r
        while True:
            n = [max(1, int(round(2.0 * e / sp)) + 1) if e > 1e-12 * r else 1 for e in span]
            if np.prod(n) <= max_spheres or sp >= 2.0 * r:
                break
            sp *= 1.05
        ax = [np.linspace(-e, e, k) if k > 1 else np.zeros(1) for e, k in zip(span, n)]
        X, Y, Z = np.meshgrid(*ax, indexing="ij")
        pts = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])
        if code == 2 and P[1] < P[0]:
            pts = pts[pts[:, 0] ** 2 + pts[:, 1] ** 2 <= (P[0] - r) ** 2 + 1e-12 * r * r]
        if code == 2 and P[1] >= P[0] and contain:
            # a chain that holds the whole rod (5.13.0, for packing): beads from end face to end face, spacing
            # 0.4 r, radius sqrt(r^2 + (s/2)^2) - the chain through the middle (one radius apart, ending a radius short
            # of the faces) left the rims of the flat ends and the waists between its beads uncovered, the exact
            # rods overlapped there after the packing, and the overlap repair shrank them: random fibres 1 x 6 um
            # (length log-normal) reached 27.3 / 31.2 vol% of 30 / 40, 60 / 88 % of them shrunk; with this chain
            # 29.98 / 39.97 vol%, none shrunk
            sp_ = CONTAIN_SPACING * r
            m = int(math.ceil(2.0 * P[1] / sp_)) + 1
            zs = np.linspace(-P[1], P[1], m)
            sp_ = zs[1] - zs[0] if m > 1 else 0.0
            return np.column_stack([np.zeros(m), np.zeros(m), zs]), np.full(m, math.sqrt(r * r + 0.25 * sp_ * sp_))
        return pts, np.full(len(pts), r)
    # any other flat or slender shape: the deepest point of every lattice cell
    from scipy import ndimage
    h = t / 4.0
    ax = [np.arange(-e + 0.5 * h, e, h) for e in half]
    X, Y, Z = np.meshgrid(*ax, indexing="ij")
    ins = _inside_grid(code, X.ravel(), Y.ravel(), Z.ravel(), P, planes, nfaces).reshape(X.shape)
    if not ins.any():
        return clump_template(code, P, planes, nfaces, max_spheres=40, coverage=0.98)
    edt = ndimage.distance_transform_edt(np.pad(ins, 1))[1:-1, 1:-1, 1:-1] * h
    dmax = float(edt.max())
    mid = ins & (edt >= 0.5 * dmax)
    pts = np.column_stack([X[mid], Y[mid], Z[mid]])
    dep = edt[mid]
    sp = dmax
    while True:
        cell = np.floor((pts - pts.min(axis=0)) / sp).astype(np.int64)
        key = (cell[:, 0] * (cell[:, 1].max() + 1) + cell[:, 1]) * (cell[:, 2].max() + 1) + cell[:, 2]
        if len(np.unique(key)) <= max_spheres or sp >= 2.0 * dmax:
            break
        sp *= 1.05
    order = np.lexsort((-dep, key))
    first = np.r_[True, key[order][1:] != key[order][:-1]]
    pick = order[first]
    return pts[pick], dep[pick]


def _inside_grid(code, x, y, z, P, planes, nfaces):
    out = np.zeros(len(x), bool)
    _inside_many(code, x, y, z, P, planes, nfaces, out)
    return out


@njit(cache=True)
def _inside_many(code, x, y, z, P, planes, nfaces, out):
    for i in range(len(x)):
        out[i] = inside_local(code, x[i], y[i], z[i], P, planes, nfaces, 0.0)


# ---------------------------------------------------------------- particle sizes
# the dimensions of each shape that can take a size distribution of their own beside the size d; one
# without (the default) follows d at its nominal ratio
SECONDARY = {"spheroid": ("aspect", "aspect_y"), "cylinder": ("length",), "spherocylinder": ("length",),
             "cuboid": ("ly", "lz"), "superellipsoid": ("ly", "lz")}
# what every dimension is, for the statistics and the files: (key, label, unit)
DIMENSIONS = {
    "sphere": [("d", "Diameter", "um")],
    "spheroid": [("d", "Diameter 2a (x)", "um"), ("aspect", "Aspect ratio c/a (z)", ""),
                 ("aspect_y", "Aspect ratio b/a (y)", ""), ("lz", "Thickness 2c (z)", "um"), ("ly", "Width 2b (y)", "um")],
    "cylinder": [("d", "Diameter", "um"), ("length", "Length", "um"), ("aspect", "Length / diameter", "")],
    "spherocylinder": [("d", "Diameter", "um"), ("length", "Total length", "um"), ("aspect", "Length / diameter", "")],
    "cube": [("d", "Edge", "um")],
    "cuboid": [("d", "Edge a (x)", "um"), ("ly", "Edge b (y)", "um"), ("lz", "Edge c (z)", "um")],
    "superellipsoid": [("d", "Axis a (x)", "um"), ("ly", "Axis b (y)", "um"), ("lz", "Axis c (z)", "um")],
    "polyhedron": [("d", "Circumscribed diameter", "um")],
}


def has_own(dists, key):
    """Whether a secondary dimension has a size distribution of its own."""
    dd = (dists or {}).get(key) or {}
    return dd.get("type") in ("normal", "lognormal", "table") and (dd.get("type") == "table" or float(dd.get("cv") or 0) > 0)


def sample_params(shape, P0, n, dist, dists, rng):
    """n particles' parameters from the nominal P0 (polyhedron ids are set by the caller): d's size factors from
    `dist`; each secondary dimension (SECONDARY) with a distribution of its own in `dists` its own factors,
    independent of d; one without follows d. Up to 5.6.5 every dimension followed d - a fibre's length had no
    distribution of its own. Returns (P, s) with s the factors of d."""
    code = CODES[shape]
    s = G.sample_scales(n, dist, rng)
    Ps = np.tile(np.asarray(P0, float), (n, 1))
    own = {k: G.sample_scales(n, (dists or {})[k], rng) for k in SECONDARY.get(shape, ()) if has_own(dists, k)}
    if code == 1:
        # a and, through their ratios to it, c and b
        Ps[:, 0] *= s
        Ps[:, 1] *= s * own.get("aspect", 1.0)
        Ps[:, 2] *= s * own.get("aspect_y", 1.0)
    elif code == 2:
        Ps[:, 0] *= s
        Ps[:, 1] *= own["length"] if "length" in own else s
    elif code == 3:
        Ps[:, 0] *= s
        if "length" in own:
            # the total length its own; never below the diameter (the capsule is then a sphere)
            L = (2.0 * (P0[1] + P0[0])) * own["length"]
            Ps[:, 1] = np.maximum(0.5 * L - Ps[:, 0], 0.0)
        else:
            Ps[:, 1] *= s
    elif code in (4, 5) and shape in ("cuboid", "superellipsoid"):
        Ps[:, 0] *= s
        Ps[:, 1] *= own["ly"] if "ly" in own else s
        Ps[:, 2] *= own["lz"] if "lz" in own else s
    elif code in (4, 5):
        Ps[:, :3] *= s[:, None]
    else:
        Ps[:, 0] *= s
    return Ps, s


def eq_diameters(code, Ps, poly_meta=None):
    """Volume-equivalent diameters of particles."""
    V = np.array([volume(int(code), P, poly_meta) for P in Ps])
    return (6.0 * V / math.pi) ** (1.0 / 3.0)


def to_volume_basis(shape, Ps, target, dists, poly_meta=None):
    """Scale the dimensions that follow d (in place) so that every particle's volume-equivalent diameter is
    `target` (the size drawn, read as a volume-equivalent diameter); the dimensions with a distribution of
    their own keep theirs."""
    code = CODES[shape]
    target = np.asarray(target, float)
    if code == 3 and has_own(dists, "length"):
        # a capsule of a given total length L: V = pi r^2 L - 2/3 pi r^3 (r <= L / 2), solved for r by bisection;
        # a size beyond the sphere of diameter L makes that sphere
        L = 2.0 * (Ps[:, 1] + Ps[:, 0])
        Vt = math.pi / 6.0 * target ** 3
        lo, hi = np.zeros(len(Ps)), 0.5 * L
        for _ in range(60):
            r = 0.5 * (lo + hi)
            V = math.pi * r * r * L - 2.0 / 3.0 * math.pi * r ** 3
            lo, hi = np.where(V < Vt, r, lo), np.where(V < Vt, hi, r)
        r = 0.5 * (lo + hi)
        r = np.where(math.pi / 6.0 * L ** 3 <= Vt, 0.5 * target, r)
        Ps[:, 0] = r
        Ps[:, 1] = np.maximum(0.5 * L - r, 0.0)
        return Ps
    eq = eq_diameters(code, Ps, poly_meta)
    if code == 2 and has_own(dists, "length"):
        slots, m = [0], 2.0                          # V ~ r^2 at a given length
    elif shape in ("cuboid", "superellipsoid"):
        slots = [0] + [k for k, key in ((1, "ly"), (2, "lz")) if not has_own(dists, key)]
        m = float(len(slots))
    else:
        slots = {0: [0], 1: [0, 1, 2], 2: [0, 1], 3: [0, 1], 4: [0, 1, 2], 5: [0, 1, 2], 6: [0]}[code]
        m = 3.0
    g = (target / np.maximum(eq, 1e-300)) ** (3.0 / m)
    for k in slots:
        Ps[:, k] *= g
    return Ps


def particle_dims(shape, code, Ps, poly_meta=None):
    """Every reported dimension of particles (DIMENSIONS) and their volumes and volume-equivalent diameters."""
    Ps = np.asarray(Ps, float)
    V = np.array([volume(int(code), P, poly_meta) for P in Ps])
    out = {"volume": V, "eqd": (6.0 * V / math.pi) ** (1.0 / 3.0), "d": 2.0 * Ps[:, 0]}
    if code == 1:
        b = np.where(Ps[:, 2] > 0.0, Ps[:, 2], Ps[:, 0])
        out.update(aspect=Ps[:, 1] / Ps[:, 0], aspect_y=b / Ps[:, 0], lz=2.0 * Ps[:, 1], ly=2.0 * b)
    elif code == 2:
        out.update(length=2.0 * Ps[:, 1], aspect=Ps[:, 1] / Ps[:, 0])
    elif code == 3:
        out.update(length=2.0 * (Ps[:, 1] + Ps[:, 0]), aspect=(Ps[:, 1] + Ps[:, 0]) / Ps[:, 0])
    elif shape in ("cuboid", "superellipsoid"):
        out.update(ly=2.0 * Ps[:, 1], lz=2.0 * Ps[:, 2])
    return out


# ---------------------------------------------------------------- planner stats
def _nominal(shape, size_um, poly_meta=None, ids=None):
    """(code, P, poly_meta, ids) of a phase's nominal particle (polyhedra: up to 4 shapes of its kind, or the
    shapes `ids` of a structure's table poly_meta)."""
    if poly_meta is None and shape == "polyhedron":
        tab = PolyTable()
        rng = np.random.default_rng(20260929)
        ids = tab.add(size_um.get("poly", "icosahedron"), n_vertices=int(size_um.get("n_vertices", 14)),
                      rng=rng, n_variants=min(4, int(size_um.get("variants", 8)) or 4))
        poly_meta = tab.meta
    code, P = params(shape, size_um, ids or [0])
    return code, P, poly_meta, ids


def draw_sample(shape, size_um, dist, dists=None, basis="shape", n=4000, seed=20260915, poly_meta=None, ids=None,
                return_scale=False):
    """What the generator draws for a phase (the same sampling): n particles' parameters, with their
    polyhedron shapes in turn (a structure's own: poly_meta with its ids) and, for a volume-equivalent size,
    the dimensions that follow d scaled to it. Returns (code, Ps, poly_meta), and the size factors of d with
    return_scale."""
    code, P0, meta, ids = _nominal(shape, size_um, poly_meta, ids)
    rng = np.random.default_rng(seed)
    Ps, s = sample_params(shape, P0, n, dist, dists, rng)
    if code == 6 and ids:
        Ps[:, 1] = np.asarray(ids)[np.arange(n) % len(ids)]
    if basis == "volume":
        to_volume_basis(shape, Ps, float(size_um["d"]) * s, dists, meta)
    return (code, Ps, meta, s) if return_scale else (code, Ps, meta)


def phase_stats(shape, size_um, dist, poly_meta=None, dists=None, basis="shape"):
    """Size statistics of one phase for the RVE planner (all shapes), from what the generator draws."""
    code, Ps, meta = draw_sample(shape, size_um, dist, dists, basis, poly_meta=poly_meta)
    V = np.array([volume(code, P, meta) for P in Ps])
    md = np.array([min_dim(code, P, meta) for P in Ps])
    ext = np.array([2.0 * circumradius(code, P) for P in Ps])
    eqd = (6.0 * V / math.pi) ** (1.0 / 3.0)
    ar = np.array([aspect(code, P, meta) for P in Ps])
    lo, hi = G.scale_bounds(dist)
    return {
        "code": code, "P": np.median(Ps, axis=0),
        "min_dim_p10": float(np.quantile(md, 0.10)),
        "min_dim_min": float(md.min()),
        "eqd_max": float(eqd.max()), "extent_max": float(ext.max()),
        "extent_median": float(np.median(ext)), "eqd_median": float(np.median(eqd)),
        "mean_volume": float(V.mean()),
        "scale_min": lo, "scale_max": hi,
        "aspect": float(np.median(ar)),
    }
