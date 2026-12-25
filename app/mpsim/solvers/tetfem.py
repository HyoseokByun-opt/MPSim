"""Body-fitted tetrahedral finite elements for the conduction-type properties (5.9.0).

The voxel solvers see a particle as the voxels whose centres it holds: its surface is a staircase, and a contact
between two particles is as wide as the voxels that happen to touch. Here the mesh follows the particles' exact
shapes instead:

* the lattice of the voxel corners is cut into tetrahedra (six per cube, Kuhn's subdivision), periodic like the RVE;
* every lattice node belongs to the particle that holds that point (the same exact point test the generator
  uses), and every tetrahedron edge whose ends lie in different particles (or in a particle and the matrix) is
  cut where it crosses the particle's surface, found by bisection on the exact shape;
* every lattice tetrahedron is divided by particle: a particle with one corner keeps a tetrahedron, with two or
  three a prism, split into three tetrahedra with the diagonals through the vertex of lowest rank (Dompierre et
  al. 1999), so that neighbours split a shared face alike and the mesh is conforming; what is left is matrix,
  fanned from its lowest matrix corner over the cut surfaces;
* an edge from one particle straight into another crosses a film of matrix thinner than the lattice (or none,
  where they overlap). The film is not meshed: the two particles meet at its middle, each with a vertex of its
  own, joined through the film's vertex by interface elements of conductance k_matrix / width per area - the
  lubrication limit of a thin gap (Batchelor & O'Brien 1977). Overlapping particles share the vertex (a direct
  contact);
* linear (P1) elements on that mesh, the periodic cell problem (or plates on a film's faces), solved by conjugate
  gradients preconditioned with smoothed-aggregation algebraic multigrid (PyAMG).

This is the conformal decomposition finite element method (Noble, Newren, Lechman 2010) on a regular background
mesh. On the same mesh FEniCSx gives the same numbers (self-test), since both solve the same P1 Galerkin system.

Bonded contacts (5.10.0): with neck > 0, the points whose distances to the surfaces of two particles add up to no
more than the bond width belong to the particles (the neck is their material), so that the two are joined as overlapping particles are -
the neck of a sintered, pressed or reacted contact, of radius neck x the smaller particle's radius where the two
touch, smaller where a gap is left, none where the gap exceeds the width (neck_pairs).

Reductions: interfaces are perfect except for the films above (an interface or contact resistance entered by the
user lives on voxel faces and stays with the finite-volume solver); a cut closer than DELTA of an edge to its end
is moved to DELTA (bounded element shapes); a film thinner than GAP_MIN of the lattice conducts as GAP_MIN.
"""
from __future__ import annotations

import math
import time

import numpy as np
from numba import njit, prange
from scipy import sparse

from .. import generate as GEN
from .. import shapes as SH
from . import femkern as FK

DELTA = 0.05                 # a cut stays this share of the edge away from its ends
GAP_MIN = 0.02               # the thinnest film carried, in lattice spacings (a closer contact conducts as this)
_PERMS = np.array([[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]], np.int64)
# edge type from the offset between two corners, index dx*4 + dy*2 + dz
_ETYPE = np.array([-1, 2, 1, 5, 0, 4, 3, 6], np.int64)
_EOFF = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [1, 0, 1], [0, 1, 1], [1, 1, 1]], np.int64)
# a prism (v0 v1 v2 | v3 v4 v5, edges v_i - v_i+3) turned so that a given vertex comes first
_PR = np.array([[0, 1, 2, 3, 4, 5], [1, 2, 0, 4, 5, 3], [2, 0, 1, 5, 3, 4],
                [3, 5, 4, 0, 2, 1], [4, 3, 5, 1, 0, 2], [5, 4, 3, 2, 1, 0]], np.int64)
_FACES = np.array([[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]], np.int64)


# =========================================================================
# the mesh
# =========================================================================
@njit(cache=True)
def _inside_by(m, x, y, z, codes, centers, R, P, planes, nfaces, Lg, gper, grow):
    """Whether particle m, drawn `grow` larger all round, holds the point."""
    dx = x - centers[m, 0]
    dy = y - centers[m, 1]
    dz = z - centers[m, 2]
    if gper[0]:
        dx -= Lg[0] * math.floor(dx / Lg[0] + 0.5)
    if gper[1]:
        dy -= Lg[1] * math.floor(dy / Lg[1] + 0.5)
    if gper[2]:
        dz -= Lg[2] * math.floor(dz / Lg[2] + 0.5)
    lx = R[m, 0, 0] * dx + R[m, 0, 1] * dy + R[m, 0, 2] * dz
    ly = R[m, 1, 0] * dx + R[m, 1, 1] * dy + R[m, 1, 2] * dz
    lz = R[m, 2, 0] * dx + R[m, 2, 1] * dy + R[m, 2, 2] * dz
    return SH.inside_local(codes[m], lx, ly, lz, P[m], planes, nfaces, -grow)


@njit(cache=True)
def _inside(m, x, y, z, codes, centers, R, P, planes, nfaces, Lg, gper, nk):
    """Whether the point belongs to particle m: inside its shape, or in one of its bonded contacts - where the
    distances to the two surfaces add up to no more than the pair's bond width (nk: for every particle its partners
    and those widths). (Up to 5.18.1 each distance had to stay within half the width: at the surfaces the neck then
    ended at 0.71 of its radius, and beyond it a thin disc hung in the gap - filled by a coarse mesh, open in a fine one.)
    nk's last entry: how far each particle's own surface has receded to give its necks their material (keep_content);
    the necks keep their place, set by the surfaces the particles had."""
    nptr, nidx, nwid, rec = nk
    if _inside_by(m, x, y, z, codes, centers, R, P, planes, nfaces, Lg, gper, -rec[m]):
        return True
    for q in range(nptr[m], nptr[m + 1]):
        w, b = nwid[q], nidx[q]
        if (_inside_by(m, x, y, z, codes, centers, R, P, planes, nfaces, Lg, gper, w)
                and _inside_by(b, x, y, z, codes, centers, R, P, planes, nfaces, Lg, gper, w)):
            lo, hi = 0.0, w                          # the distance to m by bisection, what is left of the width for b
            for _ in range(12):
                g = 0.5 * (lo + hi)
                if _inside_by(m, x, y, z, codes, centers, R, P, planes, nfaces, Lg, gper, g):
                    hi = g
                else:
                    lo = g
            if _inside_by(b, x, y, z, codes, centers, R, P, planes, nfaces, Lg, gper, w - hi):
                return True
    return False


@njit(cache=True)
def _exit(m, ax, ay, az, bx, by, bz, codes, centers, R, P, planes, nfaces, Lg, gper, nk):
    """Where the segment a -> b leaves particle m (a inside): the share of the way, by bisection."""
    lo, hi = 0.0, 1.0
    for _ in range(18):
        t = 0.5 * (lo + hi)
        if _inside(m, ax + t * (bx - ax), ay + t * (by - ay), az + t * (bz - az), codes, centers, R, P, planes,
                   nfaces, Lg, gper, nk):
            lo = t
        else:
            hi = t
    return 0.5 * (lo + hi)


@njit(cache=True, parallel=True)
def _crossings(idx, n, per, h, owner, codes, centers, R, P, planes, nfaces, Lg, gper, delta, pts, tcut, gedge, film, nk):
    """Where every cut edge crosses the particle surfaces. An edge from one particle to another leaves the first
    at t1 and enters the second at t2: its vertex sits half way; with t2 > t1 a film of matrix lies between
    (film[e] = 1, gedge[e] its width along the edge), else the two overlap (film[e] = 0, a direct contact)."""
    n0, n1, n2 = n[0], n[1], n[2]
    na, nb, nc, nd = nk                              # a tuple does not enter a parallel loop
    for e in prange(idx.shape[0]):
        nk_ = (na, nb, nc, nd)
        base = idx[e] // 7
        et = idx[e] % 7
        k = base % n2
        j = (base // n2) % n1
        i = base // (n1 * n2)
        ii, jj, kk = i + _EOFF[et, 0], j + _EOFF[et, 1], k + _EOFF[et, 2]
        ax, ay, az = i * h, j * h, k * h
        bx, by, bz = ii * h, jj * h, kk * h
        if per[0] and ii >= n0:
            ii -= n0
        if per[1] and jj >= n1:
            jj -= n1
        if per[2] and kk >= n2:
            kk -= n2
        oa = owner[base]
        ob = owner[(ii * n1 + jj) * n2 + kk]
        film[e] = 0
        gedge[e] = 0.0
        if oa > 0 and ob == 0:
            t = _exit(oa - 1, ax, ay, az, bx, by, bz, codes, centers, R, P, planes, nfaces, Lg, gper, nk_)
        elif oa == 0 and ob > 0:
            t = 1.0 - _exit(ob - 1, bx, by, bz, ax, ay, az, codes, centers, R, P, planes, nfaces, Lg, gper, nk_)
        else:
            t1 = _exit(oa - 1, ax, ay, az, bx, by, bz, codes, centers, R, P, planes, nfaces, Lg, gper, nk_)
            t2 = 1.0 - _exit(ob - 1, bx, by, bz, ax, ay, az, codes, centers, R, P, planes, nfaces, Lg, gper, nk_)
            t = 0.5 * (t1 + t2)
            # the film's width along the edge; negative where the two overlap (the overlap's length along it, read
            # by the separated treatment of overlaps, build_mesh)
            gedge[e] = (t2 - t1) * h * math.sqrt(float(_EOFF[et, 0] + _EOFF[et, 1] + _EOFF[et, 2]))
            if t2 > t1:
                film[e] = 1
        if t < delta:
            t = delta
        elif t > 1.0 - delta:
            t = 1.0 - delta
        tcut[e] = t
        pts[e, 0] = ax + t * (bx - ax)
        pts[e, 1] = ay + t * (by - ay)
        pts[e, 2] = az + t * (bz - az)


@njit(cache=True)
def _emit(fill, tets, mat, cell, nt, a, b, c, d, m, ci):
    if fill:
        tets[nt, 0] = a
        tets[nt, 1] = b
        tets[nt, 2] = c
        tets[nt, 3] = d
        mat[nt] = m
        cell[nt] = ci
    return nt + 1


@njit(cache=True)
def _prism(fill, tets, mat, cell, nt, v, r, m, ci):
    """A prism (v0 v1 v2 | v3 v4 v5) as three tetrahedra, the diagonals through the vertex of lowest rank r."""
    s = 0
    for q in range(1, 6):
        if r[q] < r[s]:
            s = q
    w0, w1, w2 = v[_PR[s, 0]], v[_PR[s, 1]], v[_PR[s, 2]]
    w3, w4, w5 = v[_PR[s, 3]], v[_PR[s, 4]], v[_PR[s, 5]]
    if min(r[_PR[s, 1]], r[_PR[s, 5]]) < min(r[_PR[s, 2]], r[_PR[s, 4]]):
        nt = _emit(fill, tets, mat, cell, nt, w0, w1, w2, w5, m, ci)
        nt = _emit(fill, tets, mat, cell, nt, w0, w1, w5, w4, m, ci)
    else:
        nt = _emit(fill, tets, mat, cell, nt, w0, w1, w2, w4, m, ci)
        nt = _emit(fill, tets, mat, cell, nt, w0, w4, w2, w5, m, ci)
    return _emit(fill, tets, mat, cell, nt, w0, w4, w5, w3, m, ci)


@njit(cache=True)
def _tri_film(xa, xb, xc, ea, eb, ec, sa, sb, sc, da, db, dc, gedge, film, gmin, ri, rv, nr):
    """A triangle of a particle's cut surface: to each of its vertices that lie on a film, a third of its area
    over half the film's width normal to it (e: the cut edge, s: the side of the edge the particle is on, d:
    the edge's direction), the area without the width (an added contact resistance acts in series), and the first times
    the normal. A vertex on a particle-matrix interface that carries a resistance (film 2) gets the third of the area:
    the resistance divides it when the system is assembled. They are written as entries (edge, side; weight, area,
    normal) from number nr on, which _add_film adds to wside, aside and wn. Returns the entries so far."""
    ux, uy, uz = xb[0] - xa[0], xb[1] - xa[1], xb[2] - xa[2]
    vx, vy, vz = xc[0] - xa[0], xc[1] - xa[1], xc[2] - xa[2]
    nx, ny, nz = uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx
    nrm = math.sqrt(nx * nx + ny * ny + nz * nz)
    if nrm <= 0.0:
        return nr
    area = 0.5 * nrm
    for q in range(3):
        e = ea if q == 0 else (eb if q == 1 else ec)
        if e < 0 or film[e] == 0:
            continue
        ri[nr, 0], ri[nr, 1] = e, 0
        for b in range(5):
            rv[nr, b] = 0.0
        if film[e] == 2:
            rv[nr, 1] = area / 3.0
            nr += 1
            continue
        sd = sa if q == 0 else (sb if q == 1 else sc)
        d = da if q == 0 else (db if q == 1 else dc)
        dl = math.sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2])
        cosn = abs(nx * d[0] + ny * d[1] + nz * d[2]) / (nrm * dl)
        g = gedge[e] * cosn
        if g < gmin:
            g = gmin
        ri[nr, 1] = sd
        rv[nr, 0] = 2.0 * (area / 3.0) / g
        rv[nr, 1] = 2.0 * (area / 3.0)
        sg = 1.0 if nx * d[0] + ny * d[1] + nz * d[2] >= 0.0 else -1.0
        wgt = sg * 2.0 * (area / 3.0) / g / nrm
        rv[nr, 2], rv[nr, 3], rv[nr, 4] = wgt * nx, wgt * ny, wgt * nz
        nr += 1
    return nr


@njit(cache=True)
def _add_film(ri, rv, a, b, wside, wn, aside):
    """The entries a .. b - 1 of _tri_film added to the edges' sums (an edge of -1: no entry)."""
    for q in range(a, b):
        e, sd = ri[q, 0], ri[q, 1]
        if e < 0:
            continue
        wside[e, sd] += rv[q, 0]
        aside[e, sd] += rv[q, 1]
        for c in range(3):
            wn[e, sd, c] += rv[q, 2 + c]


@njit(cache=True)
def _cut_tet(fill, tets, mat, cell, nt, ci, v, X, o, lb, ed, nn, tcut, gedge, film, gmin, ri, rv, nr, sid, mid, rk, cx,
             dr, pr, rr, xs, ys, pid, prk, pln):
    """One background tetrahedron whose corners (v, at X, unwrapped) lie in different particles o (0: the matrix),
    divided by particle. ed[m, q] (m < q): the cut edge between corners m and q, measured from m, or -1. ri, rv: the
    entries of its films (_tri_film), from number nr on; twelve at most, only counted (a bound) when fill is False.
    Returns (tetrahedra so far, particles in it, entries so far). A particle-matrix edge with an interface resistance (film 2) has two
    vertices at its cut: the particle's (3e) and the matrix's (3e + 1), joined when the system is assembled."""
    npoly = 0
    ngroup = 0
    nmat = 0
    for m in range(4):
        for q in range(m + 1, 4):
            if o[m] != o[q]:
                e = ed[m, q]
                rk[m, q] = nn + e
                if film[e] == 1:
                    sid[m, q] = nn + 3 * e
                    mid[m, q] = nn + 3 * e + 1
                    sid[q, m] = nn + 3 * e + 2
                elif film[e] == 2:
                    # the particle's side keeps 3e, the matrix (which builds on mid) 3e + 1
                    mid[m, q] = nn + 3 * e + 1
                    if o[m] != 0:
                        sid[m, q] = nn + 3 * e
                        sid[q, m] = nn + 3 * e + 1
                    else:
                        sid[q, m] = nn + 3 * e
                        sid[m, q] = nn + 3 * e + 1
                else:
                    sid[m, q] = nn + 3 * e
                    mid[m, q] = nn + 3 * e
                    sid[q, m] = nn + 3 * e
                t = tcut[e]
                for a in range(3):
                    cx[m, q, a] = X[m, a] + t * (X[q, a] - X[m, a])
                    dr[m, q, a] = X[q, a] - X[m, a]
            else:
                rk[m, q] = -1
                sid[m, q] = -1
                mid[m, q] = -1
                sid[q, m] = -1
            ed[q, m] = ed[m, q]
            rk[q, m] = rk[m, q]
            mid[q, m] = mid[m, q]
            for a in range(3):
                cx[q, m, a] = cx[m, q, a]
                dr[q, m, a] = dr[m, q, a]
    for m in range(4):
        if o[m] == 0:
            nmat += 1
            continue
        first = True
        for q in range(m):
            if o[q] == o[m]:
                first = False
        if not first:
            continue
        ngroup += 1
        kx, ky = 0, 0
        for q in range(4):
            if o[q] == o[m]:
                xs[kx] = q
                kx += 1
            else:
                ys[ky] = q
                ky += 1
        if kx == 1:
            x = xs[0]
            y0, y1, y2 = ys[0], ys[1], ys[2]
            nt = _emit(fill, tets, mat, cell, nt, v[x], sid[x, y0], sid[x, y1], sid[x, y2], lb[x], ci)
            pid[npoly, 0], prk[npoly, 0] = mid[x, y0], rk[x, y0]
            pid[npoly, 1], prk[npoly, 1] = mid[x, y1], rk[x, y1]
            pid[npoly, 2], prk[npoly, 2] = mid[x, y2], rk[x, y2]
            pln[npoly] = 3
            if fill:
                nr = _tri_film(cx[x, y0], cx[x, y1], cx[x, y2], ed[x, y0], ed[x, y1], ed[x, y2],
                               0 if x < y0 else 1, 0 if x < y1 else 1, 0 if x < y2 else 1,
                               dr[x, y0], dr[x, y1], dr[x, y2], gedge, film, gmin, ri, rv, nr)
            else:
                for q in (y0, y1, y2):
                    nr += film[ed[x, q]] != 0
        elif kx == 2:
            x1, x2, y1, y2 = xs[0], xs[1], ys[0], ys[1]
            pr[0], pr[1], pr[2] = v[x1], sid[x1, y1], sid[x1, y2]
            pr[3], pr[4], pr[5] = v[x2], sid[x2, y1], sid[x2, y2]
            rr[0], rr[1], rr[2] = v[x1], rk[x1, y1], rk[x1, y2]
            rr[3], rr[4], rr[5] = v[x2], rk[x2, y1], rk[x2, y2]
            nt = _prism(fill, tets, mat, cell, nt, pr, rr, lb[x1], ci)
            # the cut surface, around: (x1,y1) (x1,y2) (x2,y2) (x2,y1)
            pid[npoly, 0], prk[npoly, 0] = mid[x1, y1], rk[x1, y1]
            pid[npoly, 1], prk[npoly, 1] = mid[x1, y2], rk[x1, y2]
            pid[npoly, 2], prk[npoly, 2] = mid[x2, y2], rk[x2, y2]
            pid[npoly, 3], prk[npoly, 3] = mid[x2, y1], rk[x2, y1]
            pln[npoly] = 4
            if fill:
                s11 = 0 if x1 < y1 else 1
                s12 = 0 if x1 < y2 else 1
                s22 = 0 if x2 < y2 else 1
                s21 = 0 if x2 < y1 else 1
                if min(rk[x1, y1], rk[x2, y2]) < min(rk[x1, y2], rk[x2, y1]):
                    nr = _tri_film(cx[x1, y1], cx[x1, y2], cx[x2, y2], ed[x1, y1], ed[x1, y2], ed[x2, y2],
                                   s11, s12, s22, dr[x1, y1], dr[x1, y2], dr[x2, y2], gedge, film, gmin, ri, rv, nr)
                    nr = _tri_film(cx[x1, y1], cx[x2, y2], cx[x2, y1], ed[x1, y1], ed[x2, y2], ed[x2, y1],
                                   s11, s22, s21, dr[x1, y1], dr[x2, y2], dr[x2, y1], gedge, film, gmin, ri, rv, nr)
                else:
                    nr = _tri_film(cx[x1, y2], cx[x2, y2], cx[x2, y1], ed[x1, y2], ed[x2, y2], ed[x2, y1],
                                   s12, s22, s21, dr[x1, y2], dr[x2, y2], dr[x2, y1], gedge, film, gmin, ri, rv, nr)
                    nr = _tri_film(cx[x1, y2], cx[x2, y1], cx[x1, y1], ed[x1, y2], ed[x2, y1], ed[x1, y1],
                                   s12, s21, s11, dr[x1, y2], dr[x2, y1], dr[x1, y1], gedge, film, gmin, ri, rv, nr)
            else:
                for q in (y1, y2):
                    nr += 2 * ((film[ed[x1, q]] != 0) + (film[ed[x2, q]] != 0))
        else:
            x1, x2, x3, y = xs[0], xs[1], xs[2], ys[0]
            pr[0], pr[1], pr[2] = sid[x1, y], sid[x2, y], sid[x3, y]
            pr[3], pr[4], pr[5] = v[x1], v[x2], v[x3]
            rr[0], rr[1], rr[2] = rk[x1, y], rk[x2, y], rk[x3, y]
            rr[3], rr[4], rr[5] = v[x1], v[x2], v[x3]
            nt = _prism(fill, tets, mat, cell, nt, pr, rr, lb[x1], ci)
            pid[npoly, 0], prk[npoly, 0] = mid[x1, y], rk[x1, y]
            pid[npoly, 1], prk[npoly, 1] = mid[x2, y], rk[x2, y]
            pid[npoly, 2], prk[npoly, 2] = mid[x3, y], rk[x3, y]
            pln[npoly] = 3
            if fill:
                nr = _tri_film(cx[x1, y], cx[x2, y], cx[x3, y], ed[x1, y], ed[x2, y], ed[x3, y],
                               0 if x1 < y else 1, 0 if x2 < y else 1, 0 if x3 < y else 1,
                               dr[x1, y], dr[x2, y], dr[x3, y], gedge, film, gmin, ri, rv, nr)
            else:
                for q in (x1, x2, x3):
                    nr += film[ed[q, y]] != 0
        npoly += 1
    if nmat == 0 and ngroup < 3:
        return nt, ngroup, nr
    # the matrix that is left: its hub
    hub = -1
    if nmat > 0:
        for m in range(4):
            if o[m] == 0 and (hub < 0 or v[m] < hub):
                hub = v[m]
    else:
        hr = -1
        for m in range(4):
            for q in range(m + 1, 4):
                if rk[m, q] >= 0 and (hr < 0 or rk[m, q] < hr):
                    hr = rk[m, q]
                    hub = mid[m, q]
    # what the matrix keeps of the four faces
    for f in range(4):
        a, b, c = _FACES[f, 0], _FACES[f, 1], _FACES[f, 2]
        fm = (1 if o[a] == 0 else 0) + (1 if o[b] == 0 else 0) + (1 if o[c] == 0 else 0)
        if fm == 3:
            pid[npoly, 0], pid[npoly, 1], pid[npoly, 2] = v[a], v[b], v[c]
            prk[npoly, 0], prk[npoly, 1], prk[npoly, 2] = v[a], v[b], v[c]
            pln[npoly] = 3
            npoly += 1
        elif fm == 2:
            if o[a] != 0:
                x, m1, m2 = a, b, c
            elif o[b] != 0:
                x, m1, m2 = b, a, c
            else:
                x, m1, m2 = c, a, b
            pid[npoly, 0], prk[npoly, 0] = v[m1], v[m1]
            pid[npoly, 1], prk[npoly, 1] = v[m2], v[m2]
            pid[npoly, 2], prk[npoly, 2] = mid[x, m2], rk[x, m2]
            pid[npoly, 3], prk[npoly, 3] = mid[x, m1], rk[x, m1]
            pln[npoly] = 4
            npoly += 1
        elif fm == 1:
            if o[a] == 0:
                m1, x1, x2 = a, b, c
            elif o[b] == 0:
                m1, x1, x2 = b, a, c
            else:
                m1, x1, x2 = c, a, b
            pid[npoly, 0], prk[npoly, 0] = v[m1], v[m1]
            pid[npoly, 1], prk[npoly, 1] = mid[x1, m1], rk[x1, m1]
            if o[x1] == o[x2]:
                pid[npoly, 2], prk[npoly, 2] = mid[x2, m1], rk[x2, m1]
                pln[npoly] = 3
            else:
                pid[npoly, 2], prk[npoly, 2] = mid[x1, x2], rk[x1, x2]
                pid[npoly, 3], prk[npoly, 3] = mid[x2, m1], rk[x2, m1]
                pln[npoly] = 4
            npoly += 1
        elif o[a] != o[b] and o[a] != o[c] and o[b] != o[c]:
            pid[npoly, 0], prk[npoly, 0] = mid[a, b], rk[a, b]
            pid[npoly, 1], prk[npoly, 1] = mid[b, c], rk[b, c]
            pid[npoly, 2], prk[npoly, 2] = mid[a, c], rk[a, c]
            pln[npoly] = 3
            npoly += 1
    for q in range(npoly):
        skip = False
        for a in range(pln[q]):
            if pid[q, a] == hub:
                skip = True
        if skip:
            continue
        if pln[q] == 3:
            nt = _emit(fill, tets, mat, cell, nt, hub, pid[q, 0], pid[q, 1], pid[q, 2], 0, ci)
        elif min(prk[q, 0], prk[q, 2]) < min(prk[q, 1], prk[q, 3]):
            nt = _emit(fill, tets, mat, cell, nt, hub, pid[q, 0], pid[q, 1], pid[q, 2], 0, ci)
            nt = _emit(fill, tets, mat, cell, nt, hub, pid[q, 0], pid[q, 2], pid[q, 3], 0, ci)
        else:
            nt = _emit(fill, tets, mat, cell, nt, hub, pid[q, 1], pid[q, 2], pid[q, 3], 0, ci)
            nt = _emit(fill, tets, mat, cell, nt, hub, pid[q, 1], pid[q, 3], pid[q, 0], 0, ci)
    return nt, ngroup, nr


@njit(cache=True)
def _slab(i, n, per, lab, owner, ecut, nn, h, tcut, gedge, film, gmin, fill, tets, mat, cell, wside, wn, aside, nt):
    """The tetrahedra of the lattice cells of layer i (along x), written from number nt on (fill False: only counted).
    Returns (the number after the last, lattice tetrahedra that hold two or more particles)."""
    n0, n1, n2 = n[0], n[1], n[2]
    c1 = n1 if per[1] else n1 - 1
    c2 = n2 if per[2] else n2 - 1
    nfilm = 0
    v = np.empty(4, np.int64)
    o = np.empty(4, np.int64)
    lb = np.empty(4, np.int64)
    off = np.zeros((4, 3), np.int64)
    X = np.zeros((4, 3))                     # corners, unwrapped
    sid = np.empty((4, 4), np.int64)         # the cut vertex of edge (m, q) on m's side
    mid = np.empty((4, 4), np.int64)         # its matrix vertex
    rk = np.empty((4, 4), np.int64)          # its rank
    ed = np.empty((4, 4), np.int64)          # its cut edge
    cx = np.zeros((4, 4, 3))                 # its position
    dr = np.zeros((4, 4, 3))                 # the edge's direction
    pr = np.empty(6, np.int64)
    rr = np.empty(6, np.int64)
    xs = np.empty(4, np.int64)
    ys = np.empty(4, np.int64)
    pid = np.empty((8, 4), np.int64)
    prk = np.empty((8, 4), np.int64)
    pln = np.empty(8, np.int64)
    ri, rv = np.empty((12, 2), np.int64), np.empty((12, 5))
    for j in range(c1):
        for k in range(c2):
            ci = (i * c1 + j) * c2 + k
            for p in range(6):
                for a in range(3):
                    off[0, a] = 0
                for m in range(1, 4):
                    for a in range(3):
                        off[m, a] = off[m - 1, a]
                    off[m, _PERMS[p, m - 1]] += 1
                for m in range(4):
                    ii, jj, kk = i + off[m, 0], j + off[m, 1], k + off[m, 2]
                    X[m, 0], X[m, 1], X[m, 2] = ii * h, jj * h, kk * h
                    if ii >= n0:
                        ii -= n0
                    if jj >= n1:
                        jj -= n1
                    if kk >= n2:
                        kk -= n2
                    v[m] = (ii * n1 + jj) * n2 + kk
                    o[m] = owner[v[m]]
                    lb[m] = lab[v[m]]
                if o[0] == o[1] and o[0] == o[2] and o[0] == o[3]:
                    nt = _emit(fill, tets, mat, cell, nt, v[0], v[1], v[2], v[3], lb[0], ci)
                    continue
                for m in range(4):
                    for q in range(m + 1, 4):
                        if o[m] != o[q]:
                            et = _ETYPE[(off[q, 0] - off[m, 0]) * 4 + (off[q, 1] - off[m, 1]) * 2
                                        + (off[q, 2] - off[m, 2])]
                            ed[m, q] = ecut[v[m] * 7 + et]
                        else:
                            ed[m, q] = -1
                        ed[q, m] = ed[m, q]
                nt, ng, nr = _cut_tet(fill, tets, mat, cell, nt, ci, v, X, o, lb, ed, nn, tcut, gedge, film, gmin, ri,
                                      rv, 0, sid, mid, rk, cx, dr, pr, rr, xs, ys, pid, prk, pln)
                if fill and nr:
                    _add_film(ri, rv, 0, nr, wside, wn, aside)
                if ng >= 2:
                    nfilm += 1
    return nt, nfilm


@njit(cache=True, parallel=True)
def _slabs(which, n, per, lab, owner, ecut, nn, h, tcut, gedge, film, gmin, fill, tets, mat, cell, wside, wn, aside, start,
           nfilm):
    """The layers `which` at once: their tetrahedra counted into start[i + 1], or written from start[i] on (fill)."""
    for q in prange(which.shape[0]):
        i = which[q]
        a, b = _slab(i, n, per, lab, owner, ecut, nn, h, tcut, gedge, film, gmin, fill, tets, mat, cell, wside, wn, aside,
                     start[i] if fill else 0)
        if not fill:
            start[i + 1] = a
        nfilm[i] = b


def _decompose(n, per, lab, owner, ecut, nn, h, tcut, gedge, film, gmin, wside, wn, aside):
    """The tetrahedra of the cut lattice on every core (5.18.0): (tets, mat, cell, lattice tetrahedra that hold two or
    more particles). Layers of cells next to each other share the cut edges between them, whose film weights (wside, wn,
    aside) both add to; so the even layers are filled at once, then the odd ones, then the last of an odd number
    of layers of a periodic lattice, which meets the first."""
    c0 = int(n[0]) if per[0] else int(n[0]) - 1
    start = np.zeros(c0 + 1, np.int64)
    nf = np.zeros(c0, np.int64)
    args = (n, per, lab, owner, ecut, nn, h, tcut, gedge, film, gmin)
    _slabs(np.arange(c0), *args, False, np.zeros((1, 4), np.int64), np.zeros(1, np.uint8), np.zeros(1, np.int32), wside, wn,
           aside, start, nf)
    np.cumsum(start, out=start)
    nt = int(start[-1])
    tets, mat, cell = np.empty((nt, 4), np.int64), np.empty(nt, np.uint8), np.empty(nt, np.int32)
    m = c0 - 1 if per[0] and c0 % 2 and c0 > 1 else c0
    for which in (np.arange(0, m, 2), np.arange(1, m, 2), np.arange(m, c0)):
        if len(which):
            _slabs(which, *args, True, tets, mat, cell, wside, wn, aside, start, nf)
    return tets, mat, cell, int(nf.sum())


@njit(cache=True, parallel=True)
def _cut_edges(owner, per, start, idx, ecut):
    """The lattice edges whose ends lie in different particles (or a particle and the matrix), as node * 7 + type in
    rising order: counted per layer into start[i + 1] (idx empty), or written from start[i] on, with their numbers in
    ecut (-1: an edge that is not cut)."""
    n0, n1, n2 = owner.shape
    fill = ecut.shape[0] > 0
    for i in prange(n0):
        c = start[i] if fill else 0
        for j in range(n1):
            for k in range(n2):
                o = owner[i, j, k]
                node = (i * n1 + j) * n2 + k
                for et in range(7):
                    ii, jj, kk = i + _EOFF[et, 0], j + _EOFF[et, 1], k + _EOFF[et, 2]
                    ok = (ii < n0 or per[0]) and (jj < n1 or per[1]) and (kk < n2 or per[2])
                    if ok:
                        ii = ii if ii < n0 else 0
                        jj = jj if jj < n1 else 0
                        kk = kk if kk < n2 else 0
                        ok = owner[ii, jj, kk] != o
                    if fill:
                        ecut[node * 7 + et] = c if ok else -1
                        if ok:
                            idx[c] = node * 7 + et
                    if ok:
                        c += 1
        if not fill:
            start[i + 1] = c


@njit(cache=True, parallel=True)
def _mark(tets, used):
    """used[v] for every vertex of the tetrahedra (threads that meet at a vertex write the same)."""
    for t in prange(tets.shape[0]):
        for m in range(4):
            used[tets[t, m]] = True


@njit(cache=True, parallel=True)
def _renumber(tets, new):
    for t in prange(tets.shape[0]):
        for m in range(4):
            tets[t, m] = new[tets[t, m]]


def supported(spec, ginfo, table):
    """None when the tetrahedral mesh can be made of this structure, else the reason it cannot."""
    parts = (ginfo or {}).get("particles") or {}
    if ginfo is None or ginfo.get("image"):
        return "a structure from an image has no particle shapes to mesh"
    if (ginfo.get("shape") and ginfo.get("necks") is None) or ginfo.get("region_map") is not None or ginfo.get("pressed"):
        return "a compressed structure lives on its voxels"
    if any(t["kind"] == "shell" for t in table):
        return "coated and hollow particles are not meshed yet"
    if sum(t["kind"] == "matrix" for t in table) > 1:
        return "sections with a further matrix are not meshed yet"
    if any(ph["shape"] in ("network", "image") and float(ph.get("vf") or 0) > 0 for ph in spec["phases"]):
        return "a network phase has no particle shapes to mesh"
    if not len(parts.get("codes", [])):
        return "there are no particles to mesh"
    return None


def no_necks(n):
    """neck_pairs' structure for n particles without a bonded contact."""
    return np.zeros(n + 1, np.int64), np.zeros(1, np.int64), np.zeros(1), np.zeros(max(n, 1))


def neck_pairs(ginfo, neck, Lg, gper, law=None):
    """The bonded contacts of a structure: for every particle its partners and the pair's bond width, as
    (pointers, partners, widths, recession of every particle's surface: 0 here, see keep_content), and the largest
    width. Two particles are bonded where their surfaces
    are closer than the gap two touching spheres of their sizes have a distance neck x r_s from the contact,
    neck^2 r_s (r_s + r_b) / (2 r_b) (r: half the smallest dimension of a particle, s the smaller, b the larger) -
    a neck of radius neck x r_s where the two touch, smaller where a gap is left, none beyond that width.
    The pairs listed are those whose bounding spheres come that close; the test of a point is exact.
    law (r_ref, p): a neck that depends on the size of the pair (sintering, 5.10.3): neck x (r_s / r_ref)^-p, at
    most 0.9 - the neck growth laws of diffusion sintering, (x / r)^m ~ t / r^k (Kuczynski 1949), give p = k / m:
    2/3 for grain-boundary diffusion (k 4, m 6), 4/7 for surface diffusion (4, 7), 3/5 for volume diffusion (3, 5).
    A sintered structure (5.19.0, solvers/sinter.py) brings its own: every contact with the neck that grew there."""
    parts = ginfo["particles"]
    n = len(parts["codes"])
    own = ginfo.get("necks")
    if own is not None:
        if own["grow"] <= 0 or own.get("as_contacts"):
            return no_necks(n), 0.0
        return (own["ptr"], own["idx"], own["w"], np.zeros(n)), float(own["grow"])
    if neck <= 0.0 or n < 2:
        return no_necks(n), 0.0
    from scipy.spatial import cKDTree
    meta = ginfo.get("poly_meta")
    rmin = np.array([0.5 * SH.min_dim(int(c), P, meta) for c, P in zip(parts["codes"], parts["P"])], float)
    rc = np.array([SH.circumradius(int(c), P) for c, P in zip(parts["codes"], parts["P"])], float)
    box = np.array([Lg[a] if gper[a] else 1e9 * max(Lg) for a in range(3)])
    c = np.mod(parts["centers"], box) if all(gper) else np.column_stack([np.mod(parts["centers"][:, a], box[a]) if gper[a]
                                                                      else parts["centers"][:, a] for a in range(3)])
    tree = cKDTree(c, boxsize=box)
    order = np.argsort(-rc)
    rank = np.empty(n, np.int64)
    rank[order] = np.arange(n)
    ii, jj, hh = [], [], []
    def nk_of(rs):
        if not law:
            return neck
        return min(0.9, neck * (rs / float(law[0])) ** (-float(law[1])))
    for i in order:
        # no pair with a smaller partner is wider than this
        wmax = (neck * neck if not law else 0.81) * rmin[i]
        for j in tree.query_ball_point(c[i], 2.0 * rc[i] + wmax):
            if rank[j] <= rank[i]:
                continue
            rs, rb = (rmin[j], rmin[i]) if rmin[j] <= rmin[i] else (rmin[i], rmin[j])
            nx_ = nk_of(rs)
            w = nx_ * nx_ * rs * (rs + rb) / (2.0 * rb)
            d = c[j] - c[i]
            d -= box * np.round(d / box)
            if float(np.sqrt((d * d).sum())) <= rc[i] + rc[j] + w:
                ii += [i, j]
                jj += [j, i]
                hh += [w, w]
    if not ii:
        return no_necks(n), 0.0
    ii, jj, hh = np.array(ii, np.int64), np.array(jj, np.int64), np.array(hh, float)
    o = np.argsort(ii, kind="stable")
    nptr = np.zeros(n + 1, np.int64)
    np.add.at(nptr, ii + 1, 1)
    return (np.cumsum(nptr), jj[o], hh[o], np.zeros(n)), float(hh.max())


@njit(cache=True)
def _neck_points(points, nbin, Lg, gper, codes, centers, R, P, planes, nfaces, ext, nk, rmax, own, depth, mate):
    """Every point against the particles and their necks: own[v] the particle (1-based) that holds it, depth[v] how
    far below that particle's surface it lies (rmax or more: rmax) or -1 where a neck holds it as well; outside the
    particles, own[v] = 0 and mate[v] the two particles (1-based) of the neck that holds it (0: none)."""
    nptr, nidx, nwid, _ = nk
    nv = points.shape[0]
    bs = np.empty(3)
    for a in range(3):
        bs[a] = Lg[a] / nbin[a]
    cnt = np.zeros(nbin[0] * nbin[1] * nbin[2] + 1, np.int64)
    bi = np.empty(nv, np.int64)
    for v in range(nv):
        i = min(max(int(points[v, 0] / bs[0]), 0), nbin[0] - 1)
        j = min(max(int(points[v, 1] / bs[1]), 0), nbin[1] - 1)
        k = min(max(int(points[v, 2] / bs[2]), 0), nbin[2] - 1)
        bi[v] = (i * nbin[1] + j) * nbin[2] + k
        cnt[bi[v] + 1] += 1
    for c in range(1, cnt.shape[0]):
        cnt[c] += cnt[c - 1]
    order = np.empty(nv, np.int64)
    fillp = cnt[:-1].copy()
    for v in range(nv):
        order[fillp[bi[v]]] = v
        fillp[bi[v]] += 1
    lo = np.empty(3, np.int64)
    hi = np.empty(3, np.int64)
    for m in range(codes.shape[0]):
        for a in range(3):
            lo[a] = int(math.floor((centers[m, a] - ext[m, a]) / bs[a]))
            hi[a] = int(math.floor((centers[m, a] + ext[m, a]) / bs[a]))
            if hi[a] - lo[a] + 1 > nbin[a]:
                lo[a], hi[a] = 0, nbin[a] - 1
        for i in range(lo[0], hi[0] + 1):
            ii = i % nbin[0] if gper[0] else i
            if ii < 0 or ii >= nbin[0]:
                continue
            for j in range(lo[1], hi[1] + 1):
                jj = j % nbin[1] if gper[1] else j
                if jj < 0 or jj >= nbin[1]:
                    continue
                for k in range(lo[2], hi[2] + 1):
                    kk = k % nbin[2] if gper[2] else k
                    if kk < 0 or kk >= nbin[2]:
                        continue
                    c = (ii * nbin[1] + jj) * nbin[2] + kk
                    for s in range(cnt[c], cnt[c + 1]):
                        v = order[s]
                        if own[v] != 0:
                            continue
                        x, y, z = points[v, 0], points[v, 1], points[v, 2]
                        if _inside_by(m, x, y, z, codes, centers, R, P, planes, nfaces, Lg, gper, 0.0):
                            own[v] = m + 1
                            mate[v, 0] = mate[v, 1] = 0
                            for q in range(nptr[m], nptr[m + 1]):
                                if _inside_by(nidx[q], x, y, z, codes, centers, R, P, planes, nfaces, Lg, gper, nwid[q]):
                                    depth[v] = -1.0
                                    break
                            else:
                                if _inside_by(m, x, y, z, codes, centers, R, P, planes, nfaces, Lg, gper, -rmax[m]):
                                    depth[v] = rmax[m]
                                else:
                                    a0, a1 = 0.0, rmax[m]
                                    for _ in range(16):
                                        g = 0.5 * (a0 + a1)
                                        if _inside_by(m, x, y, z, codes, centers, R, P, planes, nfaces, Lg, gper, -g):
                                            a0 = g
                                        else:
                                            a1 = g
                                    depth[v] = 0.5 * (a0 + a1)
                        elif mate[v, 0] == 0:
                            for q in range(nptr[m], nptr[m + 1]):
                                w, b = nwid[q], nidx[q]
                                if (_inside_by(m, x, y, z, codes, centers, R, P, planes, nfaces, Lg, gper, w)
                                        and _inside_by(b, x, y, z, codes, centers, R, P, planes, nfaces, Lg, gper, w)):
                                    a0, a1 = 0.0, w
                                    for _ in range(12):
                                        g = 0.5 * (a0 + a1)
                                        if _inside_by(m, x, y, z, codes, centers, R, P, planes, nfaces, Lg, gper, g):
                                            a1 = g
                                        else:
                                            a0 = g
                                    if _inside_by(b, x, y, z, codes, centers, R, P, planes, nfaces, Lg, gper, w - a1):
                                        mate[v, 0], mate[v, 1] = m + 1, b + 1
                                        break


def keep_content(ginfo, nk, grow, Lg, gper, keep=True, n=None):
    """The content of the structure with its bonded contacts, and (keep) the recession of every particle's surface
    that gives the necks their material: a neck outside the particles is paid half by each of its two, from its
    surface away from the necks, so that the particles and necks together hold what the particles held (5.18.2; the
    necks were added on top before). By counting points of a low-discrepancy sequence, for every shape.
    Returns (nk with the recessions, {"content", "content_added", "recession_rel", "kept"}): the content of the
    particles, that with the necks added on top, the mean recession / half the smallest dimension (by volume)."""
    parts = ginfo["particles"]
    npart = len(parts["codes"])
    n = int(n or min(max(2000 * npart, 1_000_000), 8_000_000))
    g = 1.2207440846057596                              # the plastic number: Kronecker's sequence in three dimensions
    q = np.arange(1, n + 1, dtype=float)
    pts = np.stack([np.mod(0.5 + q / g ** (a + 1), 1.0) * float(Lg[a]) for a in range(3)], axis=1)
    codes = parts["codes"].astype(np.int64)
    centers, R, P = (np.ascontiguousarray(parts[k], float) for k in ("centers", "R", "P"))
    planes, nfaces = ginfo["planes"]
    meta = ginfo.get("poly_meta")
    rmin = np.array([0.5 * SH.min_dim(int(c), p, meta) for c, p in zip(codes, P)], float)
    ext = np.array([np.abs(R[m]).T @ np.array(SH.local_half_extents(codes[m], P[m], planes, nfaces)) for m in range(npart)])
    ext = ext + grow
    nb = max(1, int(round((n / 12.0) ** (1.0 / 3.0))))
    nbin = np.maximum(1, np.round(nb * np.asarray(Lg) / np.max(Lg)).astype(np.int64))
    own, depth, mate = np.zeros(n, np.int64), np.zeros(n), np.zeros((n, 2), np.int64)
    _neck_points(pts, nbin, np.asarray(Lg, float), np.asarray(gper), codes, centers, R, P, planes, nfaces, ext, nk, 0.6 * rmin, own,
                 depth, mate)
    held = own > 0
    neck_ = ~held & (mate[:, 0] > 0)
    out = {"content": float(held.mean()), "content_added": float((held | neck_).mean()), "recession_rel": 0.0, "kept": True}
    rec = np.zeros(npart)
    if keep and neck_.any():
        owe = 0.5 * (np.bincount(mate[neck_, 0] - 1, minlength=npart) + np.bincount(mate[neck_, 1] - 1, minlength=npart))
        free = np.flatnonzero(held & (depth >= 0.0))
        order = free[np.lexsort((depth[free], own[free]))]
        first = np.searchsorted(own[order], np.arange(1, npart + 2))
        for m in np.flatnonzero(owe > 0):
            d = depth[order[first[m]:first[m + 1]]]
            k = owe[m]
            if len(d) == 0 or k >= len(d) or d[int(k)] >= 0.6 * rmin[m]:
                rec[m] = 0.6 * rmin[m]                               # necks as large as the particle itself
            else:
                i = int(k)
                a = d[i - 1] if i > 0 else 0.0
                rec[m] = a + (k - i) * (d[i] - a)
        v = np.bincount(own[held] - 1, minlength=npart).astype(float)
        out["recession_rel"] = float((v * rec / rmin).sum() / v.sum())
        lost = held & (depth >= 0.0) & (depth < rec[np.maximum(own - 1, 0)])
        out["content_kept"] = float((held | neck_).mean() - lost.mean())
        out["kept"] = bool(out["content_kept"] <= 1.003 * out["content"])
    return (nk[0], nk[1], nk[2], rec), out


def neck_cells(ginfo, nk, cell):
    """The cells of the mesh across a neck's radius, median over the bonded pairs (cell: the edge of the cells at every
    particle's contacts). Measured on necked spheres and pastes: 2 or more give the conductivity within 3 %, 0.75 a fifth
    too much."""
    parts, meta = ginfo["particles"], ginfo.get("poly_meta")
    r = np.array([0.5 * SH.min_dim(int(c), p, meta) for c, p in zip(parts["codes"], parts["P"])], float)
    a = np.repeat(np.arange(len(r)), np.diff(nk[0]))
    b = nk[1][:len(a)]
    if not len(a):
        return None
    x = (ginfo.get("necks") or {}).get("x")                       # a sintered structure knows its necks
    x = np.sqrt(2.0 * nk[2][:len(a)] * r[a] * r[b] / (r[a] + r[b])) if x is None or len(x) != len(a) else np.asarray(x, float)
    return float(np.median(x / np.minimum(np.broadcast_to(cell, r.shape)[a], np.broadcast_to(cell, r.shape)[b])))


def neck_text(c, keep):
    """The log's words on the content with its bonded contacts (keep_content)."""
    a, b = 100 * c["content"], 100 * c["content_added"]
    n = c.get("neck_cells")
    fine = "" if n is None else (f"; {n:.1f} cells across a neck's radius" + ("" if n >= 2 else
                                 " - fewer than 2: refine the mesh (more cells across a particle, or a finer voxel)"))
    if not keep:
        return f"; the necks are added to the particles: {a:.2f} -> {b:.2f} vol%" + fine
    return (f"; the necks' material ({b - a:.2f} vol%) comes from their particles, whose surfaces recede by "
            f"{100 * c['recession_rel']:.2f} % of their radius on average: {a:.2f} -> {100 * c.get('content_kept', c['content']):.2f} vol%"
            + ("" if c["kept"] else " (some necks are as large as their particles: not all of it could be taken)") + fine)


@njit(cache=True, parallel=True)
def _recede(owner, h, codes, centers, R, P, planes, nfaces, Lg, gper, rec):
    """The lattice nodes that a receded surface leaves outside its particle go to the matrix (owner 0)."""
    n0, n1, n2 = owner.shape
    for i in prange(n0):
        for j in range(n1):
            for k in range(n2):
                o = owner[i, j, k]
                if o > 0 and rec[o - 1] > 0.0 and not _inside_by(o - 1, i * h, j * h, k * h, codes, centers, R, P, planes,
                                                                nfaces, Lg, gper, -rec[o - 1]):
                    owner[i, j, k] = 0


@njit(cache=True)
def _neck_owners(owner, h, per, codes, centers, R, P, planes, nfaces, Lg, gper, nk, grow):
    """The lattice nodes in a bonded contact, given to the particle of lower number of the pair (owner: 3D, the
    particle number + 1 at every node, 0 in the matrix). Returns the nodes changed."""
    nptr = nk[0]
    n0, n1, n2 = owner.shape
    changed = 0
    for m in range(codes.shape[0]):
        if nptr[m + 1] == nptr[m]:
            continue
        hx, hy, hz = SH.local_half_extents(codes[m], P[m], planes, nfaces)
        ex = abs(R[m, 0, 0]) * hx + abs(R[m, 1, 0]) * hy + abs(R[m, 2, 0]) * hz + grow
        ey = abs(R[m, 0, 1]) * hx + abs(R[m, 1, 1]) * hy + abs(R[m, 2, 1]) * hz + grow
        ez = abs(R[m, 0, 2]) * hx + abs(R[m, 1, 2]) * hy + abs(R[m, 2, 2]) * hz + grow
        for i in range(int(math.floor((centers[m, 0] - ex) / h)), int(math.ceil((centers[m, 0] + ex) / h)) + 1):
            ii = i % n0 if per[0] else i
            if ii < 0 or ii >= n0:
                continue
            for j in range(int(math.floor((centers[m, 1] - ey) / h)), int(math.ceil((centers[m, 1] + ey) / h)) + 1):
                jj = j % n1 if per[1] else j
                if jj < 0 or jj >= n1:
                    continue
                for k in range(int(math.floor((centers[m, 2] - ez) / h)), int(math.ceil((centers[m, 2] + ez) / h)) + 1):
                    kk = k % n2 if per[2] else k
                    if kk < 0 or kk >= n2:
                        continue
                    o = owner[ii, jj, kk]
                    if o != 0 and o <= m + 1:
                        continue
                    if _inside(m, i * h, j * h, k * h, codes, centers, R, P, planes, nfaces, Lg, gper, nk):
                        owner[ii, jj, kk] = m + 1
                        changed += 1
    return changed


def _lattice_ends(idx, n, per, own):
    """The owners at both ends of the lattice's cut edges, and the edges' directions."""
    base = idx // 7
    et = idx % 7
    n0, n1, n2 = int(n[0]), int(n[1]), int(n[2])
    k = base % n2
    j = (base // n2) % n1
    i = base // (n1 * n2)
    off = _EOFF[et]
    ii, jj, kk = i + off[:, 0], j + off[:, 1], k + off[:, 2]
    if per[0]:
        ii = np.where(ii >= n0, ii - n0, ii)
    if per[1]:
        jj = np.where(jj >= n1, jj - n1, jj)
    if per[2]:
        kk = np.where(kk >= n2, kk - n2, kk)
    return own[base], own[(ii * n1 + jj) * n2 + kk], off.astype(float)


@njit(cache=True, parallel=True)
def _line_depths(pa, pb, dvec, codes, centers, R, P, planes, nfaces, Lg, gper, nk):
    """The overlap of every pair (pa[q], pb[q]) along the line of their centres (dvec: b's centre from a's, the
    nearest image): where the line leaves a less where it enters b, by bisection on the exact shapes (the same point
    test as the mesh). 0 where the line does not pass through the overlap."""
    out = np.zeros(len(pa))
    na, nb, nc, nd = nk
    for q in prange(len(pa)):
        nk_ = (na, nb, nc, nd)
        a, b = pa[q], pb[q]
        ax, ay, az = centers[a, 0], centers[a, 1], centers[a, 2]
        bx, by, bz = ax + dvec[q, 0], ay + dvec[q, 1], az + dvec[q, 2]
        D = math.sqrt(dvec[q, 0] ** 2 + dvec[q, 1] ** 2 + dvec[q, 2] ** 2)
        if D <= 0.0:
            continue
        t1 = _exit(a, ax, ay, az, bx, by, bz, codes, centers, R, P, planes, nfaces, Lg, gper, nk_)
        t2 = 1.0 - _exit(b, bx, by, bz, ax, ay, az, codes, centers, R, P, planes, nfaces, Lg, gper, nk_)
        # above the bisection's resolution (2^-18 of the line, twice): touching shapes are not an overlap
        if t1 - t2 > 1e-5:
            out[q] = (t1 - t2) * D
    return out


@njit(cache=True, parallel=True)
def _sep_gaps(pa, pb, xa, ev, shift, codes, centers, R, P, planes, nfaces, Lg, gper, nk, reach):
    """The film width along every edge between two separated particles, exactly: edge q runs from xa[q] (in
    particle pa[q]) along ev[q] towards particle pb[q], which is moved away by shift[q] (the pair's depth along the
    line of the centres). The width is where the edge enters the moved particle less where it leaves the first; an
    edge that does not reach the moved particle within `reach` edge lengths gets that far."""
    out = np.zeros(len(pa))
    nst = 48
    na, nb, nc, nd = nk
    for q in prange(len(pa)):
        nk_ = (na, nb, nc, nd)
        a, b = pa[q], pb[q]
        ax, ay, az = xa[q, 0], xa[q, 1], xa[q, 2]
        dx, dy, dz = ev[q, 0], ev[q, 1], ev[q, 2]
        ln = math.sqrt(dx * dx + dy * dy + dz * dz)
        t1 = _exit(a, ax, ay, az, ax + dx, ay + dy, az + dz, codes, centers, R, P, planes, nfaces, Lg, gper, nk_)
        sx, sy, sz = shift[q, 0], shift[q, 1], shift[q, 2]
        t2 = reach
        prev = t1
        if _inside_by(b, ax + t1 * dx - sx, ay + t1 * dy - sy, az + t1 * dz - sz, codes, centers, R, P, planes,
                      nfaces, Lg, gper, 0.0):
            t2 = t1
        else:
            for s in range(1, nst + 1):
                t = t1 + (reach - t1) * s / nst
                if _inside_by(b, ax + t * dx - sx, ay + t * dy - sy, az + t * dz - sz, codes, centers, R, P, planes,
                              nfaces, Lg, gper, 0.0):
                    lo, hi = prev, t
                    for _ in range(20):
                        tm = 0.5 * (lo + hi)
                        if _inside_by(b, ax + tm * dx - sx, ay + tm * dy - sy, az + tm * dz - sz, codes, centers, R, P,
                                      planes, nfaces, Lg, gper, 0.0):
                            hi = tm
                        else:
                            lo = tm
                    t2 = 0.5 * (lo + hi)
                    break
                prev = t
        out[q] = max(t2 - t1, 0.0) * ln
    return out


def _bonded_keys(nk, n_p):
    """The pair keys (lo * (n_p + 1) + hi) of the bonded contacts of neck_pairs - joined on purpose, never separated."""
    nptr, nidx = nk[0], nk[1]
    if nptr is None or len(nptr) < 2 or int(nptr[-1]) == 0:
        return np.zeros(0, np.int64)
    a = np.repeat(np.arange(len(nptr) - 1, dtype=np.int64), np.diff(np.asarray(nptr, np.int64)))
    b = np.asarray(nidx, np.int64)[:len(a)]
    return np.unique(np.minimum(a, b) * (n_p + 1) + np.maximum(a, b))


def _separate_overlaps(oa, ob, de, gedge, film, centers, Lg, gper, cos_min=0.2, shapes=None, xa=None, ev=None,
                       intended=None, bonded=None):
    """Overlapping particles as touching ones (overlap="separate"): a pair whose shapes overlap by delta (the
    deepest overlap along the line of their centres) is met as if moved apart by delta - every edge between the two
    carries a film whose width is the geometric one plus delta along the edge's share of that line, so the overlap
    face and the films around it conduct as the films of the two particles just touching (and, in elasticity, as
    a thin layer held between them). The overlap stays in the geometry (the loading, the arrangement); its contact
    conducts as a contact, not as a neck of solid. oa, ob: the owners at the ends of every cut edge (0 the
    matrix), de its direction. shapes (codes, R, P, planes, nfaces): delta is then measured on the exact shapes along
    the line of the centres, so that it does not depend on where the lattice falls (the edges that cross an overlap
    see part of it); the deepest overlap the edges see stays the floor, for an overlap off that line (two platelets
    crossing at their rims). xa, ev (every cut edge's start point and vector, in µm): the width of every film of a
    separated pair is then measured exactly, along the edge to the partner moved back by delta in the direction of
    the two centres as they stand at the edge (_sep_gaps; in a small periodic box two particles touch on both sides)
    - the edge's own share of the overlap is cut off where a lattice node lies in both particles, which made the
    films too wide at deep overlaps (5 % of d: 9 % below touching; now +1 %). Simple cubic spheres, contrast 150, 20
    cells across: separated overlaps of 0.5 / 1 / 2 / 5 % of d read +2 / +5 / +10 / +1 % over touching ones (their
    cell is that much smaller), merged 2.0 / 2.5 / 3.3 / 5.0 times. intended (per particle): particles of a phase
    whose overlap is permitted (agglomerates, sintered contacts) keep their overlaps as merged contacts. bonded:
    neck_pairs' structure - the bonded contacts (tet_neck) are joined on purpose and are not separated (they had
    been: AlSiC with a neck of 0.6 came out 8.54 ppm/K instead of 8.20). Returns the number of separated pairs."""
    pp = np.flatnonzero((oa > 0) & (ob > 0) & (oa != ob))
    if intended is not None and len(pp):
        intended = np.asarray(intended, bool)
        pp = pp[~(intended[oa[pp] - 1] | intended[ob[pp] - 1])]
    if bonded is not None and len(pp):
        bk = _bonded_keys(bonded, int(centers.shape[0]))
        if len(bk):
            a0, b0 = oa[pp].astype(np.int64) - 1, ob[pp].astype(np.int64) - 1
            k0 = np.minimum(a0, b0) * (int(centers.shape[0]) + 1) + np.maximum(a0, b0)
            pp = pp[~np.isin(k0, bk)]
    if not len(pp):
        return 0
    a, b = oa[pp] - 1, ob[pp] - 1
    dvec = centers[b] - centers[a]
    for ax in range(3):
        if gper[ax]:
            dvec[:, ax] -= Lg[ax] * np.floor(dvec[:, ax] / Lg[ax] + 0.5)
    nab = dvec / np.maximum(np.linalg.norm(dvec, axis=1, keepdims=True), 1e-30)
    de = np.asarray(de, float)[pp]
    de = de / np.maximum(np.linalg.norm(de, axis=1, keepdims=True), 1e-30)
    cos = np.maximum(np.abs(np.sum(de * nab, axis=1)), cos_min)
    # the pair's overlap depth: the deepest overlap of its edges, measured along the line of the centres
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    key = lo.astype(np.int64) * (int(centers.shape[0]) + 1) + hi
    depth = np.maximum(-gedge[pp], 0.0) * cos
    uk, inv = np.unique(key, return_inverse=True)
    dp = np.zeros(len(uk))
    np.maximum.at(dp, inv, depth)
    if shapes is not None and len(uk):
        codes, R, P, planes, nfaces = shapes
        first = np.zeros(len(uk), np.int64)
        first[inv[::-1]] = np.arange(len(inv))[::-1]
        n_p = int(centers.shape[0])
        none = no_necks(n_p)
        dl = _line_depths(a[first].astype(np.int64), b[first].astype(np.int64), np.ascontiguousarray(dvec[first]),
                          np.asarray(codes, np.int64), np.ascontiguousarray(centers, float), np.ascontiguousarray(R, float),
                          np.ascontiguousarray(P, float), planes, nfaces, np.asarray(Lg, float), np.asarray(gper),
                          none)
        dp = np.maximum(dp, dl)
    sel = dp[inv] > 0.0
    e = pp[sel]
    if shapes is not None and xa is not None and ev is not None and len(e):
        # the partner moves away along the line of the two centres as they stand at this edge: the images nearest
        # the edge (in a small periodic box two particles can touch on both sides, through the boundary too)
        x0 = np.asarray(xa, float)[e]
        ra = centers[a[sel]] - x0
        rb = centers[b[sel]] - x0
        for ax in range(3):
            if gper[ax]:
                ra[:, ax] -= Lg[ax] * np.floor(ra[:, ax] / Lg[ax] + 0.5)
                rb[:, ax] -= Lg[ax] * np.floor(rb[:, ax] / Lg[ax] + 0.5)
        nloc = rb - ra
        nloc /= np.maximum(np.linalg.norm(nloc, axis=1, keepdims=True), 1e-30)
        sh = nloc * dp[inv][sel][:, None]
        gedge[e] = _sep_gaps(a[sel].astype(np.int64), b[sel].astype(np.int64), np.ascontiguousarray(xa[e], float),
                             np.ascontiguousarray(ev[e], float), np.ascontiguousarray(sh), np.asarray(codes, np.int64),
                             np.ascontiguousarray(centers, float), np.ascontiguousarray(R, float),
                             np.ascontiguousarray(P, float), planes, nfaces, np.asarray(Lg, float), np.asarray(gper),
                             none, 3.0)
    else:
        gedge[e] = gedge[e] + dp[inv][sel] / cos[sel]
    film[e] = 1
    # a pair that only touches (no depth to undo: drawn exactly at contact) is met through the thinnest film too,
    # not through a vertex the two share (5.13.0): up to 5.12 such a pair conducted metal to metal over a
    # lattice cell, the area set by the grid
    rest = pp[film[pp] == 0]
    if len(rest):
        film[rest] = 1
        gedge[rest] = np.maximum(gedge[rest], 0.0)
    return int(np.count_nonzero(dp > 0.0))


# The thinnest film the solve carries, in lattice spacings: a physical t0 below it is raised to it. Films down to a
# few thousandths of the spacing solve in the same number of iterations (t0 = 2 nm at h = 0.5 um: 37-76 iterations,
# as at 10 nm); below, the film springs grow stiff against the elements without changing the result.
GAP_FLOOR = 2e-3


def _split_interfaces(oa, ob, film, split):
    """The particle-matrix edges of the particles whose interface carries a resistance (split[particle]) get two
    vertices joined by an interface element (film 2). Returns their number."""
    if split is None or not np.any(split):
        return 0
    pm = np.flatnonzero(((oa > 0) & (ob == 0)) | ((oa == 0) & (ob > 0)))
    if not len(pm):
        return 0
    p = np.where(oa[pm] > 0, oa[pm], ob[pm]) - 1
    sel = pm[split[p]]
    film[sel] = 2
    return int(len(sel))


def _springs(nn, ne, used, new, film_e, wside, wn, aside, cpt, points, lut, oa, ob):
    """The interface elements of a cut mesh: the films (two springs per film, each particle's vertex to the film's
    vertex; their weights per unit matrix conductivity, their areas for a contact resistance in series, the
    materials on both sides) and the particle-matrix interfaces with a resistance (one spring, the particle's vertex
    to the matrix's; its area and the particle's material). Returns the points with the films' lone vertices added
    and those arrays."""
    fe = np.flatnonzero(film_e[:ne] == 1)
    if len(fe):
        fe = fe[used[nn + 3 * fe] & used[nn + 3 * fe + 2]]
    springs = np.zeros((2 * len(fe), 2), np.int64)
    sw = np.zeros(2 * len(fe))
    sa = np.zeros(2 * len(fe))
    sn = np.zeros((2 * len(fe), 3))
    slab = np.zeros((2 * len(fe), 2), np.int64)
    if len(fe):
        # a film vertex no matrix element uses is still the node the two springs meet at
        lone = ~used[nn + 3 * fe + 1]
        extra = np.arange(int(lone.sum())) + len(points)
        midv = np.where(lone, 0, new[nn + 3 * fe + 1])
        midv[lone] = extra
        points = np.concatenate([points, cpt[fe[lone]]])
        springs[0::2, 0], springs[0::2, 1] = new[nn + 3 * fe], midv
        springs[1::2, 0], springs[1::2, 1] = new[nn + 3 * fe + 2], midv
        sw[0::2], sw[1::2] = wside[fe, 0], wside[fe, 1]
        sa[0::2], sa[1::2] = aside[fe, 0], aside[fe, 1]
        sn[0::2], sn[1::2] = wn[fe, 0], wn[fe, 1]
        la, lb = lut[oa[fe]], lut[ob[fe]]
        slab[0::2, 0], slab[0::2, 1] = la, lb
        slab[1::2, 0], slab[1::2, 1] = la, lb
    ie = np.flatnonzero(film_e[:ne] == 2)
    if len(ie):
        ie = ie[used[nn + 3 * ie] & used[nn + 3 * ie + 1]]
    iface = np.zeros((len(ie), 2), np.int64)
    ia = np.zeros(len(ie))
    ilab = np.zeros(len(ie), np.int64)
    if len(ie):
        iface[:, 0], iface[:, 1] = new[nn + 3 * ie], new[nn + 3 * ie + 1]
        ia = aside[ie, 0] + aside[ie, 1]
        ilab = np.where(oa[ie] > 0, lut[oa[ie]], lut[ob[ie]])
    return points, fe, springs, sw, sa, sn, slab, iface, ia, ilab


def build_mesh(N, h, ginfo, gen_phases, mat_of_phase, nz=None, periodic=None, delta=DELTA, log=None, neck=0.0,
               neck_law=None, overlap="merged", split_phases=None, t0_um=None, neck_keep=False):
    """The body-fitted mesh of a generated structure on the lattice of its voxel corners.

    N, h, nz: the voxel grid (nz: a film's voxels in z). mat_of_phase[i]: the material label of generator phase
    i (the matrix is label 0). periodic: per axis, whether the mesh wraps (default: x and y, and z unless a film).
    Returns {"points" µm, "tets", "mat", "cell" (the voxel a tetrahedron lies in), "springs" and "spring_w"
    (the films), "n" lattice nodes per axis, "cells", "per", "L" µm, "h", counts}."""
    t0 = time.time()
    film = bool(ginfo.get("film"))
    nzv = int(nz) if nz is not None else (int(round(ginfo["T_um"] / h)) if film else N)
    gper = np.array([True, True, not film])
    per = np.array(gper if periodic is None else periodic, np.bool_)
    # the particle at every lattice node: the particles drawn at the nodes (half a voxel from the voxel centres)
    owner, phase_of = GEN.rasterize_owner(N, h, ginfo, gen_phases, nz=(nzv + 1) if film else None, offset_um=-0.5 * h,
                                          shape=None if film or nzv == N else (N, N, nzv), necks=False)
    for ax in range(3):
        if not per[ax] and gper[ax]:
            pad = [(0, 0)] * 3
            pad[ax] = (0, 1)
            owner = np.pad(owner, pad, mode="wrap")
    n = np.array(owner.shape, np.int64)
    parts = ginfo["particles"]
    planes, nfaces = ginfo["planes"]
    Lg = np.array([N * h, N * h, nzv * h], float)
    nk, grow = neck_pairs(ginfo, float(neck), Lg, gper, neck_law)
    n_neck_nodes = 0
    content = None
    if grow > 0.0:
        owner = np.ascontiguousarray(owner)
        nk, content = keep_content(ginfo, nk, grow, Lg, gper, keep=neck_keep)
        content["neck_cells"] = neck_cells(ginfo, nk, float(h))
        if neck_keep:
            _recede(owner, float(h), parts["codes"].astype(np.int64), np.ascontiguousarray(parts["centers"], float),
                    np.ascontiguousarray(parts["R"], float), np.ascontiguousarray(parts["P"], float), planes, nfaces, Lg, gper, nk[3])
        n_neck_nodes = _neck_owners(owner, float(h), per, parts["codes"].astype(np.int64),
                                    np.ascontiguousarray(parts["centers"], float), np.ascontiguousarray(parts["R"], float),
                                    np.ascontiguousarray(parts["P"], float), planes, nfaces, Lg, gper, nk, grow)
    lut = np.zeros(len(phase_of), np.int64)
    for q, ph in enumerate(phase_of):
        if ph >= 0:
            lut[q] = int(mat_of_phase[int(ph)])
    lut[0] = 0
    lab3 = lut[owner]
    nn = int(owner.size)
    # the cut edges: ends in different particles (or a particle and the matrix)
    owner = np.ascontiguousarray(owner)
    start = np.zeros(int(n[0]) + 1, np.int64)
    _cut_edges(owner, per, start, np.zeros(0, np.int64), np.zeros(0, np.int32))
    np.cumsum(start, out=start)
    ne = int(start[-1])
    idx = np.empty(ne, np.int64)
    ecut = np.empty(nn * 7, np.int32)
    _cut_edges(owner, per, start, idx, ecut)
    cpt = np.zeros((max(ne, 1), 3))
    tcut = np.zeros(max(ne, 1))
    gedge = np.zeros(max(ne, 1))
    film_e = np.zeros(max(ne, 1), np.int8)
    lab = np.ascontiguousarray(lab3.ravel())
    own = np.ascontiguousarray(owner.ravel().astype(np.int64))
    if ne:
        _crossings(idx, n, per, float(h), own, parts["codes"].astype(np.int64),
                   np.ascontiguousarray(parts["centers"], float), np.ascontiguousarray(parts["R"], float),
                   np.ascontiguousarray(parts["P"], float), planes, nfaces, Lg, gper, float(delta), cpt, tcut, gedge,
                   film_e, nk)
    n_sep = n_if = 0
    if ne:
        oa_e, ob_e, de_e = _lattice_ends(idx, n, per, own)
    else:
        oa_e = ob_e = np.zeros(0, np.int64)
        de_e = np.zeros((0, 3))
    if overlap == "separate" and ne:
        # every cut edge's start (the lattice node of idx) and vector, for the exact film widths of separated pairs
        bse = idx // 7
        xa_e = np.column_stack([bse // (int(n[1]) * int(n[2])), (bse // int(n[2])) % int(n[1]), bse % int(n[2])]) * float(h)
        intended = np.array([bool(gen_phases[int(p)].get("overlap")) for p in parts["phase"]], bool)
        n_sep = _separate_overlaps(oa_e, ob_e, de_e, gedge, film_e, np.ascontiguousarray(parts["centers"], float), Lg,
                                   gper, shapes=(parts["codes"], parts["R"], parts["P"], planes, nfaces),
                                   xa=xa_e.astype(float), ev=de_e * float(h), intended=intended, bonded=nk)
    if split_phases and ne:
        split = np.isin(np.asarray(parts["phase"], np.int64), np.asarray(sorted(split_phases), np.int64))
        n_if = _split_interfaces(oa_e, ob_e, film_e, split)
    # the thinnest film: the physical t0 when given (not below GAP_FLOOR of the spacing), else GAP_MIN of it
    gmin = float(max(t0_um, GAP_FLOOR * h)) if t0_um is not None else float(GAP_MIN * h)
    wside = np.zeros((max(ne, 1), 2))
    wn = np.zeros((max(ne, 2), 2, 3))
    aside = np.zeros((max(ne, 1), 2))
    tets, mat, cell, nfilm = _decompose(n, per, lab, own, ecut, nn, float(h), tcut, gedge, film_e, gmin, wside, wn, aside)
    nt = len(tets)
    del ecut
    # the vertices in use, renumbered: the lattice nodes first, then up to three per cut edge
    used = np.zeros(nn + 3 * ne, np.bool_)
    used[:nn] = True
    _mark(tets, used)
    new = np.cumsum(used) - 1
    _renumber(tets, new)
    g = np.meshgrid(np.arange(n[0]) * h, np.arange(n[1]) * h, np.arange(n[2]) * h, indexing="ij")
    cut_ids = np.flatnonzero(used[nn:])
    points = np.concatenate([np.stack([a.ravel() for a in g], axis=1), cpt[cut_ids // 3]])
    # the films and the resisting interfaces as springs (per unit matrix conductivity; areas for the resistances)
    points, fe, springs, sw, sa, sn, slab, iface, ia, ilab = _springs(nn, ne, used, new, film_e, wside, wn, aside, cpt,
                                                                     points, lut, oa_e, ob_e)
    cells = np.array([n[a] if per[a] else n[a] - 1 for a in range(3)], np.int64)
    L = cells * float(h)
    clamped = int(np.count_nonzero((tcut[:ne] <= delta * (1 + 1e-9)) | (tcut[:ne] >= 1 - delta * (1 + 1e-9)))) if ne else 0
    mesh = {"points": points, "tets": tets, "mat": mat, "cell": cell, "n": n, "cells": cells, "per": per, "L": L,
            "h": float(h), "n_nodes": nn, "n_cut": ne, "n_film_edges": int(len(fe)), "n_film_tets": int(nfilm),
            "springs": springs, "spring_w": sw, "spring_n": sn, "n_clamped": clamped, "seconds": time.time() - t0,
            "spring_a": sa, "spring_lab": slab, "iface": iface, "iface_a": ia, "iface_lab": ilab, "t0_um": gmin,
            "neck": float(neck), "n_bonded": int(len(nk[1]) // 2) if grow > 0.0 else 0, "n_neck_nodes": int(n_neck_nodes),
            "neck_content": content,
            "overlap": overlap, "n_separated": int(n_sep), "n_iface_edges": int(n_if),
            "film_gap_um": (float(np.median(gedge[fe])) if len(fe) else 0.0)}
    if log:
        log(f"    tetrahedral mesh: {nt:,} tetrahedra on {len(points):,} vertices ({ne:,} edges cut at the particles' "
            f"surfaces; {len(fe):,} of them cross a film of matrix between two particles thinner than the lattice - "
            f"median {mesh['film_gap_um']:.3g} µm - carried as interface elements"
            + (f"; bonded contacts with a neck of {neck:g} x the particle radius: {mesh['n_bonded']:,} pairs of "
               f"particles are close enough to be joined" if neck > 0 else "")
            + (neck_text(content, neck_keep) if content else "")
            + (f"; {n_sep:,} overlapping pairs met as touching ones (their films widened by the overlap)" if n_sep else "")
            + (f"; {len(iface):,} interface elements carry the particle-matrix resistance" if len(iface) else "")
            + (f"; thinnest film {1000 * gmin:.3g} nm" if t0_um is not None else "")
            + f") ({mesh['seconds']:.1f} s)")
    return mesh


# =========================================================================
# P1 elements
# =========================================================================
def assemble(mesh, vals, r_int=None, r_c=None, contact=None, links=None, k_film=None):
    """The stiffness matrix (CSR), the load of a unit gradient along each axis, the mesh volume, and a dict the
    solver keeps its multigrid in (one set-up for all directions).

    r_int: per material label, the particle-matrix interface resistance (m²K/W) of the interfaces the mesh split
    (build_mesh split_phases): an interface element of conductance area / R_int. r_c: per pair of material labels,
    a contact resistance (m²K/W) in series with the films between two particles: the film of width g conducts
    k_m / (g + k_m (R_c + R_int,a + R_int,b)) per area - the film's two filler-resin interfaces with it (5.17.1).
    Both act on the property solved with them (the thermal conductivity).

    contact (the electrical conductivity): {"rc": per pair of material labels the contact resistance per area
    (ohm m², 0 = none), "touch_um": the film width up to which two particles touch}. Electrons do not cross a resin
    film the way phonons do: a film between two particles that touch (drawn touching or overlapping, its width the
    thinnest film t0) is a metallic contact - it conducts as the less conductive of the two particles over its
    width, in series with rc where set - while a wider film stays resin (insulating for a metal in epoxy). Only
    pairs of particles whose rc entry is not negative are contacts (the matrix is never one).

    links (5.13.0, the contacts between particles of contacts.py, for any conduction property): (vertex a, vertex b,
    conductance in the stiffness' units, value x um) - the contacts taken from the particles' exact shapes; with
    them the electrical films all stay resin (no metallic contact by a lattice edge)."""
    tets, points = mesh["tets"], mesh["points"]
    nv = len(points)
    kt = np.asarray(vals, float)[mesh["mat"]]
    vol = float(FK.volumes(mesh, len(vals)).sum())
    sp, sw = mesh.get("springs"), mesh.get("spring_w")
    ifc = mesh.get("iface")
    # the graph of the stiffness, then its rows, each vertex its own (femkern, 5.18.0)
    pairs = [(x[:, 0], x[:, 1]) for x in (sp, ifc) if x is not None and len(x)]
    if links is not None and len(links[0]):
        pairs.append((links[0], links[1]))
    g = FK.graph(tets, nv, pairs)
    gp, gj = g["indptr"], g["indices"]
    kd = np.empty(len(gj))
    F = np.empty((nv, 3))
    FK.scalar(tets, points, kt, mesh["per"], mesh["L"], g["ptr"], g["inc"], g["edge"], gp, gj, kd, F)
    del g, kt

    def join(a, b, c):
        FK.add_pairs(gp, gj, kd, np.ascontiguousarray(a, np.int64), np.ascontiguousarray(b, np.int64),
                     np.ascontiguousarray(c, float))
    # the matrix is label 0; the films are resin where the matrix carries fines (k_film, pipeline.film_value)
    km = float(np.asarray(vals, float)[0]) if k_film is None else float(k_film)
    if sp is not None and len(sp):
        w = np.asarray(sw, float)
        if ((r_c is not None or r_int is not None) and mesh.get("spring_a") is not None
                and len(mesh["spring_a"]) == len(w)):
            lab = mesh["spring_lab"]
            rc = np.zeros(len(w))
            if r_c is not None:
                rc += np.asarray(r_c, float)[lab[:, 0], lab[:, 1]]
            if r_int is not None:
                # the film's two filler-resin interfaces (5.17.1): heat leaves the one particle through its resin
                # interface and enters the other through its own, as on every other particle-resin surface
                ri = np.asarray(r_int, float)
                rc += ri[lab[:, 0]] + ri[lab[:, 1]]
            if np.any(rc > 0):
                # each spring is half a film: weight a / (mean width), the contact resistance as a width k_m R_c
                a_ = np.asarray(mesh["spring_a"], float)
                gm = a_ / np.maximum(w, 1e-300)
                w = np.where(rc > 0, a_ / np.maximum(gm + km * rc * 1e6, 1e-300), w)
        c = km * w
        if contact is not None and mesh.get("spring_a") is not None and len(mesh["spring_a"]) == len(w):
            lab = mesh["spring_lab"]
            kv = np.asarray(vals, float)
            rcm = np.asarray(contact["rc"], float)[lab[:, 0], lab[:, 1]]
            a_ = np.asarray(mesh["spring_a"], float)
            gm = a_ / np.maximum(np.asarray(sw, float), 1e-300)             # the film's width, µm (as for R_c above)
            touch = (rcm >= 0) & (lab[:, 0] > 0) & (lab[:, 1] > 0) & (gm <= float(contact["touch_um"]))
            if links is not None:
                touch[:] = False
            mesh["n_contact_springs"] = int(np.count_nonzero(touch))
            if np.any(touch):
                kp = np.minimum(kv[lab[:, 0]], kv[lab[:, 1]])
                # the film conducts as the particle over its width, the contact resistance in series - the form of the
                # thermal R_c above, which meets the exact series sum of slabs and films (-0.3 %)
                cc = a_ / np.maximum(gm / np.maximum(kp, 1e-300) + np.maximum(rcm, 0.0) * 1e6, 1e-300)
                c = np.where(touch, cc, c)
        join(sp[:, 0], sp[:, 1], c)
    extra = {}
    if links is not None and len(links[0]):
        la, lb, lg = links[0], links[1], np.asarray(links[2], float)
        join(la, lb, lg)
        # a contact joins vertices micrometres apart: the macroscopic gradient drives it over their distance
        # (T = G.x + u: the energy g (u_b - u_a + G.dx)^2 adds g dx to the load), and its current is part of the
        # mean flux (conductivity()) - a film spring's vertices lie a film's width apart, where this is nil
        dx = np.asarray(points, float)[lb] - np.asarray(points, float)[la]
        Lp = np.asarray(mesh["L"], float)
        for ax in range(3):
            if mesh["per"][ax]:
                dx[:, ax] -= Lp[ax] * np.round(dx[:, ax] / Lp[ax])
        np.add.at(F, la, lg[:, None] * dx)
        np.add.at(F, lb, -lg[:, None] * dx)
        extra["links"] = (la, lb, lg, dx)
    if ifc is not None and len(ifc):
        if r_int is None:
            raise ValueError("this mesh splits the particle-matrix interfaces: their resistance (r_int) is needed")
        ri = np.asarray(r_int, float)[mesh["iface_lab"]]
        # conductance area / R_int, in the stiffness' units (W/m.K x um): area um² x 1e-6 / R_int
        c = np.asarray(mesh["iface_a"], float) * 1e-6 / np.maximum(ri, 1e-30)
        join(ifc[:, 0], ifc[:, 1], c)
    return sparse.csr_matrix((kd, gj, gp), shape=(nv, nv)), F, vol, extra


def _pcg(A, b, tol, maxiter, callback=None, should_stop=None, x0=None, cache=None, key="mg"):
    """Conjugate gradients with smoothed-aggregation AMG: PyAMG's hierarchy, cycled on all cores (mgsolve.py);
    PyAMG's own cycle where that is not available, Jacobi where PyAMG is missing. cache: a dict that keeps the
    hierarchy for the next right-hand side."""
    from scipy.sparse.linalg import LinearOperator, cg
    cache = {} if cache is None else cache
    try:
        if key not in cache:
            from . import amgsetup as AS
            from . import mgsolve as MG
            ml = AS.hierarchy(A, max_coarse=1000, theta=0.01)     # 0.01: particles loose in an insulator (5.18.1)
            cache[key] = (MG.Multigrid(ml, degree=3), MG)
            del ml
        M, MG = cache[key]
        from . import gpu_krylov as GK
        X0 = None if x0 is None else x0.reshape(-1, 1)
        got = GK.pcg(M, b.reshape(-1, 1), tol, maxiter, callback, should_stop, X0) if GK.wanted(len(b)) else None
        how = f"AMG, {GK.where()}" if got is not None else "AMG, all cores" + (f" (not on the GPU: {GK.why()})"
                                                                               if GK.why() else "")
        X, its, res, ok, _ = got or MG.pcg(None, b.reshape(-1, 1), M, tol=tol, maxiter=maxiter, callback=callback,
                                           should_stop=should_stop, X0=X0)
        return X[:, 0].copy(), int(its[0]), float(res[0]), bool(ok[0]), how
    except InterruptedError:
        raise
    except Exception:                                                # noqa: BLE001
        pass
    how = "AMG"
    try:
        import pyamg
        ml = pyamg.smoothed_aggregation_solver(A, max_coarse=400, keep=False)
        M = ml.aspreconditioner(cycle="V")
    except Exception:                                                # noqa: BLE001
        d = A.diagonal()
        d[d == 0] = 1.0
        M = LinearOperator(A.shape, matvec=lambda x: x / d)
        how = "Jacobi"
    bn = float(np.linalg.norm(b)) or 1.0
    st = {"it": 0}

    def cb(xk):
        st["it"] += 1
        if should_stop is not None and should_stop():
            raise InterruptedError
        if callback is not None and st["it"] % 5 == 0:
            callback(st["it"], float(np.linalg.norm(b - A @ xk)) / bn)
    try:
        x, info = cg(A, b, x0=x0, rtol=tol, atol=0.0, maxiter=maxiter, M=M, callback=cb)
    except TypeError:                                                # SciPy before 1.12
        x, info = cg(A, b, x0=x0, tol=tol, atol=0.0, maxiter=maxiter, M=M, callback=cb)
    res = float(np.linalg.norm(b - A @ x)) / bn
    return x, st["it"], res, info == 0, how


def conductivity(mesh, vals, direction, tol=1e-8, maxiter=3000, callback=None, should_stop=None, fields=False,
                 system=None, flux_h=None):
    """The effective conductivity column for a unit gradient along `direction` on the body-fitted mesh.

    A periodic axis carries the periodic cell problem (T = x_d + u, u periodic); an axis that does not wrap (a
    film's thickness) has plates at its two faces. system: (K, F, volume) of assemble(), reused over directions.
    Returns the keys of the finite-volume solver: column, k_eff, energy_frac (per material label), iterations,
    residual, converged, seconds, and with fields the potential ("u", absolute, on the voxels) and the flux "q"."""
    t0 = time.time()
    d = int(direction)
    sysm = system if system is not None else assemble(mesh, vals)
    K, F, vol = sysm[0], sysm[1], sysm[2]
    cache = sysm[3] if len(sysm) > 3 else {}
    points, per, L = mesh["points"], mesh["per"], mesh["L"]
    nv = len(points)
    G = np.zeros(3)
    if per[d]:
        G[d] = 1.0
        u, it, res, ok, how = _pcg(K, F[:, d].copy(), tol, maxiter, callback, should_stop, cache=cache)
        u -= u.mean()
    else:
        x = points[:, d]
        eps = 1e-9 * L[d]
        fixed = (x < eps) | (x > L[d] - eps)
        Tb = np.where(fixed, x, 0.0)
        free = np.flatnonzero(~fixed)
        if ("Kff", d) not in cache:
            cache[("Kff", d)] = K[free][:, free].tocsr()
        Kff = cache[("Kff", d)]
        rhs = -(K[free] @ Tb)
        uf, it, res, ok, how = _pcg(Kff, rhs, tol, maxiter, callback, should_stop, x0=x[free].copy(), cache=cache,
                                    key=("mg", d))
        u = Tb.copy()
        u[free] = uf
    kt = np.asarray(vals, float)[mesh["mat"]]
    nlab = int(len(vals))
    ncell = int(np.prod(mesh["cells"]))
    per_cell = fields and not mesh.get("graded")         # a graded mesh is put on the voxels by FK.raster below
    qcell = np.zeros((ncell if per_cell else 1, 3))
    cell = mesh["cell"]
    qs, E, V = FK.post(mesh["tets"], points, kt, mesh["mat"], u, per, L, G, cell, qcell, nlab)
    e_film = 0.0
    sp = mesh.get("springs")
    if sp is not None and len(sp):
        e_film = float(np.sum(float(np.asarray(vals, float)[0]) * mesh["spring_w"] * (u[sp[:, 0]] - u[sp[:, 1]]) ** 2))
        E[0] += e_film
    e_link = 0.0
    lk = cache.get("links") if isinstance(cache, dict) else None
    if lk is not None:
        # the current through the contacts: sum g (T_b - T_a) dx, T = G.x + u
        la, lb, lg, dx = lk
        dT = (u[lb] - u[la]) + dx @ G
        qs = qs + (lg * dT) @ dx
        e_link = float(np.sum(lg * dT * dT))
    col = qs / vol
    Etot = E.sum() + e_link
    out = {"column": col, "k_eff": float(col[d]), "energy_frac": (E / max(E.sum(), 1e-300)).tolist(),
           "energy_frac_interface": float(e_film / max(Etot, 1e-300)),
           "energy_frac_contacts": float(e_link / max(Etot, 1e-300)),
           "hill_mandel_gap": float(abs(Etot / vol - col[d]) / max(abs(col[d]), 1e-300)),
           "iterations": int(it), "residual": float(res), "converged": bool(ok), "target": float(tol),
           "seconds": time.time() - t0, "method": "tet-fe" + ("" if per[d] else "-plates"), "preconditioner": how,
           "vf_mesh": (V / max(V.sum(), 1e-300)).tolist(), "n_tets": int(len(mesh["tets"])), "n_dof": int(nv)}
    if fields:
        # the flux in every tetrahedron, as the mesh holds it (tetview draws it on the RVE's faces)
        val = np.empty((len(mesh["tets"]), 4))
        FK.tet_fields(mesh["tets"], points, kt, u, per, L, G, val)
        out["q_tets"] = (-val[:, :3] / (mesh["cells"][d] * (float(flux_h) if flux_h else mesh["h"] * 1e-6))).astype(np.float32)
        # the potential at every tetrahedron's centre on the scale of the voxel fields (0 .. 1 across the RVE)
        out["u_tets"] = (val[:, 3] / L[d]).astype(np.float32)
    if fields and mesh.get("graded"):
        cells = mesh["cells"]
        grid = np.zeros((ncell, 4))
        hit = np.zeros(ncell, np.int8)
        FK.raster(mesh["tets"], points, per, L, float(mesh["h"]), cells, val, grid, hit)
        fh = float(flux_h) if flux_h else mesh["h"] * 1e-6
        out["u"] = (grid[:, 3] / L[d]).reshape(tuple(cells))
        out["absolute_potential"] = True
        out["q"] = (-grid[:, :3] / (cells[d] * fh)).reshape(tuple(cells) + (3,))
    elif fields:
        n = mesh["n"]
        cells = mesh["cells"]
        nn = mesh["n_nodes"]
        # the deviation from the uniform gradient at the lattice nodes, averaged to the voxel centres
        w = ((u[:nn] - (0.0 if per[d] else points[:nn, d])) / L[d]).reshape(tuple(n))
        acc = np.zeros(tuple(cells))
        for o in range(8):
            a = w
            for ax in range(3):
                if (o >> ax) & 1:
                    a = np.roll(a, -1, axis=ax)
            acc += a[:cells[0], :cells[1], :cells[2]]
        shape = [1, 1, 1]
        shape[d] = int(cells[d])
        ramp = ((np.arange(cells[d]) + 0.5) / cells[d]).reshape(shape)
        out["u"] = ramp + acc / 8.0
        out["absolute_potential"] = True
        fh = float(flux_h) if flux_h else mesh["h"] * 1e-6
        out["q"] = (-qcell / mesh["h"] ** 3 / (cells[d] * fh)).reshape(tuple(cells) + (3,))
    return out


def write_fenics(mesh, path):
    """The mesh as an .npz for the FEniCSx check (solvers/fenicsx_tet.py): points, tetrahedra, materials."""
    np.savez_compressed(path, points=mesh["points"], tets=mesh["tets"], mat=mesh["mat"], L=mesh["L"],
                        springs=mesh["springs"], spring_w=mesh["spring_w"])
