"""Resin films between touching particles in the voxel elasticity (FANS, 5.17.3).

On the voxels two particles that touch share voxel faces, edges or corners, and a trilinear element of one that shares
a node with an element of the other passes force through that node as through solid filler: up to 5.17.2 a dense
packing of touching particles was a sintered body in FANS. Alumina spheres 60 vol% in epoxy (touching, t0 5 nm) gave
E = 88 / 65 / 55 GPa at 10 / 20 / 30 voxels a diameter, irregular polyhedra 55 vol% 96 / 64 / 50, against the FEM's
26.7-27.0 and 20.2-20.5 on the same particles (tetelast.py: the films as interface elements). The FEM separates every
such pair by a resin film - max(t0, gap) at each place, the pair moved apart by its overlap (tetfem._tri_film) - and the
conduction on the voxels does the same on the faces two particles share (films.py). This module gives the elasticity
the same films.

The film goes into the elements that join two particles (films.elastic_films), the band rule:

* every element of a particle that shares a node (face, edge or corner: its 26 neighbours) with an element of another
  particle. For a plane interface of unit normal n the band reaches h ||n||_1 into each particle (the reach of the 26
  neighbours along n), and every node path from one particle to the other crosses one band element of each side. Each
  band element becomes a laminate of its own material and the resin, layers normal to n (Backus, exact for bonded
  layers in series; the thermal stresses included), resin fraction (g / 2) / (h ||n||_1) - the film g split between
  the two sides. For n along an axis that is the faces' rule of the conduction exactly. An element in the band of
  several particles is laminated once per partner.

g and n are measured at the element's centre: g = max(t0, sd_a + sd_b + shift_ab), sd the signed distances to the two
surfaces (films._sd_world) - the gap of a plane interface wherever the centre lies - and shift_ab the pair's overlap
(films.film_mask's: on the line of the centres, at least the face centres'); n the gradient of sd_a - sd_b.

The operator: K = K(labels) (fanscg, the isotropic materials of the labels) plus, per film element, the element matrix
of C_e - C_label at the 2 x 2 x 2 Gauss points; the loads and the mean stresses are corrected alike. Checked to rounding
(the self-test): resin voxels against the same voxels drawn as filler with a laminate of resin fraction 1, and resin
layers half a voxel thick on a fine grid against laminate elements on a grid twice as coarse; the warpage solve's
layers at their voxels' temperatures (glassy or rubbery) against the same voxels drawn as resin (thermomech.py).

What it gives (mean of the three directions; FEM on the same particles, its films with their own thermal strain,
tetelast.py 5.17.3), at 10 / 20 / 30 voxels a diameter:

    alumina spheres 60 vol% in epoxy     E 31.2 / 30.5 / 29.8 GPa   alpha 17.3 / 17.0 / 16.9 ppm/K
                                         FEM 26.7-27.0, 17.1          (5.17.2's voxels 88 / 65 / 55 GPa, 9.9 / 11.2 / 12.1)
    irregular polyhedra 55 vol%          E 21.4 / 25.0 / 24.3       alpha 22.3 / 20.0 / 19.8
                                         FEM 20.2-20.5, 20.5-20.7     (96 / 64 / 50, 9.6 / 11.2 / 12.6)
    AlN spheres 40 vol% (tim_aln)        E 10.9 / 9.7 / 9.2         alpha 28.9 / 29.5 / 29.9
                                         FEM 8.7, 30.8                (15.4 / 10.8 / 9.8, 22.0 / 27.3 / 28.8)
    the same AlN in silicone (3 MPa)     E 0.092 / 0.030 GPa at 10 / 20, alpha 161 / 169
                                         FEM 0.0196, 175              (- / 0.059, - / 145)

What stays: a film slanted to the grid is a staircase of elements, and a staircase of trilinear elements cannot shear
along a slanted plane as freely as the film does - filler plates turned against the grid read the stiffness across the
film within -5 to -16 % of the exact laminate but the shear along it +21 to +240 % above it (aligned plates: exact for
films thinner than a voxel). The voxels therefore stay 10-25 % stiffer than the FEM where stiff particles touch in a
glassy resin, and far stiffer in a soft one (silicone above); the FEM (elastic_method "tet") is the reference.

Tried and left out (the same packings at 20 voxels a diameter, E against the FEM's 27.0 / 20.3 GPa):
* the gap voxels (gap_voxels=True) - a resin voxel between two particles closer than h ||n||_1 also takes the film,
  resin fraction g / (h ||n||_1), so that the resin per area of a plane interface sums to g exactly (the band holds
  2 (h ||n||_1 - g) at g / (2 h ||n||_1)): 33.2 / 30.7 GPa (band alone 30.5 / 25.0) - the gap voxels stiffen what the
  band left free, and the staircase locks harder; kept as an option, off;
* composite voxels with the exact volume of each phase (the voxel cut by the plane interface): turned plates +22 to
  +64 % across, +115 to +283 % along - stiffer than the band;
* wider bands (the film spread over 2 to 4 elements a side): plates closer to the laminate (k = 4: +2 to +6 % across,
  +5 to +28 % along), packings stiffer (31.6 / 28.2 at 2, 33.0 / 31.2 at 4), where neighbouring bands overlap.

Not added on the voxels: the contact spot of the network of conductive fillers (the FEM's Hertz-Mindlin spring 2 E* a
at the spot, contacts.elastic_links) - those pairs keep their films here as on the FEM, without the spot, whose
stiffness is a few per cent of the film's around it for metal and carbon fillers. Pairs joined where they overlap
(overlap permitted, bonded necks) stay one solid, as on the FEM.

The laminate: G. E. Backus, J. Geophys. Res. 67 (1962) 4427-4440, doi:10.1029/JZ067i011p04427. Composite voxels of
laminates at interfaces: M. Kabel, D. Merkert and M. Schneider, Comput. Methods Appl. Mech. Eng. 294 (2015) 168-188,
doi:10.1016/j.cma.2015.06.003; L. Gelebart and F. Ouaki, J. Comput. Phys. 294 (2015) 90-95,
doi:10.1016/j.jcp.2015.03.048.
"""
from __future__ import annotations

import math

import numpy as np
from numba import njit, prange

MV = np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
# Voigt xx yy zz yz xz xy: the stresses continuous across a layer of normal axis ax (N) and the strains (T)
NSET = {0: ([0, 4, 5], [1, 2, 3]), 1: ([1, 3, 5], [0, 2, 4]), 2: ([2, 3, 4], [0, 1, 5])}
CHUNK = 200_000                  # laminates formed this many at a time (their 6 x 6 temporaries)
BYTES_PER_ELEMENT = 8 + 144 + 24 + 4  # index, C_e and b_e (float32), the label


# ---------------------------------------------------------------- laminates
def laminate(Cs, bs, phis, ax):
    """Backus: layers Cs (L, n, 6, 6), thermal stresses per kelvin bs (L, n, 6), fractions phis (L, n), layer normal
    along axis ax -> (C (n, 6, 6), b (n, 6)) with sigma = C eps - b dT (engineering shear)."""
    N, T = NSET[ax]
    CNN = Cs[:, :, N][:, :, :, N]
    CNT = Cs[:, :, N][:, :, :, T]
    CTN = Cs[:, :, T][:, :, :, N]
    CTT = Cs[:, :, T][:, :, :, T]
    bN, bT = bs[:, :, N], bs[:, :, T]
    A = np.linalg.inv(CNN)
    ph = phis[:, :, None, None]
    Am = (ph * A).sum(0)
    AC = (ph * (A @ CNT)).sum(0)
    Ab = (phis[:, :, None] * np.einsum("lnij,lnj->lni", A, bN)).sum(0)
    Ai = np.linalg.inv(Am)
    n = Cs.shape[1]
    C = np.zeros((n, 6, 6))
    b = np.zeros((n, 6))
    iN, iT = np.ix_(N, N), np.ix_(N, T)
    C[:, iN[0], iN[1]] = Ai
    AiAC = Ai @ AC
    C[:, iT[0], iT[1]] = AiAC
    CTNA = CTN @ A
    jN, jT = np.ix_(T, N), np.ix_(T, T)
    C[:, jN[0], jN[1]] = (ph * (CTNA @ Ai[None])).sum(0)
    C[:, jT[0], jT[1]] = (ph * (CTNA @ (AiAC[None] - CNT) + CTT)).sum(0)
    AiAb = np.einsum("nij,nj->ni", Ai, Ab)
    b[:, N] = AiAb
    b[:, T] = (phis[:, :, None] * (bT - np.einsum("lnij,lnj->lni", CTNA, bN - AiAb[None]))).sum(0)
    return C, b


def bond(a):
    """Bond matrices (n, 6, 6) of rotations a (n, 3, 3): sigma' = M sigma; C' = M C M^T for engineering strain."""
    a = np.asarray(a)
    M = np.empty(a.shape[:-2] + (6, 6))
    p = [(0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)]
    for I, (i, j) in enumerate(p):
        for J, (k, l) in enumerate(p):
            if J < 3:
                M[..., I, J] = a[..., i, k] * a[..., j, l]
            else:
                M[..., I, J] = a[..., i, k] * a[..., j, l] + a[..., i, l] * a[..., j, k]
    return M


def frame(n):
    """Rotations (n, 3, 3) whose third row is the unit vector n (rows: the local axes in global coordinates)."""
    n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-300)
    ref = np.where(np.abs(n[:, :1]) < 0.9, np.array([[1.0, 0, 0]]), np.array([[0, 1.0, 0]]))
    t1 = np.cross(n, ref)
    t1 /= np.linalg.norm(t1, axis=1, keepdims=True)
    t2 = np.cross(n, t1)
    return np.stack([t1, t2, n], axis=1)


def laminate_n(Cs, bs, phis, nrm):
    """The laminate of layers Cs (L, n, 6, 6), bs (L, n, 6), fractions phis (L, n) with layer normals nrm (n, 3), in
    global axes."""
    a = frame(np.asarray(nrm, float))
    M = bond(a)                                                          # global -> local
    Mt = bond(np.transpose(a, (0, 2, 1)))                                # local -> global
    MT = np.transpose(M, (0, 2, 1))
    Cl = M[None] @ Cs @ MT[None]
    bl = np.einsum("nij,lnj->lni", M, bs)
    C, b = laminate(Cl, bl, phis, 2)
    return Mt @ C @ np.transpose(Mt, (0, 2, 1)), np.einsum("nij,nj->ni", Mt, b)


# ---------------------------------------------------------------- the film elements of a structure
def fractions(g, s, n, resin_voxel):
    """(f_a, f_resin, f_b) of the entries: the part of the element taken by its own particle's material (a; for a resin
    voxel the first particle's), the resin and the partner's (b). g in voxels; n the film's unit normal. A particle's
    element: the film smeared over the band (h ||n||_1 of each particle) at g / (2 h ||n||_1); a resin voxel (gap
    voxels, off by default): g / (h ||n||_1), the rest the two fillers in halves. s (the offset of the centre from the
    film's middle) is not used by this rule."""
    g, n = np.asarray(g, float), np.asarray(n, float)
    l1 = np.abs(n).sum(axis=1)
    if resin_voxel:
        fr = np.minimum(g / l1, 1.0)
        return 0.5 * (1.0 - fr), fr, 0.5 * (1.0 - fr)
    fr = np.minimum(0.5 * g / l1, 1.0)
    return 1.0 - fr, fr, np.zeros_like(fr)


class Films:
    """The films of a structure for the voxel elasticity (films.elastic_films): geometry only; ops(C, alpha, labels)
    gives the operator's correction for the materials of a solve. gap_voxels: the resin voxels between two particles
    closer than h ||n||_1 take the film too (off: tried and left out, see the module's text)."""

    def __init__(self, geom, res_label=0, gap_voxels=False):
        self.g = geom
        self.res = int(res_label)
        self.gap_voxels = bool(gap_voxels)
        self.stats = dict(geom.get("stats") or {})
        self._fr = {}

    def empty(self):
        return len(self.g["p_v"]) == 0 and (not self.gap_voxels or len(self.g["g_v"]) == 0)

    def parts(self, kind):
        """(entries kept, f_a, f_resin, f_b) of the particles' elements (kind "p") or the resin voxels ("g")."""
        if kind not in self._fr:
            g = self.g
            if kind == "g" and not self.gap_voxels:
                z = np.zeros(0)
                self._fr[kind] = (np.zeros(0, np.int64), z, z, z)
                return self._fr[kind]
            fa, fr, fb = fractions(g[kind + "_g"], g[kind + "_s"], g[kind + "_n"], kind == "g")
            keep = (fr > 1e-9) & ((fr < 1.0 - 1e-9) if kind == "g" else True)
            k = np.flatnonzero(keep)
            self._fr[kind] = (k, fa[k], fr[k], fb[k])
        return self._fr[kind]

    def counts(self):
        """(elements of the particles with a film, resin voxels with a film, their share of the film's resin)."""
        kp, _, frp, _ = self.parts("p")
        kg, _, frg, _ = self.parts("g")
        return (len(np.unique(np.asarray(self.g["p_v"])[kp])), len(kg), float(frp.sum()), float(frg.sum()))

    def materials(self, C, beta, at=None):
        """(element indices, C_e, b_e) for the label stiffnesses C (nl, 6, 6) and thermal stresses beta (nl, 6).
        at: in place of C and beta, the layers' materials where they lie - at(labels (m,), voxels (m,)) gives their
        stiffnesses (m, 6, 6) and eigenstresses (m, 6) there (the warpage solve: each layer at the temperature of its
        voxel, glassy or rubbery, with its own thermal strain)."""
        g = self.g

        def mat(lbl, vox):
            if at is None:
                return C[lbl], beta[lbl]
            return at(np.asarray(lbl, np.int64), np.asarray(vox, np.int64))

        def resin(vox):
            if at is None:
                return C[self.res], beta[self.res]
            return at(np.full(len(vox), self.res, np.int64), np.asarray(vox, np.int64))
        out_i, out_C, out_b = [], [], []
        # the particles' elements: their material, the resin and the partner's material, once per partner
        k, fa, fr, fb = self.parts("p")
        if len(k):
            pv = np.asarray(g["p_v"], np.int64)[k]
            order = np.argsort(pv, kind="stable")
            pv_s = pv[order]
            ue, first = np.unique(pv_s, return_index=True)
            rank = np.arange(len(pv_s)) - np.repeat(first, np.diff(np.r_[first, len(pv_s)]))
            el = np.searchsorted(ue, pv_s)
            la = np.asarray(g["p_la"], np.int64)[k][order]
            lb = np.asarray(g["p_lb"], np.int64)[k][order]
            fa, fr, fb = fa[order], fr[order], fb[order]
            nrm = np.asarray(g["p_n"], float)[k][order]
            Ce, be = mat(la[first], ue)
            Ce, be = np.array(Ce, float), np.array(be, float)
            for r in range(int(rank.max()) + 1):
                sel = np.flatnonzero(rank == r)
                for s0 in range(0, len(sel), CHUNK):
                    s = sel[s0:s0 + CHUNK]
                    e = el[s]
                    m = len(s)
                    Cr, br = resin(ue[e])
                    Cb, bb = mat(lb[s], ue[e])
                    Cs = np.stack([Ce[e], np.broadcast_to(Cr, (m, 6, 6)), Cb])
                    bs = np.stack([be[e], np.broadcast_to(br, (m, 6)), bb])
                    Ce[e], be[e] = laminate_n(Cs, bs, np.stack([fa[s], fr[s], fb[s]]), nrm[s])
            out_i.append(ue)
            out_C.append(Ce)
            out_b.append(be)
        # the resin voxels: the first particle's material, the resin and the second's
        k, fa, fr, fb = self.parts("g")
        if len(k):
            gv = np.asarray(g["g_v"], np.int64)[k]
            la, lb = np.asarray(g["g_la"], np.int64)[k], np.asarray(g["g_lb"], np.int64)[k]
            nrm = np.asarray(g["g_n"], float)[k]
            Ce = np.empty((len(gv), 6, 6))
            be = np.empty((len(gv), 6))
            for s0 in range(0, len(gv), CHUNK):
                s = slice(s0, s0 + CHUNK)
                m = len(gv[s])
                Ca, ba = mat(la[s], gv[s])
                Cr, br = resin(gv[s])
                Cb, bb = mat(lb[s], gv[s])
                Cs = np.stack([Ca, np.broadcast_to(Cr, (m, 6, 6)), Cb])
                bs = np.stack([ba, np.broadcast_to(br, (m, 6)), bb])
                Ce[s], be[s] = laminate_n(Cs, bs, np.stack([fa[s], fr[s], fb[s]]), nrm[s])
            out_i.append(gv)
            out_C.append(Ce)
            out_b.append(be)
        if not out_i:
            return np.zeros(0, np.int64), np.zeros((0, 6, 6)), np.zeros((0, 6))
        idx = np.concatenate(out_i)
        Ce = np.concatenate(out_C)
        be = np.concatenate(out_b)
        o = np.argsort(idx, kind="stable")
        return idx[o], Ce[o], be[o]

    def ops(self, C, alpha, labels):
        """The operator's correction (FilmOps) for the label stiffnesses C (nl, 6, 6) and expansions alpha (nl) of a
        solve on labels, or None without film elements."""
        if self.empty():
            return None
        C = np.asarray(C, float)
        beta = np.einsum("lij,j->li", C, MV) * np.asarray(alpha, float)[:, None]
        idx, Ce, be = self.materials(C, beta)
        if not len(idx):
            return None
        m = np.asarray(labels).reshape(-1)[idx].astype(np.int64)
        return FilmOps(labels.shape, idx, Ce, be, m, C, beta)


def gauss_derivs():
    """dN/dx, dN/dy, dN/dz of the 8 nodes at the 8 Gauss points (8, 3, 8) and at the centre (3, 8), unit voxel."""
    from .fans import GAUSS, b_matrix
    D = np.zeros((8, 3, 8))
    g = 0
    for z in GAUSS:
        for y in GAUSS:
            for x in GAUSS:
                B = b_matrix(x, y, z)
                for nd in range(8):
                    D[g, 0, nd], D[g, 1, nd], D[g, 2, nd] = B[0, 3 * nd], B[1, 3 * nd + 1], B[2, 3 * nd + 2]
                g += 1
    B = b_matrix(0.5, 0.5, 0.5)
    Dc = np.array([[B[0, 3 * nd] for nd in range(8)], [B[1, 3 * nd + 1] for nd in range(8)],
                   [B[2, 3 * nd + 2] for nd in range(8)]])
    return np.ascontiguousarray(D), np.ascontiguousarray(Dc)


@njit(cache=True)
def _nodes(v, n0, n1, n2, ia, ja, ka):
    i = v // (n1 * n2)
    j = (v // n2) % n1
    k = v % n2
    ip = i + 1 if i + 1 < n0 else 0
    jp = j + 1 if j + 1 < n1 else 0
    kp = k + 1 if k + 1 < n2 else 0
    for nd in range(8):
        ia[nd] = ip if nd & 1 else i
        ja[nd] = jp if (nd >> 1) & 1 else j
        ka[nd] = kp if (nd >> 2) & 1 else k


@njit(cache=True)
def _apply_slab(u, q0, q1, q2, idx, lo, hi, Ce, el, C, D, Dc, bb):
    """The film elements lo .. hi - 1 (one x-slab): their forces (C_e - C_label) added to q; returns sum u . f.
    bb: B-bar elements (fans.element's), the volumetric strain of every Gauss point taken at the centre."""
    n0, n1, n2 = q0.shape
    ia, ja, ka = np.empty(8, np.int64), np.empty(8, np.int64), np.empty(8, np.int64)
    ue = np.empty((3, 8))
    f = np.empty((3, 8))
    e = np.empty(6)
    s = np.empty(6)
    dC = np.empty((6, 6))
    acc = 0.0
    for t in range(lo, hi):
        _nodes(idx[t], n0, n1, n2, ia, ja, ka)
        m = el[t]
        for r in range(6):
            for c in range(6):
                dC[r, c] = np.float64(Ce[t, r, c]) - C[m, r, c]
        for nd in range(8):
            ue[0, nd] = u[0, ia[nd], ja[nd], ka[nd]]
            ue[1, nd] = u[1, ia[nd], ja[nd], ka[nd]]
            ue[2, nd] = u[2, ia[nd], ja[nd], ka[nd]]
            f[0, nd] = 0.0
            f[1, nd] = 0.0
            f[2, nd] = 0.0
        tc = 0.0
        if bb:
            for nd in range(8):
                tc += Dc[0, nd] * ue[0, nd] + Dc[1, nd] * ue[1, nd] + Dc[2, nd] * ue[2, nd]
        for g in range(8):
            for r in range(6):
                e[r] = 0.0
            for nd in range(8):
                dx, dy, dz = D[g, 0, nd], D[g, 1, nd], D[g, 2, nd]
                u0, u1, u2 = ue[0, nd], ue[1, nd], ue[2, nd]
                e[0] += dx * u0
                e[1] += dy * u1
                e[2] += dz * u2
                e[3] += dz * u1 + dy * u2
                e[4] += dz * u0 + dx * u2
                e[5] += dy * u0 + dx * u1
            if bb:
                dv = (tc - e[0] - e[1] - e[2]) / 3.0
                e[0] += dv
                e[1] += dv
                e[2] += dv
            for r in range(6):
                a = 0.0
                for c in range(6):
                    a += dC[r, c] * e[c]
                s[r] = 0.125 * a
            sv = (s[0] + s[1] + s[2]) / 3.0
            for nd in range(8):
                dx, dy, dz = D[g, 0, nd], D[g, 1, nd], D[g, 2, nd]
                f[0, nd] += dx * s[0] + dz * s[4] + dy * s[5]
                f[1, nd] += dy * s[1] + dz * s[3] + dx * s[5]
                f[2, nd] += dz * s[2] + dy * s[3] + dx * s[4]
                if bb:
                    f[0, nd] += sv * (Dc[0, nd] - dx)
                    f[1, nd] += sv * (Dc[1, nd] - dy)
                    f[2, nd] += sv * (Dc[2, nd] - dz)
        for nd in range(8):
            a, b, c = ia[nd], ja[nd], ka[nd]
            q0[a, b, c] += f[0, nd]
            q1[a, b, c] += f[1, nd]
            q2[a, b, c] += f[2, nd]
            acc += ue[0, nd] * f[0, nd] + ue[1, nd] * f[1, nd] + ue[2, nd] * f[2, nd]
    return acc


@njit(parallel=True, cache=True)
def _apply_class(u, q0, q1, q2, idx, start, slabs, Ce, el, C, D, Dc, bb, dots):
    """_apply_slab for the slabs of one colour class (they share no node), side by side."""
    for s in prange(slabs.size):
        i = slabs[s]
        dots[i] = _apply_slab(u, q0, q1, q2, idx, start[i], start[i + 1], Ce, el, C, D, Dc, bb)


@njit(cache=True)
def _load_slab(b, idx, lo, hi, sig, Dc):
    """The nodal forces - Bc^T sig_e of the film elements lo .. hi - 1 added to b (3, n0, n1, n2)."""
    n0, n1, n2 = b.shape[1], b.shape[2], b.shape[3]
    ia, ja, ka = np.empty(8, np.int64), np.empty(8, np.int64), np.empty(8, np.int64)
    for t in range(lo, hi):
        _nodes(idx[t], n0, n1, n2, ia, ja, ka)
        for nd in range(8):
            dx, dy, dz = Dc[0, nd], Dc[1, nd], Dc[2, nd]
            a, bb, c = ia[nd], ja[nd], ka[nd]
            b[0, a, bb, c] -= dx * sig[t, 0] + dz * sig[t, 4] + dy * sig[t, 5]
            b[1, a, bb, c] -= dy * sig[t, 1] + dz * sig[t, 3] + dx * sig[t, 5]
            b[2, a, bb, c] -= dz * sig[t, 2] + dy * sig[t, 3] + dx * sig[t, 4]


@njit(parallel=True, cache=True)
def _load_class(b, idx, start, slabs, sig, Dc):
    for s in prange(slabs.size):
        i = slabs[s]
        _load_slab(b, idx, start[i], start[i + 1], sig, Dc)


@njit(cache=True)
def _stress_slab(x, idx, lo, hi, Ce, be, el, C, beta, Ev, dT, eig, Dc, sig, out):
    """_stress_add for the film elements lo .. hi - 1 (one x-slab)."""
    n0, n1, n2 = x.shape[1], x.shape[2], x.shape[3]
    has = eig.shape[0] == idx.size
    ws = sig.shape[1] == n0
    ia, ja, ka = np.empty(8, np.int64), np.empty(8, np.int64), np.empty(8, np.int64)
    e = np.empty(6)
    for t in range(lo, hi):
        v = idx[t]
        _nodes(v, n0, n1, n2, ia, ja, ka)
        for r in range(6):
            e[r] = Ev[r]
        for nd in range(8):
            dx, dy, dz = Dc[0, nd], Dc[1, nd], Dc[2, nd]
            u0, u1, u2 = x[0, ia[nd], ja[nd], ka[nd]], x[1, ia[nd], ja[nd], ka[nd]], x[2, ia[nd], ja[nd], ka[nd]]
            e[0] += dx * u0
            e[1] += dy * u1
            e[2] += dz * u2
            e[3] += dz * u1 + dy * u2
            e[4] += dz * u0 + dx * u2
            e[5] += dy * u0 + dx * u1
        if has:
            e[0] -= eig[t]
            e[1] -= eig[t]
            e[2] -= eig[t]
        m = el[t]
        for r in range(6):
            a = 0.0
            for c in range(6):
                a += (np.float64(Ce[t, r, c]) - C[m, r, c]) * e[c]
            out[t, r] = a - (np.float64(be[t, r]) - beta[m, r]) * dT
        if ws:
            i = v // (n1 * n2)
            j = (v // n2) % n1
            k = v % n2
            for r in range(6):
                sig[r, i, j, k] += out[t, r]


@njit(parallel=True, cache=True)
def _stress_add(x, idx, start, Ce, be, el, C, beta, Ev, dT, eig, Dc, sig, out):
    """Per film element the stress it adds, (C_e - C_label) (Bc u + E - eig [1 1 1 0 0 0]) - (b_e - b_label) dT: into
    out (n, 6), and onto the stress field sig (6, n0, n1, n2) when it has cells. Each element writes its own voxel:
    the slabs run side by side."""
    for i in prange(start.size - 1):
        _stress_slab(x, idx, start[i], start[i + 1], Ce, be, el, C, beta, Ev, dT, eig, Dc, sig, out)


class FilmOps:
    """The voxel elements that carry a film: idx (flat voxel indices), their stiffness C_e (n, 6, 6) and thermal stress
    per kelvin b_e (n, 6) - stored in single precision - and their labels el, whose C and beta (the solve's) they
    replace: the operator adds C_e - C[el], formed in double precision."""

    def __init__(self, shape, idx, Ce, be, el, C, beta):
        from .fans import _classes
        self.shape = tuple(int(s) for s in shape)
        n0, n1, n2 = self.shape
        idx = np.asarray(idx, np.int64)
        o = np.argsort(idx, kind="stable")
        self.idx = np.ascontiguousarray(idx[o])
        self.Ce = np.ascontiguousarray(np.asarray(Ce)[o], np.float32)
        self.be = np.ascontiguousarray(np.asarray(be)[o], np.float32)
        self.el = np.ascontiguousarray(np.asarray(el)[o], np.int32)
        self.C = np.ascontiguousarray(C, np.float64)
        self.beta = np.ascontiguousarray(beta, np.float64)
        slab = self.idx // (n1 * n2)
        self.start = np.ascontiguousarray(np.searchsorted(slab, np.arange(n0 + 1)), np.int64)
        self.classes = [np.ascontiguousarray(c, np.int64) for c in _classes(n0) if len(c)]
        self.D, self.Dc = gauss_derivs()
        self.dots = np.zeros(n0)
        self.bbar = False                # B-bar elements: set by the solver (fans.FANS) to its own

    @property
    def n(self):
        return int(self.idx.size)

    @property
    def nbytes(self):
        return int(self.idx.nbytes + self.Ce.nbytes + self.be.nbytes + self.el.nbytes)

    def apply_add(self, u, q0, q1, q2):
        """q += K_film u (u (3, n0, n1, n2), q0..q2 its components); returns sum u . K_film u."""
        self.dots[:] = 0.0
        for cls in self.classes:
            _apply_class(u, q0, q1, q2, self.idx, self.start, cls, self.Ce, self.el, self.C, self.D, self.Dc,
                         bool(self.bbar), self.dots)
        return float(self.dots.sum())

    def element_stress(self, Ev, dT, eig=None):
        """(n, 6) the stresses the film elements add at a uniform strain Ev, dT and the eigenstrain eig per voxel."""
        dC = self.Ce.astype(np.float64) - self.C[self.el]
        s = dC @ np.asarray(Ev, float) - (self.be.astype(np.float64) - self.beta[self.el]) * float(dT)
        if eig is not None:
            s -= (dC @ MV) * np.asarray(eig, float).reshape(-1)[self.idx][:, None]
        return np.ascontiguousarray(s)

    def rhs_add(self, b, Ev, dT, eig=None):
        """The loads of the films' extra stresses at Ev, dT (and eig) added to b (3, n0, n1, n2): - Bc^T sigma_e.
        Returns the largest of those stresses (the round-off scale of the load)."""
        sig = self.element_stress(Ev, dT, eig)
        for cls in self.classes:
            _load_class(b, self.idx, self.start, cls, sig, self.Dc)
        return float(np.abs(sig).max()) if len(sig) else 0.0

    def stress_add(self, x, Ev, dT, eig=None, sig=None):
        """The sum over the film elements of the stresses they add for the fluctuation x (6,), added to the stress
        field sig (6, n0, n1, n2) when given."""
        out = np.empty((self.n, 6))
        e = (np.ascontiguousarray(np.asarray(eig, float).reshape(-1)[self.idx]) if eig is not None
             else np.empty(0))
        s = sig if sig is not None else np.empty((6, 0, 1, 1), np.float32)
        _stress_add(np.ascontiguousarray(x), self.idx, self.start, self.Ce, self.be, self.el, self.C, self.beta,
                    np.asarray(Ev, float), float(dT), e, self.Dc, s, out)
        return out.sum(axis=0)
