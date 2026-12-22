"""Elasticity and thermal expansion on the body-fitted tetrahedral mesh (5.10.0).

The mesh of tetfem.build_mesh / tetmesh.build_mesh with linear (P1) displacement elements:

* the periodic cell problem: u = E.x + w, w periodic, for the six unit strains E (Voigt order xx yy zz yz xz xy,
  engineering shear) and for the thermal eigenstrain alpha dT of every material; C* from the energy,
  alpha* = -C*^-1 sigma_th;
* a film of matrix between two particles thinner than the mesh is an interface element, as in the conduction: a
  layer of matrix of the film's width held between two stiff faces, so its stiffness per area is
  (lambda + 2 mu) / width across it and mu / width along it (the thin-layer limit; the width is the film's,
  halved on each side of its middle vertex). Overlapping particles share their vertex (bonded);
* conjugate gradients preconditioned with smoothed-aggregation multigrid (PyAMG's hierarchy on the rigid-body
  modes, cycled on all cores by mgsolve.py), the seven loads in one block.

A mesh made without periodic wrap is held at its faces (u = E.x there, w = 0): the problem FEniCSx solves on the
same mesh in solvers/fenicsx_tet.py, to the solvers' tolerance.

Contacts between particles (5.13.0, contacts.elastic_links): the spots of the structure's contact network as springs
- Hertz 2 E* a along the normal, Mindlin 8 G* a across it, and the drawn gap closed through the matrix film around
the spot - between the vertices of the two particles near the contact; the macroscopic strain stretches them over
their length (loads and c0), and at dT = 1 they lengthen with the particles' mean expansion.

Reductions: interfaces are bonded (no debonding, no sliding - a cured compound at small strain); linear
tetrahedra are stiffer than quadratic ones in bending and lock for a nearly incompressible material: on the lattice
mesh a matrix of nu 0.49 (silicone) converges from above as nu 0.35 does - one sphere of 10 vol%, C44 1.296 / 1.259
MPa at 16^3 / 48^3 against 1.262 for the voxel elements at 96^3 (5.13.0) - beyond 0.49 use the voxel solver with
B-bar elements.

The film's thermal strain (5.17.3): a half-film of width w / 2, held at its faces by particles much stiffer than it,
opens by (w / 2) beta_m dT / (lambda + 2 mu) along its normal at zero traction (beta_m = (3 lambda + 2 mu) alpha_m of
the matrix; the opening alpha_m (1 + nu) / (1 - nu) dT per width of a layer constrained in its plane), so its spring
carries the eigen-load A beta_m dT that pushes its two vertices apart (A the half-film's area, spring_a / 2). The
film's volume is not in the mesh, its Poisson coupling to the faces' in-plane strain (a term of the same order,
lambda / (lambda + 2 mu) of the in-plane strain per width) is left out, as in its stiffness. Two cuboid slabs with
films of 50 nm between them (selftest): alpha_zz = alpha_p + 2 w alpha_m (1 + nu) / (1 - nu) / L to 3e-6.
"""
from __future__ import annotations

import math
import time

import numpy as np
from numba import njit
from scipy import sparse

from . import femkern as FK

NAMES = ["xx", "yy", "zz", "yz", "xz", "xy"]


@njit(cache=True)
def _find(indptr, indices, r, c):
    lo, hi = indptr[r], indptr[r + 1] - 1
    while lo <= hi:
        m = (lo + hi) >> 1
        if indices[m] == c:
            return m
        if indices[m] < c:
            lo = m + 1
        else:
            hi = m - 1
    return -1


@njit(cache=True)
def _springs(sp, sw, sn, Mn, Mt, indptr, indices, data):
    for q in range(sp.shape[0]):
        a, b = sp[q, 0], sp[q, 1]
        nx, ny, nz = sn[q, 0], sn[q, 1], sn[q, 2]
        nr = math.sqrt(nx * nx + ny * ny + nz * nz)
        if nr <= 0.0 or sw[q] <= 0.0:
            continue
        n = (nx / nr, ny / nr, nz / nr)
        paa, pbb = _find(indptr, indices, a, a), _find(indptr, indices, b, b)
        pab, pba = _find(indptr, indices, a, b), _find(indptr, indices, b, a)
        for i in range(3):
            for j in range(3):
                kij = sw[q] * ((Mn - Mt) * n[i] * n[j] + (Mt if i == j else 0.0))
                data[paa, i, j] += kij
                data[pbb, i, j] += kij
                data[pab, i, j] -= kij
                data[pba, i, j] -= kij


@njit(cache=True)
def _film_eigen(sp, sa, sn, beta, F):
    """The films' thermal strain as a load on the dT column of F (nv, 3, 7): each spring is half a film, the even
    ones from the particle on the edge's first side to the film's vertex, the odd ones from the particle on its second
    side; the normal points from the first side to the second (tetfem._tri_film), so a film that expands pushes the
    film's vertex along +n from the first particle and along -n from the second, with the force A beta_m."""
    for q in range(sp.shape[0]):
        nx, ny, nz = sn[q, 0], sn[q, 1], sn[q, 2]
        nr = math.sqrt(nx * nx + ny * ny + nz * nz)
        if nr <= 0.0 or sa[q] <= 0.0:
            continue
        f = 0.5 * sa[q] * beta * (1.0 if q % 2 == 0 else -1.0) / nr
        a, b = sp[q, 0], sp[q, 1]
        F[b, 0, 6] += f * nx
        F[b, 1, 6] += f * ny
        F[b, 2, 6] += f * nz
        F[a, 0, 6] -= f * nx
        F[a, 1, 6] -= f * ny
        F[a, 2, 6] -= f * nz


@njit(cache=True)
def _links(va, vb, kn, kt, nv, dx, al, indptr, indices, data, F, c0, s0):
    """The contact elements between particles (contacts.elastic_links): a spring of normal stiffness kn along n and kt
    across it between two vertices dx apart. The macroscopic strain stretches it over dx (u = E.x + w), so that it adds
    to the loads and to c0; at dT = 1 it is free to lengthen by al dx (the particles' expansion)."""
    v = np.empty((7, 3))
    K = np.empty((3, 3))
    f = np.empty(3)
    for q in range(va.shape[0]):
        a, b = va[q], vb[q]
        for i in range(3):
            for j in range(3):
                K[i, j] = (kn[q] - kt[q]) * nv[q, i] * nv[q, j] + (kt[q] if i == j else 0.0)
        paa, pbb = _find(indptr, indices, a, a), _find(indptr, indices, b, b)
        pab, pba = _find(indptr, indices, a, b), _find(indptr, indices, b, a)
        for i in range(3):
            for j in range(3):
                data[paa, i, j] += K[i, j]
                data[pbb, i, j] += K[i, j]
                data[pab, i, j] -= K[i, j]
                data[pba, i, j] -= K[i, j]
        # E.dx of the six unit strains (engineering shear: half on each side) and the free lengthening al dx
        for k in range(7):
            for i in range(3):
                v[k, i] = 0.0
        for k in range(3):
            v[k, k] = dx[q, k]
        v[3, 1], v[3, 2] = 0.5 * dx[q, 2], 0.5 * dx[q, 1]
        v[4, 0], v[4, 2] = 0.5 * dx[q, 2], 0.5 * dx[q, 0]
        v[5, 0], v[5, 1] = 0.5 * dx[q, 1], 0.5 * dx[q, 0]
        for i in range(3):
            v[6, i] = al[q] * dx[q, i]
        for k in range(7):
            for i in range(3):
                f[i] = K[i, 0] * v[k, 0] + K[i, 1] * v[k, 1] + K[i, 2] * v[k, 2]
            sg = -1.0 if k == 6 else 1.0
            for i in range(3):
                F[a, i, k] += sg * f[i]
                F[b, i, k] -= sg * f[i]
            for m in range(6):
                e = v[m, 0] * f[0] + v[m, 1] * f[1] + v[m, 2] * f[2]
                if k < 6:
                    c0[m, k] += e
                else:
                    s0[m] -= e


def lame(E, nu):
    E, nu = np.asarray(E, float), np.asarray(nu, float)
    return E * nu / ((1 + nu) * (1 - 2 * nu)), E / (2 * (1 + nu))


def assemble(mesh, E, nu, alpha, void_ratio=1e-4, links=None):
    """{"K" (BSR, 3 x 3 blocks), "F" (loads: six strains and dT), "c0", "s0", "vol", moduli used}. links: the contacts
    between particles (contacts.elastic_links: vertex a, vertex b, kn, kt, normal) and per contact element the
    material labels of its two particles (la, lb), whose mean expansion lengthens it."""
    E = np.array(E, float)
    nu = np.array(nu, float)
    solid = E > 0
    void = np.nonzero(~solid)[0].tolist()
    if not solid.all():
        E[~solid] = void_ratio * E[solid].min()
        nu[~solid] = 0.0
    lam, mu = lame(E, nu)
    al = np.zeros(len(E)) if alpha is None else np.array(alpha, float)
    al[~solid] = 0.0
    bt = (3 * lam + 2 * mu) * al
    nv = len(mesh["points"])
    sp = mesh.get("springs")
    pairs = [(sp[:, 0], sp[:, 1])] if sp is not None and len(sp) else []
    if links is not None and len(links[0]):
        pairs.append((links[0], links[1]))
    g = FK.graph(mesh["tets"], nv, pairs)
    indptr, indices = g["indptr"], g["indices"]
    data = np.empty((len(indices), 3, 3))
    F = np.empty((nv, 3, 7))
    FK.elastic(mesh["tets"], mesh["points"], mesh["per"], mesh["L"], lam, mu, bt, mesh["mat"], g["ptr"], g["inc"], g["edge"],
               indptr, indices, data, F)
    del g
    # the volume sums of the unit strains and of the thermal strain
    V = FK.volumes(mesh, len(E))
    vol = float(V.sum())
    c0 = np.zeros((6, 6))
    c0[:3, :3] = float(V @ lam)
    c0[[0, 1, 2], [0, 1, 2]] += 2.0 * float(V @ mu)
    c0[[3, 4, 5], [3, 4, 5]] = float(V @ mu)
    s0 = np.zeros(6)
    s0[:3] = -float(V @ bt)
    if sp is not None and len(sp):
        sn = mesh.get("spring_n")
        if sn is None:
            raise ValueError("this mesh carries no film normals")
        _springs(sp, mesh["spring_w"], sn, float(lam[0] + 2 * mu[0]), float(mu[0]), indptr, indices, data)
        # the film's own thermal strain (5.17.3; up to 5.17.2 the films had none): a load A beta_m per half-film
        sa_ = mesh.get("spring_a")
        if sa_ is not None and len(sa_) == len(sp) and bt[0] != 0.0:
            _film_eigen(np.asarray(sp, np.int64), np.asarray(sa_, float), np.ascontiguousarray(sn, float),
                        float(bt[0]), F)
    if links is not None and len(links[0]):
        va, vb, kn, kt, nvec, la, lb = links
        pts = np.asarray(mesh["points"], float)
        dx = pts[vb] - pts[va]
        Lp = np.asarray(mesh["L"], float)
        for ax in range(3):
            if mesh["per"][ax]:
                dx[:, ax] -= Lp[ax] * np.round(dx[:, ax] / Lp[ax])
        al_l = 0.5 * (al[np.asarray(la, np.int64)] + al[np.asarray(lb, np.int64)])
        _links(np.asarray(va, np.int64), np.asarray(vb, np.int64), np.asarray(kn, float), np.asarray(kt, float),
               np.ascontiguousarray(nvec, float), np.ascontiguousarray(dx), al_l, indptr, indices, data, F, c0, s0)
    K = sparse.bsr_matrix((data, indices, indptr), shape=(3 * nv, 3 * nv), blocksize=(3, 3))
    return {"K": K, "F": F.reshape(3 * nv, 7), "c0": c0, "s0": s0, "vol": vol, "lam": lam, "mu": mu, "bt": bt,
            "E_used": E, "nu_used": nu, "void_phases": void}


def _rigid(points, L):
    nv = len(points)
    x = points - 0.5 * np.asarray(L)
    B = np.zeros((3 * nv, 6))
    for i in range(3):
        B[i::3, i] = 1.0
    B[1::3, 3], B[2::3, 3] = -x[:, 2], x[:, 1]
    B[0::3, 4], B[2::3, 4] = x[:, 2], -x[:, 0]
    B[0::3, 5], B[1::3, 5] = -x[:, 1], x[:, 0]
    return B


class Solver:
    """K with its multigrid, for a block of right-hand sides: the smoothed-aggregation hierarchy on the rigid-body modes
    (PyAMG's algorithm, built on every core: amgsetup.py), cycled on all cores (mgsolve.py)."""

    def __init__(self, K, points, L, free=None):
        from . import amgsetup as AS
        from . import mgsolve as MG
        self.MG = MG
        self.free = free
        Kb = K if free is None else K.tocsr()[free][:, free].tobsr(blocksize=(3, 3))
        B = _rigid(points, L)
        if free is not None:
            B = B[free]
        # Jacobi-smoothed prolongation (5.13.0): the energy-minimising one of 5.10-5.12 needed 59 iterations instead
        # of 80 but 2.1 GB at its set-up instead of 1.2 (55 vol% alumina, 48^3, 628,401 unknowns) - the memory that
        # decides whether the FEM fits a PC, the iterations only its time
        ml = AS.hierarchy(Kb, B, max_coarse=600)
        self.complexity = float(ml.operator_complexity())
        self.M = MG.Multigrid(ml, degree=3)
        del ml, Kb
        self.how = "AMG, all cores"

    def solve(self, Bm, tol, maxiter, callback=None, should_stop=None):
        """Bm (n, k). Returns (X, per-column statistics)."""
        from . import gpu_krylov as GK
        bb = Bm if self.free is None else Bm[self.free]
        got = GK.pcg(self.M, bb, tol, maxiter, callback, should_stop) if GK.wanted(bb.size) else None
        self.how = f"AMG, {GK.where()}" if got is not None else "AMG, all cores" + (f" (not on the GPU: {GK.why()})"
                                                                                    if GK.why() else "")
        X, its, res, ok, sec = got or self.MG.pcg(None, bb, self.M, tol=tol, maxiter=maxiter, callback=callback,
                                                  should_stop=should_stop)
        if self.free is not None:
            U = np.zeros(Bm.shape)
            U[self.free] = X
            X = U
        st = [{"iterations": int(its[c]), "residual": float(res[c]), "converged": bool(ok[c]), "target": float(tol),
               "seconds": sec / max(Bm.shape[1], 1), "preconditioner": self.how} for c in range(Bm.shape[1])]
        return X, st


def _solver(mesh, K, points, L, free, sysm, links, keep):
    """The Solver of K, from the mesh when an earlier solve with the same moduli and contacts left it there (keep, 5.18.0:
    the moisture swelling after the elasticity; the set-up was made again for it)."""
    key = (tuple(sysm["E_used"].tolist()), tuple(sysm["nu_used"].tolist()),
           None if links is None or not len(links[0]) else (len(links[0]), float(np.sum(links[2])), float(np.sum(links[3]))))
    kept = mesh.pop("_solver", None)
    sol = kept[1] if kept is not None and kept[0] == key else None
    if sol is None:
        del kept
        sol = Solver(K, points, L, free)
    if keep:
        mesh["_solver"] = (key, sol)
    return sol


def strain_state(mesh, E, nu, Ev, tol=1e-6, maxiter=3000, void_ratio=1e-4, progress=None, should_stop=None,
                 links=None, loads=None):
    """The periodic cell at a macroscopic strain Ev (Voigt, engineering shear; no thermal strain): the mechanical
    test on the mesh (5.13.0). loads: {"u": the fluctuations (3 nv, 6) of the six unit strains, "E", "nu", "stats"} from
    homogenize(keep_u=True) with the same moduli - the state is then their sum, as the problem is linear, and nothing
    is solved again (5.18.0). Returns {"stress" per tetrahedron (n, 6) in GPa, "u_mean" (n, 3) the mean
    fluctuation of its vertices in um, "centroid" (n, 3) um, "sbar" (6) GPa, "iterations", "residual",
    "E_used", "nu_used", "seconds"}."""
    t0 = time.time()
    Ev = np.asarray(Ev, float)
    sysm = assemble(mesh, E, nu, None, void_ratio, links=links)
    K, F, vol = sysm["K"], sysm["F"], sysm["vol"]
    points, per, L = mesh["points"], mesh["per"], mesh["L"]
    nv = len(points)
    free = None
    if not per.all():
        if per.any():
            raise ValueError("elasticity on the tetrahedral mesh needs a mesh periodic in all directions, or in none")
        eps = 1e-9 * L
        inner = np.all((points > eps) & (points < L - eps), axis=1)
        free = np.flatnonzero(np.repeat(inner, 3))
    if (loads is not None and np.array_equal(loads["E"], sysm["E_used"]) and np.array_equal(loads["nu"], sysm["nu_used"])
            and len(loads["u"]) == 3 * nv):
        u = loads["u"] @ Ev
        used = [st for k, st in loads["stats"].items() if k in NAMES]
        sts = [{"iterations": max(st["iterations"] for st in used), "residual": max(st["residual"] for st in used),
                "converged": all(st["converged"] for st in used)}]
    else:
        sol = _solver(mesh, K, points, L, free, sysm, links, False)
        b = np.ascontiguousarray(F[:, :6] @ Ev).reshape(-1, 1)
        X, sts = sol.solve(b, tol, maxiter, progress, should_stop)
        u = X[:, 0]
    del K
    sysm.pop("K")
    if free is None:
        u = u - np.tile(u.reshape(nv, 3).mean(axis=0), nv)
    sbar = (sysm["c0"] @ Ev - F[:, :6].T @ u) / vol
    sig = np.empty((len(mesh["tets"]), 6))
    FK.stress(mesh["tets"], points, per, L, sysm["lam"], sysm["mu"], sysm["bt"], mesh["mat"], np.ascontiguousarray(u), Ev,
              0.0, sig)
    cen = np.empty((len(mesh["tets"]), 3))
    um = np.empty((len(mesh["tets"]), 3))
    FK.tet_means(mesh["tets"], points, per, L, np.ascontiguousarray(u), cen, um)
    return {"stress": sig, "u_mean": um, "centroid": cen, "sbar": sbar, "iterations": sts[0]["iterations"],
            "converged": sts[0]["converged"],
            "residual": sts[0]["residual"], "E_used": sysm["E_used"], "nu_used": sysm["nu_used"],
            "seconds": time.time() - t0}


def to_voxels(mesh, val):
    """Values per tetrahedron (n, k) on the voxels of the mesh's grid (each voxel: the tetrahedron its centre lies
    in), as (k,) + cells."""
    val = np.ascontiguousarray(np.asarray(val, float).reshape(len(mesh["tets"]), -1))
    cells = mesh["cells"]
    grid = np.zeros((int(np.prod(cells)), val.shape[1]))
    hit = np.zeros(int(np.prod(cells)), np.int8)
    FK.raster(mesh["tets"], mesh["points"], mesh["per"], mesh["L"], float(mesh["h"]), cells, val, grid, hit)
    return np.moveaxis(grid.reshape(tuple(int(c) for c in cells) + (val.shape[1],)), -1, 0)


def homogenize(mesh, E, nu, alpha, tol=1e-6, maxiter=3000, void_ratio=1e-4, progress=None, should_stop=None,
               keep_thermal_stress=False, stress_bc="th", loads=None, log=None, C_known=None, links=None,
               keep_u=False, keep_solver=False):
    """C* (6 x 6), alpha* (6) and, on request, the thermal stress for dT = 1 K on the voxels (stress_bc "th": the RVE
    held at its size; "free": free to expand by alpha* dT). The keys of fans.homogenize. keep_u: also "u_loads", what
    strain_state takes as loads; keep_solver: the multigrid stays with the mesh for a later solve (_solver)."""
    t0 = time.time()
    sysm = assemble(mesh, E, nu, alpha, void_ratio, links=links)
    K, F, vol = sysm["K"], sysm["F"], sysm["vol"]
    points, per, L = mesh["points"], mesh["per"], mesh["L"]
    nv = len(points)
    free = None
    if not per.all():
        if per.any():
            raise ValueError("elasticity on the tetrahedral mesh needs a mesh periodic in all directions, or in none")
        eps = 1e-9 * L
        inner = np.all((points > eps) & (points < L - eps), axis=1)
        free = np.flatnonzero(np.repeat(inner, 3))
    sol = _solver(mesh, K, points, L, free, sysm, links, keep_solver)
    del K
    sysm.pop("K")
    t_setup = time.time() - t0
    if log:
        log(f"    tetrahedral elasticity: {3 * nv:,} unknowns, multigrid set up in {t_setup:.1f} s "
            f"(operator complexity {sol.complexity:.2f}); the loads are solved together on all cores")
    loads = list(loads or NAMES + ["th"])
    cols = [k for k, nm in enumerate(NAMES) if nm in loads] + ([6] if "th" in loads else [])
    X, sts = sol.solve(np.ascontiguousarray(F[:, cols]), tol, maxiter, progress, should_stop)
    if free is None:
        X = X - np.tile(X.reshape(nv, 3, len(cols)).mean(axis=0), (nv, 1))
    C = np.zeros((6, 6))
    U = {}
    stats = {}
    for q, k in enumerate(cols):
        stats["th" if k == 6 else NAMES[k]] = sts[q]
        if k < 6:
            U[k] = X[:, q]
    for k in U:
        for i in range(6):
            C[i, k] = (sysm["c0"][i, k] - float(F[:, i] @ U[k])) / vol
    out = {"C": 0.5 * (C + C.T), "C_raw": C, "stats": stats, "E_used": sysm["E_used"].tolist(),
           "nu_used": sysm["nu_used"].tolist(), "void_phases": sysm["void_phases"], "method": "tet-fe",
           "n_dof": int(3 * nv), "n_tets": int(len(mesh["tets"])), "setup_seconds": t_setup,
           "preconditioner": sol.how}
    if keep_u and len(U) == 6:
        out["u_loads"] = {"u": np.ascontiguousarray(X[:, :6]), "E": sysm["E_used"], "nu": sysm["nu_used"], "stats": stats}
    if "th" in loads:
        uth = X[:, len(cols) - 1]
        sth = np.array([(sysm["s0"][i] - float(F[:, i] @ uth)) / vol for i in range(6)])
        out["sigma_th"] = sth
        # an eigenstrain alone (loads ["th"]) with the stiffness of an elastic solve before (C_known): the
        # moisture swelling on the mesh of the elasticity
        out["alpha"] = -np.linalg.solve(out["C"] if C_known is None or len(U) == 6 else np.asarray(C_known, float), sth)
        if keep_thermal_stress:
            Ev = np.zeros(6)
            u = uth
            if stress_bc == "free" and len(U) == 6:
                Ev = out["alpha"].copy()
                u = uth + sum(Ev[k] * U[k] for k in range(6))
            sig = np.empty((len(mesh["tets"]), 6))
            FK.stress(mesh["tets"], points, per, L, sysm["lam"], sysm["mu"], sysm["bt"], mesh["mat"],
                      np.ascontiguousarray(u), Ev, 1.0, sig)
            cells = mesh["cells"]
            grid = np.zeros((int(np.prod(cells)), 6))
            hit = np.zeros(int(np.prod(cells)), np.int8)
            FK.raster(mesh["tets"], points, per, L, float(mesh["h"]), cells, sig, grid, hit)
            out["thermal_stress"] = np.moveaxis(grid.reshape(tuple(cells) + (6,)), -1, 0)
            out["stress_tets"] = sig
            out["u_thermal"] = np.ascontiguousarray(u)
    out["asymmetry"] = float(np.abs(C - C.T).max() / max(np.abs(C).max(), 1e-300))
    out["seconds"] = time.time() - t0
    return out
