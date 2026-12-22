"""Thermo-elastic homogenisation on voxel finite elements, solved by
FFT-preconditioned conjugate gradients (FANS).

The discretisation is PuMA's: one trilinear hexahedron per voxel, full 2x2x2
Gauss integration, periodic boundary, the macroscopic strain applied as a
mean and the periodic displacement fluctuation solved for. Only the solver
differs. PuMA solves K u = f with MINRES preconditioned by the diagonal of K,
and the number of iterations of such a solve grows with the grid edge: on a
500-cubed RVE it ran for more than 30 hours without reaching 1e-5.

Here the preconditioner is the exact inverse of the same finite-element
operator for a homogeneous reference material, applied in Fourier space
(the operator of a homogeneous material on a periodic grid is diagonal there,
one 3 x 3 block per frequency). The iteration count then depends on the
stiffness contrast of the phases, not on the grid (Leuschner and Fritzen,
"Fourier-Accelerated Nodal Solvers (FANS) for homogenization problems",
Comput. Mech. 62 (2018) 359-392). The product K u and the iterations are in
fanscg.py (5.17.0: about 70 bytes per voxel instead of 300, and 6-8 times the
speed of the element matrices' product, to the same result).

Voigt order xx, yy, zz, yz, xz, xy with engineering shear strain, as in
elastic.py and the rest of the program.
"""
from __future__ import annotations

import math
import os
import time

import numba
import numpy as np
from numba import njit, prange

from . import fanscg as FC
from .elastic import lame

GAUSS = (0.5 - 0.5 / math.sqrt(3.0), 0.5 + 0.5 / math.sqrt(3.0))
# local node n = a + 2 b + 4 c sits at the voxel corner (a, b, c)
NODE_OFF = np.array([[n & 1, (n >> 1) & 1, (n >> 2) & 1] for n in range(8)], np.int64)


def iso_C(lam, mu):
    C = np.zeros((6, 6))
    C[:3, :3] = lam
    for i in range(3):
        C[i, i] = lam + 2.0 * mu
    for i in range(3, 6):
        C[i, i] = mu
    return C


def b_matrix(x, y, z):
    """Strain-displacement matrix (6 x 24) of the unit voxel at (x, y, z)."""
    B = np.zeros((6, 24))
    for n in range(8):
        a, b, c = NODE_OFF[n]
        fx = x if a else 1.0 - x
        fy = y if b else 1.0 - y
        fz = z if c else 1.0 - z
        dx = (1.0 if a else -1.0) * fy * fz
        dy = fx * (1.0 if b else -1.0) * fz
        dz = fx * fy * (1.0 if c else -1.0)
        j = 3 * n
        B[0, j] = dx
        B[1, j + 1] = dy
        B[2, j + 2] = dz
        B[3, j + 1] = dz
        B[3, j + 2] = dy
        B[4, j] = dz
        B[4, j + 2] = dx
        B[5, j] = dy
        B[5, j + 1] = dx
    return B


def element(C, bbar=False):
    """Element stiffness (24 x 24, unit voxel, 2x2x2 Gauss) and the
    voxel-averaged strain-displacement matrix (6 x 24).

    bbar: the volumetric strain taken at the voxel centre at every Gauss
    point (Hughes' B-bar), which keeps the trilinear element free of volumetric
    locking when the material is (nearly) incompressible - the creeping flow
    of a filled resin, solved by the same equations with velocity in place of
    displacement and viscosity in place of the shear modulus."""
    K = np.zeros((24, 24))
    Bc = b_matrix(0.5, 0.5, 0.5)
    m = np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
    vol_c = m @ Bc
    for gz in GAUSS:
        for gy in GAUSS:
            for gx in GAUSS:
                B = b_matrix(gx, gy, gz)
                if bbar:
                    B = B + np.outer(m, vol_c - m @ B) / 3.0
                K += 0.125 * B.T @ C @ B
    return K, Bc


def stencil(K):
    """The 27 3 x 3 blocks of a homogeneous material's global operator: the
    force at a node from the displacement of the node at offset d."""
    M = np.zeros((3, 3, 3, 3, 3))
    for n in range(8):
        for m in range(8):
            d = NODE_OFF[m] - NODE_OFF[n]
            M[d[0] + 1, d[1] + 1, d[2] + 1] += K[3 * n:3 * n + 3, 3 * m:3 * m + 3]
    return M


def _classes(n):
    """Element indices of one axis in colour classes whose elements share no
    node: even, odd, and for an odd count the last element on its own."""
    if n % 2 == 0:
        return [np.arange(0, n, 2), np.arange(1, n, 2)]
    return [np.arange(0, n - 1, 2), np.arange(1, n - 1, 2), np.array([n - 1])]


@njit(parallel=True, fastmath=True, cache=True)
def _force_pass(out, lab, fmat, ii, jj, kk):
    """Adds each voxel's 24 nodal forces fmat[material] to its nodes."""
    nx, ny, nz = lab.shape
    for t in prange(ii.size):
        i = ii[t]
        for j in jj:
            for k in kk:
                m = lab[i, j, k]
                for n in range(8):
                    a = i + (n & 1)
                    if a == nx:
                        a = 0
                    b = j + ((n >> 1) & 1)
                    if b == ny:
                        b = 0
                    c = k + ((n >> 2) & 1)
                    if c == nz:
                        c = 0
                    for d in range(3):
                        out[d, a, b, c] += fmat[m, 3 * n + d]


@njit(parallel=True, fastmath=True, cache=True)
def _force_pass_eig(out, lab, gmat, eig, ii, jj, kk):
    """Adds each voxel's nodal forces of an isotropic eigenstrain eig[voxel]:
    gmat[material] (24) times the voxel's eigenstrain."""
    nx, ny, nz = lab.shape
    for t in prange(ii.size):
        i = ii[t]
        for j in jj:
            for k in kk:
                m = lab[i, j, k]
                e = eig[i, j, k]
                if e == 0.0:
                    continue
                for n in range(8):
                    a = i + (n & 1)
                    if a == nx:
                        a = 0
                    b = j + ((n >> 1) & 1)
                    if b == ny:
                        b = 0
                    c = k + ((n >> 2) & 1)
                    if c == nz:
                        c = 0
                    for d in range(3):
                        out[d, a, b, c] += gmat[m, 3 * n + d] * e


@njit(parallel=True, fastmath=True, cache=True)
def _strain(u, lab, Bbar, eps):
    """Voxel-averaged strain of the displacement fluctuation (6 per voxel)."""
    nx, ny, nz = lab.shape
    for i in prange(nx):
        ue = np.empty(24)
        for j in range(ny):
            for k in range(nz):
                for n in range(8):
                    a = i + (n & 1)
                    if a == nx:
                        a = 0
                    b = j + ((n >> 1) & 1)
                    if b == ny:
                        b = 0
                    c = k + ((n >> 2) & 1)
                    if c == nz:
                        c = 0
                    ue[3 * n] = u[0, a, b, c]
                    ue[3 * n + 1] = u[1, a, b, c]
                    ue[3 * n + 2] = u[2, a, b, c]
                for r in range(6):
                    s = 0.0
                    for q in range(24):
                        s += Bbar[r, q] * ue[q]
                    eps[r, i, j, k] = s


# a grid of at least this many voxels goes to the GPU worker (amr_fv.fans_batch) when one runs there; a smaller one
# is solved here (the worker's start would cost more than the GPU saves)
FANS_WORKER_MIN = 40 ** 3


def _fans_worker(nvox, want, films=False):
    """amr_fv when this structure's FANS runs on the AMReX worker, else None. want: None (Auto: the GPU worker after
    its FANS check - and with films its film check, 5.18.0 - for a grid of FANS_WORKER_MIN voxels or more), True (the
    worker on any device: the self-test and the GPU check), False (here). MPSIM_FANS_GPU=off keeps it here;
    MPSIM_FANS_WORKER=1 sends it to any worker."""
    if want is False:
        return None
    try:
        from . import amr_fv as AF
    except Exception:                                                   # noqa: BLE001
        return None
    if want is True or os.environ.get("MPSIM_FANS_WORKER", "").strip() == "1":
        return AF if AF.available() else None
    if os.environ.get("MPSIM_FANS_GPU", "auto").strip().lower() == "off" or nvox < FANS_WORKER_MIN:
        return None
    try:
        if films:
            return AF if AF.fans_films_on_gpu()[0] else None
        return AF if AF.fans_on_gpu() else None
    except Exception:                                                   # noqa: BLE001
        return None


class FANS:
    """Periodic voxel-FE thermo-elasticity of a label map.

    E, nu, alpha: per label (alpha in 1/K). Phases with E <= 0 (pores) get
    void_ratio times the smallest positive modulus."""

    def __init__(self, labels, E, nu, alpha=None, void_ratio=1e-4, workers=-1, lam_mu=None, bbar=False, worker=None,
                 films=None):
        """lam_mu: (lambda, mu) per label in place of E and nu (the viscous
        problem: mu the shear viscosity, lambda a large bulk penalty); bbar:
        B-bar elements (see element). worker: None (Auto), True or False - the
        solves on the AMReX worker on the GPU (_fans_worker). films: the resin
        films between touching particles (elfilm.Films, 5.17.3) - the elements
        that carry one take a laminate of their own; on the GPU too since
        5.18.0 (the worker's film elements, checked once against these)."""
        if lam_mu is not None:
            lam, mu = (np.asarray(a, float).copy() for a in lam_mu)
            E = mu * (3 * lam + 2 * mu) / (lam + mu)
            nu = lam / (2 * (lam + mu))
            self.void_phases = []
        else:
            E = np.asarray(E, float).copy()
            nu = np.asarray(nu, float).copy()
            solid = E > 0
            if not solid.any():
                raise ValueError("No phase has a non-zero stiffness")
            self.void_phases = np.nonzero(~solid)[0].tolist()
            E[~solid] = void_ratio * E[solid].min()
            nu[~solid] = 0.2
            lam, mu = lame(E, nu)
        self.E_used, self.nu_used = E, nu
        self.alpha = np.zeros(len(E)) if alpha is None else np.asarray(alpha, float)
        labels = np.asarray(labels)
        self.lab = np.ascontiguousarray(labels, dtype=np.uint8 if len(E) <= 256 else np.int32)
        self.shape = self.lab.shape
        self.workers = workers
        self.bbar = bool(bbar)
        self.C = np.array([iso_C(l, m) for l, m in zip(lam, mu)])
        Ks, Bbar = [], None
        for Cm in self.C:
            K, Bbar = element(Cm, self.bbar)
            Ks.append(K)
        self.Kmat = np.ascontiguousarray(Ks)
        self.Bbar = Bbar
        self.modes = FC.lame_modes(lam, mu, self.bbar)                  # the materials of fanscg.py's operator
        # reference medium: geometric means of the shear and bulk moduli of
        # the phases present (the contrast to either end is then balanced)
        from .. import voxops as VX
        present = np.flatnonzero(VX.counts(self.lab, len(E)))
        # one material (or several alike): no load has a fluctuation, so solve() answers without iterating
        self.uniform = all(np.array_equal(self.C[m], self.C[present[0]]) and self.alpha[m] == self.alpha[present[0]]
                           for m in present[1:])
        K_b = lam + 2.0 * mu / 3.0
        mu0 = float(np.exp(np.mean(np.log(mu[present]))))
        kb0 = float(np.exp(np.mean(np.log(K_b[present]))))
        K0, _ = element(iso_C(kb0 - 2.0 * mu0 / 3.0, mu0), self.bbar)
        self.M = np.ascontiguousarray(stencil(K0)).astype(np.float64)
        # threads own x-slices; slices of one class share no node
        jj, kk = np.arange(self.shape[1]), np.arange(self.shape[2])
        self.passes = [(a, jj, kk) for a in _classes(self.shape[0])]
        # the elements that carry a resin film (elfilm.py): their correction of the operator, the loads and the stresses
        self.films = films.ops(self.C, self.alpha, self.lab) if films is not None else None
        if self.films is not None:
            self.films.bbar = self.bbar
            self.uniform = False
        self.worker = _fans_worker(self.lab.size, worker, self.films is not None)
        self.device = "cpu"
        self.worker_note = ""

    def where(self):
        """Where the solves run and with how much memory, for the log."""
        n = self.lab.size
        try:
            from . import amr_fv as AF
            fm = self.films
            if self.worker is not None:
                gb = (n * AF.FANS_BYTES_PER_VOXEL + (fm.n * AF.FILM_BYTES if fm is not None else 0)) / 1e9
                return (f"on the GPU ({AF.gpu_name()}): {n:,} voxels, about {gb:.1f} GB of its memory"
                        + (f", {fm.n:,} elements with a resin film ({100.0 * fm.n / n:.1f} %)" if fm is not None else ""))
            why = AF.fans_gpu_note() if n >= FANS_WORKER_MIN else ""
            if fm is not None and n >= FANS_WORKER_MIN and AF.fans_on_gpu():
                why = AF.fans_films_on_gpu()[1]
        except Exception:                                               # noqa: BLE001
            why = ""
        nt = self.workers if self.workers and self.workers > 0 else numba.get_num_threads()
        fm = self.films
        return (f"on the CPU, {nt} threads: {n:,} voxels, about {(n * FC.BYTES_PER_VOXEL + (fm.nbytes if fm else 0)) / 1e9:.1f} GB"
                + (f", {fm.n:,} elements with a resin film ({100.0 * fm.n / n:.1f} %)" if fm is not None else "")
                + (f" (not on the GPU: {why})" if why else ""))

    # ------------------------------------------------------------------
    def K(self, u):
        """K u of a nodal field (3, nx, ny, nz)."""
        u = np.ascontiguousarray(u)
        q = FC.apply(u, self.lab, self.modes)
        if self.films is not None:
            self.films.apply_add(u, q[0], q[1], q[2])
        return q

    def P(self, r):
        """The preconditioner K0^-1 r."""
        return np.stack(FC.Preconditioner(self.shape, self.M, self.workers)(r))

    def rhs(self, E_voigt, dT=0.0, eig=None, dtype=np.float64):
        """Nodal forces of a macroscopic strain E and a thermal eigenstrain
        alpha dT: f = - sum_e Bbar^T C_e (E - alpha_e dT [1 1 1 0 0 0]).
        eig: an isotropic eigenstrain per voxel (a temperature field's thermal
        strain), added to the material's alpha dT."""
        E_voigt = np.asarray(E_voigt, float)
        fmat = np.empty((len(self.C), 24))
        for m, Cm in enumerate(self.C):
            e = E_voigt.copy()
            e[:3] -= self.alpha[m] * dT
            fmat[m] = -(self.Bbar.T @ (Cm @ e))
        # the size of a node's force before the neighbours cancel it (the round-off floor of the solve)
        self.force_scale = float(np.abs(fmat).max()) if len(fmat) else 0.0
        b = np.zeros((3,) + self.shape, dtype)
        for ii, jj, kk in self.passes:
            _force_pass(b, self.lab, fmat, ii, jj, kk)
        if eig is not None:
            mvec = np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
            gmat = np.ascontiguousarray([self.Bbar.T @ (Cm @ mvec) for Cm in self.C])
            ef = np.ascontiguousarray(eig, dtype=np.float64)
            self.force_scale += float(np.abs(gmat).max()) * float(np.abs(ef).max()) if ef.size else 0.0
            for ii, jj, kk in self.passes:
                _force_pass_eig(b, self.lab, gmat, ef, ii, jj, kk)
        if self.films is not None:
            self.force_scale += self.films.rhs_add(b, E_voigt, dT, eig)
        return b

    def solve(self, E_voigt, dT=0.0, tol=1e-5, maxiter=5000, callback=None, should_stop=None,
              keep_stress=False, keep_strain=False, keep_disp=False, x0=None, eig=None):
        """Mean stress (Voigt) for a macroscopic strain and a temperature
        change; the per-voxel stress (6, nx, ny, nz) when keep_stress, the
        per-voxel total strain in self.last_strain when keep_strain, and the
        nodal displacement fluctuation (3, nx, ny, nz; node i,j,k at the lower
        corner of voxel i,j,k, unit voxel) in self.last_disp when keep_disp.
        x0: a first guess of that fluctuation (the solution of a nearby
        problem, such as the previous step of a deforming structure).
        eig: an isotropic eigenstrain per voxel (see rhs); the stresses are
        then C (eps - alpha dT - eig)."""
        if self.uniform and eig is None:
            # a uniform material: the fluctuation is zero and the stress C (E - alpha dT), on the CPU and the GPU worker
            # alike (up to 5.17.1 its round-off load ran the full maxiter)
            t0 = time.time()
            x = np.zeros((3,) + self.shape)
            sbar, stress, self.last_strain = FC.stress(x, self.lab, self.C, self.alpha * dT, np.asarray(E_voigt, float),
                                                       None, keep_stress, keep_strain, FC.real_type(tol))
            self.last_disp = x if keep_disp else None
            return sbar, {"iterations": 0, "residual": 0.0, "converged": True, "seconds": time.time() - t0}, stress
        if self.worker is not None:
            cb = (lambda l, it, res: callback(it, res)) if callback is not None else None
            r = self.solve_batch([(E_voigt, dT, x0)], tol, maxiter, cb, should_stop, keep_stress, keep_strain,
                                 keep_disp, eig)
            if r is not None:
                r = r[0]
                self.last_disp = r["disp"]
                self.last_strain = r["strain"]
                return r["sbar"], r["info"], r["stress"]
        t0 = time.time()
        T = FC.real_type(tol)
        b = self.rhs(E_voigt, dT, eig, T)
        pre = FC.Preconditioner(self.shape, self.M, self.workers)
        b = [b[0], b[1], b[2]]
        # forces that cancel to round-off (a uniform material: no fluctuation) are no load
        floor = 16.0 * float(np.finfo(T).eps) * self.force_scale * math.sqrt(3.0 * self.lab.size)
        x, it, res, bn = FC.solve(self.lab, self.modes, pre, b, tol, maxiter, callback, should_stop, x0,
                                  bn_floor=floor, extra=self.films)
        sbar, stress, self.last_strain = FC.stress(x, self.lab, self.C, self.alpha * dT, np.asarray(E_voigt, float),
                                                   eig, keep_stress, keep_strain, T)
        if self.films is not None:
            sbar = sbar + self.films.stress_add(x, E_voigt, dT, eig, stress) / self.lab.size
        self.last_disp = x if keep_disp else None
        info = {"iterations": it, "residual": float(res), "converged": bool(bn == 0 or res < tol),
                "seconds": time.time() - t0}
        return sbar, info, stress

    def solve_batch(self, loads, tol=1e-5, maxiter=5000, callback=None, should_stop=None, keep_stress=False,
                    keep_strain=False, keep_disp=False, eig=None):
        """The loads [(E_voigt, dT, x0 or None), ...] on the AMReX worker in one run: a list of {"sbar", "info",
        "stress", "strain", "disp"}, or None when there is no worker (or it failed: the solves then stay here, and
        worker_note says why). callback(l, it, res)."""
        if self.worker is None or (self.uniform and eig is None):         # uniform: solve() answers at once
            return None
        AF = self.worker
        try:
            res = AF.fans_batch(self, loads, tol, maxiter, callback, should_stop, keep_stress, keep_strain, keep_disp,
                                eig)
        except InterruptedError:
            raise
        except Exception as e:                                          # noqa: BLE001
            self.worker, self.worker_note = None, f"{type(e).__name__}: {e}"[:300]
            return None
        self.device = res[0]["device"] if res else "cpu"
        return [{"sbar": np.asarray(r["sbar"], float),
                 "info": {"iterations": int(r["iterations"]), "residual": float(r["residual"]),
                          "converged": bool(r["converged"]), "seconds": float(r["seconds"]), "device": r["device"]},
                 "stress": r["stress"], "strain": r["strain"], "disp": r["disp"]} for r in res]


def homogenize(labels, E, nu, alpha, tol=1e-5, maxiter=5000, void_ratio=1e-4, workers=-1,
               progress=None, should_stop=None, keep_thermal_stress=False, loads=None, stress_bc="th",
               C_known=None, bbar=False, log=None, films=None):
    """C* (6 x 6), alpha* (6) and, on request, the thermal stress field for
    dT = 1 K (stress_bc "th": the RVE held at its size, "free": free to
    expand by alpha* dT, one more solve). progress(load, it, res) is called
    on the way. loads: subset of ("xx","yy","zz","yz","xz","xy","th").
    C_known: the stiffness of the same RVE and moduli from an earlier solve,
    so an eigenstrain (another alpha) needs the "th" load only. films: the
    resin films between touching particles (elfilm.Films, 5.17.3)."""
    sol = FANS(labels, E, nu, alpha, void_ratio, workers, bbar=bbar, films=films)
    if log is not None:
        log(f"    FANS {sol.where()}")
    names = ["xx", "yy", "zz", "yz", "xz", "xy"]
    loads = list(loads or names + ["th"])
    if C_known is not None:
        loads = [x for x in loads if x not in names]
    C = np.array(C_known, float) if C_known is not None else np.zeros((6, 6))
    stats = {}
    if sol.worker is not None:
        keep = keep_thermal_stress and stress_bc != "free"
        todo = [nm for nm in names if nm in loads] + (["th"] if "th" in loads else [])
        batch = [(np.eye(6)[names.index(nm)] if nm != "th" else np.zeros(6), 0.0 if nm != "th" else 1.0, None)
                 for nm in todo]
        cb = (lambda l, it, res: progress(todo[l], it, res)) if progress else None
        rb = sol.solve_batch(batch, tol, maxiter, cb, should_stop, keep_stress=keep and "th" in todo)
        if rb is not None:
            for nm, r in zip(todo, rb):
                stats[nm] = r["info"]
                if nm != "th":
                    C[:, names.index(nm)] = r["sbar"]
            out = {"C": 0.5 * (C + C.T), "C_raw": C, "stats": stats, "E_used": sol.E_used.tolist(),
                   "nu_used": sol.nu_used.tolist(), "void_phases": sol.void_phases, "device": sol.device}
            if "th" in todo:
                rth = rb[todo.index("th")]
                out["sigma_th"] = rth["sbar"]
                out["alpha"] = -np.linalg.solve(out["C"], rth["sbar"])
                stress = rth["stress"] if keep else None
                if keep_thermal_stress and stress_bc == "free":
                    rf = sol.solve_batch([(out["alpha"], 1.0, None)], tol, maxiter,
                                         (lambda l, it, res: progress("free", it, res)) if progress else None,
                                         should_stop, keep_stress=True)
                    if rf is not None:
                        stats["free"] = rf[0]["info"]
                        stress = rf[0]["stress"]
                    else:
                        _, st, stress = sol.solve(out["alpha"], 1.0, tol, maxiter, None, should_stop, True)
                        stats["free"] = st
                out["thermal_stress"] = stress
            out["asymmetry"] = float(np.abs(C - C.T).max() / max(np.abs(C).max(), 1e-300))
            return out
    for k, nm in enumerate(names):
        if nm not in loads:
            continue
        Ev = np.zeros(6)
        Ev[k] = 1.0
        cb = (lambda it, res, nm=nm: progress(nm, it, res)) if progress else None
        if cb is not None and getattr(progress, "snapshot", None) is not None:
            cb.snapshot = lambda x, it, res, final=False, nm=nm: progress.snapshot(nm, x, it, res, final)
        sbar, st, _ = sol.solve(Ev, 0.0, tol, maxiter, cb, should_stop)
        C[:, k] = sbar
        stats[nm] = st
    out = {"C": 0.5 * (C + C.T), "C_raw": C, "stats": stats, "E_used": sol.E_used.tolist(),
           "nu_used": sol.nu_used.tolist(), "void_phases": sol.void_phases, "device": "cpu",
           "worker_note": sol.worker_note}
    if "th" in loads:
        cb = (lambda it, res: progress("th", it, res)) if progress else None
        if cb is not None and getattr(progress, "snapshot", None) is not None:
            cb.snapshot = lambda x, it, res, final=False: progress.snapshot("th", x, it, res, final)
        keep = keep_thermal_stress and stress_bc != "free"
        sth, st, stress = sol.solve(np.zeros(6), 1.0, tol, maxiter, cb, should_stop, keep)
        stats["th"] = st
        out["sigma_th"] = sth
        out["alpha"] = -np.linalg.solve(out["C"], sth)
        if keep_thermal_stress and stress_bc == "free":
            # the RVE expands freely: macroscopic strain alpha* dT, zero mean stress
            cb = (lambda it, res: progress("free", it, res)) if progress else None
            if cb is not None and getattr(progress, "snapshot", None) is not None:
                cb.snapshot = lambda x, it, res, final=False: progress.snapshot("free", x, it, res, final)
            _, st, stress = sol.solve(out["alpha"], 1.0, tol, maxiter, cb, should_stop, True)
            stats["free"] = st
        out["thermal_stress"] = stress
    out["asymmetry"] = float(np.abs(C - C.T).max() / max(np.abs(C).max(), 1e-300))
    return out
