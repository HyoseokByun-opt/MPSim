"""NASA PuMA backend.

PuMA (Ferguson et al., SoftwareX 2021; conda-forge package "puma") is the
reference open-source code for voxel homogenisation. What is used from it:

* conductivity (FE)   periodic Q1 finite elements - the optional conduction
                      method; the default is the built-in periodic FV
                      (conduction.py), whose operator equals PuMA's FV
                      operator but with periodic instead of fixed end slices
                      (checked by the self-test)
* elasticity (FE)     periodic Q1 element-by-element solver
                      (Lopes et al., Comput. Mater. Sci. 219, 2023) - the
                      optional elastic method; the default is FANS (fans.py)
* permeability (FE)   Stokes flow, periodic sides - the permeability solver
* tortuosity (FV)     continuum diffusion in the pore phase - the diffusion
                      solver
* ray casting, surface area, mean intercept length

PuMA's solves are single-threaded Python and NumPy; the FE conduction and
elasticity, the Stokes flow and the tortuosity run here on all of a job's
cores with PuMA's equations (see the multi-core sections below).

PuMA has no thermal-expansion load. `ThermoElasticFE` adds one *inside* PuMA's
own finite-element formulation rather than beside it:

    element load   b_e = -alpha_e (m_B[xx] + m_B[yy] + m_B[zz])
    element stress s_e = -m_B . x_e - alpha_e C_e : I

m_B = <C B> is PuMA's own element stress-strain matrix, and the element
matrices, periodic DOF map and Krylov solver are PuMA's. Two exact
rearrangements are also made, and the self-test compares the result with
unmodified PuMA: the load and stress loops are vectorised, and the matrix-free
product is done material by material, so it no longer builds a
(24, 24, n_elem) array on every iteration (1.2 GB at 64^3).
"""
from __future__ import annotations

import contextlib
import io
import math
import os
import re
import time
import warnings

import numpy as np

_PUMA = None
_PUMA_ERR = None


_LOG_DIR = None


def _load():
    global _PUMA, _PUMA_ERR
    if _PUMA is not None or _PUMA_ERR is not None:
        return _PUMA
    try:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            import pumapy
        _PUMA = pumapy
        if _LOG_DIR:
            _apply_log_dir(_LOG_DIR)
    except Exception as e:                                    # noqa: BLE001
        _PUMA_ERR = e
    return _PUMA


def available():
    return _load() is not None


def version():
    if _load() is None:
        return None
    try:
        from importlib.metadata import version as v
        return v("puma")
    except Exception:                                         # noqa: BLE001
        return getattr(_PUMA, "__version__", "unknown")


def unavailable_reason():
    _load()
    return None if _PUMA_ERR is None else f"{type(_PUMA_ERR).__name__}: {_PUMA_ERR}"


def require():
    pm = _load()
    if pm is None:
        raise RuntimeError(
            "NASA PuMA could not be imported. The conda-forge package 'puma' is required "
            "(the PyPI package 'pumapy' is a different program).\nCause: " + str(_PUMA_ERR))
    return pm


def set_log_dir(path):
    """PuMA writes a log file per solve into settings['log_location'] (default
    'logs' in the working directory). Keep those files inside the run folder.
    Applied when PuMA is loaded: a run that does not use PuMA does not import
    it (1.4 s)."""
    global _LOG_DIR
    _LOG_DIR = path
    if _PUMA is not None:
        _apply_log_dir(path)


def _apply_log_dir(path):
    try:
        os.makedirs(path, exist_ok=True)
        _PUMA.settings["log_location"] = path
    except Exception:                                         # noqa: BLE001
        pass


# =========================================================================
# stdout -> progress
# =========================================================================
class _Tap(io.TextIOBase):
    """PuMA reports its Krylov iterations on stdout:
        Iteration: 12, driving modified residual = 5.59 --> target = 0.00032
    Turn those into callbacks (with a 0..1 fraction on a log scale between the
    first residual and the target) and keep the other lines as a log."""
    # CG/BiCGSTAB: "residual = r --> target = t"; MINRES: "residual (r1, r2) --> target = t"
    _it = re.compile(r"[Ii]teration\s*[:=]?\s*(\d+).*?[Rr]esidual\s*[=:(]?\s*([0-9.eE+\-]+)"
                     r"(?:.*?target\s*=\s*([0-9.eE+\-]+))?")
    _mem = re.compile(r"memory requirement for simulation:\s*([0-9.]+)\s*([KMG]B)")

    def __init__(self, progress=None, log=None, should_stop=None, tag=""):
        self.progress = progress
        self.log = log
        self.should_stop = should_stop
        self.tag = tag
        self.buf = ""
        self.last_emit = 0.0
        self.lines = []
        self.first = None
        self.last_res = None
        self.target = None
        self.iterations = 0
        self.memory_mb = None

    def writable(self):
        return True

    def write(self, s):
        self.buf += s
        while True:
            cuts = [i for i in (self.buf.find("\n"), self.buf.find("\r")) if i >= 0]
            if not cuts:
                break
            cut = min(cuts)
            line, self.buf = self.buf[:cut], self.buf[cut + 1:]
            self._line(line.strip())
        return len(s)

    def flush(self):
        pass

    def _line(self, line):
        if not line:
            return
        m = self._it.search(line)
        if m:
            it, res = int(m.group(1)), float(m.group(2))
            tgt = float(m.group(3)) if m.group(3) else None
            if self.first is None or it <= 1:
                self.first = res
            self.last_res, self.target, self.iterations = res, tgt, it
            if self.should_stop is not None and it % 5 == 0 and self.should_stop():
                raise InterruptedError
            now = time.time()
            if self.progress and now - self.last_emit > 0.4:
                frac = None
                if tgt and self.first and self.first > tgt and res > 0:
                    frac = max(0.0, min(1.0, math.log(self.first / res) / math.log(self.first / tgt)))
                self.progress(self.tag, it, res, tgt, frac)
                self.last_emit = now
            return
        mm = self._mem.search(line)
        if mm:
            mult = {"KB": 1e-3, "MB": 1.0, "GB": 1e3}[mm.group(2)]
            self.memory_mb = float(mm.group(1)) * mult
        self.lines.append(line)
        if self.log and len(line) < 160 and not line.startswith(("Time to", "Solving Ax")):
            self.log("    [PuMA] " + line)

    def converged(self):
        if self.target is None or self.last_res is None:
            return None
        return self.last_res <= self.target * (1 + 1e-9)


@contextlib.contextmanager
def _tapped(progress=None, log=None, should_stop=None, tag=""):
    tap = _Tap(progress, log, should_stop, tag)
    with contextlib.redirect_stdout(tap), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield tap


def _workspace(labels, voxel_m):
    pm = require()
    ws = pm.Workspace.from_array(np.ascontiguousarray(labels, dtype=np.uint16))
    ws.voxel_length = float(voxel_m)
    return ws


# =========================================================================
# conductivity-type properties
# =========================================================================
def conductivity(labels, values, direction, voxel_m, kind="thermal", tol=1e-6,
                 maxiter=50000, solver_type="cg", progress=None, log=None,
                 should_stop=None, keep_fields=True, method="fe"):
    """PuMA conduction for one macroscopic gradient direction.

    method="fe"  periodic Q1 finite elements (Lopes et al. 2023): fully
                 periodic, so a rigid translation of the RVE leaves k_eff
                 unchanged (measured: identical to 4 decimals for a sphere
                 array shifted by half a cell). The default.
    method="fv"  PuMA finite volume: periodic sides but fixed potential on the
                 two faces normal to `direction`. Fast, but those faces cut
                 particles and the same shifted array moves by +-5 %
                 (measured), so it is offered only as a quick option.

    Returns dict(column, k_eff, T, q, energy_frac, converged, ...).
    """
    pm = require()
    values = np.asarray(values, float)
    # PuMA's stopping test is not scale-free: with sigma ~ 1e-13 the first
    # residual is already below target and it stops after one iteration
    # (measured: 2.15e-13 instead of 1.78e-13). The problem is linear, so
    # solve with O(1) values and scale the answer back.
    pos = values[values > 0]
    scale = math.sqrt(float(pos.min()) * float(pos.max())) if pos.size else 1.0
    vn = values / scale
    ws = _workspace(labels, voxel_m)
    t0 = time.time()
    d = "xyz".index(direction)
    shape = labels.shape
    if method == "fe":
        cmap = pm.AnisotropicConductivityMap()
        for i in np.unique(labels):
            cmap.add_isotropic_material((int(i), int(i)), float(vn[i]))
        Cls = _fe_cond_class()
        with _tapped(progress, log, should_stop, tag=direction) as tap:
            solver = Cls(ws, cmap, direction, tol, maxiter, "minres", True, True)
            solver.error_check()
            solver.compute()
        col = np.asarray(solver.keff, float) * scale
        L_m = shape[d] * voxel_m
        q = solver.q * (scale / L_m)                   # W/m^2 for 1 K across the RVE
        n = shape[d]
        ramp = (np.arange(n) / n).reshape([n if a == d else 1 for a in range(3)])
        T = ramp - solver.T / n                         # macroscopic ramp + periodic fluctuation
        del solver
        lab_i, q_i = np.asarray(labels), q
    else:
        cmap = pm.IsotropicConductivityMap()
        for i, v in enumerate(vn):
            cmap.add_material((i, i), float(v))
        fn = (pm.compute_thermal_conductivity if kind == "thermal"
              else pm.compute_electrical_conductivity)
        with _tapped(progress, log, should_stop, tag=direction) as tap:
            keff, T, q = fn(ws, cmap, direction, side_bc="p", tolerance=tol,
                            maxiter=maxiter, solver_type=solver_type,
                            display_iter=True, method="fv")
        col = np.asarray(keff, float) * scale
        q = np.asarray(q) * scale
        T = np.asarray(T)
        # PuMA returns zero flux on the two fixed-potential slices by
        # construction (LowDk v5); keep them out of the energy split
        n = shape[d]
        sl = [slice(None)] * 3
        sl[d] = slice(1, n - 1)
        sl = tuple(sl)
        lab_i, q_i = np.asarray(labels)[sl], q[sl]
    q2 = (q_i ** 2).sum(axis=-1)
    E = np.zeros(len(values))
    for i in range(len(values)):
        m = lab_i == i
        if m.any() and values[i] > 0:
            E[i] = float(q2[m].sum()) / (2.0 * values[i])
    Et = E.sum()
    return {
        "column": col, "k_eff": float(col[d]), "method": method,
        "T": T if keep_fields else None, "q": q if keep_fields else None,
        "energy_frac": (E / Et if Et > 0 else E).tolist(),
        "iterations": tap.iterations, "residual": tap.last_res, "target": tap.target,
        "converged": tap.converged(), "memory_mb": tap.memory_mb,
        "seconds": time.time() - t0,
    }


# =========================================================================
# multi-core FE: index tables, product and MINRES
# =========================================================================
# A PuMA FE solve takes the same time on 1 or 18 threads (measured, guide 3.7):
# every part of it is single-threaded Python or NumPy. Profile of one 112^3
# conduction solve (85 MINRES iterations): PuMA's index-table loops 5.1 s,
# scipy's MINRES vector work 3.4 s, the matrix-free product 2.0 s (8 threads).
# With `_FE_PARALLEL` all three run on the cores and give PuMA's numbers:
#
# * index tables - PuMA builds the element-material map and the element DOF
#   table in Python loops over every voxel; the same index formulas are
#   evaluated as array expressions (identical arrays, checked by the
#   self-test);
# * product      - the same operator summed per DOF instead of scattered per
#   element: each DOF adds up the rows of the elements that contain it, so the
#   DOFs are independent and a numba prange spreads them over the cores;
# * MINRES       - scipy's MINRES (Paige-Saunders), the same recurrences and
#   stopping tests in the same order, with the vector updates of each
#   iteration fused into three parallel kernels. The iteration stays in
#   Python, so progress lines and stop requests work as before.
#
# Element matrices, right-hand side, periodic DOF map and Krylov method stay
# PuMA's; results agree with the single-threaded path to rounding (1e-14).
import sys
from numba import njit, prange

_FE_PARALLEL = True


def set_fe_parallel(on):
    """Multi-core FE path (True) or PuMA's single-threaded one (False)."""
    global _FE_PARALLEL
    _FE_PARALLEL = bool(on)


def _fe_tables(lx, ly, lz, per_node):
    """PuMA's periodic Q1 DOF table (fe_conductivity / fe_elasticity
    `initialize`) evaluated as array expressions."""
    n_el = lx * ly * lz
    n_els = lx * ly
    n_nodes = (lx + 1) * (ly + 1)
    n = np.arange(n_nodes * (lz + 1), dtype=np.int64)
    i = n % n_nodes
    dof_map = (i - i // (ly + 1) - ly * ((i % (ly + 1)) // ly)) % n_els + ((n // n_nodes) % lz) * n_els
    e = np.arange(n_el, dtype=np.int64)
    es = e % n_els
    N1 = 1 + es + es // ly + (e // n_els) * n_nodes
    N3 = N1 + ly
    N2 = N3 + 1
    N4 = N1 - 1
    nodes = (N1, N2, N3, N4, N1 + n_nodes, N2 + n_nodes, N3 + n_nodes, N4 + n_nodes)
    if per_node == 1:
        rows = [dof_map[Nk] for Nk in nodes]
    else:
        rows = []
        for Nk in nodes:
            d = dof_map[Nk] + 1                 # fe_elasticity numbers nodes from 1
            rows += [d * 3 - 3, d * 3 - 2, d * 3 - 1]
    return np.stack(rows).astype(np.uint32)


def _elem_mat_map(matrix):
    """elemMatMap[i + j*ly + k*lx*ly] = matrix[j, i, k] (PuMA's loop order)."""
    return np.ascontiguousarray(matrix.transpose(2, 0, 1)).reshape(-1).astype(int)


@njit(parallel=True, cache=True)
def _mr_scale(src, s, dst):
    for i in prange(src.size):
        dst[i] = s * src[i]


@njit(parallel=True, cache=True)
def _mr_k1(y, r1, v, c):
    acc = 0.0
    for i in prange(y.size):
        yi = y[i] - c * r1[i]
        y[i] = yi
        acc += v[i] * yi
    return acc


@njit(parallel=True, cache=True)
def _mr_k2(y, r2, a):
    acc = 0.0
    for i in prange(y.size):
        yi = y[i] - a * r2[i]
        y[i] = yi
        acc += yi * yi
    return acc


@njit(parallel=True, cache=True)
def _mr_k2p(y, r2, a, dinv, z):
    acc = 0.0
    for i in prange(y.size):
        yi = y[i] - a * r2[i]
        y[i] = yi
        zi = dinv[i] * yi
        z[i] = zi
        acc += yi * zi
    return acc


@njit(parallel=True, cache=True)
def _mr_dot(a, b):
    acc = 0.0
    for i in prange(a.size):
        acc += a[i] * b[i]
    return acc


@njit(parallel=True, cache=True)
def _dof_diag(ptr, inc_e, inc_a, mat, K, out):
    for d in prange(out.size):
        s = 0.0
        for p in range(ptr[d], ptr[d + 1]):
            a = inc_a[p]
            s += K[mat[inc_e[p]], a, a]
        out[d] = s


@njit(parallel=True, cache=True)
def _mr_k3(v, w1, w2, wout, x, oldeps, delta, denom, phi):
    acc = 0.0
    for i in prange(v.size):
        wi = (v[i] - oldeps * w1[i] - delta * w2[i]) * denom
        wout[i] = wi
        xi = x[i] + phi * wi
        x[i] = xi
        acc += xi * xi
    return acc


_STOP = "relres"
_PRECOND = "jacobi"


def set_fe_stop(mode):
    """"relres": stop when ||b - Ax|| / ||b|| <= tol (default); "scipy": scipy's
    own test ||r|| / (||A|| ||x||) <= tol, which PuMA uses."""
    global _STOP
    _STOP = mode


def _minres_parallel(matvec_into, b, tol, maxiter, dinv=None, floor=0.0, stop=None, prec=None, quiet=False):
    """scipy.sparse.linalg.minres (1.11) with M = I, x0 = 0, shift = 0: the same
    recurrences; returns (x, info) as scipy does. Writes PuMA's
    MinResSolverDisplay line every iteration, the driving residual first.

    Stopping test. scipy stops on ||r|| / (||A|| ||x||) <= tol, and ||x||, the
    periodic potential over all nodes, grows with the grid: measured on one
    50 vol% structure at contrast 150, tol 1e-6 stopped after 96, 70 and 58
    iterations on 64^3, 128^3 and 192^3, and k came out +0.4 %, +7.5 % and
    +32 % above the converged value. The relative residual ||r|| / ||b||
    (phibar / beta1 in MINRES) does not depend on the grid size, so it is the
    test used unless set_fe_stop("scipy") asks for PuMA's.

    dinv: the inverse diagonal of A for a Jacobi preconditioner (scipy's
    preconditioned MINRES with M = diag(A)); the residual is then measured in
    the preconditioned norm.

    floor: an absolute residual below which the system counts as solved (a
    round-off multiple of the matrix scale). A homogeneous RVE has b = 0 up to
    round-off, and ||r|| / ||b|| cannot fall below round-off relative to it.

    stop: "relres" or "scipy" for this call (default: the module setting).

    prec: prec(y, z) writes M^-1 y into z for a symmetric positive definite M in place of the diagonal; the residual is
    then measured in its norm."""
    n = b.size
    eps = np.finfo(float).eps
    x = np.zeros(n)
    r1 = np.array(b, dtype=float, copy=True)
    zb = None
    if prec is not None:
        zb = np.empty(n)
        prec(r1, zb)
        beta1 = float(np.dot(r1, zb))
    elif dinv is not None:
        zb = dinv * r1
        beta1 = float(np.dot(r1, zb))
    else:
        beta1 = float(np.dot(r1, r1))
    if beta1 <= 0.0:
        return x, 0
    beta1 = math.sqrt(beta1)
    if beta1 <= floor:
        return x, 0
    pool = [r1, np.empty(n), np.empty(n)]      # r1, r2 and the next product rotate through these
    v = np.empty(n)
    w, w1, w2 = np.zeros(n), np.zeros(n), np.zeros(n)
    r2 = r1
    istop = itn = 0
    oldb, beta, dbar, epsln, phibar = 0.0, beta1, 0.0, 0.0, beta1
    rhs1, rhs2, tnorm2, gmax, gmin = beta1, 0.0, 0.0, 0.0, np.finfo(float).max
    cs, sn = -1.0, 0.0
    while itn < maxiter:
        itn += 1
        _mr_scale(r2 if zb is None else zb, 1.0 / beta, v)
        y = next(a for a in pool if a is not r1 and a is not r2)
        matvec_into(v, y)
        alfa = _mr_k1(y, r1, v, beta / oldb if itn >= 2 else 0.0)
        if prec is not None:
            _mr_k2(y, r2, alfa / beta)
            prec(y, zb)
            bsq = _mr_dot(y, zb)
        elif zb is None:
            bsq = _mr_k2(y, r2, alfa / beta)
        else:
            bsq = _mr_k2p(y, r2, alfa / beta, dinv, zb)
        r1, r2 = r2, y
        oldb = beta
        if bsq < 0:
            raise ValueError("non-symmetric matrix")
        beta = math.sqrt(bsq)
        tnorm2 += alfa ** 2 + oldb ** 2 + beta ** 2
        if itn == 1 and beta / beta1 <= 10 * eps:
            istop = -1
        oldeps = epsln
        delta = cs * dbar + sn * alfa
        gbar = sn * dbar - cs * alfa
        epsln = sn * beta
        dbar = -cs * beta
        root = math.hypot(gbar, dbar)
        gamma = max(math.hypot(gbar, beta), eps)
        cs = gbar / gamma
        sn = beta / gamma
        phi = cs * phibar
        phibar = sn * phibar
        denom = 1.0 / gamma
        xx = _mr_k3(v, w2, w, w1, x, oldeps, delta, denom, phi)
        w1, w2, w = w2, w, w1
        gmax = max(gmax, gamma)
        gmin = min(gmin, gamma)
        z = rhs1 / gamma
        rhs1 = rhs2 - delta * z
        rhs2 = -epsln * z
        Anorm = math.sqrt(tnorm2)
        ynorm = math.sqrt(xx)
        epsx = Anorm * ynorm * eps
        rnorm = phibar
        test1 = math.inf if (ynorm == 0 or Anorm == 0) else rnorm / (Anorm * ynorm)
        test2 = math.inf if Anorm == 0 else root / Anorm
        Acond = gmax / gmin
        if (stop or _STOP) == "relres":
            relres = rnorm / beta1
            if relres <= tol or rnorm <= floor:
                istop = 1
            elif itn >= maxiter:
                istop = 6
            if not quiet:
                sys.stdout.write(f"\rIteration: {itn}, driving either residual ({relres:0.3e}, {test2:0.3e}) "
                                 f"--> target = {tol:0.3e}")
            if istop != 0:
                break
            continue
        if istop == 0:
            if 1 + test2 <= 1:
                istop = 2
            if 1 + test1 <= 1:
                istop = 1
            if itn >= maxiter:
                istop = 6
            if Acond >= 0.1 / eps:
                istop = 4
            if epsx >= beta1:
                istop = 3
            if test2 <= tol:
                istop = 2
            if test1 <= tol:
                istop = 1
        sys.stdout.write(f"\rIteration: {itn}, driving either residual ({test1:0.10f}, {test2:0.10f}) "
                         f"--> target = {tol:0.10f}")
        if istop != 0:
            break
    return x, (maxiter if istop == 6 else 0)


def _solve_parallel(self):
    """PropertySolver.solve for the multi-core path (MINRES, no preconditioner)."""
    print(f"Solving Ax=b using {self.solver_type} solver", end='')
    print()
    dinv = None
    floor = 0.0
    if hasattr(self.Amat, "diagonal"):
        dg = self.Amat.diagonal()
        pos = np.where(dg > 0, dg, 0.0)
        if _PRECOND == "jacobi":
            dinv = np.where(dg > 0, 1.0 / np.where(dg > 0, dg, 1.0), 1.0)
            floor = 1e-13 * math.sqrt(float(pos.sum()))          # ||diag||, M^-1 norm
        else:
            floor = 1e-13 * float(np.linalg.norm(pos))
        del dg, pos
    self.x, info = _minres_parallel(self.Amat.matvec_into, np.ascontiguousarray(self.bvec, dtype=float),
                                    self.tolerance, self.maxiter, dinv, floor)
    if info > 0:
        raise Exception("Convergence to tolerance not achieved.")
    if self.del_matrices:
        del self.Amat, self.bvec, self.initial_guess, self.M
    print(" ... Done")


def _fe_compute(self):
    """PuMA's ConductivityFE/ElasticityFE.compute, step for step, except that
    it calls self.solve(): PuMA's calls super().solve(), which would skip the
    subclass's solver."""
    from pumapy.utilities.timer import Timer
    from pumapy.utilities.generic_checks import estimate_max_memory
    t = Timer()
    estimate_max_memory("elasticity_fe", self.ws.matrix.shape, self.solver_type, self.need_to_orient,
                        mf=self.matrix_free)
    self.initialize()
    self.compute_rhs()
    self.assemble_Amatrix()
    print("Time to assemble matrices: ", t.elapsed())
    t.reset()
    self.solve()
    print("Time to solve: ", t.elapsed())
    self.compute_effective_coefficient()
    self.solve_time = t.elapsed()


def _use_parallel_solve(self):
    return (_FE_PARALLEL and self.solver_type == "minres" and self.M is None
            and self.initial_guess is None and hasattr(self.Amat, "matvec_into"))


@njit(parallel=True, cache=True)
def _dof_matvec(x, y, ptr, inc_e, inc_a, dofs, mat, K):
    nd = y.shape[0]
    nloc = dofs.shape[1]
    for d in prange(nd):
        s = 0.0
        for p in range(ptr[d], ptr[d + 1]):
            e = inc_e[p]
            a = inc_a[p]
            Km = K[mat[e], a]
            de = dofs[e]
            for b in range(nloc):
                s += Km[b] * x[de[b]]
        y[d] = s


@njit(cache=True)
def _incidence(dofs, ptr, inc_e, inc_a):
    """DOF -> (element, local index) lists in CSR form, elements ascending
    (the order of a stable argsort, built by counting in O(n))."""
    ne, nloc = dofs.shape
    nd = ptr.shape[0] - 1
    for e in range(ne):
        for a in range(nloc):
            ptr[dofs[e, a] + 1] += 1
    for d in range(nd):
        ptr[d + 1] += ptr[d]
    fill = ptr[:-1].copy()
    for e in range(ne):
        for a in range(nloc):
            d = dofs[e, a]
            q = fill[d]
            inc_e[q] = e
            inc_a[q] = a
            fill[d] = q + 1


def _parallel_operator(pElemDOFNum, elemMatMap, m_K, nd):
    """LinearOperator of PuMA's assembled-by-elements matrix, parallel over DOFs.
    pElemDOFNum (nloc, n_elem), elemMatMap (n_elem,), m_K (nloc, nloc, n_mat)."""
    from scipy.sparse.linalg import LinearOperator
    nloc, ne = pElemDOFNum.shape
    it = np.int32 if max(nd, ne) < 2 ** 31 - 1 else np.int64
    dofs = np.ascontiguousarray(pElemDOFNum.T, dtype=it)          # (n_elem, nloc)
    ptr = np.zeros(nd + 1, np.int64)
    inc_e = np.empty(dofs.size, it)
    inc_a = np.empty(dofs.size, np.int8)
    _incidence(dofs, ptr, inc_e, inc_a)
    K = np.ascontiguousarray(np.transpose(m_K, (2, 0, 1)), dtype=np.float64)   # (n_mat, nloc, nloc)
    mat = np.ascontiguousarray(elemMatMap, dtype=np.int32)

    def matvec(x):
        x = np.ascontiguousarray(np.ravel(x), dtype=np.float64)
        y = np.empty(nd)
        _dof_matvec(x, y, ptr, inc_e, inc_a, dofs, mat, K)
        return y

    def matvec_into(x, y):
        _dof_matvec(x, y, ptr, inc_e, inc_a, dofs, mat, K)

    def diagonal():
        out = np.empty(nd)
        _dof_diag(ptr, inc_e, inc_a, mat, K, out)
        return out
    op = LinearOperator(shape=(nd, nd), matvec=matvec, dtype=float)
    op.matvec_into = matvec_into
    op.diagonal = diagonal
    return op


_CCLS = None


def _fe_cond_class():
    """PuMA's periodic Q1 conduction (ConductivityFE) with the element loops
    vectorised and a material-by-material matrix-free product; PuMA's own
    builds an (8, 8, n_elem) array on every iteration. Same element matrices,
    same DOF map, same MINRES."""
    global _CCLS
    if _CCLS is not None:
        return _CCLS
    require()
    from pumapy.physics_models.finite_element.fe_conductivity import ConductivityFE
    from scipy.sparse.linalg import LinearOperator

    class ConductivityFEFast(ConductivityFE):
        def initialize(self):
            if self.need_to_orient or not _FE_PARALLEL:
                return super().initialize()
            print("Initializing indexing matrices ... ", flush=True, end='')
            self.nElems = self.len_x * self.len_y * self.len_z
            self.nElemS = self.len_x * self.len_y
            for i in range(self.cond_map.get_size()):
                low, high, _ = self.cond_map.get_material(i)
                self.ws[np.logical_and(self.ws.matrix >= low, self.ws.matrix <= high)] = low
            keys, props = self.mat_cond.keys(), self.mat_cond.values()
            del self.mat_cond
            self.mat_cond = dict()
            for counter, (key, prop) in enumerate(sorted(zip(keys, props))):
                self.mat_cond[counter] = prop
                self.ws.matrix[self.ws.matrix == key] = counter
            self.elemMatMap = _elem_mat_map(self.ws.matrix)
            self.create_element_matrices(onlyB=False)
            self.pElemDOFNum = _fe_tables(self.len_x, self.len_y, self.len_z, 1)
            print("Done")

        def compute(self):
            return _fe_compute(self)

        def solve(self):
            if _use_parallel_solve(self):
                return _solve_parallel(self)
            return super().solve()

        def compute_rhs(self):
            w = self.m_B[self.axis][:, self.elemMatMap]
            self.bvec = np.bincount(self.pElemDOFNum.ravel().astype(np.int64), weights=w.ravel(),
                                    minlength=self.nElems).astype(float)
            del self.m_B

        def assemble_Amatrix(self):
            if _FE_PARALLEL:
                self.Amat = _parallel_operator(self.pElemDOFNum, self.elemMatMap, self.m_K, self.nElems)
                return
            nmat = self.m_K.shape[2]
            groups = [np.nonzero(self.elemMatMap == m)[0] for m in range(nmat)]
            idx = [self.pElemDOFNum[:, g].astype(np.int64) for g in groups]
            flat = [ix.ravel() for ix in idx]
            nd = self.nElems
            mK = self.m_K

            def matvec(x):
                x = np.ravel(x)
                y = np.zeros(nd)
                for m in range(nmat):
                    if groups[m].size:
                        y += np.bincount(flat[m], weights=(mK[:, :, m] @ x[idx[m]]).ravel(), minlength=nd)
                return y
            self.Amat = LinearOperator(shape=(nd, nd), matvec=matvec, dtype=float)

        def compute_effective_coefficient(self):
            del self.m_K
            self.create_element_matrices(onlyB=True)
            lx, ly, lz = self.len_x, self.len_y, self.len_z
            self.T = self.x.reshape(lz, lx, ly).transpose(1, 2, 0).copy()
            t = np.zeros(8)
            t[{0: [1, 2, 5, 6], 1: [2, 3, 6, 7], 2: [4, 5, 6, 7]}[self.axis]] = 1.0
            xe = t[:, None] - self.x[self.pElemDOFNum.astype(np.int64)]
            qf = np.empty((self.nElems, 3))
            for c in range(3):
                qf[:, c] = np.einsum("ie,ie->e", self.m_B[c][:, self.elemMatMap], xe)
            del xe
            del self.m_B
            self.q = np.ascontiguousarray(qf.reshape(lz, lx, ly, 3).transpose(1, 2, 0, 3))
            self.keff = qf.mean(axis=0).tolist()

    _CCLS = ConductivityFEFast
    return _CCLS


# =========================================================================
# thermo-elasticity
# =========================================================================
_CLS = None


def _thermo_class():
    global _CLS
    if _CLS is not None:
        return _CLS
    require()
    from pumapy.physics_models.finite_element.fe_elasticity import ElasticityFE
    from scipy.sparse.linalg import LinearOperator

    class ThermoElasticFE(ElasticityFE):
        """PuMA periodic Q1 elasticity; direction 'th' is a unit thermal load."""

        def __init__(self, workspace, elast_map, direction, alpha_by_id, tolerance,
                     maxiter, solver_type, display_iter):
            self.thermal = direction == "th"
            super().__init__(workspace, elast_map, "x" if self.thermal else direction,
                             tolerance, maxiter, solver_type, display_iter, True)
            self.alpha_by_id = dict(alpha_by_id)

        def initialize(self):
            if self.need_to_orient or not _FE_PARALLEL:
                return super().initialize()
            print("Initializing indexing matrices ... ", flush=True, end='')
            self.nElems = self.len_x * self.len_y * self.len_z
            self.nDOFs = self.nElems * 3
            self.nElemS = self.len_x * self.len_y
            for i in range(self.elast_map.get_size()):
                low, high, _ = self.elast_map.get_material(i)
                self.ws[np.logical_and(self.ws.matrix >= low, self.ws.matrix <= high)] = low
            keys, props = self.mat_elast.keys(), self.mat_elast.values()
            del self.mat_elast
            self.mat_elast = dict()
            for counter, (key, prop) in enumerate(sorted(zip(keys, props))):
                self.mat_elast[counter] = prop
                self.ws.matrix[self.ws.matrix == key] = counter
            self.elemMatMap = _elem_mat_map(self.ws.matrix)
            self.create_element_matrices(onlyB=False)
            self.pElemDOFNum = _fe_tables(self.len_x, self.len_y, self.len_z, 3)
            print("Done")

        def compute(self):
            return _fe_compute(self)

        def solve(self):
            if _use_parallel_solve(self):
                return _solve_parallel(self)
            return super().solve()

        def _material_tables(self):
            # PuMA remaps material ids to 0..n-1 in sorted order of the ids
            ids = sorted(self.alpha_by_id)
            present = sorted(self.mat_elast.keys())
            self.alpha_mat = np.array([self.alpha_by_id[ids[m]] for m in present], float)
            self.C_mat = np.stack([self.create_C(self.mat_elast[m]) for m in present], axis=-1)

        def compute_rhs(self):
            self._material_tables()
            if self.thermal:
                vec = -(self.m_B[0] + self.m_B[1] + self.m_B[2]) * self.alpha_mat[None, :]
            else:
                vec = self.m_B[self.axis]
            w = vec[:, self.elemMatMap]
            self.bvec = np.bincount(self.pElemDOFNum.ravel().astype(np.int64),
                                    weights=w.ravel(), minlength=self.nDOFs).astype(float)
            del self.m_B

        def assemble_Amatrix(self):
            if _FE_PARALLEL:
                self.Amat = _parallel_operator(self.pElemDOFNum, self.elemMatMap, self.m_K, self.nDOFs)
                return
            nmat = self.m_K.shape[2]
            groups = [np.nonzero(self.elemMatMap == m)[0] for m in range(nmat)]
            idx = [self.pElemDOFNum[:, g].astype(np.int64) for g in groups]
            flat = [ix.ravel() for ix in idx]
            nd = self.nDOFs
            mK = self.m_K

            def matvec(x):
                x = np.ravel(x)
                y = np.zeros(nd)
                for m in range(nmat):
                    if groups[m].size == 0:
                        continue
                    ye = mK[:, :, m] @ x[idx[m]]
                    y += np.bincount(flat[m], weights=ye.ravel(), minlength=nd)
                return y
            self.Amat = LinearOperator(shape=(nd, nd), matvec=matvec, dtype=float)

        def compute_effective_coefficient(self):
            del self.m_K
            self.create_element_matrices(onlyB=True)
            t = np.zeros(24)
            if not self.thermal:
                pattern = {0: [3, 6, 15, 18], 1: [7, 10, 19, 22], 2: [14, 17, 20, 23],
                           3: [6, 9, 18, 21], 4: [12, 15, 18, 21], 5: [8, 11, 20, 23]}
                t[pattern[self.axis]] = 1.0
            xe = t[:, None] - self.x[self.pElemDOFNum.astype(np.int64)]
            sf = np.empty((self.nElems, 6))
            for c in range(6):
                sf[:, c] = np.einsum("ie,ie->e", self.m_B[c][:, self.elemMatMap], xe)
            del xe
            if self.thermal:
                cI = self.C_mat[:, 0:3, :].sum(axis=1)                 # (6, nmat)
                sf -= (cI * self.alpha_mat[None, :]).T[self.elemMatMap]
            lx, ly, lz = self.len_x, self.len_y, self.len_z
            field = sf.reshape(lz, lx, ly, 6).transpose(1, 2, 0, 3)
            self.s = np.ascontiguousarray(field[..., 0:3])
            self.t = np.ascontiguousarray(field[..., 3:6])
            self.u = None
            self.Ceff = sf.mean(axis=0).tolist()
            del self.m_B

    _CLS = ThermoElasticFE
    return _CLS


def _iso_material(emap, i, E, nu):
    """An isotropic phase with mu on the shear diagonal.

    PuMA's own add_isotropic_material puts 2 mu there (Mandel convention)
    while its strain-displacement matrix uses engineering shear strain, so
    every phase entered the solve with twice its shear modulus; v4 halved
    the shear output afterwards, which corrects a homogeneous RVE only. On a
    25 vol% alumina/epoxy RVE C11 came out 12 % and the bulk modulus 11 %
    too high, the CTE 8 % too low (v5 check against solvers/fans.py, which
    reproduces PuMA exactly when given the doubled shear modulus).
    The full matrix keeps the same elements with the right material."""
    lam = nu * E / ((1.0 + nu) * (1.0 - 2.0 * nu))
    mu = E / (2.0 * (1.0 + nu))
    d = lam + 2.0 * mu
    emap.add_material((i, i), d, lam, lam, 0.0, 0.0, 0.0, d, lam, 0.0, 0.0, 0.0, d, 0.0, 0.0, 0.0,
                      mu, 0.0, 0.0, mu, 0.0, mu)


def elasticity_map():
    pm = require()
    if hasattr(pm, "experimental") and hasattr(pm.experimental, "ElasticityMap"):
        return pm.experimental.ElasticityMap()
    from pumapy.physics_models.utils.property_maps import ElasticityMap
    return ElasticityMap()


def _elastic_inputs(E, nu, alpha, void_ratio):
    E = np.asarray(E, float).copy()
    nu = np.asarray(nu, float).copy()
    alpha = np.asarray(alpha, float)
    solid = E > 0
    void_phases = np.nonzero(~solid)[0].tolist()
    if void_phases:
        E[~solid] = void_ratio * E[solid].min()
        nu[~solid] = 0.2
    return E, nu, alpha, void_phases


def elastic_load(labels, E, nu, alpha, voxel_m, direction, void_ratio=1e-4, tol=1e-6,
                 maxiter=50000, solver_type="minres", progress=None, should_stop=None):
    """One load case of the thermo-elastic problem (a unit Mandel strain along
    `direction`, or the thermal load "th"). Returns (Ceff column in Mandel
    notation, normal stress field, Mandel shear stress field, stats) - the
    building block that thermo_elastic assembles and the parallel pool runs."""
    E, nu, alpha, _ = _elastic_inputs(E, nu, alpha, void_ratio)
    present = np.unique(labels)
    Cls = _thermo_class()
    ws = _workspace(labels, voxel_m)
    emap = elasticity_map()
    for i in present:
        _iso_material(emap, int(i), float(E[i]), float(nu[i]))
    solver = Cls(ws, emap, direction, {int(i): float(alpha[i]) for i in present},
                 tol, maxiter, solver_type, True)
    t0 = time.time()
    with _tapped(progress, None, should_stop, tag=direction) as tap:
        solver.error_check()
        solver.compute()
    st = {"load": direction, "seconds": time.time() - t0, "iterations": tap.iterations,
          "residual": tap.last_res, "target": tap.target, "converged": tap.converged()}
    return np.asarray(solver.Ceff, float), solver.s, solver.t, st


class _Done:
    """A load case solved elsewhere (the parallel pool)."""

    def __init__(self, Ceff, s, t):
        self.Ceff, self.s, self.t = Ceff, s, t


def thermo_elastic(labels, E, nu, alpha, voxel_m, void_ratio=1e-4, tol=1e-6,
                   maxiter=50000, solver_type="minres", progress=None, log=None,
                   should_stop=None, keep_field="th", pre_loads=None):
    """C* [units of E] and alpha* [units of alpha] of a periodic RVE.

    Voids (E = 0) get E = void_ratio * (smallest solid E) so the stiffness
    matrix stays non-singular; the ratio is returned with the result.
    `keep_field` selects which load's stress field is returned. "th" is the
    thermal load at zero macroscopic strain (the RVE held rigidly); "free" is
    the same temperature change with zero macroscopic *stress* - the composite
    expands by alpha* dT and only the mismatch between phases is left, which is
    what a filler feels inside a free film. It is built by superposition:
    sigma_free = sigma_th + sum_k (alpha*_k) sigma_k, so the six strain-load
    fields are kept (float32) until alpha* is known.
    """
    E = np.asarray(E, float).copy()
    nu = np.asarray(nu, float).copy()
    alpha = np.asarray(alpha, float)
    solid = E > 0
    void_phases = np.nonzero(~solid)[0].tolist()
    if void_phases:
        E[~solid] = void_ratio * E[solid].min()
        nu[~solid] = 0.2
    present = np.unique(labels)
    Cls = _thermo_class()
    names = ["x", "y", "z", "yz", "xz", "xy"]
    C = np.zeros((6, 6))
    stats = []
    fields = None
    pre_loads = pre_loads or {}

    def one(direction):
        if direction in pre_loads:
            Ceff, s_, t_, st_ = pre_loads[direction]
            return _Done(Ceff, s_, t_), st_
        ws = _workspace(labels, voxel_m)
        emap = elasticity_map()
        for i in present:
            _iso_material(emap, int(i), float(E[i]), float(nu[i]))
        solver = Cls(ws, emap, direction, {int(i): float(alpha[i]) for i in present},
                     tol, maxiter, solver_type, True)
        t0 = time.time()
        with _tapped(progress, None, should_stop, tag=direction) as tap:
            solver.error_check()
            solver.compute()
        return solver, {"load": direction, "seconds": time.time() - t0,
                        "iterations": tap.iterations, "residual": tap.last_res,
                        "target": tap.target, "converged": tap.converged()}

    # PuMA works in Mandel (Kelvin) notation: shear strains and shear stresses
    # both carry a factor sqrt(2), which keeps the matrix symmetric and puts 2G
    # on the shear diagonal (its isotropic material has 2*mu there). Everything
    # downstream - the reports, the engineering constants, the stress maps - is
    # Voigt with engineering shear strain and physical stress, so all of it is
    # converted here: C_v = D^-1 C D^-1, sigma = D^-1 sigma~, D = diag(1,1,1,r2,r2,r2).
    # Taken as it came, G was twice too large (a homogeneous E 3.2 GPa, nu 0.35
    # RVE returned 2.370 GPa against 1.185), the normal-shear couplings sqrt(2)
    # too large, and the shear-stress maps and von Mises likewise. E, the Poisson
    # ratios, the bulk modulus, the CTE and the normal stresses were unaffected.
    # with _iso_material the output is plain Voigt (engineering shear): the
    # Mandel conversion below is kept as an identity
    dm = np.ones(6)
    unit = []                   # strain-load stress fields, only for "free"
    for k, d in enumerate(names):
        s, st = one(d)
        C[:, k] = s.Ceff
        stats.append(st)
        if keep_field == d and s.s is not None:
            fields = (s.s, s.t * dm[3])
        if keep_field == "free":
            unit.append((np.asarray(s.s, np.float32), np.asarray(s.t * dm[3], np.float32)))
        del s
    s, st = one("th")
    sig_th = np.asarray(s.Ceff, float) * dm
    stats.append(st)
    if keep_field in ("th", "free") and s.s is not None:
        fields = (s.s, s.t * dm[3])
    del s
    C = C * np.outer(dm, dm)
    asym = float(np.abs(C - C.T).max() / max(np.abs(C).max(), 1e-300))
    Csym = 0.5 * (C + C.T)
    alpha_star = -np.linalg.solve(Csym, sig_th)
    if keep_field == "free" and fields is not None:
        # load k was a unit Mandel strain; the free expansion is the Voigt
        # (engineering) strain alpha*, i.e. Mandel amplitude dm_k * alpha*_k
        amp = dm * alpha_star
        sn, sh = np.array(fields[0], float), np.array(fields[1], float)
        for k, (un, us) in enumerate(unit):
            sn += amp[k] * un
            sh += amp[k] * us
        fields = (sn, sh)
        del unit
    # PuMA's frame is ours mirrored in y, with its shear rows in the order
    # xy, xz, yz: its "yz" entries are our xy ones and both change sign
    # (v5 check against solvers/fans.py: equal to 1e-9 after this mapping;
    # v4 reported G_xy as G_yz and the other way round).
    P = [0, 1, 2, 5, 4, 3]
    sgn = np.array([1.0, 1.0, 1.0, -1.0, 1.0, -1.0])
    Csym = (sgn[:, None] * sgn[None, :]) * Csym[np.ix_(P, P)]
    alpha_star = sgn * alpha_star[P]
    sig_th = sgn * sig_th[P]
    if fields is not None:
        tp = np.asarray(fields[1])
        fields = (fields[0], np.stack([-tp[..., 2], tp[..., 1], -tp[..., 0]], axis=-1))
    return {"C": Csym, "alpha": alpha_star, "sigma_th": sig_th, "asymmetry": asym,
            "stats": stats, "fields": fields, "void_phases": void_phases,
            "E_used": E.tolist(), "nu_used": nu.tolist(), "void_ratio": void_ratio}


# =========================================================================
# porous transport and morphology
# =========================================================================
def permeability(labels, void_ids, voxel_m, direction, tol=1e-6, maxiter=50000,
                 progress=None, log=None, should_stop=None):
    """Darcy permeability [m^2] and the flow through the voxels' faces from PuMA's periodic Stokes FE solver. tol: ten times this is the relative residual the
    solve stops at (its permeability is off by the square of that; see _StokesPrec)."""
    pm = require()
    lab = np.asarray(labels)
    binary = np.where(np.isin(lab, void_ids), 0, 1).astype(np.uint16)
    ws = _workspace(binary, voxel_m)
    t0 = time.time()
    with _tapped(progress, log, should_stop, tag=direction) as tap:
        un = None
        if _FE_PARALLEL:
            keff, (ux, uy, uz), un = _permeability_parallel(ws, direction, 10.0 * tol, maxiter)
        else:
            keff, (ux, uy, uz) = pm.compute_permeability(
                ws, (1, 1), direction=direction, tol=tol, maxiter=maxiter,
                solver_type="minres", display_iter=True, matrix_free=True,
                output_fields=True)
    # The flow for the viewer, the streamlines and the filtration: what the elements let run into the walls is taken out of
    # it (faceflow.faces, 5.19.0), its mean the permeability. The permeability stays that of the elements: against the exact
    # one of touching spheres it is the closer (BCC, 48 voxels: -18 %, of the flow without the leak -21 %), for the leak
    # makes up for part of what the steps of the voxels hold back
    from . import faceflow as FF
    d = "xyz".index(direction)
    u = np.asarray((ux, uy, uz)[d])
    if un is not None and float(u[..., d].sum()) * float(un[..., d].sum()) < 0:
        un = -un                                             # PuMA gives the flow along +x as positive, its solver as -x
    F, st = FF.faces(u if un is None else un, binary == 0, corners=un is not None)
    K = np.asarray(keff, float)
    st["K"] = float(F[..., d].mean())
    F *= abs(float(K[d, d]) / st["K"]) if st["K"] else 1.0
    return {"K": K, "u": (ux, uy, uz), "faces": F.astype(np.float32), "projection": st, "seconds": time.time() - t0,
            "iterations": tap.iterations, "converged": tap.converged()}


def tortuosity(labels, void_ids, voxel_m, direction, tol=1e-6, maxiter=50000,
               progress=None, log=None, should_stop=None):
    """Tortuosity factor and normalised effective diffusivity of the pore
    space (PuMA continuum tortuosity, periodic sides)."""
    pm = require()
    lab = np.asarray(labels)
    binary = np.where(np.isin(lab, void_ids), 0, 1).astype(np.uint16)
    ws = _workspace(binary, voxel_m)
    t0 = time.time()
    with _tapped(progress, log, should_stop, tag=direction) as tap:
        if _FE_PARALLEL:
            eta, deff, poro, Cfield = _tortuosity_parallel(ws, direction, tol, maxiter)
        else:
            eta, deff, poro, Cfield = pm.compute_continuum_tortuosity(
                ws, (0, 0), direction, side_bc="p", tolerance=tol, maxiter=maxiter,
                solver_type="cg", display_iter=True)
    d = "xyz".index(direction)
    return {"tortuosity": float(eta[d]), "d_eff": float(np.asarray(deff)[d]),
            "porosity": float(poro), "C": np.asarray(Cfield),
            "seconds": time.time() - t0, "converged": tap.converged()}


def surface_area(labels, phase_ids, voxel_m):
    """Interface area [m^2] and specific surface area [1/m] of a phase set: PuMA's compute_surface_area - the marching
    cubes of scikit-image - by counting the patterns of eight voxels on every core (voxops.surface_area, 5.18.0)."""
    from .. import voxops as VX
    mask = VX.isin(labels, phase_ids)
    n1 = VX.counts(mask, 2)[1]
    if n1 == 0 or n1 == mask.size:
        raise ValueError("Surface level must be within volume data range.")
    h = float(voxel_m)
    area = h * h * VX.surface_area(mask)
    return area, area / (h ** 3 * (mask.shape[0] - 1) * (mask.shape[1] - 1) * (mask.shape[2] - 1))


def mean_intercept_length(labels, phase_ids, voxel_m):
    """PuMA mean intercept length [m] of a phase set along x, y and z: the
    mean chord of the phase between two interface crossings - the phase's voxels
    over the crossings out of it (counted on every core, 5.18.0)."""
    from .. import voxops as VX
    mask = VX.isin(labels, phase_ids)
    n1 = int(VX.counts(mask, 2)[1])
    if n1 == 0:
        return [0.0, 0.0, 0.0]
    return [n1 * float(voxel_m) / int(c) if c else float("inf") for c in VX.crossings(mask)]


RADIATION_SEED = 20261128          # the ray sources of the extinction coefficient (radiation)


def extinction(dist, rays, voxel_m, far=None):
    """Extinction coefficients of the pore space from ray lengths (m, 3): the way of every ray along x, y, z in voxels,
    the rays of one source together. The solid is opaque and black.

    With a small temperature gradient G along axis i, the radiation that arrives at a pore point along the direction mu
    left the wall a distance s away, where the temperature differs by G s mu_i. Averaged over the pore points and over
    all directions the flux through the section is 16 n^2 sigma T^3 phi <s mu_i^2> G; phi, because the solid's part of
    the section lets nothing through. Rosseland's flux in a medium of extinction coefficient beta is
    16 n^2 sigma T^3 / (3 beta) G. So beta_i = 1 / (3 <s mu_i^2>) describes the pores, 1 / <s> where the structure is
    isotropic, and the factor phi stays with the conductivity (pipeline).

    Up to 5.18.2 the coefficient was PuMA's: an exponential fitted to the lengths along each axis. Those are
    projections, half as long as the way itself on average, and the coefficient came out 2.3 to 2.6 times too large
    (fully penetrable spheres, where beta = 3 (-ln phi) / (4 a) is exact; selftest).

    far: the length at which a ray is given up. It is counted with that length, and the number of rays that met the
    solid, not of all rays, divides the sum (the estimate of an exponential law from cut-off observations)."""
    d = np.asarray(dist, float).reshape(-1, int(rays), 3)
    s = np.sqrt((d ** 2).sum(-1))
    cut = float((s >= far * (1.0 - 1e-9)).mean()) if far else 0.0
    if not s.size or cut >= 1.0:
        raise ValueError("no ray met the solid: the pore space is open further than twice the RVE's diagonal")
    scale = float(voxel_m) / (1.0 - cut)
    per = (d ** 2 / np.maximum(s, 1e-12)[..., None]).mean(1) * scale        # <s mu_i^2> of every source
    m2, n = per.mean(0), len(per)
    err = per.std(0, ddof=1) / np.sqrt(n) if n > 1 else np.zeros(3)
    beta = 1.0 / (3.0 * m2)
    way = per.sum(1)
    mean = float(way.mean())
    return {"beta_1pm": beta.tolist(), "beta_se_1pm": (beta * err / m2).tolist(), "beta_mean_1pm": 1.0 / mean,
            "beta_mean_se_1pm": float(way.std(ddof=1) / np.sqrt(n) / mean ** 2) if n > 1 else 0.0,
            "mean_free_path_um": mean * 1e6, "cut_share": cut}


def radiation(labels, void_ids, voxel_m, sources=200, rays=500, should_stop=None):
    """Extinction coefficient beta [1/m] of the pore space along x, y and z by
    PuMA's ray casting (opaque solid, rays emitted from random pore sources,
    periodic domain); the coefficients from the rays' lengths by extinction()."""
    lab = np.asarray(labels)
    binary = np.where(np.isin(lab, void_ids), 0, 1).astype(np.uint8)
    t0 = time.time()
    # A fixed seed repeats the result (unseeded, one structure gave beta 1-4 % apart per direction from run to run);
    # numpy's global state is restored.
    state = np.random.get_state()
    np.random.seed(RADIATION_SEED)
    try:
        # (5.18.0) PuMA's rays on every core (raycast.py): the same sources and the same lengths to the last bit; PuMA
        # moves them on one core (170 s in the fibre insulation example)
        from . import raycast as RC
        idx = np.flatnonzero(binary == 0)                     # in PuMA's order, a third of the memory of its list
        if len(idx) > int(sources):
            idx = idx[np.random.choice(idx.shape[0], size=int(sources), replace=False)]
        loc = np.stack(np.unravel_index(idx, binary.shape), axis=1)
        dist = RC.lengths(binary != 0, loc, int(rays))
    finally:
        np.random.set_state(state)
    out = extinction(dist, rays, voxel_m, RC.reach(binary.shape))
    out.update({"seconds": time.time() - t0, "sources": int(len(loc)), "rays": int(rays)})
    d = np.sqrt((np.asarray(dist, float) ** 2).sum(1)) * float(voxel_m)
    hi = float(np.percentile(d, 99.5))
    hist, edges = np.histogram(d[d <= hi], bins=40)
    out["free_path"] = {"length_um": (0.5 * (edges[1:] + edges[:-1]) * 1e6).tolist(),
                        "probability": (hist / max(hist.sum(), 1)).tolist(), "mean_um": out["mean_free_path_um"]}
    return out


# =========================================================================
# multi-core tortuosity: PuMA's finite-volume diffusion
# =========================================================================
# PuMA's compute_continuum_tortuosity builds a matrix-free product from six
# np.roll copies of the field per iteration and runs scipy's CG with a Jacobi
# preconditioner - all on one core, and its iterations grow with the length of
# the box. Here PuMA makes the conductivity map (void 1, solid 0) and evaluates
# the effective coefficient and the flux; the linear system it states - every
# pore voxel in balance with its pore neighbours over a face of 1/2, the first
# and the last slice held at 0 and 1, periodic sides - is written for the pore
# voxels alone and solved by conjugate gradients with algebraic multigrid
# (5.18.0; amgsetup.py, mgsolve.py), every core at work, to a relative residual
# of 1e-7 (PuMA stops at 1e-5): a dozen or two iterations on any grid.
@njit(cache=True, parallel=True)
def _tort_number(void, ids, cnt):
    """The pore voxels between the held slices numbered in the grid's order; their number."""
    n0, n1, n2 = void.shape
    for i in prange(n0):
        c = 0
        if 0 < i and i < n0 - 1:
            for j in range(n1):
                for k in range(n2):
                    c += void[i, j, k]
        cnt[i + 1] = c
    for i in range(n0):
        cnt[i + 1] += cnt[i]
    for i in prange(n0):
        c = cnt[i]
        for j in range(n1):
            for k in range(n2):
                if 0 < i and i < n0 - 1 and void[i, j, k]:
                    ids[i, j, k] = c
                    c += 1
                else:
                    ids[i, j, k] = -1
    return cnt[n0]


@njit(cache=True, parallel=True)
def _tort_rows(void, ids, gp, gj, gx, b):
    """The rows of the pore voxels, at most seven entries each by rising column (from 7 * row on, gp[row + 1] of them), and
    the right-hand side (the last slice at 1)."""
    n0, n1, n2 = void.shape
    for i in prange(1, n0 - 1):
        col, val = np.empty(7, np.int64), np.empty(7)
        for j in range(n1):
            for k in range(n2):
                r = ids[i, j, k]
                if r < 0:
                    continue
                n = 0
                dg = 0.0
                rhs = 0.0
                for q in range(6):
                    x, y, z = i, j, k
                    if q == 0:
                        x = i - 1
                    elif q == 1:
                        x = i + 1
                    elif q == 2:
                        y = j - 1 if j > 0 else n1 - 1
                    elif q == 3:
                        y = j + 1 if j + 1 < n1 else 0
                    elif q == 4:
                        z = k - 1 if k > 0 else n2 - 1
                    else:
                        z = k + 1 if k + 1 < n2 else 0
                    if not void[x, y, z] or (x == i and y == j and z == k):
                        continue
                    dg += 0.5
                    c = ids[x, y, z]
                    if c < 0:
                        rhs += 0.5 if x == n0 - 1 else 0.0
                        continue
                    t = 0
                    while t < n and col[t] != c:
                        t += 1
                    if t == n:
                        col[n], val[n] = c, 0.0
                        n += 1
                    val[t] -= 0.5
                col[n], val[n] = r, dg if dg > 0.0 else 1.0           # a pore voxel on its own keeps its value
                n += 1
                for t in range(1, n):
                    c, v = col[t], val[t]
                    s = t - 1
                    while s >= 0 and col[s] > c:
                        col[s + 1], val[s + 1] = col[s], val[s]
                        s -= 1
                    col[s + 1], val[s + 1] = c, v
                gp[r + 1] = n
                b[r] = rhs
                for t in range(n):
                    gj[7 * r + t], gx[7 * r + t] = col[t], val[t]


def _held(void):
    """The pores joined with the first or the last slice along axis 0 (the other sides periodic), and the cluster number of
    every voxel (0: solid): a pore closed on both has no value of its own - its rows are singular."""
    from scipy import sparse
    from scipy.sparse.csgraph import connected_components
    from .. import voxops as VX
    lab, n = VX.label(void)
    pairs = [np.unique(np.stack([a.ravel(), b.ravel()], 1)[(a > 0).ravel() & (b > 0).ravel()], axis=0)
             for a, b in ((lab[:, 0], lab[:, -1]), (lab[:, :, 0], lab[:, :, -1]))]
    p = np.concatenate(pairs) if n else np.zeros((0, 2), int)
    _, c = connected_components(sparse.coo_matrix((np.ones(len(p)), (p[:, 0], p[:, 1])), (n + 1, n + 1)), directed=False)
    lab = VX.take((c + 1).astype(np.int32) * (np.arange(n + 1) > 0), lab)
    ok = np.zeros(int(c.max()) + 2, bool)
    ok[np.unique(lab[0])] = ok[np.unique(lab[-1])] = True
    ok[0] = False
    return VX.take(ok, lab), lab


def _tortuosity_parallel(ws, direction, tol, maxiter):
    """compute_continuum_tortuosity(ws, (0, 0), direction, side_bc="p") with the solve above. Returns
    (eta, keff, porosity, C) as PuMA does."""
    pm = require()
    from pumapy.physics_models.finite_volume.isotropic_conductivity import IsotropicConductivity
    from pumapy.material_properties.volume_fraction import compute_volume_fraction
    from pumapy.utilities.timer import Timer
    from scipy import sparse
    from . import tetfem as TF
    cond_map = pm.IsotropicConductivityMap()
    cond_map.add_material((0, 0), 1)                 # void k = 1, solid k = 0 (PuMA's map)
    cond_map.add_material((1, 32000), 0)
    s = IsotropicConductivity(ws, cond_map, direction, "p", None, tol, maxiter, "cg", True, True)
    s.error_check()
    s.log_input()
    t = Timer()
    s.initialize()
    s.initial_guess = None
    void = np.ascontiguousarray(s.cond > 0)          # the flow along its first axis
    n0 = void.shape[0]
    ramp = np.broadcast_to((np.arange(n0) / (n0 - 1.0)).reshape(-1, 1, 1), void.shape)
    T = np.zeros(void.shape)
    held, lab = _held(void)
    if not np.array_equal(held, void):
        # closed pores carry nothing and hold a constant: the mean of the first guess, as PuMA's iterations leave it
        shut = np.where(held, 0, lab)
        q = np.bincount(shut.ravel(), minlength=2)
        T += np.where(shut > 0, (np.bincount(shut.ravel(), ramp.ravel(), minlength=2) / np.maximum(q, 1))[shut], 0.0)
        void = held
    del held, lab
    ids = np.empty(void.shape, np.int32 if void.size < 2 ** 31 - 1 else np.int64)
    n = int(_tort_number(void, ids, np.zeros(n0 + 1, np.int64)))
    gp, b = np.zeros(n + 1, np.int64), np.zeros(n)
    gj, gx = np.empty(7 * n, ids.dtype), np.empty(7 * n)
    _tort_rows(void, ids, gp, gj, gx, b)
    keep = np.arange(7) < gp[1:, None]
    A = sparse.csr_matrix((gx.reshape(-1, 7)[keep], gj.reshape(-1, 7)[keep], np.cumsum(gp)), shape=(n, n))
    del gj, gx, keep
    print("Time to assemble matrices: ", t.elapsed())
    t.reset()
    print("Solving Ax=b using cg solver")
    T[-1] = 1.0                                      # PuMA holds the whole slice
    m = ids >= 0
    if n:
        rtol = min(max(float(tol), 1e-12), 1e-7)

        def show(it, res):
            sys.stdout.write(f"\rIteration: {it}, driving modified residual = {res:0.10f} --> target = {rtol:0.10f}")
        bn = float(np.linalg.norm(b))
        if bn > 0:
            x, it, res, ok, _ = TF._pcg(A, b, rtol, maxiter, show, None, x0=ramp[m].copy())
            show(it, res)
            if not ok:
                raise Exception("Convergence to tolerance not achieved.")
        else:
            x = np.zeros(n)                          # no pore meets the last slice: nothing flows
        T[m] = x
    print(" ... Done")
    del A, b, ids, m
    s.x = T.flatten("F")
    print("Time to solve: ", t.elapsed())
    s.compute_effective_coefficient()
    s.solve_time = t.elapsed()
    s.log_output()
    porosity = compute_volume_fraction(ws, (0, 0))
    eta = [porosity / k if k else 0 for k in s.keff]
    return eta, s.keff, porosity, s.T


# =========================================================================
# multi-core Stokes flow: PuMA's Q1-Q1 permeability, threaded
# =========================================================================
# PuMA's matrix-free permeability spends its time on one core in three places:
# a Python loop over every grid node that applies the periodic numbering
# (generate_mf_inds_and_preconditioner), the product - einsum over the fluid
# elements, then np.add.at to scatter the element rows - and scipy's MINRES.
# Here the node loop runs compiled (the same statements in the same order),
# the product computes the 32 rows of every fluid element in parallel and
# then gathers them per unknown, and MINRES is scipy's recurrence with fused
# threaded kernels. Element matrices, numbering, right-hand side, reduction and
# velocity reconstruction stay PuMA's.
#
# Since 5.18.0 MINRES is preconditioned (_StokesPrec) and stops on the relative residual. PuMA runs it without a
# preconditioner and stops on |r| <= tol |A| |x|, which a flow of large |x| meets long before it has converged: at
# tol 1e-6 its permeability was 0.03 % above that of the converged system on 32^3 voxels of a porous medium, 0.24 % on
# 72^3 (421 iterations; now 67, and the converged value to 1e-9), the off-diagonal terms by 4 - 10 % of themselves
# and more. The permeability along the force is taken from the stationary form of the flow.
@njit(cache=True)
def _perm_pbc(dof_map, last_s, last_r, last_c, top, left, front):
    """PuMA's periodic-numbering loop, compiled (it reads entries it updated
    earlier, so it stays sequential)."""
    for nms in range(dof_map.shape[0]):
        dof_map[nms] += ((1 - last_s[nms]) * (last_r[nms] * (-dof_map[nms] + dof_map[top[nms]])
                                             + last_c[nms] * (-dof_map[nms] + dof_map[left[nms]])
                                             + last_r[nms] * last_c[nms] * (dof_map[nms] - dof_map[left[nms]]))
                         + last_s[nms] * (-dof_map[nms] + dof_map[front[nms]]))


@njit(parallel=True, cache=True, fastmath=True)
def _stokes_rows(x, vn, pn, nv, Kt, Gt, G, Pm, tmp):
    """The 32 rows of every fluid element: tmp[e, :24] the momentum rows, tmp[e, 24:] the continuity rows (PuMA's two
    einsum pairs). vn, pn (elements, 8): the numbers of the element's nodes among the velocities (-1: no slip) and the
    pressures. Kt, Gt: the element matrices by columns."""
    ne = vn.shape[0]
    nc = min(256, max(ne, 1))
    for q in prange(nc):
        u, p = np.zeros(24), np.zeros(8)
        y, c = np.empty(24), np.empty(8)
        for e in range(q * ne // nc, (q + 1) * ne // nc):
            for a in range(8):
                v = np.int64(vn[e, a])
                for i in range(3):
                    u[3 * a + i] = x[3 * v + i] if v >= 0 else 0.0
                p[a] = x[nv + pn[e, a]]
            y[:] = 0.0
            for j in range(24):
                t = u[j]
                k = Kt[j]
                for a in range(24):
                    y[a] += k[a] * t
            for j in range(8):
                t = p[j]
                k = Gt[j]
                for a in range(24):
                    y[a] += k[a] * t
            c[:] = 0.0
            for j in range(24):
                t = u[j]
                k = G[j]
                for a in range(8):
                    c[a] += k[a] * t
            for j in range(8):
                t = p[j]
                k = Pm[j]
                for a in range(8):
                    c[a] -= k[a] * t
            for a in range(24):
                tmp[e, a] = y[a]
            for a in range(8):
                tmp[e, 24 + a] = c[a]


@njit(parallel=True, cache=True)
def _stokes_gather(tmp, vp, vi, pp, pi, y):
    """y = the element rows that belong to each unknown (np.add.at, gathered)."""
    nn = vp.shape[0] - 1
    for v in prange(nn):
        a = b = c = 0.0
        for q in range(vp[v], vp[v + 1]):
            e, k = vi[q] >> 3, 3 * (vi[q] & 7)
            a += tmp[e, k]
            b += tmp[e, k + 1]
            c += tmp[e, k + 2]
        y[3 * v], y[3 * v + 1], y[3 * v + 2] = a, b, c
    for d in prange(pp.shape[0] - 1):
        a = 0.0
        for q in range(pp[d], pp[d + 1]):
            a += tmp[pi[q] >> 3, 24 + (pi[q] & 7)]
        y[3 * nn + d] = a


@njit(cache=True)
def _stokes_incidence(node, n):
    """For each node (0 .. n - 1) the elements it is a corner of, as element * 8 + corner (rising)."""
    ptr = np.zeros(n + 1, np.int64)
    for e in range(node.shape[0]):
        for a in range(8):
            if node[e, a] >= 0:
                ptr[node[e, a] + 1] += 1
    for d in range(n):
        ptr[d + 1] += ptr[d]
    at = ptr[:-1].copy()
    inc = np.empty(ptr[n], np.int64)
    for e in range(node.shape[0]):
        for a in range(8):
            v = node[e, a]
            if v >= 0:
                inc[at[v]] = 8 * e + a
                at[v] += 1
    return ptr, inc


class _StokesOperator:
    """PuMA's matrix-free Stokes product, parallel; matvec_into(x, y). x: the velocities (three a node), then the
    pressures."""

    def __init__(self, el_v, el_p, of, K, G, Pm, n):
        el_v, el_p, of = np.asarray(el_v), np.asarray(el_p), np.asarray(of, bool)
        self.nv = int(el_p.min()) if el_p.size else int(n)             # the pressures follow the velocities
        self.vn = np.ascontiguousarray(np.where(of[::3], el_v[::3].astype(np.int64) // 3, -1).T, np.int32)
        self.pn = np.ascontiguousarray((el_p.astype(np.int64) - self.nv).T, np.int32)
        self.K, self.G, self.Pm = (np.ascontiguousarray(a, dtype=np.float64) for a in (K, G, Pm))
        self.Kt, self.Gt = np.ascontiguousarray(self.K.T), np.ascontiguousarray(self.G.T)
        self.vp, self.vi = _stokes_incidence(self.vn, self.nv // 3)
        self.pp, self.pi = _stokes_incidence(self.pn, int(n) - self.nv)
        self.tmp = np.empty((self.vn.shape[0], 32))
        self.shape = (int(n), int(n))

    def matvec_into(self, x, y):
        _stokes_rows(x, self.vn, self.pn, self.nv, self.Kt, self.Gt, self.G, self.Pm, self.tmp)
        _stokes_gather(self.tmp, self.vp, self.vi, self.pp, self.pi, y)

    def matvec(self, x):
        y = np.empty(self.shape[0])
        self.matvec_into(np.ascontiguousarray(np.ravel(x), dtype=np.float64), y)
        return y


# the corners of an element along its edges from each corner (PuMA's order of the eight)
_CORNER_NB = np.array([[1, 3, 4], [0, 2, 5], [1, 3, 6], [2, 0, 7], [5, 7, 0], [4, 6, 1], [5, 7, 2], [6, 4, 3]], np.int64)


@njit(cache=True, parallel=True)
def _stokes_scalar(ptr, inc, vn, Kb, edge, gp, gj, gx):
    """The rows of the scalar operator Kb (8 x 8, summed over the fluid elements) on the nodes with a velocity: their
    lengths into gp[v + 1] (gj empty), or the entries by rising column from gp[v] on."""
    fill = gj.shape[0] > 0
    for q in prange(edge.shape[0] - 1):
        col, val = np.empty(32, np.int64), np.empty(32)
        for v in range(edge[q], edge[q + 1]):
            n = 0
            for s in range(ptr[v], ptr[v + 1]):
                e, a = inc[s] >> 3, inc[s] & 7
                for b in range(8):
                    w = np.int64(vn[e, b])
                    if w < 0:
                        continue
                    t = 0
                    while t < n and col[t] != w:
                        t += 1
                    if t == n:
                        col[n], val[n] = w, 0.0
                        n += 1
                    val[t] += Kb[a, b]
            if not fill:
                gp[v + 1] = n
                continue
            for t in range(1, n):
                c, x = col[t], val[t]
                r = t - 1
                while r >= 0 and col[r] > c:
                    col[r + 1], val[r + 1] = col[r], val[r]
                    r -= 1
                col[r + 1], val[r + 1] = c, x
            for t in range(n):
                gj[gp[v] + t], gx[gp[v] + t] = col[t], val[t]


@njit(cache=True, parallel=True)
def _stokes_pressure(ptr, inc, vn, pn, alpha, mob, gp, gj, gx, mass):
    """The pressure's Laplacian on the edges of the fluid elements: along an edge the stabilisation alpha and the
    mobility mob of a node that has a velocity, the mean of its two ends (rows of at most 7 entries, by rising column);
    mass: the pressure's lumped mass."""
    for d in prange(ptr.shape[0] - 1):
        col, val = np.empty(8, np.int64), np.zeros(8)
        col[0] = d
        n = 1
        m = 0.0
        for s in range(ptr[d], ptr[d + 1]):
            e, b = inc[s] >> 3, inc[s] & 7
            m += 0.125
            for r in range(3):
                c = _CORNER_NB[b, r]
                w = np.int64(pn[e, c])
                g = 0.25 * (alpha + 0.5 * mob * ((1.0 if vn[e, b] >= 0 else 0.0) + (1.0 if vn[e, c] >= 0 else 0.0)))
                t = 0
                while t < n and col[t] != w:
                    t += 1
                if t == n:
                    col[n], val[n] = w, 0.0
                    n += 1
                val[t] -= g
                val[0] += g * (1.0 + 1e-9)
        mass[d] = m
        for t in range(1, n):
            c, x = col[t], val[t]
            r = t - 1
            while r >= 0 and col[r] > c:
                col[r + 1], val[r + 1] = col[r], val[r]
                r -= 1
            col[r + 1], val[r + 1] = c, x
        gp[d + 1] = n
        for t in range(n):
            gj[7 * d + t], gx[7 * d + t] = col[t], val[t]


class _StokesPrec:
    """The block-diagonal preconditioner of PuMA's Stokes system (5.18.0), which PuMA solves without one:

    * velocities: a V-cycle of algebraic multigrid on the mean of the viscous operator's three diagonal blocks, each
      component on its own (Korn's inequality bounds the operator by it);
    * pressures: the inverse of twice the lumped mass - the Schur complement of the viscous stress 2 mu eps(v) in the open
      pore - and a V-cycle on the Laplacian of its stabilisation and of the velocities' mobility, which it is where the
      walls hold the flow (the preconditioner of Cahouet and Chabard for a Stokes flow with friction, Int. J. Numer.
      Methods Fluids 8 (1988) 869-895, doi:10.1002/fld.1650080802).

    The number of iterations then grows little with the grid."""

    def __init__(self, A):
        from scipy import sparse
        from . import amgsetup as AS
        from . import femkern as FK
        from . import mgsolve as MG
        nv = A.nv
        nn, np_ = nv // 3, A.shape[0] - nv
        kb = A.K.reshape(8, 3, 8, 3)
        Kb = np.ascontiguousarray((kb[:, 0, :, 0] + kb[:, 1, :, 1] + kb[:, 2, :, 2]) / 3.0)
        edge = FK.chunks(nn)
        gp = np.zeros(nn + 1, np.int64)
        _stokes_scalar(A.vp, A.vi, A.vn, Kb, edge, gp, np.zeros(0, np.int32), np.zeros(0))
        gp = np.cumsum(gp)
        gj, gx = np.empty(int(gp[-1]), np.int32), np.empty(int(gp[-1]))
        if gp[-1]:
            _stokes_scalar(A.vp, A.vi, A.vn, Kb, edge, gp, gj, gx)
            L = sparse.csr_matrix((gx, gj, gp), shape=(nn, nn))
            self.mv = MG.Multigrid(AS.hierarchy(L, max_coarse=400), degree=3)
            del L
        del gj, gx
        gp = np.zeros(np_ + 1, np.int64)
        gj, gx, mass = np.empty(7 * np_, np.int32), np.empty(7 * np_), np.empty(np_)
        _stokes_pressure(A.pp, A.pi, A.vn, A.pn, 3.0 * float(A.Pm[0, 0]), 1.0 / (8.0 * float(Kb[0, 0])), gp, gj, gx, mass)
        keep = np.arange(7) < gp[1:, None]
        L = sparse.csr_matrix((gx.reshape(-1, 7)[keep], gj.reshape(-1, 7)[keep], np.cumsum(gp)), shape=(np_, np_))
        self.mp = MG.Multigrid(AS.hierarchy(L, max_coarse=400), degree=2)
        self.im = 2.0 / np.maximum(mass, 1e-12)
        self.nv = nv

    def __call__(self, y, z):
        nv = self.nv
        if nv:
            self.mv.apply(y[:nv].reshape(-1, 3), z[:nv].reshape(-1, 3))
        self.mp.apply(y[nv:].reshape(-1, 1), z[nv:].reshape(-1, 1))
        z[nv:] += self.im * y[nv:]


_STOKES_CLS = None


def _stokes_class():
    global _STOKES_CLS
    if _STOKES_CLS is not None:
        return _STOKES_CLS
    from pumapy.physics_models.finite_element.fe_permeability import Permeability
    from scipy.sparse import diags

    class StokesParallel(Permeability):
        def generate_mf_inds_and_preconditioner(self):
            # PuMA 3.2.2's method; only the node loop is compiled (_perm_pbc)
            nodes_n = (self.len_x + 1) * (self.len_y + 1) * (self.len_z + 1)
            slice_n = (self.len_x + 1) * (self.len_y + 1)
            ns = np.arange(1, nodes_n + 1, dtype=int)
            slices = ((ns - 1) / ((self.len_x + 1) * (self.len_y + 1)) + 1).astype(int)
            cs = (((ns - (slices - 1) * slice_n - 1) / (self.len_y + 1)) + 1).astype(int)
            rs = (ns - (slices - 1) * slice_n - (cs - 1) * (self.len_y + 1)).astype(int)
            flag_lastcols = (cs // (self.len_x + 1) == 1)
            flag_lastrows = (rs // (self.len_y + 1) == 1)
            flag_lastslices = (slices // (self.len_z + 1) == 1)
            flag_firstcols = cs == 1
            flag_firstrows = rs == 1
            flag_firstslices = slices == 1
            reps = ns - (slices - 1) * slice_n - cs + (slices - 1) * self.nel + flag_lastslices * ((1 - slices) * self.nel)
            el_se_back = (reps - flag_lastrows * self.len_y + flag_lastcols * (-self.len_x * (self.len_y + 1) + cs - 1) + 1).astype(int)
            el_ne_back = (reps + flag_firstrows * self.len_y + flag_lastcols * (-self.nel)).astype(int)
            el_nw_back = (reps - self.len_y + flag_firstrows * self.len_y + flag_firstcols * self.nel).astype(int)
            el_sw_back = (reps - self.len_y + flag_firstcols * self.nel + flag_lastrows * (-self.len_y) + 1).astype(int)
            reps = flag_firstslices * self.nels + flag_lastslices * self.nels
            del cs, rs, flag_firstcols, flag_firstrows, flag_firstslices
            el_se_front = el_se_back - self.nel + reps
            el_ne_front = el_ne_back - self.nel + reps
            el_nw_front = el_nw_back - self.nel + reps
            el_sw_front = el_sw_back - self.nel + reps
            elem_se_back_ms = el_se_back - 1
            elem_ne_back_ms = el_ne_back - 1
            elem_nw_back_ms = el_nw_back - 1
            elem_sw_back_ms = el_sw_back - 1
            elem_se_front_ms = el_se_front - 1
            elem_ne_front_ms = el_ne_front - 1
            elem_nw_front_ms = el_nw_front - 1
            elem_sw_front_ms = el_sw_front - 1
            mat_map = self.ws.matrix.swapaxes(1, 0).ravel(order='F') > 0
            flag_one_fluid = - (mat_map[elem_se_front_ms] * mat_map[elem_ne_front_ms] * mat_map[elem_nw_front_ms] *
                                mat_map[elem_sw_front_ms] * mat_map[elem_se_back_ms] * mat_map[elem_ne_back_ms] *
                                mat_map[elem_nw_back_ms] * mat_map[elem_sw_back_ms] - 1)
            flag_one_solid = (mat_map[elem_se_front_ms] + mat_map[elem_ne_front_ms] + mat_map[elem_nw_front_ms] +
                              mat_map[elem_sw_front_ms] + mat_map[elem_se_back_ms] + mat_map[elem_ne_back_ms] +
                              mat_map[elem_nw_back_ms] + mat_map[elem_sw_back_ms]) > 0
            flag_only_fluid = (mat_map[elem_se_front_ms] + mat_map[elem_ne_front_ms] + mat_map[elem_nw_front_ms] +
                               mat_map[elem_sw_front_ms] + mat_map[elem_se_back_ms] + mat_map[elem_ne_back_ms] +
                               mat_map[elem_nw_back_ms] + mat_map[elem_sw_back_ms]) == 0
            del reps, elem_ne_back_ms, elem_nw_back_ms, elem_sw_back_ms, elem_se_front_ms, elem_ne_front_ms, \
                elem_nw_front_ms, elem_sw_front_ms
            vel_nodes_n = np.cumsum(flag_only_fluid * (1 - flag_lastrows) * (1 - flag_lastcols) * (1 - flag_lastslices))
            dof_map = flag_only_fluid * vel_nodes_n + flag_one_fluid * flag_one_solid * \
                (nodes_n + np.cumsum(flag_one_solid * flag_one_fluid * (1 - flag_lastrows) * (1 - flag_lastcols) *
                                     (1 - flag_lastslices)))
            top_nodes = flag_lastrows * (ns - self.len_y) + (1 - flag_lastrows) - 1
            left_nodes = flag_lastcols * (ns - self.len_x * (self.len_y + 1)) + (1 - flag_lastcols) - 1
            front_nodes = flag_lastslices * (ns - (slices - 1) * slice_n) + (1 - flag_lastslices) - 1
            fluid_el_n = np.cumsum((mat_map[elem_se_back_ms] == 0) * (1 - flag_lastrows) * (1 - flag_lastcols) *
                                   (1 - flag_lastslices))
            v_fluid_tmp = np.zeros(nodes_n, dtype=int)
            np.add.at(v_fluid_tmp, fluid_el_n * (mat_map[elem_se_back_ms] == 0) + (mat_map[elem_se_back_ms] != 0) - 1,
                      ((mat_map[elem_se_back_ms] == 0) * el_se_back) * (1 - flag_lastrows) * (1 - flag_lastcols) *
                      (1 - flag_lastslices))
            dof_map = np.ascontiguousarray(dof_map, dtype=np.int64)
            _perm_pbc(dof_map, flag_lastslices.astype(np.int64), flag_lastrows.astype(np.int64),
                      flag_lastcols.astype(np.int64), np.ascontiguousarray(top_nodes, dtype=np.int64),
                      np.ascontiguousarray(left_nodes, dtype=np.int64), np.ascontiguousarray(front_nodes, dtype=np.int64))
            del top_nodes, left_nodes, front_nodes, slices, mat_map, flag_one_fluid, flag_one_solid, flag_only_fluid
            nms = ns - 1
            dof_map[nms] += (dof_map[nms] > vel_nodes_n[-1]) * (vel_nodes_n[-1] - nodes_n)
            self.v_fluid = np.zeros(fluid_el_n[-1], dtype=int)
            np.add.at(self.v_fluid, (ns <= fluid_el_n[-1]) * ns + (ns > fluid_el_n[-1]) - 1,
                      v_fluid_tmp[nms] * (ns <= fluid_el_n[-1]))
            v_nodes_n = vel_nodes_n[-1]
            del vel_nodes_n, nms, ns, fluid_el_n, v_fluid_tmp
            dofs = np.zeros((8, self.v_fluid.shape[0]), dtype=np.int64)
            dofs[0] = ((self.v_fluid - 1) % self.nel + (((self.v_fluid - 1) % self.nel) // self.len_y) +
                       ((self.v_fluid - 1) // self.nel) * (self.len_x + 1) * (self.len_y + 1)) + 2
            dofs[1] = dofs[0] + self.len_y + 1
            dofs[2] = dofs[1] - 1
            dofs[3] = dofs[2] - (self.len_y + 1)
            dofs[4] = dofs[3] + (self.len_x + 1) * (self.len_y + 1) + 1
            dofs[5] = dofs[4] + self.len_y + 1
            dofs[6] = dofs[5] - 1
            dofs[7] = dofs[6] - (self.len_y + 1)
            dofs = dof_map[dofs - 1]
            self.el_dof_p = (3 * v_nodes_n + dofs - 1).astype(np.uint32)
            self.el_dof_v = np.swapaxes(np.expand_dims(v_nodes_n >= dofs[np.arange(8)], axis=2) *
                                        (np.expand_dims(dofs[np.arange(8)], axis=2) * 3 - 4 +
                                         np.tile(np.arange(1, 4), (self.v_fluid.shape[0], 1))), 2, 1)
            self.el_dof_v = self.el_dof_v.reshape(24, self.v_fluid.shape[0]).astype(np.uint32)
            self.only_fluid = np.repeat(v_nodes_n >= dofs, 3, axis=0).astype(bool)
            if self.preconditioner:
                self.M = np.zeros(self.reduce.shape[0])
                inds = np.arange(8)
                np.add.at(self.M, 3 * v_nodes_n + dofs[inds] - 1, -np.expand_dims(self.p[inds, inds], axis=1))
                np.add.at(self.M, self.el_dof_v, np.einsum('i, jk -> jik', self.k[inds[:3], inds[:3]],
                                                           v_nodes_n >= dofs[np.arange(8)]).reshape(24, self.v_fluid.shape[0]))
                self.M = diags(1. / self.M, 0).tocsr()

        def assemble_Amatrix(self):
            print("Creating A matrix ... ", flush=True, end='')
            self.Amat = _StokesOperator(self.el_dof_v, self.el_dof_p, self.only_fluid, self.k, self.g, self.p,
                                        self.reduce.shape[0])
            print("Done")

        def solve(self):
            # Permeability.solve, with PropertySolver.solve's MINRES on all cores
            self.x_full = np.zeros(4 * self.nels, dtype=float)
            self.del_matrices = False
            prec = _StokesPrec(self.Amat)
            for d in self.direction:
                print(f"Running {d} direction")
                self.assemble_bvector(d)
                b = np.ascontiguousarray(np.asarray(self.bvec.todense(), dtype=float).ravel())
                print("Solving Ax=b using minres solver")
                got = None
                from . import gpu_krylov as GK
                if GK.wanted(b.size):                         # on the GPU (5.18.0)
                    tol = self.tolerance

                    def show(it, res):
                        sys.stdout.write(f"\rIteration: {it}, driving either residual ({res:0.3e}, {res:0.3e}) "
                                         f"--> target = {tol:0.3e}")
                    got = GK.minres_stokes(self.Amat, prec, b, tol, self.maxiter, show)
                if got is not None:
                    self.x, info = got[0], 0 if got[2] <= self.tolerance else self.maxiter
                else:
                    self.x, info = _minres_parallel(self.Amat.matvec_into, b, self.tolerance, self.maxiter, None, 0.0,
                                                    stop="relres", prec=prec)
                self.device = GK.where() if got is not None else "on the CPU" + (f" (not on the GPU: {GK.why()})"
                                                                                 if GK.why() else "")
                if info > 0:
                    raise Exception("Convergence to tolerance not achieved.")
                print(" ... Done")
                self.x_full[self.reduce] = self.x
                self.compute_effective_coefficient(d)
                # the flow along the force is b.x (the force of a node is 1); 2 b.x - x.A x is the same at the solution and
                # stationary there, so that its error is the square of the field's
                k = "xyz".index(d)
                self.keff[k, k] = 2.0 * float(b @ self.x) - float(self.x @ self.Amat.matvec(self.x))
            self.keff = (self.keff * self.voxlength ** 2) / self.nels
            print(f'\nEffective permeability tensor: \n{self.keff}')

    _STOKES_CLS = StokesParallel
    return _STOKES_CLS


def stokes_system(solid, direction):
    """(operator, preconditioner, right-hand side) of PuMA's Stokes flow through the voxels that are 0 (the check of the
    GPU kernels, gpu_krylov)."""
    with _tapped():
        s = _stokes_class()(_workspace(np.asarray(solid, np.uint16), 1.0), (1, 1), direction, 1e-6, 1000, "minres", True, True,
                            False, True)
        s.error_check()
        s.create_element_matrices()
        s.initialize()
        s.assemble_Amatrix()
        s.assemble_bvector(direction)
    return s.Amat, _StokesPrec(s.Amat), np.ascontiguousarray(np.asarray(s.bvec.todense(), dtype=float).ravel())


def _permeability_parallel(ws, direction, tol, maxiter):
    """compute_permeability(ws, (1, 1), direction, tol, maxiter, "minres",
    matrix_free=True, output_fields=True) on all cores."""
    solver = _stokes_class()(ws, (1, 1), direction, tol, maxiter, "minres", True, True, False, True)
    solver.error_check()
    solver.log_input()
    solver.compute()
    solver.log_output()
    return solver.keff, (solver.ux, solver.uy, solver.uz), _node_velocity(solver)


def _node_velocity(solver):
    """The velocity at the corners of the voxels (nx, ny, nz, 3), float32: node (i, j, k) is the corner between the voxels
    i - 1 and i, periodic. The flow of the elements is trilinear between their eight nodes and zero at every node that
    touches the solid; PuMA's field is its mean in every voxel (reconstruct_velocity) (5.19.0: faceflow.faces)."""
    nx, ny, nz = solver.len_y, solver.len_x, solver.len_z                  # PuMA's rows run along x, its columns along y
    e = np.asarray(solver.v_fluid, np.int64) - 1
    x, y, z = (e % solver.nel) % nx, (e % solver.nel) // nx, e // solver.nel
    out = np.zeros((nx, ny, nz, 3), np.float32)
    scale = solver.voxlength ** 2
    # the elements' corners in the order of the solver's node map, and its components: (y, -x, z)
    for a, (dx, dy, dz) in enumerate(((1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 0), (1, 0, 1), (1, 1, 1), (0, 1, 1), (0, 0, 1))):
        i, j, k = (x + dx) % nx, (y + dy) % ny, (z + dz) % nz
        for q, (c, sg) in enumerate(((1, -1.0), (0, 1.0), (2, 1.0))):
            out[i, j, k, q] = sg * scale * solver.x[solver.el_dof_v[3 * a + c]] * solver.only_fluid[3 * a + c]
    return out
