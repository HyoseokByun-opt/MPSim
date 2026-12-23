"""The multigrid solves of the tetrahedral FEM, of the Stokes flow and of the diffusion on an NVIDIA GPU (5.18.0).

The conduction and elasticity of the body-fitted mesh (tetfem, tetelast), PuMA's Stokes flow and its continuum tortuosity
are solved with a smoothed-aggregation hierarchy (amgsetup.py), cycled on all cores of the CPU (mgsolve.py). The same
algorithm here in Taichi kernels, which are compiled for an NVIDIA GPU (CUDA) or for the CPU:

* the hierarchy is built on the CPU and copied to the card; the cycle - Chebyshev smoothing, restriction, the dense
  inverse of the coarsest level, prolongation - works in single precision: it steers the iterations;
* conjugate gradients for a block of right-hand sides (mgsolve.pcg), and preconditioned MINRES for the Stokes system
  (puma_backend._minres_parallel with _StokesPrec), in double precision with the operator in double precision: the
  solution, the residual and the stopping test are the CPU solver's.

Before the first use in a process the kernels solve a small elastic, a small conduction and a small Stokes problem, whose
solutions must be the CPU's within CHECK_TOL (self_check); a failure leaves the CPU for the process. The memory is
reserved in the GPU ledger of the solves (amr_fv._GpuSlot), and a system that does not fit the memory free is solved on the
CPU; `why()` says so. A system of fewer than GPU_MIN values stays on the CPU, which solves it before Taichi has started.

MPSIM_KRYLOV_GPU: "auto" (the GPU when one answers), "off" (the CPU), "cpu" (these kernels on the CPU - the self-test on a
computer without a GPU).
"""
# (no "from __future__ import annotations": Taichi reads the kernels' type annotations as objects)
import math
import os
import time

import numpy as np

GPU_MIN = 3_000_000             # unknowns times right-hand sides
CHECK_TOL = 1e-8
KMAX = 8                        # right-hand sides of one solve at most

_STATE = {"checked": None, "why": "", "kern": None, "started": False, "busy": False}


def _mode():
    m = (os.environ.get("MPSIM_KRYLOV_GPU") or "auto").strip().lower()
    return m if m in ("auto", "off", "cpu") else "auto"


def why():
    """Why the last solve meant for the GPU ran on the CPU ("" when none did)."""
    return _STATE["why"]


def wanted(nval):
    """Whether a system of nval unknowns x right-hand sides goes to these kernels (nothing is started)."""
    mode = _mode()
    if mode == "off" or _STATE["busy"]:                      # busy: the check's CPU answers
        return False
    if mode != "cpu":
        if nval < GPU_MIN:
            return False
        from . import suspension as SU
        if SU.cuda_device_count() <= 0:
            return False
    if _STATE["checked"] is False:
        if "memory" not in _STATE["why"].lower():
            return False
        _STATE["checked"] = None
    return True


def where():
    return "with the Taichi kernels on the CPU" if _mode() == "cpu" else "on the GPU"


def _start():
    from . import suspension as SU
    was = SU._TI.get("arch")
    try:
        got = SU.init_backend("cpu" if _mode() == "cpu" else "auto", None)
    except Exception as e:                                             # noqa: BLE001
        _STATE["why"] = f"Taichi did not start: {e}"
        return None
    if _mode() != "cpu" and got != "cuda":
        _STATE["why"] = "no NVIDIA GPU with CUDA found"
        return None
    if was is None:
        _STATE["started"] = True
    prog = SU._TI.get("starts", 0)
    if _STATE["kern"] is None or _STATE["kern"]["prog"] != prog:
        _STATE["kern"] = _kernels()
        _STATE["kern"]["prog"] = prog
    return got


def _finish():
    """Gives the Taichi program back when this module started it (gpu_morph._finish)."""
    if _STATE["started"]:
        from .. import gpu_pack as GP
        from . import suspension as SU
        try:
            if SU._TI.get("arch") == "cuda":
                GP.release()
            else:
                SU.release()
        except Exception:                                              # noqa: BLE001
            pass
        _STATE["started"] = False
        _STATE["kern"] = None


def _kernels():
    import taichi as ti
    i1 = ti.types.ndarray(dtype=ti.i32, ndim=1)
    i2 = ti.types.ndarray(dtype=ti.i32, ndim=2)
    d2, d3, d1 = (ti.types.ndarray(dtype=ti.f64, ndim=n) for n in (2, 3, 1))
    s2, s3, s1 = (ti.types.ndarray(dtype=ti.f32, ndim=n) for n in (2, 3, 1))
    vec = ti.types.vector(KMAX, ti.f64)

    # ---- the cycle, in single precision. mode: Y = A X (0), B - A X (1), Y + A X (2)
    @ti.kernel
    def product_s(ptr: i1, idx: i1, dat: s3, X: s2, B: s2, Y: s2, mode: ti.i32):
        nb, br, bc, k = ptr.shape[0] - 1, dat.shape[1], dat.shape[2], X.shape[1]
        for i, r, c in ti.ndrange(nb, br, k):
            s = ti.cast(0.0, ti.f32)
            for p in range(ptr[i], ptr[i + 1]):
                j = idx[p] * bc
                for t in range(bc):
                    s += dat[p, r, t] * X[j + t, c]
            q = i * br + r
            if mode == 0:
                Y[q, c] = s
            elif mode == 1:
                Y[q, c] = B[q, c] - s
            else:
                Y[q, c] += s

    @ti.kernel
    def cheb(X: s2, D: s2, R: s2, dinv: s1, a: ti.f32, b: ti.f32, first: ti.i32):
        """D = a D + b dinv R; X += D (first: X = D)."""
        for i, c in ti.ndrange(X.shape[0], X.shape[1]):
            d = b * dinv[i] * R[i, c]
            if a != 0.0:
                d += a * D[i, c]
            D[i, c] = d
            X[i, c] = d if first != 0 else X[i, c] + d

    @ti.kernel
    def copy_s(A: s2, B: s2):
        for i, c in ti.ndrange(A.shape[0], A.shape[1]):
            B[i, c] = A[i, c]

    @ti.kernel
    def dense(M: s2, B: s2, X: s2):
        for i, c in ti.ndrange(X.shape[0], X.shape[1]):
            s = ti.cast(0.0, ti.f32)
            for j in range(M.shape[1]):
                s += M[i, j] * B[j, c]
            X[i, c] = s

    @ti.kernel
    def down(A: d2, B: s2):
        for i, c in ti.ndrange(A.shape[0], A.shape[1]):
            B[i, c] = ti.cast(A[i, c], ti.f32)

    @ti.kernel
    def up(A: s2, B: d2):
        for i, c in ti.ndrange(A.shape[0], A.shape[1]):
            B[i, c] = ti.cast(A[i, c], ti.f64)

    # ---- conjugate gradients, in double precision
    @ti.kernel
    def product_d(ptr: i1, idx: i1, dat: d3, X: d2, B: d2, Y: d2, mode: ti.i32):
        nb, br, bc, k = ptr.shape[0] - 1, dat.shape[1], dat.shape[2], X.shape[1]
        for i, r, c in ti.ndrange(nb, br, k):
            s = 0.0
            for p in range(ptr[i], ptr[i + 1]):
                j = idx[p] * bc
                for t in range(bc):
                    s += dat[p, r, t] * X[j + t, c]
            q = i * br + r
            Y[q, c] = s if mode == 0 else B[q, c] - s

    @ti.kernel
    def dot(A: d2, B: d2, c: ti.i32) -> ti.f64:
        s = 0.0
        for i in range(A.shape[0]):
            s += A[i, c] * B[i, c]
        return s

    @ti.kernel
    def dot_z(A: d2, Z: s2, c: ti.i32) -> ti.f64:
        s = 0.0
        for i in range(A.shape[0]):
            s += A[i, c] * ti.cast(Z[i, c], ti.f64)
        return s

    @ti.kernel
    def advance(X: d2, R: d2, P: d2, Q: d2, a: vec):
        """X += a P; R -= a Q (a per column)."""
        for i, c in ti.ndrange(X.shape[0], X.shape[1]):
            X[i, c] += a[c] * P[i, c]
            R[i, c] -= a[c] * Q[i, c]

    @ti.kernel
    def direction(P: d2, Z: s2, b: vec):
        """P = Z + b P."""
        for i, c in ti.ndrange(P.shape[0], P.shape[1]):
            P[i, c] = ti.cast(Z[i, c], ti.f64) + b[c] * P[i, c]

    # ---- MINRES: vectors as columns of one array (n, 1)
    @ti.kernel
    def scale(A: d2, f: ti.f64, B: d2):
        for i in range(A.shape[0]):
            B[i, 0] = f * A[i, 0]

    @ti.kernel
    def less(Y: d2, f: ti.f64, A: d2):
        for i in range(Y.shape[0]):
            Y[i, 0] -= f * A[i, 0]

    @ti.kernel
    def update(V: d2, W1: d2, W2: d2, W: d2, X: d2, e: ti.f64, d: ti.f64, g: ti.f64, phi: ti.f64):
        for i in range(V.shape[0]):
            w = (V[i, 0] - e * W1[i, 0] - d * W2[i, 0]) * g
            W[i, 0] = w
            X[i, 0] += phi * w

    # ---- the Stokes product (puma_backend._stokes_rows, _stokes_gather)
    @ti.kernel
    def rows(x: d2, vn: i2, pn: i2, nv: ti.i32, K: d2, G: d2, Pm: d2, tmp: d2):
        for e in range(vn.shape[0]):
            u = ti.Vector.zero(ti.f64, 24)
            p = ti.Vector.zero(ti.f64, 8)
            for a in range(8):
                v = vn[e, a]
                if v >= 0:
                    for i in range(3):
                        u[3 * a + i] = x[3 * v + i, 0]
                p[a] = x[nv + pn[e, a], 0]
            for a in range(24):
                s = 0.0
                for j in range(24):
                    s += K[a, j] * u[j]
                for j in range(8):
                    s += G[a, j] * p[j]
                tmp[e, a] = s
            for b in range(8):
                s = 0.0
                for j in range(24):
                    s += G[j, b] * u[j]
                for j in range(8):
                    s -= Pm[b, j] * p[j]
                tmp[e, 24 + b] = s

    @ti.kernel
    def gather(tmp: d2, vp: i1, vi: i1, pp: i1, pi: i1, y: d2):
        nn = vp.shape[0] - 1
        for v in range(nn):
            s = ti.Vector([0.0, 0.0, 0.0], ti.f64)
            for q in range(vp[v], vp[v + 1]):
                e, k = vi[q] // 8, 3 * (vi[q] % 8)
                for i in ti.static(range(3)):
                    s[i] += tmp[e, k + i]
            for i in ti.static(range(3)):
                y[3 * v + i, 0] = s[i]
        for d in range(pp.shape[0] - 1):
            t = 0.0
            for q in range(pp[d], pp[d + 1]):
                t += tmp[pi[q] // 8, 24 + pi[q] % 8]
            y[3 * nn + d, 0] = t

    @ti.kernel
    def to_blocks(y: d2, nn: ti.i32, U: s2, P: s2):
        """The velocities of y as (nn, 3), its pressures as (np, 1), in single precision."""
        for v, i in ti.ndrange(nn, 3):
            U[v, i] = ti.cast(y[3 * v + i, 0], ti.f32)
        for d in range(P.shape[0]):
            P[d, 0] = ti.cast(y[3 * nn + d, 0], ti.f32)

    @ti.kernel
    def from_blocks(U: s2, P: s2, im: d1, y: d2, nn: ti.i32, z: d2):
        """z = (U, P + im y) - the pressures with twice their inverse mass (_StokesPrec)."""
        for v, i in ti.ndrange(nn, 3):
            z[3 * v + i, 0] = ti.cast(U[v, i], ti.f64)
        for d in range(P.shape[0]):
            z[3 * nn + d, 0] = ti.cast(P[d, 0], ti.f64) + im[d] * y[3 * nn + d, 0]

    return {"product_s": product_s, "cheb": cheb, "copy_s": copy_s, "dense": dense, "down": down, "up": up,
            "product_d": product_d, "dot": dot, "dot_z": dot_z, "advance": advance, "direction": direction, "scale": scale,
            "less": less, "update": update, "rows": rows, "gather": gather, "to_blocks": to_blocks,
            "from_blocks": from_blocks}


def _put(a, dtype):
    import taichi as ti
    a = np.ascontiguousarray(a)
    nd = ti.ndarray(dtype, a.shape)
    nd.from_numpy(a.astype({ti.f32: np.float32, ti.f64: np.float64, ti.i32: np.int32}[dtype], copy=False))
    return nd


def _new(dtype, shape):
    import taichi as ti
    a = ti.ndarray(dtype, shape)
    a.fill(0)
    return a


class _Cycle:
    """A hierarchy of mgsolve.Multigrid on the device, for blocks of k vectors."""

    def __init__(self, K, M, k):
        import taichi as ti
        self.K, self.degree, self.lv = K, M.degree, []
        for q, lv in enumerate(M.lv):
            n = lv["n"]
            d = {"n": n, "x": _new(ti.f32, (n, k)), "b": _new(ti.f32, (n, k))}
            if "pinv" in lv:
                d["pinv"] = _put(lv["pinv"], ti.f32)
            else:
                for nm in "APR":
                    ip, ix, dat = lv[nm]
                    dat = dat if dat.ndim == 3 else dat.reshape(-1, 1, 1)
                    d[nm] = (_put(ip, ti.i32), _put(ix, ti.i32), _put(dat, ti.f32))
                d["dinv"], d["rho"] = _put(lv["dinv"], ti.f32), float(lv["rho"])
                d["r"], d["d"] = _new(ti.f32, (n, k)), _new(ti.f32, (n, k))
            self.lv.append(d)

    def _smooth(self, lv, zero):
        K = self.K
        hi, lo = 1.1 * lv["rho"], lv["rho"] / 30.0
        theta, delta = 0.5 * (hi + lo), 0.5 * (hi - lo)
        sigma = theta / delta
        old = 1.0 / sigma
        if zero:
            K["cheb"](lv["x"], lv["d"], lv["b"], lv["dinv"], 0.0, 1.0 / theta, 1)
        else:
            K["product_s"](*lv["A"], lv["x"], lv["b"], lv["r"], 1)
            K["cheb"](lv["x"], lv["d"], lv["r"], lv["dinv"], 0.0, 1.0 / theta, 0)
        for _ in range(self.degree - 1):
            K["product_s"](*lv["A"], lv["x"], lv["b"], lv["r"], 1)
            new = 1.0 / (2.0 * sigma - old)
            K["cheb"](lv["x"], lv["d"], lv["r"], lv["dinv"], new * old, 2.0 * new / delta, 0)
            old = new

    def run(self, q=0):
        """One V-cycle: lv[q]["x"] from lv[q]["b"]."""
        K, lv = self.K, self.lv[q]
        if "pinv" in lv:
            K["dense"](lv["pinv"], lv["b"], lv["x"])
            return lv["x"]
        self._smooth(lv, True)
        K["product_s"](*lv["A"], lv["x"], lv["b"], lv["r"], 1)
        c = self.lv[q + 1]
        K["product_s"](*lv["R"], lv["r"], lv["r"], c["b"], 0)
        self.run(q + 1)
        K["product_s"](*lv["P"], c["x"], c["x"], lv["x"], 2)
        self._smooth(lv, False)
        return lv["x"]


def _bytes(M, k):
    """The memory of a hierarchy on the device."""
    b = 0.0
    for lv in M.lv:
        b += 8.0 * lv["n"] * k
        if "pinv" in lv:
            b += 4.0 * lv["pinv"].size
        else:
            b += 8.0 * lv["n"] * k + 4.0 * lv["n"]
            for nm in "APR":
                b += 4.0 * (lv[nm][0].size + lv[nm][1].size + lv[nm][2].size)
    return b


def _run(fn, nbytes, log=None):
    """fn(kernels) with a place on the card; None (why() says the reason) when it cannot run there."""
    from .. import gpu_morph as GM
    slot = None
    if _mode() != "cpu":
        slot, w = GM._reserve(nbytes, log)
        if w:
            _STATE["why"] = w + " (memory)"
            return None
    try:
        if not self_check(log, keep=True) or _start() is None:
            return None
        out = fn(_STATE["kern"])
        _STATE["why"] = ""
        return out
    except InterruptedError:
        raise
    except Exception as e:                                             # noqa: BLE001
        _STATE["why"] = f"{type(e).__name__}: {str(e).splitlines()[0][:200] if str(e) else ''}"
        return None
    finally:
        _finish()
        if slot is not None:
            slot.__exit__(None, None, None)


def _pcg_on(K, M, Bm, tol, maxiter, callback, should_stop, X0):
    """mgsolve.pcg on the device."""
    import taichi as ti
    t0 = time.time()
    n, k = Bm.shape
    ip, ix, dat = M.lv[0]["A"]
    A = (_put(ip, ti.i32), _put(ix, ti.i32), _put(dat if dat.ndim == 3 else dat.reshape(-1, 1, 1), ti.f64))
    C = _Cycle(K, M, k)
    B = _put(Bm, ti.f64)
    X = _put(X0, ti.f64) if X0 is not None else _new(ti.f64, (n, k))
    R, P, Q = (_new(ti.f64, (n, k)) for _ in range(3))
    vec = ti.types.vector(KMAX, ti.f64)
    pad = lambda a: vec(*[float(v) for v in a] + [0.0] * (KMAX - k))                 # noqa: E731
    dots = lambda f, a, b: np.array([f(a, b, c) for c in range(k)])                  # noqa: E731
    K["product_d"](*A, X, B, R, 1)
    bn = np.sqrt(dots(K["dot"], B, B))
    bn[bn == 0] = 1.0
    res = np.sqrt(dots(K["dot"], R, R)) / bn
    its = np.zeros(k, np.int64)
    active = res > tol
    from .mgsolve import Stalled
    it, stalled = 0, Stalled(k)

    def cycle():
        K["down"](R, C.lv[0]["b"])
        return C.run()
    if active.any():
        Z = cycle()
        K["direction"](P, Z, pad(np.zeros(k)))
        rz = dots(K["dot_z"], R, Z)
    while active.any() and it < maxiter:
        if should_stop is not None and should_stop():
            raise InterruptedError
        K["product_d"](*A, P, B, Q, 0)
        pq = dots(K["dot"], P, Q)
        active = active & (pq > 0)                      # as mgsolve.pcg: the column ends as not converged
        alpha = np.where(active, rz / np.where(pq > 0, pq, 1.0), 0.0)
        K["advance"](X, R, P, Q, pad(alpha))
        it += 1
        its[active] = it
        res = np.where(active, np.sqrt(dots(K["dot"], R, R)) / bn, res)
        active = active & (res > tol)
        if callback is not None and it % 5 == 0:
            callback(it, float(res.max()))
        if not active.any() or stalled(it, res, active):
            break
        Z = cycle()
        new = dots(K["dot_z"], R, Z)
        K["direction"](P, Z, pad(np.where(active & (rz != 0), new / np.where(rz != 0, rz, 1.0), 0.0)))
        rz = new
    K["product_d"](*A, X, B, R, 1)
    res = np.sqrt(dots(K["dot"], R, R)) / bn
    return X.to_numpy(), its, res, res <= tol * 1.5, time.time() - t0


def pcg(M, Bm, tol, maxiter, callback=None, should_stop=None, X0=None, log=None):
    """mgsolve.pcg(None, Bm, M, ...) on the GPU, or None when it cannot run there (why())."""
    Bm = np.ascontiguousarray(Bm, float)
    if Bm.shape[1] > KMAX or max(len(M.lv[0]["A"][1]), M.lv[0]["n"]) >= 2 ** 31 - 1:
        return None
    a = M.lv[0]["A"]
    need = _bytes(M, Bm.shape[1]) + 40.0 * Bm.size + 8.0 * a[2].size + 4.0 * (a[0].size + a[1].size)
    return _run(lambda K: _pcg_on(K, M, Bm, tol, maxiter, callback, should_stop, X0), need, log)


def _minres_on(K, A, prec, b, tol, maxiter, show):
    """puma_backend._minres_parallel (stop "relres", prec) on the device."""
    import taichi as ti
    n, nn = b.size, A.nv // 3
    vn, pn = _put(A.vn, ti.i32), _put(A.pn, ti.i32)
    inc = tuple(_put(a, ti.i32) for a in (A.vp, A.vi, A.pp, A.pi))
    El = tuple(_put(a, ti.f64) for a in (A.K, A.G, A.Pm))
    tmp = _new(ti.f64, (A.vn.shape[0], 32))
    CV = _Cycle(K, prec.mv, 3)
    CP = _Cycle(K, prec.mp, 1)
    im = _put(prec.im, ti.f64)

    def mv(x, y):
        K["rows"](x, vn, pn, 3 * nn, *El, tmp)
        K["gather"](tmp, *inc, y)

    def apply_m(y, z):
        K["to_blocks"](y, nn, CV.lv[0]["b"], CP.lv[0]["b"])
        K["from_blocks"](CV.run(), CP.run(), im, y, nn, z)
    r1 = _put(b.reshape(-1, 1), ti.f64)
    x, v, w, w1, w2, z = (_new(ti.f64, (n, 1)) for _ in range(6))
    pool = [r1, _new(ti.f64, (n, 1)), _new(ti.f64, (n, 1))]
    apply_m(r1, z)
    beta1 = K["dot"](r1, z, 0)
    if beta1 <= 0.0:
        return x.to_numpy().ravel(), 0, 0.0
    beta1 = math.sqrt(beta1)
    r2 = r1
    itn, oldb, beta, dbar, epsln, phibar, cs, sn = 0, 0.0, beta1, 0.0, 0.0, beta1, -1.0, 0.0
    rel = 1.0
    eps = np.finfo(float).eps
    while itn < maxiter:
        itn += 1
        K["scale"](z, 1.0 / beta, v)
        y = next(a for a in pool if a is not r1 and a is not r2)
        mv(v, y)
        if itn >= 2:
            K["less"](y, beta / oldb, r1)
        alfa = K["dot"](v, y, 0)
        K["less"](y, alfa / beta, r2)
        apply_m(y, z)
        bsq = K["dot"](y, z, 0)
        r1, r2 = r2, y
        oldb = beta
        if bsq < 0:
            raise ValueError("non-symmetric matrix")
        beta = math.sqrt(bsq)
        oldeps = epsln
        delta = cs * dbar + sn * alfa
        gbar = sn * dbar - cs * alfa
        epsln = sn * beta
        dbar = -cs * beta
        gamma = max(math.hypot(gbar, beta), eps)
        cs, sn = gbar / gamma, beta / gamma
        phi = cs * phibar
        phibar = sn * phibar
        K["update"](v, w2, w, w1, x, oldeps, delta, 1.0 / gamma, phi)
        w1, w2, w = w2, w, w1
        rel = phibar / beta1
        if show is not None:
            show(itn, rel)
        if rel <= tol:
            break
    return x.to_numpy().ravel(), itn, rel


def minres_stokes(A, prec, b, tol, maxiter, show=None, log=None):
    """The Stokes system of puma_backend (A: _StokesOperator, prec: _StokesPrec) on the GPU: (x, iterations, relative
    residual), or None when it cannot run there (why())."""
    if A.nv < 3 or A.vi.size >= 2 ** 31 - 1 or A.pi.size >= 2 ** 31 - 1:
        return None
    need = _bytes(prec.mv, 3) + _bytes(prec.mp, 1) + 80.0 * b.size + A.vn.shape[0] * (256.0 + 64.0 + 64.0)
    return _run(lambda K: _minres_on(K, A, prec, np.ascontiguousarray(b, float), tol, maxiter, show), need, log)


# ---------------------------------------------------------------- the check
def _small():
    """A small conduction matrix (7-point, contrast 100), an elastic one (blocks of 3) and a Stokes system."""
    from scipy import ndimage, sparse
    from . import amgsetup as AS
    from . import mgsolve as MG
    from . import puma_backend as PB
    rng = np.random.default_rng(4)
    n = 14
    f = ndimage.gaussian_filter(rng.random((n, n, n)), 1.5, mode="wrap")
    k = np.where(f > np.median(f), 100.0, 1.0)
    idx = np.arange(n ** 3).reshape(n, n, n)
    r, c, v = [], [], []
    for ax in range(3):
        g = 2.0 / (1.0 / k + 1.0 / np.roll(k, -1, axis=ax))
        r.append(idx.ravel())
        c.append(np.roll(idx, -1, axis=ax).ravel())
        v.append(g.ravel())
    r, c, v = np.concatenate(r), np.concatenate(c), np.concatenate(v)
    A = sparse.coo_matrix((np.concatenate([v, v, -v, -v]), (np.concatenate([r, c, r, c]), np.concatenate([r, c, c, r]))),
                          shape=(n ** 3, n ** 3)).tocsr()
    A = A + 1e-3 * sparse.identity(n ** 3)
    E = (sparse.kron(A, np.array([[2.0, 0.3, 0.1], [0.3, 1.5, 0.2], [0.1, 0.2, 1.8]]))).tobsr(blocksize=(3, 3))
    B3 = np.tile(np.eye(3), (n ** 3, 1))
    out = [(MG.Multigrid(AS.hierarchy(A.tocsr(), max_coarse=80), degree=3), rng.normal(size=(n ** 3, 1))),
           (MG.Multigrid(AS.hierarchy(E, B3, max_coarse=120), degree=3), rng.normal(size=(3 * n ** 3, 7)))]
    st = None
    try:
        pore = ndimage.gaussian_filter(rng.random((12, 12, 12)), 1.5, mode="wrap")
        st = PB.stokes_system((pore > np.quantile(pore, 0.65)).astype(np.uint16), "x")
    except Exception:                                                  # noqa: BLE001
        pass                                                           # without PuMA there is no Stokes solve to check
    return out, st


def self_check(log=None, keep=False):
    """Before the first use in a process: a conduction, an elastic and a Stokes system on the device against the CPU's
    solutions. keep: leave Taichi running (a use follows)."""
    if _STATE["checked"] is not None:
        return _STATE["checked"]
    from . import mgsolve as MG
    from . import puma_backend as PB
    t0 = time.time()
    ok, w = False, ""
    try:
        if _start() is None:
            raise RuntimeError(_STATE["why"] or "no Taichi backend")
        _STATE["busy"] = True
        try:
            spd, st = _small()
            ref = [MG.pcg(None, b, M, tol=1e-12, maxiter=500)[0] for M, b in spd]
            ref_s = PB._minres_parallel(st[0].matvec_into, st[2], 1e-10, 2000, None, 0.0, stop="relres", prec=st[1],
                                        quiet=True)[0] if st else None
        finally:
            _STATE["busy"] = False
        K = _STATE["kern"]
        d = [float(np.abs(_pcg_on(K, M, b, 1e-12, 500, None, None, None)[0] - x).max() / np.abs(x).max())
             for (M, b), x in zip(spd, ref)]
        if st:
            x = _minres_on(K, st[0], st[1], st[2], 1e-10, 2000, None)[0]
            nv = st[0].nv
            d.append(float(np.abs(x[:nv] - ref_s[:nv]).max() / np.abs(ref_s[:nv]).max()))
        ok = max(d) < CHECK_TOL
        w = "the solutions agree within " + ", ".join(f"{v:.0e}" for v in d)
    except Exception as e:                                             # noqa: BLE001
        ok, w = False, f"the kernels failed: {type(e).__name__}: {str(e).splitlines()[0][:160] if str(e) else ''}"
    finally:
        if not (keep and ok):
            _finish()
    _STATE["checked"] = bool(ok)
    _STATE["why"] = "" if ok else w
    if log is not None:
        log(f"    multigrid on the GPU: self-check {'passed' if ok else 'FAILED - the CPU from here'} ({w}; "
            f"{time.time() - t0:.1f} s)")
    return ok
