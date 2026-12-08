"""The periodic finite-volume conduction solve on an NVIDIA GPU (5.15.0).

conduction.solve_direction builds the face conductances, the load and the FFT preconditioner's reference
conductivity on the CPU as before; the conjugate gradients then run here: the 7-point stencil, the exact inverse of
k0 * (-Laplacian) by cuFFT, the means, dot products and updates, all on the GPU with CuPy. The algorithm is the CPU
one step for step (the same iterations to the same tolerance), so a run gives the same values on either.

Used when CuPy imports and finds a CUDA device, the problem fits the GPU's free memory, and the environment variable
MPSIM_GPU is not "off" (the server's Machine settings set it). Anisotropic particles turned in the box (their cross
terms) and the through-thickness solve of a film stay on the CPU. The same code runs with NumPy (xp=numpy), which
is how it is checked against the CPU solver on a computer without an NVIDIA GPU (selftest)."""
from __future__ import annotations

import math
import os
import time

import numpy as np

_XP = None          # cupy once found, False when not there


def cupy_or_none():
    """CuPy when it imports and sees a CUDA device, else None (cached)."""
    global _XP
    if _XP is None:
        try:
            import cupy as cp
            cp.cuda.runtime.getDeviceCount()
            _XP = cp if cp.cuda.runtime.getDeviceCount() > 0 else False
        except Exception:                                               # noqa: BLE001
            _XP = False
    return _XP or None


def enabled():
    """Whether the GPU is to be used: MPSIM_GPU "off" switches it off; "auto" (default) and "on" use it when found."""
    return os.environ.get("MPSIM_GPU", "auto").strip().lower() not in ("off", "0", "no", "false")


def device_info():
    """{name, memory_gb, free_gb} of the CUDA device, or None."""
    cp = cupy_or_none()
    if cp is None:
        return None
    try:
        dev = cp.cuda.Device()
        free, total = cp.cuda.runtime.memGetInfo()
        props = cp.cuda.runtime.getDeviceProperties(dev.id)
        name = props.get("name", b"")
        return {"name": name.decode() if isinstance(name, bytes) else str(name),
                "memory_gb": total / 1e9, "free_gb": free / 1e9}
    except Exception:                                                   # noqa: BLE001
        return None


def bytes_needed(shape):
    """Device memory of one solve: three face conductances, u, r, p, Ap, z and the load (float64), the
    preconditioner's half spectrum and the FFT's complex work arrays."""
    n = int(np.prod(shape))
    half = shape[0] * shape[1] * (shape[2] // 2 + 1)
    return 8 * 10 * n + 8 * half + 16 * 2 * half


def usable(shape):
    """The GPU to use for a periodic solve of this shape, or None."""
    if not enabled():
        return None
    if os.environ.get("MPSIM_GPU", "").strip().lower() == "numpy":
        return np                     # the GPU path run with NumPy: the self-test's check on a computer without a GPU
    cp = cupy_or_none()
    if cp is None:
        return None
    info = device_info()
    if info is None or bytes_needed(shape) > 0.85 * info["free_gb"] * 1e9:
        return None
    return cp


def _inv_spectrum(xp, shape, k0):
    """1 / (k0 * eigenvalues of the periodic 7-point Laplacian) on the rfft half spectrum, 0 at the mean."""
    n0, n1, n2 = shape
    l0 = 4.0 * np.sin(np.pi * np.arange(n0) / n0) ** 2
    l1 = 4.0 * np.sin(np.pi * np.arange(n1) / n1) ** 2
    l2 = 4.0 * np.sin(np.pi * np.arange(n2 // 2 + 1) / n2) ** 2
    lam = k0 * (l0[:, None, None] + l1[None, :, None] + l2[None, None, :])
    lam[0, 0, 0] = 1.0
    inv = 1.0 / lam
    inv[0, 0, 0] = 0.0
    return xp.asarray(inv)


def cg_periodic(kf, b, k0, tol, maxiter, xp, callback=None, should_stop=None, snap=None):
    """The conjugate gradients of conduction.solve_direction on xp (cupy or numpy): kf the three face
    conductances (n0, n1, n2) of the +x, +y, +z faces, b the load (mean free), k0 the preconditioner's reference.
    Returns (u as a NumPy array, iterations, relative residual, converged, history, seconds)."""
    shape = b.shape
    kx, ky, kz = (xp.asarray(k) for k in kf)
    kxm, kym, kzm = xp.roll(kx, 1, 0), xp.roll(ky, 1, 1), xp.roll(kz, 1, 2)
    inv = _inv_spectrum(xp, shape, k0)
    fft = xp.fft

    def apply(p):
        return -(kx * (xp.roll(p, -1, 0) - p) - kxm * (p - xp.roll(p, 1, 0))
                 + ky * (xp.roll(p, -1, 1) - p) - kym * (p - xp.roll(p, 1, 1))
                 + kz * (xp.roll(p, -1, 2) - p) - kzm * (p - xp.roll(p, 1, 2)))

    def precond(r):
        return fft.irfftn(fft.rfftn(r) * inv, s=shape)

    bd = xp.asarray(b)
    u = xp.zeros(shape)
    r = bd.copy()
    z = precond(r)
    z -= z.mean()
    p = z.copy()
    rz = float(xp.vdot(r, z))
    bnorm = float(xp.linalg.norm(bd)) or 1.0
    ncell = float(u.size)
    t0 = time.time()
    it, res = 0, 0.0
    converged = bnorm == 1.0 and float(xp.linalg.norm(bd)) == 0.0
    history = []
    if not converged:
        for it in range(1, maxiter + 1):
            Ap = apply(p)
            m_ap = float(Ap.sum()) / ncell
            pAp = float(xp.vdot(p, Ap)) - m_ap * float(p.sum())
            if pAp <= 0:
                break
            alpha = rz / pAp
            u += alpha * p
            r -= alpha * (Ap - m_ap)
            res = math.sqrt(max(float(xp.vdot(r, r)), 0.0)) / bnorm
            if it % 5 == 0 or it == 1:
                history.append((it, res))
            if res < tol:
                converged = True
                break
            if callback is not None and it % 10 == 0:
                callback(it, res)
                if snap is not None:
                    snap(_host(xp, u), it, res)
            if should_stop is not None and it % 25 == 0 and should_stop():
                raise InterruptedError
            z = precond(r)
            m_z = float(z.sum()) / ncell
            rz_new = float(xp.vdot(z, r)) - m_z * float(r.sum())
            p = (z - m_z) + (rz_new / rz) * p
            rz = rz_new
    u -= u.mean()
    return _host(xp, u), it, res, converged, history, time.time() - t0


def _host(xp, a):
    """A NumPy copy of an xp array."""
    return a.get() if hasattr(a, "get") else np.asarray(a)
