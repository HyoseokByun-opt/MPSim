"""The periodic finite-volume conduction solve on an adaptive grid with AMReX (5.15.0).

AMReX (https://github.com/AMReX-Codes/amrex, BSD-3-Clause; Zhang et al., JOSS 4, 1370 (2019)) is a block-structured
adaptive mesh refinement framework whose linear solvers (MLABecLaplacian, MLMG, GMRES) run on CPUs and NVIDIA GPUs.
MPSim's worker (v5/amr, executable mpsim_amr) reads the voxel model and solves the same discretisation as
conduction.solve_direction - the two half cells of a face in series, the interface resistance between two labels and
the contact resistance on contact faces - on a grid that keeps every interface and contact at voxel resolution and
coarsens only the inside of uniform regions. The number of levels follows the structure and the memory: the worker
builds the grid for every possible number and keeps the uniform one unless several levels need at most half its
cells (a composite solve costs about 1.6 times more per cell) or the uniform grid does not fit in the memory free
for the solve; a dense structure gets one level, a structure with large uniform regions several.

On a GPU solves run side by side as far as the card's memory goes, at most three (_GpuSlot), and AMReX takes device
memory as the solve needs it.

solve_direction() takes the arguments of conduction.solve_direction and returns the same dict. A structure the worker
does not take (on the adaptive grid: a film, particles whose tensors are turned in the box) raises NotSupported and the
caller uses the built-in solver.

The same worker has a second conduction solver (5.17.0, amr/src/FvCg.cpp), solve_cg(): MPSim's own conjugate gradients
with the FFT on the uniform grid, kept to about 40 bytes per voxel so that a large grid stays in the GPU's own memory
(the adaptive grid with its multigrid takes 140-400). It is what "Auto" uses on a GPU. It takes the links from voxel to
voxel of the contact model too (5.17.4: contacts of the network joined across the resin, bridges.py - their load, their
part of p.Ap and of the residual, their flux and energy, as fvcg.py), after a check of its own (cg_links_on_gpu); a
worker that does not report the links it took (an older build) is never used for them. From 5.18.0 it also takes
particles whose conductivity tensors are turned in the box (cg_turned_on_gpu) and a film between walls (cg_film_on_gpu):
in-plane with insulated faces, and between two plates - the through-thickness value and solve_film_z's general solve
with a value per voxel, a heat source and a first guess, which the Joule heating repeats (solve_film_cg).

Executable: the environment variable MPSIM_AMR_EXE, else app/bin/mpsim_amr_cuda.exe when an NVIDIA GPU is present,
else app/bin/mpsim_amr_cpu.exe (mpsim_amr on Linux). "wsl:<path>" runs a Linux build through WSL (development).
"""
from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

from .. import worktmp

APP = Path(__file__).resolve().parents[2]


class NotSupported(Exception):
    """The adaptive worker does not take this structure; the built-in finite volume does."""


class WorkerFailed(RuntimeError):
    """The worker stopped with an error; the caller solves with the built-in finite volume (the same
    discretisation) and says so in the log."""


def _nvidia_present():
    try:
        r = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=10)
        return r.returncode == 0 and "GPU" in r.stdout
    except Exception:                                                   # noqa: BLE001
        return False


_EXE = None
_GPU_FAILED = ""            # why the GPU worker could not run in this process (the CPU worker is used from then on)
_GPU_OK = None              # the GPU worker's check in this process (None: not made yet)


class _GpuFailed(Exception):
    """The GPU worker stopped on a CUDA error (no or an old driver, no device): the CPU worker takes the solve."""


def executable():
    """The worker to run: a list (the command) or None when there is none."""
    global _EXE
    if _EXE is not None:
        return _EXE or None
    env = os.environ.get("MPSIM_AMR_EXE", "").strip()
    if env and not (_GPU_FAILED and "cuda" in os.path.basename(env).lower()):
        _EXE = ["wsl.exe", "-d", "Ubuntu", "-e", env[4:]] if env.startswith("wsl:") else [env]
        return _EXE
    bindir = APP / "bin"
    names = (["mpsim_amr_cuda.exe"] if os.name == "nt" and not _GPU_FAILED and _nvidia_present() else []) + \
            (["mpsim_amr_cpu.exe"] if os.name == "nt" else ["mpsim_amr"])
    for n in names:
        if (bindir / n).exists():
            _EXE = [str(bindir / n)]
            return _EXE
    _EXE = []
    return None


def available():
    return executable() is not None


def _is_gpu(cmd):
    return bool(cmd) and "cuda" in os.path.basename(cmd[-1]).lower()


def _gpu_id():
    """The GPU's name and driver version (nvidia-smi): a check kept for one driver is made again after an update."""
    global _GPU_ID
    if _GPU_ID is None:
        try:
            r = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                               capture_output=True, text=True, timeout=10)
            _GPU_ID = r.stdout.strip().splitlines()[0].strip() if r.returncode == 0 and r.stdout.strip() else "?"
        except Exception:                                               # noqa: BLE001
            _GPU_ID = "?"
    return _GPU_ID


_GPU_ID = None


def gpu_name():
    return _gpu_id().split(",")[0].strip()


def gpu_note():
    """Why the GPU worker is not used in this process ("" when it is, or when there is none)."""
    return _GPU_FAILED


def on_gpu():
    """Whether solves here run on the GPU worker: an NVIDIA GPU, the CUDA executable, and the worker has passed its
    check against the built-in solver (once per installed executable, kept in the temporary folder)."""
    global _GPU_FAILED, _EXE, _GPU_OK
    cmd = executable()
    if not _is_gpu(cmd):
        return False
    if _GPU_OK is not None:
        return _GPU_OK
    ok, why = _gpu_checked(cmd, "amr")
    _GPU_OK = ok
    if not ok:
        _GPU_FAILED, _EXE = why or "the check against the built-in solver failed", None
        return False
    return True


_CG_OK = None               # (ok, why) of the GPU's conjugate gradients in this process
_CGL_OK = None              # (ok, why) of the same with links from voxel to voxel
_CGT_OK = None              # (ok, why) of the same with particles whose tensors are turned (5.18.0)
_CGF_OK = None              # (ok, why) of the same for a film between walls (5.18.0)
RETRY_S = 30.0              # a check that failed for want of the card's memory is made again after this time
_CHECKED = {}               # when the checks of this process were made, by kind


def _stale(kind, verdict):
    """Whether to check the GPU worker (again): not checked yet, or its check failed because the card's memory was
    taken at that moment - by the structure generation of another run, say (5.17.0: the process kept that answer and
    solved the rest of a run on the CPU, hours of elasticity after a permittivity that had met a full card)."""
    return verdict is None or (not verdict[0] and "memory" in verdict[1].lower()
                               and time.time() - _CHECKED.get(kind, 0.0) > RETRY_S)


def cg_links_on_gpu():
    """(whether a solve with links from voxel to voxel runs on the GPU here, why not): the GPU's conjugate gradients
    (cg_on_gpu) and a check of the worker's links against the built-in solver (5.17.4), kept like the others."""
    global _CGL_OK
    ok, why = cg_on_gpu()
    if not ok:
        return ok, why
    if _stale("fvlinks", _CGL_OK):
        _CGL_OK = _gpu_checked(_gpu_command(), "fvlinks")
        _CHECKED["fvlinks"] = time.time()
    return _CGL_OK


def cg_turned_on_gpu():
    """(whether a solve with particles whose conductivity tensors are turned in the box runs on the GPU here, why not):
    the GPU's conjugate gradients (cg_on_gpu) and a check of the worker's turned tensors - their diagonal on the faces
    cell by cell and the cross terms inside each particle - against the built-in solver (5.18.0)."""
    global _CGT_OK
    ok, why = cg_on_gpu()
    if not ok:
        return ok, why
    if _stale("fvturned", _CGT_OK):
        _CGT_OK = _gpu_checked(_gpu_command(), "fvturned")
        _CHECKED["fvturned"] = time.time()
    return _CGT_OK


def cg_film_on_gpu():
    """(whether a film between walls - in-plane, or between two plates - runs on the GPU here, why not): the GPU's
    conjugate gradients and a check of the worker's film against the built-in solver (5.18.0, _film_checked)."""
    global _CGF_OK
    ok, why = cg_on_gpu()
    if not ok:
        return ok, why
    cmd = _gpu_command()
    if _stale("fvfilm", _CGF_OK):
        if _verdict_key(cmd, "fvfilm") is None:
            _CGF_OK = (False, "the GPU worker is missing")
        else:
            kept = _verdict_kept(cmd, "fvfilm")
            if kept is None:
                ok, why, wrong = _film_checked()
                _verdict_keep(cmd, "fvfilm", ok, wrong, why)
                kept = (ok, why)
            _CGF_OK = kept
        _CHECKED["fvfilm"] = time.time()
    return _CGF_OK


def _film_checked():
    """The worker's film against conduction.py on a 20 x 18 x 15 cell of three phases (an interface resistance,
    contact faces, an anisotropic matrix, 60 links): in-plane (insulated faces), through the thickness (a unit drop
    between the plates) and solve_film_z's general solve - a value per voxel along each axis, a heat source, the plates
    at 35 and 20, a first guess, the faces kept - as the Joule heating calls it. (ok, why, wrong)."""
    from . import conduction as CD
    rng = np.random.default_rng(13)
    sh = (20, 18, 15)
    a = rng.random(sh) < 0.40
    b = (rng.random(sh) < 0.10) & ~a
    lab = (a.astype(np.uint8) + 2 * b.astype(np.uint8))
    cm = np.zeros(sh, np.uint8)
    for ax in range(3):
        nb = np.roll(lab, -1, axis=ax)
        cm |= (((lab == 1) & (nb == 2)) | ((lab == 2) & (nb == 1))).astype(np.uint8) << ax
    rp = np.array([[0, 0.5, 0.5], [0.5, 0, 0], [0.5, 0, 0]])
    rc = np.zeros((3, 3))
    rc[1, 2] = rc[2, 1] = 2.0
    vals = [0.2, 30.0, 5.0]
    pv = np.flatnonzero(lab.ravel() != 0)
    li = rng.choice(pv, 60)
    off = rng.integers(-2, 3, (60, 3))
    pos = np.stack(np.unravel_index(li, sh), axis=1)
    pj = pos + off
    ok_in = (pj[:, 2] >= 0) & (pj[:, 2] < sh[2])                         # a film is not periodic in z
    pj = np.mod(pj, sh)
    lj = np.ravel_multi_index(pj.T, sh)
    keep = (lj != li) & ok_in
    lk = {"i": li[keep], "j": lj[keep], "d": off[keep].astype(float), "g": rng.uniform(1.0, 50.0, int(keep.sum()))}
    ax = {0: (0.2, 0.25, 0.3)}
    kv = [np.asarray(vals)[lab] * rng.uniform(0.5, 2.0, sh) for _ in range(3)]
    src = rng.uniform(0.0, 1e9, sh)
    try:
        dev = 0.0
        for d in (0, 2):
            ref = CD.solve_direction(lab, vals, d, tol=1e-10, rpair=rp, cmask=cm, rcpair=rc, flux_h=1e-6, film=True,
                                     aniso={"label_axes": ax, "aid": None, "K": np.zeros((0, 3, 3))}, links=lk)
            r = _solve_direction(lab, vals, d, tol=1e-10, rpair=rp, cmask=cm, rcpair=rc, flux_h=1e-6, film=True,
                                 method="cg", aniso={"label_axes": ax}, links=lk, threads=4)
            dev = max(dev, float(np.abs(np.asarray(r["column"]) - ref["column"]).max() / abs(ref["k_eff"])),
                      float(np.abs(np.asarray(r["energy_frac"]) - ref["energy_frac"]).max()),
                      1e-2 * float(np.abs(r["q"] - ref["q"]).max() / np.abs(ref["q"]).max()))
        kw = dict(rpair=rp, cmask=cm, rcpair=rc, kvox=kv, source=src, h_m=1e-6, t_bottom=35.0, t_top=20.0,
                  keep_faces=True, links=lk)
        ref = CD.solve_film_z(lab, vals, tol=1e-10, **kw)
        x0 = ref["u"] + rng.normal(0, 0.01, sh)
        r = solve_film_cg(lab, vals, tol=1e-10, x0=x0, threads=4, _checked=True, **kw)
        span = float(np.abs(ref["u"]).max())
        dev = max(dev, float(np.abs(r["u"] - ref["u"]).max()) / span,
                  abs(r["q_bottom"] - ref["q_bottom"]) / max(abs(ref["q_bottom"]), 1e-300),
                  abs(r["q_top"] - ref["q_top"]) / max(abs(ref["q_top"]), 1e-300),
                  max(float(np.abs(r["faces"][q] - ref["faces"][q]).max()) for q in range(3))
                  / max(float(np.abs(ref["faces"][q]).max()) for q in range(3)),
                  float(np.abs(r["gb"] - ref["gb"]).max() / np.abs(ref["gb"]).max()))
        gpu = r.get("device") == "gpu" or bool(os.environ.get("MPSIM_AMR_AS_GPU"))
        ok = gpu and dev < 1e-6
        why = "" if ok else (f"the GPU worker's film differs from the built-in solver's by {dev:.1e}" if gpu
                             else "the worker did not run on the GPU")
        return ok, why, gpu and not ok
    except _GpuFailed as e:
        return False, str(e), False
    except Exception as e:                                              # noqa: BLE001
        return False, f"{type(e).__name__}: {e}"[:300], False


def _film_faces(labels, vals, rpair=None, cmask=None, rcpair=None, label_axes=None, kvox=None):
    """solve_film_z's face conductances (kept for the Joule heat): the three face arrays and the plates' half cells,
    in the units of vals (as solve_film_z(keep_faces=True) returns them)."""
    from . import conduction as CD
    labels = np.ascontiguousarray(labels, dtype=np.uint8)
    vals = np.asarray(vals, dtype=np.float64)
    nlab = len(vals)
    scale = math.sqrt(float(vals.min()) * float(vals.max()))
    v = vals / scale
    rp = np.zeros((nlab, nlab)) if rpair is None else np.asarray(rpair, dtype=np.float64) * scale
    use_c = cmask is not None and rcpair is not None and float(np.max(rcpair)) > 0.0
    rc = CD._rc3(rcpair, nlab, scale, use_c)
    cm = np.ascontiguousarray(cmask, dtype=np.uint8) if use_c else np.zeros((1, 1, 1), np.uint8)
    kf = [np.empty(labels.shape) for _ in range(3)]
    if kvox is not None:
        if isinstance(kvox, (list, tuple)):
            kv = [np.ascontiguousarray(np.asarray(k_, dtype=np.float64) / scale) for k_ in kvox]
        else:
            kv1 = np.ascontiguousarray(np.asarray(kvox, dtype=np.float64) / scale)
            kv = [kv1, kv1, kv1]
        for a in range(3):
            CD._faces_v(labels, kv[a], rp, cm, rc, use_c, a, kf[a])
        kz = kv[2]
    elif label_axes:
        kv = CD.aniso_axes(labels, v, {"label_axes": label_axes}, scale)
        for a in range(3):
            CD._faces_v(labels, kv[a], rp, cm, rc, use_c, a, kf[a])
        kz = kv[2]
    else:
        for a in range(3):
            CD._faces(labels, v, rp, cm, rc, use_c, a, kf[a])
        kz = v[labels]
    kf[2][:, :, -1] = 0.0
    return [k * scale for k in kf], 2.0 * kz[:, :, 0] * scale, 2.0 * kz[:, :, -1] * scale


def solve_film_cg(labels, vals, rpair=None, tol=1e-7, maxiter=20000, callback=None, should_stop=None, workers=None,
                  cmask=None, rcpair=None, flux_h=None, label_axes=None, kvox=None, source=None, h_m=None,
                  t_bottom=1.0, t_top=0.0, keep_faces=False, x0=None, links=None, threads=None, log=None,
                  _checked=False):
    """conduction.solve_film_z on the GPU (5.18.0): the same arguments and dict. NotSupported (with the reason) when
    the GPU cannot take it."""
    global _CG_OK
    if not _checked:
        ok, why = cg_film_on_gpu()
        if not ok:
            raise NotSupported(why or "no NVIDIA GPU")
        if links is not None and len(links["i"]):
            ok, why = cg_links_on_gpu()
            if not ok:
                raise NotSupported(f"links from voxel to voxel: {why}")
    try:
        return _solve_direction(labels, vals, 2, rpair=rpair, tol=tol, maxiter=maxiter, callback=callback,
                                should_stop=should_stop, workers=workers, cmask=cmask, rcpair=rcpair, flux_h=flux_h,
                                film=True, method="cg", links=links, plates=(float(t_bottom), float(t_top)), kvox=kvox,
                                source=source, h_m=h_m, x0=x0, label_axes=label_axes, keep_faces=keep_faces,
                                threads=threads, log=log)
    except _GpuFailed as e:
        _CG_OK, _CHECKED["fv"] = (False, str(e) or "CUDA error"), time.time()
        raise NotSupported(f"the GPU worker could not run ({_CG_OK[1]})")


def cg_on_gpu():
    """(whether solve_cg() runs on the GPU here, why not): an NVIDIA GPU, the CUDA executable, and its check against
    the built-in solver. ("", False) when the computer has no NVIDIA GPU."""
    global _CG_OK
    cmd = _gpu_command()
    if cmd is None:
        return False, ""
    if _stale("fv", _CG_OK):
        _CG_OK = _gpu_checked(cmd, "fv")
        _CHECKED["fv"] = time.time()
    return _CG_OK


def _gpu_command():
    """The CUDA worker whatever the adaptive solver's state, or None."""
    env = os.environ.get("MPSIM_AMR_EXE", "").strip()
    if env:                                                     # development: the build given
        cmd = ["wsl.exe", "-d", "Ubuntu", "-e", env[4:]] if env.startswith("wsl:") else [env]
        return cmd if _is_gpu(cmd) or os.environ.get("MPSIM_AMR_AS_GPU") else None
    if os.name != "nt" or not _nvidia_present():
        return None
    exe = APP / "bin" / "mpsim_amr_cuda.exe"
    return [str(exe)] if exe.exists() else None


def _verdict_file(kind):
    return Path(tempfile.gettempdir()) / {"amr": "mpsim_amr_gpu_check.json", "fv": "mpsim_amr_gpu_check_fv.json",
                                          "fvlinks": "mpsim_amr_gpu_check_fvlinks.json",
                                          "fvturned": "mpsim_amr_gpu_check_fvturned.json",
                                          "fvfilm": "mpsim_amr_gpu_check_fvfilm.json",
                                          "cv": "mpsim_amr_gpu_check_cv.json",
                                          "fans": "mpsim_amr_gpu_check_fans.json",
                                          "fansfilm": "mpsim_amr_gpu_check_fansfilm.json"}[kind]


def _verdict_key(cmd, kind):
    """The executable (path, size, date) and the GPU with its driver: a verdict holds for them only."""
    if cmd[0] == "wsl.exe":                                     # development: checked by every process
        return f"{cmd[-1]}|{os.getpid()}|{kind}"
    exe = Path(cmd[-1])
    try:
        st = exe.stat()
    except OSError:
        return None
    return f"{exe.resolve()}|{st.st_size}|{int(st.st_mtime)}|{_gpu_id()}" + ("" if kind == "amr" else "|" + kind)


def _verdict_kept(cmd, kind):
    """(ok, why) kept from an earlier process, or None. Until 5.16.0 a check that could not run - the card's memory
    taken at that moment by the structure generation or another program - was kept as a failure, and every later run
    solved on the CPU. A failure counts now only when the GPU gave a wrong value ("wrong"); any other is tried again by
    the next process."""
    try:
        d = json.loads(_verdict_file(kind).read_text(encoding="utf-8"))
    except Exception:                                                   # noqa: BLE001
        return None
    if d.get("key") != _verdict_key(cmd, kind) or not (d.get("ok") or d.get("wrong")):
        return None
    return bool(d.get("ok")), str(d.get("reason") or "")


def _verdict_keep(cmd, kind, ok, wrong, why):
    try:
        _verdict_file(kind).write_text(json.dumps({"key": _verdict_key(cmd, kind), "ok": bool(ok), "wrong": bool(wrong),
                                                   "reason": why, "time": time.strftime("%Y-%m-%d %H:%M")}),
                                       encoding="utf-8")
    except OSError:
        pass


def _gpu_checked(cmd, kind):
    """The GPU worker against the built-in finite volume on a small three-phase cell (contrast 150, an interface
    resistance, contact faces, resin films of every class): the columns must agree to 1e-6. kind "amr": the adaptive
    grid; "fv": the conjugate gradients with the FFT; "fvlinks": the same with 120 links from voxel to voxel between
    the particles (5.17.4). A good answer, and a wrong value, are kept per executable, GPU and driver in the temporary
    folder."""
    if _verdict_key(cmd, kind) is None:
        return False, "the GPU worker is missing"
    kept = _verdict_kept(cmd, kind)
    if kept is not None:
        return kept
    from . import conduction as CD
    rng = np.random.default_rng(7)
    a = rng.random((24, 24, 24)) < 0.40
    b = (rng.random((24, 24, 24)) < 0.10) & ~a
    lab = (a.astype(np.uint8) + 2 * b.astype(np.uint8))
    cm = np.zeros(lab.shape, np.uint8)
    for ax in range(3):
        nb = np.roll(lab, -1, axis=ax)
        cm |= (((lab == 1) & (nb == 2)) | ((lab == 2) & (nb == 1))).astype(np.uint8) << ax
    rp = np.array([[0, 0.5, 0.5], [0.5, 0, 0], [0.5, 0, 0]])
    rc = np.zeros((3, 3))
    rc[1, 2] = rc[2, 1] = 2.0
    vals = [0.2, 30.0, 5.0]
    # resin films between touching particles (5.16.0): a film class in the upper bits of half the contact voxels,
    # the contact table with its class index
    from .. import films as FL
    has = cm != 0
    cls = rng.integers(1, FL.NCLS, lab.shape).astype(np.uint8) * (rng.random(lab.shape) < 0.5)
    cm = cm | ((cls * has).astype(np.uint8) << np.uint8(3))
    rc = FL.rc_table(rc, 3, vals[0])
    lk = None
    an = None
    if kind == "fvturned":
        # (5.18.0) particles of label 1 cut into blocks with tensors turned at random (platelets: 300 in-plane, 3
        # through), and a matrix anisotropic along the box axes
        blk = ((np.arange(24)[:, None, None] // 6) * 16 + (np.arange(24)[None, :, None] // 6) * 4
               + np.arange(24)[None, None, :] // 6).astype(np.int32)
        aid = np.where(lab == 1, blk, -1).astype(np.int32)
        q, _ = np.linalg.qr(rng.normal(size=(64, 3, 3)))
        Kp = np.einsum("pij,j,pkj->pik", q, np.array([300.0, 300.0, 3.0]), q)
        an = {"aid": aid, "K": Kp, "label_axes": {0: (0.2, 0.25, 0.3)}}
    if kind == "fvlinks":
        # links between particle voxels a few cells apart, their periodic images, conductances of 1-50 W/m.K
        pv = np.flatnonzero(lab.ravel() != 0)
        li = rng.choice(pv, 120)
        off = rng.integers(-3, 4, (120, 3))
        pos = np.stack(np.unravel_index(li, lab.shape), axis=1)
        pj = np.mod(pos + off, 24)
        lj = np.ravel_multi_index(pj.T, lab.shape)
        keep = lj != li
        lk = {"i": li[keep], "j": lj[keep], "d": off[keep].astype(float), "g": rng.uniform(1.0, 50.0, int(keep.sum()))}
    wrong = False
    try:
        ref = CD.solve_direction(lab, vals, 2, tol=1e-9, rpair=rp, cmask=cm, rcpair=rc, flux_h=1e-6, links=lk,
                                 aniso=an)
        r = _solve_direction(lab, vals, 2, tol=1e-9, rpair=rp, cmask=cm, rcpair=rc, h_um=1.0, flux_h=1e-6,
                             method="amr" if kind == "amr" else "cg", links=lk, aniso=an)
        if an is not None and int(r.get("turned", -1)) != len(an["K"]):
            raise WorkerFailed("the worker did not take the turned tensors")
        dev = max(float(np.abs(np.asarray(r["column"]) - ref["column"]).max() / abs(ref["k_eff"])),
                  1e-2 * float(np.abs(r["q"] - ref["q"]).max() / np.abs(ref["q"]).max()))       # the fields (float32)
        gpu = r.get("device") == "gpu" or bool(os.environ.get("MPSIM_AMR_AS_GPU"))
        ok = gpu and dev < 1e-6
        wrong = gpu and not ok
        why = "" if ok else (f"the GPU worker's value differs from the built-in solver's by {dev:.1e}"
                             if gpu else "the worker did not run on the GPU")
    except _GpuFailed as e:
        ok, why = False, str(e)
    except Exception as e:                                              # noqa: BLE001
        ok, why = False, f"{type(e).__name__}: {e}"[:300]
    _verdict_keep(cmd, kind, ok, wrong, why)
    return ok, why


# GPU solves side by side: at most this many, and only as many as the card's memory holds. Kernels of different
# processes do not run at the same time on a GPU (the driver gives each its time slices; NVIDIA's MPS, which would
# let them share, is Linux only), so two large solves together take as long as one after the other; what runs side
# by side is each solve's work on the CPU - starting the worker, CUDA, reading the structure, building the grid -
# a large share of a small or medium solve.
GPU_MAX_SOLVES = 3
GPU_BYTES_PER_VOXEL = 400        # the worker's uniform grid with GMRES (8 (restart + 20) bytes per cell)
CG_BYTES_PER_VOXEL = 44          # its conjugate gradients with the FFT: labels 2, u r p 24, the FFT 8 + its work space
CG_TURNED_BYTES = 28             # (5.18.0) with turned particles: the particle of every cell 4, the cross terms 24
CG_FILM_BYTES = 16               # (5.18.0) a film: the box mirrored about its z faces for the preconditioner
GPU_SHARE = 0.80                 # of the card's memory for MPSim's solves (the display and other programs keep the rest)
GPU_FREE_SHARE = 0.85            # of the memory free when a solve starts, at most (5.16.0, below)
GPU_ALONE_SHARE = 0.93           # of the memory free for one whose need is known to the byte, running alone (5.17.0):
#                                  elasticity on 656^3 voxels takes 20.6 GB, all of a 24 GB card but the display's
AMR_LEAST_BYTES = 280            # the adaptive solver with the shortest GMRES restart (measured: 140 for its grid,
#                                  conductances and multigrid, 200 with the first V-cycle, 9 per Krylov vector)


def _gpu_total_bytes():
    """The memory of GPU 0 (nvidia-smi), once per process; None when it cannot be read."""
    global _GPU_TOTAL
    if _GPU_TOTAL is None:
        try:
            r = subprocess.run(["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
                               capture_output=True, text=True, timeout=10)
            _GPU_TOTAL = float(r.stdout.strip().splitlines()[0]) * 2 ** 20
        except Exception:                                               # noqa: BLE001
            _GPU_TOTAL = 0.0
    return _GPU_TOTAL or None


_GPU_TOTAL = None


def _gpu_free_bytes():
    """The memory free on GPU 0 now (nvidia-smi), or None. Asked at every solve's start (5.16.0): the share of the
    card's total memory alone let a solve take memory another program held - or this run's structure generation, whose
    Taichi kept a gigabyte and more on the card - and Windows then put the rest in shared system memory, where the
    solve crawled at the PCIe bus's pace, slower than on the CPU."""
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=10,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        return float(r.stdout.strip().splitlines()[0]) * 2 ** 20
    except Exception:                                               # noqa: BLE001
        return None


class _GpuSlot:
    """A place on the GPU for one solve: a ledger of the memory the running solves reserved (a JSON file in the
    temporary folder, kept by MPSim's processes together under a file lock); a solve starts when its reservation
    fits beside the others and fewer than GPU_MAX_SOLVES run, and waits otherwise. A solve larger than the share
    reserves all of it and runs alone; with exact (its memory is known beforehand: the finite volume with the FFT,
    FANS) it may then take GPU_ALONE_SHARE of the memory free. Entries of processes that ended (also by Stop) are
    dropped."""

    def __init__(self, nbytes, should_stop=None, log=None, exact=False):
        total = _gpu_total_bytes()
        self.asked, self.exact = float(nbytes), exact
        self.budget = GPU_SHARE * total if total else None
        self.need = float(nbytes) if self.budget is None else min(float(nbytes), self.budget)
        self.should_stop, self.log = should_stop, log
        tmp = Path(tempfile.gettempdir())
        self.lock, self.ledger, self.key = tmp / "mpsim_amr_gpu.lock", tmp / "mpsim_amr_gpu_ledger.json", None

    def _locked(self, fn):
        with open(self.lock, "a+b") as fh:
            while True:
                try:
                    if os.name == "nt":
                        import msvcrt
                        fh.seek(0)
                        msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                    else:
                        import fcntl
                        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except OSError:
                    time.sleep(0.02)
            try:
                try:
                    led = json.loads(self.ledger.read_text(encoding="utf-8"))
                except Exception:                                       # noqa: BLE001
                    led = {}
                led = {k: v for k, v in led.items() if _alive(int(k.split(":")[0]))}
                out = fn(led)
                self.ledger.write_text(json.dumps(led), encoding="utf-8")
                return out
            finally:
                if os.name == "nt":
                    import msvcrt
                    fh.seek(0)
                    msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(fh, fcntl.LOCK_UN)

    def __enter__(self):
        key = f"{os.getpid()}:{threading.get_ident()}:{time.time():.6f}"

        def take(led):
            used = sum(led.values())
            free = _gpu_free_bytes()
            room = None if free is None else GPU_FREE_SHARE * free
            fits = (self.budget is None or used + self.need <= self.budget) and (room is None or self.need <= room)
            if len(led) < GPU_MAX_SOLVES and (fits or not led):
                if not fits and room is not None:
                    # alone on the card and still short of the memory free (another program's, the display's):
                    # the solve keeps inside it - the adaptive grid takes more levels - instead of spilling into
                    # shared system memory
                    self.need = min(self.need, room)
                if self.exact and not led and free is not None:
                    self.need = min(self.asked, GPU_ALONE_SHARE * free)
                led[key] = self.need
                return True
            return False
        told = False
        while not self._locked(take):
            if self.should_stop is not None and self.should_stop():
                raise InterruptedError
            if not told and self.log is not None:
                self.log("      waiting for the GPU (its memory is taken by the solves running on it)")
                told = True
            time.sleep(0.2)
        self.key = key
        return self

    def __exit__(self, *exc):
        key, self.key = self.key, None
        if key is not None:
            try:
                self._locked(lambda led: led.pop(key, None))
            except OSError:
                pass
        return False


def _alive(pid):
    try:
        import psutil
        return psutil.pid_exists(pid)
    except Exception:                                                   # noqa: BLE001
        return True


def _host_path(p: Path, cmd):
    """The name of a file of the solve for the worker, which starts in the solve's folder (cwd). Not the whole path: its
    input is read word by word in the system's code page, and the path carries the account's name - with a space or a
    Korean letter in it the worker found no file, and every solve went to the CPU (up to 5.17.4)."""
    return p.name


def _plates_result(res, work, labels, nlab, plates, h_m, flux_h, unit, t0, history, faces_args):
    """The dict of conduction.solve_film_z from the worker's film between plates: the unit drop's (column, energy
    split, flux field) or the general load's (the field and the heat through each plate, the faces when kept)."""
    n0, n1, n2 = labels.shape
    sc = float(res["scale"])
    u = np.fromfile(work / "u.f64", np.float64).reshape(labels.shape)
    qb, qt = float(res["q_bottom_sum"]), float(res["q_top_sum"])
    base = {"u": u, "iterations": int(res["iterations"]), "residual": float(res["residual"]),
            "converged": bool(res["converged"]), "seconds": time.time() - t0, "history": history,
            "absolute_potential": True, "device": res.get("device", "cpu"), "solver": "gpu-cg",
            "method_detail": res.get("method"), "memory_mb": 1e3 * float(res["need_gb"]), "amr": None,
            "turned": 0}
    if not unit:
        hm = float(h_m or 1.0)
        out = dict(base, q_bottom=qb * sc / (n0 * n1) / hm, q_top=qt * sc / (n0 * n1) / hm)
        if faces_args is not None:
            out["faces"], out["gb"], out["gt"] = _film_faces(labels, *faces_args)
        return out
    N = labels.size
    q_bottom = -qb / (n0 * n1)                       # sum gb (1 - u) over the first layer, per cell area
    q_top = qt / (n0 * n1)
    fx, fy = (float(x) for x in res["flux_sum"])
    lx, ly = (float(x) for x in res["links_flux"])
    col = np.array([-(fx / N + lx) * n2, -(fy / N + ly) * n2, q_bottom * n2]) * sc
    E = np.asarray(res["energy"], float)
    tot = max(float(E.sum()), 1e-300)
    # (5.18.0) k_zz from the dissipation, as conduction.solve_film_z: quadratic in the error of u (the plate's heat is
    # linear in it and depends on the iteration the solve stops at)
    col[2] = tot * N / (n0 * n1) * n2 * sc
    q = None
    if flux_h is not None:
        q = np.fromfile(work / "field_d2_q.f32", np.float32).reshape(labels.shape + (3,))
        q *= np.float32(1.0 / flux_h)
    return dict(base, column=col, k_eff=float(col[2]), energy_frac=(E[:nlab] / tot).tolist(),
                energy_frac_interface=float(E[nlab] / tot),
                hill_mandel_gap=abs(tot * N / (n0 * n1) - q_bottom) / max(abs(q_bottom), 1e-300),
                plate_balance=abs(q_top - q_bottom) / max(abs(q_bottom), 1e-300), q=q)


def solve_direction(*args, **kw):
    """conduction.solve_direction on AMReX's adaptive grid. h_um: the voxel size (the result does not depend on it;
    the worker's geometry is in µm). A GPU worker that cannot run hands this solve and the later ones to the built-in
    solver (NotSupported); so does a GPU with too little memory free for this one (5.16.0)."""
    global _EXE, _GPU_FAILED
    on_gpu()                                           # a GPU worker is checked once before its first solve
    try:
        return _solve_direction(*args, **kw)
    except _GpuFailed as e:
        _GPU_FAILED, _EXE = str(e) or "CUDA error", None
        # (5.16.0) the built-in solver takes it, not the AMReX CPU worker: on a CPU the built-in finite volume is two
        # to three times as fast
        raise NotSupported(f"the GPU worker could not run ({_GPU_FAILED})")


def _amr_memory(room, n_vox):
    """The adaptive solver's memory limit and its GMRES restart length: 30 vectors where they fit, fewer where not
    (they are made one per iteration, so a solve that fitted at its start could run out on the way)."""
    vectors = int((room / n_vox - 200.0) / 9.0)
    return [f"mpamr.mem_gb = {room / 1e9:.3f}", f"mpamr.restart = {max(8, min(30, vectors))}"]


def solve_cg(*args, **kw):
    """conduction.solve_direction on the GPU: the same conjugate gradients with the FFT on the uniform grid, about 40
    bytes per voxel (5.17.0, amr/src/FvCg.cpp). NotSupported (with the reason) when the GPU cannot take it - not enough
    of its memory free, a CUDA error - and the built-in solver does."""
    global _CG_OK
    ok, why = cg_on_gpu()
    if not ok:
        raise NotSupported(why or "no NVIDIA GPU")
    try:
        return _solve_direction(*args, method="cg", **kw)
    except _GpuFailed as e:
        _CG_OK, _CHECKED["fv"] = (False, str(e) or "CUDA error"), time.time()
        raise NotSupported(f"the GPU worker could not run ({_CG_OK[1]})")


def _solve_direction(labels, vals, direction, rpair=None, tol=1e-7, maxiter=20000, callback=None, should_stop=None,
                     workers=None, cmask=None, rcpair=None, flux_h=None, film=False, aniso=None, h_um=1.0,
                     keep_dir=None, log=None, threads=None, method="amr", links=None, plates=None, kvox=None,
                     source=None, h_m=None, x0=None, label_axes=None, keep_faces=False):
    cg = method == "cg"
    if film and cg:
        # (5.18.0) a film between walls: in a film the turned tensors of particles do not count, its materials' axes do
        # (conduction.solve_direction); through the thickness the unit drop between the plates (solve_film_z)
        la_ = label_axes or (aniso or {}).get("label_axes")
        aniso = {"label_axes": la_} if la_ else None
        if direction == 2 and plates is None:
            plates = (1.0, 0.0)
    unit = plates is not None and (source is None and kvox is None and not keep_faces and plates[0] == 1.0
                                   and plates[1] == 0.0)
    n_links = 0 if links is None else len(links["i"])
    if n_links and not cg:
        raise NotSupported("links from voxel to voxel (the contact model): the adaptive grid has none")
    cmd = _gpu_command() if cg else executable()
    if cmd is None:
        raise NotSupported("the AMReX worker is not installed")
    if film and not cg:
        raise NotSupported("a film (insulated or fixed faces through z): the adaptive grid has none")
    kx = ky = kz = None
    vals = np.asarray(vals, float)
    nlab = len(vals)
    n_turned = 0
    if aniso is not None:
        if aniso.get("aid") is not None and len(aniso.get("K", [])):
            if not cg:
                raise NotSupported("particles whose conductivity tensors are turned in the box (cross terms): the "
                                   "adaptive grid has none")
            n_turned = len(aniso["K"])                  # (5.18.0) the GPU's conjugate gradients take them
        la = aniso.get("label_axes") or {}
        kx, ky, kz = vals.copy(), vals.copy(), vals.copy()
        for lab, ax in la.items():
            kx[int(lab)], ky[int(lab)], kz[int(lab)] = (float(v) for v in ax)
    if np.any(vals <= 0):
        raise NotSupported("a phase of zero conductivity")
    labels = np.ascontiguousarray(labels, dtype=np.uint8)
    n = labels.shape
    work = Path(keep_dir) if keep_dir else Path(worktmp.make("amr"))
    work.mkdir(parents=True, exist_ok=True)
    turn = None
    try:
        labels.tofile(work / "labels.u8")
        lines = [f"geometry.prob_hi = {n[0] * h_um!r} {n[1] * h_um!r} {n[2] * h_um!r}",
                 "mpamr.source = labels", f"mpamr.labels = {_host_path(work / 'labels.u8', cmd)}",
                 f"mpamr.n = {n[0]} {n[1]} {n[2]}", f"mpamr.nlab = {nlab}"]
        if kx is None:
            lines.append("mpamr.k = " + " ".join(repr(float(v)) for v in vals))
        else:
            for name, arr in (("kx", kx), ("ky", ky), ("kz", kz)):
                lines.append(f"mpamr.{name} = " + " ".join(repr(float(v)) for v in arr))
        if rpair is not None:
            lines.append("mpamr.rpair = " + " ".join(repr(float(v)) for v in np.asarray(rpair, float).ravel()))
        if rcpair is not None and cmask is not None:
            np.ascontiguousarray(cmask, dtype=np.uint8).tofile(work / "cmask.u8")
            lines.append(f"mpamr.cmask = {_host_path(work / 'cmask.u8', cmd)}")
            lines.append("mpamr.rcpair = " + " ".join(repr(float(v)) for v in np.asarray(rcpair, float).ravel()))
        if n_turned:
            # (5.18.0) the particle of every cell (int32, -1 none) and per particle kxx kyy kzz kxy kxz kyz (FvCg.cpp)
            np.ascontiguousarray(aniso["aid"], np.int32).tofile(work / "aid.i32")
            Kt = np.asarray(aniso["K"], float).reshape(-1, 3, 3)
            np.ascontiguousarray(np.stack([Kt[:, 0, 0], Kt[:, 1, 1], Kt[:, 2, 2], Kt[:, 0, 1], Kt[:, 0, 2],
                                           Kt[:, 1, 2]], axis=1), np.float64).tofile(work / "kturned.f64")
            lines += [f"mpamr.aid = {_host_path(work / 'aid.i32', cmd)}",
                      f"mpamr.kturned = {_host_path(work / 'kturned.f64', cmd)}", f"mpamr.nturned = {n_turned}"]
        if film:
            lines.append("mpamr.film = 1")
        if plates is not None:
            lines.append(f"mpamr.plates = {float(plates[0])!r} {float(plates[1])!r}")
            lines.append(f"mpamr.u_out = {_host_path(work / 'u.f64', cmd)}")
            if kvox is not None:
                kv3 = kvox if isinstance(kvox, (list, tuple)) else [kvox, kvox, kvox]
                with open(work / "kvox.f64", "wb") as fh:
                    for k_ in kv3:
                        np.ascontiguousarray(k_, np.float64).tofile(fh)
                lines.append(f"mpamr.kvox = {_host_path(work / 'kvox.f64', cmd)}")
            if source is not None:
                (np.ascontiguousarray(source, np.float64) * float(h_m) ** 2).tofile(work / "source.f64")
                lines.append(f"mpamr.heat = {_host_path(work / 'source.f64', cmd)}")
            if x0 is not None and np.shape(x0) == labels.shape:
                np.ascontiguousarray(x0, np.float64).tofile(work / "x0.f64")
                lines.append(f"mpamr.x0 = {_host_path(work / 'x0.f64', cmd)}")
        if n_links:
            # i, j (int64), d (n x 3 float64), g (float64, in the units of vals) one after the other (FvCg.cpp)
            with open(work / "links.bin", "wb") as fh:
                np.ascontiguousarray(links["i"], np.int64).tofile(fh)
                np.ascontiguousarray(links["j"], np.int64).tofile(fh)
                np.ascontiguousarray(np.asarray(links["d"], float).reshape(n_links, 3), np.float64).tofile(fh)
                np.ascontiguousarray(links["g"], np.float64).tofile(fh)
            lines += [f"mpamr.links = {_host_path(work / 'links.bin', cmd)}", f"mpamr.nlinks = {int(n_links)}"]
        fields = flux_h is not None
        # GMRES minimises the residual, the built-in CG the energy-norm error: K, an energy, converges with the
        # residual in GMRES and with its square in CG (192^3 packing, tol 1e-6: built-in K within 3e-9, GMRES within
        # 2e-6). The worker's tolerance is therefore 1000 times tighter, for the built-in solver's accuracy.
        tol_w = float(tol) if cg else max(float(tol) * 1e-3, 1e-11)
        if cg:
            lines.append("mpamr.problem = fv")
        lines += [f"mpamr.dirs = {int(direction)}", f"mpamr.tol = {tol_w!r}",
                  f"mpamr.max_iter = {int(maxiter if cg else min(maxiter, 1000))}", "mpamr.verbose = 2",
                  f"mpamr.result = {_host_path(work / 'result.json', cmd)}"]
        if fields:
            lines.append(f"mpamr.fields = {_host_path(work / 'field', cmd)}")
        lv = os.environ.get("MPSIM_AMR_LEVELS", "").strip()         # development: a fixed number of levels
        if lv:
            lines.append(f"mpamr.levels = {lv}")
        gpu = _is_gpu(cmd)
        slot = None
        if gpu:
            # device memory as the solve needs it (AMReX would take 3/4 of the card at start); the solve's place on
            # the card (_GpuSlot) is its memory limit, and the worker keeps the grid inside it
            lines.append("amrex.the_arena_init_size = 0")
            # the least a solve of this size takes on the card: the adaptive grid keeps every interface at voxel
            # resolution, so a dense structure takes about as many cells as the uniform grid
            least = labels.size * ((CG_BYTES_PER_VOXEL + (CG_TURNED_BYTES if n_turned else 0)
                                    + (CG_FILM_BYTES if film else 0) + (24 if kvox is not None else 0)
                                    + (8 if source is not None else 0)) if cg else AMR_LEAST_BYTES) + 0.1e9
            slot = _GpuSlot(least if cg else labels.size * GPU_BYTES_PER_VOXEL + 0.1e9, should_stop, log, exact=cg)
            slot.__enter__()                   # the place on the card first: the memory free when the solve starts
            turn = slot
            if slot.need < least:
                # (5.17.0) never into shared system memory: until 5.16.0 a solve larger than the card ran there, at
                # the pace of the PCIe bus
                raise NotSupported(f"{labels.size:,} voxels need about {least / 1e9:.1f} GB on the GPU, "
                                   f"{slot.need / 1e9:.1f} GB can be used")
            if not cg:
                lines += _amr_memory(slot.need, labels.size)
        else:
            try:                                       # the grid must fit in the memory free now
                import psutil
                room = 0.8 * psutil.virtual_memory().available
            except Exception:                                           # noqa: BLE001
                room = None
            if room is not None and not cg:
                if room < labels.size * AMR_LEAST_BYTES:
                    raise NotSupported(f"AMReX's multigrid on {labels.size:,} voxels needs about "
                                       f"{labels.size * AMR_LEAST_BYTES / 1e9:.1f} GB, {room / 1e9:.1f} GB can be used")
                lines += _amr_memory(room, labels.size)
        (work / "inputs.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

        nthr = str(int(threads or workers or max(1, (os.cpu_count() or 2) - 1)))
        env = dict(os.environ, OMP_NUM_THREADS=nthr)
        full = list(cmd) + [_host_path(work / "inputs.txt", cmd)]
        if cmd[0] == "wsl.exe":
            full = list(cmd[:-1]) + ["env", f"OMP_NUM_THREADS={nthr}",
                                     cmd[-1], _host_path(work / "inputs.txt", cmd)]
        t0 = time.time()
        proc = subprocess.Popen(full, cwd=str(work), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                encoding="utf-8", errors="replace", env=env, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        history, out_lines = [], []
        stopped = threading.Event()

        def watch():                                   # Stop ends the run at once
            while proc.poll() is None:
                if should_stop is not None and should_stop():
                    stopped.set()
                    proc.kill()
                    return
                time.sleep(0.2)
        threading.Thread(target=watch, daemon=True).start()
        pat_cg = re.compile(r"fv: dir \d+ it (\d+) res ([0-9.eE+-]+)")
        pat = re.compile(r"GMRES: iter = (\d+).*?\(rel\.\)\s*=?\s*([0-9.eE+-]+)|GMRES: iter = (\d+), residual = "
                         r"([0-9.eE+-]+), ([0-9.eE+-]+) \(rel")
        for line in proc.stdout:
            out_lines.append(line.rstrip())
            m = pat_cg.search(line) if cg else pat.search(line)
            if m:
                it = int(m.group(1)) if cg else int(m.group(1) or m.group(3))
                rel = float(m.group(2)) if cg else float(m.group(2) or m.group(5))
                history.append((it, rel))
                if callback is not None:
                    callback(it, rel)
            if log is not None and line.startswith("mpsim_amr:"):
                log("      " + line.strip())
        proc.wait()
        if turn is not None:
            turn.__exit__(None, None, None)
            turn = None
        if stopped.is_set():
            raise InterruptedError
        if proc.returncode != 0:
            if gpu and any("CUDA" in ln for ln in out_lines[-20:]):
                ln = next((x for x in reversed(out_lines) if "CUDA" in x), "")
                m = re.search(r"CUDA error (\d+).*:\s*([^:]+?)[\s!]*$", ln)
                raise _GpuFailed(f"CUDA error {m.group(1)}: {m.group(2)}" if m else ln.strip()[-160:])
            err = [ln for ln in out_lines if "rror" in ln or "Abort" in ln]
            raise WorkerFailed("the AMReX worker failed: " + " | ".join((err or out_lines)[-3:])[-400:])
        res = json.loads((work / "result.json").read_text(encoding="utf-8"))
        if cg and not res.get("fits", True):
            raise NotSupported(f"{labels.size:,} voxels need {res['need_gb']:.1f} GB on the GPU, {res['free_gb']:.1f} GB "
                               f"can be used")
        if n_links and int(res.get("links", -1)) != int(n_links):
            # an older worker reads no links and would return the value without them
            raise NotSupported("this GPU worker takes no links from voxel to voxel (an older build)")
        if n_turned and int(res.get("turned", -1)) != int(n_turned):
            raise NotSupported("this GPU worker takes no turned conductivity tensors (an older build)")
        if film and int(res.get("film", -1)) != 1:
            raise NotSupported("this GPU worker takes no film between walls (an older build)")
        if plates is not None:
            return _plates_result(res, work, labels, len(vals), plates, h_m, flux_h, unit, t0, history,
                                  (vals, rpair, cmask, rcpair, (aniso or {}).get("label_axes"), kvox) if keep_faces
                                  else None)
        rd = res["directions"][0]
        col = np.array([float(v) for v in rd["K"]])     # -<q> = MPSim's column, the mean of k (grad T)
        E = np.asarray(rd["energy"], float)
        tot = max(float(E.sum()), 1e-300)
        if cg:                                          # the value is the energy of the field, as in fvcg.solve: the
            ks = np.array([vals] if kx is None else [kx, ky, kz], float)        # worker's energies are over this scale
            col[direction] = tot * math.sqrt(float(ks.min()) * float(ks.max()))
        out = {
            "column": col,
            "k_eff": float(col[direction]),
            "energy_frac": (E[:nlab] / tot).tolist(),
            "energy_frac_interface": float(E[nlab] / tot),
            "hill_mandel_gap": float(rd["hill_mandel_gap"]),
            "iterations": int(rd["iterations"]), "residual": float(rd["residual"]),
            "converged": bool(rd["converged"]), "seconds": time.time() - t0, "history": history,
            "device": res.get("device", "cpu"), "method_detail": res.get("method"),
            "amr": None if cg else {
                "levels": res["levels"], "levels_tried": res.get("levels_tried"),
                "cells": res["cells_all_levels"], "uniform_cells": res["uniform_cells"],
                "fab_bytes_peak": res.get("fab_bytes_peak"), "grid_seconds": res["seconds"]["grid"]},
            "memory_mb": (1e3 * res["need_gb"]) if cg else (res.get("fab_bytes_peak") or 0) / 1e6,
            "solver": "gpu-cg" if cg else "amrex", "turned": int(res.get("turned", 0)),
            "u": None, "q": None,
        }
        if fields:
            u = np.fromfile(work / f"field_d{int(direction)}_u.f32", np.float32).reshape(n).astype(np.float64)
            q = np.fromfile(work / f"field_d{int(direction)}_q.f32", np.float32).reshape(n + (3,))
            q *= np.float32(1.0 / (n[direction] * flux_h))
            out["u"], out["q"] = u, q
        else:
            out["u"] = None
        return out
    finally:
        if turn is not None:                           # the GPU is free again whatever happened
            turn.__exit__(None, None, None)
        if not keep_dir:
            shutil.rmtree(work, ignore_errors=True)


# ---- FANS through the worker (5.15.0) ------------------------------------------------------------------------------
FANS_BYTES_PER_VOXEL = 72    # (5.17.0) labels 1, x 24, r p 24, the spectra 12, one real component and cuFFT's work space 8
FANS_BYTES_DOUBLE = 120      # everything in double precision, for a tolerance below fanscg.SINGLE_TOL
FILM_BYTES = 176             # (5.18.0) a film element: its voxel 8, dC and db 42 x 4 (42 x 8 + 8 in double precision)
FILM_BYTES_DOUBLE = 344
_FANS_OK = None
_FANSF_OK = None             # (ok, why) of the worker's film elements in this process


def fans_on_gpu():
    """Whether FANS solves here go to the GPU worker: an NVIDIA GPU, the CUDA executable, and the worker's FANS checked
    once against MPSim's own (a 16^3 two-phase cell of contrast 50, a thermal load, in single and in double precision),
    kept like the conduction check."""
    global _FANS_OK
    cmd = _gpu_command()
    if cmd is None:
        return False
    if _stale("fans", _FANS_OK):
        _FANS_OK = _fans_checked(cmd)
        _CHECKED["fans"] = time.time()
    return _FANS_OK[0]


def fans_gpu_note():
    """Why FANS does not run on the GPU here ("" when it does, or when there is no NVIDIA GPU)."""
    return "" if _FANS_OK is None or _FANS_OK[0] else _FANS_OK[1]


def fans_films_on_gpu():
    """(whether FANS with resin films runs on the GPU here, why not) - 5.18.0: the GPU's FANS (fans_on_gpu) and a
    check of the worker's film elements against MPSim's own (fans_film_check), kept like the others."""
    global _FANSF_OK
    if not fans_on_gpu():
        return False, fans_gpu_note()
    cmd = _gpu_command()
    if _stale("fansfilm", _FANSF_OK):
        if _verdict_key(cmd, "fansfilm") is None:
            _FANSF_OK = (False, "the GPU worker is missing")
        else:
            kept = _verdict_kept(cmd, "fansfilm")
            if kept is None:
                ok, why = fans_film_check()
                _verdict_keep(cmd, "fansfilm", ok, "differs" in why, why)
                kept = (ok, why)
            _FANSF_OK = kept
        _CHECKED["fansfilm"] = time.time()
    return _FANSF_OK


class _CheckFilms:
    """Film elements for fans_film_check: the given voxels with stiffnesses and thermal stresses of their own."""

    def __init__(self, idx, Ce, be):
        self.idx, self.Ce, self.be = idx, Ce, be

    def ops(self, C, alpha, labels):
        from . import elfilm as EF
        beta = np.einsum("lij,j->li", C, EF.MV) * np.asarray(alpha, float)[:, None]
        el = np.asarray(labels).reshape(-1)[self.idx].astype(np.int64)
        return EF.FilmOps(labels.shape, self.idx, self.Ce, self.be, el, C, beta)


def fans_film_check():
    """FANS with film elements through the worker against MPSim's own on a small cell (5.18.0): a 17 x 16 x 15 grid
    (odd edges: three colour classes on two axes) of two phases, contrast 50, where 30 % of the voxels carry a
    laminate of their own (Backus, the two phases in layers of random normals and fractions); a shear with a
    temperature change, plain and B-bar elements, in double and in single precision. (ok, why)."""
    from . import elfilm as EF
    from . import fans as FA
    rng = np.random.default_rng(11)
    shape = (17, 16, 15)
    lab = (rng.random(shape) < 0.45).astype(np.int32)
    E, nu, al = [3.0, 150.0], [0.35, 0.2], [60e-6, 5e-6]
    lam = np.array(E) * np.array(nu) / ((1 + np.array(nu)) * (1 - 2 * np.array(nu)))
    mu = np.array(E) / (2 * (1 + np.array(nu)))
    C = np.array([FA.iso_C(l, m) for l, m in zip(lam, mu)])
    beta = np.einsum("lij,j->li", C, EF.MV) * np.array(al)[:, None]
    idx = np.sort(rng.choice(lab.size, int(0.3 * lab.size), replace=False)).astype(np.int64)
    m = len(idx)
    own = lab.reshape(-1)[idx]
    phis = rng.uniform(0.05, 0.6, m)
    Cs = np.stack([C[own], C[1 - own]])
    bs = np.stack([beta[own], beta[1 - own]])
    Ce, be = EF.laminate_n(Cs, bs, np.stack([1.0 - phis, phis]), rng.normal(size=(m, 3)))
    films = _CheckFilms(idx, Ce, be)
    load = (np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.001]), 1.0)
    dev, ok, on = 0.0, True, True
    try:
        for bbar in (False, True):
            ref = FA.FANS(lab, E, nu, al, worker=False, bbar=bbar, films=films)
            s_ref, _, sig_ref = ref.solve(load[0], load[1], 1e-10, 3000, keep_stress=True)
            gpu = FA.FANS(lab, E, nu, al, worker=True, bbar=bbar, films=films)
            for tol, most in ((1e-10, 1e-6), (1e-6, 1e-5)):
                res = fans_batch(gpu, [(load[0], load[1], None)], tol, 3000, keep_stress=True)
                d = float(np.abs(np.asarray(res[0]["sbar"]) - s_ref).max() / max(np.abs(s_ref).max(), 1e-300))
                ds = float(np.abs(res[0]["stress"] - sig_ref).max() / max(np.abs(sig_ref).max(), 1e-300))
                dev = max(dev, d, 1e-1 * ds)
                on = on and (res[0]["device"] == "gpu" or bool(os.environ.get("MPSIM_AMR_AS_GPU")))
                ok = ok and on and d < most and ds < 10 * most and int(res[0].get("films", -1)) == m
        why = "" if ok else (f"the GPU worker's FANS with films differs from MPSim's by {dev:.1e}" if on
                             else "the worker did not run on the GPU")
    except _GpuFailed as e:
        ok, why = False, str(e)
    except Exception as e:                                              # noqa: BLE001
        ok, why = False, f"{type(e).__name__}: {e}"[:300]
    return ok, why


def _film_classes(idx, shape):
    """The colour class (0 .. 26) of every film element: per axis 0 even, 1 odd, 2 the last of an odd edge - elements
    of one class share no node (fans._classes along every axis)."""
    n0, n1, n2 = shape
    out = np.zeros(len(idx), np.int64)
    for a, n in ((idx // (n1 * n2), n0), ((idx // n2) % n1, n1), (idx % n2, n2)):
        c = a % 2
        if n % 2:
            c = np.where(a == n - 1, 2, c)
        out = out * 3 + c
    return out


def _write_films(fo, path, single):
    """The film elements of FilmOps fo for the worker (Fans.cpp): sorted by colour class and voxel; their voxels, dC =
    C_e - C_label and db = b_e - beta_label in float32 (single) or float64, written in parts. Returns the classes'
    offsets (28)."""
    cls = _film_classes(fo.idx, fo.shape)
    order = np.argsort(cls, kind="stable")                              # fo.idx is sorted: by voxel within a class
    start = np.searchsorted(cls[order], np.arange(28))
    dt = np.float32 if single else np.float64
    part = 1 << 21
    with open(path, "wb") as fh:
        np.ascontiguousarray(fo.idx[order], np.int64).tofile(fh)
        for s0 in range(0, len(order), part):
            o = order[s0:s0 + part]
            (fo.Ce[o].astype(np.float64) - fo.C[fo.el[o]]).astype(dt).tofile(fh)
        for s0 in range(0, len(order), part):
            o = order[s0:s0 + part]
            (fo.be[o].astype(np.float64) - fo.beta[fo.el[o]]).astype(dt).tofile(fh)
    return start


def _fans_checked(cmd):
    if _verdict_key(cmd, "fans") is None:
        return False, "the GPU worker is missing"
    kept = _verdict_kept(cmd, "fans")
    if kept is not None:
        return kept
    ok, why = fans_self_check()
    _verdict_keep(cmd, "fans", ok, "differs" in why, why)
    return ok, why


def fans_self_check():
    """FANS through the worker against MPSim's own on a small cell: (ok, why)."""
    from . import fans as FA
    rng = np.random.default_rng(3)
    lab = (rng.random((16, 16, 16)) < 0.4).astype(np.int32)
    try:
        ref = FA.FANS(lab, [3.0, 150.0], [0.35, 0.2], [60e-6, 5e-6], worker=False)
        s_ref, _, _ = ref.solve(np.array([0, 0, 0, 0, 0, 0.001]), 1.0, 1e-10, 2000)
        gpu = FA.FANS(lab, [3.0, 150.0], [0.35, 0.2], [60e-6, 5e-6], worker=True)
        dev, ok = 0.0, True
        for tol, most in ((1e-10, 1e-6), (1e-6, 1e-5)):
            res = fans_batch(gpu, [(np.array([0, 0, 0, 0, 0, 0.001]), 1.0, None)], tol, 2000)
            d = float(np.abs(np.asarray(res[0]["sbar"]) - s_ref).max() / max(np.abs(s_ref).max(), 1e-300))
            dev = max(dev, d)
            on = res[0]["device"] == "gpu" or bool(os.environ.get("MPSIM_AMR_AS_GPU"))
            ok = ok and on and d < most
        why = "" if ok else (f"the GPU worker's FANS differs from MPSim's by {dev:.1e}" if on else "the worker did not run on the GPU")
    except _GpuFailed as e:
        ok, why = False, str(e)
    except Exception as e:                                              # noqa: BLE001
        ok, why = False, f"{type(e).__name__}: {e}"[:300]
    return ok, why


def fans_batch(sol, loads, tol, maxiter, callback=None, should_stop=None, keep_stress=False, keep_strain=False,
               keep_disp=False, eig=None, log=None, keep_dir=None):
    """The loads [(E_voigt, dT, x0 or None), ...] of one FANS structure (fans.FANS: its labels, element matrices,
    reference medium) solved by the worker in one run: a list of {"sbar", "iterations", "residual", "converged",
    "seconds", "device", "disp", "stress", "strain"} (fields as asked, else None). callback(l, it, res).
    NotSupported when the GPU's free memory is too small."""
    from . import fanscg as FC
    cmd = _gpu_command() or executable()                # whatever became of the adaptive grid on the GPU
    if cmd is None:
        raise NotSupported("the AMReX worker is not installed")
    lab = np.ascontiguousarray(sol.lab, dtype=np.uint8)
    n = lab.shape
    nv = lab.size
    work = Path(keep_dir) if keep_dir else Path(worktmp.make("fans"))
    work.mkdir(parents=True, exist_ok=True)
    turn = None
    try:
        lab.tofile(work / "labels.u8")
        np.ascontiguousarray(sol.Kmat, dtype=np.float64).tofile(work / "kmat.f64")
        np.ascontiguousarray(sol.Bbar, dtype=np.float64).tofile(work / "bbar.f64")
        np.ascontiguousarray(sol.C, dtype=np.float64).tofile(work / "cmat.f64")
        np.ascontiguousarray(sol.alpha, dtype=np.float64).tofile(work / "alpha.f64")
        np.concatenate([a.ravel() for a in FC.symbol(np.asarray(sol.M, float))]).tofile(work / "symbol.f64")
        single = FC.real_type(tol) is np.float32
        hp = lambda name: _host_path(work / name, cmd)                  # noqa: E731
        lines = ["mpamr.problem = fans", f"fans.labels = {hp('labels.u8')}", f"fans.n = {n[0]} {n[1]} {n[2]}",
                 f"fans.nmat = {len(sol.C)}", f"fans.kmat = {hp('kmat.f64')}", f"fans.bbar = {hp('bbar.f64')}",
                 f"fans.cmat = {hp('cmat.f64')}", f"fans.alpha = {hp('alpha.f64')}", f"fans.symbol = {hp('symbol.f64')}",
                 f"fans.single = {int(single)}",
                 f"fans.nload = {len(loads)}", f"fans.tol = {float(tol)!r}", f"fans.maxiter = {int(maxiter)}",
                 f"fans.keep_disp = {int(bool(keep_disp))}", f"fans.keep_stress = {int(bool(keep_stress))}",
                 f"fans.keep_strain = {int(bool(keep_strain))}", f"fans.out = {hp('field')}",
                 f"fans.result = {hp('result.json')}"]
        if eig is not None:
            np.ascontiguousarray(eig, dtype=np.float64).tofile(work / "eig.f64")
            lines.append(f"fans.eig = {hp('eig.f64')}")
        fo = getattr(sol, "films", None)
        n_film = 0 if fo is None else int(fo.n)
        if n_film:
            # (5.18.0) the resin films' elements (elfilm.FilmOps)
            from . import elfilm as EF
            start = _write_films(fo, work / "film.bin", single)
            D, Dc = EF.gauss_derivs()
            np.concatenate([D.ravel(), Dc.ravel()]).astype(np.float64).tofile(work / "film_d.f64")
            lines += [f"fans.nfilm = {n_film}", f"fans.film = {hp('film.bin')}", f"fans.film_d = {hp('film_d.f64')}",
                      "fans.film_start = " + " ".join(str(int(v)) for v in start),
                      f"fans.film_bbar = {int(bool(getattr(fo, 'bbar', False)))}"]
        for l, (E, dT, x0) in enumerate(loads):
            lines.append(f"fans.load_{l} = " + " ".join(repr(float(v)) for v in np.asarray(E, float)) +
                         f" {float(dT)!r}")
            if x0 is not None and np.shape(x0) == (3,) + n:
                np.ascontiguousarray(x0, dtype=np.float64).tofile(work / f"x0_{l}.f64")
                lines.append(f"fans.x0_{l} = {hp(f'x0_{l}.f64')}")
        gpu = _is_gpu(cmd)
        if gpu:
            lines.append("amrex.the_arena_init_size = 0")
            want = (nv * ((FANS_BYTES_PER_VOXEL if single else FANS_BYTES_DOUBLE) + (8 if eig is not None else 0))
                    + n_film * (FILM_BYTES if single else FILM_BYTES_DOUBLE) + 3e8)
            turn = _GpuSlot(want, should_stop, log, exact=True)
            turn.__enter__()                   # the place on the card first (5.16.0)
            if turn.need < want:
                # one that does not fit the memory free runs on the CPU (in shared system memory it would crawl)
                raise NotSupported(f"elasticity on {nv:,} voxels needs {want / 1e9:.1f} GB on the GPU, "
                                   f"{turn.need / 1e9:.1f} GB can be used")
        (work / "inputs.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        try:
            import numba
            nthr = str(int(numba.get_num_threads()))
        except Exception:                                               # noqa: BLE001
            nthr = str(max(1, (os.cpu_count() or 2) - 1))
        env = dict(os.environ, OMP_NUM_THREADS=nthr)
        full = list(cmd) + [_host_path(work / "inputs.txt", cmd)]
        if cmd[0] == "wsl.exe":
            full = list(cmd[:-1]) + ["env", f"OMP_NUM_THREADS={nthr}", cmd[-1],
                                     _host_path(work / "inputs.txt", cmd)]
        proc = subprocess.Popen(full, cwd=str(work), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                encoding="utf-8", errors="replace", env=env, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        stopped = threading.Event()

        def watch():
            while proc.poll() is None:
                if should_stop is not None and should_stop():
                    stopped.set()
                    proc.kill()
                    return
                time.sleep(0.2)
        threading.Thread(target=watch, daemon=True).start()
        pat = re.compile(r"fans: load (\d+) it (\d+) res ([0-9.eE+-]+)")
        out_lines = []
        for line in proc.stdout:
            out_lines.append(line.rstrip())
            m = pat.search(line)
            if m and callback is not None:
                callback(int(m.group(1)), int(m.group(2)), float(m.group(3)))
        proc.wait()
        if turn is not None:
            turn.__exit__(None, None, None)
            turn = None
        if stopped.is_set():
            raise InterruptedError
        if proc.returncode != 0:
            if gpu and any("CUDA" in ln for ln in out_lines[-20:]):
                raise _GpuFailed(next((x for x in reversed(out_lines) if "CUDA" in x), "")[-200:])
            err = [ln for ln in out_lines if "rror" in ln or "Abort" in ln]
            raise WorkerFailed("the AMReX worker (FANS) failed: " + " | ".join((err or out_lines)[-3:])[-400:])
        res = json.loads((work / "result.json").read_text(encoding="utf-8"))
        if not res.get("fits", True):
            raise NotSupported(f"elasticity on {nv:,} voxels needs {res['need_gb']:.1f} GB on the GPU, "
                               f"{res['free_gb']:.1f} GB can be used")
        if n_film and int(res.get("films", -1)) != n_film:
            # an older worker reads no films and would return the stiffness without them
            raise NotSupported("this GPU worker takes no resin films (an older build)")
        out = []
        for l, rl in enumerate(res["loads"]):
            def field(tag, nc, l=l):
                for ext, dt in (("f64", np.float64), ("f32", np.float32)):
                    fp = work / f"field_{l}_{tag}.{ext}"
                    if fp.exists():
                        return np.fromfile(fp, dt).reshape((nc,) + n)
                return None
            out.append(dict(rl, device=res.get("device", "cpu"), films=int(res.get("films", 0)),
                            disp=field("disp", 3) if keep_disp else None,
                            stress=field("stress", 6) if keep_stress else None,
                            strain=field("strain", 6) if keep_strain else None))
        return out
    finally:
        if turn is not None:
            turn.__exit__(None, None, None)
        if not keep_dir:
            shutil.rmtree(work, ignore_errors=True)
