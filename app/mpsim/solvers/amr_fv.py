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
does not take (a film, particles whose tensors are turned in the box) raises NotSupported and the caller uses the
built-in solver.

Executable: the environment variable MPSIM_AMR_EXE, else app/bin/mpsim_amr_cuda.exe when an NVIDIA GPU is present,
else app/bin/mpsim_amr_cpu.exe (mpsim_amr on Linux). "wsl:<path>" runs a Linux build through WSL (development).
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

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
    ok, why = _gpu_checked(cmd)
    _GPU_OK = ok
    if not ok:
        _GPU_FAILED, _EXE = why or "the check against the built-in solver failed", None
        return False
    return True


def _gpu_checked(cmd):
    """The GPU worker against the built-in finite volume on a small three-phase cell (contrast 150, an interface
    resistance, contact faces, resin films of every class): the columns must agree to 1e-6. The answer is kept per executable (path, size,
    date) in the temporary folder, so it is found once per installation."""
    exe = Path(cmd[-1])
    try:
        st = exe.stat()
        key = f"{exe.resolve()}|{st.st_size}|{int(st.st_mtime)}|{_gpu_id()}"
    except OSError:
        return False, "the GPU worker is missing"
    f = Path(tempfile.gettempdir()) / "mpsim_amr_gpu_check.json"
    try:
        d = json.loads(f.read_text(encoding="utf-8"))
        if d.get("key") == key:
            return bool(d.get("ok")), str(d.get("reason") or "")
    except Exception:                                                   # noqa: BLE001
        pass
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
    try:
        ref = CD.solve_direction(lab, vals, 2, tol=1e-9, rpair=rp, cmask=cm, rcpair=rc)
        r = _solve_direction(lab, vals, 2, tol=1e-9, rpair=rp, cmask=cm, rcpair=rc, h_um=1.0)
        dev = float(np.abs(np.asarray(r["column"]) - ref["column"]).max() / abs(ref["k_eff"]))
        ok = r.get("device") == "gpu" and dev < 1e-6
        why = "" if ok else (f"the GPU worker's value differs from the built-in solver's by {dev:.1e}"
                             if r.get("device") == "gpu" else "the worker did not run on the GPU")
    except _GpuFailed as e:
        ok, why = False, str(e)
    except Exception as e:                                              # noqa: BLE001
        ok, why = False, f"{type(e).__name__}: {e}"[:300]
    try:
        f.write_text(json.dumps({"key": key, "ok": ok, "reason": why, "time": time.strftime("%Y-%m-%d %H:%M")}),
                     encoding="utf-8")
    except OSError:
        pass
    return ok, why


# GPU solves side by side: at most this many, and only as many as the card's memory holds. Kernels of different
# processes do not run at the same time on a GPU (the driver gives each its time slices; NVIDIA's MPS, which would
# let them share, is Linux only), so two large solves together take as long as one after the other; what runs side
# by side is each solve's work on the CPU - starting the worker, CUDA, reading the structure, building the grid -
# a large share of a small or medium solve.
GPU_MAX_SOLVES = 3
GPU_BYTES_PER_VOXEL = 400        # the worker's uniform grid with GMRES (8 (restart + 20) bytes per cell)
GPU_SHARE = 0.80                 # of the card's memory for MPSim's solves (the display and other programs keep the rest)
GPU_FREE_SHARE = 0.85            # of the memory free when a solve starts, at most (5.16.0, below)
GPU_MIN_BYTES = 0.25e9           # a solve that would have less than this on the card runs on the CPU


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
    reserves all of it and runs alone. Entries of processes that ended (also by Stop) are dropped."""

    def __init__(self, nbytes, should_stop=None, log=None):
        total = _gpu_total_bytes()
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
    """A path the worker can open (WSL sees C:\\x as /mnt/c/x)."""
    s = str(p.resolve())
    if cmd and cmd[0] == "wsl.exe":
        s = s.replace("\\", "/")
        return "/mnt/" + s[0].lower() + s[2:]
    return s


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


def _solve_direction(labels, vals, direction, rpair=None, tol=1e-7, maxiter=20000, callback=None, should_stop=None,
                     workers=None, cmask=None, rcpair=None, flux_h=None, film=False, aniso=None, h_um=1.0,
                     keep_dir=None, log=None, threads=None):
    cmd = executable()
    if cmd is None:
        raise NotSupported("the AMReX worker is not installed")
    if film:
        raise NotSupported("a film (insulated or fixed faces through z) is solved by the built-in finite volume")
    kx = ky = kz = None
    vals = np.asarray(vals, float)
    nlab = len(vals)
    if aniso is not None:
        if aniso.get("aid") is not None and len(aniso.get("K", [])):
            raise NotSupported("particles whose conductivity tensors are turned in the box (cross terms)")
        la = aniso.get("label_axes") or {}
        kx, ky, kz = vals.copy(), vals.copy(), vals.copy()
        for lab, ax in la.items():
            kx[int(lab)], ky[int(lab)], kz[int(lab)] = (float(v) for v in ax)
    if np.any(vals <= 0):
        raise NotSupported("a phase of zero conductivity")
    labels = np.ascontiguousarray(labels, dtype=np.uint8)
    n = labels.shape
    work = Path(keep_dir) if keep_dir else Path(tempfile.mkdtemp(prefix="mpsim_amr_"))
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
        fields = flux_h is not None
        # GMRES minimises the residual, the built-in CG the energy-norm error: K, an energy, converges with the
        # residual in GMRES and with its square in CG (192^3 packing, tol 1e-6: built-in K within 3e-9, GMRES within
        # 2e-6). The worker's tolerance is therefore 1000 times tighter, for the built-in solver's accuracy.
        tol_w = max(float(tol) * 1e-3, 1e-11)
        lines += [f"mpamr.dirs = {int(direction)}", f"mpamr.tol = {tol_w!r}",
                  f"mpamr.max_iter = {int(min(maxiter, 1000))}", "mpamr.verbose = 2",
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
            slot = _GpuSlot(labels.size * GPU_BYTES_PER_VOXEL, should_stop, log)
            slot.__enter__()                   # the place on the card first: the memory free when the solve starts
            turn = slot
            if slot.need < GPU_MIN_BYTES:
                raise NotSupported(f"only {slot.need / 1e9:.2f} GB free on the GPU")
            lines.append(f"mpamr.mem_gb = {slot.need / 1e9:.3f}")
        else:
            try:                                       # the grid must fit in the memory free now (several levels
                import psutil                          # when the uniform grid does not)
                lines.append(f"mpamr.mem_gb = {0.8 * psutil.virtual_memory().available / 1e9:.3f}")
            except Exception:                                           # noqa: BLE001
                pass
        (work / "inputs.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

        nthr = str(int(threads or workers or max(1, (os.cpu_count() or 2) - 1)))
        env = dict(os.environ, OMP_NUM_THREADS=nthr)
        full = list(cmd) + [_host_path(work / "inputs.txt", cmd)]
        if cmd[0] == "wsl.exe":
            full = list(cmd[:-1]) + ["env", f"OMP_NUM_THREADS={nthr}",
                                     cmd[-1], _host_path(work / "inputs.txt", cmd)]
        t0 = time.time()
        proc = subprocess.Popen(full, cwd=str(work), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                env=env, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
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
        pat = re.compile(r"GMRES: iter = (\d+).*?\(rel\.\)\s*=?\s*([0-9.eE+-]+)|GMRES: iter = (\d+), residual = "
                         r"([0-9.eE+-]+), ([0-9.eE+-]+) \(rel")
        for line in proc.stdout:
            out_lines.append(line.rstrip())
            m = pat.search(line)
            if m:
                it = int(m.group(1) or m.group(3))
                rel = float(m.group(2) or m.group(5))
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
        rd = res["directions"][0]
        col = np.array([float(v) for v in rd["K"]])     # -<q> = MPSim's column, the mean of k (grad T)
        E = np.asarray(rd["energy"], float)
        tot = max(float(E.sum()), 1e-300)
        out = {
            "column": col,
            "k_eff": float(rd["K"][direction]),
            "energy_frac": (E[:nlab] / tot).tolist(),
            "energy_frac_interface": float(E[nlab] / tot),
            "hill_mandel_gap": float(rd["hill_mandel_gap"]),
            "iterations": int(rd["iterations"]), "residual": float(rd["residual"]),
            "converged": bool(rd["converged"]), "seconds": time.time() - t0, "history": history,
            "device": res.get("device", "cpu"), "method_detail": res.get("method"),
            "amr": {"levels": res["levels"], "levels_tried": res.get("levels_tried"),
                    "cells": res["cells_all_levels"], "uniform_cells": res["uniform_cells"],
                    "fab_bytes_peak": res.get("fab_bytes_peak"), "grid_seconds": res["seconds"]["grid"]},
            "memory_mb": (res.get("fab_bytes_peak") or 0) / 1e6,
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
FANS_BYTES_PER_VOXEL = 300   # x, p, r, z, q, b (3 each), the spectrum, labels and cuFFT's work space
_FANS_OK = None


def fans_on_gpu():
    """Whether FANS solves here go to the GPU worker: on_gpu() and the worker's FANS checked once against MPSim's own
    (a 16^3 two-phase cell of contrast 50, a thermal load; the mean stresses must agree to 1e-6), kept like the
    conduction check."""
    global _FANS_OK
    if not on_gpu():
        return False
    if _FANS_OK is None:
        _FANS_OK = _fans_checked(executable())[0]
    return _FANS_OK


def _fans_checked(cmd):
    exe = Path(cmd[-1])
    try:
        st = exe.stat()
        key = f"{exe.resolve()}|{st.st_size}|{int(st.st_mtime)}|{_gpu_id()}|fans"
    except OSError:
        return False, "the GPU worker is missing"
    f = Path(tempfile.gettempdir()) / "mpsim_amr_gpu_check_fans.json"
    try:
        d = json.loads(f.read_text(encoding="utf-8"))
        if d.get("key") == key:
            return bool(d.get("ok")), str(d.get("reason") or "")
    except Exception:                                                   # noqa: BLE001
        pass
    ok, why = fans_self_check()
    try:
        f.write_text(json.dumps({"key": key, "ok": ok, "reason": why, "time": time.strftime("%Y-%m-%d %H:%M")}),
                     encoding="utf-8")
    except OSError:
        pass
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
        res = fans_batch(gpu, [(np.array([0, 0, 0, 0, 0, 0.001]), 1.0, None)], 1e-10, 2000)
        s_w = np.asarray(res[0]["sbar"])
        dev = float(np.abs(s_w - s_ref).max() / max(np.abs(s_ref).max(), 1e-300))
        ok = res[0]["device"] == "gpu" and dev < 1e-6
        why = "" if ok else (f"the GPU worker's FANS differs from MPSim's by {dev:.1e}" if res[0]["device"] == "gpu"
                             else "the worker did not run on the GPU")
    except _GpuFailed as e:
        ok, why = False, str(e)
    except Exception as e:                                              # noqa: BLE001
        ok, why = False, f"{type(e).__name__}: {e}"[:300]
    return ok, why


def fans_batch(sol, loads, tol, maxiter, callback=None, should_stop=None, keep_stress=False, keep_strain=False,
               keep_disp=False, eig=None, log=None, keep_dir=None):
    """The loads [(E_voigt, dT, x0 or None), ...] of one FANS structure (fans.FANS: its labels, element matrices,
    reference medium) solved by the worker in one run: a list of {"sbar", "iterations", "residual", "converged",
    "seconds", "device", "disp", "stress", "strain"} (fields as asked, else None). callback(l, it, res)."""
    cmd = executable()
    if cmd is None:
        raise NotSupported("the AMReX worker is not installed")
    lab = np.ascontiguousarray(sol.lab, dtype=np.uint8)
    n = lab.shape
    nv = lab.size
    work = Path(keep_dir) if keep_dir else Path(tempfile.mkdtemp(prefix="mpsim_fans_"))
    work.mkdir(parents=True, exist_ok=True)
    turn = None
    try:
        lab.tofile(work / "labels.u8")
        np.ascontiguousarray(sol.Kmat, dtype=np.float64).tofile(work / "kmat.f64")
        np.ascontiguousarray(sol.Bbar, dtype=np.float64).tofile(work / "bbar.f64")
        np.ascontiguousarray(sol.C, dtype=np.float64).tofile(work / "cmat.f64")
        np.ascontiguousarray(sol.alpha, dtype=np.float64).tofile(work / "alpha.f64")
        np.ascontiguousarray(sol.M, dtype=np.float64).tofile(work / "ref.f64")
        hp = lambda name: _host_path(work / name, cmd)                  # noqa: E731
        lines = ["mpamr.problem = fans", f"fans.labels = {hp('labels.u8')}", f"fans.n = {n[0]} {n[1]} {n[2]}",
                 f"fans.nmat = {len(sol.C)}", f"fans.kmat = {hp('kmat.f64')}", f"fans.bbar = {hp('bbar.f64')}",
                 f"fans.cmat = {hp('cmat.f64')}", f"fans.alpha = {hp('alpha.f64')}", f"fans.ref = {hp('ref.f64')}",
                 f"fans.nload = {len(loads)}", f"fans.tol = {float(tol)!r}", f"fans.maxiter = {int(maxiter)}",
                 f"fans.keep_disp = {int(bool(keep_disp))}", f"fans.keep_stress = {int(bool(keep_stress))}",
                 f"fans.keep_strain = {int(bool(keep_strain))}", f"fans.out = {hp('field')}",
                 f"fans.result = {hp('result.json')}"]
        if eig is not None:
            np.ascontiguousarray(eig, dtype=np.float64).tofile(work / "eig.f64")
            lines.append(f"fans.eig = {hp('eig.f64')}")
        for l, (E, dT, x0) in enumerate(loads):
            lines.append(f"fans.load_{l} = " + " ".join(repr(float(v)) for v in np.asarray(E, float)) +
                         f" {float(dT)!r}")
            if x0 is not None and np.shape(x0) == (3,) + n:
                np.ascontiguousarray(x0, dtype=np.float64).tofile(work / f"x0_{l}.f64")
                lines.append(f"fans.x0_{l} = {hp(f'x0_{l}.f64')}")
        gpu = _is_gpu(cmd)
        if gpu:
            lines.append("amrex.the_arena_init_size = 0")
            more = (6 if keep_stress else 0) + (6 if keep_strain else 0)
            want = nv * (FANS_BYTES_PER_VOXEL + 8 * more)
            turn = _GpuSlot(want, should_stop, log)
            turn.__enter__()                   # the place on the card first (5.16.0)
            if turn.need < want:
                # FANS keeps one uniform grid: one that does not fit the memory free runs on the CPU (in shared system
                # memory it would crawl)
                raise NotSupported(f"FANS needs {want / 1e9:.1f} GB on the GPU, {turn.need / 1e9:.1f} GB are free")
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
                                env=env, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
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
        out = []
        for l, rl in enumerate(res["loads"]):
            def field(tag, nc, l=l):
                fp = work / f"field_{l}_{tag}.f64"
                return np.fromfile(fp, np.float64).reshape((nc,) + n) if fp.exists() else None
            out.append(dict(rl, device=res.get("device", "cpu"),
                            disp=field("disp", 3) if keep_disp else None,
                            stress=field("stress", 6) if keep_stress else None,
                            strain=field("strain", 6) if keep_strain else None))
        return out
    finally:
        if turn is not None:
            turn.__exit__(None, None, None)
        if not keep_dir:
            shutil.rmtree(work, ignore_errors=True)
