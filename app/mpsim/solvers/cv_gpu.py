"""The EMI sweep's complex admittivities on the GPU (5.18.0): complex_cond.solve for many cases in one run of the worker.

The worker (amr/src/CvCg.cpp, mpamr.problem = cv) solves the same finite volume in complex arithmetic with the same
conjugate orthogonal conjugate gradients and the same Fourier preconditioner as complex_cond.py, periodic or a film
with insulated faces, with the contact faces, resin films and contact links of the voxel solves. A frequency sweep is
one run: the structure goes to the card once, then every frequency and direction is solved.

Before its first use for an executable, GPU and driver the worker solves two small cases that must agree with the CPU's
to 1e-6 (self_check; kept like the other checks, amr_fv._verdict_keep). A sweep the card's memory does not hold, a grid
smaller than CV_MIN voxels and fixed-potential boundaries are solved on the CPU.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import threading
import time
from pathlib import Path

import numpy as np

from .. import worktmp
from . import amr_fv as AF

CV_MIN = 60 ** 3                # the worker's start (about 2 s) costs more than a smaller grid's sweep
BYTES_PER_VOXEL = 76            # u r p in double 48, the two parts in single 8, the FFT 8 + 8 work, labels 2
_OK = None


def on_gpu():
    """(whether the sweep runs on the GPU here, why not; ("", False) without an NVIDIA GPU)."""
    global _OK
    cmd = AF._gpu_command()
    if cmd is None:
        return False, ""
    if AF._stale("cv", _OK):
        if AF._verdict_key(cmd, "cv") is None:
            _OK = (False, "the GPU worker is missing")
        else:
            kept = AF._verdict_kept(cmd, "cv")
            if kept is None:
                ok, why = self_check()
                AF._verdict_keep(cmd, "cv", ok, "differ" in why, why)
                kept = (ok, why)
            _OK = kept
        AF._CHECKED["cv"] = time.time()
    return _OK


def wanted(nvox, bc="periodic"):
    if os.environ.get("MPSIM_EMI_GPU", "auto").strip().lower() == "off" or bc not in ("periodic", "film"):
        return False
    return nvox >= CV_MIN and on_gpu()[0]


def _case(labels, c):
    """One case over its own scale: (scale, the case's numbers in the worker's order)."""
    from .complex_cond import reference
    scale, vxs, k0 = reference(labels, c.get("kap"), c.get("vx"))
    rc = np.zeros(0, np.complex128) if c.get("rcpair") is None else np.asarray(c["rcpair"], np.complex128) * scale
    g = np.zeros(0, np.complex128) if not _n_links(c) else np.asarray(c["links"]["g"], np.complex128) / scale
    z = np.concatenate([[k0], vxs.ravel(), rc.ravel(), g])
    return scale, np.concatenate([[float(c["d"])], z.view(np.float64)])


def _n_links(c):
    return 0 if c.get("links") is None else len(c["links"]["i"])


def batch(labels, cases, cmask=None, film=False, tol=1e-7, maxiter=20000, callback=None, should_stop=None, log=None):
    """The cases [{"d": direction, "kap": value per label or "vx": (3, labels), "rcpair", "links"}, ...] on one structure:
    a list of complex_cond.solve's results. The cases share the links' cells (their conductances may differ) and the shape
    of the contact table. callback(case, it, res)."""
    cmd = AF._gpu_command() or AF.executable()
    if cmd is None:
        raise AF.NotSupported("the AMReX worker is not installed")
    lab = np.ascontiguousarray(labels, dtype=np.uint8)
    n, nv, nlab = lab.shape, lab.size, int(np.shape(cases[0]["vx"] if cases[0].get("vx") is not None else cases[0]["kap"])[-1])
    use_c = cmask is not None and cases[0].get("rcpair") is not None
    if not use_c:
        cases = [dict(c, rcpair=None) for c in cases]
    ncls = 0 if not use_c else (1 if np.ndim(cases[0]["rcpair"]) == 2 else int(np.shape(cases[0]["rcpair"])[2]))
    nl = _n_links(cases[0])
    for c in cases:
        if _n_links(c) != nl or (nl and not (np.array_equal(c["links"]["i"], cases[0]["links"]["i"])
                                             and np.array_equal(c["links"]["j"], cases[0]["links"]["j"]))):
            raise AF.NotSupported("the cases' contact links differ")
    made = [_case(lab, c) for c in cases]
    work = Path(worktmp.make("cv"))
    turn = None
    try:
        hp = lambda name: AF._host_path(work / name, cmd)                                       # noqa: E731
        lab.tofile(work / "labels.u8")
        np.concatenate([m[1] for m in made]).tofile(work / "cases.f64")
        lines = ["mpamr.problem = cv", f"mpamr.labels = {hp('labels.u8')}", f"mpamr.n = {n[0]} {n[1]} {n[2]}",
                 f"mpamr.nlab = {nlab}", f"mpamr.ncase = {len(cases)}", f"mpamr.cases = {hp('cases.f64')}",
                 f"mpamr.film = {int(bool(film))}", f"mpamr.tol = {float(tol)!r}", f"mpamr.max_iter = {int(maxiter)}",
                 f"mpamr.result = {hp('result.json')}"]
        if use_c:
            np.ascontiguousarray(cmask, dtype=np.uint8).tofile(work / "cmask.u8")
            lines += [f"mpamr.cmask = {hp('cmask.u8')}", f"mpamr.ncls = {ncls}"]
        if nl:
            L = cases[0]["links"]
            with open(work / "links.bin", "wb") as fh:
                fh.write(np.asarray(L["i"], np.int64).tobytes())
                fh.write(np.asarray(L["j"], np.int64).tobytes())
                fh.write(np.ascontiguousarray(L["d"], np.float64).tobytes())
            lines += [f"mpamr.links = {hp('links.bin')}", f"mpamr.nlinks = {nl}"]
        gpu = AF._is_gpu(cmd)
        if gpu:
            lines.append("amrex.the_arena_init_size = 0")
            want = nv * (BYTES_PER_VOXEL + (16 if film else 0)) + 56.0 * nl + 3e8
            turn = AF._GpuSlot(want, should_stop, log, exact=True)
            turn.__enter__()
            if turn.need < want:
                raise AF.NotSupported(f"the sweep on {nv:,} voxels needs {want / 1e9:.1f} GB on the GPU, "
                                      f"{turn.need / 1e9:.1f} GB can be used")
        (work / "inputs.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        try:
            import numba
            nthr = str(int(numba.get_num_threads()))
        except Exception:                                                # noqa: BLE001
            nthr = str(max(1, (os.cpu_count() or 2) - 1))
        full = list(cmd) + [hp("inputs.txt")]
        if cmd[0] == "wsl.exe":
            full = list(cmd[:-1]) + ["env", f"OMP_NUM_THREADS={nthr}", cmd[-1], hp("inputs.txt")]
        t0 = time.time()
        proc = subprocess.Popen(full, cwd=str(work), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
                                env=dict(os.environ, OMP_NUM_THREADS=nthr),
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        stopped = threading.Event()

        def watch():
            while proc.poll() is None:
                if should_stop is not None and should_stop():
                    stopped.set()
                    proc.kill()
                    return
                time.sleep(0.2)
        threading.Thread(target=watch, daemon=True).start()
        pat, out = re.compile(r"cv: case (\d+) it (\d+) res ([0-9.eE+-]+)"), []
        for line in proc.stdout:
            out.append(line.rstrip())
            m = pat.search(line)
            if m and callback is not None:
                callback(int(m.group(1)), int(m.group(2)), float(m.group(3)))
        proc.wait()
        if stopped.is_set():
            raise InterruptedError
        if proc.returncode != 0:
            if gpu and any("CUDA" in ln for ln in out[-20:]):
                raise AF._GpuFailed(next((x for x in reversed(out) if "CUDA" in x), "")[-200:])
            err = [ln for ln in out if "rror" in ln or "Abort" in ln]
            raise AF.WorkerFailed("the AMReX worker (complex admittivity) failed: " + " | ".join((err or out)[-3:])[-400:])
        fr = work / "result.json"
        if not fr.exists():
            raise AF.NotSupported("this worker does not solve the complex admittivity (an older build)")
        res = json.loads(fr.read_text(encoding="utf-8"))
        if not res.get("fits", True):
            raise AF.NotSupported(f"the sweep on {nv:,} voxels needs {res['need_gb']:.1f} GB on the GPU, "
                                  f"{res['free_gb']:.1f} GB can be used")
        if len(res.get("cases") or []) != len(cases) or int(res.get("links", -1)) != nl:
            raise AF.NotSupported("this worker does not solve the complex admittivity (an older build)")
        got = []
        for (scale, _), c, r in zip(made, cases, res["cases"]):
            col = np.array(r["column"]).view(np.float64).reshape(3, 2) @ np.array([1.0, 1j])
            col[c["d"]] = complex(*r["form"])              # the stationary form (complex_cond._form)
            col = col * scale
            got.append({"kappa": complex(col[c["d"]]), "column": col, "iterations": int(r["iterations"]),
                        "residual": float(r["residual"]), "converged": bool(r["converged"]), "seconds": float(r["seconds"]),
                        "device": res.get("device", "cpu")})
        if log:
            log(f"    EMI: {len(cases)} complex solves {'on the GPU' if gpu else 'by the worker'} in {time.time() - t0:.1f} s")
        return got
    finally:
        if turn is not None:
            turn.__exit__(None, None, None)
        shutil.rmtree(work, ignore_errors=True)


def self_check():
    """The worker against complex_cond.solve on a small cell - periodic with contact faces, films and links, and a film with
    insulated faces: (ok, why)."""
    from . import complex_cond as CC
    rng = np.random.default_rng(9)
    lab = (rng.random((20, 18, 16)) < 0.35).astype(np.uint8) + (rng.random((20, 18, 16)) < 0.1).astype(np.uint8)
    w = 2 * np.pi * 1e9 * CC.EPS0
    kap = np.array([1e-3 + 3.5j * w, 50.0 + 6j * w, 0.2 + 20j * w])
    cm = np.zeros(lab.shape, np.uint8)
    for ax in range(3):
        cm |= ((lab > 0) & (np.roll(lab, -1, axis=ax) > 0) & (rng.random(lab.shape) < 0.5)).astype(np.uint8) << ax
    cm = cm | ((rng.integers(0, 4, lab.shape).astype(np.uint8) * (cm != 0)) << 3).astype(np.uint8)
    rc = np.zeros((3, 3, 4), np.complex128)
    rc[1:, 1:, 1:] = np.array([0.05, 0.2, 0.6]) / kap[0]
    pv = np.flatnonzero(lab.ravel())
    i, j = rng.choice(pv, 40), rng.choice(pv, 40)
    keep = i != j
    i, j = i[keep], j[keep]
    d = np.stack(np.unravel_index(j, lab.shape), 1) - np.stack(np.unravel_index(i, lab.shape), 1).astype(float)
    d -= np.array(lab.shape) * np.round(d / np.array(lab.shape))
    lk = {"i": i, "j": j, "d": d, "g": rng.uniform(1, 20, len(i)) * (1 + 0.1j)}
    try:
        dev, on = 0.0, True
        for film, dirs, extra in ((False, (0, 1, 2), {"rcpair": rc, "links": lk}), (True, (0, 1), {})):
            vx = np.stack([kap, 1.2 * kap, 0.8 * kap])
            cases = [dict({"d": q, "vx": vx}, **extra) for q in dirs]
            got = batch(lab, cases, cm if extra else None, film, tol=1e-10)
            for q, r in zip(dirs, got):
                a = CC.solve(lab, None, q, bc="film" if film else "periodic", tol=1e-10, vx=vx, rcpair=extra.get("rcpair"),
                             cmask=cm if extra else None, links=extra.get("links"))
                dev = max(dev, float(np.abs(r["column"] - a["column"]).max() / abs(a["kappa"])))
                on = on and (r["device"] == "gpu" or bool(os.environ.get("MPSIM_AMR_AS_GPU")))
        ok = on and dev < 1e-6
        return ok, "" if ok else (f"the admittivities differ from the CPU's by {dev:.1e}" if on else
                                  "the worker did not run on the GPU")
    except Exception as e:                                               # noqa: BLE001
        return False, f"{type(e).__name__}: {e}"[:300]
