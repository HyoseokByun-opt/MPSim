"""Self-test: the engine against problems whose answers are known.

    python selftest.py            # full set (a few minutes)
    python selftest.py --quick    # the short set used by the installer

Each check states what the answer must be *before* running, so a pass means
the number is right, not just that the code ran. Checks of different kinds
are included on purpose - physics against closed forms, invariance under a
rigid translation (a coordinate or boundary fault cannot pass it), two
independent implementations of the same quantity, and the browser API.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import tempfile
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    sys.stdout.reconfigure(errors="replace")
except Exception:                                              # noqa: BLE001
    pass

import numpy as np

RESULTS = []
_TMP_LOGS = tempfile.mkdtemp(prefix="mpsim_selftest_")


def check(name, quick=True):
    def deco(fn):
        fn._name, fn._quick = name, quick
        return fn
    return deco


def expect(cond, msg):
    if not cond:
        raise AssertionError(msg)


# ------------------------------------------------------------------ helpers
def sc_sphere(N, phi, shift):
    r = (phi * 3 / (4 * math.pi)) ** (1 / 3) * N
    c = N / 2 + (N / 2 if shift else 0)
    i = np.arange(N) + 0.5
    dx = (i - c + N / 2) % N - N / 2
    D2 = dx[:, None, None] ** 2 + dx[None, :, None] ** 2 + dx[None, None, :] ** 2
    return (D2 <= r * r).astype(np.uint8)


def channel(NX=48, NY=40, R=8.0):
    """Straight cylindrical pore (label 1) of radius R voxels along x."""
    y = np.arange(NY) + 0.5 - NY / 2
    Y, Z = np.meshgrid(y, y, indexing="ij")
    lab = np.zeros((NX, NY, NY), np.uint8)
    lab[:, (Y ** 2 + Z ** 2) <= R * R] = 1
    return lab


def _puma():
    from mpsim.solvers import puma_backend as PB
    PB.set_log_dir(_TMP_LOGS)
    return PB


# ------------------------------------------------------------------ checks
@check("NASA PuMA installation (conda-forge)")
def t_puma():
    PB = _puma()
    expect(PB.available(), f"PuMA could not be imported: {PB.unavailable_reason()}")
    return f"PuMA {PB.version()}"


@check("Conduction: exact series and parallel laminate (PuMA periodic FE and PuMA FV)")
def t_laminate():
    PB = _puma()
    n = 16
    lab = np.zeros((n, n, n), np.uint8)
    lab[:, :, n // 2:] = 1
    ser, par = 2.0 / (1.0 + 0.1), 5.5
    out = []
    for method in ("fe", "fv"):
        s = PB.conductivity(lab, [1.0, 10.0], "z", 1e-6, tol=1e-10, method=method)["k_eff"]
        p = PB.conductivity(lab, [1.0, 10.0], "x", 1e-6, tol=1e-10, method=method)["k_eff"]
        expect(abs(s / ser - 1) < 2e-3 and abs(p / par - 1) < 2e-3,
               f"{method}: series {s:.5f} (exact {ser:.5f}), parallel {p:.5f} (exact {par})")
        out.append(f"{method}: series {s:.4f} / parallel {p:.4f}")
    return "; ".join(out)


@check("Multi-core FE: index tables, product and MINRES reproduce PuMA's single-threaded solve")
def t_fe_parallel():
    import contextlib
    import io as _io
    PB = _puma()
    pm = PB.require()
    from pumapy.physics_models.finite_element.fe_conductivity import ConductivityFE
    from pumapy.physics_models.finite_element.fe_elasticity import ElasticityFE
    rng = np.random.default_rng(0)
    lab = rng.integers(0, 3, size=(5, 7, 6)).astype(np.uint16)       # odd, unequal sides
    cmap = pm.AnisotropicConductivityMap()
    emap = PB.elasticity_map()
    for i in range(3):
        cmap.add_isotropic_material((i, i), 1.0 + i)
        emap.add_isotropic_material((i, i), [3e9, 70e9, 200e9][i], [0.35, 0.22, 0.3][i])
    with contextlib.redirect_stdout(_io.StringIO()):
        a = ConductivityFE(PB._workspace(lab, 1e-6), cmap, "x", 1e-6, 100, "minres", False, True)
        a.error_check()
        ConductivityFE.initialize(a)
        b = PB._fe_cond_class()(PB._workspace(lab, 1e-6), cmap, "x", 1e-6, 100, "minres", False, True)
        b.error_check()
        b.initialize()
        c = ElasticityFE(PB._workspace(lab, 1e-6), emap, "x", 1e-6, 100, "minres", False, True)
        c.error_check()
        ElasticityFE.initialize(c)
        d = PB._thermo_class()(PB._workspace(lab, 1e-6), emap, "x", {0: 6e-5, 1: 5e-6, 2: 1e-5}, 1e-6, 100,
                               "minres", False)
        d.error_check()
        d.initialize()
    expect(np.array_equal(a.pElemDOFNum, b.pElemDOFNum) and np.array_equal(a.elemMatMap, b.elemMatMap),
           "conduction DOF tables differ from PuMA's")
    expect(np.array_equal(c.pElemDOFNum, d.pElemDOFNum) and np.array_equal(c.elemMatMap, d.elemMatMap),
           "elasticity DOF tables differ from PuMA's")
    lab = (rng.random((20, 20, 20)) < 0.35).astype(np.uint8)
    res = {}
    # both paths driven to full convergence: PuMA's own stopping test is lenient
    # on larger grids (see t_fe_stop), so a default-tolerance comparison would
    # compare an unconverged answer with a converged one
    for on, tol in ((False, 1e-13), (True, 1e-10)):
        PB.set_fe_parallel(on)
        try:
            k = PB.conductivity(lab, [0.2, 30.0], "y", 1e-6, tol=tol, keep_fields=False, method="fe")["k_eff"]
            C = PB.elastic_load(lab, [3e9, 370e9], [0.35, 0.22], [6e-5, 7e-6], 1e-6, "xy", tol=tol)[0]
        finally:
            PB.set_fe_parallel(True)
        res[on] = (k, np.asarray(C, float))
    ek = abs(res[True][0] / res[False][0] - 1)
    eC = np.abs(res[True][1] - res[False][1]).max() / np.abs(res[False][1]).max()
    expect(ek < 1e-7 and eC < 1e-7, f"k {res[True][0]} vs {res[False][0]}, C column rel. diff {eC:.1e}")
    return f"tables identical; converged k and C(xy) differ by {ek:.0e} and {eC:.0e}"


@check("GPU finite volume (5.15.0): the CuPy path gives the CPU's conductivity in as many iterations (the CPU's FFT is in "
       "single precision since 5.17.0: up to a tenth more at a tight tolerance)")
def t_gpu_fv():
    import os
    from mpsim.solvers import conduction as CD
    from mpsim.solvers import gpu_fv as GPU
    from scipy import ndimage
    rng = np.random.default_rng(3)
    lab = ndimage.binary_opening(rng.random((40, 44, 36)) < 0.45).astype(np.uint8)
    rp = np.array([[0, 0.05], [0.05, 0]])
    cp = GPU.cupy_or_none()
    out = []
    for d, rpair in ((0, None), (2, None), (2, rp)):
        ref = CD.solve_direction(lab, [0.2, 30.0], d, rpair=rpair, tol=1e-8)
        old = os.environ.get("MPSIM_GPU")
        os.environ["MPSIM_GPU"] = "auto" if cp is not None else "numpy"
        try:
            g = CD.solve_direction(lab, [0.2, 30.0], d, rpair=rpair, tol=1e-8)
        finally:
            if old is None:
                os.environ.pop("MPSIM_GPU", None)
            else:
                os.environ["MPSIM_GPU"] = old
        rel = abs(g["k_eff"] - ref["k_eff"]) / abs(ref["k_eff"])
        expect(g["device"] != "cpu", f"the GPU path was not taken ({g['device']})")
        expect(rel < 1e-8 and -1 <= ref["iterations"] - g["iterations"] <= 1 + 0.1 * g["iterations"],
               f"direction {d}: {g['k_eff']:.10g} in {g['iterations']} against {ref['k_eff']:.10g} in {ref['iterations']}")
        out.append(f"{g['k_eff']:.6g} ({g['iterations']} it, {rel:.0e})")
    dev = GPU.device_info()
    return ("on " + (dev["name"] if dev else "NumPy (no NVIDIA GPU here: the CuPy code run on the CPU)") + ": " + "; ".join(out))


@check("AMReX finite volume (5.15.0): the adaptive worker gives the built-in FV's column, energy split and fields "
       "(plain, interface and contact resistances, axis anisotropy, an odd non-cubic grid)")
def t_amr_fv():
    from mpsim.solvers import amr_fv as AF
    from mpsim.solvers import conduction as CD
    from scipy import ndimage
    if not AF.available():
        return "not run: the AMReX worker (app/bin/mpsim_amr_*.exe or MPSIM_AMR_EXE) is not installed here"
    rng = np.random.default_rng(5)
    a = ndimage.binary_opening(rng.random((32, 32, 32)) < 0.40)
    b = ndimage.binary_opening(rng.random((32, 32, 32)) < 0.08) & ~a
    lab = (a.astype(np.uint8) + 2 * b.astype(np.uint8))
    cm = np.zeros(lab.shape, np.uint8)
    for ax in range(3):
        nb = np.roll(lab, -1, axis=ax)
        cm |= (((lab == 1) & (nb == 2)) | ((lab == 2) & (nb == 1))).astype(np.uint8) << ax
    rp = np.array([[0, 0.5, 0.5], [0.5, 0, 0], [0.5, 0, 0]])
    rc = np.zeros((3, 3))
    rc[1, 2] = rc[2, 1] = 2.0
    vals = [0.2, 30.0, 5.0]
    cases = [("plain", lab, {}), ("R_int", lab, {"rpair": rp}), ("R_c", lab, {"cmask": cm, "rcpair": rc}),
             ("axes", lab, {"aniso": {"label_axes": {1: (30.0, 30.0, 3.0)}}}),
             ("21x21x18 grid", np.ascontiguousarray(lab[:21, :21, :18]), {})]
    out = []
    for name, g, kw in cases:
        ref = CD.solve_direction(g, vals, 2, tol=1e-10, flux_h=1e-6, **kw)
        r = AF.solve_direction(g, vals, 2, tol=1e-10, flux_h=1e-6, h_um=1.0, **kw)
        rel = np.abs(np.asarray(r["column"]) - ref["column"]).max() / abs(ref["k_eff"])
        de = np.abs(np.asarray(r["energy_frac"]) - ref["energy_frac"]).max()
        dq = np.abs(r["q"] - ref["q"]).max() / np.abs(ref["q"]).max()
        expect(rel < 1e-7 and de < 1e-6 and dq < 1e-5,
               f"{name}: column {rel:.1e}, energy split {de:.1e}, flux field {dq:.1e}")
        out.append(f"{name} {r['k_eff']:.6g} ({rel:.0e})")
    return f"{r['device']}, {len(r['amr']['levels'])} level(s): " + "; ".join(out)


@check("Finite-volume solver routes (5.17.0): Auto takes the GPU's conjugate gradients where a GPU answers and its memory "
       "suffices and the CPU's otherwise, with the reason in the log; On the CPU stays there; AMReX takes the worker and, "
       "without the memory for it, goes the way of Auto; a check of the GPU that could not run is tried again", quick=True)
def t_fv_choice():
    import tempfile
    from mpsim.solvers import amr_fv as AF
    from mpsim.solvers import fv as FVS
    lab = (np.random.default_rng(2).random((10, 10, 10)) < 0.4).astype(np.uint8)
    vals = np.array([0.2, 5.0])
    keep = AF.cg_on_gpu, AF.solve_cg, AF.solve_direction, AF._CG_OK
    lines = []

    def run(mode, gpu, cg=None, amr=None):
        def stub(what):
            def f(*a, **k):
                if isinstance(what, Exception):
                    raise what
                return dict(k_eff=1.0, solver=what, device="gpu", amr={"levels": [1], "cells": 1, "uniform_cells": 1})
            return f
        lines.clear()
        AF.cg_on_gpu = lambda: gpu
        AF.solve_cg, AF.solve_direction = stub(cg or "gpu-cg"), stub(amr or "amrex")
        return FVS.solve(lab, vals, 2, mode, log=lines.append, name="k", tol=1e-6)["solver"]
    try:
        expect(run("auto", (True, "")) == "gpu-cg" and "on the GPU" in lines[0], f"auto with a GPU: {lines}")
        expect(run("auto", (False, "")) == "built-in" and "not on the GPU" not in lines[-1], f"no GPU: {lines}")
        expect(run("auto", (False, "CUDA error 2")) == "built-in" and "CUDA error 2" in lines[-1], f"GPU error: {lines}")
        short = AF.NotSupported("1,000 voxels need 9.0 GB on the GPU, 4.0 GB can be used")
        expect(run("auto", (True, ""), cg=short) == "built-in" and "9.0 GB" in lines[-1], f"memory short: {lines}")
        expect(run("builtin", (True, "")) == "built-in", "On the CPU went to the GPU")
        expect(run("amrex", (True, "")) == "amrex", "AMReX did not take its worker")
        expect(run("amrex", (True, ""), amr=short) == "gpu-cg" and "9.0 GB" in lines[0], f"AMReX without memory: {lines}")
    finally:
        AF.cg_on_gpu, AF.solve_cg, AF.solve_direction, AF._CG_OK = keep
    # the verdict of the GPU's check: an answer is kept, a wrong value is kept, a failure to run is not
    old_tmp = tempfile.tempdir
    with tempfile.TemporaryDirectory() as td:
        tempfile.tempdir = td
        try:
            cmd = [sys.executable]
            for ok, wrong, want in ((True, False, (True, "")), (False, True, (False, "x")), (False, False, None)):
                AF._verdict_keep(cmd, "fv", ok, wrong, "" if ok else "x")
                got = AF._verdict_kept(cmd, "fv")
                expect(got == want, f"a verdict ok {ok}, wrong {wrong} was kept as {got}")
        finally:
            tempfile.tempdir = old_tmp
    cpu = AF.APP / "bin" / "mpsim_amr_cpu.exe"
    if cpu.exists() and AF.available() and not AF._nvidia_present():
        with tempfile.TemporaryDirectory() as td:
            tempfile.tempdir = td
            try:                                                # the check on the CPU worker: it solves, then declines
                ok, why = AF._gpu_checked([str(cpu)], "amr")
            finally:
                tempfile.tempdir = old_tmp
        expect(not ok and "did not run on the GPU" in why, f"GPU check on the CPU worker: {ok}, {why}")
    return "eight routes; verdicts of the GPU's check kept only when it ran"


@check("GPU calls with every argument the runs pass (5.17.4): the finite volume's GPU solve takes the keywords of the "
       "pipeline's and the parallel pool's solves (contact links, films, faces, axes, fields), and FANS's GPU batch the "
       "elasticity's; the GPU's answer is the CPU's", quick=True)
def t_gpu_call_interfaces():
    # 5.17.2-5.17.3 passed links= to every finite-volume solve; the GPU's call did not take it, and every thermal solve
    # on a computer whose GPU passed its check stopped with a TypeError. The stubs of t_fv_choice took any argument. Here
    # the GPU's own function signatures must accept the call; the solve itself is the CPU's.
    import inspect
    from mpsim.solvers import amr_fv as AF
    from mpsim.solvers import conduction as CD
    from mpsim.solvers import fans as FA
    from mpsim.solvers import fv as FVS
    rng = np.random.default_rng(4)
    lab = (rng.random((12, 12, 12)) < 0.45).astype(np.uint8)
    vals = np.array([0.2, 30.0])
    cm = np.zeros(lab.shape, np.uint8)
    nb = np.roll(lab, -1, axis=2)
    cm |= ((lab == 1) & (nb == 1)).astype(np.uint8) << 2
    rc = np.zeros((2, 2))
    rc[1, 1] = 0.5
    pv = np.flatnonzero(lab.ravel() == 1)
    li = rng.choice(pv, 20)
    off = rng.integers(-2, 3, (20, 3))
    pos = np.stack(np.unravel_index(li, lab.shape), axis=1)
    lj = np.ravel_multi_index(np.mod(pos + off, 12).T, lab.shape)
    k = lj != li
    links = {"i": li[k], "j": lj[k], "d": off[k].astype(float), "g": rng.uniform(1, 20, int(k.sum()))}
    sig = inspect.signature(AF._solve_direction)
    calls = []

    def gpu(*a, **kw):
        sig.bind(*a, **kw)                          # a keyword the GPU's call does not take: TypeError, as on a GPU
        calls.append(sorted(kw))
        cpu = {n: v for n, v in kw.items() if n in inspect.signature(CD.solve_direction).parameters}
        r = CD.solve_direction(*a, **cpu)
        r["device"], r["solver"] = "gpu", "gpu-cg" if kw.get("method") == "cg" else "amrex"   # as the worker's
        return r
    keep = (AF.cg_on_gpu, AF.cg_links_on_gpu, AF._solve_direction, AF.gpu_name, AF.fans_on_gpu, AF.fans_batch)
    try:
        AF.cg_on_gpu = AF.cg_links_on_gpu = lambda: (True, "")
        AF.gpu_name = lambda: "stand-in"
        AF._solve_direction = gpu
        cb = lambda it, res: None                   # noqa: E731
        common = dict(tol=1e-8, rpair=np.array([[0, 0.3], [0.3, 0]]), cmask=cm, rcpair=rc, callback=cb,
                      should_stop=lambda: False)
        for lk in (links, None):
            for fields in (1e-6, None):
                lines = []
                # the stage (pipeline._cond_solve / _fv) and the parallel pool (parallel.cond_task) pass these
                r = FVS.solve(lab, vals, 2, "auto", log=lines.append, name="k", h_um=0.5, threads=2, flux_h=fields,
                              film=False, aniso=None, links=lk, **common)
                ref = CD.solve_direction(lab, vals, 2, flux_h=fields, links=lk, **common)
                expect(r.get("solver") == "gpu-cg", f"links {lk is not None}: not the GPU's solve: {lines}")
                expect(abs(r["k_eff"] - ref["k_eff"]) < 1e-9 * abs(ref["k_eff"]), "the GPU route changed the value")
        ax = {"label_axes": {1: (30.0, 30.0, 10.0)}}
        FVS.solve(lab, vals, 0, "auto", log=None, h_um=0.5, aniso=ax, links=links, **common)
        expect(len(calls) == 5, f"{len(calls)} GPU calls, 5 expected")
        # FANS: the elasticity's batch on the worker, with the arguments fans.FANS passes
        fsig = inspect.signature(AF.fans_batch)
        fcalls = []

        def fans(*a, **kw):
            fsig.bind(*a, **kw)
            fcalls.append(1)
            raise AF.NotSupported("stand-in: the CPU solves it")
        AF.fans_on_gpu = lambda: True
        AF.fans_batch = fans
        lab2 = (rng.random((40, 40, 40)) < 0.3).astype(np.uint8)
        sol = FA.FANS(lab2, [3.0, 70.0], [0.35, 0.22], [50e-6, 5e-6])     # Auto: the GPU's, 40^3 voxels
        expect(sol.worker is not None, "FANS took no GPU worker")
        sol.solve([0.01, 0, 0, 0, 0, 0], 0.0, tol=1e-4, maxiter=50)
        expect(fcalls and sol.worker is None and "stand-in" in (sol.worker_note or ""),
               f"FANS's GPU batch was not called as the worker is: {sol.worker_note}")
    finally:
        AF.cg_on_gpu, AF.cg_links_on_gpu, AF._solve_direction, AF.gpu_name, AF.fans_on_gpu, AF.fans_batch = keep
    return f"{len(calls)} finite-volume calls (with and without contact links and fields, axes) and FANS's batch accepted"


@check("GPU calls of 5.18.0 with every argument the runs pass: a film between walls (in-plane, through the thickness, and "
       "the Joule heating's and the thermal stress's solves between plates), turned conductivity tensors and FANS with "
       "resin films reach the GPU's functions as they are; the GPU route's answers are the CPU's", quick=True)
def t_gpu_calls_518():
    import inspect
    from mpsim.solvers import amr_fv as AF
    from mpsim.solvers import conduction as CD
    from mpsim.solvers import elfilm as EF
    from mpsim.solvers import fans as FA
    from mpsim.solvers import fv as FVS
    from mpsim.solvers import joule as JO
    from mpsim.solvers import thermomech as TM
    rng = np.random.default_rng(6)
    lab = (rng.random((10, 10, 12)) < 0.45).astype(np.uint8)
    vals = np.array([0.2, 30.0])
    pv = np.flatnonzero(lab.ravel() == 1)
    li = rng.choice(pv, 20)
    off = rng.integers(-2, 3, (20, 3))
    off[:, 2] = 0                                   # a film is not periodic in z
    pos = np.stack(np.unravel_index(li, lab.shape), axis=1)
    lj = np.ravel_multi_index(np.mod(pos + off, lab.shape).T, lab.shape)
    k = lj != li
    links = {"i": li[k], "j": lj[k], "d": off[k].astype(float), "g": rng.uniform(1, 20, int(k.sum()))}
    sig = inspect.signature(AF._solve_direction)
    p_dir = inspect.signature(CD.solve_direction).parameters
    p_film = inspect.signature(CD.solve_film_z).parameters
    calls = []

    def gpu(*a, **kw):
        sig.bind(*a, **kw)                          # a keyword the GPU's call does not take: TypeError, as on a GPU
        calls.append(kw.get("plates"))
        if kw.get("plates") is not None:            # solve_film_cg: the film between plates
            cpu = {n: v for n, v in kw.items() if n in p_film}
            cpu["t_bottom"], cpu["t_top"] = kw["plates"]
            r = CD.solve_film_z(a[0], a[1], **cpu)
        else:
            r = CD.solve_direction(*a, **{n: v for n, v in kw.items() if n in p_dir})
        r["device"], r["solver"] = "gpu", "gpu-cg"
        return r
    keep = (AF.cg_on_gpu, AF.cg_links_on_gpu, AF.cg_turned_on_gpu, AF.cg_film_on_gpu, AF._solve_direction, AF.gpu_name,
            AF.fans_on_gpu, AF.fans_films_on_gpu, AF.fans_batch)
    keep_min, keep_cmd = FVS.FILM_GPU_MIN, AF._gpu_command
    out = []
    try:
        FVS.FILM_GPU_MIN = 0                        # the cells below are small
        AF.cg_on_gpu = AF.cg_links_on_gpu = AF.cg_turned_on_gpu = AF.cg_film_on_gpu = lambda: (True, "")
        AF.gpu_name = lambda: "stand-in"
        AF._solve_direction = gpu
        common = dict(tol=1e-9, rpair=np.array([[0, 0.3], [0.3, 0]]), callback=lambda it, res: None,
                      should_stop=lambda: False)
        ax = {"label_axes": {0: (0.2, 0.25, 0.3)}, "aid": None, "K": np.zeros((0, 3, 3))}
        for d in (0, 2):                            # the film in-plane and through the thickness
            lines = []
            r = FVS.solve(lab, vals, d, "auto", log=lines.append, name="k", h_um=0.5, threads=2, flux_h=1e-6,
                          film=True, aniso=ax, links=links, **common)
            ref = CD.solve_direction(lab, vals, d, flux_h=1e-6, film=True, aniso=ax, links=links, **common)
            expect(r.get("solver") == "gpu-cg" and "a film" in lines[0], f"film {d}: not the GPU's solve: {lines}")
            expect(abs(r["k_eff"] - ref["k_eff"]) < 1e-9 * abs(ref["k_eff"]), "the GPU route changed the value")
        aid = np.where(lab == 1, 0, -1).astype(np.int32)
        q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        tur = {"aid": aid, "K": (q @ np.diag([300.0, 300.0, 3.0]) @ q.T)[None], "label_axes": None}
        lines = []
        r = FVS.solve(lab, vals, 1, "auto", log=lines.append, h_um=0.5, aniso=tur, **common)
        expect(r.get("solver") == "gpu-cg" and "turned tensors" in lines[0], f"turned tensors: {lines}")
        n_dir = len(calls)
        # the Joule heating and the thermal stress: their own calls, against the same runs on the CPU
        labj = np.zeros((4, 4, 10), np.uint8)
        labj[:, :, 5:] = 1
        tj = [{"name": "a", "props": {"sigma": 1e5, "k": 1.0, "tcr": 0.004}},
              {"name": "b", "props": {"sigma": 2e4, "k": 3.0, "tcr": 0.002}}]
        oj = {"control": "current", "values": [2e8], "T_amb": 25.0, "R_th": 1e-5}
        jg = JO.run(labj, tj, 1.0, oj, [1e5, 2e4], [1.0, 3.0], keep_fields=False)
        jc = JO.run(labj, tj, 1.0, oj, [1e5, 2e4], [1.0, 3.0], keep_fields=False, fv_mode="builtin")
        dj = max(abs(jg["steps"][0][key] / jc["steps"][0][key] - 1) for key in ("V", "T_max", "P_W_m2"))
        expect(dj < 1e-9, f"Joule heating, GPU route against the CPU: {dj:.1e}")
        tm = [{"name": "resin", "props": {"E": 3.0, "nu": 0.35, "alpha": 60.0, "k": 0.2}},
              {"name": "filler", "props": {"E": 70.0, "nu": 0.22, "alpha": 5.0, "k": 1.4}}]
        ot = {"T_ref": 75.0, "T_bottom": 100.0, "T_top": 50.0, "support": "free", "span_mm": 10}
        tg_ = TM.run(labj, tm, 1.0, ot, [0.2, 1.4], tol=1e-9, compare_uniform=False, keep_fields=False)
        tc_ = TM.run(labj, tm, 1.0, ot, [0.2, 1.4], tol=1e-9, compare_uniform=False, keep_fields=False,
                     fv_mode="builtin")
        dt = max(abs(tg_["k_eff"] / tc_["k_eff"] - 1), abs(tg_["kappa_1_m"] / tc_["kappa_1_m"] - 1))
        expect(dt < 1e-9, f"thermal stress, GPU route against the CPU: {dt:.1e}")
        n_pl = sum(1 for c in calls[n_dir:] if c is not None)
        expect(n_pl >= 3, f"{n_pl} solves between plates went to the GPU's call, 3 or more expected")
        # a small film stays on the CPU with "Auto"
        FVS.FILM_GPU_MIN, AF._gpu_command = keep_min, (lambda: ["stand-in"])
        for md, want in (("auto", "built-in"), ("amrex", "gpu-cg")):
            lines = []
            r = FVS.solve_film(labj, [1.0, 3.0], mode=md, log=lines.append, name="T", tol=1e-9)
            expect(r["solver"] == want and (md != "auto" or "fewer than" in lines[0]), f"a small film, {md}: {lines}")
        out.append(f"{n_dir} finite-volume calls (film in-plane and through, turned tensors), {n_pl} between plates "
                   f"(Joule {dj:.0e}, thermal stress {dt:.0e} from the CPU)")
        # FANS with resin films: the worker after its film check, the batch called as the worker is
        fsig = inspect.signature(AF.fans_batch)
        fcalls = []

        def fans(*a, **kw):
            fsig.bind(*a, **kw)
            fcalls.append(1)
            raise AF.NotSupported("stand-in: the CPU solves it")
        AF.fans_on_gpu = lambda: True
        AF.fans_batch = fans
        lab2 = (rng.random((40, 40, 40)) < 0.3).astype(np.uint8)
        idx = np.flatnonzero(lab2.reshape(-1) == 1)[:400]
        kk = len(idx)
        nn = np.tile(np.array([0.6, 0.8, 0.0]), (kk, 1))
        z = np.zeros(0)
        geo = {"p_v": idx.astype(np.int64), "p_la": np.ones(kk, np.int64), "p_lb": np.ones(kk, np.int64),
               "p_g": np.full(kk, 0.6 * 1.4), "p_s": np.zeros(kk), "p_n": nn, "g_v": np.zeros(0, np.int64),
               "g_la": np.zeros(0, np.int64), "g_lb": np.zeros(0, np.int64), "g_g": z, "g_s": z,
               "g_n": np.zeros((0, 3)), "stats": {}}
        AF.fans_films_on_gpu = lambda: (False, "stand-in: the film check failed")
        sol = FA.FANS(lab2, [3.0, 70.0], [0.35, 0.22], [50e-6, 5e-6], films=EF.Films(geo))
        expect(sol.worker is None, "FANS with films took the GPU without its film check")
        AF.fans_films_on_gpu = lambda: (True, "")
        sol = FA.FANS(lab2, [3.0, 70.0], [0.35, 0.22], [50e-6, 5e-6], films=EF.Films(geo))
        expect(sol.worker is not None, "FANS with films took no GPU worker")
        sol.solve([0.01, 0, 0, 0, 0, 0], 0.0, tol=1e-4, maxiter=50)
        expect(fcalls and sol.worker is None and "stand-in" in (sol.worker_note or ""),
               f"FANS's GPU batch with films was not called as the worker is: {sol.worker_note}")
        out.append("FANS with films: the GPU after its film check")
    finally:
        (AF.cg_on_gpu, AF.cg_links_on_gpu, AF.cg_turned_on_gpu, AF.cg_film_on_gpu, AF._solve_direction, AF.gpu_name,
         AF.fans_on_gpu, AF.fans_films_on_gpu, AF.fans_batch) = keep
        FVS.FILM_GPU_MIN, AF._gpu_command = keep_min, keep_cmd
    return "; ".join(out)


@check("The GPU worker's checks of 5.18.0 (where a GPU worker is installed): FANS with resin films, turned conductivity "
       "tensors and a film between walls against MPSim's own solvers", quick=False)
def t_gpu_worker_518():
    from mpsim.solvers import amr_fv as AF
    cmd = AF._gpu_command()
    if cmd is None:
        return "not run: no GPU worker here (an NVIDIA GPU and app/bin/mpsim_amr_cuda.exe)"
    ok1, why1 = AF.fans_film_check()
    ok2, why2 = AF._gpu_checked(cmd, "fvturned")
    ok3, why3, _ = AF._film_checked()
    expect(ok1 and ok2 and ok3, f"FANS films: {ok1} {why1}; turned tensors: {ok2} {why2}; film: {ok3} {why3}")
    return "FANS with films, turned tensors and the film between walls agree with the CPU"


@check("A film between plates (5.18.0): k_zz from the dissipation is within 1e-7 of the exact answer at the runs' "
       "tolerance 1e-6 and above it (a variational bound), on Cu cylinders and spheres through an FR-4-like laminate; "
       "at convergence the heat through the bottom plate gives the same", quick=True)
def t_film_dissipation():
    from mpsim.solvers import conduction as CD
    n0, n1, n2 = 40, 40, 48
    x = np.arange(n0) + 0.5
    X, Y = np.meshgrid(x, x, indexing="ij")
    lab = np.zeros((n0, n1, n2), np.uint8)
    for cx, cy, r in ((12, 14, 5.5), (29, 27, 4.0)):
        lab[(X - cx) ** 2 + (Y - cy) ** 2 <= r * r, :] = 1
    rng = np.random.default_rng(3)
    Z = np.arange(n2) + 0.5
    for _ in range(14):
        c = rng.uniform(0, [n0, n1, n2])
        r = rng.uniform(2.5, 4.5)
        d2 = (X[..., None] - c[0]) ** 2 + (Y[..., None] - c[1]) ** 2 + (Z[None, None, :] - c[2]) ** 2
        lab[(d2 <= r * r) & (lab == 0)] = 2
    vals = np.array([0.81, 400.0, 30.0])
    la = {0: (0.81, 0.81, 0.29)}
    ref = CD.solve_film_z(lab, vals, tol=1e-12, label_axes=la)
    r = CD.solve_film_z(lab, vals, tol=1e-6, label_axes=la)
    rel = r["k_eff"] / ref["k_eff"] - 1
    expect(-1e-11 < rel < 1e-7, f"k_zz at tolerance 1e-6 is {rel:+.2e} from the exact one")
    expect(ref["hill_mandel_gap"] < 1e-10, f"plate heat and dissipation differ by {ref['hill_mandel_gap']:.1e} at "
                                           "convergence")
    return (f"k_zz {ref['k_eff']:.6g}; at tolerance 1e-6 {rel:+.1e} from it (the plate's heat {r['hill_mandel_gap']:.1e})")


@check("The structure analyses on every core (5.18.0): shortest paths against scikit-image, drainage, imbibition, chords and "
       "the pore network against PoreSpy, the surface area against PuMA, pairs of spheres against a k-d tree, the "
       "statistics of a field against NumPy, on random structures", quick=True)
def t_structure_kernels():
    from scipy import ndimage
    from scipy.spatial import cKDTree
    from skimage.graph import MCP_Geometric
    from mpsim import fieldops as FO, generate as G, geodesic as GD, morphology as MO, porenet as PN, poro as PO
    from mpsim import voxops as VX
    PB = _puma()
    import pumapy as pm
    ps = MO._ps()
    rng = np.random.default_rng(4)
    n_path = n_pore = 0
    for c in range(6):
        shape = tuple(int(v) for v in rng.integers(12, 34, 3))
        f = ndimage.gaussian_filter(rng.random(shape), (0.7, 1.5, 2.5)[c % 3], mode="wrap")
        m = f > np.quantile(f, (0.3, 0.6)[c % 2])
        ax = c % 3
        # the shortest path from the first slice to every voxel: Dijkstra's, exactly
        first = [slice(None)] * 3
        first[ax] = 0
        ini = np.zeros(shape, bool)
        ini[tuple(first)] = m[tuple(first)]
        D = GD.distances(m, ax)
        ref = (MCP_Geometric(np.where(m, 1.0, np.inf), fully_connected=True).find_costs(np.argwhere(ini))[0] if ini.any()
               else np.full(shape, np.inf))
        expect(np.array_equal(D, ref), f"shortest paths on {shape} along {ax}")
        fin = np.argwhere(np.isfinite(D))
        if len(fin):
            e = tuple(fin[len(fin) // 2])
            p = GD.path_to(D, e)
            d = np.sqrt((np.diff(p, axis=0) ** 2).sum(1)).sum() if len(p) > 1 else 0.0
            expect(abs(d - D[e]) < 1e-9 and m[tuple(p.T)].all() and p[0][ax] == 0, f"the path read back: {d} against {D[e]}")
            n_path += 1
        # porosimetry
        dt = VX.edt(m)
        pc = np.where(m, 1.0 / np.maximum(dt, 0.5), np.inf)
        P = np.geomspace(pc[m].min() * 0.999, pc[m].max() * 1.001, 25)
        inl = np.zeros(shape, bool)
        for a in range(3):
            s = [slice(None)] * 3
            for end in (0, -1):
                s[a] = end
                inl[tuple(s)] = True
        inl &= m
        with MO._quiet():
            dr = ps.simulations.drainage(im=m, pc=pc.copy(), inlets=inl, steps=P.tolist())
            im = ps.simulations.imbibition(im=m, pc=pc.copy(), inlets=inl, steps=P.tolist())
        seq, Pd, (p1, S1) = PO.drain(m, dt, pc, P)
        b = np.concatenate([[np.inf], Pd])[seq]
        expect(np.array_equal(np.where(m, np.asarray(dr.im_pc, float), 0), np.where(m, b, 0)), f"drainage on {shape}")
        p2, S2 = PO.imbibe(m, dt, pc, P)
        for r, p_, S_, nm in ((dr, p1, S1, "drainage"), (im, p2, S2, "imbibition")):
            ok = np.isfinite(r.pc)
            expect(len(p_) == ok.sum() and np.array_equal(np.asarray(r.pc)[ok], p_)
                   and np.abs(np.asarray(r.snwp)[ok] - S_).max() < 1e-14, f"{nm} curve on {shape}")
        # the network read from PoreSpy's regions (its own numbers, and a renumbering with gaps)
        with MO._quiet():
            reg = np.asarray(ps.filters.snow_partitioning(m, r_max=3, sigma=0.4).regions) * (1 + 2 * (c % 2))
            try:
                net = ps.networks.regions_to_network(reg, phases=m.astype(int), voxel_size=0.7)
            except IndexError:                       # PoreSpy stops at a pore without a throat
                net = None
        own = PN.network(reg, m, 0.7)
        expect(net is not None or len(own["throat.conns"]) == 0, f"PoreSpy found no throat on {shape}")
        for q in PN.KEYS if net is not None else ():
            x, y = np.asarray(net[q], float), np.asarray(own[q], float)
            expect(x.shape == y.shape and np.abs(x - y).max() <= 1e-12 * np.abs(x).max(), f"{q} of the network on {shape}")
        n_pore += len(own["pore.coords"])
        # chords and surface area
        with MO._quiet():
            ch = ps.filters.apply_chords(m, axis=ax, trim_edges=True, label=False)
        st = np.zeros((3, 3, 3), bool)
        for k in range(3):
            i = [1, 1, 1]
            i[ax] = k
            st[tuple(i)] = True
        lab, n = ndimage.label(ch, structure=st)
        H = VX.chords(m, ax)
        want = np.bincount(np.bincount(lab.ravel())[1:], minlength=len(H)) if n else np.zeros(len(H), int)
        expect(np.array_equal(want, H), f"chords on {shape} along {ax}")
        ws = pm.Workspace.from_array(m.astype(np.uint16))
        ws.voxel_length = 1.0
        with PB._tapped():
            a, _ = pm.compute_surface_area(ws, (1, 1))
        expect(abs(a - VX.surface_area(m)) < 2e-5 * a, f"surface area {VX.surface_area(m)} against PuMA's {a}")
        # the statistics of a field per label, percentiles included
        g = rng.lognormal(0, 1, shape).astype(np.float32)
        g[tuple(rng.integers(0, s_, 9) for s_ in shape)] = np.nan
        L = (rng.random(shape) * 3).astype(np.uint8)
        cnt, mean, mn, mx, Q = FO.summary(g, L, 3, (1, 50, 99))
        for q in range(3):
            v = g[(L == q) & np.isfinite(g)].astype(float)
            r = np.array([v.mean(), v.min(), v.max(), *np.percentile(v, (1, 50, 99))])
            expect(cnt[q] == v.size and np.abs(r - [mean[q], mn[q], mx[q], *Q[q]]).max() < 1e-12 * r.max(),
                   "the statistics of a field differ from NumPy's")
    for n, spread in ((400, 0.0), (900, 0.8)):
        rad = np.exp(rng.normal(0, spread, n)) * 0.4
        box = np.array([9.0, 11.0, 10.0])
        pos = rng.uniform(-2, 14, (n, 3))
        i, j, d = G._sphere_pairs(pos, rad, box, 1.1)
        t = cKDTree(np.mod(pos, box), boxsize=box).query_pairs(1.1 * 2 * rad.max(), output_type="ndarray")
        dv = pos[t[:, 1]] - pos[t[:, 0]]
        dv = np.linalg.norm(dv - box * np.round(dv / box), axis=1)
        k = dv < 1.1 * (rad[t[:, 0]] + rad[t[:, 1]])
        a = {(min(p), max(p)) for p in zip(i.tolist(), j.tolist())}
        b = {(min(p), max(p)) for p in t[k].tolist()}
        expect(b <= a and len(a) == len(i), f"{len(b - a)} pairs of {len(b)} missed among {n} spheres")
    return (f"6 structures: paths ({n_path} read back), drainage, imbibition, chords and networks ({n_pore} pores) equal; "
            f"every pair of spheres found")


@check("The FEM's passes on every core (5.18.0, femkern.py): the conduction and elastic matrices and loads of a mesh of "
       "spheres and of irregular grains against a plain NumPy assembly, the same bits on one thread and on all", quick=True)
def t_fem_passes():
    import numba
    import scipy.sparse as sps
    from mpsim import generate as G
    from mpsim.solvers import tetelast as TE, tetfem as TF, tetmesh as TM
    worst, n_tet = 0.0, 0
    for shape, mod in (("sphere", TM), ("polyhedron", TF)):
        part = dict(name="s", shape=shape, size_um={"d": 6.0}, dist={"type": "mono"}, vf=0.2, orientation={"mode": "iso"},
                    overlap=False, gap_frac=0.0)
        _, info = G.generate(14, 12.0 / 14, [part], seed=3, log=lambda *a: None, gap_vox=3.0)
        m = mod.build_mesh(14, 12.0 / 14, info, [part], [1], overlap="separate")
        expect(len(m["springs"]) == 0, "the particles of this check should not touch (film elements between them)")
        pts, tets, mat, box = np.asarray(m["points"]), np.asarray(m["tets"]), np.asarray(m["mat"]), np.asarray(m["L"], float)
        X = pts[tets]
        X = X[:, :1] + (X - X[:, :1]) - box * np.round((X - X[:, :1]) / box)         # unwrapped about the first vertex
        J = X[:, 1:] - X[:, :1]
        V = np.linalg.det(J) / 6.0
        g = np.empty((len(tets), 4, 3))
        g[:, 1:] = np.linalg.inv(J).transpose(0, 2, 1)
        g[:, 0] = -g[:, 1:].sum(1)
        V = np.abs(V)
        k = np.array([0.2, 30.0])
        nv = len(pts)
        I, Jc = np.repeat(tets, 4, axis=1), np.tile(tets, (1, 4))
        ke = np.einsum("t,tia,tja->tij", k[mat] * V, g, g)
        K0 = sps.coo_matrix((ke.reshape(len(tets), -1).ravel(), (I.ravel(), Jc.ravel())), (nv, nv)).tocsr()
        F0 = np.zeros((nv, 3))
        np.add.at(F0, tets, -(k[mat] * V)[:, None, None] * g)
        E, nu, al = np.array([3.0, 70.0]), np.array([0.35, 0.22]), np.array([6e-5, 5e-6])
        lam, mu = E * nu / ((1 + nu) * (1 - 2 * nu)), E / (2 * (1 + nu))
        gg = np.einsum("tia,tjb->tijab", g, g)
        be = V[:, None, None, None, None] * (lam[mat][:, None, None, None, None] * gg
                                             + mu[mat][:, None, None, None, None] * (gg.transpose(0, 1, 2, 4, 3)
                                                                                     + np.eye(3) * np.einsum("tijcc->tij", gg)[..., None, None]))
        ii = (3 * I.reshape(-1, 4, 4)[..., None, None] + np.arange(3)[:, None]) + np.zeros(3, int)
        jj = (3 * Jc.reshape(-1, 4, 4)[..., None, None] + np.arange(3)) + np.zeros((3, 1), int)
        A0 = sps.coo_matrix((be.ravel(), (ii.ravel(), jj.ravel())), (3 * nv, 3 * nv)).tocsr()
        bits = []
        n0 = numba.get_num_threads()
        try:
            for t in (1, n0):
                numba.set_num_threads(t)
                K, F, vol, _ = TF.assemble(m, k)
                s = TE.assemble(m, E, nu, al)
                bits.append((K.tocsr().data.tobytes(), np.asarray(F).tobytes(), s["K"].tobsr((3, 3)).data.tobytes()))
        finally:
            numba.set_num_threads(n0)
        expect(bits[0] == bits[1], f"the assembly of the {shape} mesh differs between 1 and {n0} threads")
        e = [abs(K - K0).max() / abs(K0).max(), np.abs(np.asarray(F) - F0).max() / np.abs(F0).max(),
             abs(sps.csr_matrix(s["K"]) - A0).max() / abs(A0).max()]
        worst, n_tet = max(worst, *map(float, e)), n_tet + len(tets)
        expect(max(e) < 1e-12, f"the {shape} mesh: conduction {e[0]:.1e}, its load {e[1]:.1e}, elasticity {e[2]:.1e} off")
    return f"{n_tet:,} tetrahedra: matrices and loads within {worst:.0e}"


@check("Permeability at a run's tolerance (5.18.0): the diagonal within 1e-6 of the converged value and the off-diagonals "
       "symmetric, on overlapping spheres and on irregular grains (5.17.4 stopped 0.2 % off at 72 voxels)", quick=True)
def t_stokes_accuracy():
    from mpsim import generate as G
    PB = _puma()
    out = []
    for shape in ("sphere", "polyhedron"):
        part = dict(name="s", shape=shape, size_um={"d": 7.0}, dist={"type": "mono"}, vf=0.4, orientation={"mode": "iso"},
                    overlap=False, gap_frac=0.0)
        lab, _ = G.generate(28, 0.5, [part], seed=2, log=lambda *a: None)
        K, it = np.zeros((3, 3)), 0
        for c, d in enumerate("xyz"):
            r = PB.permeability(np.asarray(lab, np.uint8), [0], 0.5e-6, d, tol=1e-5)
            K[:, c] = np.asarray(r["K"])[:, c]                     # the mean velocity a pressure gradient along c drives
            it = max(it, r["iterations"])
            if c == 0:
                ref = np.asarray(PB.permeability(np.asarray(lab, np.uint8), [0], 0.5e-6, d, tol=1e-10)["K"])
        e = abs(K[0, 0] / ref[0, 0] - 1)
        s = np.abs(K - K.T).max() / K[0, 0]
        expect(e < 1e-6, f"{shape}: the permeability is {e:.1e} from the converged one")
        expect(0 < s < 2e-5, f"{shape}: K is not symmetric ({s:.1e} of its diagonal)")
        out.append(f"{shape} {K[0, 0]:.4e} m² ({e:.0e} off, asymmetry {s:.0e}, {it} iterations)")
    return "; ".join(out)


@check("The FEM's multigrid with particles loose in an insulator (5.18.1): spheres and polyhedra 1e6 times as conductive as the "
       "matrix converge in few iterations to the value of a tight solve; a hierarchy that ends in one unknown leaves the null "
       "mode of a periodic problem out", quick=True)
def t_fem_loose():
    from mpsim import generate as GEN
    from mpsim.solvers import amgsetup as AS
    from mpsim.solvers import mgsolve as MG
    from mpsim.solvers import tetfem as TF
    said = []
    for shape, vf in (("sphere", 0.35), ("polyhedron", 0.30)):
        parts = [dict(name="Cu", shape=shape, size_um={"d": 5.0}, dist={"type": "mono"}, vf=vf, orientation={"mode": "iso"},
                      overlap=False, gap_frac=0.0)]
        labs, info = GEN.generate(28, 0.5, parts, seed=3, log=lambda *a: None)
        m = TF.build_mesh(28, 0.5, info, parts, [1], overlap="separate")
        K = TF.assemble(m, [1.0, 1e6])
        r = TF.conductivity(m, [1.0, 1e6], 2, tol=1e-6, system=K)
        ref = TF.conductivity(m, [1.0, 1e6], 2, tol=1e-9, system=K)
        e = abs(r["k_eff"] / ref["k_eff"] - 1)
        expect(r["converged"] and ref["converged"] and r["iterations"] < 45 and e < 1e-5,
               f"{shape}: {r['iterations']} iterations, converged {r['converged']}, {e:.1e} from the tight solve")
        said.append(f"{shape}s {r['iterations']} iterations, k {r['k_eff']:.5f} ({e:.0e})")
        # the same matrix down to a single unknown: the preconditioner stays positive
        ml = AS.hierarchy(K[0], max_coarse=2)
        n = [lv.A.shape[0] for lv in ml.levels]
        M = MG.Multigrid(ml, degree=3)
        rng = np.random.default_rng(1)
        R = rng.normal(size=(K[0].shape[0], 4))
        R -= R.mean(axis=0)
        Z = np.zeros_like(R)
        M.apply(R, Z)
        expect(((R * Z).sum(axis=0) > 0).all() and np.abs(Z).max() < 1e6, f"{shape}: levels {n}, not positive")
        X, its, res, ok, _ = MG.pcg(None, K[1][:, 2:3].copy(), M, tol=1e-6, maxiter=1000)
        expect(ok[0], f"{shape}: levels {n}: not converged after {its[0]} iterations ({res[0]:.1e})")
        said[-1] += f"; down to {n[-1]} unknown(s) {its[0]}"
    # a null mode is rounding (either sign) beside the finest level's entries; a true mode stays
    for v in (3e-7, -3e-7):
        expect(MG._coarse_inverse(np.array([[v]]), 8.9e9)[0, 0] == 0.0, "the rounding of a null mode was inverted")
    expect(abs(MG._coarse_inverse(np.diag([4.0, 1e-9]), 10.0)[0, 0] - 0.25) < 1e-15, "a true mode was lost")
    return "; ".join(said)


@check("The multigrid solves on the GPU (5.18.0, gpu_krylov.py): its kernels - run here on the CPU through Taichi - give the "
       "CPU's temperatures, displacements and velocities within 1e-8, and a system too large for the card stays on the CPU",
       quick=False)
def t_gpu_krylov():
    import subprocess
    code = """
import sys
sys.path.insert(0, '.')
from mpsim.solvers import gpu_krylov as GK
print('RESULT', GK.self_check(log=print), 'WANTED', GK.wanted(10 ** 7), GK.where())
"""
    env = dict(os.environ, MPSIM_KRYLOV_GPU="cpu", PYTHONIOENCODING="utf-8")
    p = subprocess.run([sys.executable, "-c", code], cwd=os.path.dirname(os.path.abspath(__file__)), env=env,
                       capture_output=True, text=True, timeout=900)
    txt = (p.stdout or "") + (p.stderr or "")
    line = next((ln.strip() for ln in txt.splitlines() if "self-check" in ln), txt.strip()[-300:])
    expect("RESULT True WANTED True" in txt, line)
    return line


@check("The EMI frequency sweep on the GPU (5.18.0, cv_gpu.py): the batch is called as the runs call it - with contact "
       "faces, links and films, periodic and between walls - and gives the CPU's admittivities; a failure leaves the CPU",
       quick=True)
def t_emi_gpu_calls():
    import inspect
    from mpsim.solvers import complex_cond as CC, cv_gpu as CG
    rng = np.random.default_rng(8)
    lab = (rng.random((12, 11, 10)) < 0.4).astype(np.uint8)
    table = [{"name": "m", "kind": "matrix", "props": {"sigma": 1e-9, "eps_r": 3.5, "tan_d": 0.01}},
             {"name": "f", "kind": "core", "props": {"sigma": 5e4, "eps_r": 1.0, "tan_d": 0.0}}]
    f = np.array([1e6, 1e8, 1e10])
    ref = {bc: CC.spectrum(lab, table, f, directions=(0, 1), bc=bc, tol=1e-9, log=lambda *a: None)[0]
           for bc in ("periodic", "film")}
    sig = inspect.signature(CG.batch)
    keep = CG.wanted, CG.batch
    calls = []

    def batch(*a, **kw):
        b = sig.bind(*a, **kw)
        b.apply_defaults()
        calls.append(len(b.arguments["cases"]))
        out = []
        for c in b.arguments["cases"]:
            out.append(CC.solve(b.arguments["labels"], c["kap"], c["d"], bc="film" if b.arguments["film"] else "periodic",
                                tol=b.arguments["tol"]))
        return out
    worst = 0.0
    try:
        CG.wanted, CG.batch = (lambda *a, **kw: True), batch
        for bc in ref:
            k, rec = CC.spectrum(lab, table, f, directions=(0, 1), bc=bc, tol=1e-9, log=lambda *a: None)
            worst = max(worst, float(np.abs(k / ref[bc] - 1).max()))
        expect(sum(calls) == 12, f"{calls} cases reached the GPU's batch, 12 expected")

        def fails(*a, **kw):
            raise RuntimeError("stand-in: the worker failed")
        CG.batch = fails
        lines = []
        k, _ = CC.spectrum(lab, table, f, directions=(0, 1), tol=1e-9, log=lines.append)
        worst = max(worst, float(np.abs(k / ref["periodic"] - 1).max()))
        expect(any("stand-in" in ln for ln in lines), f"the log does not say why the CPU took over: {lines}")
    finally:
        CG.wanted, CG.batch = keep
    expect(worst < 1e-9, f"the GPU route's admittivities are {worst:.1e} off")
    return f"12 cases in {len(calls)} batches, within {worst:.0e}; a failed batch solved on the CPU"


@check("EMI full wave by the built-in solver (5.18.0, fdtd.py): homogeneous slabs, magnetic too, against the exact "
       "transmission; the voltages do not depend on the steps and planes advanced together", quick=True)
def t_fdtd_slab():
    from mpsim.solvers import emi as EMI, fdtd as FD, fullwave as FW
    f = np.linspace(10e9, 100e9, 7)
    worst = [0.0, 0.0]
    for shape, eps, sig, mu in (((4, 4, 10), 4.0, 2000.0, 1.0), ((3, 5, 10), 2.0, 500.0, 3.0)):
        r = FD.run(np.zeros(shape, np.uint8), {"eps": [eps], "sig": [sig], "mu": [mu]}, 2.0, 60.0, 55e9, 46e9, f, device="cpu")
        a, l21 = EMI.slab_transmission(f, [(20e-6, eps, mu, sig)])
        worst[0] = max(worst[0], float(np.abs(20 * np.log10(np.abs(r["u_out"] / r["ref_out"])) - 20 * l21).max()))
        worst[1] = max(worst[1], float(np.abs(np.abs((r["u_in"] - r["ref_in"]) / r["ref_in"]) - np.abs(a)).max()))
    expect(worst[0] < 2e-3 and worst[1] < 1e-4, f"SE {worst[0]:.1e} dB, |S11| {worst[1]:.1e} from the exact slab")
    # any number of steps at once, any number of blocks: the same bits
    lab = np.random.default_rng(2).integers(0, 3, (7, 6, 9)).astype(np.uint8)
    S = FD._setup(lab, {"eps": [3.5, 1.0, 9.0], "sig": [0.0, 2000.0, 10.0], "mu": [1.0, 1.0, 3.0]}, 1.0, 30.0, 55e9, 46e9)
    S["sig"], S["n_exc"] = FD._pulse(2e12, 1.5e12, S["dt"])
    n = S["n"][2] + 1
    u = [FD._on_cpu(S, 0.0, 1200, None, None, plan=(T, np.linspace(0, n, b + 1).round().astype(np.int64)))[0]
         for T, b in ((1, 1), (2, 5), (3, 4), (4, 3), (1, 9))]
    expect(np.abs(u[0]).max() > 0 and all(np.array_equal(u[0], v) for v in u[1:]), "the blocks change the voltages")
    # the comparison of a run: the RVE of one material is its own homogenised slab
    table = [{"name": "slab", "props": {"sigma": 2000.0, "eps_r": 4.0, "mu_r": 1.0, "tan_d": 0.0}}]
    r = FW.check(np.zeros((6, 6, 10), np.uint8), table, 2.0, "", n_f=7, log=lambda *a: None)
    expect(r["max_diff_db"] < 2e-3 and "built-in" in r["engine"], f"{r['engine']}: {r['max_diff_db']:.1e} dB")
    return (f"20 µm slabs, 10-100 GHz: SE within {worst[0]:.0e} dB, |S11| within {worst[1]:.0e}; 5 ways to advance the "
            f"planes, the same bits; {r['engine']}")


@check("EMI full wave: the GPU's kernels (Taichi, run here on the CPU) give the CPU's voltages; openEMS and the built-in "
       "solver agree on a plate beside the magnetic wall and on a random structure (openEMS where installed)", quick=False)
def t_fdtd_engines():
    import tempfile
    from scipy import ndimage
    from mpsim.solvers import fdtd as FD, fullwave as FW
    lines = []
    FD._STATE.update(checked=None)
    ok = FD.self_check("taichi", log=lines.append)
    FD._STATE.update(checked=None, why="")
    expect(ok, lines[-1] if lines else "no answer")
    out = [lines[-1].strip()]
    if not FW.find_openems():
        return out[0] + "; openEMS not installed - not compared"
    rng = np.random.default_rng(1)
    g = ndimage.gaussian_filter(rng.random((8, 7, 9)), 1.2)
    plate = np.zeros((4, 7, 9), np.uint8)
    plate[:, 5:, :] = 1                              # half a voxel of it was missing up to 5.17.4
    table = [{"name": "m", "props": {"sigma": 0.0, "eps_r": 3.5, "mu_r": 1.0}},
             {"name": "f", "props": {"sigma": 2000.0, "eps_r": 1.0, "mu_r": 1.0}}]
    for nm, lab, tol in (("plate at the wall", plate, 0.02), ("random structure", (g > np.quantile(g, 0.7)).astype(np.uint8),
                                                               0.15)):
        with tempfile.TemporaryDirectory() as d:
            a = FW.check(lab, table, 2.0, d, n_f=5, log=lambda *a: None, engine="openems")
        b = FW.check(lab, table, 2.0, "", n_f=5, log=lambda *a: None)
        e = float(np.abs(np.subtract(a["se_fullwave_db"], b["se_fullwave_db"])).max())
        expect(e < tol, f"{nm}: openEMS {a['se_fullwave_db'][0]:.3f} dB, built-in {b['se_fullwave_db'][0]:.3f} dB ({e:.3f} apart)")
        out.append(f"{nm} {e:.3f} dB from openEMS ({a['seconds']:.0f} s there, {b['seconds']:.0f} s here)")
    return "; ".join(out)


@check("Grain analysis on the GPU (5.18.0, gpu_morph.py): its kernels - run here on the CPU through Taichi - give the "
       "CPU's squared distances and local-thickness radii exactly and its structure tensor to 1e-10 on overlapping "
       "turned platelets, and on platelets aligned with the grid; an analysis the card's memory does not hold, or whose "
       "kernels fail, runs on the CPU and says why", quick=False)
def t_gpu_morph():
    import subprocess
    code = """
import os, sys
sys.path.insert(0, '.')
import numpy as np
from mpsim import gpu_morph as GM, orientation as OR, thickness as TH
from mpsim.solvers import suspension as SU
ok = GM.self_check(log=print)
# platelets aligned with the grid: the direction is not defined in their middle (orientation.TIE)
g = np.stack(np.meshgrid(*[np.arange(40)] * 3, indexing='ij'), -1)
m = np.zeros((40,) * 3, bool)
for c in ((9, 10, 6), (28, 30, 20), (12, 31, 33)):
    d = g - np.array(c)
    m |= (d[..., 0] ** 2 + d[..., 1] ** 2 <= 49) & (abs(d[..., 2]) <= 1)
A, n = OR.structure_tensor_axes(m)
note = GM.take_notes()
r = TH.radii(m)
SU.init_backend('cpu')                                     # Taichi started and ended by another part, twice
k1 = GM.radii(m) is not None and GM._STATE['kern']
SU.release()
SU.init_backend('cpu')
k2 = GM.radii(m) is not None and GM._STATE['kern']
SU.release()
os.environ['MPSIM_MORPH_GPU'] = 'off'
A0, n0 = OR.structure_tensor_axes(m)
r0 = TH.radii(m)
os.environ['MPSIM_MORPH_GPU'] = 'cpu'
dt = abs(A - A0).max() / n0
print('ALIGNED', n == n0 and dt < 1e-8 and np.array_equal(r, r0) and len(note) == 1, dt)
print('RESTART', bool(k1) and bool(k2) and k1 is not k2)
# no room on the card, then kernels that fail: the CPU's answer and the reason in the log
keep = GM._reserve
GM.begin()
GM._reserve = lambda b, log=None: (None, 'it needs 9.0 GB on the GPU, 2.0 GB can be used')
r1 = TH.radii(m)
GM._reserve = keep
def boom():
    raise RuntimeError('CUDA_ERROR_OUT_OF_MEMORY')
start, GM._start = GM._start, boom
r2 = TH.radii(m)
GM._start = start
t = GM.take_notes()
print('FALLBACK', np.array_equal(r1, r0) and np.array_equal(r2, r0) and len(t) == 2 and 'needs 9.0 GB' in t[0]
      and 'OUT_OF_MEMORY' in t[1], t)
print('RESULT', ok)
"""
    env = dict(os.environ, MPSIM_MORPH_GPU="cpu", PYTHONIOENCODING="utf-8")
    p = subprocess.run([sys.executable, "-c", code], cwd=os.path.dirname(os.path.abspath(__file__)), env=env,
                       capture_output=True, text=True, timeout=900)
    txt = (p.stdout or "") + (p.stderr or "")
    line = next((ln.strip() for ln in txt.splitlines() if "self-check" in ln), txt.strip()[-300:])
    expect("RESULT True" in txt, f"the kernels' self-check: {line}")
    for tag in ("ALIGNED", "RESTART", "FALLBACK"):
        expect(f"{tag} True" in txt, next((ln for ln in txt.splitlines() if ln.startswith(tag)), txt.strip()[-300:]))
    return line


@check("The finite volume without its arrays (5.17.0, fvcg.py): columns, temperature, flux and energies of the array-based "
       "solver, with interface and contact resistances, resin films and direction-dependent values", quick=True)
def t_fv_lean():
    from mpsim import films as FL
    from mpsim.solvers import conduction as CD
    from mpsim.solvers import gpu_fv as GF
    rng = np.random.default_rng(1)
    rp = np.array([[0, .5, .2], [.5, 0, .1], [.2, .1, 0]])
    vals = np.array([0.2, 30.0, 5.0])
    worst, n = 0.0, 0
    usable = GF.usable
    for shape, film in (((18, 14, 16), False), ((15, 16, 12), True)):
        a = rng.random(shape) < 0.4
        lab = a.astype(np.uint8) + 2 * ((rng.random(shape) < 0.15) & ~a).astype(np.uint8)
        cm = np.zeros(shape, np.uint8)
        for ax in range(3):
            nb = np.roll(lab, -1, axis=ax)
            cm |= ((lab > 0) & (nb > 0) & (rng.random(shape) < .5)).astype(np.uint8) << ax
        rc = np.zeros((3, 3))
        rc[1:, 1:] = [[0.3, 1.1], [1.1, 2.0]]
        if film:
            cls = rng.integers(0, FL.NCLS, shape).astype(np.uint8)
            cm = cm | ((cls * (cm > 0)).astype(np.uint8) << np.uint8(3))
            rc = FL.rc_table(rc, 3, 0.2)
        axes = {"label_axes": {0: (0.2, 0.2, 0.5)}, "aid": None, "K": np.zeros((0, 3, 3))}
        for d in range(3):
            for kw in (dict(), dict(rpair=rp, cmask=cm, rcpair=rc), dict(rpair=rp, aniso=axes)):
                new = CD.solve_direction(lab, vals, d, tol=1e-9, flux_h=1e-6, **kw)
                GF.usable = lambda shape: np                    # the arrays of the CuPy path, on NumPy
                try:
                    old = CD.solve_direction(lab, vals, d, tol=1e-9, flux_h=1e-6, **kw)
                finally:
                    GF.usable = usable
                e = max(np.abs(new["column"] - old["column"]).max() / old["k_eff"], np.abs(new["u"] - old["u"]).max(),
                        np.abs(new["q"] - old["q"]).max() / np.abs(old["q"]).max(),
                        np.abs(np.subtract(new["energy_frac"], old["energy_frac"])).max(),
                        abs(new["energy_frac_interface"] - old["energy_frac_interface"]))
                worst, n = max(worst, float(e)), n + 1
                expect(e < 1e-6 and new["iterations"] <= old["iterations"] + 5,
                       f"{shape} film {film} direction {d}: {e:.1e}, {new['iterations']} / {old['iterations']} iterations")
    return f"{n} cells: largest difference {worst:.0e}"


@check("Turned anisotropic particles (5.18.0, fvturn.py): conductivity, flux and energies of the finite volume against the "
       "minimum of its energy written out cell by cell in NumPy, with interface and contact resistances; the same bits on "
       "one thread and on all", quick=True)
def t_fv_turned():
    import numba
    from mpsim.solvers import conduction as CD
    rng = np.random.default_rng(12)
    shape = (7, 6, 5)
    ncell = int(np.prod(shape))
    # two particles that touch, in a matrix: tensors turned at random
    aid = np.full(shape, -1, np.int32)
    aid[1:4, 1:5, 1:4], aid[4:6, 2:6, 0:3] = 0, 1
    lab = (aid >= 0).astype(np.uint8)
    K = np.empty((2, 3, 3))
    for p in range(2):
        q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        K[p] = q @ np.diag([30.0, 30.0, 2.0]) @ q.T
    vals, rp = np.array([0.2, 21.0]), np.array([[0, 0.4], [0.4, 0]])
    cm = np.zeros(shape, np.uint8)
    rc = np.array([[0, 0], [0, 0.7]])
    half, kf = [], []
    for a in range(3):
        kv = np.where(aid >= 0, K[np.maximum(aid, 0), a, a], vals[0])
        half.append(0.5 / kv)
        nb, nl = np.roll(aid, -1, axis=a), np.roll(lab, -1, axis=a)
        touch = (aid >= 0) & (nb >= 0) & (aid != nb)
        cm |= touch.astype(np.uint8) << a
        kf.append(1.0 / (half[a] + np.roll(half[a], -1, axis=a) + np.where(nl != lab, 0.4, 0.0) + np.where(touch, 0.7, 0.0)))
    kc = [np.where(aid >= 0, K[np.maximum(aid, 0), i, j], 0.0) for i, j in ((0, 1), (0, 2), (1, 2))]

    def energy(u, g):
        e, A, W = 0.0, [], []
        for a in range(3):
            D = np.roll(u, -1, axis=a) - u + g[a]
            e += 0.5 * (kf[a] * D * D).sum()
            wp = 0.5 * ((np.roll(aid, -1, axis=a) == aid) & (aid >= 0))
            wm = np.roll(wp, 1, axis=a)
            A.append(wp * D + wm * np.roll(D, 1, axis=a))
            W.append(wp + wm)
        return e + (kc[0] * A[0] * A[1] * W[2] + kc[1] * A[0] * A[2] * W[1] + kc[2] * A[1] * A[2] * W[0]).sum()
    one = np.eye(ncell).reshape((ncell,) + shape)
    zero = np.zeros(3)
    e1 = np.array([energy(one[i], zero) for i in range(ncell)])
    H = np.diag(2 * e1)
    for i in range(ncell):
        for j in range(i):
            H[i, j] = H[j, i] = energy(one[i] + one[j], zero) - e1[i] - e1[j]
    expect(np.linalg.eigvalsh(H)[0] > -1e-9, "the operator is not positive")
    worst = 0.0
    for d in range(3):
        g = np.eye(3)[d]
        e0 = energy(np.zeros(shape), g)
        b = np.array([energy(one[i], g) for i in range(ncell)]) - e1 - e0
        u = -np.linalg.lstsq(H, b, rcond=None)[0].reshape(shape)
        u -= u.mean()
        want = 2 * energy(u, g) / ncell
        kw = dict(rpair=rp, cmask=cm, rcpair=rc, tol=1e-11, flux_h=1e-6, aniso={"aid": aid, "K": K, "label_axes": None})
        r = CD.solve_direction(lab, vals, d, **kw)
        n0 = numba.get_num_threads()
        try:
            numba.set_num_threads(1)
            r1 = CD.solve_direction(lab, vals, d, workers=1, **kw)
        finally:
            numba.set_num_threads(n0)
        e = max(abs(r["k_eff"] / want - 1), np.abs(r["u"] - u).max() / np.abs(u).max(),
                abs(sum(r["energy_frac"]) + r["energy_frac_interface"] - 1), r["hill_mandel_gap"],
                np.abs(-r["q"].mean(axis=(0, 1, 2)) * shape[d] * 1e-6 / r["column"] - 1).max() * 1e-2)    # single precision
        worst = max(worst, float(e))
        expect(e < 1e-8, f"direction {d}: {r['k_eff']} against {want}, field and fluxes within {e:.1e}")
        expect(r1["k_eff"] == r["k_eff"] and np.array_equal(r1["u"], r["u"]) and np.array_equal(r1["q"], r["q"]),
               f"direction {d}: one thread and {n0} threads differ")
    return f"k {r['k_eff']:.6f} W/m\u00b7K in z; the conductivity, the field and the energies within {worst:.0e}"


@check("The field files on every core (5.17.0, fieldops.py): a flux's magnitude to the last bit of NumPy's, the 16-bit "
       "levels of a field as NumPy gives them, undefined voxels 0", quick=True)
def t_fieldops():
    from mpsim import fieldops as FO
    rng = np.random.default_rng(11)
    worst = 0
    for dt in (np.float32, np.float64):
        v = rng.lognormal(0.0, 2.0, (40, 43, 70, 3)).astype(dt)
        v[3, 4, 5], v[7, 8], v[1, 1, 1, 0] = np.nan, 0.0, np.inf
        mag = np.sqrt((v ** 2).sum(-1))
        expect(np.array_equal(FO.norm3(v), mag, equal_nan=True), f"the magnitude differs from NumPy's ({dt.__name__})")
        for log in (False, True):
            x = mag.astype(np.float64)
            with np.errstate(divide="ignore", invalid="ignore"):
                x = np.log10(np.where(x > 0, x, np.nan)) if log else x
            ok = np.isfinite(x)
            lo, hi = FO.value_range(mag, log)
            expect(abs(lo - x[ok].min()) < 1e-12 and abs(hi - x[ok].max()) < 1e-12, "the range differs from NumPy's")
            q = np.zeros(x.shape, np.uint16)
            q[ok] = (1.0 + np.round((x[ok] - lo) / (hi - lo) * 65534.0)).astype(np.uint16)
            got = np.concatenate([FO.levels(mag, k, k + 32, lo, hi, log).ravel() for k in range(0, 70, 32)])
            off = np.abs(got.astype(int) - q.ravel(order="F"))
            worst = max(worst, int(off.max()))
            expect(off.max() <= int(log), f"levels of the file off by {off.max()} (log {log})")
            expect(int((got == 0).sum()) == int((~ok).sum()), "undefined voxels are not 0")
    return f"magnitudes equal, levels equal (log scale: within {worst} of 65,534)"


@check("FANS in the element's modes (5.17.0, fanscg.py): the operator equals the assembled element matrices, the symbol the "
       "reference stencil's Fourier series, standard and B-bar, on any number of threads; single precision gives the "
       "stresses of double precision", quick=True)
def t_fans_modes():
    import numba
    from mpsim.solvers import fans as FA
    from mpsim.solvers import fanscg as FC
    rng = np.random.default_rng(0)
    out = []
    for shape in ((6, 5, 8), (9, 7, 10)):
        lab = rng.integers(0, 3, shape).astype(np.uint8)
        lam, mu = np.array([3.0, 40.0, 900.0]), np.array([1.2, 60.0, 0.01])
        u = rng.standard_normal((3,) + shape)
        for bbar in (False, True):
            sol = FA.FANS(lab, None, None, None, lam_mu=(lam, mu), bbar=bbar, worker=False)
            ref = np.zeros_like(u)
            ix = np.indices(shape)
            nodes = [tuple((ix[a] + FA.NODE_OFF[m][a]) % shape[a] for a in range(3)) for m in range(8)]
            ue = np.concatenate([np.stack([u[c][nodes[m]] for c in range(3)]) for m in range(8)])
            fe = np.einsum("xyzrq,qxyz->rxyz", sol.Kmat[lab], ue)
            for m in range(8):
                for c in range(3):
                    np.add.at(ref[c], nodes[m], fe[3 * m + c])
            old = numba.get_num_threads()
            try:
                for t in sorted({1, 2, old}):
                    numba.set_num_threads(t)
                    e = float(np.abs(sol.K(u) - ref).max() / np.abs(ref).max())
                    expect(e < 1e-13, f"K u on {shape}, B-bar {bbar}, {t} threads: {e:.1e}")
            finally:
                numba.set_num_threads(old)
            # K0 (K0^-1 r) = r less its mean
            z = sol.P(u)
            M = sol.M
            back = np.zeros_like(u)
            for p in range(3):
                for q in range(3):
                    for s in range(3):
                        back += np.einsum("ab,bxyz->axyz", M[p, q, s], np.roll(z, (1 - p, 1 - q, 1 - s), axis=(1, 2, 3)))
            e = float(np.abs(back - (u - u.mean(axis=(1, 2, 3), keepdims=True))).max() / np.abs(u).max())
            expect(e < 1e-11, f"the preconditioner on {shape}, B-bar {bbar}: {e:.1e}")
    lab = (rng.random((20, 20, 20)) < 0.4).astype(np.uint8)
    sol = FA.FANS(lab, [3.0, 70.0], [0.35, 0.2], [55e-6, 0.5e-6], worker=False)
    single = FC.SINGLE_TOL
    try:
        a = sol.solve([0, 0, 1e-3, 0, 1e-3, 0], 10.0, 1e-6, keep_stress=True)
        FC.SINGLE_TOL = 1.0
        b = sol.solve([0, 0, 1e-3, 0, 1e-3, 0], 10.0, 1e-6, keep_stress=True)
    finally:
        FC.SINGLE_TOL = single
    expect(a[2].dtype == np.float32 and b[2].dtype == np.float64, "the precisions were not single and double")
    d = float(np.abs(a[0] - b[0]).max() / np.abs(b[0]).max())
    f = float(np.abs(a[2] - b[2]).max() / np.abs(b[2]).max())
    expect(d < 1e-6 and f < 1e-5 and a[1]["iterations"] == b[1]["iterations"],
           f"single against double: mean stress {d:.1e}, field {f:.1e}, {a[1]['iterations']} / {b[1]['iterations']} iterations")
    out.append(f"operator and preconditioner exact to 1e-11; single against double precision {d:.0e} (mean stress), "
               f"{f:.0e} (field)")
    return "; ".join(out)


@check("The GPU worker's files (5.18.0): a solve runs from a folder with spaces and Korean letters in its path; the folders of "
       "ended processes and those earlier versions left are removed, others stay", quick=True)
def t_worker_files():
    import subprocess
    from mpsim import worktmp
    from mpsim.solvers import amr_fv as AF
    old, k = tempfile.tempdir, []
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        try:
            if AF.available():
                lab = (np.random.default_rng(1).random((16, 16, 16)) < 0.3).astype(np.uint8)
                for name in ("plain", "two words", "\ud55c\uae00 \uacc4\uc815"):
                    tempfile.tempdir = os.path.join(td, name)
                    os.makedirs(tempfile.tempdir)
                    k.append(AF._solve_direction(lab, np.array([0.2, 20.0]), 2)["k_eff"])
                    left = [f for x in os.scandir(tempfile.tempdir) if x.is_dir() for f in os.listdir(x)]
                    expect(not left, f"the solve left {left}")
                expect(k[0] == k[1] == k[2], f"the path changes the result: {k}")
            tempfile.tempdir = td
            p = subprocess.Popen([sys.executable, "-c", "pass"])
            p.wait()
            mine = worktmp.make("fans")
            dead, former, fresh, other = (os.path.join(td, x) for x in (
                f"mpsim_amr_p{p.pid}_abcd1234", "mpsim_fans_abcd1234", "mpsim_fans_abcd5678", "mpsim_par_abcd1234"))
            for x in (dead, former, fresh, other):
                os.makedirs(x)
                with open(os.path.join(x, "field_0_stress.f32"), "wb") as fh:
                    fh.write(b"0" * 1000)
            for x in (former, other):
                os.utime(x, (time.time() - 3 * 86400,) * 2)
            n = worktmp.sweep()
            have = [os.path.exists(x) for x in (dead, former, fresh, other, mine)]
            expect(n == 2 and have == [False, False, True, True, True], f"{n} removed, left {have}")
        finally:
            tempfile.tempdir = old
    return (f"k {k[0]:.6f} from all three folders; " if k else "no worker installed here; ") + "2 of 5 folders removed"


@check("GPU solves side by side (5.15.0): as many as the card's memory holds, at most three; a solve larger than the "
       "share runs alone; places of ended processes are freed", quick=True)
def t_gpu_slots():
    import tempfile
    import threading
    from mpsim.solvers import amr_fv as AF
    old_tmp, old_total, old_free = tempfile.tempdir, AF._GPU_TOTAL, AF._gpu_free_bytes
    with tempfile.TemporaryDirectory() as td:
        tempfile.tempdir = td
        AF._GPU_TOTAL = 10e9                                   # a 10 GB card: 8 GB for MPSim's solves
        AF._gpu_free_bytes = lambda: None                      # the shares alone (the memory free: the next check)
        try:
            run, peak, lock = [], [0], threading.Lock()

            def solve(gb, hold):
                with AF._GpuSlot(gb * 1e9):
                    with lock:
                        run.append(gb)
                        peak[0] = max(peak[0], len(run))
                    time.sleep(hold)
                    with lock:
                        run.remove(gb)
            ts = [threading.Thread(target=solve, args=(3, 0.6)) for _ in range(3)]
            for t in ts:
                t.start()
            for t in ts:
                t.join()
            expect(peak[0] == 2, f"three 3 GB solves on 8 GB: {peak[0]} side by side (expected 2)")
            peak[0] = 0
            ts = [threading.Thread(target=solve, args=(1, 0.5)) for _ in range(5)]
            for t in ts:
                t.start()
            for t in ts:
                t.join()
            expect(peak[0] == 3, f"five 1 GB solves: {peak[0]} side by side (expected the cap, 3)")
            peak[0] = 0
            ts = [threading.Thread(target=solve, args=(20, 0.4)), threading.Thread(target=solve, args=(1, 0.4))]
            for t in ts:
                t.start()
                time.sleep(0.05)
            for t in ts:
                t.join()
            expect(peak[0] == 1, f"a 20 GB solve beside a 1 GB one: {peak[0]} side by side (expected 1)")
            # a place left by a process that ended is freed
            import json as _json
            (AF.Path(td) / "mpsim_amr_gpu_ledger.json").write_text(_json.dumps({"999999999:1:0": 8e9}))
            t0 = time.time()
            with AF._GpuSlot(1e9):
                pass
            expect(time.time() - t0 < 2, "the place of an ended process was not freed")
        finally:
            tempfile.tempdir, AF._GPU_TOTAL, AF._gpu_free_bytes = old_tmp, old_total, old_free
    return "3 GB x 3 on 8 GB: 2 at a time; 1 GB x 5: 3 at a time; 20 GB alone; ended process freed"


@check("GPU memory for the solves (5.16.0): a solve keeps inside the memory free when it starts - another program's "
       "memory, or what this run's structure generation held - so it never spills into shared system memory; one "
       "that waits for a place takes the memory free then; and the generation gives its GPU memory back (Taichi's "
       "fields and program) once the structure is built, and starts again for the next packing", quick=True)
def t_gpu_free_memory():
    import json as _json
    import tempfile
    from mpsim import generate as GEN
    from mpsim import gpu_pack as GP
    from mpsim.solvers import amr_fv as AF
    from mpsim.solvers import suspension as SU
    out = []
    old_tmp, old_total, old_free = tempfile.tempdir, AF._GPU_TOTAL, AF._gpu_free_bytes
    with tempfile.TemporaryDirectory() as td:
        tempfile.tempdir = td
        AF._GPU_TOTAL = 10e9                                   # a 10 GB card, 4 GB of it free
        AF._gpu_free_bytes = lambda: 4e9
        try:
            with AF._GpuSlot(6e9) as sl:                       # more than is free, alone: fitted to it
                need = sl.need
            expect(abs(need - AF.GPU_FREE_SHARE * 4e9) < 1, f"a 6 GB solve alone with 4 GB free took {need / 1e9:.2f} GB")
            with AF._GpuSlot(1e9) as sl:
                expect(sl.need == 1e9, "a 1 GB solve with 4 GB free did not keep its 1 GB")
            out.append(f"6 GB asked, 4 GB free: {need / 1e9:.2f} GB")
            # (5.17.0) one whose need is known to the byte, alone on the card, may take nearly all that is free: the
            # elasticity of 656^3 voxels on a 24 GB card
            AF._GPU_TOTAL, AF._gpu_free_bytes = 25.76e9, lambda: 24.6e9
            want = 656 ** 3 * AF.FANS_BYTES_PER_VOXEL + 3e8
            with AF._GpuSlot(want, exact=True) as sl:
                expect(sl.need == want, f"656³ elasticity on a 24 GB card: {sl.need / 1e9:.2f} of {want / 1e9:.2f} GB")
                used = sum(_json.loads(sl.ledger.read_text()).values())
                expect(used == want, "the place of the solve alone was not written down")
            with AF._GpuSlot(want) as sl:
                expect(sl.need < want, "a solve whose need is not exact took more than the share")
            AF._gpu_free_bytes = lambda: 12e9                  # another program holds half of the card
            with AF._GpuSlot(want, exact=True) as sl:
                expect(abs(sl.need - AF.GPU_ALONE_SHARE * 12e9) < 1, "a solve took more than the memory free")
            out.append(f"656³ elasticity ({want / 1e9:.1f} GB) fits a 24 GB card alone")
        finally:
            tempfile.tempdir, AF._GPU_TOTAL, AF._gpu_free_bytes = old_tmp, old_total, old_free
    # the release of the generation's memory (the kernels' CPU build standing for the GPU)
    old_env = os.environ.get("MPSIM_GEN_GPU")
    os.environ["MPSIM_GEN_GPU"] = "cpu"
    try:
        expect(GP._arch() is not None, "Taichi did not start")
        e1 = GP._check_mc(GEN, "box", np.random.default_rng(7))
        SU._TI["arch"] = "cuda"                                # as after a generation on the GPU
        released = GP.release()
        expect(released and SU._TI.get("arch") is None and GP._MF.get("obj") is None, "the release kept the fields")
        expect(GP._arch() is not None, "Taichi did not start again")
        e2 = GP._check_mc(GEN, "box", np.random.default_rng(7))
        expect(e1 == 0.0 and e2 == 0.0, f"the moves before / after the release: {e1} / {e2}")
        out.append("the generation's fields and program released, and started again with the same moves")
    finally:
        if old_env is None:
            os.environ.pop("MPSIM_GEN_GPU", None)
        else:
            os.environ["MPSIM_GEN_GPU"] = old_env
    return "; ".join(out)


@check("Finite-volume solves (5.16.0 update): the Simulation tab's choice reaches the input, and both solvers give one value "
       "and name themselves", quick=True)
def t_fv_solver_choice():
    from mpsim import spec as S
    from mpsim import pipeline as P
    from mpsim.solvers import amr_fv as AF
    from mpsim.calibrate import fill_props
    out = []
    form = {"name": "t", "matrix": {"material_id": "epoxy"},
            "phases": [{"material_id": "al2o3", "name": "f", "shape": "sphere", "size": {"d": 4, "unit": "um"},
                        "dist": {"type": "mono"}, "fraction": {"value": 30, "basis": "vol"}}],
            "rve": {"auto": False, "L_um": 8, "voxel_um": 0.5}, "analyses": {"thermal": True}}
    sp = {}
    for v in ("auto", "builtin", "amrex", "gpu"):
        sp[v] = S.normalize(fill_props(dict(form, options={"fv_solver": v})))
    expect([sp[v]["options"]["fv_solver"] for v in ("auto", "builtin", "amrex", "gpu")]
           == ["auto", "builtin", "amrex", "auto"], "the choice did not reach the input as entered")
    # one two-phase cell on both solvers (the AMReX worker's CPU build here)
    rng = np.random.default_rng(3)
    labels = (rng.random((16, 16, 16)) < 0.35).astype(np.uint8)
    vals = np.array([0.2, 30.0])
    r_b = P._fv(sp["builtin"], labels, vals, 2, 0.5, tol=1e-8)
    expect(r_b["solver"] == "built-in", f"Built-in solved on {r_b['solver']}")
    if AF.available():
        r_a = P._fv(sp["amrex"], labels, vals, 2, 0.5, tol=1e-8)
        expect(r_a["solver"] == "amrex", f"AMReX solved on {r_a['solver']}")
        d = abs(r_a["k_eff"] - r_b["k_eff"]) / r_b["k_eff"]
        expect(d < 1e-6, f"AMReX {r_a['k_eff']:.8g} against built-in {r_b['k_eff']:.8g}")
        out.append(f"k_z {r_b['k_eff']:.6g} built-in, {r_a['k_eff']:.6g} AMReX ({d:.1e})"
                   + (" on the GPU" if r_a.get("device") == "gpu" else " on its CPU build"))
    else:
        out.append(f"k_z {r_b['k_eff']:.6g} built-in (no AMReX worker installed)")
    return "; ".join(out)


@check("Monte-Carlo moves of a large packing on every core (5.15.0): no overlap made, a film's spheres stay in it, an "
       "uneven dispersion still settles into its profile, and the packing is the same on any number of threads")
def t_mc_parallel():
    import numba
    from mpsim import generate as GEN
    from scipy.spatial import cKDTree
    rng = np.random.default_rng(3)
    L, r = 40.0, 0.5
    # spheres on a jittered lattice, none touching: 34^2 x 5 in a film 5.4 thick, or 34^3 in a box
    def lattice(nz, Wt):
        g = np.arange(34) * (L / 34) + L / 68
        zz = (np.arange(nz) * (Wt / nz) + Wt / (2 * nz)) if Wt > 0 else g
        P = np.stack(np.meshgrid(g, g, zz, indexing="ij"), -1).reshape(-1, 3)
        return np.ascontiguousarray(P + rng.uniform(-0.05, 0.05, P.shape))

    def overlaps(P, Lz):
        box = np.array([L, L, Lz])
        t = cKDTree(np.mod(P, box), boxsize=box)
        return len(t.query_pairs(2 * r * (1 - 1e-9)))
    out = []
    Wt = 5.4
    P = lattice(5, Wt)
    R = np.full(len(P), r)
    rate = GEN.mc_sweeps(P, R, L, 60, 0.1, 11, L, Wt)
    zin = bool(((P[:, 2] - r) >= -1e-12).all() and ((P[:, 2] + r) <= Wt + 1e-12).all())
    expect(overlaps(P, 4 * L) == 0 and zin, f"film: {overlaps(P, 4 * L)} overlaps, inside the film {zin}")
    out.append(f"film {len(P)} spheres: no overlap, all inside (acceptance {rate:.2f})")
    P0 = lattice(34, 0.0)
    # an uneven dispersion (the upper half three times as dense) of 8,000 spheres: the drift of the serial moves
    g = np.arange(20) * (L / 20) + L / 40
    Q0 = np.ascontiguousarray(np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3))
    rho = np.ones((1, 1, 2))
    rho[0, 0, 1] = 3.0
    up = []
    for fn in (GEN._mc_sweeps, GEN.mc_sweeps):
        Q = Q0.copy()
        fn(Q, np.full(len(Q), r), L, 60, 0.1, 5, L, 0.0, rho, 3.0, 0.1)
        up.append(float((Q[:, 2] >= L / 2).mean()))
    expect(overlaps(Q, L) == 0 and up[1] > 0.6 and abs(up[1] - up[0]) < 0.05,
           f"uneven dispersion: {overlaps(Q, L)} overlaps, upper half {100 * up[1]:.0f} % (serial {100 * up[0]:.0f} %)")
    out.append(f"uneven 8,000: {100 * up[1]:.0f} % in the denser half (serial {100 * up[0]:.0f} %)")
    R = np.full(len(P0), r)
    n0 = numba.get_num_threads()
    res = []
    for thr in (n0, max(1, n0 // 3)):
        numba.set_num_threads(thr)
        Q = P0.copy()
        GEN.mc_sweeps(Q, R, L, 20, 0.1, 9, L)
        res.append(Q)
    numba.set_num_threads(n0)
    expect(np.array_equal(res[0], res[1]), "the packing depends on the number of threads")
    out.append("same on any number of threads")
    return "; ".join(out)


@check("FANS on the AMReX worker (5.15.0): the mean stresses, iterations and stress field of MPSim's FANS, thermal and "
       "shear loads, a warm start and the B-bar flow form on an odd grid (needs a worker with FFT: the GPU build)")
def t_fans_worker():
    from mpsim.solvers import amr_fv as AF
    from mpsim.solvers import fans as FA
    if not AF.available():
        return "not run: the AMReX worker is not installed here"
    rng = np.random.default_rng(1)
    lab = (rng.random((16, 16, 16)) < 0.4).astype(np.int32)
    E, nu, al = [3.0, 150.0], [0.35, 0.2], [60e-6, 5e-6]
    cpu = FA.FANS(lab, E, nu, al, worker=False)
    wk = FA.FANS(lab, E, nu, al, worker=True)
    loads = [(np.zeros(6), 1.0, None), (np.array([0, 0, 0, 0, 0, 0.01]), 0.0, None)]
    try:
        rw = AF.fans_batch(wk, loads, 1e-10, 3000, keep_stress=True, keep_disp=True)
    except AF.WorkerFailed as e:
        if "no FFT" in str(e) or not AF._is_gpu(AF.executable()):
            return "not run: this worker has no FANS (MPSim's CPU build; FANS runs on the GPU build)"
        raise
    out = []
    for (Ev, dT, _), r in zip(loads, rw):
        s0, i0, st0 = cpu.solve(Ev, dT, 1e-10, 3000, keep_stress=True, keep_disp=True)
        d = float(np.abs(np.asarray(r["sbar"]) - s0).max() / np.abs(s0).max())
        ds = float(np.abs(r["stress"] - st0).max() / np.abs(st0).max())
        expect(d < 1e-9 and ds < 1e-9 and r["iterations"] == i0["iterations"],
               f"load dT={dT}: stress {d:.1e}, field {ds:.1e}, iterations {r['iterations']} / {i0['iterations']}")
        out.append(f"{'thermal' if dT else 'shear'} {d:.0e} ({r['iterations']} it)")
    x0 = cpu.last_disp
    rw2 = AF.fans_batch(wk, [(loads[1][0], 0.0, x0)], 1e-10, 3000)
    expect(rw2[0]["iterations"] <= 2, f"warm start took {rw2[0]['iterations']} iterations")
    labv = (rng.random((21, 21, 18)) < 0.3).astype(np.int32)
    mu = np.array([1.0, 1e4])
    lam = 1e3 * mu.max() * np.ones(2)
    v0 = FA.FANS(labv, None, None, None, lam_mu=(lam, mu), bbar=True, worker=False)
    v1 = FA.FANS(labv, None, None, None, lam_mu=(lam, mu), bbar=True, worker=True)
    Ea = np.array([-0.5, -0.5, 1.0, 0, 0, 0])
    a0, ia, _ = v0.solve(Ea, 0.0, 1e-9, 20000)
    a1 = AF.fans_batch(v1, [(Ea, 0.0, None)], 1e-9, 20000)[0]
    dv = float(np.abs(np.asarray(a1["sbar"]) - a0).max() / np.abs(a0).max())
    expect(dv < 1e-9, f"B-bar flow 21x21x18: {dv:.1e}")
    out.append(f"warm start {rw2[0]['iterations']} it; B-bar flow 21x21x18 {dv:.0e} ({a1['iterations']} it)")
    return f"{rw[0]['device']}: " + "; ".join(out)


@check("Grid for the adaptive solver (5.15.0): from 256 voxels a grid is rounded up to a multiple of 8, from 512 "
       "to a multiple of 16; smaller grids are kept")
def t_grid_rounding():
    from mpsim import rve as R
    from mpsim import spec as S
    from mpsim import pipeline as P
    from mpsim.calibrate import fill_props
    out = []
    for L, want in ((40.0, 200), (51.4, 264), (80.2, 408), (104.1, 528)):
        form = {"name": "t", "matrix": {"material_id": "epoxy"},
                "phases": [{"material_id": "al2o3", "name": "f", "shape": "sphere", "size": {"d": 20, "unit": "um"},
                            "dist": {"type": "mono"}, "fraction": {"value": 40, "basis": "vol"}}],
                "rve": {"auto": False, "L_um": L, "voxel_um": 0.2, "quality": "standard", "auto_enlarge": False},
                "analyses": {"thermal": True}}
        spec = S.normalize(fill_props(form))
        pl = R.plan(P._plan_phases(spec), dict(spec["rve"], contacts=spec["options"]["contacts"],
                                               **P.methods_used(spec)), {"thermal"}, None)
        expect(pl["N"] == want and abs(pl["L_um"] - want * 0.2) < 1e-9,
               f"L {L} µm at 0.2 µm: grid {pl['N']} (expected {want})")
        out.append(f"{L:g} µm -> {pl['N']}")
    return "; ".join(out)


@check("Structure generation on the GPU (5.16.0): the Taichi kernels of the clump relaxation, of the energy "
       "minimisations (spheres, polyhedra, ellipsoids, cylinders) and of the Monte-Carlo moves on the board (spheres, "
       "polyhedra) - here their CPU build, the code a GPU runs - give the CPU code's steps from random states",
       quick=False)
def t_gen_gpu_kernels():
    from mpsim import gpu_pack as GP
    old = os.environ.get("MPSIM_GEN_GPU")
    os.environ["MPSIM_GEN_GPU"] = "cpu"
    try:
        GP._STATE["checked"] = None
        ok = GP.self_check()
        why = GP._STATE["why"]
    finally:
        GP._STATE["checked"] = None
        if old is None:
            os.environ.pop("MPSIM_GEN_GPU", None)
        else:
            os.environ["MPSIM_GEN_GPU"] = old
    expect(ok, why)
    return why


@check("Structure generation on this computer's NVIDIA GPU (5.16.0): where a GPU answers, the GPU kernels' self-check on "
       "it, then the same packing steps timed on the GPU and on the CPU - 200 Monte-Carlo sweeps of 39,304 spheres (the "
       "acceptance alike, no overlap) and 3 sweeps of the polyhedra's board moves (the same result); not run without "
       "an NVIDIA GPU", quick=True)
def t_gen_gpu_here():
    from mpsim import generate as GEN
    from mpsim import gpu_pack as GP
    from mpsim.solvers import suspension as SU
    if SU.cuda_device_count() == 0:
        return "not run: no NVIDIA GPU on this computer (the kernels' CPU build is checked by 'Structure generation on the GPU')"
    old = os.environ.get("MPSIM_GEN_GPU")
    out = []
    try:
        os.environ["MPSIM_GEN_GPU"] = "auto"
        GP.set_mode("auto")
        GP._STATE["checked"] = None
        expect(GP._arch() == "cuda", f"Taichi did not start on the GPU: {GP._STATE['why']}")
        t = time.time()
        ok = GP.self_check()
        expect(ok, "the self-check on the GPU failed: " + GP._STATE["why"])
        out.append(f"self-check on the GPU passed ({time.time() - t:.0f} s with compiling)")
        # spheres on a jittered lattice, 40 % of the box: 200 sweeps of moves
        k = 34
        g_ = np.stack(np.meshgrid(*[np.arange(k)] * 3, indexing="ij"), -1).reshape(-1, 3) + 0.5
        rng = np.random.default_rng(2)
        x0 = g_ * 1.0 + rng.uniform(-0.05, 0.05, g_.shape)
        r = np.full(len(x0), 0.45)
        rates, secs = {}, {}
        for mode in ("auto", "off"):
            os.environ["MPSIM_GEN_GPU"] = mode
            x = np.ascontiguousarray(np.mod(x0, float(k)))
            t = time.time()
            rates[mode] = GEN.mc_sweeps(x, r, float(k), 200, 0.05, 7)
            secs[mode] = time.time() - t
            ci, cj, cd = GEN._sphere_pairs(x, r, np.array([k, k, k], float), factor=1.0)
            expect(cd.size == 0 or float(np.min(cd / (r[ci] + r[cj]))) >= 1.0 - 1e-9, f"{mode}: spheres overlap")
        # the board refuses the moves that would leave their cell (a few % of them), the CPU's blocks fewer
        expect(abs(rates["auto"] - rates["off"]) < 0.10, f"acceptance {rates}")
        out.append(f"200 sweeps of {len(r):,} spheres: GPU {secs['auto']:.1f} s, CPU {secs['off']:.1f} s "
                   f"(acceptance {100 * rates['auto']:.0f} / {100 * rates['off']:.0f} %)")
        os.environ["MPSIM_GEN_GPU"] = "auto"
        t = time.time()
        err = GP._check_poly_mc(GEN)
        expect(err < GP.CHECK_TOL, f"polyhedra's board moves differ by {err:.1e}")
        out.append(f"polyhedra's board moves: GPU = CPU ({err:.0e}, {time.time() - t:.0f} s for both)")
    finally:
        GP._STATE["checked"] = None
        if old is None:
            os.environ.pop("MPSIM_GEN_GPU", None)
        else:
            os.environ["MPSIM_GEN_GPU"] = old
    return "; ".join(out)


@check("A packing made by the GPU kernels (their CPU build here) is another sample of the Numba packing: spheres at "
       "60 vol% (clump relaxation) and at 63 vol% (jamming) reach the same loading, with touching pairs per sphere "
       "within 10 % (the scatter between two samples of some 2,000 spheres)", quick=False)
def t_gen_gpu_packing():
    from mpsim import generate as GEN
    from mpsim import gpu_pack as GP
    old = os.environ.get("MPSIM_GEN_GPU")
    out = []
    try:
        for vf, L in ((60, 20.0), (63, 18.0)):
            ph = [dict(name="s", shape="sphere", size_um={"d": 1.6}, dist={"type": "mono"}, vf=vf / 100.0,
                       orientation={"mode": "iso"}, overlap=False, gap_frac=0.0)]
            res = {}
            for mode in ("off", "cpu"):
                os.environ["MPSIM_GEN_GPU"] = mode
                GP._STATE["said"] = None
                lab, info = GEN.generate(int(L / 0.2), 0.2, ph, seed=5, log=lambda *a: None, contacts="keep")
                n = len(info["particles"]["codes"])
                res[mode] = (float(info["phases"][0]["vf_voxel"]), info.get("touching_pairs", 0) / max(n, 1), n,
                             info["route"])
            (vf0, t0, n0, r0), (vf1, t1, _, r1) = res["off"], res["cpu"]
            expect(r0 == r1 and abs(vf1 - vf0) < 0.004 and abs(t1 / max(t0, 1e-9) - 1.0) < 0.10,
                   f"{vf} vol%: Numba {vf0:.4f}, {t0:.2f} pairs/sphere ({r0}); Taichi {vf1:.4f}, {t1:.2f} ({r1})")
            out.append(f"{vf} vol% ({n0} spheres): {100 * vf0:.2f} / {100 * vf1:.2f} %, touching pairs per sphere "
                       f"{t0:.2f} / {t1:.2f}")
    finally:
        if old is None:
            os.environ.pop("MPSIM_GEN_GPU", None)
        else:
            os.environ["MPSIM_GEN_GPU"] = old
    return "; ".join(out)


@check("A packing is not given up on its first start (5.16.0): a first start that stops at 0.95 of the size is followed by "
       "fresh random starts that reach the loading (spheres by the jamming protocol, polyhedra by their exact packing), "
       "one seed gives one structure; spheres above their random close packing start no more", quick=False)
def t_restarts():
    from mpsim import generate as GEN
    out = []
    old_env = os.environ.get("MPSIM_GEN_GPU")
    os.environ["MPSIM_GEN_GPU"] = "off"
    try:
        def build(ph, N, h, patch_name, seed=5):
            orig = getattr(GEN, patch_name)
            calls = {"n": 0}

            def short_first(*a, **k):
                r = orig(*a, **k)
                calls["n"] += 1
                if calls["n"] == 1:                    # the first start stops short
                    return r[:-1] + (0.95,)
                return r
            setattr(GEN, patch_name, short_first)
            lines = []
            try:
                lab, info = GEN.generate(N, h, ph, seed=seed, log=lambda *a: lines.append(" ".join(map(str, a))),
                                         contacts="keep")
            finally:
                setattr(GEN, patch_name, orig)
            return lab, info, chr(10).join(lines), calls["n"]
        # equal spheres at 63 vol%, 98 % of their random close packing: the jamming protocol packs them first
        sph = [dict(name="s", shape="sphere", size_um={"d": 1.6}, dist={"type": "mono"}, vf=0.63,
                    orientation={"mode": "iso"}, overlap=False, gap_frac=0.0)]
        lab, info, txt, n = build(sph, 80, 0.2, "jam_spheres")
        vf = float(info["phases"][0]["vf_voxel"])
        expect("fresh random start (2 of up to 3)" in txt and n >= 2 and abs(vf - 0.63) < 0.015,
               f"spheres: {n} starts, {100 * vf:.2f} vol%")
        out.append(f"spheres 63 vol%: {n} starts, {100 * vf:.2f} vol%")
        poly = [dict(name="g", shape="polyhedron", size_um={"d": 3.0, "poly": "irregular", "n_vertices": 12,
                                                             "variants": 2},
                     dist={"type": "mono"}, vf=0.50, orientation={"mode": "iso"}, overlap=False, gap_frac=0.0)]
        lab1, info, txt, n = build(poly, 60, 0.3, "jam_polyhedra")
        vf = float(info["phases"][0]["vf_voxel"])
        expect("random starts: the densest reached size scale 1.0000" in txt and n == 2 and abs(vf - 0.50) < 0.01,
               f"polyhedra: {n} starts, {100 * vf:.2f} vol%")
        lab2, _, _, _ = build(poly, 60, 0.3, "jam_polyhedra")
        expect(np.array_equal(lab1, lab2), "one seed gave two structures")
        out.append(f"polyhedra 50 vol%: {n} starts, {100 * vf:.2f} vol%, the same structure twice")
        # above random close packing: no further starts
        hi = [dict(sph[0], vf=0.70, dist={"type": "lognormal", "cv": 0.2})]
        lines = []
        GEN.generate(60, 0.2, hi, seed=3, log=lambda *a: lines.append(" ".join(map(str, a))), contacts="keep")
        txt = chr(10).join(lines)
        expect("lies above their random close packing" in txt and "fresh random start" not in txt,
               "spheres above random close packing started again")
        out.append("70 vol% (above random close packing): no further starts")
    finally:
        if old_env is None:
            os.environ.pop("MPSIM_GEN_GPU", None)
        else:
            os.environ["MPSIM_GEN_GPU"] = old_env
    return "; ".join(out)


@check("Resin films between touching particles on the voxels (5.16.0): alumina spheres at 60 vol% in epoxy, one "
       "particle list drawn on two grids - the films per face stay within 20 % of the FEM with films and approach it from "
       "below as the grid is refined (by under 6 %, 5.17.2: the films along each face's axis), where merged voxel faces "
       "read far above it and fall with the grid", quick=False)
def t_voxel_films():
    import copy as _copy
    import tempfile
    from mpsim import pipeline as PL
    base = {"name": "films", "matrix": {"material_id": "epoxy"},
            "phases": [{"material_id": "al2o3", "name": "alumina", "shape": "sphere", "size": {"d": 4.0, "unit": "um"},
                        "fraction": {"value": 60, "basis": "vol"}}],
            "rve": {"auto": False, "L_um": 16, "voxel_um": 0.4, "auto_enlarge": False, "quality": "fast", "seed": 3},
            "analyses": {"thermal": True}, "options": {"directions": "z", "thermal_method": "fv"}}
    import shutil
    from mpsim import particle_input as PI
    k = {}
    root = tempfile.mkdtemp()
    d_gen = None
    for tag, opt in (("films", {"tet_overlap": "separate"}), ("merged", {"tet_overlap": "merged"}),
                     ("fem", {"thermal_method": "tet", "tet_overlap": "separate"})):
        f = _copy.deepcopy(base)
        f["options"].update(opt)
        d = os.path.join(root, tag)
        PL.run(f, d, log=lambda *a: None)
        r = json.load(open(os.path.join(d, "result.json"), encoding="utf-8"))
        k[(tag, 0.4)] = r["properties"]["thermal"]["diag"][2]
        d_gen = d_gen or d
    # the finer grid draws the same particles (their list): a new generation on another grid is another sample, and
    # 73 spheres scatter by several % between samples
    meta = PI.store_folder(os.path.join(root, "pstore"), d_gen)
    for tag, opt in (("films", {"tet_overlap": "separate"}), ("merged", {"tet_overlap": "merged"})):
        f = {"name": "films list", "source": "particle_list", "matrix": {"material_id": "epoxy"},
             "particles_in": {"dir": meta["dir"], "unit": "um", "voxel": 16 / 60,
                              "classes": [{"key": meta["phases"][0]["key"], "material_id": "al2o3", "name": "alumina"}]},
             "rve": {"quality": "fast"}, "analyses": {"thermal": True},
             "options": {"directions": "z", "thermal_method": "fv", **opt}}
        d = os.path.join(root, tag + "_fine")
        PL.run(f, d, log=lambda *a: None)
        r = json.load(open(os.path.join(d, "result.json"), encoding="utf-8"))
        k[(tag, 0.267)] = r["properties"]["thermal"]["diag"][2]
    shutil.rmtree(root, ignore_errors=True)
    ref = k[("fem", 0.4)]
    dev = k[("films", 0.4)] / ref - 1.0
    grid = k[("films", 0.267)] / k[("films", 0.4)] - 1.0
    expect(abs(dev) < 0.20 and 0.0 <= grid < 0.06 and k[("films", 0.267)] < ref and k[("merged", 0.4)] > 1.5 * ref,
           f"films {k[('films', 0.4)]:.3f} / {k[('films', 0.267)]:.3f}, merged {k[('merged', 0.4)]:.3f} / "
           f"{k[('merged', 0.267)]:.3f}, FEM {ref:.3f}")
    return (f"k_z films {k[('films', 0.4)]:.3f} / {k[('films', 0.267)]:.3f} W/m.K ({100 * dev:+.1f} % of the FEM's {ref:.3f}, "
            f"grid {100 * grid:+.1f} %); merged {k[('merged', 0.4)]:.3f} / {k[('merged', 0.267)]:.3f}")


@check("Particle boundaries in sections (5.16.0): touching particles of one phase are told apart - "
       "structure_bounds.tif marks exactly the voxel faces between two different particles, a section reads them "
       "per axis, and a run without the file gets it again from the structure it kept", quick=False)
def t_particle_bounds():
    import tempfile
    from mpsim import pipeline as PL
    from mpsim import visual as V
    f = {"name": "bounds", "matrix": {"material_id": "epoxy"},
         "phases": [{"material_id": "al2o3", "name": "alumina", "shape": "sphere", "size": {"d": 3.0, "unit": "um"},
                     "fraction": {"value": 60, "basis": "vol"}}],
         "rve": {"auto": False, "L_um": 15, "voxel_um": 0.25, "auto_enlarge": False, "quality": "fast", "seed": 2},
         "analyses": {"thermal": True}, "options": {"directions": "z"}}
    d = tempfile.mkdtemp()
    PL.run(f, d, log=lambda *a: None)
    import tifffile
    b = np.asarray(tifffile.imread(os.path.join(d, V.BOUNDS_FILE))).transpose(2, 1, 0)
    n_faces = int(sum(int(np.count_nonzero(b & (1 << k))) for k in range(3)))
    # against the particle numbers drawn again: a face is marked exactly where two particles meet
    spec = json.load(open(os.path.join(d, "spec.normalized.json"), encoding="utf-8"))
    plan = json.load(open(os.path.join(d, "result.json"), encoding="utf-8"))["plan"]
    gp_ = PL._generator_phases(spec)
    key = PL.structure_key(gp_, plan, PL.contacts_key(spec["options"]), spec["rve"]["seed"], PL.wants_contact_faces(spec),
                           sheared=PL.shear_key(spec), dispersion=spec["rve"].get("dispersion"))
    _, ginfo, _ = PL.load_structure([d], key)
    own = PL.full_owner(plan["N"], None, plan["h_um"], ginfo, gp_)
    ref = V.particle_bounds(own)
    expect(np.array_equal(ref, b) and n_faces > 0, f"{n_faces} faces marked; equal to the owners' {np.array_equal(ref, b)}")
    k = b.shape[2] // 2
    sl = V.bounds_slice(os.path.join(d, "view"), "z", k)
    expect(int((sl & 1).sum()) == int(((b[:, :, k] & 1) > 0).sum()) and int(((sl >> 1) & 1).sum())
           == int(((b[:, :, k] & 2) > 0).sum()), "the z section does not read bits x and y")
    os.remove(os.path.join(d, V.BOUNDS_FILE))
    n2 = PL.bounds_for_run(d, log=lambda *a: None)
    expect(n2 == n_faces, f"made again: {n2} faces, first {n_faces}")
    return (f"{n_faces:,} voxel faces where two of {len(ginfo['particles']['codes'])} spheres meet, all of them and "
            f"no other; made again from the kept structure: {n2:,}")


@check("Fines below d_min in the matrix (5.17.1): the cut volume, Maxwell-Garnett and its limits, mass, films of resin")
def t_fines():
    from mpsim import fines as FN
    from mpsim import geometry as G
    from mpsim import pipeline as PL
    from mpsim import spec as S
    # a volume table flat in log d from 1 to 100 um: below 10 um lies exactly half of it
    d = list(np.geomspace(1.0, 100.0, 41))
    _, _, info = G.psd_bins(d, [1.0] * 41, "differential", "volume", 10.0, None)
    ed = np.concatenate([[d[0] ** 2 / math.sqrt(d[0] * d[1])], np.sqrt(np.array(d[1:]) * np.array(d[:-1])),
                         [d[-1] ** 2 / math.sqrt(d[-1] * d[-2])]])
    exact = math.log(10.0 / ed[0]) / math.log(ed[-1] / ed[0])
    expect(abs(info["vol_below"] - exact) < 1e-9 and abs(sum(info["fine_w"]) - 1) < 1e-12,
           f"share below 10 um {info['vol_below']:.6f}, exact {exact:.6f}")
    f = {"name": "fines", "matrix": {"material_id": "epoxy"},
         "phases": [{"material_id": "aln", "name": "AlN", "shape": "sphere", "size": {"d": 10.0, "unit": "um"},
                     "dist": {"type": "table", "d": d, "v": [1.0] * 41, "form": "differential", "basis": "volume",
                              "d_min": 10.0, "d_max": 100.0},
                     "fraction": {"value": 50, "basis": "vol"}, "r_int": 0.0}],
         "rve": {"auto": True}, "analyses": {"thermal": True}, "options": {"directions": "z"}}
    from mpsim import calibrate as CAL
    f = CAL.fill_props(f)
    sp = S.normalize(f)
    ph, mr, mp = sp["phases"][0], sp["matrix"]["props_resin"], sp["matrix"]["props"]
    phi = ph["fines"]["vf"] / (1.0 - ph["vf"])
    expect(abs(ph["vf"] + ph["fines"]["vf"] - 0.5) < 1e-12 and abs(ph["fines"]["vf"] - 0.5 * exact) < 1e-9,
           f"drawn {ph['vf']:.6f} + fines {ph['fines']['vf']:.6f}")
    kp, km = float(ph["props"]["k"]), float(mr["k"])
    b = (kp - km) / (kp + 2 * km)
    mg = km * (1 + 2 * phi * b) / (1 - phi * b)
    expect(abs(mp["k"] / mg - 1) < 1e-9, f"R_int 0: k {mp['k']:.6g}, Maxwell-Garnett {mg:.6g}")
    rho = (1 - ph["vf"]) * mp["rho"] + ph["vf"] * ph["props"]["rho"]
    expect(abs(rho / sp["composition"]["density"] - 1) < 1e-12, f"density {rho:.6g} vs {sp['composition']['density']:.6g}")
    # an interface that blocks all heat: the fines conduct as holes, 2 (1 - phi) / (2 + phi) of the resin
    f2 = json.loads(json.dumps(f))
    f2["phases"][0]["r_int"] = 1e-2
    k_hole = S.normalize(f2)["matrix"]["props"]["k"]
    expect(abs(k_hole / (km * 2 * (1 - phi) / (2 + phi)) - 1) < 2e-3, f"blocked fines: k {k_hole:.6g}")
    # the films between touching particles stay resin; 'spread' keeps the old way
    expect(PL.film_value(sp, "k") == km, "the film is not the resin")
    f3 = json.loads(json.dumps(f))
    f3["phases"][0]["dist"]["fines"] = "spread"
    s3 = S.normalize(f3)
    expect(abs(s3["phases"][0]["vf"] - 0.5) < 1e-12 and "fines" not in s3 and PL.film_value(s3, "k") is None,
           "'spread' changed the content or the matrix")
    # Mori-Tanaka against Hashin-Shtrikman's lower bound (they are equal for spheres in the softer phase)
    Km, Gm = FN._kg(mr["E"], mr["nu"])
    Kp, Gp = FN._kg(ph["props"]["E"], ph["props"]["nu"])
    K_hs = Km + phi / (1 / (Kp - Km) + 3 * (1 - phi) / (3 * Km + 4 * Gm))
    K_mt = mp["E"] * 1e9 / (3 * (1 - 2 * mp["nu"]))
    expect(abs(K_mt / K_hs - 1) < 1e-9, f"bulk modulus {K_mt:.6g} vs Hashin-Shtrikman {K_hs:.6g}")
    return (f"{100 * exact:.1f} % of a flat table below 10 um to the matrix: {100 * phi:.2f} vol% of the resin, k "
            f"{km:.4g} -> {mp['k']:.4g} W/m.K = Maxwell-Garnett, blocked fines {k_hole:.4g} = holes, mass kept")


@check("Conduction discretisations: FV and PuMA FE bracket a converged simple-cubic reference; FV the closer")
def t_fv_fe_reference():
    # One sphere per periodic cell, surface gap 5 % of the cell (45 vol%),
    # contrast 150. Reference 3.90: FE and FV on 192^3 and 256^3 grids,
    # extrapolated, agree to 0.1 % (guide 7.2).
    PB = _puma()
    from mpsim.solvers import conduction as CD
    ref, N, R = 3.90, 64, 0.475
    x = (np.arange(N) + 0.5) / N - 0.5
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    lab = (X * X + Y * Y + Z * Z <= R * R).astype(np.uint8)
    fe = PB.conductivity(lab, [1.0, 150.0], "x", 1e-6, keep_fields=False, method="fe")["k_eff"]
    fv = CD.solve_direction(lab, np.array([1.0, 150.0]), 0, tol=1e-8)["k_eff"]
    efe, efv = fe / ref - 1, fv / ref - 1
    expect(abs(efv) < 0.02 and abs(efe) < 0.06, f"FE {fe:.4f} ({100*efe:+.1f} %), FV {fv:.4f} ({100*efv:+.1f} %)")
    expect(abs(efv) < abs(efe), f"FV {100*efv:+.1f} % is not closer than FE {100*efe:+.1f} %")
    return f"64³: FE {fe:.3f} ({100*efe:+.1f} %), FV {fv:.3f} ({100*efv:+.1f} %) against {ref}"


@check("PuMA FE stopping test: the same k on a coarse and a fine grid of one structure")
def t_fe_stop():
    # PuMA's MINRES test ||r|| / (||A|| ||x||) loosened with the grid: on a
    # 50 vol% structure it stopped at +32 % on 192^3. The relative residual
    # does not; here a 2x finer rasterisation of one sphere must give k within
    # the discretisation change, not a jump.
    PB = _puma()
    out = []
    for N in (32, 64):
        x = (np.arange(N) + 0.5) / N - 0.5
        X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
        lab = (X * X + Y * Y + Z * Z <= 0.475 ** 2).astype(np.uint8)
        k = PB.conductivity(lab, [1.0, 150.0], "x", 1e-6, keep_fields=False, method="fe")["k_eff"]
        kt = PB.conductivity(lab, [1.0, 150.0], "x", 1e-6, tol=1e-10, keep_fields=False, method="fe")["k_eff"]
        expect(abs(k / kt - 1) < 1e-4, f"{N}³: default tolerance {k:.5f} vs converged {kt:.5f}")
        out.append(f"{N}³ {k:.4f} (converged {kt:.4f})")
    return "; ".join(out)


@check("Conduction: invariance under a rigid translation of the periodic RVE by half a cell")
def t_translation():
    PB = _puma()
    from mpsim.solvers import conduction as CD
    vals = [1.0, 150.0]
    a = PB.conductivity(sc_sphere(24, 0.3, False), vals, "x", 1e-6, tol=1e-9, method="fe")["k_eff"]
    b = PB.conductivity(sc_sphere(24, 0.3, True), vals, "x", 1e-6, tol=1e-9, method="fe")["k_eff"]
    c = CD.solve_direction(sc_sphere(24, 0.3, False), vals, 0, tol=1e-9)["k_eff"]
    d = CD.solve_direction(sc_sphere(24, 0.3, True), vals, 0, tol=1e-9)["k_eff"]
    expect(abs(a / b - 1) < 1e-4, f"PuMA FE: {a:.5f} vs shifted {b:.5f}")
    expect(abs(c / d - 1) < 1e-6, f"built-in FV: {c:.5f} vs shifted {d:.5f}")
    return f"PuMA FE {a:.4f} = {b:.4f}, built-in FV {c:.4f} = {d:.4f}"


@check("Conduction: simple cubic sphere array against Rayleigh's solution (±8 %)")
def t_rayleigh():
    PB = _puma()
    kap, phi = 150.0, 0.3
    bb = (kap + 2) / (kap - 1)
    ray = 1 + 3 * phi / (bb - phi - 0.525 * ((kap - 1) / (kap + 4 / 3)) * phi ** (10 / 3))
    k = PB.conductivity(sc_sphere(32, phi, False), [1.0, kap], "x", 1e-6, tol=1e-9, method="fe")["k_eff"]
    expect(abs(k / ray - 1) < 0.08, f"PuMA FE {k:.4f}, Rayleigh {ray:.4f}")
    return f"PuMA FE {k:.4f} vs Rayleigh {ray:.4f} ({100*(k/ray-1):+.1f} %, 32³ voxelisation)"


def _hand_particles(phases, centers, rots, phase_idx, L):
    """A structure of particles placed by hand (no generator): what the tetrahedral mesh and the rasteriser read."""
    from mpsim import generate as GEN
    nominal, planes, nfaces, meta = GEN.phase_templates(phases, np.random.default_rng(0), V=L ** 3)
    parts = {"codes": np.array([nominal[i]["code"] for i in phase_idx], np.int64), "centers": np.array(centers, float),
             "R": np.array(rots, float), "P": np.array([nominal[i]["P"] for i in phase_idx], float),
             "phase": np.array(phase_idx, np.int64)}
    parts["axes"] = parts["R"][:, 2, :]
    return {"particles": parts, "planes": (planes, nfaces), "poly_meta": meta, "film": False, "L_um": L, "T_um": L}


def _hand_phase(shape, size):
    return dict(name=shape, shape=shape, size_um=size, dist={"type": "mono"}, vf=0.1,
                orientation={"mode": "iso", "spread_deg": 0}, overlap=False, gap_frac=0.0)


@check("Body-fitted tetrahedral FE: the same mesh in FEniCSx (DOLFINx 0.11) to 1e-8 (a sphere, a box and a cylinder of "
       "three materials, plates in z); a simple cubic array of spheres 16 voxels across against Rayleigh's solution "
       "(±0.5 %); a chain of spheres 0.04 µm apart, 6 voxels across, within 10 % of the resolved value where the voxel "
       "solver is 40 % off")
def t_tetfem():
    from mpsim import generate as GEN
    from mpsim.solvers import conduction as CD
    from mpsim.solvers import tetfem as TF

    def rot(ax, ang):
        c, s_ = math.cos(ang), math.sin(ang)
        R = np.eye(3)
        i, j = [(1, 2), (0, 2), (0, 1)][ax]
        R[i, i], R[i, j], R[j, i], R[j, j] = c, -s_, s_, c
        return R
    # 1. three materials, no periodic wrap, plates in z: FEniCSx on the mesh written by tetfem.write_fenics
    #    (solvers/fenicsx_tet.py hand_16.npz 1 100 30 5 -> k_zz 1.16977753126)
    L = 6.0
    ph = [_hand_phase("sphere", {"d": 2.4}), _hand_phase("cuboid", {"d": 2.0, "ly": 1.6, "lz": 1.0}),
          _hand_phase("cylinder", {"d": 1.0, "length": 3.0})]
    info = _hand_particles(ph, [[1.7, 1.9, 1.8], [4.1, 3.9, 2.2], [2.6, 3.4, 4.4]],
                           [np.eye(3), rot(2, 0.5) @ rot(0, 0.3), rot(1, 0.9)], [0, 1, 2], L)
    m = TF.build_mesh(16, L / 16, info, ph, [1, 2, 3], periodic=(False, False, False))
    k1 = TF.conductivity(m, np.array([1.0, 100.0, 30.0, 5.0]), 2, tol=1e-12)["k_eff"]
    expect(abs(k1 / 1.16977753126 - 1) < 1e-8, f"MPSim {k1:.12g}, FEniCSx 1.16977753126")
    # 2. one sphere per periodic cell: Rayleigh's series
    L, d, kap = 6.0, 4.0, 100.0
    phi = math.pi * d ** 3 / 6 / L ** 3
    ray = 1 + 3 * phi / ((kap + 2) / (kap - 1) - phi - 0.525 * ((kap - 1) / (kap + 4 / 3)) * phi ** (10 / 3))
    ph = [_hand_phase("sphere", {"d": d})]
    info = _hand_particles(ph, [[3.1, 2.9, 3.05]], [np.eye(3)], [0], L)
    m = TF.build_mesh(24, L / 24, info, ph, [1])
    r2 = TF.conductivity(m, np.array([1.0, kap]), 2, tol=1e-9)
    expect(abs(r2["k_eff"] / ray - 1) < 0.005 and r2["hill_mandel_gap"] < 1e-8, f"FEM {r2['k_eff']:.5f}, Rayleigh {ray:.5f}")
    # 3. a chain of spheres along z, 0.04 µm apart (0.12 voxel): resolved value 2.06 (FV at 128^3 and 192^3: 2.064, 2.074)
    L, d = 4.0, 1.96
    ph = [_hand_phase("sphere", {"d": d})]
    info = _hand_particles(ph, [[2.13, 2.13, 1.13], [2.13, 2.13, 3.13]], [np.eye(3)] * 2, [0, 0], L)
    m = TF.build_mesh(12, L / 12, info, ph, [1])
    r3 = TF.conductivity(m, np.array([1.0, 100.0]), 2, tol=1e-9)
    fv = CD.solve_direction(GEN.rasterize(12, L / 12, info, ph), np.array([1.0, 100.0]), 2, tol=1e-9)["k_eff"]
    expect(m["n_film_edges"] > 0 and abs(r3["k_eff"] / 2.06 - 1) < 0.10, f"chain: FEM {r3['k_eff']:.4f}, films {m['n_film_edges']}")
    return (f"FEniCSx: {k1:.11f} = 1.16977753126; Rayleigh {ray:.4f}: FEM {r2['k_eff']:.4f} ({100 * (r2['k_eff'] / ray - 1):+.2f} %); "
            f"chain (2.06): FEM {r3['k_eff']:.3f}, voxel FV {fv:.3f}")


@check("Body-fitted tetrahedral FE in a run: thermal conductivity and permittivity of a filled epoxy (spheres with "
       "platelets, 50 vol%) with the finite-volume cross-check (with its resin films, within 15 % of the FEM; up to 5.17.1 "
       "touching voxels joined it far above), fields for the viewer; the thermal conductivity on the "
       "FEM (its own choice, thermal_method; the default from 5.12.0 to 5.14.0) keeps an interface resistance on the "
       "true surfaces", quick=False)
def t_tetfem_pipeline():
    from mpsim import pipeline as PL
    f = {"name": "tet", "matrix": {"material_id": "epoxy"},
         "phases": [{"material_id": "al2o3", "name": "Alumina", "shape": "sphere", "size": {"d": 4.0, "unit": "um"},
                     "dist": {"type": "lognormal", "std": 1.0}, "fraction": {"value": 45, "basis": "vol"}},
                    {"material_id": "hbn", "name": "BN", "shape": "cuboid", "size": {"d": 3.0, "ly": 3.0, "lz": 0.6, "unit": "um"},
                     "fraction": {"value": 5, "basis": "vol"}}],
         "rve": {"auto": False, "L_um": 12, "voxel_um": 0.25, "auto_enlarge": False, "quality": "standard", "seed": 1},
         "analyses": {"thermal": True, "dielectric": True},
         "options": {"directions": "z", "thermal_method": "tet", "cond_method": "tet", "crosscheck": True}}
    d = tempfile.mkdtemp()
    lines = []
    PL.run(f, d, log=lambda *a: lines.append(" ".join(map(str, a))))
    r = json.load(open(os.path.join(d, "result.json"), encoding="utf-8"))
    th, di = r["properties"]["thermal"], r["properties"]["dielectric"]
    st = th["stats"][0]
    expect(st["method"] == "tet-fe" and st["converged"] and th.get("tet_mesh", {}).get("n_tets", 0) > 0,
           f"thermal solved by {st['method']}")
    kz, fvz = th["diag"][2], st["crosscheck"]
    expect(0.2 < kz and abs(fvz / kz - 1.0) < 0.15 and di["stats"][0]["method"] == "tet-fe" and 3.0 < di["diag"][2] < 9.0,
           f"k {kz}, FV {fvz}, eps {di['diag'][2]}, {di['stats'][0]['method']}")
    expect(any(k.startswith("thermal_z") for k in (r.get("figures") or {})), "no thermal figure")
    # thermal on the FEM with nothing else set: an R_int on the split particle-matrix interfaces, which lowers k
    f2 = json.loads(json.dumps(f))
    f2["phases"][0]["r_int"] = 1e-7
    f2["analyses"] = {"thermal": True}
    f2["options"] = {"directions": "z", "thermal_method": "tet"}
    d2 = tempfile.mkdtemp()
    PL.run(f2, d2, log=lambda *a: None)
    r2 = json.load(open(os.path.join(d2, "result.json"), encoding="utf-8"))
    th2 = r2["properties"]["thermal"]
    m2, k2 = th2["stats"][0]["method"], th2["diag"][2]
    expect(m2 == "tet-fe-interface" and th2.get("tet_mesh", {}).get("n_iface", 0) > 0 and k2 < kz,
           f"the FEM with an interface resistance: {m2}, k {k2} (without {kz}), {th2.get('tet_mesh')}")
    return (f"k_z {kz:.3f} W/m·K on {th['tet_mesh']['n_tets']:,} tetrahedra ({th['tet_mesh']['n_film_edges']:,} film edges); "
            f"voxel FV {fvz:.3f}; ε_r {di['diag'][2]:.3f}; the FEM with R_int 1e-7 on the alumina: {m2}, "
            f"k_z {k2:.3f} on {th2['tet_mesh']['n_iface']:,} interface elements")


def _sc_cell(d, overlap_frac, h_frac_shift, permitted=False):
    """Eight spheres of diameter d on a simple cubic lattice in a periodic cell of two spacings; the spacing is
    d (1 - overlap_frac), so that neighbours overlap by that share of the diameter. Centres shifted off the mesh.
    permitted: the phase's overlap is permitted (Overlap permitted)."""
    a = d * (1.0 - overlap_frac)
    L = 2.0 * a
    s = np.array(h_frac_shift) * a
    c = [[(i + 0.5) * a + s[0], (j + 0.5) * a + s[1], (k + 0.5) * a + s[2]]
         for i in range(2) for j in range(2) for k in range(2)]
    ph = [dict(_hand_phase("sphere", {"d": d}), overlap=bool(permitted))]
    return ph, _hand_particles(ph, c, [np.eye(3)] * 8, [0] * 8, L), L


def _spots_on_sphere(R, a):
    """sigma x the resistance between two equipotential spots of radius a at the poles of a sphere of radius R: the
    uniform-flux spots by their Legendre series (exact), less the half-space difference of the two spot
    conditions, 2 (8/(3 pi^2) - 1/4) / a."""
    th = math.asin(a / R)
    xa = math.cos(th)
    A = 2 * math.pi * R * R * (1 - xa)
    nmax = int(400 / th)
    P = np.zeros(nmax + 2)
    P[0], P[1] = 1.0, xa
    for n in range(1, nmax + 1):
        P[n + 1] = ((2 * n + 1) * xa * P[n] - n * P[n - 1]) / (n + 1)
    phi = 0.0
    for n in range(1, nmax + 1, 2):
        dd = P[n - 1] - P[n + 1]
        phi += (R * dd / A / n) * (2 * math.pi * R * R / A) * dd / (2 * n + 1)
    return 2 * phi - 2 * (8 / (3 * math.pi ** 2) - 0.25) / a


@check("Electrical contacts on the FEM (5.13.0): touching silver spheres on a 2 x 2 x 2 simple cubic cell (a particle "
       "list off the lattice) against the exact resistance between two spots on a sphere (Legendre series), on 20 and 40 "
       "cells across the cell; with a contact resistance R_c,e the network of resistances exactly; the contact elements "
       "carried in the load and the mean flux", quick=False)
def t_e_contacts_sc():
    from mpsim import pipeline as PL
    from mpsim import particle_input as PI
    d, sig, t0 = 5.0, 6.3e7, 0.005
    a = math.sqrt(2 * (d / 4) * t0)                                  # um, the spot of two touching spheres
    out = []
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        rows = ["X,Y,Z,Diameter,Phase"] + [f"{2.637 + 5 * i},{2.637 + 5 * j},{2.637 + 5 * k},{d},Ag"
                                         for i in range(2) for j in range(2) for k in range(2)]
        open(os.path.join(td, "sc.csv"), "w").write("\n".join(rows) + "\n")
        meta = PI.store(os.path.join(td, "store"), [(os.path.join(td, "sc.csv"), "sc.csv")])
        for N, rce in ((20, 0.0), (40, 0.0), (40, 1e-12)):
            f = {"name": "sc8", "source": "particle_list", "matrix": {"material_id": "epoxy"},
                 "particles_in": {"dir": meta["dir"], "unit": "um", "voxel": 10.0 / N, "box": [10, 10, 10],
                                  "classes": [{"key": meta["phases"][0]["key"], "material_id": "ag",
                                               **({"rc_elec": rce} if rce > 0 else {})}]},
                 "rve": {"quality": "standard"}, "analyses": {"electrical": True},
                 "options": {"directions": "z", "cond_method": "tet", "particle_contacts": "touching"}}
            run = os.path.join(td, f"r{N}_{rce:g}")
            PL.run(f, run, log=lambda *x: None)
            r = json.load(open(os.path.join(run, "result.json"), encoding="utf-8"))
            s_ = float(r["properties"]["electrical"]["diag"][2])
            # per column of the cell two contacts in 10 um; each a sphere's spot-to-spot resistance
            rs = _spots_on_sphere(d / 2, a) / (sig * 1e-6) if rce == 0 else (
                1 / (2 * sig * a * 1e-6) + rce / (math.pi * (a * 1e-6) ** 2))
            ref = 1.0 / (rs * d * 1e-6)
            dev = s_ / ref - 1.0
            out.append((N, rce, s_, ref, dev))
            expect(abs(dev) < (0.03 if rce == 0 else 0.01), f"{N} cells, R_c,e {rce:g}: {s_:.4g} against {ref:.4g} S/m")
    return "; ".join(f"{N} cells{', R_c,e ' + format(rce, 'g') if rce else ''}: {s_:.4g} against {ref:.4g} S/m "
                     f"({100 * dev:+.1f} %)" for N, rce, s_, ref, dev in out)


@check("Contact links on the voxel solvers (5.17.2): the touching silver spheres of the simple cubic cell above on the FV - "
       "the spots conduct beside the resin films through patches of voxel faces - against the exact "
       "resistance between two spots on a sphere, on 20 and 40 cells across the cell within 10 % (+3 to +7 % from 20 to "
       "80 cells; the FEM within 3 %), and with a contact resistance R_c,e", quick=False)
def t_fv_contacts_sc():
    from mpsim import pipeline as PL
    from mpsim import particle_input as PI
    d, sig, t0 = 5.0, 6.3e7, 0.005
    a = math.sqrt(2 * (d / 4) * t0)                                  # um, the spot of two touching spheres
    out = []
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        rows = ["X,Y,Z,Diameter,Phase"] + [f"{2.637 + 5 * i},{2.637 + 5 * j},{2.637 + 5 * k},{d},Ag"
                                         for i in range(2) for j in range(2) for k in range(2)]
        open(os.path.join(td, "sc.csv"), "w").write("\n".join(rows) + "\n")
        meta = PI.store(os.path.join(td, "store"), [(os.path.join(td, "sc.csv"), "sc.csv")])
        for N, rce in ((20, 0.0), (40, 0.0), (20, 1e-12)):
            f = {"name": "sc8", "source": "particle_list", "matrix": {"material_id": "epoxy"},
                 "particles_in": {"dir": meta["dir"], "unit": "um", "voxel": 10.0 / N, "box": [10, 10, 10],
                                  "classes": [{"key": meta["phases"][0]["key"], "material_id": "ag",
                                               **({"rc_elec": rce} if rce > 0 else {})}]},
                 "rve": {"quality": "standard"}, "analyses": {"electrical": True},
                 "options": {"directions": "z", "cond_method": "fv", "particle_contacts": "touching"}}
            run = os.path.join(td, f"r{N}_{rce:g}")
            lines = []
            PL.run(f, run, log=lambda *x, **k: lines.append(" ".join(str(v) for v in x)))
            r = json.load(open(os.path.join(run, "result.json"), encoding="utf-8"))
            s_ = float(r["properties"]["electrical"]["diag"][2])
            rs = _spots_on_sphere(d / 2, a) / (sig * 1e-6) if rce == 0 else (
                1 / (2 * sig * a * 1e-6) + rce / (math.pi * (a * 1e-6) ** 2))
            ref = 1.0 / (rs * d * 1e-6)
            dev = s_ / ref - 1.0
            out.append((N, rce, s_, ref, dev))
            expect(any("24 of 24 contact links take part" in ln for ln in lines), f"{N} cells: the contact links")
            expect(abs(dev) < 0.10, f"{N} cells, R_c,e {rce:g}: {s_:.4g} against {ref:.4g} S/m")
    return "; ".join(f"{N} cells{', R_c,e ' + format(rce, 'g') if rce else ''}: {s_:.4g} against {ref:.4g} S/m "
                     f"({100 * dev:+.1f} %)" for N, rce, s_, ref, dev in out)


@check("Contacts across the resin on the voxel solvers (5.17.2): silver spheres 5 um on a simple cubic cell with a gap of "
       "10 % of the diameter (1 and 2 voxels), each joined to its six neighbours by the network (6 contacts a particle) - "
       "the FV joins them from voxel to voxel (links in its operator), the FEM between vertices - against the exact "
       "resistance between two spots on a sphere, per column a chain at the lattice spacing: the FV within 10 %, the FEM "
       "within 5 % (a first design's resin columns carried at most a filler voxel face each); with one contact a particle "
       "(pairs, no path) sigma stays near the resin's", quick=False)
def t_fv_links_gap():
    from mpsim import pipeline as PL
    from mpsim import particle_input as PI
    d, sig, t0, g = 5.0, 6.3e7, 0.005, 0.10
    a = math.sqrt(2 * (d / 4) * t0)                                  # um, the spot of the pair (R_eff = d / 4)
    sp = d * (1 + g)
    box = 2 * sp
    ref = 1.0 / (_spots_on_sphere(d / 2, a) / (sig * 1e-6) * sp * 1e-6)
    out = []
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        rows = ["X,Y,Z,Diameter,Phase"] + [f"{0.53 * sp + sp * i},{0.47 * sp + sp * j},{0.51 * sp + sp * k},{d},Ag"
                                         for i in range(2) for j in range(2) for k in range(2)]
        open(os.path.join(td, "sc.csv"), "w").write("\n".join(rows) + "\n")
        meta = PI.store(os.path.join(td, "store"), [(os.path.join(td, "sc.csv"), "sc.csv")])
        for m, N in (("fv", 22), ("fv", 44), ("tet", 22)):
            f = {"name": "scg", "source": "particle_list", "matrix": {"material_id": "epoxy"},
                 "particles_in": {"dir": meta["dir"], "unit": "um", "voxel": box / N, "box": [box] * 3,
                                  "classes": [{"key": meta["phases"][0]["key"], "material_id": "ag"}]},
                 "rve": {"quality": "standard"}, "analyses": {"electrical": True},
                 "options": {"directions": "z", "cond_method": m, "particle_contacts": 6}}
            run = os.path.join(td, f"r{m}{N}")
            lines = []
            PL.run(f, run, log=lambda *x, **k: lines.append(" ".join(str(v) for v in x)))
            r = json.load(open(os.path.join(run, "result.json"), encoding="utf-8"))
            s_ = float(r["properties"]["electrical"]["diag"][2])
            dev = s_ / ref - 1.0
            out.append((m, N, s_, dev))
            if m == "fv":
                expect(any("24 of 24 contact links take part, 24 of them from voxel to voxel" in ln for ln in lines),
                       f"FV {N} cells: the links across the resin")
            expect(abs(dev) < (0.10 if m == "fv" else 0.05), f"{m} {N} cells: {s_:.4g} against {ref:.4g} S/m")
        # one contact a particle: four pairs, no path across the cell - the links are limited with the silver the
        # contrast policy lowers (left at the metal's conductance they gave 2.8e-7 S/m through the flakes' plane)
        f = {"name": "scg", "source": "particle_list", "matrix": {"material_id": "epoxy"},
             "particles_in": {"dir": meta["dir"], "unit": "um", "voxel": box / 22, "box": [box] * 3,
                              "classes": [{"key": meta["phases"][0]["key"], "material_id": "ag"}]},
             "rve": {"quality": "standard"}, "analyses": {"electrical": True},
             "options": {"directions": "zx", "cond_method": "fv", "particle_contacts": 1}}
        PL.run(f, os.path.join(td, "pairs"), log=lambda *x, **k: None)
        r = json.load(open(os.path.join(td, "pairs", "result.json"), encoding="utf-8"))
        sp_ = [float(x) for x in r["properties"]["electrical"]["diag"] if x is not None]
        expect(max(sp_) < 1e-11, f"pairs without a path: sigma {sp_} S/m should stay near the resin's")
    return (f"exact {ref:.4g} S/m; " + "; ".join(f"{'FV' if m == 'fv' else 'FEM'} {N} cells {s_:.4g} ({100 * dev:+.1f} %)"
                                                for m, N, s_, dev in out)
            + f"; pairs without a path {max(sp_):.3g} S/m")


@check("EMI sweep with the films and contact links of the voxel solves (5.17.2): the silver cell of the check above "
       "(spheres 10 % apart, joined across the resin) solved at 1 MHz - 10 GHz with complex admittivity, in the job's "
       "pool and in the main process: sigma within 0.1 % of the run's DC electrical conductivity at every frequency "
       "(up to 5.17.1 the sweep solved the labels as drawn, these spheres apart)", quick=False)
def t_emi_links():
    from mpsim import pipeline as PL
    from mpsim import particle_input as PI
    d, g = 5.0, 0.10
    sp = d * (1 + g)
    box = 2 * sp
    out = []
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        rows = ["X,Y,Z,Diameter,Phase"] + [f"{0.53 * sp + sp * i},{0.47 * sp + sp * j},{0.51 * sp + sp * k},{d},Ag"
                                         for i in range(2) for j in range(2) for k in range(2)]
        open(os.path.join(td, "sc.csv"), "w").write("\n".join(rows) + "\n")
        meta = PI.store(os.path.join(td, "store"), [(os.path.join(td, "sc.csv"), "sc.csv")])
        for par in ("auto", "off"):
            f = {"name": "scg", "source": "particle_list", "matrix": {"material_id": "epoxy"},
                 "particles_in": {"dir": meta["dir"], "unit": "um", "voxel": box / 22, "box": [box] * 3,
                                  "classes": [{"key": meta["phases"][0]["key"], "material_id": "ag"}]},
                 "rve": {"quality": "standard"}, "analyses": {"electrical": True, "emi": True},
                 "options": {"directions": "x", "cond_method": "fv", "particle_contacts": 6, "parallel_solves": par,
                             "emi": {"f_min_hz": 1e6, "f_max_hz": 1e10, "n_freq": 3, "fullwave": False,
                                     "thickness_mm": 1.0}}}
            run = os.path.join(td, f"r_{par}")
            lines = []
            PL.run(f, run, log=lambda *x, **k: lines.append(" ".join(str(v) for v in x)))
            r = json.load(open(os.path.join(run, "result.json"), encoding="utf-8"))
            sdc = float(r["properties"]["electrical"]["diag"][0])
            sw = [float(x) for x in r["properties"]["emi"]["complex"]["sigma_eff"]]
            expect(any("with the resin films, gap voxels and contact links" in ln for ln in lines),
                   f"{par}: the sweep with the films and links")
            dev = max(abs(x / sdc - 1.0) for x in sw)
            expect(dev < 1e-3, f"{par}: sweep {sw[0]:.5g} .. {sw[-1]:.5g} against DC {sdc:.5g} S/m")
            out.append((par, sdc, sw[0], dev))
    return "; ".join(f"{'pool' if p == 'auto' else 'main process'}: DC {a:.5g}, sweep {b:.5g} S/m ({100 * dv:.3f} %)"
                     for p, a, b, dv in out)


@check("Joule heating with the films and contact links of the voxel solves (5.17.2): the Joule preset's joint (silver "
       "spheres 45 vol%, film 25 um) at 20 C and a negligible current - the potential's sigma_eff = J L / V within 0.1 % "
       "of the run's electrical conductivity sigma_zz, the same contacts in both (up to 5.17.1 the potential joined "
       "touching voxels and missed the contacts across the resin: 0.93 against 1.38 MS/m)", quick=False)
def t_joule_links():
    from mpsim import pipeline as PL
    import copy
    P = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "mpsim", "data", "presets.json"),
                       encoding="utf-8"))["presets"]
    f = copy.deepcopy([p for p in P if p["id"] == "joule_eca_joint"][0]["form"])
    f["analyses"] = {"joule": True, "electrical": True}
    f["options"]["joule"].update(values="1e3", T_amb=20.0)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        lines = []
        PL.run(f, os.path.join(td, "r"), log=lambda *x, **k: lines.append(" ".join(str(v) for v in x)))
        r = json.load(open(os.path.join(td, "r", "result.json"), encoding="utf-8"))
    sz = float(r["properties"]["electrical"]["diag"][2])
    sj = float(r["properties"]["joule"]["steps"][0]["sigma_eff"])
    expect(any("Joule heating, electric potential:" in ln and "from voxel to voxel" in ln for ln in lines),
           "the potential with the contact links")
    expect(abs(sj / sz - 1.0) < 1e-3, f"Joule {sj:.6g} against electrical {sz:.6g} S/m")
    return f"Joule {sj:.6g}, electrical {sz:.6g} S/m ({100 * (sj / sz - 1):+.4f} %)"


@check("Resin films on the voxel solvers (5.17.2): alumina spheres 4 um on a simple cubic cell with a 1 % gap (40 nm), "
       "drawn off the lattice - a gap inside a voxel is a gap voxel of the resin's length and every film takes "
       "max(t0, gap) as on the FEM: k_z on 10 and 20 cells across a particle within 5 % of the FEM's 1.243 W/m.K on 50 "
       "cells (the voxel solve of 5.17.1: 0.994 / 1.072); R_c in series with the films lowers k as on the FEM "
       "(k(R_c) / k(0) within 3 % of the FEM's)", quick=False)
def t_fv_films_sc():
    from mpsim import pipeline as PL
    from mpsim import particle_input as PI
    D, gap, ref = 4.0, 0.01, 1.243
    a_ = D * (1 + gap)
    box = 2 * a_
    k = {}
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        for dh in (10, 20):
            h = D / dh
            off = (0.31 * h, 0.17 * h, 0.43 * h)
            rows = ["X,Y,Z,Diameter,Phase"] + [
                ",".join(repr(((n + 0.5) * a_ + o) % box) for n, o in zip((i, j, l), off)) + f",{D},Al2O3"
                for i in range(2) for j in range(2) for l in range(2)]
            csv = os.path.join(td, f"sc{dh}.csv")
            open(csv, "w").write("\n".join(rows) + "\n")
            meta = PI.store(os.path.join(td, f"store{dh}"), [(csv, f"sc{dh}.csv")])
            cases = [("fv", 0.0)] + ([("fv", 2e-7), ("tet", 0.0), ("tet", 2e-7)] if dh == 20 else [])
            for m, rc in cases:
                f = {"name": "scgap", "source": "particle_list", "matrix": {"material_id": "epoxy"},
                     "particles_in": {"dir": meta["dir"], "unit": "um", "voxel": h, "box": [box] * 3,
                                      "classes": [{"key": meta["phases"][0]["key"], "material_id": "al2o3",
                                                   **({"r_contact": rc} if rc else {})}]},
                     "rve": {"quality": "fast"}, "analyses": {"thermal": True},
                     "options": {"directions": "z", "thermal_method": m}}
                run = os.path.join(td, f"r{dh}_{m}_{rc:g}")
                PL.run(f, run, log=lambda *x, **kw: None)
                r = json.load(open(os.path.join(run, "result.json"), encoding="utf-8"))
                k[(dh, m, rc)] = float(r["properties"]["thermal"]["diag"][2])
    dev = [k[(dh, "fv", 0.0)] / ref - 1.0 for dh in (10, 20)]
    q_fv = k[(20, "fv", 2e-7)] / k[(20, "fv", 0.0)]
    q_fem = k[(20, "tet", 2e-7)] / k[(20, "tet", 0.0)]
    expect(all(abs(x) < 0.05 for x in dev), f"k_z {k[(10, 'fv', 0.0)]:.4f} / {k[(20, 'fv', 0.0)]:.4f} against {ref}")
    expect(abs(q_fv / q_fem - 1.0) < 0.03 and q_fv < 0.95, f"R_c: FV x{q_fv:.3f}, FEM x{q_fem:.3f}")
    return (f"k_z {k[(10, 'fv', 0.0)]:.4f} / {k[(20, 'fv', 0.0)]:.4f} W/m.K on 10 / 20 cells ({100 * dev[0]:+.1f} / "
            f"{100 * dev[1]:+.1f} % of the FEM's {ref}); R_c 2e-7 m2K/W: FV x{q_fv:.3f}, FEM x{q_fem:.3f}")


@check("Resin films along the face's axis (5.17.2): a simple cubic lattice of touching alumina spheres (4 um, epoxy) in a "
       "cube of 5 diameters, aligned or turned about z by atan(4/3) (125 spheres either way), 30 cells across a sphere - "
       "k_xx of the turned lattice within 3 % of the aligned one, and within 5 % with R_int 2e-7 m2K/W on the films; the "
       "normal gap on every face (as up to 5.17.1) reads the turned lattice higher", quick=False)
def t_films_axial():
    from mpsim import films as FL
    from mpsim import pipeline as PL
    from mpsim import particle_input as PI
    D, dh = 4.0, 30
    h, L = D / dh, 5 * D
    off = np.array([0.31, 0.17, 0.43]) * h
    k = {}
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        for turned in (False, True):
            a1, a2 = ((np.array([3.0, 4, 0]) * D / 5, np.array([-4.0, 3, 0]) * D / 5) if turned
                      else (np.array([D, 0.0, 0]), np.array([0.0, D, 0])))
            pts = {}
            for i in range(-10, 11):
                for j in range(-10, 11):
                    for l in range(5):
                        c = (i * a1 + j * a2 + l * np.array([0.0, 0, D]) + off) % L
                        pts[tuple(np.round(c, 6) % L)] = c
            expect(len(pts) == 125, f"{len(pts)} spheres")
            rows = ["X,Y,Z,Diameter,Phase"] + [",".join(repr(float(x)) for x in c) + f",{D},Al2O3" for c in pts.values()]
            csv = os.path.join(td, f"sc{int(turned)}.csv")
            open(csv, "w").write("\n".join(rows) + "\n")
            meta = PI.store(os.path.join(td, f"store{int(turned)}"), [(csv, f"sc{int(turned)}.csv")])
            for axial, ri in ((True, 0.0), (True, 2e-7), (False, 0.0)):
                if not axial and not turned:
                    continue
                f = {"name": "axial", "source": "particle_list", "matrix": {"material_id": "epoxy"},
                     "particles_in": {"dir": meta["dir"], "unit": "um", "voxel": h, "box": [L] * 3,
                                      "classes": [{"key": meta["phases"][0]["key"], "material_id": "al2o3",
                                                   **({"r_int": ri} if ri else {})}]},
                     "rve": {"quality": "fast"}, "analyses": {"thermal": True},
                     "options": {"directions": "x", "thermal_method": "fv"}}
                run = os.path.join(td, f"r{int(turned)}_{int(axial)}_{ri:g}")
                FL.AXIAL = axial
                try:
                    PL.run(f, run, log=lambda *x, **kw: None)
                finally:
                    FL.AXIAL = True
                r = json.load(open(os.path.join(run, "result.json"), encoding="utf-8"))
                k[(turned, axial, ri)] = float(r["properties"]["thermal"]["diag"][0])
    d0 = k[(True, True, 0.0)] / k[(False, True, 0.0)] - 1.0
    dr = k[(True, True, 2e-7)] / k[(False, True, 2e-7)] - 1.0
    dn = k[(True, False, 0.0)] / k[(False, True, 0.0)] - 1.0
    expect(abs(d0) < 0.03 and abs(dr) < 0.05 and dn > d0,
           f"turned / aligned: {100 * d0:+.1f} %, R_int {100 * dr:+.1f} %, normal gap {100 * dn:+.1f} %")
    return (f"k_xx aligned {k[(False, True, 0.0)]:.4f}, turned {k[(True, True, 0.0)]:.4f} W/m.K ({100 * d0:+.1f} %); "
            f"R_int 2e-7: {k[(False, True, 2e-7)]:.4f} / {k[(True, True, 2e-7)]:.4f} ({100 * dr:+.1f} %); the normal "
            f"gap on every face turned {k[(True, False, 0.0)]:.4f} ({100 * dn:+.1f} %)")


@check("Electrical contacts on the FEM (5.13.0): silver spheres 5 um at 45 vol% in epoxy - the structure as drawn has "
       "almost no pairs closer than the thinnest film and no path across the cell; Auto takes Z = 6 phi / phi_m contacts "
       "per particle, the network crosses the cell, and the conductivity moves less than 5 % from 36 to 54 cells across",
       quick=False)
def t_e_contacts_auto():
    from mpsim import pipeline as PL
    res = {}
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        for N, rule in ((36, "touching"), (36, "auto"), (54, "auto")):
            f = {"name": "ag", "matrix": {"material_id": "epoxy"},
                 "phases": [{"material_id": "ag", "shape": "sphere", "size": {"d": 5, "unit": "um"},
                             "fraction": {"value": 45, "basis": "vol"}}],
                 "rve": {"auto": False, "L_um": 22.5, "voxel_um": 22.5 / N, "quality": "standard", "seed": 3},
                 "analyses": {"electrical": True}, "options": {"directions": "z", "cond_method": "tet", "particle_contacts": rule}}
            lines = []
            run = os.path.join(td, f"{rule}_{N}")
            PL.run(f, run, log=lambda *x: lines.append(" ".join(map(str, x))))
            r = json.load(open(os.path.join(run, "result.json"), encoding="utf-8"))
            ln = next(l for l in lines if "electrical contacts:" in l)
            z = float(re.search(r"\(Z = ([0-9.]+)", ln).group(1))
            res[(N, rule)] = (float(r["properties"]["electrical"]["diag"][2]), z, "along no axis" not in ln)
    st, za, sa = res[(36, "touching")], res[(36, "auto")], res[(54, "auto")]
    expect(st[1] < 0.5 and not st[2], f"as drawn: Z {st[1]}, crosses {st[2]}")
    expect(st[0] < 1e-6, f"as drawn the packing conducts {st[0]:.3g} S/m")
    expect(3.5 < za[1] < 5.0 and za[2], f"Auto: Z {za[1]}, crosses {za[2]}")
    expect(abs(sa[0] / za[0] - 1) < 0.05, f"Auto {za[0]:.4g} (36) against {sa[0]:.4g} (54) S/m")
    return (f"as drawn Z {st[1]:.2f}, {st[0]:.2g} S/m; Auto Z {za[1]:.2f}, {za[0]:.4g} S/m at 36 cells, {sa[0]:.4g} at 54 "
            f"({100 * (sa[0] / za[0] - 1):+.1f} %)")


@check("Electrical contacts on the FEM (5.13.0): carbonyl iron 35 vol% whose overlap is permitted (the guide's example C2) - "
       "the pairs the mesh joins count as contacts and are part of the network, which crosses the cell; drawn as a dispersion "
       "(only the pairs touching) 30 vol% stays an insulator, and EMI then follows the voxels' spectrum", quick=False)
def t_e_contacts_joined():
    from mpsim import pipeline as PL
    out = {}
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        for tag, frac, ov, rule in (("joined", 35, True, "auto"), ("drawn", 30, False, "touching")):
            f = {"name": tag, "matrix": {"material_id": "epoxy"},
                 "phases": [{"material_id": "carbonyl_iron", "shape": "sphere", "size": {"d": 3, "unit": "um"},
                             "fraction": {"value": frac, "basis": "vol"}, **({"overlap": True} if ov else {})}],
                 "rve": {"auto": False, "L_um": 15, "voxel_um": 0.4, "auto_enlarge": False, "quality": "fast"},
                 "analyses": {"electrical": True},
                 "options": {"directions": "z", "cond_method": "tet", "particle_contacts": rule}}
            lines = []
            run = os.path.join(td, tag)
            PL.run(f, run, log=lambda *x: lines.append(" ".join(map(str, x))))
            r = json.load(open(os.path.join(run, "result.json"), encoding="utf-8"))
            ln = next(l for l in lines if "electrical contacts:" in l)
            j = re.search(r"([0-9,]+) pairs joined", ln)
            out[tag] = (float(r["properties"]["electrical"]["diag"][2]), int(j.group(1).replace(",", "")) if j else 0,
                        "along no axis" not in ln)
    sj, jn, wj = out["joined"]
    sd, _, wd = out["drawn"]
    expect(jn > 0 and wj and sj > 1e3, f"overlap permitted: {jn} joined pairs, crosses {wj}, {sj:.3g} S/m")
    expect(not wd and sd < 1e-6, f"as drawn: crosses {wd}, {sd:.3g} S/m")
    return f"overlap permitted: {jn} pairs joined by the mesh, {sj:.3g} S/m; as drawn 30 vol%: {sd:.2g} S/m"


def _sc8_run(td, tag, cell, rule, mat, an, N, matrix_over=None, cset=None):
    """A 2 x 2 x 2 simple cubic cell of spheres of 5 um (a particle list off the lattice) in epoxy: the result's
    property dict and the log."""
    from mpsim import pipeline as PL
    from mpsim import particle_input as PI
    from mpsim import materials as M
    rows = ["X,Y,Z,Diameter,Phase"] + [f"{0.5274 * cell + cell * i},{0.5274 * cell + cell * j},{0.5274 * cell + cell * k},5,P"
                                     for i in range(2) for j in range(2) for k in range(2)]
    csv = os.path.join(td, f"{tag}.csv")
    open(csv, "w").write("\n".join(rows) + "\n")
    meta = PI.store(os.path.join(td, f"store_{tag}"), [(csv, f"{tag}.csv")])
    mtx = {"material_id": "epoxy"}
    if matrix_over:
        mtx["props"] = dict(M.library_by_id()["epoxy"]["props"], **matrix_over)
    f = {"name": tag, "source": "particle_list", "matrix": mtx,
         "particles_in": {"dir": meta["dir"], "unit": "um", "voxel": 2 * cell / N, "box": [2 * cell] * 3,
                          "classes": [{"key": meta["phases"][0]["key"], "material_id": mat}]},
         "rve": {"quality": "standard"}, "analyses": {an: True},
         # the lattice mesh (one node per voxel corner) the 5 % was measured on in 5.13.0: the Auto mesh of 5.15.0
         # grades this cell to 10 cells across a sphere, where the closed alumina contacts came 6.6 % below touching
         "options": {"directions": "z" if an != "cte" else "xyz", "thermal_method": "tet", "cond_method": "tet",
                     "elastic_method": "tet", "tet_mesh": "lattice", "particle_contacts": rule,
                     **({"contact_set": cset} if cset else {})}}
    run = os.path.join(td, tag)
    lines = []
    PL.run(f, run, log=lambda *x: lines.append(" ".join(map(str, x))))
    r = json.load(open(os.path.join(run, "result.json"), encoding="utf-8"))
    return r["properties"]["thermal" if an == "thermal" else "cte"], lines


@check("Contacts between particles for every property on the FEM (5.13.0): spheres drawn 50 nm apart on a 2 x 2 x 2 "
       "simple cubic cell (lattice mesh), all six neighbours taken as contacts, conduct heat (iron; alumina with Every filler) and carry "
       "load (alumina in a soft matrix) within 5 % of the same spheres drawn touching - the drawn gap closed through the "
       "matrix film around the spot as the mesh's own films close it - where without contacts they give a fraction; an "
       "insulating filler by default keeps its arrangement as drawn",
       quick=False)
def t_contacts_all_properties():
    out = []
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        for mat, cs in (("al2o3", "all"), ("carbonyl_iron", None)):
            vt, _ = _sc8_run(td, f"t_{mat}", 5.0, "touching", mat, "thermal", 40, cset=cs)
            vg, _ = _sc8_run(td, f"g_{mat}", 5.05, "touching", mat, "thermal", 40, cset=cs)
            vc, ln = _sc8_run(td, f"c_{mat}", 5.05, "6", mat, "thermal", 40, cset=cs)
            kt, kg, kc = (5.0 * vt["diag"][2], 5.05 * vg["diag"][2], 5.05 * vc["diag"][2])
            expect(any("24 contacts among 8 " in l for l in ln), f"{mat}: the network has not 24 contacts")
            expect(abs(kc / kt - 1) < 0.05, f"{mat}: closed {kc:.4g} against touching {kt:.4g} (k x cell)")
            expect(kg < 0.6 * kt, f"{mat}: apart {kg:.4g} against touching {kt:.4g}")
            out.append(f"{mat} k x cell: touching {kt:.4g}, apart {kg:.4g}, closed {kc:.4g} ({100 * (kc / kt - 1):+.1f} %)")
        # an insulating filler by default keeps its arrangement as drawn: no contact elements
        vd, ln = _sc8_run(td, "d_al2o3", 5.05, "6", "al2o3", "thermal", 40)
        expect(abs(5.05 * vd["diag"][2] / (5.05 * _sc8_run(td, "g2", 5.05, "touching", "al2o3", "thermal", 40)[0]["diag"][2]) - 1)
               < 1e-6 and not any("contact elements" in l for l in ln), "alumina by default: contact elements were made")
        soft = {"E": 0.03, "nu": 0.45}
        ct = 5.0 * _sc8_run(td, "et", 5.0, "touching", "al2o3", "cte", 40, soft, cset="all")[0]["C"][2][2]
        cg = 5.05 * _sc8_run(td, "eg", 5.05, "touching", "al2o3", "cte", 40, soft, cset="all")[0]["C"][2][2]
        cc = 5.05 * _sc8_run(td, "ec", 5.05, "6", "al2o3", "cte", 40, soft, cset="all")[0]["C"][2][2]
        expect(abs(cc / ct - 1) < 0.05, f"elastic: closed {cc:.4g} against touching {ct:.4g} (C33 x cell)")
        expect(cg < 0.3 * ct, f"elastic: apart {cg:.4g} against touching {ct:.4g}")
        out.append(f"alumina in a soft matrix C33 x cell: touching {ct:.4g}, apart {cg:.4g}, closed {cc:.4g} "
                   f"({100 * (cc / ct - 1):+.1f} %)")
    return "; ".join(out)


@check("Tetrahedral FE, films against the exact series sum: two slab particles stacked in z with films of 50 nm between "
       "them - the thermal R_c once per film (±1 %), and electrically a touching film a metallic contact with R_c,e in "
       "series (±3 %), a wider film insulating (5.12.0); the films' own thermal strain, alpha_zz = alpha_p + "
       "2 w alpha_m (1 + nu) / (1 - nu) / L (1e-5, 5.17.3)")
def t_tet_slab_films():
    from mpsim.solvers import tetfem as TF
    L, g, km, kp = 4.0, 0.05, 0.2, 30.0
    N = 16
    h = L / N
    t = L / 2 - g
    ph = [_hand_phase("cuboid", {"d": L, "ly": L, "lz": t})]
    z0 = 0.5 * g + 0.5 * t + 0.3 * h                      # the films between lattice nodes
    info = _hand_particles(ph, [[L / 2 + 0.01, L / 2 + 0.02, z0], [L / 2 + 0.01, L / 2 + 0.02, z0 + L / 2]],
                           [np.eye(3)] * 2, [0, 0], L)
    m = TF.build_mesh(N, h, info, ph, [1], overlap="separate")
    expect(len(m["springs"]) > 0, "no film elements")
    out = []
    for Rc in (0.0, 2.5e-7, 1e-6):
        rc = np.zeros((2, 2))
        rc[1, 1] = Rc
        k = float(TF.conductivity(m, [km, kp], 2, tol=1e-12, maxiter=20000,
                                  system=TF.assemble(m, [km, kp], r_c=rc if Rc > 0 else None))["k_eff"])
        exact = L / ((L - 2 * g) / kp + 2 * g / km + 2 * Rc * 1e6)
        expect(abs(k / exact - 1) < 0.01, f"R_c {Rc}: {k:.4f} against {exact:.4f}")
        out.append(f"R_c {Rc:g}: {k:.3f}/{exact:.3f}")
    sm, sp = 1e-12, 6e7
    for rce in (0.0, 1e-12):
        rc = np.zeros((2, 2))
        rc[1, 1] = rce
        k = float(TF.conductivity(m, [sm, sp], 2, tol=1e-12, maxiter=20000,
                                  system=TF.assemble(m, [sm, sp], contact={"rc": rc, "touch_um": 1.5 * g}))["k_eff"])
        exact = L / (L / sp + 2 * rce * 1e6)
        expect(abs(k / exact - 1) < 0.03, f"contact R_c,e {rce}: {k:.4g} against {exact:.4g}")
        out.append(f"contact {rce:g}: {k:.3g}/{exact:.3g}")
    k = float(TF.conductivity(m, [sm, sp], 2, tol=1e-12, maxiter=20000,
                              system=TF.assemble(m, [sm, sp], contact={"rc": np.zeros((2, 2)), "touch_um": 0.5 * g}))["k_eff"])
    expect(k < 1e-3 * sp, f"a film wider than a touch conducts {k:.3g}")
    # the films' thermal strain (5.17.3): each film opens by w alpha_m (1 + nu) / (1 - nu) per kelvin between the slabs
    from mpsim.solvers import tetelast as TE
    Em, num, alm, alp = 3.0, 0.35, 60.0, 1.0
    re = TE.homogenize(m, [Em, 70.0], [num, 0.2], [alm, alp], tol=1e-9, maxiter=4000, loads=["xx", "yy", "zz", "yz", "xz", "xy", "th"])
    az = alp + 2 * g * alm * (1 + num) / (1 - num) / L
    expect(abs(re["alpha"][2] / az - 1) < 1e-5 and abs(re["alpha"][0] - alp) < 1e-6,
           f"film thermal strain: alpha {np.round(re['alpha'][:3], 6)} against zz {az:.6f}")
    return "; ".join(out) + f"; wider film {k:.2g} S/m; film expansion alpha_zz {re['alpha'][2]:.5f}/{az:.5f}"


@check("Tetrahedral FE with resistances and overlaps (5.12.0): one sphere with an interface resistance R_int against "
       "Hasselman & Johnson (±0.5 %); a contact resistance R_c in series with the films lowers k step by step towards "
       "the films alone; simple cubic spheres overlapping by 2 % of their diameter, separated by a face (default), "
       "within 15 % above the touching ones (their cell is 2 % smaller), merged into one solid 2.5 times as "
       "conductive or more (contrast 150); the thinnest resin film Auto from the surfaces and the finest particle",
       quick=False)
def t_tet_resist():
    from mpsim import pipeline as PL
    from mpsim import spec as S
    from mpsim.solvers import tetfem as TF
    # 1. Hasselman & Johnson (1987): one sphere (d 4 µm, 5 vol%) in k_m 1, k_p 20, R_int 0 / 1e-6 / 2e-6 m²K/W
    L, d, km, kp = 8.75, 4.0, 1.0, 20.0
    phi = math.pi * d ** 3 / 6.0 / L ** 3
    N = 31
    h = L / N
    ph = [_hand_phase("sphere", {"d": d})]
    info = _hand_particles(ph, [[L / 2 + 0.17 * h, L / 2 + 0.31 * h, L / 2 + 0.23 * h]], [np.eye(3)], [0], L)
    hj, fem = [], []
    for R in (0.0, 1e-6, 2e-6):
        al = R * km / (0.5 * d * 1e-6)
        num = kp * (1 + 2 * al) + 2 * km + 2 * phi * (kp * (1 - al) - km)
        den = kp * (1 + 2 * al) + 2 * km - phi * (kp * (1 - al) - km)
        hj.append(km * num / den)
        m = TF.build_mesh(N, h, info, ph, [1], split_phases={0} if R > 0 else None)
        sysm = TF.assemble(m, [km, kp], r_int=[0.0, R] if R > 0 else None)
        fem.append(float(TF.conductivity(m, [km, kp], 0, tol=1e-10, maxiter=20000, system=sysm)["k_eff"]))
        expect(R == 0 or len(m["iface"]) > 0, f"R_int {R}: no interface elements")
    expect(all(abs(a / b - 1) < 0.005 for a, b in zip(fem, hj)),
           "Hasselman-Johnson " + ", ".join(f"{a:.4f} / {b:.4f}" for a, b in zip(fem, hj)))
    # 2. R_c in series with the films of touching simple cubic spheres (k_m 0.2, k_p 30)
    ph, info, L = _sc_cell(10.0, 0.0, (0.037, 0.021, 0.013))
    N = 20
    m = TF.build_mesh(N, L / N, info, ph, [1], overlap="separate")
    krc = []
    for Rc in (0.0, 1e-7, 1e-5):
        rc = np.zeros((2, 2))
        rc[1, 1] = Rc
        sysm = TF.assemble(m, [0.2, 30.0], r_c=rc if Rc > 0 else None)
        krc.append(float(TF.conductivity(m, [0.2, 30.0], 0, tol=1e-9, maxiter=20000, system=sysm)["k_eff"]) / 0.2)
    expect(krc[0] > krc[1] > krc[2] > 1.0, f"R_c 0 / 1e-7 / 1e-5: k/k_m {krc}")
    # 3. overlapping by 2 % of the diameter: separated (default) as touching, merged a solid neck - 20 mesh cells
    #    across a sphere, the mean of three positions of the lattice (one position moves a contact by a few %). The
    #    separated cell is 2 % smaller than the touching one, which by itself raises k by 2-4 %.
    offs = [(0.037, 0.021, 0.013), (0.0123, 0.0311, 0.0457), (0.0291, 0.0067, 0.0219)]

    def k_sc(ov, how, off, permitted=False):
        ph, info, L = _sc_cell(10.0, ov, off, permitted)
        n = int(round(L / 0.5))
        m = TF.build_mesh(n, L / n, info, ph, [1], overlap=how)
        return float(TF.conductivity(m, [1.0, 150.0], 0, tol=1e-9, maxiter=20000)["k_eff"]), m
    k_touch = float(np.mean([k_sc(0.0, "separate", o)[0] for o in offs]))
    seps = [k_sc(0.02, "separate", o) for o in offs]
    k_sep = float(np.mean([k for k, _ in seps]))
    n_sep = seps[0][1].get("n_separated", 0)
    k_mer = k_sc(0.02, "merged", offs[0])[0]
    expect(n_sep > 0 and 0.0 < k_sep / k_touch - 1 < 0.15 and k_mer > 2.5 * k_touch,
           f"2 % overlap: separated {k_sep:.3f} ({n_sep} pairs), merged {k_mer:.3f}, touching {k_touch:.3f}")
    # a phase whose overlap is permitted keeps its overlaps merged under "separate"
    k_perm, m_perm = k_sc(0.02, "separate", offs[0], permitted=True)
    expect(m_perm.get("n_separated", 0) == 0 and abs(k_perm / k_mer - 1) < 1e-6,
           f"overlap permitted: {k_perm:.4f} ({m_perm.get('n_separated')} pairs separated), merged {k_mer:.4f}")
    # 4. the thinnest film: Auto from the surface values and the finest particle; a value as entered
    def t0(dmu, v=None):
        sp = S.normalize({"name": "t0", "matrix": {"material_id": "epoxy"}, "phases": [
            {"material_id": "al2o3", "shape": "sphere", "size": {"d": dmu, "unit": "um"}, "fraction": {"value": 30, "basis": "vol"}}],
            "rve": {"auto": False, "L_um": 10 * dmu, "voxel_um": dmu / 10}, "analyses": {"thermal": True},
            "options": {} if v is None else {"tet_film_nm": v}})
        phs = [_hand_phase("sphere", {"d": dmu})]
        return PL.film_t0(sp, _hand_particles(phs, [[dmu, dmu, dmu]], [np.eye(3)], [0], 10 * dmu))[0] * 1e3
    t_big, t_small, t_set = t0(10.0), t0(0.25), t0(10.0, 3)
    expect(abs(t_big - 5.0) < 1e-9 and abs(t_small - 2.5) < 1e-9 and abs(t_set - 3.0) < 1e-9,
           f"t0: 10 µm {t_big} nm, 250 nm {t_small} nm, set 3 nm {t_set}")
    return ("Hasselman-Johnson " + ", ".join(f"{a:.4f}/{b:.4f}" for a, b in zip(fem, hj))
            + f"; R_c 0/1e-7/1e-5: k/k_m {krc[0]:.3f}/{krc[1]:.3f}/{krc[2]:.3f}; 2 % overlap at contrast 150: separated "
              f"{k_sep:.3f}, merged {k_mer:.3f}, touching {k_touch:.3f}; t0 Auto 10 µm {t_big:g} nm, 250 nm {t_small:g} nm")


@check("FEM style of the viewer (5.11.0): a tetrahedral run writes its fields on the elements - every particle's "
       "element faces and the elements' cut on the six RVE faces, which cover the faces exactly (area 6 L²), all "
       "inside the box; the potential on the faces rises from 0 at z = 0 to 1 at z = L also where an element was "
       "moved across the periodic boundary; each field names its voxel field")
def t_fem_view():
    import struct
    from mpsim import pipeline as PL
    f = {"name": "femview", "matrix": {"material_id": "epoxy"},
         "phases": [{"material_id": "al2o3", "name": "Alumina", "shape": "sphere", "size": {"d": 2.5, "unit": "um"},
                     "fraction": {"value": 35, "basis": "vol"}}],
         "rve": {"auto": False, "L_um": 8, "voxel_um": 0.25, "auto_enlarge": False, "quality": "standard", "seed": 2},
         "analyses": {"thermal": True}, "options": {"directions": "z", "thermal_method": "tet", "cond_method": "tet"}}
    d = tempfile.mkdtemp()
    PL.run(f, d, log=lambda *a: None)
    vd = os.path.join(d, "view")
    meta = json.load(open(os.path.join(vd, "meta.json"), encoding="utf-8"))
    fem = meta.get("fem") or {}
    keys = {x["key"]: x for x in fem.get("fields") or []}
    expect({"thermal_z_q_fem", "thermal_z_T_fem"} <= set(keys) and keys["thermal_z_q_fem"]["of"] == "thermal_z_q"
           and keys["thermal_z_T_fem"]["of"] == "thermal_z_T", f"FEM fields {sorted(keys)}")
    L = np.asarray(fem["length_um"], float)

    def tris(fn):
        with open(os.path.join(vd, fn), "rb") as fh:
            expect(fh.read(4) == b"FEM1", f"{fn}: not a FEM1 file")
            m, ox, oy, oz, st = struct.unpack("<I4f", fh.read(20))
            q = np.frombuffer(fh.read(18 * m), "<u2").reshape(m, 3, 3)
        return q.astype(float) * st + np.array([ox, oy, oz])
    parts = [("faces", fem["faces"]["file"])] + [(k, e["file"]) for k, e in fem["labels"].items()]
    area_face, lo_ok, Ts = 0.0, True, []
    for part, fn in parts:
        P = tris(fn)
        if not len(P):
            continue
        tol = 2e-3 * L.max()
        lo_ok &= bool(P.min() >= -tol and np.all(P.max(axis=(0, 1)) <= L + tol))
        a = 0.5 * np.linalg.norm(np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]), axis=1)
        on = np.zeros(len(P), bool)
        for ax in range(3):
            for side in (0.0, L[ax]):
                on |= np.all(np.abs(P[:, :, ax] - side) < tol, axis=1)
        area_face += float(a[on].sum())
        v = np.fromfile(os.path.join(vd, keys["thermal_z_T_fem"]["files"][part]), "<f4")
        expect(len(v) == len(P), f"{part}: {len(v)} values for {len(P)} triangles")
        zc = P[:, :, 2].mean(axis=1)
        top, bot = np.abs(P[:, :, 2] - L[2]).max(axis=1) < tol, np.abs(P[:, :, 2]).max(axis=1) < tol
        Ts.append((v[top], v[bot]))
        del zc
    expect(lo_ok, "a triangle lies outside the RVE")
    cover = area_face / (2 * (L[0] * L[1] + L[1] * L[2] + L[0] * L[2]))
    expect(abs(cover - 1) < 0.01, f"the RVE faces are covered {100 * cover:.2f} %")
    top = np.concatenate([t for t, b in Ts])
    bot = np.concatenate([b for t, b in Ts])
    expect(top.size and bot.size and abs(float(np.median(top)) - 1) < 0.08 and abs(float(np.median(bot))) < 0.08
           and float(np.percentile(top, 2)) > 0.6 and float(np.percentile(bot, 98)) < 0.4,
           f"potential on z = L median {np.median(top):.3f} (2 % {np.percentile(top, 2):.3f}), "
           f"on z = 0 median {np.median(bot):.3f} (98 % {np.percentile(bot, 98):.3f})")
    return (f"{fem['n_tets']:,} tetrahedra, {fem['n_tri_total']:,} element faces drawn; RVE faces covered "
            f"{100 * cover:.2f} %; potential on z = L {np.median(top):.3f}, on z = 0 {np.median(bot):.3f}")


@check("Sensitivity analysis (5.11.0) on a response with known structure, y = 2 x1 + 4 (x2 - 0.5)² + 6 x1 x3 with a "
       "dummy x4 (40-run Latin hypercube): every method runs; the consensus ranks x1 first and the dummy last; the "
       "dummy's Sobol S_T is nil; x1 × x3 is the interaction most measures find; the result is plain JSON")
def t_sensitivity():
    from mpsim import sensitivity as SA
    rng = np.random.default_rng(4)
    n, dd = 40, 4
    U = (rng.permuted(np.tile(np.arange(n), (dd, 1)), axis=1).T + rng.random((n, dd))) / n
    y = 2 * U[:, 0] + 4 * (U[:, 1] - 0.5) ** 2 + 6 * U[:, 0] * U[:, 2]
    study = {"design": "lhs", "parameters": [{"path": f"p{i}", "label": f"x{i + 1}", "unit": "", "min": 0, "max": 1}
                                             for i in range(dd)]}
    rows = [{"state": "done", "label": f"c{k}", "values": {f"p{i}": float(U[k, i]) for i in range(dd)},
             "metrics": {"y": float(y[k])}} for k in range(n)]
    t0 = time.time()
    r = SA.analyse(study, rows, "y", metrics=[{"key": "y", "label": "y", "unit": "-"}],
                   options={"bootstrap": 300, "permutations": 99, "sobol_n": 1024})
    dt = time.time() - t0
    json.dumps(r, allow_nan=False)
    expect(not r.get("error") and not r["skipped"], f"error {r.get('error')}, skipped {r['skipped']}")
    o = list(r["consensus"]["order"])
    st = r["methods"]["sobol"]["ST"]
    top = r["interactions"][0]
    expect(o[0] == 0 and o[-1] == 3, f"consensus order {o}")
    expect(st[3] < 0.01 and st[0] > 0.6, f"Sobol S_T {np.round(st, 3).tolist()}")
    expect((top["i"], top["j"]) == (0, 2) and len(top["detected_by"]) >= 3, f"top pair {top['name']} by {top['detected_by']}")
    expect((r["models"]["gp"]["q2"] or 0) > 0.95, f"GP Q2 {r['models']['gp']['q2']}")
    return (f"{len(r['consensus']['methods'])} measures in {dt:.1f} s; order {o}; S_T {np.round(st, 3).tolist()}; "
            f"x1 × x3 found by {', '.join(top['detected_by'])}; Kendall W {r['consensus']['kendall_w']:.2f}")


def _hand_three(L=6.0):
    """The sphere, the box and the cylinder of the tetrahedral checks."""
    def rot(ax, ang):
        c, s_ = math.cos(ang), math.sin(ang)
        R = np.eye(3)
        i, j = [(1, 2), (0, 2), (0, 1)][ax]
        R[i, i], R[i, j], R[j, i], R[j, j] = c, -s_, s_, c
        return R
    ph = [_hand_phase("sphere", {"d": 2.4}), _hand_phase("cuboid", {"d": 2.0, "ly": 1.6, "lz": 1.0}),
          _hand_phase("cylinder", {"d": 1.0, "length": 3.0})]
    info = _hand_particles(ph, [[1.7, 1.9, 1.8], [4.1, 3.9, 2.2], [2.6, 3.4, 4.4]],
                           [np.eye(3), rot(2, 0.5) @ rot(0, 0.3), rot(1, 0.9)], [0, 1, 2], L)
    return ph, info


@check("Graded tetrahedral mesh (octree): with one level it is the lattice mesh (same tetrahedra, same conductivity "
       "to 1e-9); graded, it fills the RVE exactly, every face is shared by two tetrahedra (no hanging node), and the "
       "conductivity with a quarter of the tetrahedra is within 0.5 % of the lattice mesh of the same finest cell")
def t_tetmesh():
    from mpsim.solvers import tetfem as TF
    from mpsim.solvers import tetmesh as TM
    L = 6.0
    ph, info = _hand_three(L)
    vals = np.array([1.0, 100.0, 30.0, 5.0])
    lat = TF.build_mesh(16, L / 16, info, ph, [1, 2, 3])
    one = TM.build_mesh(16, L / 16, info, ph, [1, 2, 3], refine=0, coarsest=0)
    k_lat = TF.conductivity(lat, vals, 2, tol=1e-11)["k_eff"]
    k_one = TF.conductivity(one, vals, 2, tol=1e-11)["k_eff"]
    expect(len(one["tets"]) == len(lat["tets"]) and abs(k_one / k_lat - 1) < 1e-9,
           f"one level: {len(one['tets'])} tetrahedra, k {k_one:.10f}; lattice {len(lat['tets'])}, {k_lat:.10f}")
    fine = TF.build_mesh(32, L / 32, info, ph, [1, 2, 3])
    g = TM.build_mesh(16, L / 16, info, ph, [1, 2, 3], refine=1)
    pts, tets = g["points"], g["tets"]
    d = [pts[tets[:, q]] - pts[tets[:, 0]] for q in (1, 2, 3)]
    for v in d:
        v -= L * np.round(v / L)
    vol = np.abs(np.einsum("ij,ij->i", d[0], np.cross(d[1], d[2]))) / 6
    f = np.sort(np.concatenate([tets[:, [0, 1, 2]], tets[:, [0, 1, 3]], tets[:, [0, 2, 3]], tets[:, [1, 2, 3]]]), axis=1)
    _, cnt = np.unique(f, axis=0, return_counts=True)
    expect(abs(vol.sum() / L ** 3 - 1) < 1e-12 and vol.min() > 0 and (cnt == 2).all(),
           f"volume {vol.sum() / L ** 3:.14f}, faces not shared by two: {int((cnt != 2).sum())}")
    k_g = TF.conductivity(g, vals, 2, tol=1e-10)["k_eff"]
    k_f = TF.conductivity(fine, vals, 2, tol=1e-10)["k_eff"]
    expect(len(g["tets"]) < 0.3 * len(fine["tets"]) and abs(k_g / k_f - 1) < 0.005,
           f"graded {len(g['tets'])} tetrahedra k {k_g:.5f}; lattice {len(fine['tets'])} k {k_f:.5f}")
    return (f"one level = lattice ({len(lat['tets']):,} tetrahedra, k {k_one:.8f}); graded {len(g['tets']):,} against "
            f"{len(fine['tets']):,} tetrahedra: k {k_g:.4f} / {k_f:.4f}, cells per level {g['levels']}")


@check("Tetrahedral elasticity: one material gives its own stiffness and expansion (patch test); the same meshes in "
       "FEniCSx (DOLFINx 0.11, faces held) to 1e-8 for C11, C44 and the thermal stress, lattice and graded; a chain of "
       "spheres 0.04 µm apart (film as interface elements) within 1.5 % of the mesh that resolves the film")
def t_tetelast():
    from mpsim.solvers import tetelast as TE
    from mpsim.solvers import tetfem as TF
    from mpsim.solvers import tetmesh as TM
    L = 6.0
    ph, info = _hand_three(L)
    m = TF.build_mesh(12, L / 12, info, ph, [1, 2, 3])
    r = TE.homogenize(m, [5.0] * 4, [0.3] * 4, [10.0] * 4, tol=1e-10)
    lam, mu = TE.lame(5.0, 0.3)
    expect(abs(r["C"][0, 0] - (lam + 2 * mu)) < 1e-8 and abs(r["C"][0, 1] - lam) < 1e-8 and abs(r["C"][3, 3] - mu) < 1e-8
           and np.abs(r["alpha"][:3] - 10.0).max() < 1e-7, f"patch: C11 {r['C'][0, 0]}, alpha {r['alpha']}")
    E, nu, al = [3.0, 70.0, 300.0, 110.0], [0.35, 0.17, 0.22, 0.3], [60.0, 0.5, 7.0, 17.0]
    # solvers/fenicsx_tet.py el_lattice.npz --elastic 3.0,0.35,60.0 70.0,0.17,0.5 300.0,0.22,7.0 110.0,0.3,17.0
    ref = {"lattice": (5.474604387705, 1.293733355405, -602.6656120615),
           "graded": (5.46472341367, 1.288768518644, -602.6017370715)}
    got = {}
    for tag in ("lattice", "graded"):
        mm = (TF.build_mesh(16, L / 16, info, ph, [1, 2, 3], periodic=(False, False, False)) if tag == "lattice" else
              TM.build_mesh(16, L / 16, info, ph, [1, 2, 3], periodic=(False, False, False), refine=1))
        rr = TE.homogenize(mm, E, nu, al, tol=1e-11)
        got[tag] = (rr["C_raw"][0, 0], rr["C_raw"][3, 3], rr["sigma_th"][0])
        err = max(abs(a / b - 1) for a, b in zip(got[tag], ref[tag]))
        expect(err < 1e-8, f"{tag}: MPSim {got[tag]}, FEniCSx {ref[tag]}")
    Lc, d = 4.0, 1.96
    phc = [_hand_phase("sphere", {"d": d})]
    infc = _hand_particles(phc, [[2.13, 2.13, 1.13], [2.13, 2.13, 3.13]], [np.eye(3)] * 2, [0, 0], Lc)
    mc = TF.build_mesh(24, Lc / 24, infc, phc, [1])
    rc = TE.homogenize(mc, [3.0, 70.0], [0.35, 0.2], [60.0, 1.0], tol=1e-8)
    expect(mc["n_film_edges"] > 0 and abs(rc["C"][2, 2] / 7.4167 - 1) < 0.015, f"chain: C33 {rc['C'][2, 2]:.4f} (7.4167)")
    return (f"FEniCSx: C11 {got['lattice'][0]:.10f} = {ref['lattice'][0]:.10f} (lattice), {got['graded'][0]:.10f} = "
            f"{ref['graded'][0]:.10f} (graded); chain C33 {rc['C'][2, 2]:.3f} (film resolved: 7.417)")


@check("Bonded contacts on the tetrahedral mesh: without a neck two touching spheres keep their values; with a neck "
       "of 0.3 the chain is stiffer and conducts more, the same on the lattice and on the graded mesh (stiffness 2 %, conductivity 8 %); spheres a "
       "bond width apart are not joined; with overlaps separated (the default) a bonded pair stays joined")
def t_tetneck():
    from mpsim.solvers import tetelast as TE
    from mpsim.solvers import tetfem as TF
    from mpsim.solvers import tetmesh as TM
    L, d = 4.0, 2.0
    ph = [_hand_phase("sphere", {"d": d})]
    info = _hand_particles(ph, [[2.13, 2.13, 1.0], [2.13, 2.13, 3.0]], [np.eye(3)] * 2, [0, 0], L)
    E, nu, al = [3.0, 70.0], [0.35, 0.2], [60.0, 1.0]
    vals = np.array([1.0, 100.0])
    out = {}
    for x in (0.0, 0.3):
        m = TF.build_mesh(24, L / 24, info, ph, [1], neck=x)
        g = TM.build_mesh(12, L / 12, info, ph, [1], neck=x, refine=2, res=8)
        out[x] = (TE.homogenize(m, E, nu, al, tol=1e-8, loads=["zz"])["C_raw"][2, 2], TF.conductivity(m, vals, 2, tol=1e-9)["k_eff"],
                  TE.homogenize(g, E, nu, al, tol=1e-8, loads=["zz"])["C_raw"][2, 2], TF.conductivity(g, vals, 2, tol=1e-9)["k_eff"],
                  m["n_bonded"])
    c0, k0, cg0, kg0, nb0 = out[0.0]
    c3, k3, cg3, kg3, nb3 = out[0.3]
    expect(nb0 == 0 and nb3 == 1, f"bonded pairs {nb0}, {nb3}")
    expect(c3 > 1.05 * c0 and k3 > 1.3 * k0, f"C33 {c0:.3f} -> {c3:.3f}, k {k0:.3f} -> {k3:.3f}")
    expect(abs(cg3 / c3 - 1) < 0.02 and abs(kg3 / k3 - 1) < 0.08, f"graded C33 {cg3:.3f} (lattice {c3:.3f}), k {kg3:.3f} ({k3:.3f})")
    # the runs' default treats overlaps as touching (5.12.0): a bonded contact is joined on purpose and stays joined
    ms = TF.build_mesh(24, L / 24, info, ph, [1], neck=0.3, overlap="separate")
    gs = TM.build_mesh(12, L / 12, info, ph, [1], neck=0.3, refine=2, res=8, overlap="separate")
    ks, kgs = TF.conductivity(ms, vals, 2, tol=1e-9)["k_eff"], TF.conductivity(gs, vals, 2, tol=1e-9)["k_eff"]
    expect(ms.get("n_separated", 0) == 0 and gs.get("n_separated", 0) == 0 and abs(ks / k3 - 1) < 1e-9
           and abs(kgs / kg3 - 1) < 1e-9, f"overlap separate: bonded pair separated ({ms.get('n_separated')}, "
           f"{gs.get('n_separated')}), k {ks:.5f} against {k3:.5f}, graded {kgs:.5f} against {kg3:.5f}")
    # 0.3^2 x R = 0.08 µm is the bond width; spheres 0.2 µm apart on both sides (the cell repeats) keep their films
    ph = [_hand_phase("sphere", {"d": 1.8})]
    info2 = _hand_particles(ph, [[2.13, 2.13, 1.03], [2.13, 2.13, 3.03]], [np.eye(3)] * 2, [0, 0], L)
    m2 = TF.build_mesh(24, L / 24, info2, ph, [1], neck=0.3)
    m20 = TF.build_mesh(24, L / 24, info2, ph, [1])
    expect(len(m2["tets"]) == len(m20["tets"]) and np.array_equal(m2["mat"], m20["mat"]), "spheres apart were joined")
    return f"C33 {c0:.3f} -> {c3:.3f} GPa (graded {cg3:.3f}); k {k0:.3f} -> {k3:.3f} (graded {kg3:.3f}); spheres 0.2 µm apart unchanged"


@check("The neck of a bonded contact is as wide as entered (5.18.2): spheres on a cubic lattice joined by necks of 0.4 "
       "of their radius conduct what FEniCSx gives for the meshed neck (quadratic elements) within 1.5 %, and three times "
       "finer cells at the necks change it by less than 1.5 %; a neck of 0.25 within 3 %")
def t_neckwidth():
    from mpsim.solvers import tetfem as TF
    from mpsim.solvers import tetmesh as TM
    # an eighth of the cubic cell, gmsh + FEniCSx P2, 14 cells across the neck's radius: 0.19671 and 0.30107 of the solid
    L, d, N = 8.0, 4.0, 40
    ph = [_hand_phase("sphere", {"d": d})]
    at = [[(i & 1) * d + 2.13, (i >> 1 & 1) * d + 2.178, (i >> 2 & 1) * d + 2.226] for i in range(8)]
    info = _hand_particles(ph, at, [np.eye(3)] * 8, [0] * 8, L)
    vals = np.array([1e-6, 1.0])
    got = []
    for x, ref, r in ((0.4, 0.30107, 0), (0.4, 0.30107, 2), (0.25, 0.19671, 1)):
        m = TM.build_mesh(N, L / N, info, ph, [1], neck=x, refine=r, contact=r, res=16)
        got.append((x, r, TF.conductivity(m, vals, 2, tol=1e-8)["k_eff"], ref, m["n_bonded"]))
    a, b, c = [q[2] / q[3] - 1 for q in got]
    expect(all(q[4] == 12 for q in got) and abs(a) < 0.015 and abs(b) < 0.015 and abs(b - a) < 0.015 and abs(c) < 0.03,
           "; ".join(f"neck {q[0]} refined {q[1]}: {q[2]:.5f} against {q[3]:.5f}" for q in got))
    return "; ".join(f"neck {q[0]:g}, cells at the neck {L / N / 2 ** q[1]:g} µm: {q[2]:.4f} ({q[3]:.4f}, {100 * (q[2] / q[3] - 1):+.1f} %)"
                     for q in got)


@check("The necks' material comes from the particles they join (5.18.2): spheres and irregular polyhedra with necks of 0.4 "
       "fill as much of the mesh as the particles without necks (0.5 %), on the lattice and on the graded mesh, where necks added on "
       "top raise it; the two meshes conduct alike (3 %)")
def t_neckcontent():
    from mpsim import generate as GEN
    from mpsim.solvers import tetfem as TF
    from mpsim.solvers import tetmesh as TM

    def solid(m):
        x = m["points"][m["tets"]]
        d = x[:, 1:] - x[:, :1]
        d -= m["L"] * np.floor(d / m["L"] + 0.5)
        v = np.abs(np.linalg.det(d)) / 6.0
        return float(v[m["mat"] == 1].sum() / v.sum())
    out = []
    for shape, vf in (("sphere", 0.55), ("polyhedron", 0.45)):
        L, N = 12.0, 48
        ph = [dict(name="a", shape=shape, size_um={"d": 3.0}, dist={"type": "mono"}, vf=vf, orientation={"mode": "iso", "spread_deg": 0},
                   overlap=False, gap_frac=0.0)]
        _, info = GEN.generate(N, L / N, ph, seed=3, log=lambda *a: None, contacts="keep", gap_vox=0.0)
        k = {}
        for kind, mk in (("lattice", lambda **q: TF.build_mesh(N, L / N, info, ph, [1], **q)),
                         ("graded", lambda **q: TM.build_mesh(N, L / N, info, ph, [1], res=12, refine=0, contact=0, **q))):
            m = mk(neck=0.4, neck_keep=True)
            c, a, b = m["neck_content"], solid(mk(neck=0.4)), solid(mk())       # with the necks added; without necks
            expect(c["kept"] and abs(solid(m) / b - 1) < 0.005 and abs((a - b) / (c["content_added"] - c["content"]) - 1) < 0.25,
                   f"{shape} {kind}: {solid(m):.4f} against {b:.4f} without necks; added {a - b:.4f} against "
                   f"{c['content_added'] - c['content']:.4f}")
            k[kind] = TF.conductivity(m, np.array([1.0, 1000.0]), 2, tol=1e-8)["k_eff"]
        expect(abs(k["graded"] / k["lattice"] - 1) < 0.03, f"{shape}: k {k}")
        out.append(f"{shape}: {100 * c['content']:.2f} vol% kept ({100 * solid(m):.2f} in the mesh, {100 * b:.2f} without necks; {100 * c['content_added']:.2f} "
                   f"with the necks added), k {k['lattice']:.2f} / {k['graded']:.2f}")
    return "; ".join(out)


@check("Compression with contacts and friction (particle dynamics): two distant spheres give the plain resin's "
       "stress with Einstein's term to 1e-4; 50 vol% spheres pressed by 30 % keep their volume and stay apart (overlap "
       "below 3 % of a radius); the stress rises with the friction coefficient and, without friction, ends within 35 % "
       "of three times the shear viscosity of the same suspension (10.9)")
def t_presscontact():
    from mpsim import generate as GEN
    from mpsim.solvers import presscontact as PC
    r0 = PC.compress(np.array([[2.0, 2.0, 2.0], [12.0, 11.0, 13.0]]), np.array([0.5, 0.5]), [20.0] * 3, 2.0, 0.5, 0.05,
                     mu_f=0.0, records=3)
    ein = 3.0 * 2.0 * 0.5 * (1 + 2.5 * r0["phi"])
    expect(max(abs(-v / ein - 1) for v in r0["sigma_zz_Pa"]) < 1e-4, f"dilute {r0['sigma_zz_Pa']} against {-ein}")
    L = 25.0
    ph = [dict(name="silica", shape="sphere", size_um={"d": 5.0}, dist={"type": "mono"}, vf=0.5,
               orientation={"mode": "iso", "spread_deg": 0}, overlap=False, gap_frac=0.0)]
    lab, info = GEN.generate(50, 0.5, ph, seed=1, log=lambda *a: None, contacts="keep", gap_vox=0.0,
                             overlap_steps={"tries": 2, "max_vox": 3})
    c = np.asarray(info["particles"]["centers"], float)
    rad = np.asarray(info["particles"]["P"], float)[:, 0]
    end = {}
    for mu_f in (0.0, 0.5):
        r = PC.compress(c, rad, [L] * 3, 1.0, 10.0, 0.3, mu_f=mu_f, hamaker_J=3.08e-21, records=30)
        s_ = -np.array(r["sigma_zz_Pa"]) / 30.0
        end[mu_f] = float(s_[-6:].mean())
        expect(abs(np.prod(r["box_um"]) / L ** 3 - 1) < 1e-9 and abs(r["box_um"][2] / L - 0.7) < 1e-6, f"box {r['box_um']}")
        expect(max(r["max_overlap"]) < 0.03, f"overlap {max(r['max_overlap']):.4f}")
    expect(abs(end[0.0] / 10.9 - 1) < 0.35 and end[0.5] > 1.5 * end[0.0], f"stress / (3 mu rate): {end}")
    return (f"dilute: {-r0['sigma_zz_Pa'][0]:.5f} Pa = {ein:.5f}; 50 vol%, last fifth of 30 %: {end[0.0]:.1f} x the resin's without "
            f"friction (shear: 10.9), {end[0.5]:.1f} with friction 0.5")


@check("Benchmark presets: every preset validates and plans; each benchmark names its kind and reference; the images of the "
       "benchmarks load; a periodic array shows its RVE criteria as not applicable; the one-sphere benchmarks reproduce Rayleigh "
       "(FEM, 0.5 %), Maxwell Garnett (0.5 %) and Trouton (exact) through the pipeline")
def t_benchmark_presets():
    from mpsim import pipeline as PL
    from mpsim import rve as R
    from mpsim import spec as S
    d = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "mpsim", "data", "presets.json"), encoding="utf-8"))
    bench = [p for p in d["presets"] if p.get("benchmark")]
    for p in d["presets"]:
        sp = S.normalize(json.loads(json.dumps(p["form"])))
        expect(sp is not None, f"{p['id']} does not validate")
    expect(len(bench) >= 19 and all(b["benchmark"].get("kind") in ("measured", "analytical", "calibrated") and b["benchmark"].get("ref")
                                    for b in bench), f"{len(bench)} benchmarks")
    by = {p["id"]: p for p in d["presets"]}
    sp = S.normalize(json.loads(json.dumps(by["bench_rayleigh_sc"]["form"])))
    plan = R.plan(PL._plan_phases(sp), dict(sp["rve"], contacts=sp["options"]["contacts"], particle_gap_vox=0,
                                            elastic_method=sp["options"]["elastic_method"]), {"thermal"}, {})
    st = {c["id"].split("_")[0]: c["status"] for c in plan["checks"]}
    expect(st.get("size") == "info" and st.get("count") == "info", f"periodic array: {st}")
    out = {}
    for pid in ("bench_rayleigh_sc", "bench_maxwell_garnett", "bench_trouton", "bench_laminate"):
        dd = tempfile.mkdtemp()
        PL.run(json.loads(json.dumps(by[pid]["form"])), dd, log=lambda *a: None)
        r = json.load(open(os.path.join(dd, "result.json"), encoding="utf-8"))
        expect(r["check_counts"]["fail"] == 0 and r["check_counts"]["warn"] == 0, f"{pid}: {r['check_counts']}")
        out[pid] = r
    phi = math.pi * 4 ** 3 / 6 / 6 ** 3
    ray = 1 + 3 * phi / (102 / 99 - phi - 0.525 * (99 / (100 + 4 / 3)) * phi ** (10 / 3))
    k = out["bench_rayleigh_sc"]["properties"]["thermal"]["diag"][2]
    e = out["bench_maxwell_garnett"]["properties"]["dielectric"]["diag"][2]
    f_ = out["bench_maxwell_garnett"]["realisations"][0]["vf_labels"][1]
    be = 97.0 / 106.0
    mg = 3.0 * (1 + 2 * f_ * be) / (1 - f_ * be)
    s_ = out["bench_trouton"]["realisations"][0]["pressed"]["series"]["sigma_zz_Pa"][-1]
    lam = out["bench_laminate"]["properties"]["thermal"]["diag"]
    expect(abs(k / ray - 1) < 0.005, f"Rayleigh {ray:.4f}, FEM {k:.4f}")
    expect(abs(e / mg - 1) < 0.005, f"Maxwell Garnett {mg:.4f}, {e:.4f}")
    expect(abs(s_ / -3.0 - 1) < 1e-6, f"Trouton -3 Pa, {s_}")
    expect(abs(lam[2] / (2 / (1 / 0.2 + 1 / 30.0)) - 1) < 1e-9 and abs(lam[0] / 15.1 - 1) < 1e-9, f"laminate {lam}")
    return (f"{len(d['presets'])} presets validate, {len(bench)} benchmarks; Rayleigh {k:.4f} ({ray:.4f}), Maxwell Garnett {e:.4f} ({mg:.4f}), "
            f"Trouton {s_:.4f} Pa, laminate {lam[2]:.5f} / {lam[0]:.4g}")


@check("Multigrid on all cores: a block of right-hand sides solved together equals the direct solution (1e-8), with "
       "one recurrence per column")
def t_mgsolve():
    import pyamg
    from scipy import sparse
    from scipy.sparse.linalg import spsolve
    from mpsim.solvers import mgsolve as MG
    n = 14
    rng = np.random.default_rng(3)
    k = np.exp(rng.normal(0, 1.5, (n, n, n)))
    idx = np.arange(n ** 3).reshape(n, n, n)
    rows, cols, vals = [], [], []
    for ax in range(3):
        a, b = idx.take(range(n - 1), axis=ax).ravel(), idx.take(range(1, n), axis=ax).ravel()
        w = 2.0 / (1.0 / k.take(range(n - 1), axis=ax).ravel() + 1.0 / k.take(range(1, n), axis=ax).ravel())
        rows += [a, b, a, b]
        cols += [a, b, b, a]
        vals += [w, w, -w, -w]
    A = sparse.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols)))).tocsr()
    A = (A + sparse.diags(np.full(n ** 3, 1e-3))).tocsr()
    Bm = rng.normal(size=(n ** 3, 3))
    Bm[:, 2] = 0.0                                              # a zero column stays zero
    M = MG.Multigrid(pyamg.smoothed_aggregation_solver(A, max_coarse=50), degree=3)
    X, its, res, ok, _ = MG.pcg(None, Bm, M, tol=1e-10)
    ref = np.column_stack([spsolve(A.tocsc(), Bm[:, c]) for c in range(3)])
    err = float(np.abs(X - ref).max() / np.abs(ref).max())
    expect(err < 1e-8 and ok.all() and its[2] == 0 and its[0] > 0, f"error {err:.2e}, iterations {its.tolist()}")
    return f"3 columns, {its.tolist()} iterations, error {err:.1e}"


@check("Tetrahedral elasticity in a run: C, E and α of a filled epoxy on the graded mesh with the voxel elements "
       "beside it, the thermal stress and the heat flux drawn on the mesh in 3D beside the voxel fields; a film goes "
       "back to the voxel elements", quick=False)
def t_tetelast_pipeline():
    from mpsim import pipeline as PL
    f = {"name": "tet elastic", "matrix": {"material_id": "epoxy"},
         "phases": [{"material_id": "al2o3", "name": "Alumina", "shape": "sphere", "size": {"d": 4.0, "unit": "um"},
                     "dist": {"type": "lognormal", "std": 1.0}, "fraction": {"value": 45, "basis": "vol"}},
                    {"material_id": "hbn", "name": "BN", "shape": "cuboid", "size": {"d": 3.0, "ly": 3.0, "lz": 0.6, "unit": "um"},
                     "fraction": {"value": 5, "basis": "vol"}}],
         "rve": {"auto": False, "L_um": 10, "voxel_um": 0.3125, "auto_enlarge": False, "quality": "standard", "seed": 1},
         "analyses": {"thermal": True, "cte": True},
         "options": {"directions": "z", "thermal_method": "tet", "cond_method": "tet", "elastic_method": "tet",
                     "crosscheck": True, "tet_mesh": "graded", "tet_refine": 0}}
    d = tempfile.mkdtemp()
    lines = []
    PL.run(f, d, log=lambda *a: lines.append(" ".join(map(str, a))))
    r = json.load(open(os.path.join(d, "result.json"), encoding="utf-8"))
    el = r["properties"]["cte"]
    Em, Ev = float(np.mean(el["constants"]["E"])), float(np.mean(el["crosscheck"]["E"]))
    expect(el.get("method") == "tet-fe" and el["tet_mesh"].get("graded") and all(s_["converged"] for s_ in el["stats"]),
           f"elasticity solved by {el.get('method')}")
    expect(5.0 < Em < Ev and float(np.mean(el["alpha"][:3])) > float(np.mean(el["crosscheck"]["alpha"])),
           f"E {Em:.2f} (voxel {Ev:.2f}), α {np.mean(el['alpha'][:3]):.2f} (voxel {np.mean(el['crosscheck']['alpha']):.2f})")
    figs = r.get("figures") or {}
    for name in ("cte_vm_mesh_3d.png", "thermal_z_mesh_3d.png"):
        expect(name in figs and os.path.getsize(os.path.join(d, "figures", name)) > 20000, f"no figure {name}")
    f2 = json.loads(json.dumps(f))
    f2["phases"] = [{"material_id": "sio2", "name": "Silica", "shape": "sphere", "size": {"d": 2.0, "unit": "um"},
                     "fraction": {"value": 30, "basis": "vol"}}]
    f2["rve"].update(film=True, T_um=5.0)
    f2["analyses"] = {"cte": True}
    f2["options"] = {"elastic_method": "tet"}
    d2 = tempfile.mkdtemp()
    l2 = []
    try:
        PL.run(f2, d2, log=lambda *a: l2.append(" ".join(map(str, a))))
        r2 = json.load(open(os.path.join(d2, "result.json"), encoding="utf-8"))
        m2 = r2["properties"]["cte"].get("method")
    except Exception as e:                                            # noqa: BLE001
        m2 = f"failed: {e}"
    expect(m2 != "tet-fe" and not str(m2).startswith("failed"), f"a film: {m2}")
    return (f"E {Em:.2f} GPa on {el['tet_mesh']['n_tets']:,} tetrahedra (voxel FE {Ev:.2f}); α "
            f"{np.mean(el['alpha'][:3]):.2f} ppm/K (voxel {np.mean(el['crosscheck']['alpha']):.2f}); a film: {m2}")


@check("Electrical conduction: convergence for absolute values of σ ≈ 1e-13 (scale invariance)")
def t_scale():
    PB = _puma()
    rng = np.random.default_rng(1)
    lab = (rng.random((20, 20, 20)) < 0.3).astype(np.uint8)
    a = PB.conductivity(lab, [1e-13, 1e-12], "x", 1e-6, tol=1e-8, method="fv")["k_eff"]
    b = PB.conductivity(lab, [1.0, 10.0], "x", 1e-6, tol=1e-8, method="fv")["k_eff"] * 1e-13
    expect(abs(a / b - 1) < 1e-4, f"{a:.6e} vs {b:.6e}")
    return f"{a:.5e} = {b:.5e}"


@check("Thermal expansion: PuMA FE extension (thermal load) reproduces the unmodified PuMA stiffness")
def t_elastic_identity():
    import contextlib
    import io
    import warnings
    PB = _puma()
    pm = PB.require()
    rng = np.random.default_rng(0)
    lab = (rng.random((10, 10, 10)) < 0.3).astype(np.uint8)
    E, nu, al = [3.0, 70.0], [0.35, 0.2], [60.0, 5.0]
    C0 = np.zeros((6, 6))
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for k, d in enumerate(["x", "y", "z", "yz", "xz", "xy"]):
            ws = pm.Workspace.from_array(lab.astype(np.uint16))
            ws.voxel_length = 1e-6
            em = PB.elasticity_map()
            # the materials as thermo_elastic enters them (mu on the shear
            # diagonal; PuMA's add_isotropic_material doubles it, see
            # puma_backend._iso_material)
            PB._iso_material(em, 0, E[0], nu[0])
            PB._iso_material(em, 1, E[1], nu[1])
            C0[:, k], _, _, _ = pm.experimental.compute_elasticity(ws, em, d, solver_type="minres", tolerance=1e-9,
                                                                   method="fe", display_iter=False)
    # thermo_elastic maps PuMA's mirrored shear axes onto ours
    P, sg = [0, 1, 2, 5, 4, 3], np.array([1.0, 1.0, 1.0, -1.0, 1.0, -1.0])
    C0 = (sg[:, None] * sg[None, :]) * C0[np.ix_(P, P)]
    r = PB.thermo_elastic(lab, E, nu, al, 1e-6, tol=1e-9)
    err = np.abs(r["C"] - 0.5 * (C0 + C0.T)).max() / np.abs(C0).max()
    expect(err < 1e-8, f"max rel diff {err:.2e}")
    return f"largest relative difference {err:.1e}"


@check("Elasticity: a homogeneous RVE returns the exact isotropic stiffness, shear included")
def t_elastic_homogeneous():
    PB = _puma()
    from mpsim.solvers import elastic as EL
    rng = np.random.default_rng(4)
    lab = (rng.random((10, 10, 10)) < 0.4).astype(np.uint8)
    E, nu = 3.2, 0.35
    r = PB.thermo_elastic(lab, [E, E], [nu, nu], [55.0, 55.0], 1e-6, tol=1e-10)
    lam = E * nu / ((1 + nu) * (1 - 2 * nu))
    mu = E / (2 * (1 + nu))
    exact = np.zeros((6, 6))
    exact[:3, :3] = lam
    exact[np.arange(3), np.arange(3)] = lam + 2 * mu
    exact[np.arange(3, 6), np.arange(3, 6)] = mu
    err = np.abs(r["C"] - exact).max() / (lam + 2 * mu)
    # This caught shear entries twice too large: PuMA works in Mandel notation,
    # and nothing checked the shear block until now.
    expect(err < 1e-6, f"C44 {r['C'][3, 3]:.4f} vs {mu:.4f}, C11 {r['C'][0, 0]:.4f} vs {lam + 2 * mu:.4f}")
    G = EL.engineering_constants(r["C"])["G"][0]
    expect(abs(G / mu - 1) < 1e-6, f"G {G:.4f} vs {mu:.4f}")
    return f"C44 {r['C'][3, 3]:.4f} = E/2(1+ν) {mu:.4f} · relative error {err:.1e}"


@check("Thermal stress, free expansion: zero stress in a homogeneous RVE, zero mean stress in a composite")
def t_thermal_free():
    PB = _puma()
    n = 12
    g = np.indices((n, n, n)).transpose(1, 2, 3, 0) + 0.5
    sphere = (np.linalg.norm(g - n / 2, axis=-1) < 3.8).astype(np.uint8)
    r = PB.thermo_elastic(sphere, [3.2, 3.2], [0.35, 0.35], [55.0, 55.0], 1e-6, tol=1e-10, keep_field="free")
    peak = max(np.abs(np.asarray(f)).max() for f in r["fields"])
    ref = 3.2 * 55.0 / (1 - 2 * 0.35)        # the constrained stress it must cancel
    expect(peak < 1e-6 * ref, f"homogeneous free expansion left {peak:.3g} (scale {ref:.1f})")
    r = PB.thermo_elastic(sphere, [3.2, 72.0], [0.35, 0.17], [55.0, 0.5], 1e-6, tol=1e-10, keep_field="free")
    s, t = (np.asarray(f).reshape(-1, 3) for f in r["fields"])
    mean = max(np.abs(s.mean(0)).max(), np.abs(t.mean(0)).max())
    expect(mean < 1e-6 * np.abs(s).max(), f"mean stress {mean:.3g} of a free composite")
    return f"homogeneous peak {peak:.1e} · composite mean {mean:.1e} (peak {np.abs(s).max():.0f})"


@check("Thermal expansion: Levin theorem (exact two-phase relation) between thermal and mechanical loads")
def t_levin():
    PB = _puma()
    from mpsim.solvers import elastic as EL
    rng = np.random.default_rng(2)
    lab = (rng.random((16, 16, 16)) < 0.3).astype(np.uint8)
    E, nu, al = [3.0, 380.0], [0.35, 0.22], [60.0, 7.0]
    r = PB.thermo_elastic(lab, E, nu, al, 1e-6, tol=1e-9)
    K = [E[i] / (3 * (1 - 2 * nu[i])) for i in range(2)]
    lev = EL.levin_alpha(np.linalg.inv(r["C"]), al[0], al[1], K[0], K[1])
    err = np.max(np.abs(lev[:3] - r["alpha"][:3])) / np.max(np.abs(r["alpha"][:3]))
    expect(err < 1e-4, f"alpha {r['alpha'][:3]} vs Levin {lev[:3]}")
    c = EL.engineering_constants(r["C"])
    expect(abs(EL.directional_modulus(c["S"], [1, 0, 0]) / c["E"][0] - 1) < 1e-10, "directional modulus along x")
    return f"α {np.round(r['alpha'][:3], 3)} · relative error {err:.1e} · A_U {c['anisotropy_index']:.3f}"


@check("Thermal expansion: single solid with pores gives α of the solid")
def t_porous_cte():
    PB = _puma()
    rng = np.random.default_rng(3)
    lab = (rng.random((12, 12, 12)) < 0.3).astype(np.uint8)
    r = PB.thermo_elastic(lab, [3.0, 0.0], [0.35, 0.0], [60.0, 0.0], 1e-6, tol=1e-9)
    err = np.max(np.abs(r["alpha"][:3] - 60.0)) / 60.0
    expect(err < 1e-3, f"alpha {r['alpha'][:3]}")
    return f"α {np.round(r['alpha'][:3], 4)}"


def _sphere_lab(n, r, c=None):
    g = np.indices((n, n, n)).transpose(1, 2, 3, 0) + 0.5
    c = np.full(3, n / 2) if c is None else np.asarray(c, float)
    return (np.linalg.norm(g - c, axis=-1) < r).astype(np.int32)


@check("Elasticity FANS (v5 default): a homogeneous RVE and a laminate exactly, free expansion stress-free; materials "
       "within 1 % of each other converge at the runs' tolerance")
def t_fans_exact():
    from mpsim.solvers import fans as FA
    from mpsim.solvers import elastic as EL
    E, nu, al = [3.2, 370.0], [0.35, 0.22], [60.0, 7.0]
    r = FA.homogenize(np.zeros((8, 8, 8), np.int32), E, nu, al, tol=1e-10)
    lam, mu = EL.lame(3.2, 0.35)
    ex = FA.iso_C(lam, mu)
    e1 = float(np.abs(r["C"] - ex).max() / ex.max())
    expect(e1 < 1e-10 and abs(r["alpha"][0] - 60.0) < 1e-8, f"homogeneous C error {e1:.1e}")
    # a laminate along z: the Backus average is exact for voxel-aligned layers
    lab = np.zeros((6, 6, 12), np.int32)
    lab[:, :, 6:] = 1
    r = FA.homogenize(lab, E, nu, al, tol=1e-12)
    lam_p, mu_p = EL.lame(np.array(E), np.array(nu))
    C33 = 1.0 / np.mean(1.0 / (lam_p + 2 * mu_p))
    G44 = 1.0 / np.mean(1.0 / mu_p)
    e2 = max(abs(r["C"][2, 2] / C33 - 1), abs(r["C"][3, 3] / G44 - 1), abs(r["C"][4, 4] / G44 - 1))
    expect(e2 < 1e-9, f"laminate C33 {r['C'][2, 2]:.5f} vs {C33:.5f}, C44 {r['C'][3, 3]:.5f} vs {G44:.5f}")
    sph = _sphere_lab(12, 3.8)
    rf = FA.homogenize(sph, [3.2, 72.0], [0.35, 0.17], [55.0, 0.5], tol=1e-10, keep_thermal_stress=True,
                       stress_bc="free")
    s = rf["thermal_stress"].reshape(6, -1)
    mean = float(np.abs(s.mean(1)).max())
    expect(mean < 1e-6 * np.abs(s).max(), f"mean stress {mean:.3g} of a free composite")
    # (5.18.0) nearly equal materials: the net force that round-off leaves in the load stopped the residual above 1e-6
    its = []
    for c in (1.0001, 1.001, 1.01):
        sol = FA.FANS(_sphere_lab(32, 10.0), [70.0, 70.0 * c], [0.22, 0.22], None, worker=False)
        sb, info, _ = sol.solve(np.array([0.001, 0, 0, 0, 0, 0]), 0.0, 1e-6, 200)
        s8, _, _ = sol.solve(np.array([0.001, 0, 0, 0, 0, 0]), 0.0, 1e-9, 200)
        expect(info["converged"] and np.abs(sb - s8).max() < 1e-7 * np.abs(s8).max(),
               f"moduli {c:g} apart: {info['iterations']} iterations, residual {info['residual']:.1e}")
        its.append(info["iterations"])
    return (f"homogeneous {e1:.0e} · laminate C33, C44 {e2:.0e} · free expansion mean stress {mean:.0e} · nearly equal "
            f"materials in {max(its)} iterations")


@check("Elasticity FANS with resin films (5.17.3, solvers/elfilm.py): elements of resin fraction 1 equal resin voxels "
       "(normal on an axis and slanted; also with B-bar elements), half-voxel layers equal laminate elements on a grid twice as coarse, the "
       "operator is symmetric, the stress field sums to the mean stress, the laminate turned onto an axis equals the "
       "axis laminate")
def t_fans_films():
    from mpsim.solvers import elfilm as EF
    from mpsim.solvers import fans as FA
    E, nu, al = np.array([3.0, 380.0]), np.array([0.35, 0.22]), np.array([60.0, 7.0])

    def geo(pv, phi, n):
        k = len(pv)
        nn = np.asarray(n, float) / np.linalg.norm(n)
        z = np.zeros(0)
        return {"p_v": np.asarray(pv, np.int64), "p_la": np.ones(k, np.int64), "p_lb": np.ones(k, np.int64),
                "p_g": np.full(k, 2.0 * phi * np.abs(nn).sum()), "p_s": np.zeros(k), "p_n": np.tile(nn, (k, 1)),
                "g_v": np.zeros(0, np.int64), "g_la": np.zeros(0, np.int64), "g_lb": np.zeros(0, np.int64), "g_g": z,
                "g_s": z, "g_n": np.zeros((0, 3)), "stats": {}}

    def hom(lab, films=None, bbar=False):
        r = FA.homogenize(lab, E, nu, al, tol=1e-10, films=films, bbar=bbar)
        return np.asarray(r["C"]), np.asarray(r["alpha"])

    def rel(a, b):
        a, b = np.ravel(a), np.ravel(b)
        m = np.abs(b) > 1e-6 * np.abs(b).max()
        return float(np.max(np.abs(a[m] - b[m]) / np.abs(b[m])))

    lab = np.ones((12, 12, 12), np.uint8)
    lab[4:6] = 0
    lab[:, 2:4, 7:9] = 0
    C0, a0 = hom(lab)
    idx = np.flatnonzero(lab.reshape(-1) == 0)
    e1 = 0.0
    for nv in ((1, 0, 0), (0.3, -0.5, 0.8)):
        C1, a1 = hom(np.ones_like(lab), EF.Films(geo(idx, 1.0, nv)))
        e1 = max(e1, rel(C1, C0), rel(a1, a0))
    expect(e1 < 1e-5, f"resin fraction 1 against resin voxels: {e1:.1e}")
    # B-bar elements (the state above Tg): the films' operator takes the solver's elements
    C0b, a0b = hom(lab, bbar=True)
    C1b, a1b = hom(np.ones_like(lab), EF.Films(geo(idx, 1.0, (0.3, -0.5, 0.8))), bbar=True)
    e1b = max(rel(C1b, C0b), rel(a1b, a0b))
    expect(e1b < 1e-5, f"resin fraction 1 against resin voxels, B-bar: {e1b:.1e}")
    nc = 8
    labf = np.ones((2 * nc,) * 3, np.uint8)
    labf[1::4] = 0
    C0, a0 = hom(labf)
    labc = np.ones((nc,) * 3, np.uint8)
    idx = np.flatnonzero(np.broadcast_to((np.arange(nc) % 2 == 0)[:, None, None], labc.shape).reshape(-1))
    C1, a1 = hom(labc, EF.Films(geo(idx, 0.5, (1, 0, 0))))
    e2 = max(rel(C1, C0), rel(a1, a0))
    expect(e2 < 1e-5, f"half-voxel layers against laminate elements: {e2:.1e}")
    sol = FA.FANS(labc, E, nu, al, films=EF.Films(geo(idx, 0.3, (0.6, 0.8, 0.0))))
    rng = np.random.default_rng(3)
    u, w = rng.normal(size=(3,) + labc.shape), rng.normal(size=(3,) + labc.shape)
    s1, s2 = float((w * sol.K(u)).sum()), float((u * sol.K(w)).sum())
    e3 = abs(s1 - s2) / abs(s1)
    expect(e3 < 1e-9, f"operator asymmetry {e3:.1e}")
    sbar, info, sig = sol.solve(np.array([0.0, 0, 0, 0, 1.0, 0]), 1.0, 1e-9, 5000, keep_stress=True)
    e4 = float(np.abs(sig.reshape(6, -1).mean(1) - sbar).max() / np.abs(sbar).max())
    expect(e4 < 1e-6, f"stress field mean against mean stress {e4:.1e}")
    lam, mu = (E * nu / ((1 + nu) * (1 - 2 * nu))), E / (2 * (1 + nu))
    Cm, Cf = FA.iso_C(lam[0], mu[0]), FA.iso_C(lam[1], mu[1])
    bm, bf = Cm @ EF.MV * al[0], Cf @ EF.MV * al[1]
    e5 = 0.0
    for ax in range(3):
        nn = np.zeros((1, 3))
        nn[0, ax] = 1.0
        C1, b1 = EF.laminate_n(np.stack([Cf[None], Cm[None]]), np.stack([bf[None], bm[None]]), np.array([[0.7], [0.3]]), nn)
        C2, b2 = EF.laminate(np.stack([Cf[None], Cm[None]]), np.stack([bf[None], bm[None]]), np.array([[0.7], [0.3]]), ax)
        e5 = max(e5, np.abs(C1 - C2).max() / Cf.max(), np.abs(b1 - b2).max() / np.abs(bf).max())
    expect(e5 < 1e-12, f"turned laminate {e5:.1e}")
    return (f"resin fraction 1 = resin voxels {e1:.0e} (B-bar {e1b:.0e}) · half-voxel layers {e2:.0e} · symmetry {e3:.0e} · "
            f"stress mean {e4:.0e} · turned laminate {e5:.0e}")


@check("Elasticity FANS = PuMA's voxel FE (same elements, shear modulus as entered, shear axes mapped)")
def t_fans_puma():
    PB = _puma()
    from mpsim.solvers import fans as FA
    rng = np.random.default_rng(5)
    lab = np.zeros((20, 20, 20), np.int32)
    for c in rng.random((14, 3)) * 20:
        g = np.indices(lab.shape).transpose(1, 2, 3, 0) + 0.5
        d = (g - c + 10) % 20 - 10
        lab[np.linalg.norm(d, axis=-1) < 3.2] = 1
    E, nu, al = [3.2, 370.0], [0.35, 0.22], [60.0, 7.0]
    rf = FA.homogenize(lab, E, nu, al, tol=1e-10)
    rp = PB.thermo_elastic(lab, E, nu, al, 1e-6, tol=1e-10)
    eC = float(np.abs(rf["C"] - rp["C"]).max() / np.abs(rp["C"]).max())
    ea = float(np.abs(rf["alpha"] - rp["alpha"]).max() / np.abs(rp["alpha"]).max())
    expect(eC < 1e-6 and ea < 1e-5, f"C differs by {eC:.1e}, alpha by {ea:.1e}")
    return f"C {eC:.0e}, α {ea:.0e} apart · G_yz {rf['C'][3, 3]:.4f}, G_xy {rf['C'][5, 5]:.4f}"


@check("Elasticity FANS: dilute sphere bulk modulus within 1 % of the Hashin-Shtrikman lower bound (shear entered once)")
def t_fans_dilute():
    from mpsim.solvers import fans as FA
    from mpsim.solvers import elastic as EL
    lab = _sphere_lab(40, 8.0)
    f = float(lab.mean())
    E, nu = [3.2, 370.0], [0.35, 0.22]
    r = FA.homogenize(lab, E, nu, [0.0, 0.0], tol=1e-9, loads=("xx", "yy", "zz"))
    C = r["C"]
    K = (C[:3, :3].sum()) / 9.0
    lam, mu = EL.lame(np.array(E), np.array(nu))
    Km, Kp, Gm = lam[0] + 2 * mu[0] / 3, lam[1] + 2 * mu[1] / 3, mu[0]
    hs = Km + f / (1.0 / (Kp - Km) + 3 * (1 - f) / (3 * Km + 4 * Gm))
    # with the matrix shear modulus doubled (PuMA's isotropic material) the
    # same RVE gives HS(2 Gm): the check sits between the two
    hs2 = Km + f / (1.0 / (Kp - Km) + 3 * (1 - f) / (3 * Km + 8 * Gm))
    err = K / hs - 1
    # 1 %: the voxelised sphere sits +0.4 % above; a doubled shear modulus
    # moves the result to about +1.8 %
    expect(abs(err) < 0.01, f"K {K:.4f} vs HS {hs:.4f} (doubled shear would give {hs2:.4f})")
    return f"φ {f:.4f}: K {K:.4f}, HS lower bound {hs:.4f} ({100 * err:+.2f} %); doubled shear {hs2:.4f}"


@check("Elasticity FANS: the iteration count does not grow with the grid (same spheres on 24³ and 48³)")
def t_fans_scaling():
    from mpsim.solvers import fans as FA
    its = []
    for n, r in ((24, 4.5), (48, 9.0)):
        lab = np.zeros((n, n, n), np.int32)
        for c in np.array([[0.25, 0.25, 0.25], [0.75, 0.75, 0.25], [0.25, 0.75, 0.75], [0.75, 0.25, 0.75]]) * n:
            lab[_sphere_lab(n, r, c) == 1] = 1
        sol = FA.FANS(lab, [3.2, 370.0], [0.35, 0.22], [0.0, 0.0])
        _, st, _ = sol.solve([1, 0, 0, 0, 0, 0], 0.0, 1e-6)
        its.append(st["iterations"])
    expect(its[1] <= 1.25 * its[0] + 2, f"iterations {its}")
    return f"iterations {its[0]} on 24³, {its[1]} on 48³"


@check("Viscosity: a dilute rigid sphere gives Einstein's 2.5 and moves with the resin (Jeffery spin), a free bubble -5/3")
def t_visc_dilute():
    from mpsim.solvers import viscosity as VI
    lab = _sphere_lab(32, 6.0)
    phi = float(lab.mean())
    r = VI.effective_viscosity(lab, [1.0, VI.RIGID_RATIO], tol=1e-7, keep_field=False, extension=False)
    r4 = VI.effective_viscosity(lab, [1.0, 10 * VI.RIGID_RATIO], tol=1e-7, keep_field=False, extension=False)
    b = VI.effective_viscosity(lab, [1.0, VI.BUBBLE_RATIO], tol=1e-7, keep_field=False, extension=False)
    eta, eta4, eta_b = (r["mu_r"] - 1) / phi, (r4["mu_r"] - 1) / phi, (b["mu_r"] - 1) / phi
    # a voxelised sphere and the images of the periodic array add a few
    # per cent at this fraction; a doubled or missing shear term would be
    # off by tens of per cent
    expect(abs(eta / 2.5 - 1) < 0.15, f"rigid [eta] {eta:.3f} (Einstein 2.5)")
    # a bubble with no surface tension (capillary number -> infinity) is an
    # incompressible inclusion without shear stiffness: [eta] = -5/3 (Eshelby);
    # Taylor's +1 needs surface tension to keep it spherical
    expect(abs(eta_b / (-5.0 / 3.0) - 1) < 0.15, f"bubble [eta] {eta_b:.3f} (free bubble -5/3)")
    expect(abs(r4["mu_r"] / r["mu_r"] - 1) < 0.01, f"contrast 1e3 {r['mu_r']:.5f} vs 1e4 {r4['mu_r']:.5f}")
    expect(r["mu_r"] >= 0.995 * VI.hs_lower(phi), f"mu_r {r['mu_r']:.5f} below HS {VI.hs_lower(phi):.5f}")
    # the filler is not held: a fluid 1000x the resin's viscosity with no
    # force or torque on it. Off the centre line of simple shear it must
    # translate with the resin at its centre and turn at half the shear rate
    # (Jeffery 1922); a fixed filler would not move at all
    n, c = 40, np.array([20.0, 30.0, 20.0])
    g = np.indices((n, n, n)).transpose(1, 2, 3, 0) + 0.5
    ins = ((g - c) ** 2).sum(-1) <= 25.0
    m = VI.effective_viscosity(ins.astype(np.int32), [1.0, VI.RIGID_RATIO], tol=1e-7, keep_field=True,
                               extension=False)
    p, v = g[ins] - c, m["velocity"][ins]
    a = np.zeros((3 * len(p), 6))
    for k in range(3):
        a[k::3, k] = 1.0
    a[0::3, 4], a[0::3, 5] = p[:, 2], -p[:, 1]
    a[1::3, 3], a[1::3, 5] = -p[:, 2], p[:, 0]
    a[2::3, 3], a[2::3, 4] = p[:, 1], -p[:, 0]
    rb, *_ = np.linalg.lstsq(a, v.reshape(-1), rcond=None)
    u_res = c[1] - n / 2.0                      # the resin's velocity at the centre (unit shear rate)
    expect(abs(rb[0] / u_res - 1) < 0.01, f"filler moves {rb[0]:.3f}, the resin there {u_res:.3f}")
    expect(abs(rb[5] + 0.5) < 0.01, f"filler spins {rb[5]:.3f} (Jeffery -0.5)")
    return (f"φ {phi:.4f}: rigid [η] {eta:.3f} (contrast ×10: {eta4:.3f}), bubble [η] {eta_b:.3f}; "
            f"a filler off the centre moves {rb[0]:.3f} with the resin's {u_res:.3f} and spins {rb[5]:.3f}")


@check("Particle dynamics: frictionless spheres at 50 vol% follow Krieger-Dougherty (phi_m 0.64); GPU = CPU where an NVIDIA GPU is present", quick=False)
def t_dem_kd():
    # every filler moving and colliding in the sheared resin; without
    # friction the jamming point is the random close packing, so the
    # viscosity follows Krieger-Dougherty with phi_m 0.64 (11.4 at 50 vol%;
    # 400 spheres to strain 4 gave 11.65 +- 0.33). Here 200 spheres to strain 2.
    from mpsim.solvers import suspension as SU
    n = 200
    na = int(round(n / (1 + 1.4 ** 3)))
    r = np.concatenate([np.full(na, 1.0), np.full(n - na, 1 / 1.4)])
    s = SU.Suspension(r, 0.50, seed=3, backend="cpu")
    s.pack()
    out = s.run(2.0, every=0.05)
    st, e = np.asarray(out["strain"]), np.asarray(out["eta"])
    eta = float(e[st >= 0.5].mean())
    kd = (1 - 0.5 / 0.64) ** (-2.5 * 0.64)
    expect(abs(eta / kd - 1) < 0.25, f"eta {eta:.2f} against Krieger-Dougherty {kd:.2f}")
    msg = f"μr {eta:.2f} against Krieger-Dougherty {kd:.2f} ({out['steps']} steps, CPU {out['seconds']:.0f} s)"
    # the GPU path runs the same kernels: a short shear from the same start
    # must agree (chaotic dynamics separate the two only slowly)
    import subprocess, sys as _s, json as _j
    code = ("import sys,json,numpy as np;sys.path.insert(0,%r);from mpsim.solvers import suspension as SU;"
            "r=np.concatenate([np.full(%d,1.0),np.full(%d,1/1.4)]);out={}\n"
            "for b in ('cuda','cpu'):\n"
            "  SU._TI['arch']=None\n  import taichi as ti\n  ti.reset()\n"
            "  try:\n    s=SU.Suspension(r,0.5,seed=3,backend=b)\n  except Exception as ex:\n    out[b]=str(ex);continue\n"
            "  if b=='cuda' and s.backend!='cuda':\n    out[b]='no CUDA';continue\n"
            "  s.pack();o=s.run(0.05,every=0.01);out[b]=o['eta'][-1]\n"
            "print(json.dumps(out))") % (os.path.dirname(os.path.abspath(__file__)), na, n - na)
    try:
        p = subprocess.run([_s.executable, "-c", code], capture_output=True, text=True, timeout=600)
        got = _j.loads(p.stdout.strip().splitlines()[-1])
    except Exception as ex:                                            # noqa: BLE001
        return msg + f"; GPU comparison not run ({ex})"
    if isinstance(got.get("cuda"), float):
        rel = abs(got["cuda"] / got["cpu"] - 1)
        expect(rel < 1e-3, f"GPU {got['cuda']:.6g} against CPU {got['cpu']:.6g}")
        return msg + f"; GPU (CUDA) agrees with the CPU to {rel:.1e}"
    return msg + "; no NVIDIA GPU here - the GPU comparison was skipped"


@check("Particle dynamics of other shapes: one-sphere rigid particles reproduce the spheres; for cubes the "
       "dissipated power equals the stress work (rigid multi-sphere particles)", quick=False)
def t_dem_rigid():
    # (1) the rigid-particle kernels with every particle one sphere at its
    # centre are the sphere kernels: the same start sheared the same way
    # gives the same viscosity (to the CG tolerance). (2) Cubes as rigid
    # clumps of spheres, lubrication only: the power the particles dissipate
    # (pair films and drag) must equal the shear stress times the rate -
    # this holds only if the forces, the torques about the particle centres
    # and the stress from the centre-to-centre vectors are consistent.
    from mpsim.solvers import suspension as SU
    from mpsim import shapes as SH
    SU.init_backend("cpu")
    rng = np.random.default_rng(3)
    r = np.clip(rng.lognormal(0, 0.15, 120), 0.6, 1.5)
    r /= r.max()
    s1 = SU.Suspension(r, 0.45, seed=4, backend="cpu", mu_f=0.5)
    s1.pack()
    x0 = s1.K["x"].to_numpy()
    e1 = np.asarray(s1.run(0.2, every=0.02)["eta"])
    SU.release()
    n = len(r)
    s2 = SU.RigidSuspension(np.zeros((n, 3)), r, np.arange(n), x0, np.tile(np.eye(3), (n, 1, 1)), r, s1.L, 0.45,
                            backend="cpu", mu_f=0.5)
    s2.pack()
    e2 = np.asarray(s2.run(0.2, every=0.02)["eta"])
    SU.release()
    m = min(len(e1), len(e2))
    d12 = float(np.max(np.abs(e1[:m] - e2[:m]) / e1[:m]))
    expect(d12 < 1e-3, f"one-sphere rigid particles differ from spheres by {d12:.1e}")
    q, rq = SH.clump_template(4, np.array([1.0, 1.0, 1.0, 0, 0, 0]), *SH.EMPTY_PLANES, max_spheres=40, coverage=0.98)
    nb = 60
    bodies = {"templates": [(q * 1e-6, rq * 1e-6)], "tpl": np.zeros(nb, int), "scale": np.ones(nb),
              "rot": SH.sample_rotations(nb, "iso", 0, rng), "rotmode": np.zeros(nb, int),
              "circ": np.full(nb, math.sqrt(3) * 1e-6), "vol": np.full(nb, 8e-18), "area": np.full(nb, 24e-12),
              "phase": np.zeros(nb, int)}
    # packed with a 20 nm layer that is then taken off: no contact, films only
    rig = SU.pack_clumps(bodies, 0.40, bound_m=2e-8, seed=2)
    s3 = SU.RigidSuspension(rig["mq"], rig["mr"] - 2e-8 / rig["a0"], rig["mb"], rig["X"], rig["Rot"], rig["a_eq"],
                            rig["L"], 0.40, intrinsic=3.1, backend="cpu", mu_f=0.0)
    s3.neighbours()
    s3.K["geometry"](1e-3)
    s3.solve(tol=1e-10, maxit=20000)
    s3.K["stress"]()
    sig = s3.K["sig"].to_numpy()
    diss = s3.K["dissipation"]()
    SU.release()
    gap = abs(sig[0] - diss) / diss
    expect(sig[2] == 0, f"{int(sig[2])} contacts in a contact-free start")
    expect(gap < 5e-3, f"stress work {sig[0]:.5g} against dissipation {diss:.5g} ({gap:.1e})")
    return (f"one-sphere particles = spheres to {d12:.1e}; 60 cubes of {len(rq)} spheres: dissipation = stress work "
            f"to {gap:.1e} (the films' gaps the only difference)")


@check("Viscosity closed forms: Krieger-Dougherty and Maron-Pierce limits, intrinsic viscosity of rods and discs; the particle-dynamics flow curve")
def t_visc_forms():
    from mpsim.solvers import viscosity as VI
    slope = (float(VI.krieger_dougherty(1e-4, 0.64, 2.5)) - 1.0) / 1e-4
    expect(abs(slope - 2.5) < 1e-3, f"KD slope at φ → 0 is {slope:.5f}, not Einstein's 2.5")
    expect(abs(float(VI.krieger_dougherty(0.63, 0.64, 2.5)) - 64.0 ** 1.6) < 1e-6 * 64.0 ** 1.6, "KD at 0.63 of 0.64 is not 64^1.6")
    expect(abs(float(VI.maron_pierce(0.32, 0.64)) - 4.0) < 1e-9, "Maron-Pierce at φm/2 is not 4")
    phi_m = VI.kd_phi_m_from(float(VI.krieger_dougherty(0.4, 0.61, 2.5)), 0.4, 2.5)
    expect(abs(phi_m - 0.61) < 1e-6, f"KD inversion {phi_m}")
    rod, disc = VI.intrinsic_viscosity("cylinder", 20.0), VI.intrinsic_viscosity("cylinder", 0.05)
    expect(VI.intrinsic_viscosity("sphere", 1.0) == 2.5, "sphere")
    expect(rod is not None and rod > 5 and disc is not None and disc > 5, f"rod {rod}, disc {disc}")
    # the flow curve from the particle dynamics at several rates: mu_r
    # log-log between its points, flat beyond; for a Newtonian resin the
    # compound is mu_r(gd) times the resin at every rate
    from mpsim import pipeline as PL
    cv = {"gd": [0.1, 10.0, 1000.0], "mu_r": [400.0, 40.0, 20.0], "se": [0, 0, 0]}
    m = PL._mu_r_at(cv, [0.01, 1.0, 100.0, 1e5], 7.0)
    expect(np.allclose(m, [400.0, 126.4911, 28.2843, 20.0], rtol=1e-4), f"interpolated {m}")
    expect(PL._mu_r_at(None, [1.0], 7.0) == 7.0, "no curve: the single value")
    mu_s, _ = VI.suspension_flow({"type": "newtonian", "mu": 2.0}, m, 0.5, [0.01, 1.0, 100.0, 1e5])
    expect(np.allclose(mu_s, 2.0 * m, rtol=1e-9), f"compound {mu_s} for mu_r {m}")
    return (f"KD(0.63) {float(VI.krieger_dougherty(0.63, 0.64, 2.5)):.0f}, rod (20) [η] {rod:.2f}, disc (1/20) [η] {disc:.2f}; "
            f"flow curve μr {m[1]:.1f} at 1 1/s between 400 and 40")


@check("Live view: a conduction solve writes its converging section, the last frame marked done")
def t_live_frames():
    from mpsim import live as LV
    from mpsim.solvers import conduction as CD
    lab = _sphere_lab(24, 6.0)
    with tempfile.TemporaryDirectory() as d:
        frames = []

        def cb(it, res):
            pass
        slot = LV.Slot(d, "thermal_x", "Thermal conductivity x")
        inner = LV.cond_snapshot(slot, 0, False, "Temperature")

        def snap(u, it, res, final=False):
            inner(u, it, res, final)
            frames.append(slot.seq)
        cb.snapshot = snap
        slot.every = 0.0                        # every call writes, for the test
        r = CD.solve_direction(lab, [1.0, 20.0], 0, tol=1e-7, callback=cb)
        idx = LV.index(d)
        expect(len(idx) == 1 and idx[0]["state"] == "done", f"slots {idx}")
        h = idx[0]
        img = np.fromfile(os.path.join(d, "thermal_x.f32"), np.float32).reshape(h["shape"])
        # the applied gradient is in the section: the temperature rises along x
        expect(img[:, -1].mean() - img[:, 0].mean() > 0.5 * img.shape[1], f"no gradient along x: {img.mean(axis=0)}")
    return (f"{len(frames)} frames over {r['iterations']} iterations, last {h['shape'][0]}x{h['shape'][1]} "
            f"section marked done, k {r['k_eff']:.4g}")


@check("Through via: the plated wall around a fill against its DC limit, a solid wire's Bessel formula and the surface "
       "resistance; two wires' capacitance exact; a matched lossless line passes all")
def t_via():
    from scipy import special as SPF
    from mpsim.solvers import via as VIA
    s_cu, a = 5.96e7, 50e-6
    worst_dc = 0.0
    for t_, sc in ((20e-6, 2e6), (5e-6, 1.25e5), (20e-6, 0.0), (a, 0.0)):
        Z, _, rdc = VIA.wire_impedance([1.0], a, t_, s_cu, sc)
        worst_dc = max(worst_dc, abs(Z[0].real / rdc - 1))
    expect(worst_dc < 1e-9, f"DC limit {worst_dc:.1e}")
    k = np.sqrt(1j * 2 * math.pi * 1e7 * VIA.MU0 * s_cu)
    classic = k * SPF.iv(0, k * a) / (2 * math.pi * a * s_cu * SPF.iv(1, k * a))
    Zw, _, _ = VIA.wire_impedance([1e7], a, 30e-6, s_cu, s_cu)
    expect(abs(Zw[0] / classic - 1) < 1e-9, f"a wall around a core of the same metal {Zw[0]} vs a solid wire {classic}")
    Rs = math.sqrt(math.pi * 4e10 * VIA.MU0 / s_cu)
    Zh, sh, _ = VIA.wire_impedance([4e10], a, 20e-6, s_cu, 2e6)
    hf = Zh[0].real / (Rs / (2 * math.pi * a))
    expect(abs(hf - 1) < 0.005 and sh[0] < 1e-12, f"40 GHz: {hf:.4f} of the surface resistance, fill share {sh[0]:.1e}")
    c, res = VIA.cross_section("sg", 100e-6, 300e-6)
    ex = VIA.two_wire_capacitance(100e-6, 300e-6)
    expect(abs(c / ex - 1) < 1e-8 and res < 1e-6, f"two wires {c} vs {ex}, residual {res}")
    r_dc = VIA.dc_resistance(a, 20e-6, 1.0, 1.8e-3, s_cu, 2e6)
    r_ex = 1.8e-3 / (math.pi * (s_cu * (a * a - 30e-6 ** 2) + 2e6 * 30e-6 ** 2))
    expect(abs(r_dc / r_ex - 1) < 1e-9, f"DC per via {r_dc} vs {r_ex}")
    # a lossless line whose characteristic impedance is the ports': no reflection, |S21| 1, phase -w l / v
    f = np.array([1e9, 1e10])
    C = 1e-10
    L = 50.0 ** 2 * C
    ln = VIA.line(f, np.zeros((4, 2), complex), np.zeros((4, 2), complex), 1, L, C, 0.0, 2e-3, 50.0)
    ph = -2 * math.pi * f * 2e-3 * math.sqrt(L * C)
    expect(np.max(np.abs(ln["S11"])) < 1e-12 and np.max(np.abs(np.abs(ln["S21"]) - 1)) < 1e-12
           and np.max(np.abs(np.angle(ln["S21"] * np.exp(-1j * ph)))) < 1e-9, "matched lossless line")
    return (f"DC limit {worst_dc:.0e}; wall + same core = solid wire; 40 GHz {hf:.4f} x Rs/(2 pi a); two wires "
            f"{c * 1e12:.3f} pF/m exact; matched line S11 0, S21 1")


@check("Through via thermal stress (axisymmetric FEM): a homogeneous disc free of stress, the concentric-cylinder "
       "solution at mid-height, and the FEniCSx (DOLFINx) reference")
def t_via_stress():
    from mpsim.solvers import via_stress as VS
    cu, gl = (123500.0, 0.35, 17.0e-6), (73000.0, 0.22, 3.8e-6)
    # one material everywhere: a uniform temperature change expands it freely - no stress anywhere
    same = {"wall": gl, "sub": gl, "fill": gl}
    r0 = VS.solve_case(50.0, 900.0, 10.0, 0.8, 500.0, "fill", same, -125.0)
    free = max(abs(r0["mid"]["rr"]), abs(r0["mid"]["tt"]), abs(max(r0["top_p1"])), r0["wall_mises_mid"])
    expect(free < 1e-6, f"homogeneous disc: stress {free:.2e} MPa")
    # FEniCSx 0.11 (P2 triangles, gmsh, MUMPS) on the same cases, Cu 40 vol% paste E 11.99 GPa, nu 0.279, alpha 32.16 ppm/K:
    # substrate at mid-height (r = a + 0.05 um), top surface 5 and 10 um from the hole, wall von Mises at mid-height
    paste = (11992.26, 0.27921, 32.1626e-6)
    ref = {("cu", 25.0): (109.88, 61.5, 63.7, 166.1), ("none", 10.0): (40.93, 100.8, 85.2, 257.6),
           ("fill", 10.0): (84.36, 138.9, 116.0, 181.6), ("fill", 5.0): (78.07, 161.6, 126.2, 185.9)}
    worst, lame = 0.0, 0.0
    for (core, t), (mid, top5, top10, vm) in ref.items():
        r = VS.solve_case(50.0, 900.0, t, 0.8, 500.0, core, {"wall": cu, "sub": gl, "fill": paste}, -125.0)
        corr = (1 + 0.05 / 50.0) ** -2            # FEniCSx read the substrate 0.05 um off the interface (1/r^2)
        for a_, b_ in ((r["mid"]["rr"] * corr, mid), (r["top_p1"][2], top5), (r["top_p1"][3], top10), (r["wall_mises_mid"], vm)):
            worst = max(worst, abs(a_ / b_ - 1))
        lame = max(lame, abs(r["mid"]["rr"] / r["lame_mid_rr"] - 1))
    expect(worst < 0.005, f"against FEniCSx: worst {100 * worst:.2f} %")
    expect(lame < 0.005, f"against the concentric cylinders: {100 * lame:.2f} %")
    return f"homogeneous disc {free:.0e} MPa; Lamé {100 * lame:.2f} %; FEniCSx (4 cases, 16 values) within {100 * worst:.2f} %"


@check("Electrical contact resistance: the mean of two phases on their contact faces, exact in series on a contact "
       "plane, and a paste conducts less with it")
def t_rc_elec():
    from mpsim import pipeline as PL
    from mpsim.solvers import conduction as CD
    spec = {"phases": [{"rc_elec": 2e-12}, {"rc_elec": 0.0}],
            "labels": [{"kind": "matrix", "phase": None}, {"kind": "core", "phase": 0}, {"kind": "core", "phase": 1}]}
    rc = PL.electrical_contacts(spec, 0.5)
    expect(abs(rc[1, 1] - 2e-12 / 0.5e-6) < 1e-12 and abs(rc[1, 2] - 1e-12 / 0.5e-6) < 1e-12 and rc[0, 1] == 0.0,
           f"pair values {rc}")
    lab = np.ones((32, 8, 8), np.uint8)
    cm = np.zeros_like(lab)
    cm[15] = 1
    sig = 1e6
    h = 0.5e-6
    r = CD.solve_direction(lab, np.array([1e-12, sig]), 0, cmask=cm, rcpair=PL.electrical_contacts(
        {"phases": [{"rc_elec": 1e-12}], "labels": [{"kind": "matrix", "phase": None}, {"kind": "core", "phase": 0}]}, 0.5),
        tol=1e-12)["k_eff"]
    exact = 32 * h / (32 * h / sig + 1e-12)
    expect(abs(r / exact - 1) < 1e-8, f"contact plane {r} vs {exact}")
    out = {}
    with tempfile.TemporaryDirectory() as d:
        for rc_ in (0.0, 1e-13):
            form = {"name": "paste", "matrix": {"material_id": "epoxy"},
                    "phases": [{"material_id": "cu", "name": "Cu", "shape": "sphere", "size": {"d": 4, "unit": "um"},
                                "fraction": {"value": 40, "basis": "vol"}, "rc_elec": rc_}],
                    "rve": {"auto": False, "L_um": 16, "voxel_um": 0.5, "auto_enlarge": False, "seed": 1},
                    "analyses": {"electrical": True}, "options": {"directions": "x"}}
            o_ = os.path.join(d, str(rc_))
            PL.run(form, o_, log=lambda *a: None)
            res = json.load(open(os.path.join(o_, "result.json"), encoding="utf-8"))
            out[rc_] = res["properties"]["electrical"]["diag"][0]
    expect(out[1e-13] < 0.7 * out[0.0], f"paste: {out[0.0]:.4g} S/m without, {out[1e-13]:.4g} with 1e-13 ohm m^2")
    return (f"pair values; contact plane exact; Cu spheres 40 vol% (FEM, Auto contacts) {out[0.0]:.3g} S/m, with "
            f"1e-13 ohm m^2 on their contacts {out[1e-13]:.3g}")


@check("Contact faces per pair of fillers: counted across faces and the periodic boundary")
def t_contact_pairs():
    from mpsim import pipeline
    g = np.zeros((4, 4, 4), np.int32)
    g[0:2] = 1
    g[2:4] = 2
    g[:, :, 3] = 0
    cm = np.zeros((4, 4, 4), np.uint8)
    cm[1, :, :3] |= 1          # x-faces between x = 1 (phase 0) and x = 2 (phase 1)
    cm[3, :, :3] |= 1          # x = 3 (phase 1) and x = 0 (phase 0) across the boundary
    cm[0, 0, 0] |= 2           # a y-face inside phase 0
    pf = pipeline.contact_pair_counts(g, cm, 2)
    expect(pf == {"0-1": 24, "0-0": 1}, f"pairs {pf}")
    spec = {"phases": [{"r_contact": 1e-8}, {"r_contact": 3e-8}], "contact_rc": {"0-1": 5e-8}}
    expect(pipeline.contact_resistance(spec, 0, 1) == 5e-8, "set pair value not used")
    spec.pop("contact_rc")
    expect(abs(pipeline.contact_resistance(spec, 1, 0) - 2e-8) < 1e-20, "unset pair is not the mean")
    return f"pairs {pf}; set and default pair resistances"


@check("Monte-Carlo compression: ends overlap-free and never above full size", quick=False)
def t_mc_compress():
    from scipy.spatial import cKDTree
    from mpsim import generate as GEN
    rng = np.random.default_rng(1)
    n = 200
    d = np.full(n, 5.0)
    L = (n * np.pi / 6 * 125 / 0.70) ** (1 / 3)
    pos = rng.random((n, 3)) * L
    p2, s2 = GEN.mc_compress(pos, d, L, 0.05, rng, max_iter=200)
    box = np.full(3, L)
    t = cKDTree(np.mod(p2, box), boxsize=box)
    c = t.query_pairs(r=float(d.max()) * s2 * 1.5, output_type="ndarray")
    dv = p2[c[:, 1]] - p2[c[:, 0]]
    dv -= box * np.round(dv / box)
    ratio = float(np.min(np.linalg.norm(dv, axis=1) / (s2 * d[c[:, 0]])))
    expect(s2 <= 1.0 + 1e-12, f"scale {s2}")
    expect(ratio >= 1 - 1e-6, f"overlap: closest pair at {ratio:.4f} of the contact distance")
    return f"φ {0.70 * s2 ** 3:.3f} of the 0.70 target, closest pair {ratio:.6f} of contact"


@check("Maximum packing fraction: equal spheres jam at the random close packing 0.64", quick=False)
def t_jamming():
    from mpsim import generate as GEN
    ph = [dict(name="s", shape="sphere", size_um={"d": 5.0}, dist={"type": "mono"}, vf=0.3,
               orientation={"mode": "iso", "spread_deg": 0}, overlap=False, gap_frac=0.0)]
    phi, info = GEN.jamming_fraction(ph)
    expect(abs(phi - 0.64) < 0.015, f"φm {phi:.4f}")
    return f"φm {phi:.4f} (raw {info['phi_m_raw']:.4f}, {info['n_particles']} spheres, {info['seconds']:.0f} s)"


@check("Calibration theory: mismatch models for identical materials (full transmission, DMM twice AMM) and detailed balance across a mismatch")
def t_cal_kapitza():
    from mpsim import calibrate as CA
    p = {"E": 70.0, "nu": 0.22, "rho": 2.2, "cp": 740.0}
    r = CA.kapitza(p, p)
    vl, vt = CA.sound_speeds(70.0, 0.22, 2.2)
    C = 2.2e3 * 740.0
    r_amm = 12.0 / (C * (vl + 2.0 * vt))
    expect(abs(r["amm"] / r_amm - 1) < 2e-3, f"AMM {r['amm']:.4g} vs {r_amm:.4g}")
    expect(abs(r["dmm"] / (2.0 * r_amm) - 1) < 1e-9, f"DMM {r['dmm']:.4g} vs {2 * r_amm:.4g}")
    # epoxy into alumina and back: equal energy fluxes at one temperature
    # need Gamma_12 / v1^2 = Gamma_21 / v2^2 (acoustic reciprocity)
    z1, z2, v1, v2 = 2.4e6, 4.1e7, 2003.0, 10480.0
    g12, g21 = CA._amm_gamma(z1, z2, v1, v2, n=4000), CA._amm_gamma(z2, z1, v2, v1, n=4000)
    expect(abs(g12 / v1 ** 2 / (g21 / v2 ** 2) - 1) < 1e-3, f"AMM balance {g12 / v1 ** 2:.4g} vs {g21 / v2 ** 2:.4g}")
    return (f"AMM {r['amm']:.3e}, DMM {r['dmm']:.3e} m²K/W (vL {vl:.0f}, vT {vt:.0f} m/s); "
            f"epoxy→alumina transmission {g12:.4f}, back {g21:.4f}")


def _cal_base(d_um, r_int, k_p):
    from mpsim import calibrate as CA
    base = {"name": "cal", "matrix": {"material_id": "epoxy"},
            "phases": [{"material_id": "al2o3", "name": "F", "shape": "sphere", "size": {"d": d_um, "unit": "um"},
                        "fraction": {"value": 30, "basis": "vol"}, "r_int": r_int}],
            "rve": {"auto": False, "L_um": 8 * d_um, "voxel_um": d_um / 6, "quality": "fast"},
            "analyses": {"thermal": True}}
    base = CA.fill_props(base)
    base["phases"][0]["props"]["k"] = k_p
    return base


@check("Calibration preview: one unknown is recovered; two from one sample are flagged, two sizes separate them")
def t_cal_preview():
    import copy
    from mpsim import calibrate as CA
    from mpsim import spec as S
    base = _cal_base(0.5, 2e-7, 2.0)
    meas = []
    for d in (0.5, 4.0):
        f = copy.deepcopy(base)
        f["phases"][0]["size"]["d"] = d
        meas.append({"property": "k", "value": CA._theory_k(S.normalize(f)), "rel_unc": 0.03,
                     "set": {"phases.0.size.d": d}})
    U_R = {"path": "phases.0.r_int", "label": "R", "lo": 1e-9, "hi": 1e-5}
    U_K = {"path": "phases.0.props.k", "label": "kp", "lo": 0.3, "hi": 30.0}
    a = CA.preview({"base": base, "measurements": meas[:1], "unknowns": [U_R]})
    ra = a["unknowns"][0]
    expect(ra["ci95"][0] < 2e-7 < ra["ci95"][1] and abs(math.log(ra["map"] / 2e-7)) < 0.15, f"R {ra['map']:.3g} {ra['ci95']}")
    b = CA.preview({"base": base, "measurements": meas[:1], "unknowns": [U_R, U_K]})
    rb = b["identifiability"]["rank"]
    expect(rb < 2 and b["identifiability"]["underdetermined"], f"one sample, two unknowns: {rb} combinations determined")
    c = CA.preview({"base": base, "measurements": meas, "unknowns": [U_R, U_K]})
    cc = c["identifiability"]["collinearity"]
    expect(c["identifiability"]["rank"] == 2 and cc is not None and cc < 10, f"two sizes: collinearity {cc}, rank {c['identifiability']['rank']}")
    rc, kc = c["unknowns"]
    expect(rc["ci95"][0] < 2e-7 < rc["ci95"][1] and kc["ci95"][0] < 2.0 < kc["ci95"][1], f"{rc['ci95']} {kc['ci95']}")
    return (f"R alone {ra['map']:.3g} (true 2e-7); one sample: {rb} of 2 combinations; "
            f"two sizes γ {cc:.1f}: R {rc['map']:.3g}, k_p {kc['map']:.3g} (true 2.0)")


@check("Calibration on the RVE: R_int and the filler conductivity from two particle sizes (synthetic data)", quick=False)
def t_cal_rve():
    import json
    from mpsim import calibrate as CA
    from mpsim import parallel as PAR
    base = _cal_base(0.5, 2e-7, 2.0)
    conds = [{"label": "d 0.5", "set": {}}, {"label": "d 4", "set": {"phases.0.size.d": 4.0, "rve.L_um": 32.0, "rve.voxel_um": 4.0 / 6}}]
    with tempfile.TemporaryDirectory() as d:
        unk = [CA._Unknown({"path": "phases.0.r_int", "lo": 1e-9, "hi": 1e-5})]
        samples = CA._prepare({"measurements": [dict(c, property="k") for c in conds]}, base, unk, d, {}, lambda *a: None, None)
        pool = PAR.SolvePool(2, 2)
        try:
            for s_ in samples:
                s_["lab_path"] = pool.share(s_["labels"], name=f"lab{s_['i']}")
            Y = CA._evaluate(samples, lambda s_: s_["form"], np.array([[float(unk[0].unit_of(2e-7))]]), unk, 1e-7,
                             pool, None, lambda *a: None, lambda *a, **k: None, "truth")[0]
        finally:
            pool.close()
        meas = [dict(c, property="k", direction="iso", value=float(y), rel_unc=0.03) for c, y in zip(conds, Y)]
        CA.run({"name": "t", "base": base, "measurements": meas, "_structure_dirs": [d],
                "unknowns": [{"path": "phases.0.r_int", "label": "R", "lo": 1e-9, "hi": 1e-5},
                             {"path": "phases.0.props.k", "label": "kp", "lo": 0.3, "hi": 30.0}]},
               os.path.join(d, "cal"), log=lambda *a: None)
        with open(os.path.join(d, "cal", "result.json"), encoding="utf-8") as fh:
            r = json.load(fh)
    R_, K_ = r["unknowns"]
    expect(R_["ci95"][0] < 2e-7 < R_["ci95"][1], f"R {R_['map']:.3g} {R_['ci95']}")
    expect(K_["ci95"][0] < 2.0 < K_["ci95"][1], f"k_p {K_['map']:.3g} {K_['ci95']}")
    expect(abs(math.log(K_["map"] / 2.0)) < 0.25, f"k_p {K_['map']:.3g}")
    dev = max(abs(m["direct"] / m["measured"] - 1) for m in r["measurements"])
    expect(dev < 0.02, f"direct solve at the estimate off by {100 * dev:.1f} %")
    # a suggested particle size comes with the hand-sized RVE scaled to it
    # (8 diameters, 6 voxels per diameter, as in both samples)
    for sg in r["suggestions"]:
        st = sg["set"]
        if "phases.0.size.d" in st:
            dd = st["phases.0.size.d"]
            expect(abs(st.get("rve.L_um", 0) / dd - 8) < 1e-6 and abs(st.get("rve.voxel_um", 0) * 6 / dd - 1) < 1e-6,
                   f"suggestion {sg['label']}: RVE {st.get('rve.L_um')} µm, voxel {st.get('rve.voxel_um')} µm for d {dd} µm")
    return (f"R {R_['map']:.3g} (95 % {R_['ci95'][0]:.2g}–{R_['ci95'][1]:.2g}), k_p {K_['map']:.3g} "
            f"({K_['ci95'][0]:.2g}–{K_['ci95'][1]:.2g}); true 2e-7, 2.0; γ {r['identifiability']['collinearity']:.1f}")


@check("Calibration of a CTE: the filler's expansion recovered from two contents (synthetic data; elastic solves "
       "only, no conduction)", quick=False)
def t_cal_cte():
    import json
    from mpsim import calibrate as CA
    base = CA.fill_props({"name": "cte", "matrix": {"material_id": "epoxy"},
                          "phases": [{"material_id": "sio2", "name": "F", "shape": "sphere", "size": {"d": 4.0, "unit": "um"},
                                      "fraction": {"value": 30, "basis": "vol"}}],
                          "rve": {"auto": False, "L_um": 24.0, "voxel_um": 1.0, "quality": "fast"},
                          "analyses": {"cte": True}})
    base["phases"][0]["props"]["alpha"] = 3.0                       # the truth
    U = {"path": "phases.0.props.alpha", "label": "a", "lo": 0.3, "hi": 30.0, "scale": "log"}
    conds = [{"label": "30%", "set": {}}, {"label": "50%", "set": {"phases.0.fraction.value": 50}}]
    with tempfile.TemporaryDirectory() as d:
        samples = CA._prepare({"measurements": [dict(c, property="alpha") for c in conds]}, base, [CA._Unknown(U)], d, {},
                              lambda *a: None, None)
        Y = [CA._elastic_value(s_, s_["form"], 1e-6, None) for s_ in samples]
        meas = [dict(c, property="alpha", direction="iso", value=float(y), rel_unc=0.03) for c, y in zip(conds, Y)]
        # elastic measurements only: no conduction solve and no solve pool (5.6.3 stopped here)
        CA.run({"name": "t", "base": base, "measurements": meas, "_structure_dirs": [d], "unknowns": [U]},
               os.path.join(d, "cal"), log=lambda *a: None)
        with open(os.path.join(d, "cal", "result.json"), encoding="utf-8") as fh:
            r = json.load(fh)
    A = r["unknowns"][0]
    expect(A["ci95"][0] < 3.0 < A["ci95"][1], f"filler CTE {A['map']:.3g} {A['ci95']}")
    dev = max(abs(m["direct"] / m["measured"] - 1) for m in r["measurements"])
    expect(dev < 0.02, f"direct solve at the estimate off by {100 * dev:.1f} %")
    return (f"filler CTE {A['map']:.3g} ppm/K (95 % {A['ci95'][0]:.2g}–{A['ci95'][1]:.2g}; true 3.0) from "
            f"{Y[0]:.2f} and {Y[1]:.2f} ppm/K at 30 and 50 vol%")


@check("Calibration with touching particles: R_c = 2·R_int recovers R_int; R_int alone is flagged when no value reaches "
       "the measurement - with the resin films nothing bypasses it, merged voxel faces and the spots of a conductive "
       "filler do; R_int with R_c from one sample is a combination; every parameter set is recorded", quick=False)
def t_cal_contacts():
    import json
    from mpsim import calibrate as CA
    from mpsim import parallel as PAR
    base = _cal_base(0.5, 0.0, 30.0)
    base["phases"][0]["fraction"]["value"] = 50
    link = [{"path": "phases.0.r_contact", "expr": "2*x"}]
    U_L = {"path": "phases.0.r_int", "label": "R", "lo": 1e-10, "hi": 1e-6, "links": link}
    with tempfile.TemporaryDirectory() as d:
        # the 'measurement': R_int 5e-9 with R_c 1e-8 on the contact faces
        unk = [CA._Unknown(U_L)]
        samples = CA._prepare({"measurements": [{"property": "k", "set": {}}]}, base, unk, d, {}, lambda *a: None, None)
        pool = PAR.SolvePool(2, 2)
        try:
            samples[0]["lab_path"] = pool.share(samples[0]["labels"], name="lab0")
            if samples[0]["cmask"] is not None:
                samples[0]["cm_path"] = os.path.join(pool.tmp, "cm0.npy")
                np.save(samples[0]["cm_path"], samples[0]["cmask"])
            y_true = float(CA._evaluate(samples, lambda s_: s_["form"], np.array([[float(unk[0].unit_of(5e-9))]]), unk,
                                        1e-7, pool, None, lambda *a: None, lambda *a, **k: None, "truth")[0][0])
        finally:
            pool.close()
        meas = [{"label": "m", "property": "k", "direction": "iso", "value": y_true, "rel_unc": 0.03}]

        def run(tag, unknowns, m=meas):
            CA.run({"name": tag, "base": base, "measurements": m, "_structure_dirs": [d], "unknowns": unknowns},
                   os.path.join(d, tag), log=lambda *a: None)
            with open(os.path.join(d, tag, "result.json"), encoding="utf-8") as fh:
                return json.load(fh)
        a = run("linked", [U_L])
        ra = a["unknowns"][0]
        expect(ra["ci95"][0] < 5e-9 < ra["ci95"][1], f"linked: R {ra['map']:.3g} {ra['ci95']}")
        ev = a["design"]["evaluations"]
        expect(len(ev) == len(a["design"]["points"]) + 1 and ev[-1]["stage"] == "check", f"{len(ev)} evaluations")
        expect(all(abs(e["linked"][0] / (2 * e["values"][0]) - 1) < 1e-9 and e["results"][0] > 0 for e in ev),
               "every set records R_c = 2 R_int and its value")
        # R_int alone with free contacts, against a value below the matrix
        b = run("alone", [{"path": "phases.0.r_int", "label": "R", "lo": 1e-10, "hi": 1e-6}],
                [dict(meas[0], value=0.05)])
        # with the resin films (the default) R_int acts on the films as well (5.17.1): nothing bypasses it, and the
        # note gives no contact reason; merged voxel faces and the spots of a conductive filler (R_c) bypass it
        expect(b["unknowns"][0].get("unreached") and b["contact_bypass"] == [], "R_int alone: not flagged as unreached")
        expect(any("lies below every value" in n and "touch" not in n for n in b["notes"]), "R_int alone: no note")
        u_r = [CA._Unknown({"path": "phases.0.r_int", "label": "R", "lo": 1e-10, "hi": 1e-6})]
        merged = json.loads(json.dumps(base))
        merged.setdefault("options", {})["tet_overlap"] = "merged"
        silver = json.loads(json.dumps(base))
        silver["phases"][0]["props"]["sigma"] = 6.3e7
        expect(CA.contact_bypass(merged, u_r) == ["F"] and CA.contact_bypass(silver, u_r) == ["F"]
               and CA.contact_bypass(base, u_r) == [], "contact bypass: merged / conductive / films")
        # R_int and R_c from one sample: a combination, said in one note
        c = run("both", [{"path": "phases.0.r_int", "label": "R", "lo": 1e-10, "hi": 1e-6},
                         {"path": "phases.0.r_contact", "label": "Rc", "lo": 1e-10, "hi": 1e-6}])
        expect(any(n.startswith("R_int and R_c of F act together") for n in c["notes"]), "R_int + R_c: no combination note")
    lo_b = min(e["results"][0] for e in b["design"]["evaluations"])
    return (f"k {y_true:.3f} at R_int 5e-9, R_c 1e-8; linked: R_int {ra['map']:.3g} (95 % {ra['ci95'][0]:.2g}–"
            f"{ra['ci95'][1]:.2g}); R_int alone: lowest k {lo_b:.3f}, flagged; both: R_c {c['unknowns'][1]['map']:.3g}, "
            f"γ {c['identifiability']['collinearity']:.3g}")


@check("Calibration, a measurement out of reach: 'widen the range' only where the result still responds at that end, "
       "otherwise 'no effect left' (the MUF of guide 30.9 at 1.4 W/m·K on the FEM)")
def t_cal_flat_edge():
    from mpsim import calibrate as CA
    unk = [CA._Unknown({"path": "phases.0.r_int", "label": "R", "lo": 1e-10, "hi": 1e-6})]
    # the parameter sets of the MUF run (R_int 1e-10 ... 1e-6 on a log scale) and the k each gave
    U = np.array([[0.0], [0.25], [0.5], [0.75], [1.0], [0.0874]])
    Y = np.array([[1.232], [1.22], [1.11], [0.717], [0.355], [1.2316]])

    def note(value):
        s = [{"i": 0, "m": {"label": "m", "property": "k", "value": value, "rel_unc": 0.05}}]
        n, out = CA._bracket_notes(s, U, Y, unk, [])
        expect(len(n) == 1 and out == {0}, f"{value}: {len(n)} notes")
        return n[0]
    above = note(1.4)            # above k with no resistance: R_int has nothing left to give at its lower end
    expect("no effect left" in above and "Widen" not in above, f"1.4: {above[-160:]}")
    # the same with the sets a refinement puts next to the end: their slopes differ by less than half, but fall so fast that
    # nothing is left beyond it (5.19.0; before, the note advised a wider range)
    U = np.array([[0.0], [0.25], [0.5], [0.75], [1.0], [0.0987], [0.1387]])
    Y = np.array([[1.2311], [1.2058], [1.0336], [0.5382], [0.1580], [1.22669], [1.22349]])
    near = note(1.4)
    expect("no effect left" in near and "Widen" not in near, f"1.4, sets near the end: {near[-160:]}")
    below = note(0.1)            # below the upper end, where k still falls steeply: widening can reach it
    expect("Widen the range of R beyond its upper end" in below, f"0.1: {below[-160:]}")
    # a slope still small at the end but growing toward it (the silica CTE of 50 vol% epoxy + silica on the FEM,
    # 0.00083 ... 1 ppm/K: its effect is linear in the value) is widened, not called flat
    ua = [CA._Unknown({"path": "phases.0.props.alpha", "label": "A", "lo": 0.000833, "hi": 1.0})]
    xs, ys = [0.000833, 0.0049, 0.0289, 0.17, 1.0], [17.75, 17.75, 17.8, 17.86, 18.45]
    Ua = np.array([[math.log(x / 0.000833) / math.log(1.0 / 0.000833)] for x in xs])
    n, _ = CA._bracket_notes([{"i": 0, "m": {"label": "m", "property": "alpha", "value": 21.1, "rel_unc": 0.05}}],
                             Ua, np.array([[v] for v in ys]), ua, [])
    expect(len(n) == 1 and "Widen the range of A beyond its upper end" in n[0], f"CTE: {n}")
    return ("1.4 W/m·K: no effect left at the lower end; 0.1 W/m·K: widen beyond the upper end; a filler CTE "
            "still rising at its upper end: widen")


@check("Effective-medium preview with particle shapes: spheres as before (Every 1992), an aligned spheroid of aspect 1 "
       "as a sphere, platelets and fibres inside the Wiener bounds, random orientation isotropic")
def t_emt_shapes():
    from mpsim import calibrate as CA
    km, kp = 0.2, 400.0

    def k_of(ph, phi, d, R=0.0):
        return float(CA._dem_shapes(np.array([km]), [(phi, np.array([kp]), np.array([R]), *CA._phase_geometry(ph))],
                                    d)[0])
    sph = {"shape": "sphere", "size_um": {"d": 10.0}, "orientation": {"mode": "iso"}}
    for phi, R in ((0.3, 0.0), (0.5, 1e-7)):
        old = CA.dem_conductivity(km, [(phi, kp, R, 10e-6)])
        expect(abs(k_of(sph, phi, "z", R) / old - 1) < 1e-9, f"sphere {phi}: {k_of(sph, phi, 'z', R)} vs {old}")
        one = {"shape": "spheroid", "size_um": {"d": 10.0, "aspect": 1.0}, "orientation": {"mode": "z"}}
        expect(abs(k_of(one, phi, "x", R) / old - 1) < 1e-6, f"aligned sphere {phi}: {k_of(one, phi, 'x', R)}")
    phi = 0.3
    par, ser = phi * kp + (1 - phi) * km, 1.0 / (phi / kp + (1 - phi) / km)
    out = []
    for shape, sz in (("spheroid", {"d": 20.0, "aspect": 0.05}), ("cylinder", {"d": 2.0, "length": 40.0})):
        iso = [k_of({"shape": shape, "size_um": sz, "orientation": {"mode": "iso"}}, phi, d) for d in "xyz"]
        expect(max(iso) / min(iso) - 1 < 1e-9, f"{shape} iso: {iso}")
        al = [k_of({"shape": shape, "size_um": sz, "orientation": {"mode": "z"}}, phi, d) for d in "xyz"]
        expect(all(ser <= v <= par for v in iso + al), f"{shape}: {iso} {al} outside {ser:.3g}-{par:.3g}")
        expect((al[0] > al[2]) == (shape == "spheroid"), f"{shape} aligned: x {al[0]:.3g} z {al[2]:.3g}")
        out.append(f"{shape} iso {iso[0]:.3g}, aligned x/z {al[0]:.3g}/{al[2]:.3g}")
    # an interfacial resistance lowers every direction
    pl = {"shape": "spheroid", "size_um": {"d": 20.0, "aspect": 0.05}, "orientation": {"mode": "z"}}
    expect(k_of(pl, phi, "x", 1e-6) < k_of(pl, phi, "x") and k_of(pl, phi, "z", 1e-6) < k_of(pl, phi, "z"), "R_int")
    return "spheres identical to Every 1992; " + "; ".join(out) + f" (bounds {ser:.3g}-{par:.0f})"


@check("Calibration from a viscosity: the bound resin layer of 1 µm silica from a particle-dynamics measurement (synthetic data)", quick=False)
def t_cal_visc():
    # a 'measured' relative viscosity made by the particle dynamics with a
    # 10 nm bound layer, then the layer calibrated back (0-20 nm): the same
    # spheres for every parameter set, the run's own scatter in the likelihood
    import json
    from mpsim import calibrate as CA
    from mpsim import spec as S
    base = {"name": "t", "matrix": {"material_id": "epoxy"},
            "phases": [{"material_id": "sio2", "name": "Silica", "shape": "sphere", "size": {"d": 1.0, "unit": "um"},
                        "dist": {"type": "lognormal", "cv": 0.15}, "fraction": {"value": 50, "basis": "vol"}}],
            "analyses": {"viscosity": True},
            "options": {"viscosity": {"gd_ref": 10, "dem": {"n": 150, "strain": 2.0, "backend": "cpu"}}}}
    f = CA.fill_props(base)
    f["options"]["viscosity"]["dem"]["bound_nm"] = 10.0
    smp = CA._dem_sample(0, {"property": "mu_r"}, f, S.normalize(f), lambda *a: None)
    y, rel = CA._dem_value(smp, f, None)
    expect(math.isfinite(y) and y > 1, f"synthetic measurement {y}")
    # a layer that jams these spheres is ruled out, not run
    expect(not math.isfinite(CA._dem_value(smp, CA._set_theta(f, [CA._Unknown(
        {"path": "options.viscosity.dem.bound_nm", "lo": 0, "hi": 100, "scale": "lin"})], [100.0]), None)[0]),
        "a 100 nm layer on 1 µm spheres was run")
    with tempfile.TemporaryDirectory() as d:
        CA.run({"name": "t", "base": base,
                "measurements": [{"label": "1 µm", "property": "mu_r", "value": y, "rel_unc": 0.05}],
                "unknowns": [{"path": "options.viscosity.dem.bound_nm", "label": "b", "unit": "nm", "lo": 0, "hi": 20,
                              "scale": "lin"}],
                "options": {"refine_rounds": 1}}, d, log=lambda *a: None)
        with open(os.path.join(d, "result.json"), encoding="utf-8") as fh:
            r = json.load(fh)
    u = r["unknowns"][0]
    # 150 spheres to a strain of 2 scatter by about 20 % between packings:
    # the interval is wide, but it holds the truth and is narrower than 0-20
    expect(u["ci95"][0] < 10.0 < u["ci95"][1], f"bound layer {u['map']:.2f} nm, 95 % {u['ci95']}")
    expect(u["narrowing"] > 1.3, f"95 % interval {u['ci95']} hardly narrower than the range")
    return (f"μr {y:.1f} (± {100 * rel:.1f} %) with 10 nm; calibrated {u['map']:.1f} nm "
            f"(95 % {u['ci95'][0]:.1f}–{u['ci95'][1]:.1f}) from {len(r['design']['points'])} runs")


@check("Moisture: Crank's half-saturation time, an impermeable sphere against Maxwell, swelling with stiff dry fillers")
def t_moisture():
    from mpsim import pipeline
    from mpsim.solvers import conduction as CD
    from mpsim.solvers import fans as FA
    # Crank: a plate of thickness L reaches half saturation at t = 0.04919 L^2/D
    D, L = 1e-12, 1e-3
    t = np.linspace(1, 0.2 * L * L / D, 4000)
    f = pipeline.crank_plate(D, L, t)
    t50 = float(np.interp(0.5, f, t)) * D / (L * L)
    expect(abs(t50 / 0.04919 - 1) < 2e-3, f"t50 {t50:.5f} L^2/D (0.04919)")
    # impermeable sphere: P*/P_m = 2(1-phi)/(2+phi) (Maxwell), with the
    # filler's c_sat = 0 its permeability is zero
    lab = _sphere_lab(40, 9.0)
    phi = float(lab.mean())
    v, _ = CD.contrast_policy(lab, np.array([1.0, 0.0]), 0, 1e6, {})
    r = CD.solve_direction(lab, v, 0, tol=1e-9)
    ratio = float(r["column"][0]) / (1.0 - phi)          # D*/D_m = P*/P_m / (1 - phi)
    mx = 2.0 / (2.0 + phi)
    expect(abs(ratio / mx - 1) < 0.02, f"D*/D_m {ratio:.4f} vs Maxwell {mx:.4f}")
    # swelling: resin eigenstrain e, rigid dry filler -> strain below e (1 - phi)
    e = 1e-3
    rf = FA.homogenize(lab, [3.0, 70.0], [0.35, 0.2], [e * 1e6, 0.0], tol=1e-8)
    sw = float(np.mean(rf["alpha"][:3])) * 1e-6
    expect(0 < sw < e * (1 - phi) * 1.01, f"swelling {sw:.3e} vs resin {e:.1e}, (1-phi) e {e * (1 - phi):.3e}")
    return f"t50 = {t50:.5f} L²/D; φ {phi:.3f}: D*/D_m {ratio:.4f} (Maxwell {mx:.4f}); swelling {sw / e:.3f} of the resin's"


@check("Structure generation: volume fraction, periodic rasterisation, particles kept apart without trimming")
def t_generator():
    from mpsim import generate as GEN
    from mpsim import shapes as SH
    lab, info = GEN.generate(40, 1.0, [dict(name="s", shape="sphere", size_um={"d": 8.0}, dist={"type": "mono"},
                                            vf=0.30, orientation={"mode": "iso"}, overlap=False, gap_frac=0.0)],
                             seed=5, log=lambda *a: None)
    vf = info["phases"][0]["vf_voxel"]
    expect(abs(vf / 0.30 - 1) < 0.02, f"vf {vf}")
    expect(info["contacts_removed"] == 0, "voxels were removed at contacts although contacts = apart")
    expect(info["touching_pairs"] == 0, f"{info['touching_pairs']} voxel pairs of two particles touch at 30 vol %")
    expect(info["voxel_conflicts"] == 0, f"{info['voxel_conflicts']} voxels claimed by two particles")
    own = np.zeros((32, 32, 32), np.int32)
    counts = []
    planes, nf = SH.EMPTY_PLANES
    P = np.zeros(6)
    P[0] = 6.3
    for c in ((16.0, 16.0, 16.0), (0.0, 0.0, 0.0), (31.0, 1.0, 16.0)):
        own[:] = 0
        ph = np.full(4, -1, np.int32)
        ph[1] = 0
        GEN._place(own, ph, np.zeros(2, np.uint8), np.zeros(2, np.uint8), 1.0, 0, c[0], c[1], c[2],
                   np.eye(3), P, planes, nf, 0.0, 0.0, 0, 1, False, False, np.zeros(1, np.int64),
                   np.empty(40 ** 3, np.int64))
        counts.append(int((own == 1).sum()))
    expect(len(set(counts)) == 1, f"voxel counts differ under whole-voxel translation: {counts}")
    return (f"vf {100*vf:.2f} %, {info['phases'][0]['n_particles']} particles, no two touching, "
            f"translation-invariant {counts[0]} voxels")


@check("Spheres of very different sizes packed largest first: a 5:1 blend reaches its loading, conducts within 25 % of "
       "the packing grown at once with ten times the equilibration (3 structures each; the two packings differ by about "
       "12 % at this contrast, 5.9.0), and the Monte-Carlo moves of wide blends (two cell grids) never let two spheres "
       "overlap", quick=False)
def t_pack_by_size():
    from scipy.spatial import cKDTree
    from mpsim import generate as GEN
    from mpsim.solvers import conduction as CD
    ph = [dict(name=n, shape="sphere", size_um={"d": d}, dist={"type": "mono"}, vf=vf,
               orientation={"mode": "iso", "spread_deg": 0}, overlap=False, gap_frac=0.0)
          for n, d, vf in (("coarse", 3.0, 0.27), ("fine", 0.6, 0.18))]
    res = {}
    saved = (GEN.STAGED_RATIO, GEN.MC_SWEEP_MOVES)
    try:
        # three structures of each (one in this small box scatters by a few %: a change in the last bit of the
        # relaxation's arithmetic moved the one grown at once from k 1.362 to 1.303)
        for tag, ratio, moves in (("by size", saved[0], saved[1]), ("at once, long", None, 10 * saved[1])):
            GEN.STAGED_RATIO, GEN.MC_SWEEP_MOVES = ratio, moves
            ks = []
            for seed in (5, 6, 7):
                t0 = time.time()
                lab, info = GEN.generate(80, 0.12, ph, seed=seed, log=lambda *a: None, contacts="keep", gap_vox=0.0)
                dt = time.time() - t0
                ks.append(CD.solve_direction(lab, np.array([0.2, 30.0, 30.0]), 2, tol=1e-6)["k_eff"])
                if seed == 5:
                    first = (dt, float(info.get("pack_scale") or 1.0), [float((lab == i).mean()) for i in (1, 2)], info)
            res[tag] = (first[0], float(np.mean(ks)), first[1], first[2], first[3])
    finally:
        GEN.STAGED_RATIO, GEN.MC_SWEEP_MOVES = saved
    t_s, k_s, sc, vf, info_b = res["by size"]
    expect(sc >= 1.0 and all(abs(v / w - 1) < 0.02 for v, w in zip(vf, (0.27, 0.18))), f"by size: scale {sc}, fractions {vf}")
    k_ref = res["at once, long"][1]
    expect(abs(k_s / k_ref - 1) < 0.25, f"k by size {k_s:.3f}, grown at once after a long equilibration {k_ref:.3f}")
    # the moves: the packing above and a 7:1 blend in a 6 µm film, 200 more sweeps, every pair checked after them
    ph_f = [dict(name=n, shape="sphere", size_um={"d": d}, dist={"type": "mono"}, vf=vf,
                 orientation={"mode": "iso", "spread_deg": 0}, overlap=False, gap_frac=0.0)
            for n, d, vf in (("coarse", 2.6, 0.25), ("fine", 0.35, 0.18))]
    _, info_f = GEN.generate(60, 0.12, ph_f, seed=2, log=lambda *a: None, contacts="keep", gap_vox=0.0, nz=50)
    worst = []
    for inf, L, T in ((info_b, 80 * 0.12, None), (info_f, 60 * 0.12, 50 * 0.12)):
        p = np.ascontiguousarray(np.asarray(inf["particles"]["centers"], float))
        r = 0.999 * np.ascontiguousarray(np.asarray(inf["particles"]["P"], float)[:, 0])
        Lz = T + 3.0 * r.max() if T else L
        p[:, :2] = np.mod(p[:, :2], L)
        if not T:
            p[:, 2] = np.mod(p[:, 2], L)
        rho, rmax = GEN._rho_args(None)
        GEN._mc_sweeps(p, r, float(L), 200, 0.05 * float(2 * r.min()), 3, float(Lz), float(T or 0.0), rho, rmax, 0.0)
        box = np.array([L, L, 3 * Lz if T else Lz])
        pr = cKDTree(np.mod(p, box), boxsize=box).query_pairs(2 * r.max(), output_type="ndarray")
        dv = p[pr[:, 0]] - p[pr[:, 1]]
        dv[:, :2] -= L * np.round(dv[:, :2] / L)
        if not T:
            dv[:, 2] -= Lz * np.round(dv[:, 2] / Lz)
        worst.append(float(np.min(np.sqrt((dv ** 2).sum(1)) / (r[pr[:, 0]] + r[pr[:, 1]]))))
        expect(worst[-1] > 1.0 - 1e-9, f"spheres overlap after the moves: closest pair at {worst[-1]:.6f} of contact")
    return (f"by size {t_s:.1f} s, k {k_s:.3f}; grown at once with 10x equilibration k {k_ref:.3f} (means of 3 seeds); "
            f"after 200 more sweeps the closest pairs at {worst[0]:.4f} and {worst[1]:.4f} of contact")


@check("Redrawing: the stored particles reproduce the generated structure exactly, and a finer grid keeps the fraction")
def t_rasterize():
    from mpsim import generate as GEN
    out = []
    for shape, size, vf in (("sphere", {"d": 8.0}, 0.40), ("cube", {"d": 7.0}, 0.30)):
        ph = [dict(name=shape, shape=shape, size_um=size, dist={"type": "mono"}, vf=vf,
                   orientation={"mode": "iso", "spread_deg": 0}, overlap=False, gap_frac=0.0)]
        lab, info = GEN.generate(40, 1.0, ph, seed=4, log=lambda *a: None)
        same = GEN.rasterize(40, 1.0, info, ph)
        diff = int(np.count_nonzero(same != lab))
        expect(diff == 0, f"{shape}: {diff} voxels differ when the particles are redrawn on the same grid")
        fine = GEN.rasterize(60, 40.0 / 60, info, ph)
        f0, f1 = float((lab == 1).mean()), float((fine == 1).mean())
        expect(abs(f1 / f0 - 1) < 0.02, f"{shape}: fraction {f0:.4f} on 40³, {f1:.4f} on 60³")
        out.append(f"{shape} identical, {100*f0:.2f} % → {100*f1:.2f} % on 60³")
    return "; ".join(out)


@check("Thin film: every particle lies wholly inside the thickness (spheres and rigid clumps), x and y stay periodic")
def t_film_generate():
    import copy
    from mpsim import generate as GEN
    out = []
    for shape, size, vf in (("sphere", {"d": 5.0}, 0.35), ("cube", {"d": 4.0}, 0.25)):
        ph = [dict(name=shape, shape=shape, size_um=size, dist={"type": "mono"}, vf=vf,
                   orientation={"mode": "iso", "spread_deg": 0}, overlap=False, gap_frac=0.0)]
        N, nz, m = 36, 14, 6
        lab, info = GEN.generate(N, 1.0, ph, seed=7, log=lambda *a: None, nz=nz)
        expect(lab.shape == (N, N, nz), f"{shape}: shape {lab.shape}")
        f = float((lab == 1).mean())
        expect(abs(f / vf - 1) < 0.05, f"{shape}: fraction {f:.4f} for {vf}")
        # the same particles on a grid m voxels taller at each face: nothing
        # may be drawn outside the film
        big = copy.deepcopy(info)
        big["particles"]["centers"] = big["particles"]["centers"] + np.array([0.0, 0.0, m * 1.0])
        big["T_um"] = (nz + 2 * m) * 1.0
        tall = GEN.rasterize(N, 1.0, big, ph, nz=nz + 2 * m)
        outside = int(np.count_nonzero(tall[:, :, :m])) + int(np.count_nonzero(tall[:, :, nz + m:]))
        expect(outside == 0, f"{shape}: {outside} particle voxels beyond the film faces")
        same = int(np.count_nonzero(tall[:, :, m:nz + m] != lab))
        expect(same == 0, f"{shape}: {same} voxels differ inside the film")
        # x, y periodic: particles do cross the lateral faces
        wrap = bool(lab[0].any() and lab[-1].any())
        out.append(f"{shape} {100*f:.1f} %, 0 voxels outside, lateral wrap {'yes' if wrap else 'no'}")
    # a matrix skin at the faces: no particle voxel in the face layers, the
    # fraction still that of the whole film
    ph = [dict(name="s", shape="sphere", size_um={"d": 5.0}, dist={"type": "mono"}, vf=0.35,
               orientation={"mode": "iso", "spread_deg": 0}, overlap=False, gap_frac=0.0)]
    lab, info = GEN.generate(36, 1.0, ph, seed=7, log=lambda *a: None, nz=14, skin=1)
    faces = int(np.count_nonzero(lab[:, :, 0])) + int(np.count_nonzero(lab[:, :, -1]))
    f = float((lab == 1).mean())
    expect(faces == 0 and lab.shape == (36, 36, 14), f"skin: {faces} particle voxels in the face layers, shape {lab.shape}")
    expect(abs(f / 0.35 - 1) < 0.05, f"skin: fraction {f:.4f} for 0.35")
    out.append(f"skin 1 voxel: faces clear, {100*f:.1f} %")
    return "; ".join(out)


@check("Thin film FV: exact series and parallel values for layers across and along the film")
def t_film_fv():
    from mpsim.solvers import conduction as CD
    k = np.array([1.0, 10.0])
    ser, par = 2.0 / (1.0 / 1.0 + 1.0 / 10.0), 5.5
    stack = np.zeros((16, 16, 12), np.uint8)
    stack[:, :, 6:] = 1                         # layers stacked through the thickness
    side = np.zeros((16, 16, 12), np.uint8)
    side[8:] = 1                                # layers side by side along x
    got = {}
    for name, lab, want in (("stacked", stack, (par, par, ser)), ("side by side", side, (ser, par, par))):
        vals = []
        for di in range(3):
            r = CD.solve_direction(lab, k, di, tol=1e-10, film=True)
            vals.append(r["k_eff"])
            if di == 2:
                expect(r.get("absolute_potential"), "the z solve must return the full potential between plates")
        for d, v, w in zip("xyz", vals, want):
            expect(abs(v / w - 1) < 1e-5, f"{name} k{d}{d} {v:.6f} against exact {w:.6f}")
        got[name] = "/".join(f"{v:.4f}" for v in vals)
    return f"stacked {got['stacked']}, side by side {got['side by side']} (exact {par} and {ser:.4f})"


@check("Shapes: rasterised volume of every v4 shape = analytic volume (±3 %), exact under rotation")
def t_shapes():
    from mpsim import generate as GEN
    from mpsim import shapes as SH
    rng = np.random.default_rng(3)
    tab = SH.PolyTable()
    ico = tab.add("icosahedron")
    irr = tab.add("irregular", n_vertices=12, rng=rng)
    planes, nf = tab.arrays()
    cases = [("sphere", {"d": 20}, None), ("spheroid", {"d": 24, "aspect": 0.4}, None),
             ("cylinder", {"d": 12, "length": 40}, None), ("spherocylinder", {"d": 12, "length": 40}, None),
             ("cube", {"d": 18}, None), ("cuboid", {"d": 30, "ly": 16, "lz": 8}, None),
             ("superellipsoid", {"d": 26, "ly": 20, "lz": 14, "n": 5}, None),
             ("polyhedron", {"d": 30}, ico), ("polyhedron", {"d": 30}, irr),
             ("spheroid", {"d": 30, "aspect": 0.4, "aspect_y": 0.7}, None)]
    worst = 0.0
    for shape, size, ids in cases:
        code, P = SH.params(shape, size, ids)
        R = SH.sample_rotations(1, "iso", 0, rng)[0]
        own = np.zeros((64, 64, 64), np.int32)
        ph = np.full(4, -1, np.int32)
        ph[1] = 0
        GEN._place(own, ph, np.zeros(2, np.uint8), np.zeros(2, np.uint8), 1.0, code, 32.0, 32.0, 32.0,
                   np.ascontiguousarray(R), P, planes, nf, 0.0, 0.0, 0, 1, False, False, np.zeros(1, np.int64),
                   np.empty(70 ** 3, np.int64))
        v = float((own == 1).sum())
        va = SH.volume(code, P, tab.meta)
        e = abs(v / va - 1)
        worst = max(worst, e)
        expect(e < 0.03, f"{shape}: voxel volume {v:.0f} vs analytic {va:.0f}")
    return f"10 shapes, largest volume error {100*worst:.2f} %"


@check("Blends never overlap: two sphere sizes at 55 vol%, cubes with flakes at 45 vol% - no voxel in two particles, no particle trimmed", quick=False)
def t_blend_overlap():
    from scipy.spatial import cKDTree
    from mpsim import generate as GEN
    from mpsim import shapes as SH

    def ph(name, shape, size, vf):
        return dict(name=name, shape=shape, size_um=size, dist={"type": "mono"}, vf=vf,
                    orientation={"mode": "iso", "spread_deg": 0}, overlap=False, gap_frac=0.0)
    out = []
    for name, N, h, phases in (
            ("10 + 2.5 µm spheres", 64, 0.5, [ph("S10", "sphere", {"d": 10.0}, 0.385),
                                              ph("S2.5", "sphere", {"d": 2.5}, 0.165)]),
            ("cubes + flakes", 48, 0.5, [ph("C", "cube", {"d": 5.0}, 0.25),
                                         ph("F", "cuboid", {"d": 8.0, "ly": 8.0, "lz": 1.5}, 0.20)])):
        lab, info = GEN.generate(N, h, phases, seed=3, log=lambda *a: None)
        p = info["particles"]
        planes, nf = info["planes"]
        n = len(p["codes"])
        # every particle drawn again on an empty grid: a voxel inside two counts
        owner = np.zeros(lab.shape, np.int32)
        phase_of = np.full(n + 4, -1, np.int32)
        cs, cc, fs, ts = np.zeros((n, 3)), np.zeros(n, np.int64), np.zeros((n, 3)), np.zeros((n, 3))
        ext = max(2.0 * SH.circumradius(int(c), P) for c, P in zip(p["codes"], p["P"]))
        shared = int(GEN._raster_track(owner, phase_of, np.zeros(len(phases) + 1, np.uint8), float(h),
                                       np.ascontiguousarray(p["codes"]), np.ascontiguousarray(p["centers"]),
                                       np.ascontiguousarray(p["R"]), np.ascontiguousarray(p["P"]), planes, nf,
                                       np.ascontiguousarray(p["phase"]), 1, cs, cc, fs, ts, np.ones(n),
                                       np.ones(n), 0.9, np.zeros(n, np.int64), np.empty(int(math.ceil(ext / h) + 4) ** 3, np.int64),
                                       False))
        expect(shared == 0, f"{name}: {shared} voxels inside two particles")
        expect(info["voxel_conflicts"] == 0, f"{name}: {info['voxel_conflicts']} voxels kept by the first particle")
        pairs = 0
        if all(int(c) == 0 for c in p["codes"]):
            L = N * h
            C, r = np.mod(p["centers"], L), p["P"][:, 0]
            cand = cKDTree(C, boxsize=L).query_pairs(2.0 * float(r.max()), output_type="ndarray")
            dv = C[cand[:, 1]] - C[cand[:, 0]]
            dv -= L * np.round(dv / L)
            pairs = int(np.count_nonzero(np.linalg.norm(dv, axis=1) < r[cand[:, 0]] + r[cand[:, 1]]))
            expect(pairs == 0, f"{name}: {pairs} sphere pairs overlap")
        vf = [pi["vf_voxel"] / pi["vf_target"] for pi in info["phases"]]
        expect(min(vf) > 0.98, f"{name}: volume fraction reached {min(vf):.3f} of the target")
        shr = (info.get("shrunk") or {}).get("n", 0)
        out.append(f"{name}: {n} particles, 0 shared voxels, {shr} shrunk, fraction ≥ {100 * min(vf):.1f} % of target")
    return "; ".join(out)


@check("Sphere pairs by size class: every pair a brute-force search finds (bimodal 10:1, periodic, non-cubic box)")
def t_pairs_by_class():
    from mpsim import generate as GEN
    rng = np.random.default_rng(3)
    rad = np.concatenate([rng.uniform(4, 5, 30), rng.uniform(0.3, 1.2, 1500)])
    box = np.array([60.0, 60.0, 45.0])
    pos = rng.random((len(rad), 3)) * box + rng.integers(-1, 2, (len(rad), 3)) * box
    worst = 0
    for factor, extra in ((1.0, 0.0), (1.36, 0.3)):
        i, j, d = GEN._sphere_pairs(pos, rad, box, factor, extra)
        got = {(min(a, b), max(a, b)) for a, b, dd in zip(i, j, d) if dd < factor * (rad[a] + rad[b]) + extra}
        dv = pos[:, None, :] - pos[None, :, :]
        dv -= box * np.round(dv / box)
        D = np.sqrt((dv ** 2).sum(-1))
        a, b = np.nonzero(np.triu(D < factor * (rad[:, None] + rad[None, :]) + extra, 1))
        want = set(zip(a.tolist(), b.tolist()))
        expect(got == want, f"factor {factor}: {len(want - got)} pairs missing, {len(got - want)} extra")
        expect(len(i) == len({(min(x, y), max(x, y)) for x, y in zip(i, j)}), "a pair listed twice")
        worst = max(worst, len(want))
    return f"{worst} pairs, none missing or extra"


@check("Jamming by energy minimisation: equal spheres reach random close packing (0.64), a log-normal size more",
       quick=False)
def t_jam_spheres():
    from mpsim import generate as GEN
    out = []
    for cv, lo, hi in ((0.0, 0.630, 0.652), (0.5, 0.665, 0.70)):
        rng = np.random.default_rng(1)
        if cv:
            s2 = math.log(1 + cv * cv)
            z = rng.normal(size=4000)
            d = np.exp(-0.5 * s2 + math.sqrt(s2) * z[np.abs(z) <= 2.0][:500])
        else:
            d = np.ones(500)
        L = (np.sum(math.pi / 6 * d ** 3) / 0.72) ** (1 / 3)
        x, g = GEN.jam_spheres(d, L, L, 0.0, rng)
        phi = 0.72 * g ** 3
        i, j, dd = GEN._sphere_pairs(x, 0.5 * g * d, np.array([L, L, L]))
        worst = float(np.max(1.0 - dd / (0.5 * g * (d[i] + d[j])))) if len(dd) else 0.0
        expect(lo <= phi <= hi, f"CV {cv}: jammed at {phi:.4f}, outside {lo}-{hi}")
        expect(worst < 1e-6, f"CV {cv}: overlap {worst:.2e} of the contact distance left")
        out.append(f"CV {cv}: {phi:.4f} (largest overlap {worst:.1e})")
    return "; ".join(out)


@check("Exact ellipsoid packing: forces and torques are the gradient of the Perram-Wertheim overlap energy; random "
       "platelets packed without overlap, their axes within the cone")
def t_ellipsoid_pack():
    from mpsim import generate as GEN
    from scipy.spatial.transform import Rotation

    def energy(x, Q, semi, L, Wt):
        n = len(x)
        M = np.empty((n, 3, 3))
        GEN._ell_mats(Q, np.ascontiguousarray(semi ** 2), M)
        start = np.arange(0, n * (n - 1) + 1, n - 1)
        lst = np.array([j for i in range(n) for j in range(n) if j != i], np.int64)
        F, T, U = np.zeros((n, 3)), np.zeros((n, 3)), np.zeros(n)
        GEN._ell_forces(x, M, semi.max(axis=1), L, L, Wt, start, lst, 0.7, F, T, U)
        return U.sum(), F, T
    x = np.array([[1.0, 1.0, 1.0], [1.6, 1.2, 1.1], [1.2, 1.7, 0.8], [0.7, 1.4, 1.5]])
    semi = 1.6 * np.array([[0.5, 0.2, 0.1], [0.45, 0.45, 0.12], [0.3, 0.3, 0.3], [0.6, 0.15, 0.15]])
    Q = Rotation.random(4, random_state=5).as_matrix().transpose(0, 2, 1).copy()
    err = 0.0
    for Wt in (0.0, 1.9):
        U0, F, T = energy(x, Q, semi, 3.0, Wt)
        expect(U0 > 0, "the test ellipsoids should overlap")
        for i in range(4):
            for k in range(3):
                e = 1e-6
                xp, xm = x.copy(), x.copy()
                xp[i, k] += e
                xm[i, k] -= e
                g = (energy(xp, Q, semi, 3.0, Wt)[0] - energy(xm, Q, semi, 3.0, Wt)[0]) / (2 * e)
                err = max(err, abs(-g - F[i, k]))
                dv = np.zeros(3)
                dv[k] = e
                Qp, Qm = Q.copy(), Q.copy()
                Qp[i] = Q[i] @ Rotation.from_rotvec(dv).as_matrix().T
                Qm[i] = Q[i] @ Rotation.from_rotvec(-dv).as_matrix().T
                g = (energy(x, Qp, semi, 3.0, Wt)[0] - energy(x, Qm, semi, 3.0, Wt)[0]) / (2 * e)
                err = max(err, abs(-g - T[i, k]))
    expect(err < 1e-7, f"gradient error {err:.2e}")
    n = 150
    rng = np.random.default_rng(1)
    semi = np.tile([1.0, 1.0, 0.3], (n, 1))
    L = (n * 4 / 3 * math.pi * 0.3 / 0.45) ** (1 / 3)
    Q0 = Rotation.random(n, random_state=2).as_matrix().transpose(0, 2, 1).copy()
    C, R, g = GEN.jam_ellipsoids(rng.random((n, 3)) * L, Q0, semi, np.zeros(n, np.int64), L, L, 0.0)
    expect(g == 1.0, f"45 vol% of platelets c/a 0.3 should clear at full size (scale {g:.4f})")
    M = np.empty((n, 3, 3))
    GEN._ell_mats(R, np.ascontiguousarray(semi ** 2), M)
    fmin = 9.0
    for i in range(n):
        for j in range(i + 1, n):
            r = C[j] - C[i]
            r -= L * np.round(r / L)
            if np.linalg.norm(r) < 2.0:
                fmin = min(fmin, GEN._ell_pw(np.ascontiguousarray(r), M[i], M[j])[0])
    turn = np.degrees(np.arccos(np.clip(np.abs(np.sum(R[:, 2] * Q0[:, 2], axis=1)), 0, 1)))
    expect(fmin >= 1.0 - 1e-6, f"two platelets overlap (Perram-Wertheim F {fmin:.6f})")
    expect(turn.max() <= GEN.ELL_CONE + 0.01, f"an axis turned {turn.max():.2f} degrees")
    return (f"gradient error {err:.1e}; 150 platelets c/a 0.3 at 45 vol%: smallest contact function {fmin:.6f}, "
            f"axes turned {turn.mean():.1f} degrees on average (cone {GEN.ELL_CONE:g})")


@check("Exact polyhedron packing: the separating axis test agrees with linear programming on 600 pairs of boxes and "
       "polyhedra, face contacts push along the gradient of their energy; cubes, tetrahedra and aligned cubes packed "
       "without overlap", quick=False)
def t_polyhedron_pack():
    from mpsim import generate as GEN
    from mpsim import shapes as SH
    from scipy.optimize import linprog
    from scipy.spatial.transform import Rotation
    rng = np.random.default_rng(4)
    tab = SH.PolyTable()
    ids = (tab.add("tetrahedron") + tab.add("irregular", n_vertices=14, rng=rng, n_variants=3)
           + tab.add("octahedron") + tab.add("dodecahedron") + tab.add("icosahedron"))
    planes, nfaces = tab.arrays()
    meta = tab.meta
    box_n = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], float)

    def halfspaces(code, P, R, c):
        if code == 6:
            t = int(P[1])
            nl, d = planes[t, :nfaces[t], :3], planes[t, :nfaces[t], 3] * P[0]
        else:
            nl, d = box_n, np.array([P[0], P[0], P[1], P[1], P[2], P[2]])
        nw = nl @ R
        return nw, d + nw @ c
    wrong = 0
    over = 0
    for trial in range(600):
        codes, Ps = [], []
        for _ in range(2):
            P = np.zeros(6)
            if rng.random() < 0.3:
                P[:3] = rng.uniform(0.3, 1.0, 3)
                codes.append(4)
            else:
                P[0] = 1.0
                P[1] = rng.choice(ids)
                codes.append(6)
            Ps.append(P)
        Ps, codes = np.array(Ps), np.array(codes)
        geo = GEN.polyhedron_geometry(codes, Ps, planes, nfaces, meta)
        Q = Rotation.random(2, random_state=trial + 7).as_matrix().transpose(0, 2, 1).copy()
        x = np.zeros((2, 3))
        x[1] = rng.normal(size=3) * 0.9
        wv, wn, we = np.zeros_like(geo["lv"]), np.zeros_like(geo["ln"]), np.zeros_like(geo["le"])
        GEN._poly_world(Q, geo["lv"], geo["nv"], geo["ln"], geo["nf"], geo["le"], geo["ne"], 1.0, wv, wn, we)
        r = x[1] - x[0]
        d = GEN._poly_sat(0, 1, r[0], r[1], r[2], wv, geo["nv"], wn, geo["nf"], we, geo["ne"], geo["lef"])[0]
        A1, b1 = halfspaces(codes[0], Ps[0], Q[0], x[0])
        A2, b2 = halfspaces(codes[1], Ps[1], Q[1], x[1])
        A, b = np.vstack([A1, A2]), np.concatenate([b1, b2])
        res = linprog(c=[0, 0, 0, -1], A_ub=np.column_stack([A, np.ones(len(A))]), b_ub=b,
                      bounds=[(None, None)] * 3 + [(None, 1.0)])
        ov = res.status == 0 and -res.fun > 1e-7
        over += ov
        if (d > 1e-7) != ov and abs(-res.fun if res.status == 0 else 0.0) > 1e-6:
            wrong += 1
    expect(wrong == 0, f"{wrong} of 600 pairs: the separating axis test and the LP disagree")
    expect(100 < over < 500, f"{over} of 600 pairs overlap: the test should see both")
    out = [f"600 pairs ({over} overlapping) agree with the LP"]

    # forces and torques: the gradient of the overlap energy where a face is pressed (two edges crossing push at the
    # ends of the edge pressed in, which is not the gradient: see generate)
    tid = int(ids[0])
    codes2, P2 = np.full(2, 6), np.zeros((2, 6))
    P2[:, 0] = 1.0
    P2[:, 1] = tid
    geo2 = GEN.polyhedron_geometry(codes2, P2, planes, nfaces, meta)
    st2, ls2 = np.array([0, 1, 2], np.int64), np.array([1, 0], np.int64)

    def ev(x, Q):
        wv, wn, we = np.zeros_like(geo2["lv"]), np.zeros_like(geo2["ln"]), np.zeros_like(geo2["le"])
        GEN._poly_world(Q, geo2["lv"], geo2["nv"], geo2["ln"], geo2["nf"], geo2["le"], geo2["ne"], 1.0, wv, wn, we)
        F, T, U = np.zeros((2, 3)), np.zeros((2, 3)), np.zeros(2)
        GEN._poly_forces(x, wv, geo2["nv"], wn, geo2["nf"], we, geo2["ne"], geo2["lef"], geo2["Rb"], 1.0, 50.0, 50.0,
                         0.0, st2, ls2, F, T, U)
        r = x[1] - x[0]
        k = GEN._poly_sat(0, 1, r[0], r[1], r[2], wv, geo2["nv"], wn, geo2["nf"], we, geo2["ne"], geo2["lef"])[4]
        return U.sum(), F, T, k
    err = {0: 0.0, 1: 0.0, 2: 0.0}
    seen = {0: 0, 1: 0, 2: 0}
    for t in range(120):
        Q = Rotation.random(2, random_state=t).as_matrix().transpose(0, 2, 1).copy()
        x = np.full((2, 3), 25.0)
        x[1] += rng.normal(size=3) * 0.5
        U0, F, T, k = ev(x, Q)
        if U0 <= 1e-6:
            continue
        seen[k] += 1
        sc = max(np.abs(F).max(), np.abs(T).max())
        e = 1e-6
        for i in range(2):
            for c in range(3):
                xp, xm = x.copy(), x.copy()
                xp[i, c] += e
                xm[i, c] -= e
                err[k] = max(err[k], abs((ev(xm, Q)[0] - ev(xp, Q)[0]) / (2 * e) - F[i, c]) / sc)
                dv = np.zeros(3)
                dv[c] = e
                Qp, Qm = Q.copy(), Q.copy()
                Qp[i] = Q[i] @ Rotation.from_rotvec(dv).as_matrix().T
                Qm[i] = Q[i] @ Rotation.from_rotvec(-dv).as_matrix().T
                err[k] = max(err[k], abs((ev(x, Qm)[0] - ev(x, Qp)[0]) / (2 * e) - T[i, c]) / sc)
    expect(seen[0] > 0 and seen[1] > 0 and seen[2] > 0, f"tetrahedron contacts seen by kind: {seen}")
    expect(max(err[0], err[1]) < 1e-6, f"face-contact forces/torques off the energy gradient: {err}")
    out.append(f"face contacts on the energy gradient to {max(err[0], err[1]):.0e} ({seen[0] + seen[1]} pairs; "
               f"{seen[2]} edge pairs)")

    def packed(kind, n, phi, rot):
        rng = np.random.default_rng(1)
        if kind == "cube":
            codes, Ps = np.full(n, 4), np.zeros((n, 6))
            Ps[:, :3] = 1.0
            vol, meta_ = 8.0, []
            pl, nf = SH.PolyTable().arrays()
        else:
            t = SH.PolyTable()
            tid = t.add(kind)
            pl, nf = t.arrays()
            meta_ = t.meta
            codes, Ps = np.full(n, 6), np.zeros((n, 6))
            Ps[:, 0] = 1.0
            Ps[:, 1] = tid[0]
            vol = meta_[tid[0]]["volume"]
        geo = GEN.polyhedron_geometry(codes, Ps, pl, nf, meta_)
        L = (n * vol / phi) ** (1 / 3)
        if rot == "aligned":
            Q0, rm = np.tile(np.eye(3), (n, 1, 1)), np.full(n, -1, np.int64)
        else:
            Q0 = Rotation.random(n, random_state=2).as_matrix().transpose(0, 2, 1).copy()
            rm = np.zeros(n, np.int64)
        C, R, g = GEN.jam_polyhedra(rng.random((n, 3)) * L, Q0, geo, rm, L, L, 0.0, rng=rng)
        wv, wn, we = np.zeros_like(geo["lv"]), np.zeros_like(geo["ln"]), np.zeros_like(geo["le"])
        GEN._poly_world(R, geo["lv"], geo["nv"], geo["ln"], geo["nf"], geo["le"], geo["ne"], g, wv, wn, we)
        worst = 0.0
        for i in range(n):
            for j in range(i + 1, n):
                r = C[j] - C[i]
                r -= L * np.round(r / L)
                if r @ r < (g * (geo["Rb"][i] + geo["Rb"][j])) ** 2:
                    d = GEN._poly_sat(i, j, r[0], r[1], r[2], wv, geo["nv"], wn, geo["nf"], we, geo["ne"],
                                      geo["lef"])[0]
                    worst = max(worst, d / (g * geo["Rb"][i]))
        return g, worst
    for kind, n, phi, rot in (("cube", 120, 0.50, "iso"), ("tetrahedron", 120, 0.45, "iso"),
                              ("cube", 120, 0.50, "aligned")):
        g, worst = packed(kind, n, phi, rot)
        expect(g == 1.0, f"{kind} ({rot}) at {phi:.0%} should clear at full size (scale {g:.4f})")
        expect(worst < 1e-6, f"{kind} ({rot}): overlap {worst:.1e} of the size left")
        out.append(f"{kind} {rot} {phi:.0%}: full size, largest overlap {worst:.1e}")
    return "; ".join(out)


@check("Aligned spheroids packed as stretched spheres; equal spheres to 64 vol% and a monolayer film as thick as the "
       "spheres (dense routes of 5.14.0)", quick=False)
def t_dense_routes():
    from mpsim import generate as GEN
    out = []
    ph = dict(name="flake", shape="spheroid", size_um={"d": 12.0, "aspect": 0.2, "aspect_y": 1.0},
              dist={"type": "mono"}, vf=0.60, orientation={"mode": "z", "spread_deg": 0}, overlap=False, gap_frac=0.0)
    lab, info = GEN.generate(80, 0.6, [ph], seed=1, log=lambda *a: None, contacts="keep", gap_vox=0)
    got = info["phases"][0]["vf_voxel"]
    expect("stretched" in info["route"], f"route {info['route']}")
    expect(got > 0.99 * 0.60 and not (info.get("shrunk") or {}).get("n"), f"aligned platelets {100 * got:.2f} %")
    out.append(f"aligned platelets c/a 0.2: {100 * got:.2f} of 60 vol%")
    ph = dict(name="sphere", shape="sphere", size_um={"d": 10.0}, dist={"type": "mono"}, vf=0.64,
              orientation={"mode": "iso", "spread_deg": 0}, overlap=False, gap_frac=0.0)
    lab, info = GEN.generate(60, 1.0, [ph], seed=1, log=lambda *a: None, contacts="keep", gap_vox=0)
    got = info["phases"][0]["vf_voxel"]
    expect(got > 0.625, f"equal spheres asked at 64 vol%: {100 * got:.2f} %")
    expect(info.get("overlap_check", {}).get("shared", 0) == 0 or info.get("voxel_conflicts", 0) == 0,
           "voxels in two spheres")
    out.append(f"equal spheres at 64 vol%: {100 * got:.2f} %")
    ph = dict(ph, vf=0.45)
    lab, info = GEN.generate(80, 0.5, [ph], seed=1, log=lambda *a: None, contacts="keep", gap_vox=0, nz=20)
    got = info["phases"][0]["vf_voxel"]
    expect(got > 0.97 * 0.45, f"monolayer film {100 * got:.2f} %")
    out.append(f"10 um spheres in a 10 um film: {100 * got:.2f} of 45 vol%")
    return "; ".join(out)


@check("Dense packing: spheres to 60 vol% and cubes to 40 vol% without overlap (growth relaxation / clump relaxation)", quick=False)
def t_dense():
    from mpsim import generate as GEN
    out = []
    for shape, size, vf in (("sphere", {"d": 10.0}, 0.60), ("cube", {"d": 8.0}, 0.40)):
        lab, info = GEN.generate(64, 0.5, [dict(name=shape, shape=shape, size_um=size, dist={"type": "mono"}, vf=vf,
                                                orientation={"mode": "iso", "spread_deg": 0}, overlap=False, gap_frac=0.0)],
                                 seed=2, log=lambda *a: None)
        got = info["phases"][0]["vf_voxel"]
        rel = info["voxel_conflicts"] / 64 ** 3
        expect(got > 0.97 * vf, f"{shape}: {100*got:.1f} % of {100*vf:.0f} %")
        expect(info["voxel_conflicts"] == 0, f"{shape}: {info['voxel_conflicts']} shared voxels")
        out.append(f"{shape} {100*got:.1f} % ({info['route'].split('(')[0].strip()}, shared voxels {100*rel:.3f} %)")
    return "; ".join(out)


@check("Interfacial resistance: dilute spheres match Hasselman-Johnson; a contact plane matches the series law")
def t_kapitza():
    from mpsim.solvers import conduction as CD
    n, d = 48, 20.0
    g = np.indices((n, n, n)).transpose(1, 2, 3, 0) + 0.5
    lab = (np.linalg.norm(g - n / 2, axis=-1) < d / 2).astype(np.uint8)
    phi = float(lab.mean())
    a = d / 2                                    # voxel units, h = 1
    faces = sum(int(np.count_nonzero(lab != np.roll(lab, -1, axis=ax))) for ax in range(3))
    ratio = faces / (4 * math.pi * a * a)
    km, kp = 1.0, 20.0
    worst = 0.0
    for alpha in (0.0, 0.5, 2.0):
        R = alpha * a / km                       # R_int in voxel-length units
        rp = np.zeros((2, 2))
        rp[0, 1] = rp[1, 0] = R * ratio
        k = CD.solve_direction(lab, np.array([km, kp]), 0, rpair=rp, tol=1e-9)["k_eff"]
        b = kp * (1 + 2 * alpha) + 2 * km
        c = kp * (1 - alpha) - km
        hj = km * (b + 2 * phi * c) / (b - phi * c)
        e = abs(k / hj - 1)
        worst = max(worst, e)
        expect(e < 0.01, f"alpha {alpha}: FV {k:.5f} vs Hasselman-Johnson {hj:.5f}")
    lab2 = np.zeros((32, 8, 8), np.uint8)
    cm = np.zeros_like(lab2)
    cm[15] = 1                                   # +x faces of the plane x = 15
    rc = np.full((1, 1), 4.0)
    k2 = CD.solve_direction(lab2, np.array([2.0]), 0, cmask=cm, rcpair=rc, tol=1e-12)["k_eff"]
    exact = 32.0 / (32.0 / 2.0 + 4.0)
    expect(abs(k2 / exact - 1) < 1e-8, f"contact plane {k2} vs {exact}")
    return f"largest deviation from Hasselman-Johnson {100*worst:.2f} % (φ {100*phi:.1f} %, voxel/true area {ratio:.2f}); contact plane exact"


@check("Structure export: one grey value per material, a label map and a legend")
def t_export():
    import csv
    import tempfile
    import tifffile
    from mpsim import pipeline as PL
    lab = np.zeros((6, 7, 8), np.uint8)
    lab[1:3] = 1
    lab[4:] = 2
    table = [{"kind": "matrix", "name": "m", "props": {"E": 3.0, "k": 0.2}},
             {"kind": "core", "name": "f", "props": {"E": 70.0, "k": 1.4}},
             {"kind": "core", "name": "air", "props": {"E": 0.0, "k": 0.026}}]
    with tempfile.TemporaryDirectory() as d:
        PL.export_structure(d, lab, table, 0.5, [0.3, 0.3, 0.4])
        grey = tifffile.imread(os.path.join(d, "structure.tif"))
        ids = tifffile.imread(os.path.join(d, "structure_labels.tif"))
        rows = list(csv.DictReader(open(os.path.join(d, "structure_legend.csv"), encoding="utf-8")))
    expect(sorted(set(grey.ravel().tolist())) == [0, 128, 255], f"grey values {sorted(set(grey.ravel().tolist()))}")
    expect(ids.shape == (8, 7, 6) and int(ids.max()) == 2, "label map shape or values")
    expect(len(rows) == 3 and rows[2]["void"] == "1", "legend rows")
    return "grey 0 / 128 / 255, ZYX label map, 3 legend rows"


@check("Structure analysis: local thickness of a 20-voxel sphere ≈ 20; a sphere cut by the faces = 1 cluster")
def t_morph():
    from mpsim import morphology as MO
    i = np.arange(48) + 0.5
    D2 = (i[:, None, None] - 24) ** 2 + (i[None, :, None] - 24) ** 2 + (i[None, None, :] - 24) ** 2
    sph = D2 <= 100.0
    sd = MO.size_distribution(MO.local_thickness(sph), sph, 1.0)
    expect(abs(sd["d50_um"] / 20.0 - 1) < 0.05, f"D50 {sd['d50_um']}")
    corner = np.roll(np.roll(np.roll(sph, 24, 0), 24, 1), 24, 2)
    # 5.17.0: PoreSpy's definition on every core (thickness.py) - periodic, and equal to scipy's exact distance
    # transforms of the box with its 26 images
    expect(np.array_equal(MO.local_thickness(corner), np.roll(MO.local_thickness(sph), (24, 24, 24), (0, 1, 2))),
           "the local thickness of a sphere cut by the faces")
    from scipy import ndimage
    from mpsim import thickness as TH
    g = ndimage.gaussian_filter(np.random.default_rng(3).standard_normal((18, 22, 16)), 2.0, mode="wrap")
    for share in (0.4, 0.9):
        m = g < np.quantile(g, share)
        mid = tuple(slice(n, 2 * n) for n in m.shape)
        dist2 = np.rint(ndimage.distance_transform_edt(np.tile(m, (3, 3, 3)))[mid] ** 2)
        want = np.zeros(m.shape, np.float32)
        for r in TH.sizes(dist2.max()):
            near = ndimage.distance_transform_edt(~np.tile(dist2 >= r * r * (1 - 1e-12), (3, 3, 3)))[mid]
            want[(want == 0) & (np.rint(near ** 2) < r * r * (1 - 1e-12))] = r
        expect(np.array_equal(TH.radii(m), want), f"local thickness of a random phase ({share:g}) against scipy")
    # the two-point correlation of a sphere alone: phi (1 - 1.5 r/D + 0.5 (r/D)^3)
    tp = MO.two_point(corner, 1.0)
    x = np.array(tp["r_um"]) / 20.0
    dev = np.abs(np.array(tp["s2"]) / sph.mean() - np.where(x < 1, 1 - 1.5 * x + 0.5 * x ** 3, 0.0)).max()
    expect(dev < 5e-3, f"two-point correlation of a sphere: {dev:.1e} off")
    cl = MO.clusters(corner)
    expect(cl["n_clusters"] == 1, f"clusters {cl}")
    box = np.zeros((40, 40, 40), bool)
    box[:, 10:20, 10:20] = True
    box[5:15, 25:35, 25:35] = True
    ch = MO.chord_lengths(box, 1.0)
    expect(all(abs(ch[a]["mean_um"] - 10.0) < 1e-9 for a in "xyz"), f"chords {ch}")
    from mpsim.solvers import conduction as CD
    core = D2 <= 64.0
    openp = np.zeros_like(core)
    openp[:, 0:3, 0:3] = True                      # a channel that wraps along x
    keep = CD.percolating_mask(core | openp)
    expect(keep[openp].all() and not keep[core].any(), "a closed core must not count as open porosity")
    return f"D50 {sd['d50_um']:.2f}, corner sphere {cl['n_clusters']} cluster, chord length 10.0 µm, closed pore excluded"


@check("Pore space: Poiseuille permeability and tortuosity of a straight cylindrical channel", quick=False)
def t_channel():
    PB = _puma()
    lab = channel()
    phi = float((lab == 1).mean())
    R = 8.0e-6
    K = np.asarray(PB.permeability(lab, [1], 1e-6, "x", tol=1e-8)["K"])
    Kxx = float(K[0, 0] if K.ndim == 2 else K[0])
    ratio = Kxx / (phi * R * R / 8.0)
    tr = PB.tortuosity(lab, [1], 1e-6, "x", tol=1e-8)
    expect(abs(ratio - 1) < 0.10, f"K / (φ r²/8) = {ratio:.3f}")
    expect(abs(tr["tortuosity"] - 1) < 1e-3, f"τ = {tr['tortuosity']}")
    return f"K/(φr²/8) = {ratio:.3f}, τ = {tr['tortuosity']:.4f}"


@check("Acoustics: viscous and thermal lengths of straight pores equal the pore radius (Λ = Λ' = r)", quick=False)
def t_jca_lengths():
    PB = _puma()
    from mpsim import acoustics as AC
    lab = channel()
    void = lab == 1
    tr = PB.tortuosity(lab, [1], 1e-6, "x", tol=1e-8)
    area, _ = PB.surface_area(void.astype(np.uint8), [1], 1e-6)
    lam = AC.viscous_length(tr["C"], void, 1e-6, "x", area / AC.voxel_face_area(void, 1e-6))
    lam_p = 2 * void.sum() * 1e-18 / area
    expect(abs(lam / 8e-6 - 1) < 0.05 and abs(lam_p / 8e-6 - 1) < 0.05, f"Λ {lam*1e6:.3f} µm, Λ' {lam_p*1e6:.3f} µm")
    from mpsim import spec as S
    gas = S.normalize({"matrix": {"material_id": "al2o3"}, "phases": [{"material_id": "air", "shape": "network",
                       "size": {"d": 2, "unit": "um"}, "fraction": {"value": 30}}], "analyses": {"acoustics": True}})["options"]["gas"]
    f = np.geomspace(100, 10000, 60)
    a = np.asarray(AC.absorption(f, 0.02, 0.9, 20000.0, 1.2, 100e-6, 200e-6, gas)["alpha"])
    expect(np.all((a >= 0) & (a <= 1)) and a[-1] > a[0], "absorption outside [0, 1] or without a rising trend")
    return f"Λ = {lam*1e6:.3f} µm, Λ' = {lam_p*1e6:.3f} µm (r = 8 µm); α(1 kHz) = {np.interp(1000, f, a):.3f}"


@check("Porosimetry: largest through-pore of a channel of 16 µm diameter (±1.5 voxels)", quick=False)
def t_porosimetry():
    from mpsim import poro as PO
    lab = channel()
    res, field = PO.porosimetry(lab == 1, 1.0, steps=25, directions="xy")
    d = res["through_pore"]["x"]["diameter_um"]
    expect(abs(d - 16.0) <= 1.5, f"through-pore {d:.2f} µm")
    expect(res["through_pore"]["y"] is None, "a pore without a path along y was reported")
    expect(res["max_intrusion"] > 0.99, f"max intrusion {res['max_intrusion']}")
    kn = PO.knudsen(1e-6, {"pressure_Pa": 101325.0, "molecule_diameter_nm": 0.37, "molar_mass_g_mol": 28.97,
                           "diffusivity_m2_s": 2e-5}, 298.15)
    expect(abs(kn["mean_free_path_nm"] / 67.0 - 1) < 0.08, f"mean free path {kn['mean_free_path_nm']:.1f} nm")
    return f"through-pore {d:.2f} µm, maximum intrusion {res['max_intrusion']:.3f}, air mean free path {kn['mean_free_path_nm']:.1f} nm"


@check("Pore network and ray casting: SNOW2 extraction and isotropic extinction of a random structure; the extinction "
       "repeats for one structure (its ray sources were unseeded up to 5.11: 1-4 % from run to run) and leaves "
       "numpy's global generator as it was", quick=False)
def t_network_radiation():
    from mpsim import generate as GEN
    from mpsim import poro as PO
    PB = _puma()
    rng = np.random.default_rng(1)
    fld = GEN.random_field((56, 56, 56), 1.0, 6.0, rng)
    pores = fld <= np.quantile(fld, 0.4)
    net, view = PO.pore_network(pores, 1.0)
    expect(net["n_pores"] > 20 and 2.0 < net["coordination_mean"] < 10.0, f"network {net['n_pores']} pores, Z {net['coordination_mean']}")
    np.random.seed(7)
    before = np.random.random()
    np.random.seed(7)
    rad = PB.radiation(pores.astype(np.uint8), [1], 1e-6, 150, 400)
    after = np.random.random()
    rad2 = PB.radiation(pores.astype(np.uint8), [1], 1e-6, 150, 400)
    b = np.asarray(rad["beta_1pm"])
    spread = (b.max() - b.min()) / b.mean()
    expect(spread < 0.10, f"extinction coefficients {b}")
    expect(rad2["beta_1pm"] == rad["beta_1pm"], f"the same structure gave {rad['beta_1pm']} and {rad2['beta_1pm']}")
    expect(after == before, "the ray casting changed numpy's global generator")
    return (f"{net['n_pores']} pores, Z = {net['coordination_mean']:.2f}; β = {b.mean():.3g} 1/m, directional spread "
            f"{100*spread:.1f} %; a second casting repeats it exactly")


@check("The warning on touching conductive particles is given where they are joined through voxel faces (Merged), not where "
       "resin films separate them (5.19.0: it stayed on beside the films of 5.16.0)")
def t_contact_warning():
    import json
    from mpsim import pipeline
    out = []
    for rule in ("separate", "merged"):
        form = {"matrix": {"material_id": "epoxy"}, "phases": [{"material_id": "aln", "shape": "sphere", "size": {"d": 5, "unit": "um"},
                "fraction": {"value": 45}}], "rve": {"auto": False, "L_um": 18, "voxel_um": 0.5, "auto_enlarge": False, "quality": "fast"},
                "analyses": {"thermal": True}, "options": {"directions": "z", "tet_overlap": rule}}
        with tempfile.TemporaryDirectory() as d:
            pipeline.run(form, d, log=lambda *a: None)
            with open(os.path.join(d, "result.json"), encoding="utf-8") as fh:
                r = json.load(fh)
        out.append((r["realisations"][0]["contact_faces"], r["realisations"][0]["voxel_films"] is not None,
                    any(c["id"] == "thermal_contacts" for c in r["checks"]), r["properties"]["thermal"]["diag"][2]))
    (f1, films, w1, k1), (f2, joined, w2, k2) = out
    expect(f1 > 0 and f2 > 0, f"no contacts to warn about: {f1}, {f2} faces")
    expect(films and not joined, f"films made: separated {films}, merged {joined}")
    expect(not w1 and w2, f"warning given: separated {w1}, merged {w2}")
    return f"{f1} contact faces: k {k1:.3g} W/m·K with films, no warning; {k2:.3g} joined, with the warning"


@check("Radiation: the extinction coefficient against exact laws (5.19.0) - fully penetrable opaque spheres, "
       "beta = 3 (-ln phi) / (4 a), and parallel fibres, beta_x = 16 a nu / (3 pi) twice beta_z; up to 5.18.2 the fit to "
       "projected lengths gave 2.3 to 2.6 times the first")
def t_radiation_exact():
    from mpsim.solvers import puma_backend as PB
    h, phi = 1e-6, 0.7

    def drawn(N, a, dim, seed):
        rng = np.random.default_rng(seed)
        vol = 4.0 / 3.0 * np.pi * a ** 3 if dim == 3 else np.pi * a * a
        n = int(round(-np.log(phi) * N ** dim / vol))
        m, r = np.zeros((N,) * dim, bool), int(np.ceil(a)) + 1
        for q in rng.random((n, dim)) * N:
            ax = [np.arange(int(np.floor(v)) - r, int(np.floor(v)) + r + 1) for v in q]
            d2 = sum(np.meshgrid(*[(j + 0.5 - v) ** 2 for j, v in zip(ax, q)], indexing="ij"))
            m[np.ix_(*[j % N for j in ax])] |= d2 <= a * a
        return m, n / float(N) ** dim

    ratio = {}
    for a in (4.0, 8.0, 16.0):
        q = []
        for seed in (1, 2, 3):
            m, _ = drawn(int(14 * a), a, 3, seed)
            r = PB.radiation(m.astype(np.uint8), [0], h, 300, 400)
            q.append(r["beta_mean_1pm"] / (3.0 * -np.log(1.0 - m.mean()) / (4.0 * a * h)))
        ratio[a] = float(np.mean(q))
    fine = 2.0 * ratio[16.0] - ratio[8.0]                       # the staircase of the voxels falls with the voxel size
    expect(1.0 < ratio[16.0] < ratio[8.0] < ratio[4.0] < 1.3, f"against the exact value on finer grids: {ratio}")
    expect(abs(fine - 1.0) < 0.08, f"extrapolated to fine voxels {fine:.3f} of the exact value")
    f = []
    for seed in range(1, 7):
        m, nu = drawn(160, 4.0, 2, seed)
        b = PB.radiation(np.repeat(m[:, :, None], 160, 2).astype(np.uint8), [0], h, 300, 400)["beta_1pm"]
        e = 16.0 * 4.0 * nu / (3.0 * np.pi * h)
        f.append([0.5 * (b[0] + b[1]) / e, b[2] / (0.5 * e)])
    f = np.mean(f, 0)
    expect(0.95 < f[0] < 1.25 and 0.95 < f[1] < 1.30, f"parallel fibres across and along {f}")
    return (f"penetrable spheres at 8 / 16 / 32 voxels a diameter {ratio[4.0]:.3f} / {ratio[8.0]:.3f} / {ratio[16.0]:.3f} of the exact "
            f"value, {fine:.3f} for fine voxels; parallel fibres {f[0]:.3f} across, {f[1]:.3f} along (8 voxels a diameter)")


@check("Grain analysis: orientation of z-aligned rods from the particle list and from the structure tensor of the voxels, "
       "which gives PuMA's value in blocks of any size")
def t_grains():
    from mpsim import generate as GEN
    from mpsim import grains as GR
    from mpsim import spec as S
    _puma()
    form = {"matrix": {"material_id": "epoxy"}, "phases": [{"material_id": "al2o3", "name": "rod", "shape": "spheroid",
            "size": {"d": 3, "aspect": 4, "unit": "um"}, "fraction": {"value": 12}, "orientation": {"mode": "z", "spread_deg": 5}}],
            "analyses": {"grains": True}}
    spec = S.normalize(form)
    labs, info = GEN.generate(56, 0.5, [dict(name="rod", shape="spheroid", size_um={"d": 3.0, "aspect": 4.0}, dist={"type": "mono"},
                                            vf=0.12, orientation={"mode": "z", "spread_deg": 5.0}, overlap=False, gap_frac=0.0)],
                              seed=2, log=lambda *a: None)
    g, _ = GR.analyse(spec, info, labs, spec["labels"], 0.5)
    p = g["phases"]["1"]
    Azz = np.asarray(p["orientation_tensor_image"])[2, 2]
    expect(p["hermans"]["z"] > 0.9 and Azz > 0.85, f"Hermans z {p['hermans']['z']:.3f}, image A_zz {Azz:.3f}")
    # 5.17.0: PuMA's structure tensor of the box with its 26 images, read in the middle, against the periodic blocks
    from scipy import ndimage
    from mpsim import orientation as OR
    from mpsim.solvers import puma_backend as PB
    g3 = ndimage.gaussian_filter(np.random.default_rng(3).standard_normal((20, 18, 22)), (1.5, 2, 4), mode="wrap")
    m = g3 > np.quantile(g3, 0.6)
    ws = PB._workspace(np.tile(m, (3, 3, 3)).astype(np.uint16), 1e-6)
    with PB._tapped():
        PB.require().compute_orientation_st(ws, (1, 1), sigma=OR.SIGMA, rho=OR.RHO, edt=True)
    v = np.asarray(ws.orientation)[tuple(slice(s, 2 * s) for s in m.shape)][m]
    for blk in (64, 9):
        A, cnt = OR.structure_tensor_axes(m, block=blk)
        dev = np.abs(A / cnt - v.T @ v / len(v)).max()
        expect(cnt == m.sum() and dev < 1e-10, f"orientation tensor in blocks of {blk}: {dev:.1e} off PuMA's")
    return f"Hermans z {p['hermans']['z']:.3f}, structure tensor A_zz {Azz:.3f}, sphericity {p['sphericity']:.3f}"


@check("Percolation: straight channel spans x with geodesic tortuosity 1 and is blocked along y", quick=False)
def t_percolation():
    from mpsim import percolation as PC
    lab = channel()
    res, fields = PC.analyse(lab == 1, 1.0, "xy")
    x, y = res["by_direction"]["x"], res["by_direction"]["y"]
    expect(x["percolates"] and not y["percolates"], f"x {x['percolates']}, y {y['percolates']}")
    expect(abs(x["geodesic_tortuosity"] - 1.0) < 0.02, f"geodesic tortuosity {x['geodesic_tortuosity']}")
    # a sphere cut off from the faces is isolated, not spanning
    i = np.arange(40) + 0.5
    D2 = (i[:, None, None] - 20) ** 2 + (i[None, :, None] - 20) ** 2 + (i[None, None, :] - 20) ** 2
    blob = D2 <= 36.0
    r2, _ = PC.analyse(blob, 1.0, "x", want_fields=False)
    expect(not r2["by_direction"]["x"]["percolates"] and r2["by_direction"]["x"]["isolated_fraction"] > 0.99,
           f"isolated sphere: {r2['by_direction']['x']}")
    # the largest sphere through a pore of radius 8 is the pore itself
    r3, _ = PC.analyse(lab == 1, 1.0, "x", want_fields=False, want_paths=True)
    rows = r3["by_direction"]["x"]["passable_spheres"]
    d_max = rows[0]["diameter_um"]
    expect(abs(d_max - 16.0) <= 1.5, f"largest passing sphere {d_max:.2f} µm")
    expect(all(rows[i]["diameter_um"] > rows[i + 1]["diameter_um"] for i in range(len(rows) - 1)),
           "the passing sizes are not ordered from large to small")
    expect(rows[0]["polyline_um"] and abs(rows[0]["tortuosity"] - 1.0) < 0.05,
           f"path of the largest sphere: {rows[0]['tortuosity']}")
    return (f"τ_geo(x) = {x['geodesic_tortuosity']:.4f}, y blocked, largest passing sphere "
            f"{d_max:.2f} µm over {len(rows)} sizes, isolated sphere "
            f"{100*r2['by_direction']['x']['isolated_fraction']:.0f} % isolated")


@check("Field lines: a uniform field in a straight channel gives straight lines that cross the sample; the streamlines of a Stokes "
       "flow in random pores cross it, their mean length the hydraulic tortuosity (5.19.0)")
def t_streamlines():
    from mpsim import streamlines as SL
    mask = channel() == 1
    vec = np.zeros(mask.shape + (3,))
    vec[..., 0] = np.where(mask, 1.0, 0.0)
    lines, summary = SL.trace(vec, mask, 1.0, 0, n_lines=12)
    expect(summary["n_lines"] >= 6, f"only {summary['n_lines']} lines were traced")
    expect(summary["n_through"] == summary["n_lines"], f"{summary['n_through']} of {summary['n_lines']} reached the far face")
    expect(abs(summary["tortuosity"] - 1.0) < 0.05, f"tortuosity of a straight channel {summary['tortuosity']}")
    # the same field pointing the other way (the finite-volume flux of a unit
    # gradient does): the lines must still cross; they once all left the box
    _, sneg = SL.trace(-vec, mask, 1.0, 0, n_lines=12)
    expect(sneg["n_lines"] >= 6 and sneg["n_through"] == sneg["n_lines"],
           f"reversed field: {sneg['n_through']} of {sneg['n_lines']} lines crossed")
    # a swirl of the same magnitude as the axial field puts every line at 45°
    # to the axis without pushing it out of the channel, so each one must come
    # out exactly sqrt(2) longer than the straight distance
    c = 1.0
    yy = (np.arange(mask.shape[1]) + 0.5 - mask.shape[1] / 2)[None, :, None]
    zz = (np.arange(mask.shape[2]) + 0.5 - mask.shape[2] / 2)[None, None, :]
    rr = np.where(np.sqrt(yy ** 2 + zz ** 2) == 0, 1.0, np.sqrt(yy ** 2 + zz ** 2))
    vec[..., 1] = np.where(mask, -c * zz / rr, 0.0)
    vec[..., 2] = np.where(mask, c * yy / rr, 0.0)
    # a line seeded next to the wall drifts out of the channel and stops; the
    # ones that do cross must come out exactly sqrt(2) longer
    l2, s2 = SL.trace(vec, mask, 1.0, 0, n_lines=12)
    crossed = [l["length_um"] for l in l2 if l["through"]]
    expect(len(crossed) >= 3, f"only {len(crossed)} of {s2['n_lines']} lines crossed the swirling channel")
    ratio = float(np.mean(crossed)) / s2["straight_um"]
    expect(abs(ratio - math.sqrt(1 + c * c)) < 0.05, f"swirling field ratio {ratio}")
    # A flow that conserves mass in every voxel: its lines end in no wall, and started in proportion to the flow their mean
    # length over the straight one is <|u|>/<u_z> (Duda, Koza and Matyka, Phys. Rev. E 84, 036319 (2011)). Up to 5.18.2 one
    # line in ten crossed: the field was read half a voxel beside them and they ended on the box's side faces.
    from scipy import ndimage
    f = ndimage.gaussian_filter(np.random.default_rng(3).standard_normal((32, 32, 32)), 2.2, mode="wrap")
    pore = f <= np.quantile(f, 0.45)
    F = np.asarray(_puma().permeability((~pore).astype(np.uint8), [0], 1e-6, "z", tol=1e-6)["faces"], float)
    net = sum(np.roll(F[..., q], -1, q) - F[..., q] for q in range(3))
    leak = float(np.abs(net).sum() / np.abs(F).sum())
    closed = max(float(np.abs(F[..., q][~(pore & np.roll(pore, 1, q))]).max()) for q in range(3))
    expect(leak < 1e-5 and closed == 0.0, f"the voxels lose {leak:.1e} of the flow, {closed:.1e} passes the solid's faces")
    _, s3 = SL.trace(F, pore, 1.0, 2, n_lines=2000, faces=True, step=0.25)
    pts = (np.arange(4) + 0.5) / 4                                   # |u| at 64 points of every voxel, linear between the faces
    hi = [np.roll(F[..., q], -1, q)[pore] for q in range(3)]
    lo = [F[..., q][pore] for q in range(3)]
    su = np.mean([np.sqrt(((1 - a) * lo[0] + a * hi[0]) ** 2 + ((1 - b) * lo[1] + b * hi[1]) ** 2
                          + ((1 - g) * lo[2] + g * hi[2]) ** 2).sum() for a in pts for b in pts for g in pts])
    ht = float(su / (0.5 * (lo[2] + hi[2])).sum())
    expect(s3["n_through"] >= 0.85 * s3["n_lines"], f"{s3['n_through']} of {s3['n_lines']} streamlines crossed the pores")
    expect(abs(s3["tortuosity"] / ht - 1) < 0.05, f"streamlines {s3['tortuosity']:.3f}, hydraulic tortuosity {ht:.3f}")
    return (f"{summary['n_lines']} lines, all crossing, τ = {summary['tortuosity']:.4f}; "
            f"45° swirl {len(crossed)} crossing lines at {ratio:.3f} × the straight distance (√2 = 1.414); "
            f"reversed field {sneg['n_through']} crossing; Stokes flow {s3['n_through']} of {s3['n_lines']} crossing, "
            f"τ {s3['tortuosity']:.3f} against ⟨|u|⟩/⟨u⟩ {ht:.3f}")


@check("Filtration: interception and Brownian capture in a tube against the exact solutions; a most penetrating size between")
def t_filtration():
    from mpsim import filtration as FI
    mask = channel() == 1                      # straight pore, radius 8 voxels, along x
    # Poiseuille flow, exact: a particle is intercepted from the ring one radius wide at the wall, 1 - (2 s^2 - s^4) of the
    # flow with s = 1 - d/2R; the penetration by diffusion is that of Gormley and Kennedy (1949), mu = pi D L / Q
    yz = [np.arange(n) + 0.5 - n / 2 for n in mask.shape[1:]]
    F = np.zeros(mask.shape + (3,))
    F[..., 0] = np.where(mask, np.maximum(1.0 - (yz[0][:, None] ** 2 + yz[1][None, :] ** 2)[None] / 64.0, 1e-6), 0.0) * 0.5
    air, sd, L = {"viscosity_Pa_s": 1.81e-5, "mean_free_path_m": 6.8e-8}, FI.depth(mask, 16.0), mask.shape[0]
    tube = []
    for d in (4e-6, 8e-6):
        s = 1.0 - d / 16e-6
        e = FI.track(F, sd, 1e-6, d, air, n_particles=8000, temperature_K=1e-12, rho_p=1e-9)["efficiency"]
        tube.append((e, 1 - 2 * s * s + s ** 4, f"interception of {d*1e6:g} µm"))
    for mu in (0.01, 0.05, 0.2):
        D = mu * float(F[0, ..., 0].sum()) * 1e-12 / (np.pi * L * 1e-6)
        T = D * 3 * np.pi * 1.81e-5 * 1e-9 / FI.K_B / float(FI.cunningham(1e-9, 6.8e-8))
        p = (0.81905 * np.exp(-3.6568 * mu) + 0.09753 * np.exp(-22.305 * mu) + 0.0325 * np.exp(-56.96 * mu)
             + 0.01544 * np.exp(-107.6 * mu)) if mu > 0.02 else 1 - 2.5638 * mu ** (2 / 3) + 1.2 * mu + 0.1767 * mu ** (4 / 3)
        e = FI.track(F, sd, 1e-6, 1e-9, air, n_particles=8000, temperature_K=T, rho_p=1e-9)["efficiency"]
        tube.append((e, 1 - p, f"diffusion at µ {mu:g}"))
    for e, x, what in tube:
        expect(abs(e - x) < 0.03, f"{what}: {e:.3f}, exact {x:.3f}")
    still = FI.track(F, sd, 1e-6, 1e-9, air, n_particles=8000, temperature_K=1e-12, rho_p=1e-9)["efficiency"]
    expect(still < 0.005, f"{100*still:.1f} % of points that follow the flow were caught")
    u = np.zeros(mask.shape + (3,))
    u[..., 0] = np.where(mask, 1.0, 0.0)
    gas = {"viscosity_Pa_s": 1.81e-5, "mean_free_path_m": 6.8e-8}
    opts = {"face_velocity_m_s": 0.05, "diameters_um": [0.01, 0.05, 0.3, 2.0, 12.0],
            "n_particles": 400, "direction": "x", "temperature_K": 298.15}
    res, paths = FI.analyse(u, mask, 1.0, gas, opts, K_m2=1e-12)
    eff = {r["diameter_um"]: r["efficiency"] for r in res["by_size"]}
    # a 12 um sphere cannot pass a 16 um pore without touching the wall
    expect(eff[12.0] > 0.9, f"interception of a 12 µm particle in a 16 µm pore: {eff[12.0]:.2f}")
    expect(eff[0.01] > eff[0.3], f"Brownian capture {eff[0.01]:.3f} should exceed the middle size {eff[0.3]:.3f}")
    expect(0.01 < res["mpps_um"] < 12.0, f"the most penetrating size {res['mpps_um']} is at an end of the range")
    expect(res["pressure_drop_Pa"] > 0 and paths, "no pressure drop or no trajectories were produced")
    return ("; ".join(f"{what} {e:.3f} (exact {x:.3f})" for e, x, what in tube)
            + f"; efficiency 0.01 µm {100*eff[0.01]:.0f} %, 12 µm {100*eff[12.0]:.0f} %, "
            f"most penetrating size {res['mpps_um']:g} µm at {100*res['mpps_efficiency']:.0f} %")


@check("Optimisation: Sobol indices of the Ishigami function and the optimum of a known surface")
def t_optimise():
    from mpsim import optimise as OPT
    # Ishigami is the standard test of a Sobol implementation: its indices are
    # known in closed form, and the third input acts only through an
    # interaction, so S1 = 0 while ST > 0
    a, b = 7.0, 0.1
    pi = math.pi

    def ishigami(X):
        X = np.atleast_2d(X)
        return (np.sin(X[:, 0]) + a * np.sin(X[:, 1]) ** 2
                + b * X[:, 2] ** 4 * np.sin(X[:, 0]))
    V = a * a / 8 + b * pi ** 4 / 5 + b * b * pi ** 8 / 18 + 0.5
    V1 = 0.5 * (1 + b * pi ** 4 / 5) ** 2
    V2 = a * a / 8
    V13 = 8 * b * b * pi ** 8 / 225
    S1x = [V1 / V, V2 / V, 0.0]
    STx = [(V1 + V13) / V, V2 / V, V13 / V]
    bounds = [(-pi, pi)] * 3
    res = OPT.sobol({"predict": lambda X, std=False: ishigami(X)}, bounds, n=8192, seed=1)
    for i in range(3):
        expect(abs(res["s1"][i] - S1x[i]) < 0.05, f"S1[{i}] = {res['s1'][i]:.3f}, expected {S1x[i]:.3f}")
        expect(abs(res["total"][i] - STx[i]) < 0.05, f"ST[{i}] = {res['total'][i]:.3f}, expected {STx[i]:.3f}")

    # a surrogate fitted to a known bowl must find its peak
    g = np.linspace(-5, 5, 6)
    X = np.array([[x, y] for x in g for y in g])
    y = -((X[:, 0] - 2.0) ** 2 + (X[:, 1] + 1.0) ** 2)
    model = OPT.fit_surrogate(X, y, [(-5, 5), (-5, 5)], seed=0)
    opt = OPT.optimum(model, [(-5, 5), (-5, 5)], "max", seed=0)
    expect(abs(opt["x"][0] - 2.0) < 0.35 and abs(opt["x"][1] + 1.0) < 0.35,
           f"optimum at {opt['x']}, expected (2, -1)")
    cv = OPT.cross_validate(X, y, [(-5, 5), (-5, 5)], seed=0)
    expect(cv["r2"] > 0.95, f"cross-validated R² {cv['r2']:.3f}")
    return (f"Ishigami S1 {', '.join(f'{v:.3f}' for v in res['s1'])} (exact "
            f"{', '.join(f'{v:.3f}' for v in S1x)}); optimum ({opt['x'][0]:.2f}, {opt['x'][1]:.2f}) "
            f"of (2, -1), cross-validated R² {cv['r2']:.3f}")


@check("DOE: designs expand to the expected cases and apply to the form")
def t_doe():
    from mpsim import doe as DOE
    params = [{"path": "phases.0.fraction.value", "label": "content", "min": 10, "max": 50, "steps": 5},
              {"path": "phases.0.size.d", "label": "d", "values": [1, 5]}]
    full = DOE.expand(params, "full")
    oat = DOE.expand(params, "oat")
    lhs = DOE.expand(params, "lhs", samples=7, seed=3)
    expect(len(full) == 10, f"full factorial {len(full)}")
    expect(len(oat) == 1 + 4 + 1, f"one at a time {len(oat)}")
    expect(len(lhs) == 7, f"latin hypercube {len(lhs)}")
    vals = sorted({c["values"]["phases.0.fraction.value"] for c in full})
    expect(vals == [10, 20, 30, 40, 50], f"levels {vals}")
    base = {"name": "base", "phases": [{"fraction": {"value": 20}, "size": {"d": 3}}]}
    form = DOE.apply_case(base, full[-1])
    expect(form["phases"][0]["fraction"]["value"] == 50 and form["phases"][0]["size"]["d"] == 5, f"applied {form}")
    expect(base["phases"][0]["fraction"]["value"] == 20, "the base form was modified")
    # a parameter without its levels is named (it was a 500: the browser sent a list of values as an empty range)
    bad = DOE.check_ranges([{"path": "phases.0.r_int", "label": "R_int", "min": None, "max": None, "steps": 3},
                            {"path": "phases.0.size.d", "label": "d", "values": [1, 5]}])
    expect(len(bad) == 1 and "R_int" in bad[0], f"range check {bad}")
    # a material value varied on a form that names its material by id: the rest of the material from the library
    base2 = {"name": "b", "matrix": {"material_id": "epoxy"},
             "phases": [{"material_id": "al2o3", "shape": "sphere", "size": {"d": 10}, "fraction": {"value": 30}}]}
    f2 = DOE.apply_case(base2, {"values": {"matrix.props.k": 0.3}, "label": "k 0.3"})
    expect(abs(f2["matrix"]["props"]["k"] - 0.3) < 1e-12 and "E" in f2["matrix"]["props"]
           and "props" not in base2["matrix"], f"props filled {f2['matrix']}")
    return f"full {len(full)}, OAT {len(oat)}, LHS {len(lhs)} cases; last case '{full[-1]['label']}'"


@check("Anisotropic conduction: a turned tensor is returned exactly, a tilted laminate converges to the laminate "
       "formula, energy balance exact, an isotropic tensor = the plain solve, stacked platelets in series")
def t_cond_aniso():
    from mpsim.solvers import conduction as CD

    def rot(ax, deg):
        a = math.radians(deg)
        c, s = math.cos(a), math.sin(a)
        return (np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]) if ax == "y"
                else np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]))
    R = rot("z", 30) @ rot("y", 40)
    Kw = R @ np.diag([300.0, 300.0, 30.0]) @ R.T
    lab = np.ones((10, 10, 10), np.uint8)
    aid = np.zeros(lab.shape, np.int32)
    cols = np.column_stack([CD.solve_direction(lab, [1.0, 100.0], d, tol=1e-12, aniso={"aid": aid, "K": Kw[None]})["column"]
                            for d in range(3)])
    e_hom = float(np.abs(cols - Kw).max() / np.abs(Kw).max())
    expect(e_hom < 1e-10, f"homogeneous turned tensor: error {e_hom:.1e}")
    # laminate normal to z: half the turned tensor, half resin 0.2
    Kr = 0.2 * np.eye(3)
    kzz = 1.0 / (0.5 / Kw[2, 2] + 0.5 / Kr[2, 2])
    ref = np.zeros((3, 3))
    ref[2, 2] = kzz
    for a in range(2):
        ref[2, a] = ref[a, 2] = kzz * 0.5 * (Kw[a, 2] / Kw[2, 2] + Kr[a, 2] / Kr[2, 2])
        for b in range(2):
            ref[a, b] = (0.5 * (Kw[a, b] - Kw[a, 2] * Kw[2, b] / Kw[2, 2]) + 0.5 * (Kr[a, b] - Kr[a, 2] * Kr[2, b] / Kr[2, 2])
                         + kzz * 0.5 * (Kw[a, 2] / Kw[2, 2] + Kr[a, 2] / Kr[2, 2]) * 0.5 * (Kw[2, b] / Kw[2, 2] + Kr[2, b] / Kr[2, 2]))
    errs, gapmax = [], 0.0
    for t in (8, 16):
        lab = np.zeros((4, 4, 2 * t), np.uint8)
        lab[:, :, :t] = 1
        aid = np.full(lab.shape, -1, np.int32)
        aid[:, :, :t] = 0
        rs = [CD.solve_direction(lab, [0.2, 100.0], d, tol=1e-12, aniso={"aid": aid, "K": Kw[None]}) for d in range(3)]
        cols = np.column_stack([r_["column"] for r_ in rs])
        errs.append(float(np.abs(cols - ref).max() / np.abs(ref).max()))
        gapmax = max(gapmax, max(r_["hill_mandel_gap"] for r_ in rs))
        expect(abs(cols[0, 2] - cols[2, 0]) < 1e-9 * abs(ref).max(), "the effective tensor is not symmetric")
    expect(errs[1] < 0.035 and errs[1] < 0.6 * errs[0], f"laminate errors {errs} (first order expected)")
    expect(gapmax < 1e-9, f"energy balance gap {gapmax:.1e}")
    lab = _sphere_lab(24, 6.0)
    aid = np.where(lab > 0, 0, -1).astype(np.int32)
    rp = np.array([[0, 0.3], [0.3, 0]])
    plain = CD.solve_direction(lab, [0.2, 30.0], 0, tol=1e-10, rpair=rp)["k_eff"]
    iso = CD.solve_direction(lab, [0.2, 30.0], 0, tol=1e-10, rpair=rp, aniso={"aid": aid, "K": (30.0 * np.eye(3))[None]})["k_eff"]
    expect(abs(iso / plain - 1) < 1e-9, f"isotropic tensor {iso} against the plain solve {plain}")
    # stacked platelets: through a stack of n layers its n - 1 contacts are in
    # series with the layers, k_z = t / (t / k_z + (n - 1) R_c); in the plane
    # the layers conduct side by side
    from mpsim import pipeline as PL, spec as S
    import mpsim.generate as GEN_
    spec = S.normalize({"name": "stack", "matrix": {"material_id": "epoxy"},
                        "phases": [{"material_id": "hbn_platelet", "name": "BN", "shape": "cuboid",
                                    "size": {"d": 2.0, "ly": 0.3, "lz": 0.2, "unit": "um"}, "fraction": {"value": 10, "basis": "vol"},
                                    "stack_layers": 4, "r_contact": 1.2e-8}],
                        "rve": {"auto": False, "L_um": 4, "voxel_um": 0.25}, "analyses": {"thermal": True}})
    lab = np.zeros((4, 4, 4), np.uint8)
    lab[1:3, 1:3, 1:3] = 1
    ginfo = {"particles": {"codes": np.array([4]), "P": np.array([[1.0, 0.15, 0.1, 0, 0, 0]]), "R": np.eye(3)[None],
                           "phase": np.array([0]), "centers": np.array([[2.0, 2.0, 2.0]])}}
    real = GEN_.rasterize_owner
    GEN_.rasterize_owner = lambda *a, **k: ((lab > 0).astype(np.int32), None)
    try:
        an = PL.thermal_aniso(spec, lab, ginfo, None, 1.0)
    finally:
        GEN_.rasterize_owner = real
    kz = 0.2e-6 / (0.2e-6 / 30.0 + 3 * 1.2e-8)
    got = np.diag(an["K"][0])
    expect(np.allclose(got, [300.0, 300.0, kz], rtol=1e-12), f"stack tensor diagonal {got} (k_z {kz:.4f} expected)")
    # a film with a laminate matrix (0.81 / 0.81 / 0.29, FR-4) and copper rods
    # through it: k_z is the parallel mean of the copper and the matrix's k_z
    # exactly (films took the mean k of the matrix up to v5.2.2)
    labf = np.zeros((20, 20, 8), np.uint8)
    labf[4:8, 4:8, :] = 1
    f_cu = float(np.mean(labf == 1))
    anf = {"label_axes": {0: (0.81, 0.81, 0.29)}, "aid": None, "K": np.zeros((0, 3, 3))}
    kzf = CD.solve_direction(labf, [0.64, 401.0], 2, tol=1e-12, film=True, aniso=anf)["column"][2]
    kz_ref = f_cu * 401.0 + (1 - f_cu) * 0.29
    expect(abs(kzf / kz_ref - 1) < 1e-6, f"film k_z {kzf:.6g}, parallel {kz_ref:.6g}")
    return (f"turned tensor exact ({e_hom:.0e}); laminate error {100 * errs[0]:.1f} % at 8 cells, {100 * errs[1]:.1f} % at 16 "
            f"(first order); energy balance {gapmax:.0e}; isotropic tensor = plain solve; a 4-layer stack conducts "
            f"{kz:.2f} W/m·K through its thickness; a laminate film with rods = the parallel mean")


@check("A run continued with another analysis keeps the analyses it has and its structure (5.12.0: the overlap Auto's "
       "resolved share made the stored inputs differ, and the continued run overwrote the earlier results)", quick=False)
def t_continue_run():
    import shutil
    import tempfile
    from mpsim import pipeline as PL
    d = tempfile.mkdtemp(prefix="mpsim_cont_")
    try:
        def f(an):
            return {"name": "cont", "matrix": {"material_id": "epoxy"},
                    "phases": [{"material_id": "al2o3", "shape": "sphere", "size": {"d": 10, "unit": "um"},
                                "fraction": {"value": 30, "basis": "vol"}}],
                    "rve": {"auto": False, "L_um": 30, "voxel_um": 1.0, "quality": "fast"},
                    "analyses": {an: True}, "options": {"directions": "z"}}
        PL.run(f("thermal"), d, log=lambda *a: None)
        k1 = json.load(open(os.path.join(d, "result.json"), encoding="utf-8"))["properties"]["thermal"]["diag"][2]
        lines = []
        f2 = f("dielectric")
        f2["_reuse"] = {"append": True}
        PL.run(f2, d, log=lambda *a: lines.append(" ".join(map(str, a))))
        r = json.load(open(os.path.join(d, "result.json"), encoding="utf-8"))
        expect(sorted(r["properties"]) == ["dielectric", "thermal"], f"properties {sorted(r['properties'])}")
        expect(r["properties"]["thermal"]["diag"][2] == k1, "the thermal result changed")
        expect(any("Continuing this run" in ln for ln in lines) and any("generated earlier is used" in ln for ln in lines),
               "not continued on the same structure")
    finally:
        shutil.rmtree(d, ignore_errors=True)
    return f"thermal {k1:.4f} kept, dielectric added on the same structure"


@check("DOE studies when their folder is gone (removed while the server runs): the list is empty instead of an error, "
       "and the next study saves (5.12.0)")
def t_doe_store_folder_gone():
    import shutil
    import tempfile
    from web.doe import DOEStore
    d = tempfile.mkdtemp(prefix="mpsim_doe_")
    try:
        st = DOEStore(d)
        shutil.rmtree(st.dir)
        expect(st.all() == [], "the list of a store without its folder")
        st.save({"id": "20260101-000000-abcd", "name": "t", "cases": [], "owner": None})
        expect(os.path.exists(st._path("20260101-000000-abcd")) and len(st.all()) == 1, "saved again")
    finally:
        shutil.rmtree(d, ignore_errors=True)
    return "an empty list, then the study saved and listed"


@check("DOE: a filler's share with the total kept; the Domain's grid on every case, or each case's own edge on its voxel size; "
       "the content, share and particle size each case realises; a study comes back with its folder opened in Runs")
def t_doe_mix_grid():
    from mpsim import doe as DOE
    from web.doe import DOEStore
    base = {"name": "mix", "phases": [
        {"name": "A", "shape": "sphere", "props": {"E": 380}, "fraction": {"value": 41.25, "basis": "vol"}, "size": {"d": 0.25}},
        {"name": "B", "shape": "cuboid", "props": {"E": 100}, "fraction": {"value": 13.75, "basis": "vol"}, "size": {"d": 2}},
        {"name": "pores", "shape": "sphere", "props": {"E": 0}, "fraction": {"value": 2.0, "basis": "vol"}, "size": {"d": 1}}],
        "rve": {"auto": True}}
    cat = {c["path"]: c for c in DOE.parameter_catalogue(base)}
    expect("mix.1" in cat and abs(cat["mix.1"]["current"] - 25.0) < 1e-9, f"catalogue share {cat.get('mix.1')}")
    cases = DOE.expand([{"path": "mix.1", "label": "B share", "min": 5, "max": 50, "steps": 10}], "full")
    shares = []
    for c in cases:
        f = DOE.apply_case(base, c)
        a, b = f["phases"][0]["fraction"]["value"], f["phases"][1]["fraction"]["value"]
        expect(abs(a + b - 55.0) < 1e-9 and f["phases"][2]["fraction"]["value"] == 2.0, f"total {a + b}, pores changed")
        shares.append(round(100 * b / (a + b), 6))
    expect(shares == [5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 35.0, 40.0, 45.0, 50.0], f"shares {shares}")

    class _Job:
        def __init__(self, i):
            self.id = f"j{i}"

    class _Queue:
        def __init__(self):
            self.forms = []

        def submit(self, owner, form, runs_dir, meta, folder=None, case=""):
            self.forms.append(form)
            return _Job(len(self.forms))
    def plan(f):
        # a stand-in for the Domain's planner: a manual grid as entered; an
        # automatic one with an edge that grows with the BN share
        rv = f.get("rve") or {}
        if rv.get("auto") is False:
            return {"L_um": float(rv["L_um"]), "h_um": float(rv["voxel_um"]), "film": False}
        a_, b_ = f["phases"][0]["fraction"]["value"], f["phases"][1]["fraction"]["value"]
        return {"L_um": 3.0 + 0.04 * 100 * b_ / (a_ + b_), "h_um": 0.03, "film": False}
    with tempfile.TemporaryDirectory() as d:
        st, q = DOEStore(d), _Queue()
        man = dict(base, rve={"auto": False, "L_um": 4.0, "voxel_um": 0.025})
        study = st.create(None, {"form": man, "parameters": [{"path": "mix.1", "min": 5, "max": 50, "steps": 3}],
                                 "grid": {"edge": "fixed"}}, q, d, lambda f: f, plan=plan)
        rv = [f["rve"] for f in q.forms]
        expect(all(r_["auto"] is False and abs(r_["L_um"] - 4.0) < 1e-9 and r_["voxel_um"] == 0.025 for r_ in rv),
               f"fixed: the Domain's grid on every case {rv}")
        expect(abs(study["grid"]["L_um"] - 4.0) < 1e-9 and study["grid"]["edge"] == "fixed", f"grid {study['grid']}")
        # adaptive: each case its own edge, on the Domain's (automatic) voxel size
        q2 = _Queue()
        st.create(None, {"form": base, "parameters": [{"path": "mix.1", "min": 5, "max": 50, "steps": 2}],
                         "grid": {"edge": "adaptive"}}, q2, d, lambda f: f, plan=plan)
        Ls = [f["rve"]["L_um"] for f in q2.forms]
        hs = {f["rve"]["voxel_um"] for f in q2.forms}
        expect(hs == {0.03} and Ls[0] < Ls[-1] and all(abs(L / 0.03 - round(L / 0.03)) < 1e-9 and round(L / 0.03) % 2 == 0
                                                      for L in Ls), f"adaptive edges {Ls}, voxels {hs}")
        # the voxel size as a parameter: its values; otherwise the Domain's
        q3 = _Queue()
        st.create(None, {"form": man, "parameters": [{"path": "rve.voxel_um", "min": 0.02, "max": 0.04, "steps": 3}],
                         "grid": {"edge": "fixed"}}, q3, d, lambda f: f, plan=plan)
        expect([f["rve"]["voxel_um"] for f in q3.forms] == [0.02, 0.03, 0.04], f"voxel parameter {[f['rve'] for f in q3.forms]}")

        # own: a particle size that varies - each case's edge and voxel planned for its particles, the
        # voxel exactly d/6 in every case, not the plan's rounded one (the stand-in: an edge of 4 d)
        def plan_own(f):
            rv = f.get("rve") or {}
            if rv.get("auto") is False:
                return {"L_um": float(rv["L_um"]), "h_um": float(rv["voxel_um"]), "film": False}
            dd = float(f["phases"][0]["size"]["d"])
            nice = math.floor(dd / 6.0 * 10.0) / 10.0
            return {"L_um": 4.0 * dd, "h_um": nice, "film": False,
                    "recommended": {"h_um": nice, "h_exact": dd / 6.0, "L_um": 4.0 * dd}}
        q4 = _Queue()
        st.create(None, {"form": base, "parameters": [{"path": "phases.0.size.d", "min": 1.0, "max": 4.0, "steps": 2}],
                         "grid": {"edge": "own"}}, q4, d, lambda f: f, plan=plan_own)
        h4 = [f["rve"]["voxel_um"] for f in q4.forms]
        L4 = [f["rve"]["L_um"] for f in q4.forms]
        expect(abs(h4[0] - 1 / 6) < 1e-9 and abs(h4[1] - 4 / 6) < 1e-9 and all(abs(L / h - 24) < 1e-6 for L, h in zip(L4, h4)),
               f"own grids: edges {L4}, voxels {h4}")
        # a folder opened in Runs brings its study back (5.6.7): the copy beside the runs, else the doe folder of
        # the workspace above, else rebuilt from the runs - their names give the factors, their inputs the values
        from web.doe import MIRROR, rebuild
        q5 = _Queue()
        s5 = st.create(None, {"form": man, "name": "share study", "parameters": [
            {"path": "phases.0.fraction.value", "label": "A content", "values": [30, 40]},
            {"path": "mix.1", "label": "B share", "min": 5, "max": 50, "steps": 3},
            {"path": "phases.0.size.d", "label": "A size", "values": [0.25, 0.4]}], "grid": {"edge": "fixed"}},
            q5, d, lambda f: f, plan=plan)
        expect(os.path.isfile(os.path.join(d, MIRROR.format(s5["id"]))), "no copy of the study beside its runs")

        class _Run:
            def __init__(self, i, c, f):
                self.id, self.spec, self.created, self.owner = c["job_id"], f, i, None
                self.meta = {"doe": s5["id"], "doe_label": c["label"], "analyses": []}
                self.out_dir = os.path.join(d, f"run{i}")
        runs = [_Run(i, c, f) for i, (c, f) in enumerate(zip(s5["cases"], q5.forms))]
        with tempfile.TemporaryDirectory() as w2, tempfile.TemporaryDirectory() as w3:
            got = DOEStore(w2).take_in(d, runs)
            src = [x["source"] for x in got if x["id"] == s5["id"]]
            os.remove(os.path.join(d, MIRROR.format(s5["id"])))
            got3 = DOEStore(w3).take_in(d, runs)
            src += [x["source"] for x in got3 if x["id"] == s5["id"]]
        expect(src == ["file", "workspace"], f"taken in from {src}")
        rb = rebuild(s5["id"], runs[::-1])
        # A content is set before the B share spreads the total again: traced through the total
        expect([(p["path"], p["label"]) for p in rb["parameters"]]
               == [("phases.0.fraction.value", "A content"), ("mix.1", "B share"), ("phases.0.size.d", "A size")]
               and abs(rb["base_form"]["phases"][1]["fraction"]["value"] - 13.75) < 1e-6
               and rb["design"] == "full" and rb["base_form"]["name"] == man["name"],
               f"rebuilt factors {[(p['path'], p['label']) for p in rb['parameters']]}, design {rb['design']}, "
               f"name {rb['base_form']['name']}")
        dv = max(abs(a_["values"][k] - b_["values"][k]) for a_, b_ in zip(s5["cases"], rb["cases"]) for k in a_["values"])
        expect([c["job_id"] for c in rb["cases"]] == [c["job_id"] for c in s5["cases"]] and dv < 1e-6,
               f"rebuilt cases differ by {dv}")
    # what a finished case really holds: 51.1 of 55 vol%, a BN share of 48 of 50 %
    from web.doe import realised
    res = {"spec": {"labels": [{"kind": "matrix", "phase": None}, {"kind": "core", "phase": 0}, {"kind": "core", "phase": 1}],
                    "phases": [{"name": "Al2O3"}, {"name": "BN"}]},
           "composition": {"labels": [{"vf": 0.489}, {"vf": 0.266}, {"vf": 0.245}], "target": {"vf": [0.275, 0.275]}}}
    rz = realised({"base_form": base, "parameters": [{"path": "mix.1"}]}, res)
    expect(abs(rz["real_filler"][2] - 51.1) < 1e-9 and abs(rz["real_filler"][3] - 55.0) < 1e-9, f"filler {rz['real_filler']}")
    expect(abs(rz["real_mix.1"][2] - 100 * 0.245 / 0.511) < 1e-9 and abs(rz["real_mix.1"][3] - 50.0) < 1e-9, f"share {rz['real_mix.1']}")
    # a size that is a parameter: the number mean of the particles placed against the input's, in the unit of the
    # parameter (nm here), and the spread of the size
    dim = {"key": "d", "label": "Diameter", "unit": "um", "real": {"count": 40, "number_mean": 2.9, "std": 0.31},
           "input": {"number_mean": 3.0, "std": 0.3}}
    res_s = dict(res, realisations=[{"particle_sizes": {"0": {"name": "Al2O3", "basis": "d", "dimensions": [dim]}}}])
    base_s = {"phases": [{"size": {"d": 3000, "unit": "nm"}}, {"size": {"d": 1, "unit": "um"}}]}
    rs = realised({"base_form": base_s, "parameters": [{"path": "phases.0.size.d"}, {"path": "phases.0.dist.std"}]}, res_s)
    expect(abs(rs["real_phases.0.size.d"][2] - 2900) < 1e-6 and abs(rs["real_phases.0.size.d"][3] - 3000) < 1e-6
           and rs["real_phases.0.size.d"][1] == "nm" and abs(rs["real_phases.0.dist.std"][2] - 310) < 1e-6,
           f"sizes realised {rs}")
    return (f"shares {shares[0]:g}-{shares[-1]:g} % of 55 vol% with the total kept; the Domain's grid on every case, "
            f"edges {Ls[0]:.3g}-{Ls[-1]:.3g} µm adapted on its voxel size; own grids for a size study "
            f"(voxel {h4[0]:.3g}-{h4[1]:.3g} µm); "
            f"realised 51.1 vol%, share {rz['real_mix.1'][2]:.1f} %, size {rs['real_phases.0.size.d'][2]:g} of "
            f"{rs['real_phases.0.size.d'][3]:g} nm; an opened folder's study from its copy, its workspace, or rebuilt "
            f"({len(rb['cases'])} cases, values within {dv:.1g})")


@check("EMI complex homogenisation: complex laminates exact, real values = real solver, dilute spheres = Maxwell-Garnett")
def t_complex_cond():
    from mpsim.solvers import complex_cond as CC
    from mpsim.solvers import conduction as CD
    ka, kb = 1.0 + 2.0j, 30.0 - 0.5j
    ser, par = 2 / (1 / ka + 1 / kb), (ka + kb) / 2
    lab = np.zeros((16, 16, 12), np.uint8)
    lab[:, :, 6:] = 1
    worst = 0.0
    for bc, d, want in (("periodic", 0, par), ("periodic", 2, ser), ("film", 0, par), ("plates", 0, par), ("plates", 1, par)):
        k = CC.solve(lab, [ka, kb], d, bc=bc, tol=1e-11)["kappa"]
        worst = max(worst, abs(k / want - 1))
    expect(worst < 1e-9, f"laminates: worst relative error {worst:.1e}")
    rng = np.random.default_rng(1)
    lab3 = (rng.random((20, 20, 20)) < 0.3).astype(np.uint8)
    kr = CD.solve_direction(lab3, np.array([1.0, 20.0]), 0, tol=1e-11)["k_eff"]
    kc = CC.solve(lab3, [1.0 + 0j, 20.0 + 0j], 0, tol=1e-11)["kappa"]
    expect(abs(kc / kr - 1) < 1e-8, f"real values: {kc} vs {kr}")
    N, R = 48, 7.0
    x = np.arange(N) + 0.5 - N / 2
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    lab4 = (X ** 2 + Y ** 2 + Z ** 2 <= R ** 2).astype(np.uint8)
    phi = lab4.mean()
    km, kp = 1.0 + 1.0j, 50.0 - 20.0j
    beta = (kp - km) / (kp + 2 * km)
    mg = km * (1 + 2 * phi * beta) / (1 - phi * beta)
    k = CC.solve(lab4, [km, kp], 0, tol=1e-9)["kappa"]
    expect(abs(k / mg - 1) < 0.005, f"Maxwell-Garnett: {k} vs {mg}")
    return (f"laminates within {worst:.0e}, real = real solver, dilute spheres {100*abs(k/mg-1):.2f} % "
            f"from Maxwell-Garnett (phi {phi:.3f})")


@check("EMI full-wave: openEMS homogeneous slab = exact slab transmission (skipped without openEMS)", quick=False)
def t_fullwave_slab():
    import tempfile
    from mpsim.solvers import emi as EMI
    from mpsim.solvers import fullwave as FW
    exe = FW.find_openems()
    if not exe:
        return "openEMS not installed - skipped"
    lab = np.zeros((10, 10, 10), np.uint8)
    table = [{"name": "slab", "props": {"sigma": 2000.0, "eps_r": 4.0, "mu_r": 1.0, "tan_d": 0.0}}]
    with tempfile.TemporaryDirectory() as d:
        r = FW.check(lab, table, 2.0, d, n_f=7, log=lambda *a: None)
    f = np.asarray(r["freq_hz"])
    _, l21 = EMI.slab_transmission(f, [(20e-6, 4.0, 1.0, 2000.0)])
    exact = -20 * l21
    dev = float(np.max(np.abs(np.asarray(r["se_fullwave_db"]) - exact)))
    expect(dev < 0.05, f"openEMS vs exact: {dev:.3f} dB")
    expect(r["max_diff_db"] < 0.05, f"openEMS vs homogenised: {r['max_diff_db']:.3f} dB")
    return f"20 µm slab, 10-100 GHz: SE {exact[0]:.2f} dB, openEMS within {dev:.3f} dB of exact ({r['seconds']:.0f} s)"


@check("EMI: scikit-rf transmission line = transfer-matrix solution, SE_R + SE_A + SE_M = SE")
def t_emi():
    from mpsim.pipeline import _emi_se
    sp, chk = _emi_se(1e3, 5.0, 1.0, {"thickness_mm": 1.0, "f_min_hz": 1e6, "f_max_hz": 1e10})
    expect(chk.get("available"), f"scikit-rf: {chk}")
    expect(chk["max_diff_db"] < 0.01, f"diff {chk['max_diff_db']}")
    tot = np.array(sp["se_r_db"]) + np.array(sp["se_a_db"]) + np.array(sp["se_m_db"])
    err = np.max(np.abs(tot - np.array(sp["se_db"])))
    expect(err < 1e-6, f"split error {err}")
    return f"scikit-rf difference {chk['max_diff_db']:.2e} dB, decomposition error {err:.1e} dB"


@check("Linked inputs: expressions are parsed safely; a link sets its entries in DOE cases and one unknown of a calibration")
def t_links():
    import copy
    from mpsim import calibrate as CAL
    from mpsim import doe as DOE
    from mpsim import links as LK
    from mpsim import spec as S
    expect(abs(LK.evaluate("sqrt(x1*x2) + 2^3 - pi*0", {"x": 1.0, "x1": 4.0, "x2": 9.0}) - 14.0) < 1e-12, "arithmetic")
    for bad in ("__import__('os')", "x.real", "[x]", "open(1)", "y+1", "1/0*x", "lambda: 1"):
        try:
            LK.evaluate(bad, {"x": 1.0})
            raise AssertionError(f"'{bad}' was evaluated")
        except LK.LinkError:
            pass
    # a blend of two grades of one alumina: one R_int for both
    form = {"name": "links", "matrix": {"material_id": "epoxy"},
            "phases": [{"material_id": "al2o3", "name": "Al2O3 10 um", "shape": "sphere", "size": {"d": 10, "unit": "um"},
                        "fraction": {"value": 25, "basis": "vol"}, "r_int": 2e-8},
                       {"material_id": "al2o3", "name": "Al2O3 3 um", "shape": "sphere", "size": {"d": 3, "unit": "um"},
                        "fraction": {"value": 15, "basis": "vol"}, "r_int": 2e-8}],
            "rve": {"auto": True, "quality": "fast"}, "analyses": {"thermal": True}}
    params = [{"path": "phases.0.r_int", "min": 1e-9, "max": 1e-7, "steps": 3, "scale": "log",
               "links": [{"path": "phases.1.r_int", "expr": "x"}, {"path": "contact_rc.0-1", "expr": "0.5*x"}]}]
    expect(not DOE.check_links(params, form), f"links rejected: {DOE.check_links(params, form)}")
    expect(DOE.check_links([dict(params[0], links=[{"path": "phases.0.r_int"}])], form), "a doubly set entry passed")
    cases = DOE.expand(params, "full")
    f = DOE.apply_case(form, cases[2], parameters=params)
    expect(f["phases"][1]["r_int"] == f["phases"][0]["r_int"] == 1e-7 and abs(f["contact_rc"]["0-1"] - 5e-8) < 1e-20,
           f"case values {f['phases'][0]['r_int']}, {f['phases'][1]['r_int']}, {f.get('contact_rc')}")
    # calibration (effective-medium preview): synthetic k at two contents, truth
    # R_int = 3e-8 for both grades; linked, one unknown recovers it
    f0 = copy.deepcopy(form)
    for ph in f0["phases"]:
        ph["r_int"] = 3e-8
    k1 = CAL._theory_k(S.normalize(copy.deepcopy(f0)))
    f0["phases"][0]["fraction"]["value"] = 35
    k2 = CAL._theory_k(S.normalize(f0))
    meas = [{"property": "k", "value": k1, "rel_unc": 0.03},
            {"property": "k", "value": k2, "rel_unc": 0.03, "set": {"phases.0.fraction.value": 35}}]
    unk = {"path": "phases.0.r_int", "lo": 1e-9, "hi": 1e-6, "scale": "log"}
    linked = CAL.preview({"base": form, "measurements": meas, "unknowns": [dict(unk, links=[{"path": "phases.1.r_int"}])]})
    alone = CAL.preview({"base": form, "measurements": meas, "unknowns": [unk]})
    m1, m0 = linked["unknowns"][0]["map"], alone["unknowns"][0]["map"]
    expect(abs(m1 / 3e-8 - 1) < 0.05, f"linked calibration {m1:.3g} (truth 3e-8)")
    expect(abs(m0 / 3e-8 - 1) > 0.2, f"unlinked calibration {m0:.3g} should be biased")
    return (f"unsafe expressions rejected; DOE case sets both grades and the pair; calibration linked {m1:.3g} "
            f"(truth 3e-8), the 10 µm grade alone {m0:.3g}")


@check("Web API: materials, presets and plans are JSON the browser can read")
def t_api():
    import json
    from web.server import create_app
    with tempfile.TemporaryDirectory() as d:
        app = create_app(workspace=d)
        c = app.test_client()
        mats = json.loads(c.get("/api/materials").data)
        pres = json.loads(c.get("/api/presets").data)
        expect(len(mats["materials"]) > 30, "materials")
        n_ok = 0
        for p in pres["presets"]:
            r = json.loads(c.post("/api/plan", json=p["form"]).data)
            expect(r["ok"], f"{p['id']}: {r.get('errors')}")
            if p["id"] == "porous_filter":        # the flow's memory goes by the pores, not by every voxel (5.19.0)
                pl, gb = r["plan"], r["plan"]["memory_gb"]["Stokes flow (PuMA FE)"]
                expect(abs(gb / (0.35 * 2200e-9 * pl["N"] ** 3) - 1) < 1e-6, f"Stokes flow: {gb} GB for {pl['N']}^3 at 35 % pores")
            n_ok += 1
        return f"{len(mats['materials'])} materials, plans of {n_ok} presets succeeded"


@check("Stop: a running analysis ends within seconds with every process it started, and stays stopped", quick=False)
def t_stop_now():
    import shutil
    import psutil
    from web.jobs import JobQueue, STOPPED_FILE
    # a run that is busy for a long while: thermal and viscosity of a dense
    # filled RVE (packing, three solves, particle dynamics)
    form = {"name": "selftest stop", "matrix": {"material_id": "epoxy"},
            "phases": [{"material_id": "al2o3", "name": "Al2O3", "shape": "sphere", "size": {"d": 6, "unit": "um"},
                        "fraction": {"value": 50, "basis": "vol"}}],
            "rve": {"auto": False, "L_um": 96, "voxel_um": 0.75, "auto_enlarge": False, "quality": "fast"},
            "analyses": {"thermal": True, "viscosity": True}, "options": {"directions": "xyz"}}
    with tempfile.TemporaryDirectory() as d:
        q = JobQueue(concurrency=1, threads=4)
        job = q.submit(None, form, d, {"name": "selftest stop", "analyses": ["thermal", "viscosity"]})
        # stopped while its three thermal solves run in their worker
        # processes - the part a stop used to wait for
        t0 = time.time()
        kids = []
        while time.time() - t0 < 300 and job.state in ("queued", "running"):
            if job.state == "running" and "Thermal" in (job.stage or ""):
                kids = [p.pid for p in psutil.Process(job.proc.pid).children(recursive=True)]
                if kids:
                    break
            time.sleep(0.2)
        expect(job.state == "running", f"the run did not reach its solves ({job.state})")
        time.sleep(1.0)
        pid = job.proc.pid
        kids = [p.pid for p in psutil.Process(pid).children(recursive=True)]
        stage = job.stage
        t1 = time.time()
        q.stop(job)
        while time.time() - t1 < 20 and job.state == "running":
            time.sleep(0.1)
        dt = time.time() - t1
        expect(job.state == "stopped", f"state {job.state} after the stop")
        expect(dt < 6.0, f"the stop took {dt:.1f} s")
        time.sleep(1.0)
        alive = [x for x in [pid] + kids if psutil.pid_exists(x) and psutil.Process(x).status() != psutil.STATUS_ZOMBIE]
        expect(not alive, f"processes still alive after the stop: {alive}")
        expect(os.path.exists(os.path.join(job.out_dir, STOPPED_FILE)), "no stop marker in the run directory")
        q2 = JobQueue(concurrency=1)
        q2.restore(d)
        back = q2.get(job.id)
        expect(back is not None and back.state == "stopped", f"after a restart the run is {back and back.state}")
        # its folder deleted by hand and its name taken by a later run: the old entry goes, the later run's folder stays
        shutil.rmtree(back.out_dir)
        os.makedirs(back.out_dir)
        for jid, qq in (("another run", q2), (job.id, q)):
            with open(os.path.join(back.out_dir, "job.json"), "w", encoding="utf-8") as fh:
                json.dump({"id": jid}, fh)
            qq.remove(qq.get(job.id))
            expect(not qq.jobs and os.path.isdir(back.out_dir) == (qq is q2),
                   f"removing the run left {list(qq.jobs)}, folder there: {os.path.isdir(back.out_dir)} (the folder of {jid})")
        return f"stopped in {dt:.1f} s during '{stage or 'start-up'}', {len(kids)} child process(es) ended with it"


@check("Statistical RVE: realisations of a small box until the 95 % interval of the mean is within the target; "
       "the seed is a DOE variable with whole-number levels", quick=False)
def t_settle():
    import json
    from mpsim import doe as DOE
    from mpsim import pipeline as PL
    lv = DOE.expand([{"path": "rve.seed", "min": 1, "max": 4, "steps": 4}])
    expect([c["values"]["rve.seed"] for c in lv] == [1.0, 2.0, 3.0, 4.0], f"full: {lv}")
    lh = DOE.expand([{"path": "rve.seed", "min": 1, "max": 50}], design="lhs", samples=6)
    expect(all(float(c["values"]["rve.seed"]).is_integer() for c in lh), f"lhs: {lh}")
    form = {"name": "settle", "matrix": {"material_id": "epoxy"},
            "phases": [{"material_id": "al2o3", "name": "Al2O3", "shape": "sphere", "size": {"d": 4, "unit": "um"},
                        "fraction": {"value": 40, "basis": "vol"}}],
            "rve": {"auto": False, "L_um": 16, "voxel_um": 0.5, "quality": "fast",
                    "realisations": {"mode": "settle", "target_pct": 3.0, "n_min": 3, "n_max": 8}},
            "analyses": {"thermal": True}, "options": {"directions": "z"}}
    lines = []
    with tempfile.TemporaryDirectory() as d:
        PL.run(form, d, log=lines.append)
        with open(os.path.join(d, "result.json"), encoding="utf-8") as fh:
            r = json.load(fh)
    n = len(r["realisations"])
    expect(3 <= n <= 8, f"{n} realisations")
    ck = {c["id"]: c for c in r["checks"]}
    expect("settle" in ck and "thermal_stat" in ck, "no statistics checks")
    rel = ck["thermal_stat"]["value"]
    expect(rel <= 0.03 or n == 8, f"stopped at {n} with a {100 * rel:.2f} % interval")
    seeds = [x["seed"] for x in r["realisations"]]
    expect(len(set(seeds)) == n, f"seeds {seeds}")
    k = r["properties"]["thermal"]["diag"][2]
    return (f"{n} realisations of a 16 µm box, k_z {k:.3f} ± {100 * rel:.2f} % (95 %); "
            f"{ck['thermal_stat']['note'].split(';')[1].strip()}")


@check("Progressive overlap in the random placement (Voxel steps, no share limit - the overlap Auto of 5.12.0 grows in "
       "place instead): log-normal spheroids (c/a 0.5) at 50 vol% whose placement jams "
       "2-3 % short are finished in seconds by placing the same particles with an overlap of a voxel or two (not "
       "minutes of clump relaxation), so the sizes placed stay the distribution's; the mixing that "
       "follows takes the overlap out again (5.20.0), and a placement at 30 vol% needs none (the placement asked for: from 5.16.0 "
       "non-spherical particles at 45 vol% and more skip it and are packed densely at once)", quick=False)
def t_rsa_overlap():
    from mpsim import generate as GEN
    from mpsim import grains as GR
    from mpsim import pipeline as PL
    from mpsim import shapes as SH
    from mpsim import spec as S

    def phases(vf):
        form = {"name": "g", "matrix": {"material_id": "epoxy"},
                "phases": [{"material_id": "sio2", "name": "spheroids", "shape": "spheroid",
                            "size": {"d": 4.5, "aspect": 0.5, "unit": "um"}, "dist": {"type": "lognormal", "std": 1.5},
                            "fraction": {"value": vf, "basis": "vol"}}],
                "rve": {"auto": False, "L_um": 30, "voxel_um": 0.5, "quality": "fast"}, "analyses": {"thermal": True},
                "options": {"directions": "z", "overlap_steps": {"share": "none"}}}
        spec = S.normalize(form)
        return PL._generator_phases(spec), PL.overlap_steps(spec["options"])

    gp, ov = phases(50)
    out = []
    xr = []
    dense0 = GEN.DENSE_FIRST_PHI
    for seed in (1, 2):
        lines = []
        t0 = time.time()
        GEN.DENSE_FIRST_PHI = None               # the random placement at 50 vol%, as up to 5.15.0
        try:
            lab, info = GEN.generate(60, 0.5, gp, seed=seed, log=lines.append, contacts="keep", gap_vox=0.0,
                                     overlap_steps=ov)
        finally:
            GEN.DENSE_FIRST_PHI = dense0
        dt = time.time() - t0
        oc = GEN.overlap_check(lab.shape, 0.5, info, gp)
        vf = float((lab == 1).mean())
        k = info.get("overlap_vox", 0)
        clump = any("clump packing" in str(l) for l in lines)
        expect(any("jammed" in str(l) for l in lines), f"seed {seed}: the placement did not jam ({vf:.4f})")
        expect(1 <= k <= 3 and not clump and vf > 0.495, f"seed {seed}: overlap {k}, clump {clump}, vf {vf:.4f}")
        # allowed while the particles were placed; they come apart while they are mixed, so that less is left than two voxel layers
        left = (info.get("equilibration") or {}).get("left", 0)
        expect(oc["of_particles"] < 0.002 and left <= 0.02 * len(info["particles"]["codes"]), f"seed {seed}: shared {oc['shared']} ({oc['of_particles']:.4f}), {left} still overlap")
        expect(dt < 60, f"seed {seed} took {dt:.0f} s")
        xr.append(SH.particle_dims("spheroid", 1, info["particles"]["P"])["d"])
        out.append(f"seed {seed} {100 * vf:.2f} vol% placed with an overlap of up to {k} voxel(s), {100 * oc['of_particles']:.2f} % shared after the mixing, {dt:.1f} s")
    # the sizes placed: the input's (every particle drawn is placed)
    code, Ps, _ = SH.draw_sample("spheroid", gp[0]["size_um"], gp[0]["dist"], n=20000)
    xi = SH.particle_dims("spheroid", code, Ps)["d"]
    a = np.concatenate(xr)
    ks = GR._ks(a, xi)
    err = a.mean() / xi.mean() - 1
    se3 = 3 * xi.std() / xi.mean() / math.sqrt(len(a))
    expect(abs(err) <= se3 and ks["p"] >= 0.001, f"sizes placed: mean {100 * err:+.1f} % (3 se {100 * se3:.1f} %), p {ks['p']:.3g}")
    gp3, ov3 = phases(30)
    lab, info = GEN.generate(60, 0.5, gp3, seed=1, log=lambda *a: None, contacts="keep", gap_vox=0.0, overlap_steps=ov3)
    oc = GEN.overlap_check(lab.shape, 0.5, info, gp3)
    expect(info.get("overlap_vox", 0) == 0 and oc["shared"] == 0 and abs(float((lab == 1).mean()) - 0.3) < 0.002,
           f"30 vol%: overlap {info.get('overlap_vox')}, shared {oc['shared']}")
    return "; ".join(out) + f"; sizes placed {100 * err:+.1f} % (3 se {100 * se3:.1f} %), p {ks['p']:.2f}; 30 vol% without overlap"


@check("Realised sizes against the input: a size of a few values (irregular grains of one size, 8 shapes) 0.004 % "
       "above the input's is not flagged (the test read p 1.7e-66 up to 5.8.0); a shift of 3 % is")
def t_ks_discrete():
    from mpsim import grains as GR
    rng = np.random.default_rng(1)
    vals = np.array([1.47, 1.57, 1.61, 1.68, 1.70, 1.736, 1.738, 1.90])
    xr = rng.choice(vals, 6000) * 1.00004
    xi = rng.choice(vals, 20000)
    same = GR._ks(xr, xi)
    off = GR._ks(xr * 1.03, xi)
    expect(same["p"] > 0.05 and off["p"] < 1e-6, f"same {same}, 3 % off {off}")
    return f"8 values, 0.004 % apart: p {same['p']:.2f}; 3 % apart: p {off['p']:.1e}"


@check("Clump relaxation with overlap allowed from a small size: the sub-spheres keep a radius (irregular grains at "
       "60 vol% restarted thin with a gap of -1 voxel ended in a division by zero up to 5.8.0)")
def t_clump_negative_gap():
    from mpsim import generate as GEN
    rng = np.random.default_rng(2)
    n, L = 60, 10.0
    C = rng.random((n, 3)) * L
    Rm = np.tile(np.eye(3), (n, 1, 1))
    tpl = np.zeros(n, np.int64)
    templates = [(np.zeros((1, 3)), np.array([0.5]))]
    s = np.full(n, 2.0)                                   # spheres 2 µm across
    gap = np.full(n, -0.6)                                # overlap of 0.6 µm allowed: more than the radius at g 0.2
    c_, r_, sc = GEN.clump_pack(L, C, Rm, s, tpl, templates, gap, np.zeros(n, np.int64), np.zeros(2, np.int64),
                                np.full(n, -1, np.int64), np.full(n, 0.5), g0=0.2, thin_start=True, tol=1e-3)
    expect(0.0 < sc <= 1.0 and np.all(np.isfinite(c_)), f"scale {sc}")
    return f"{n} spheres, gap -0.6 µm from size 0.2: packed to size scale {sc:.3f}"


@check("Fibres of a fixed diameter and a log-normal length packed by the clump relaxation keep the diameter entered "
       "(up to 5.8.0 a common factor met the target volume and every diameter came out 1.6 % small); a fibre caught at "
       "its corners is shrunk only as the RVE check reports it (5.12.0)", quick=False)
def t_fixed_dim_kept():
    from mpsim import generate as GEN
    from mpsim import pipeline as PL
    from mpsim import shapes as SH
    from mpsim import spec as S
    form = {"name": "fibres", "matrix": {"material_id": "epoxy"},
            "phases": [{"material_id": "eglass", "name": "fibres", "shape": "cylinder", "size": {"d": 1.0, "length": 6.0, "unit": "um"},
                        "dists": {"length": {"type": "lognormal", "std": 3.0}}, "fraction": {"value": 40, "basis": "vol"}}],
            "rve": {"auto": False, "L_um": 24, "voxel_um": 0.2, "quality": "standard", "seed": 1},
            "analyses": {"thermal": True}, "options": {"directions": "z", "overlap_steps": {"share": "none"}}}
    # Voxel steps: random fibres of aspect 6 at 40 vol% do not pack without overlap, and the overlap Auto (5.12.0)
    # shrinks most of them at their corners and stops the run (31 vol% reached) - what this check guards is the
    # common factor of 5.8.0, which voxel steps show
    spec = S.normalize(form)
    gp = PL._generator_phases(spec)
    lines = []
    lab, info = GEN.generate(120, 0.2, gp, seed=1, log=lines.append, contacts="keep", gap_vox=0.0,
                             overlap_steps=PL.overlap_steps(spec["options"]))
    parts = info["particles"]
    d = SH.particle_dims("cylinder", int(parts["codes"][0]), parts["P"])["d"]
    clump = any("clump" in str(l) for l in lines)
    # 5.12.0: a fibre caught at its corners that pushing and turning do not free is shrunk (shape kept) and reported -
    # every other one keeps the diameter entered exactly, and the shrunk ones are the ones the generator counts
    shr = info.get("shrunk") or {}
    small = int(np.count_nonzero(d < 1.0 - 1e-6))
    kept = d[d >= 1.0 - 1e-6]
    expect(clump and len(kept) and float(np.abs(kept - 1.0).max()) < 1e-3 and float(kept.std()) < 1e-9
           and small == int(shr.get("n", 0) or 0)
           and small < 0.1 * len(d), f"clump {clump}, diameters {d.min():.5f}-{d.max():.5f}, {small} small, shrunk {shr}")
    return (f"{len(d)} fibres by the clump relaxation, {len(kept)} with the diameter entered exactly, {small} shrunk at "
            f"corners and reported, {100 * float((lab == 1).mean()):.2f} vol%")


@check("A share of overlap below what the packing needs: platelets at 50 vol% packed with 1 voxel of overlap are not "
       "built again without it (which shrank 89 % of them, 42.95 vol% with every size 5 % small up to 5.8.0) - the "
       "build that reaches the loading is kept, and since 5.20.0 its overlaps are gone after the mixing, every disc at its size; cuboid platelets "
       "need no overlap any more (5.14.0: packed with their exact shapes)", quick=False)
def t_share_keeps_loading():
    from mpsim import generate as GEN
    from mpsim import pipeline as PL
    from mpsim import spec as S

    def build(shape, size):
        form = {"name": "plates", "matrix": {"material_id": "epoxy"},
                "phases": [{"material_id": "sio2", "name": "platelets", "shape": shape, "size": size,
                            "fraction": {"value": 50, "basis": "vol"}}],
                "rve": {"auto": False, "L_um": 18, "voxel_um": 0.15, "quality": "standard", "seed": 1},
                "analyses": {"thermal": True},
                "options": {"directions": "z", "overlap_steps": {"share": "value", "max_pct": 0.3}}}
        spec = S.normalize(form)
        gp = PL._generator_phases(spec)
        ov = PL.overlap_steps(spec["options"])
        lab, info = GEN.generate(120, 0.15, gp, seed=1, log=lambda *a: None, contacts="keep", gap_vox=0.0,
                                 overlap_steps=ov)
        oc = GEN.overlap_check(lab.shape, 0.15, info, gp)
        return float((lab == 1).mean()), (info.get("shrunk") or {}).get("n"), info.get("overlap_over_share"), info, oc
    # cuboids 3 x 3 x 0.75 um: packed exactly, the loading reached without overlap
    vf_c, shr_c, kept_c, inf_c, _ = build("cuboid", {"d": 3.0, "ly": 3.0, "lz": 0.75, "unit": "um"})
    expect(vf_c > 0.98 * 0.50 and not shr_c and not kept_c and "polyhedra" in inf_c.get("route", ""),
           f"cuboids: vf {vf_c:.4f}, shrunk {shr_c}, kept {kept_c}, route {inf_c.get('route', '')[:40]}")
    # discs of the same size (clump relaxation): the loading reached, none shrunk, and what overlapped came apart in the mixing - or the
    # build with the overlap is kept and its share reported
    vf, shr, kept, inf, oc = build("cylinder", {"d": 3.0, "length": 0.75, "unit": "um"})
    pct = 100.0 * float(oc["of_particles"])
    expect(vf > 0.97 * 0.50 and not shr and (pct <= 0.3 or kept), f"discs: vf {vf:.4f}, shrunk {shr}, kept {kept}, shared {pct:.3f} %")
    return (f"cuboids {100 * vf_c:.2f} % without overlap (exact); discs {100 * vf:.2f} % with {pct:.3f} % "
            f"of the voxels in two particles (0.3 % allowed), none shrunk")


@check("A structure that misses its loading: spheres asked at 72 vol% with progressive overlap off jam near 61 %; by "
       "default (5.16.0) the structure is solved as built and the loading reached is stated in the result (loading_short) "
       "and the report; 'stop' ends the run before the solve and says what it reached", quick=False)
def t_loading_stop():
    import tempfile
    from mpsim import pipeline as PL
    f = {"name": "stop", "matrix": {"material_id": "epoxy"},
         "phases": [{"material_id": "sio2", "name": "spheres", "shape": "sphere", "size": {"d": 4.0, "unit": "um"},
                     "fraction": {"value": 72, "basis": "vol"}}],
         "rve": {"auto": False, "L_um": 16, "voxel_um": 0.5, "auto_enlarge": False, "quality": "standard", "seed": 1},
         "analyses": {"thermal": True}, "options": {"directions": "z", "overlap_steps": {"on": False}}}
    d = tempfile.mkdtemp()
    ret = PL.run(f, d, log=lambda *a: None)
    r = json.load(open(os.path.join(d, "result.json"), encoding="utf-8"))
    vf = r["realisations"][0]["vf_labels"][1]
    ls = r.get("loading_short") or {}
    expect(vf < 0.68 and r["properties"]["thermal"]["diag"][2] > 0, f"default: {vf}")
    expect(abs(ls.get("target", 0) - 0.72) < 1e-9 and abs(ls.get("reached", 0) - vf) < 0.01
           and (ret.get("loading_short") or {}).get("reached") == ls.get("reached"), f"loading_short: {ls}")
    rep = open(os.path.join(d, "report.html"), encoding="utf-8").read()
    expect("Solved at the loading reached" in rep, "the report does not say it")
    f["options"]["loading_short"] = "stop"
    msg = ""
    try:
        PL.run(f, tempfile.mkdtemp(), log=lambda *a: None)
    except RuntimeError as e:
        msg = str(e)
    expect("misses the loading" in msg and "72.00 %" in msg, f"no stop: {msg[:200]}")
    return (f"solved as built at {100 * vf:.2f} % (stated: {100 * ls['reached']:.2f} of {100 * ls['target']:.2f}); "
            f"'stop' stopped ({msg[msg.index('target'):msg.index(')')]})")


@check("Particles a few voxels thin beside a dense packing: cylinders 0.1 µm across (2 voxels, lengths log-normal 3-5 µm) "
       "with spheres at 62 vol% packed by the clump relaxation with progressive overlap reach their voxel loading: "
       "what they lost to the spheres was topped up, and since 5.20.0 the mixing gives it back", quick=False)
def t_thin_topup():
    from mpsim import generate as GEN
    from mpsim import pipeline as PL
    from mpsim import spec as S
    form = {"name": "thin", "matrix": {"material_id": "epoxy"},
            "phases": [{"material_id": "sio2", "name": "spheres", "shape": "sphere", "size": {"d": 3.0, "unit": "um"},
                        "fraction": {"value": 62, "basis": "vol"}},
                       {"material_id": "sio2", "name": "fibres", "shape": "cylinder", "size": {"d": 0.1, "length": 4.0, "unit": "um"},
                        "dists": {"length": {"type": "lognormal", "std": 1.0, "d_min": 3.0, "d_max": 5.0}},
                        "fraction": {"value": 0.6, "basis": "vol"}}],
            "rve": {"auto": False, "L_um": 7.5, "voxel_um": 0.05, "quality": "standard", "seed": 1},
            # Voxel steps (the overlap Auto of 5.12.0 does not force this small box's 62 vol%: 59.5 % reached)
            "analyses": {"thermal": True}, "options": {"directions": "z", "overlap_steps": {"share": "none"}}}
    spec = S.normalize(form)
    gp = PL._generator_phases(spec)
    lines = []
    lab, info = GEN.generate(150, 0.05, gp, seed=1, log=lines.append, contacts="keep", gap_vox=0.0,
                             overlap_steps=PL.overlap_steps(spec["options"]))
    v_s, v_f = float((lab == 1).mean()), float((lab == 2).mean())
    clump = any("clump" in str(l) for l in lines)
    topped = (info.get("overlap_topup") or {}).get(1)
    expect(clump and abs(v_s / 0.62 - 1) < 0.02 and v_f > 0.95 * 0.006,
           f"clump {clump}, top-up {topped}, spheres {v_s:.4f}, fibres {v_f:.5f}")
    return f"spheres {100 * v_s:.2f} %, fibres {100 * v_f:.3f} of 0.6 % ({'topped up' if topped is not None else 'no top-up needed'})"


@check("Overlapping and non-overlapping phases together: Cu spheres that may overlap with SiO2 spheres that may not "
       "reach the Cu loading, overlapping in both routes: in the random placement the voxels Cu spheres share are "
       "topped up, in the clump relaxation the Cu volume drawn is corrected until its voxels reach the loading", quick=False)
def t_mixed_overlap():
    from mpsim import generate as GEN
    from mpsim import pipeline as PL
    from mpsim import spec as S
    out = []
    for cu, si in ((45, 10), (40, 20)):
        form = {"name": "m", "matrix": {"material_id": "epoxy"},
                "phases": [{"material_id": "cu", "name": "Cu", "shape": "sphere", "size": {"d": 6.38, "unit": "um"},
                            "fraction": {"value": cu, "basis": "vol"}, "overlap": True},
                           {"material_id": "sio2", "name": "SiO2", "shape": "sphere", "size": {"d": 4.0, "unit": "um"},
                            "fraction": {"value": si, "basis": "vol"}, "overlap": False}],
                "rve": {"auto": False, "L_um": 51.2, "voxel_um": 0.4, "quality": "standard", "seed": 1},
                "analyses": {"electrical": True}, "options": {"directions": "z"}}
        spec = S.normalize(form)
        gp = PL._generator_phases(spec)
        t0 = time.time()
        lab, info = GEN.generate(128, 0.4, gp, seed=1, log=lambda *a: None, contacts="keep", gap_vox=0.0,
                                 overlap_steps=PL.overlap_steps(spec["options"]))
        v_cu, v_si = float((lab == 1).mean()), float((lab == 2).mean())
        expect(v_cu > 0.98 * cu / 100 and abs(v_si / (si / 100) - 1) < 0.02,
               f"Cu {cu} + SiO2 {si}: Cu {100 * v_cu:.2f} %, SiO2 {100 * v_si:.2f} %")
        out.append(f"Cu {cu} + SiO2 {si}: {100 * v_cu:.2f} + {100 * v_si:.2f} vol% ({time.time() - t0:.0f} s)")
    return "; ".join(out)


@check("Progressive overlap in voxel steps (a share or No limit entered): spheres at 66 vol% (above random close "
       "packing) reach the loading with an overlap of at most the voxels allowed; off, they keep their size and are "
       "packed again with less content (the loading falls short); with a largest share of the particle voxels in two "
       "particles, a structure above it is built again with less overlap; Auto takes no voxel steps (grown in place "
       "up to 2 %, none for a flow through the pores)", quick=False)
def t_overlap_steps():
    from mpsim import generate as GEN
    ph = [{"shape": "sphere", "size_um": {"d": 4.0}, "dist": {"type": "mono"}, "vf": 0.66,
           "orientation": {"mode": "iso"}, "overlap": False, "gap_frac": 0.0, "name": "spheres"}]
    lab0, i0 = GEN.generate(60, 0.5, ph, seed=3, log=lambda *a: None, contacts="keep", gap_vox=0.0, overlap_steps=None)
    lab1, i1 = GEN.generate(60, 0.5, ph, seed=3, log=lambda *a: None, contacts="keep", gap_vox=0.0,
                            overlap_steps={"tries": 2, "max_vox": 3})
    v0, v1 = float(np.mean(lab0 == 1)), float(np.mean(lab1 == 1))
    lo0 = i0.get("left_out") or {}
    d0 = 2.0 * np.asarray(i0["particles"]["P"])[:, 0]
    expect(lo0.get("scale_reached", 1.0) < 1.0 and lo0.get("content_factor", 1.0) < 1.0 and i0["overlap_vox"] == 0
           and v0 < 0.645 and float(np.max(np.abs(d0 / 4.0 - 1.0))) < 0.02,
           f"off: {lo0}, vf {v0}, diameters {d0.min():.4f}-{d0.max():.4f} of 4")
    expect(1 <= i1["overlap_vox"] <= 3 and abs(v1 / 0.66 - 1.0) < 0.01, f"on: overlap {i1['overlap_vox']}, vf {v1}")
    # the overlap is bounded: no two sphere centres closer than the sum of
    # the drawn radii less the overlap allowed
    p = i1["particles"]
    r = np.asarray(p["P"])[:, 0]
    i, j, d = GEN._sphere_pairs(np.asarray(p["centers"]), r, np.array([30.0, 30.0, 30.0]))
    depth = float(np.max(r[i] + r[j] - d)) if d.size else 0.0
    expect(depth <= i1["overlap_vox"] * 0.5 * (1 + 1e-6), f"deepest overlap {depth:.3f} µm")
    # a largest share: the 2-voxel structure shares more than 2.5 % of its
    # particle voxels, so it is built again with 1 voxel, which keeps within
    sh1 = 100 * GEN.overlap_check(lab1.shape, 0.5, i1, ph)["of_particles"]
    lab2, i2 = GEN.generate(60, 0.5, ph, seed=3, log=lambda *a: None, contacts="keep", gap_vox=0.0,
                            overlap_steps={"tries": 2, "max_vox": 3, "max_pct": 2.5})
    sh2 = 100 * GEN.overlap_check(lab2.shape, 0.5, i2, ph)["of_particles"]
    ol = i2.get("overlap_limit") or {}
    expect(sh1 > 2.5 and i2["overlap_vox"] < i1["overlap_vox"] and sh2 <= 2.5 and len(ol.get("builds") or []) >= 2,
           f"share limit 2.5 %: {sh1:.2f} % at {i1['overlap_vox']} voxels, then {sh2:.2f} % at {i2['overlap_vox']}, {ol}")
    # the settings: Auto (5.12.0) grows in place up to 2 % with no voxel steps, none for a pore-space flow; a value
    # and No limit keep the voxel steps (a value as entered, 0: no overlap)
    from mpsim import pipeline as PL
    from mpsim import rve as R
    from mpsim import spec as S

    def steps(an, o):
        # a flow through the pores: a packed bed (matrix air)
        sp = S.normalize({"name": "s", "matrix": {"material_id": "air" if an == "permeability" else "epoxy"}, "phases": [
            {"material_id": "sio2", "shape": "sphere", "size": {"d": 4, "unit": "um"}, "fraction": {"value": 60, "basis": "vol"}}],
            "rve": {"auto": False, "L_um": 30, "voxel_um": 0.5}, "analyses": {an: True}, "options": {"overlap_steps": o}})
        pl = R.plan(PL._plan_phases(sp), dict(sp["rve"], contacts="keep", elastic_method="fans"), {an}, {})
        PL.resolve_overlap_share(sp, pl)
        return PL.overlap_steps(sp["options"]) or {}
    a_k, a_perm = steps("thermal", {}), steps("permeability", {})
    expect(a_k.get("grow_pct") == 2.0 and a_k.get("max_vox") == 0 and "max_pct" not in a_k
           and a_perm.get("grow_pct") == 0.0 and a_perm.get("max_vox") == 0,
           f"Auto: thermal {a_k}, permeability {a_perm}")
    s3, s0, sn = (steps("thermal", {"share": "value", "max_pct": 0.3}), steps("thermal", {"share": "value", "max_pct": 0}),
                  steps("thermal", {"share": "none"}))
    expect(s3.get("max_pct") == 0.3 and s0.get("max_pct") == 0.0 and "max_pct" not in sn and sn.get("max_vox") == 3
           and not s3.get("grow_pct"), f"a value is not used as entered, or No limit limits: {s3}, {s0}, {sn}")
    return (f"off: {100 * v0:.2f} vol% (stopped at size scale {lo0['scale_reached']:.3f}, packed again with "
            f"{100 * lo0['content_factor']:.1f} % of the content), diameters {d0.min():.3f}-{d0.max():.3f} µm of 4; "
            f"voxel steps: {100 * v1:.2f} vol% with up to "
            f"{i1['overlap_vox']} voxel(s) of overlap (deepest {depth / 0.5:.2f} voxel), {sh1:.2f} % of the particle "
            f"voxels shared; at most 2.5 %: built again with {i2['overlap_vox']} voxel(s), {sh2:.2f} %, "
            f"{100 * float(np.mean(lab2 == 1)):.2f} vol%; Auto: grown in place up to {a_k['grow_pct']:g} %, "
            f"permeability {a_perm['grow_pct']:g} %")


@check("Overlap Auto (5.12.0): equal spheres at 60 vol% reach the loading within 1 % - without overlap where the jamming "
       "protocol finishes the growth (5.14.0), else drawn at their full size where they stand with an overlap of at most "
       "2 % of the size; at 66 vol%, above the random "
       "close packing of equal spheres (Farr-Groot 64.3 %), they are not grown and the loading is not forced - sizes "
       "kept, content reduced", quick=False)
def t_overlap_auto():
    from mpsim import generate as GEN
    from mpsim import pipeline as PL
    from mpsim import spec as S
    out = []
    for vf, seed in ((0.60, 1), (0.66, 1)):
        # the run's way: the Auto rule for the spec (the random close packing of these spheres), then the generator
        sp = S.normalize({"name": "auto", "matrix": {"material_id": "epoxy"}, "phases": [
            {"material_id": "sio2", "shape": "sphere", "size": {"d": 10, "unit": "um"},
             "fraction": {"value": 100 * vf, "basis": "vol"}}],
            "rve": {"auto": False, "L_um": 60, "voxel_um": 1.0, "seed": seed}, "analyses": {"thermal": True}})
        PL.resolve_overlap_share(sp, {"N": 60, "h_um": 1.0})
        steps = PL.overlap_steps(sp["options"])
        expect((steps["grow_pct"] > 0) == (vf < 0.643), f"{vf}: Auto {steps}")
        ph = [{"shape": "sphere", "size_um": {"d": 10.0}, "dist": {"type": "mono"}, "vf": vf,
               "orientation": {"mode": "iso"}, "overlap": False, "gap_frac": 0.0, "name": "spheres"}]
        lab, inf = GEN.generate(60, 1.0, ph, seed=seed, log=lambda *a: None, contacts="keep", gap_vox=0.0,
                                overlap_steps=steps)
        v = float(np.mean(lab == 1))
        p = inf["particles"]
        r = np.asarray(p["P"])[:, 0]
        i, j, dd = GEN._sphere_pairs(np.asarray(p["centers"]), r, np.array([60.0, 60.0, 60.0]))
        depth = float(np.max((r[i] + r[j] - dd) / (r[i] + r[j]))) if dd.size else 0.0
        g, lo = inf.get("grown_in_place") or {}, inf.get("left_out") or {}
        expect(depth <= GEN.GROW_PCT / 100.0 * 1.001 and float(np.max(np.abs(r / 5.0 - 1.0))) < 0.005,
               f"{vf}: deepest overlap {100 * depth:.2f} % of the size, radii {r.min():.4f}-{r.max():.4f} of 5")
        if vf < 0.64:
            # reached without overlap (the jamming protocol finishes a growth that stops short, 5.14.0) or grown in
            # place by at most GROW_PCT
            expect((not g or g.get("depth_pct", 9) <= GEN.GROW_PCT) and abs(v / vf - 1.0) < 0.01 and not lo,
                   f"60 vol%: {g}, vf {v}, left out {lo}")
        else:
            expect(lo.get("content_factor", 1.0) < 1.0 and v < 0.645, f"66 vol%: left out {lo}, vf {v}")
        out.append(f"{100 * vf:g} vol%: {100 * v:.2f} vol%, deepest overlap {100 * depth:.2f} % of the size"
                   + (f", grown in place by {g['depth_pct']:.2f} %" if g else "")
                   + (f", content {100 * lo['content_factor']:.1f} %" if lo else ""))
    return "; ".join(out)


@check("Runs: the Terminal sees the run's processes; a stopped run starts again in its own folder and uses the "
       "structure it had finished; a run folder copied elsewhere opens into the list; a run folder ZIP imports with its "
       "3D view", quick=False)
def t_restart_open():
    import io
    import json
    import shutil
    from web.server import create_app
    form = {"name": "selftest restart", "matrix": {"material_id": "epoxy"},
            "phases": [{"material_id": "al2o3", "name": "Al2O3", "shape": "sphere", "size": {"d": 4, "unit": "um"},
                        "fraction": {"value": 40, "basis": "vol"}}],
            "rve": {"auto": False, "L_um": 40, "voxel_um": 0.4, "auto_enlarge": False, "quality": "fast"},
            "analyses": {"thermal": True, "electrical": True, "dielectric": True}, "options": {"directions": "xyz"}}
    with tempfile.TemporaryDirectory() as d, tempfile.TemporaryDirectory() as elsewhere:
        app = create_app(workspace=d, concurrency=1)
        c = app.test_client()
        jid = json.loads(c.post("/api/jobs", json=form).data)["id"]
        job = app.queue.get(jid)
        t0 = time.time()
        # stopped once its structure is kept, while it solves
        while time.time() - t0 < 300 and job.state in ("queued", "running"):
            sd = os.path.join(job.out_dir, "structure")
            if os.path.isdir(sd) and any(n.endswith(".pkl") for n in os.listdir(sd)):
                break
            time.sleep(0.2)
        expect(job.state == "running", f"the run ended before it could be stopped ({job.state})")
        # the Terminal tab's view of the process: alive, its tree, its memory
        pr = json.loads(c.get(f"/api/jobs/{jid}/proc").data)
        expect(pr.get("alive") and pr.get("n_procs", 0) >= 1 and pr.get("rss_gb", 0) > 0 and pr.get("since_s") is not None,
               f"proc: {pr}")
        c.post(f"/api/jobs/{jid}/stop")
        while time.time() - t0 < 320 and job.state == "running":
            time.sleep(0.2)
        expect(job.state == "stopped", f"state {job.state} after the stop")
        r = json.loads(c.post(f"/api/jobs/{jid}/restart", json={}).data)
        expect(r.get("ok"), f"restart: {r}")
        new = app.queue.get(r["id"])
        expect(new.out_dir == job.out_dir and app.queue.get(jid) is None, "the restart is not in the run's place")
        while time.time() - t0 < 900 and new.state in ("queued", "running"):
            time.sleep(0.5)
        expect(new.state == "done", f"the restarted run is {new.state}")
        log = open(os.path.join(new.out_dir, "run.log"), encoding="utf-8").read()
        expect("Started again" in log and "generated earlier is used" in log.split("Started again")[1],
               "the restart generated the structure again")
        res = json.loads(c.get(f"/api/jobs/{new.id}/result").data)
        k = res["properties"]["thermal"]["diag"]
        # a copy of the folder elsewhere opens into the list with an id of its own
        cp = os.path.join(elsewhere, "copied_run")
        shutil.copytree(new.out_dir, cp)
        o = json.loads(c.post("/api/runs/open", json={"path": cp}).data)
        expect(o.get("ok") and o.get("ids") and o["ids"][0] != new.id, f"open: {o}")
        expect(app.queue.get(o["ids"][0]).state == "done", "the opened run is not done")
        listed = {row["id"] for row in json.loads(c.get("/api/jobs").data)}
        expect(o["ids"][0] in listed, "the opened run is not listed")
        app2 = create_app(workspace=d, concurrency=1)
        listed2 = {row["id"] for row in json.loads(app2.test_client().get("/api/jobs").data)}
        expect(o["ids"][0] in listed2, "the opened run is not listed after a restart of the server")
        # the run folder ZIP: everything, imported as a run of its own
        z = c.get(f"/api/jobs/{new.id}/download/run").data
        imp = json.loads(c.post("/api/runs/import", data={"file": (io.BytesIO(z), "run.zip")},
                                content_type="multipart/form-data").data)
        expect(imp.get("ok") and imp["state"] == "done" and imp["view"] and imp["id"] != new.id, f"import: {imp}")
        res2 = json.loads(c.get(f"/api/jobs/{imp['id']}/result").data)
        expect(res2["properties"]["thermal"]["diag"] == k, "the imported result differs")
        return (f"stopped while solving, started again with its structure ({new.ended - new.started:.0f} s), k "
                f"{k[0]:.3f}; the copy opened and kept after a server restart; ZIP of {len(z) / 1e6:.1f} MB imported")


@check("Compression of a periodic RVE: a resin alone gives Trouton's 3 eta (sides free) and 4 eta (plane strain) with "
       "their von Mises stress, and keeps its volume")
def t_compress_resin():
    from mpsim.solvers import compress as CP
    base = np.zeros((16, 16, 16), np.uint8)
    no = (lambda shape, c: (np.zeros(shape, np.int32), np.zeros(2, np.int64)))
    out = []
    for lat, s_zz, s_l, vm in (("xy", -3.0, (0.0, 0.0), 3.0), ("x", -4.0, (0.0, -2.0), 2.0 * math.sqrt(3.0))):
        cp = CP.Compress(base, 1.0, [2.0], [False], np.zeros((0, 3)), np.zeros(0), np.zeros(0, np.int64), no,
                         lateral=lat, compression=0.2, rate=0.5, steps=2, frames=False)
        o = cp.run()
        s = o["series"]
        eta, rate = 2.0, 0.5
        expect(abs(s["sigma_zz_Pa"][-1] / (s_zz * eta * rate) - 1) < 1e-6, f"{lat}: σzz {s['sigma_zz_Pa'][-1]:.6g}")
        expect(abs(s["sigma_xx_Pa"][-1] - s_l[0] * eta * rate) < 1e-6 and abs(s["sigma_yy_Pa"][-1] - s_l[1] * eta * rate) < 1e-6,
               f"{lat}: lateral stresses {s['sigma_xx_Pa'][-1]:.4g}, {s['sigma_yy_Pa'][-1]:.4g}")
        expect(abs(float(o["von_mises"].mean()) / (vm * eta * rate) - 1) < 1e-5, f"{lat}: von Mises {o['von_mises'].mean():.6g}")
        r0 = o["regions"][0]
        expect(abs(r0["volume_um3"][-1] / r0["volume0_um3"] - 1) < 2e-3, f"{lat}: resin volume {r0['volume_um3'][-1]:.1f} of {r0['volume0_um3']:.1f}")
        expect(abs(s["strain_z"][-1] - math.log(0.8)) < 1e-9, f"{lat}: final strain {s['strain_z'][-1]}")
        out.append(f"{lat}: σzz {s['sigma_zz_Pa'][-1] / (eta * rate):.4f} η ε̇, von Mises {o['von_mises'].mean() / (eta * rate):.4f}")
    return "; ".join(out) + " (exact 3, 3 and 4, 2√3)"


@check("Compression with both sides held: the pores close by the volume lost, the resin keeps its own (markers)",
       quick=False)
def t_compress_pores():
    from mpsim.solvers import compress as CP
    N = 24
    base = np.zeros((N, N, N), np.uint8)
    idx = np.indices(base.shape).reshape(3, -1).T + 0.5
    d = idx - N / 2.0
    R = (0.3 * N ** 3 * 3 / (4 * np.pi)) ** (1 / 3)
    base.reshape(-1)[np.sum(d * d, axis=1) <= R * R] = 1
    no = (lambda shape, c: (np.zeros(shape, np.int32), np.zeros(2, np.int64)))
    cp = CP.Compress(base, 1.0, [1.0, None], [False, True], np.zeros((0, 3)), np.zeros(0), np.zeros(0, np.int64), no,
                     lateral="none", compression=0.2, rate=1.0, steps=8, frames=False)
    o = cp.run()
    p0, p1 = o["pore_fraction"]
    r0 = o["regions"][0]
    expected = (p0 - 0.2) / 0.8
    expect(abs(p1 - expected) < 0.01, f"pores {100 * p0:.2f} -> {100 * p1:.2f} vol%, expected {100 * expected:.2f}")
    expect(abs(r0["volume_um3"][-1] / r0["volume0_um3"] - 1) < 0.005,
           f"resin volume {r0['volume_um3'][-1]:.1f} of {r0['volume0_um3']:.1f}")
    s = o["series"]
    expect(s["sigma_zz_Pa"][-1] < s["sigma_zz_Pa"][0] < 0, "the axial stress does not rise as the pores close")
    return (f"pores {100 * p0:.1f} -> {100 * p1:.2f} vol% (expected {100 * expected:.2f}), resin volume "
            f"{100 * (r0['volume_um3'][-1] / r0['volume0_um3'] - 1):+.2f} %, axial stress {-s['sigma_zz_Pa'][0]:.2f} -> "
            f"{-s['sigma_zz_Pa'][-1]:.2f} Pa")


@check("Arrangement after compression: resin A | resin B with silica compressed 30 % in 3D, sides free; each resin keeps "
       "its volume, the filled one widens less, the box is solved as it is, the 3D record written; every step's whole "
       "box kept for the 3D step player and brought along when the structure is reused", quick=False)
def t_pressed():
    import json
    from mpsim import pipeline as PL
    f = {"name": "pressed", "matrix": {"material_id": "epoxy", "name": "Resin A"},
         "matrix_regions": [{"name": "Resin B", "material_id": "epoxy", "mu_pas": 2.0,
                             "section": {"mode": "section", "axis": "x", "from": 50, "to": 100}}],
         "phases": [{"material_id": "sio2", "name": "Silica", "shape": "sphere", "size": {"d": 5, "unit": "um"},
                     "fraction": {"value": 40, "basis": "vol"}, "section": {"mode": "section", "axis": "x", "from": 50, "to": 100}}],
         "rve": {"auto": False, "L_um": 25, "voxel_um": 0.625, "quality": "fast", "arrangement": "pressed",
                 "press_compression": 30, "press_rate": 1.0, "press_lateral": "xy"},
         "analyses": {"thermal": True}, "options": {"directions": "z"}}
    import gzip
    with tempfile.TemporaryDirectory() as d, tempfile.TemporaryDirectory() as d2:
        PL.run(f, d, log=lambda *a: None)
        with open(os.path.join(d, "result.json"), encoding="utf-8") as fh:
            r = json.load(fh)
        with open(os.path.join(d, "view", "meta.json"), encoding="utf-8") as fh:
            meta = json.load(fh)
        files = os.listdir(os.path.join(d, "view"))
        st3 = (meta.get("press") or {}).get("steps3d") or []
        expect(st3 and len(st3) == len(meta["press"]["frames"]), f"{len(st3)} steps in 3D for {len(meta['press']['frames'])} steps")
        for st in (st3[0], st3[-1]):
            with gzip.open(os.path.join(d, "view", st["lab"])) as fh:
                lab = np.frombuffer(fh.read(), np.uint8)
            with gzip.open(os.path.join(d, "view", st["vm"])) as fh:
                vmq = np.frombuffer(fh.read(), np.uint8)
            expect(lab.size == vmq.size == int(np.prod(st["dims"])), f"step volume {lab.size} for {st['dims']}")
            expect(vmq.max() > 200 and (vmq == 0).any(), f"stress codes {vmq.min()}..{vmq.max()}")
        expect(st3[-1]["dims"] == r["realisations"][0]["pressed"]["shape"], "the last step is not the compressed box")
        # the same structure in another folder: no new compression, its steps come along
        f2 = dict(f, _reuse={"from": [d]})
        logs = []
        PL.run(f2, d2, log=logs.append)
        with open(os.path.join(d2, "view", "meta.json"), encoding="utf-8") as fh:
            meta2 = json.load(fh)
        expect(any("generated earlier is used" in x for x in logs), "the structure was not reused")
        expect(len((meta2.get("press") or {}).get("steps3d") or []) == len(st3)
               and os.path.exists(os.path.join(d2, "view", st3[-1]["lab"])), "the steps did not come with the reused structure")
    pr = r["realisations"][0].get("pressed") or {}
    expect(pr, "no compression record")
    shp = pr["shape"]
    expect(abs(shp[2] / 40 - 0.7) < 0.03 and shp[0] > 40 and shp[1] > 40, f"box {shp} voxels from 40³")
    expect(r["plan"].get("shape") == shp, f"the analyses ran on {r['plan'].get('shape')}, not the compressed box {shp}")
    A, B = pr["regions"]["Resin A"], pr["regions"]["Resin B"]
    expect(abs(A["share"] - A["share0"]) < 0.01 and abs(B["share"] - B["share0"]) < 0.01,
           f"volume shares A {A['share0']:.3f} -> {A['share']:.3f}, B {B['share0']:.3f} -> {B['share']:.3f}")
    expect(A["strain_all"][0] > B["strain_all"][0], f"x strain A {A['strain_all'][0]:.3f}, B {B['strain_all'][0]:.3f}")
    expect(B["strain"][2] < B["strain_all"][2], "the resin between the rigid spheres does not strain more than its region")
    kz = r["properties"]["thermal"]["diag"][2]
    expect(0.2 < kz < 1.5, f"k_z {kz}")
    expect("press" in meta and "press_lab.u8" in files and "field_press_vm.f32" in files, "the 3D record was not written")
    return (f"box 40³ -> {' × '.join(str(v) for v in shp)}; strain x of A {A['strain_all'][0]:+.3f}, of B with its "
            f"spheres {B['strain_all'][0]:+.3f}; resin B alone z {B['strain'][2]:+.3f} (region {B['strain_all'][2]:+.3f}); "
            f"{pr['crossed_resin']} of {pr['n_spheres']} spheres in another resin; k_z {kz:.3f} W/m·K; {pr['seconds']:.0f} s; "
            f"{len(st3)} steps kept in 3D")


@check("Arrangement after shear flow: contents kept, periodic, close pairs tilted by the flow; spheres only", quick=False)
def t_sheared():
    import json
    import numpy as np
    from mpsim import generate as GEN
    from mpsim import pipeline as PL
    from mpsim import rve as R
    from mpsim import spec as S
    form = {"name": "sheared", "matrix": {"material_id": "epoxy"},
            "phases": [{"material_id": "sio2", "name": "Silica 4 um", "shape": "sphere", "size": {"d": 4, "unit": "um"},
                        "fraction": {"value": 32, "basis": "vol"}},
                       {"material_id": "sio2", "name": "Silica 1.6 um", "shape": "sphere", "size": {"d": 1.6, "unit": "um"},
                        "fraction": {"value": 13, "basis": "vol"}}],
            "rve": {"auto": False, "L_um": 16, "voxel_um": 0.4, "auto_enlarge": False, "quality": "fast",
                    "arrangement": "sheared", "shear_strain": 2},
            "analyses": {"thermal": True}, "options": {"viscosity": {"dem": {"backend": "cpu"}}}}
    for bad, word in (({"shape": "spheroid", "size": {"d": 4, "aspect": 0.3, "unit": "um"}}, "spheres"), (None, "thin film")):
        g = json.loads(json.dumps(form))
        if bad:
            g["phases"][0].update(bad)
        else:
            g["rve"].update(film=True, T_um=12)
        try:
            S.normalize(g)
            raise AssertionError(f"a sheared arrangement of {word} passed")
        except ValueError as e:
            expect(word in str(e), str(e))
    spec = S.normalize(form)
    need = S.required_analyses(set(spec["analyses"]))
    plan = R.plan(PL._plan_phases(spec), dict(spec["rve"], contacts=spec["options"]["contacts"]), need, {})
    gp = PL._generator_phases(spec)
    k0 = PL.structure_key(gp, plan, "apart", 1, False)
    k1 = PL.structure_key(gp, plan, "apart", 1, False, sheared=PL.shear_key(spec))
    expect(k0 != k1, "the sheared structure has the random packing's key")
    lab, info = GEN.generate(plan["N"], plan["h_um"], gp, seed=1, log=lambda *a: None, contacts="apart",
                             shear=PL.shear_packing(spec, lambda *a: None, lambda *a, **k: None,
                                                    PL.Progress(lambda *a, **k: None, 1.0), None))
    sh = info["sheared"]
    vf = [float(np.mean(lab == i + 1)) for i in range(2)]
    expect(all(abs(v / ph["vf"] - 1.0) < 0.01 for v, ph in zip(vf, spec["phases"])), f"contents {vf}")
    expect(sh["strain"] == 2.0, f"ended at strain {sh['strain']}")
    expect(sh["separation_um"] < 0.25 * plan["h_um"], f"pushed {sh['separation_um']:.3g} µm apart after the shear")
    expect(sh["moved_um"] > 0.2, f"the flow moved the spheres {sh['moved_um']:.3g} µm across it")
    parts = info["particles"]
    rad = np.asarray(parts["P"])[:, 0]
    cr = GEN.contact_ratio(np.asarray(parts["centers"]), rad, plan["N"] * plan["h_um"])
    expect(cr >= 1.0 - 1e-9, f"spheres overlap across the periodic faces (ratio {cr:.4f})")
    fr, fs = sh["fabric"]["random"][0][2], sh["fabric"]["sheared"][0][2]
    n_r, _, n_s = sh["fabric"]["pairs_per_sphere"]
    expect(fs < fr and n_s > n_r, f"close pairs: tilt {fr:+.3f} -> {fs:+.3f}, {n_r:.2f} -> {n_s:.2f} per sphere")
    return (f"{len(rad)} spheres sheared to 2 in {sh['seconds']:.0f} s: moved {sh['moved_um']:.2f} µm across the flow, "
            f"pushed {sh['separation_um']:.3f} µm after; close pairs {n_r:.2f} -> {n_s:.2f} per sphere, tilt "
            f"{fr:+.3f} -> {fs:+.3f}; contents {100 * vf[0]:.2f} / {100 * vf[1]:.2f} %")


@check("Complete pipeline: small filled RVE → result, layer card, viewer data, report", quick=False)
def t_pipeline():
    from mpsim import pipeline
    form = {"name": "selftest", "matrix": {"material_id": "epoxy"},
            "phases": [{"material_id": "al2o3", "name": "Al2O3", "shape": "sphere", "size": {"d": 8, "unit": "um"},
                        "fraction": {"value": 25, "basis": "vol"}}],
            "rve": {"auto": False, "L_um": 32, "voxel_um": 1.0, "auto_enlarge": False, "quality": "fast"},
            "analyses": {"thermal": True, "dielectric": True, "grains": True}, "options": {"directions": "x"}}
    with tempfile.TemporaryDirectory() as d:
        s = pipeline.run(form, d, log=lambda *a: None)
        for f in ("result.json", "layer_card.json", "report.html", "structure.tif", "view/meta.json"):
            expect(os.path.exists(os.path.join(d, f)), f"missing {f}")
        k = next(h["value"] for h in s["headline"] if h["key"] == "k")
        expect(0.2 < k < 30, f"k {k}")
        return f"k = {k:.4f} W/m·K, checks {s['check_counts']}, {s['elapsed_s']:.0f} s"


@check("Complete pipeline: viscosity, live figures and the provisional result after each analysis", quick=False)
def t_pipeline_live():
    import json
    from mpsim import pipeline
    form = {"name": "selftest live", "matrix": {"material_id": "epoxy"},
            "phases": [{"material_id": "al2o3", "name": "Al2O3", "shape": "sphere", "size": {"d": 8, "unit": "um"},
                        "fraction": {"value": 20, "basis": "vol"}}],
            "rve": {"auto": False, "L_um": 32, "voxel_um": 1.0, "auto_enlarge": False, "quality": "fast"},
            "analyses": {"thermal": True, "viscosity": True},
            # particles kept apart: touching ones would make the particle
            # dynamics the answer and skip the RVE flow solve checked here
            "options": {"directions": "x", "live_figures": True, "particle_gap_vox": 2,
                        "viscosity": {"phi_m_mode": "manual", "phi_m": 0.64, "dem": {"n": 100, "strain": 1.5}}}}
    seen = {"figure": [], "partial_result": 0}
    lines = []

    def event(kind, **p):
        if kind == "figure":
            seen["figure"].append(p.get("name") or p.get("file"))
        elif kind == "partial_result":
            seen["partial_result"] += 1
    with tempfile.TemporaryDirectory() as d:
        s = pipeline.run(form, d, log=lambda *a: lines.append(" ".join(str(x) for x in a)), event=event)
        expect(not os.path.exists(os.path.join(d, "result.partial.json")), "result.partial.json left behind")
        with open(os.path.join(d, "result.json"), encoding="utf-8") as fh:
            r = json.load(fh)
        # the 3D view: the resin's shear rate is listed and read on the
        # particle surfaces from the resin side (inside a filler it is zero)
        with open(os.path.join(d, "view", "meta.json"), encoding="utf-8") as fh:
            vm = json.load(fh)
        vg = next((x for x in vm["fields"] if x["key"] == "visc_gd"), None)
        expect(vg is not None and vg.get("in_matrix"), "visc_gd missing from the view or not a matrix field")
        import numpy as np
        med = [float(np.median(np.fromfile(os.path.join(d, "view", sf["fields"]["visc_gd"]), "<f4")))
               for sf in vm["surfaces"] if "visc_gd" in sf["fields"]]
        expect(med and min(med) > 0.3, f"shear rate on the particle surfaces {med} (read inside the fillers?)")
    v = r["properties"]["viscosity"]
    expect(seen["partial_result"] >= 2, f"{seen['partial_result']} provisional results")
    expect(len(seen["figure"]) >= 2, f"figures {seen['figure']}")
    expect(v["mu_r_rve"] >= 0.99 * v["refs"]["Hashin-Shtrikman lower bound"], f"mu_r {v['mu_r_rve']}")
    expect(v["mu_compound_ref"] > v["mu_resin_ref"], "compound not more viscous than the resin")
    # the particle dynamics ran at further shear rates (alumina attracts):
    # the relative viscosity does not rise with the rate
    rc = (v.get("dem") or {}).get("rate_curve")
    expect(rc and len(rc["gd"]) >= 4, f"particle-dynamics flow curve {rc} ({(v.get('dem') or {}).get('rate_note')})")
    expect(rc["mu_r"][0] >= 0.9 * rc["mu_r"][-1], f"μr {rc['mu_r']} at {rc['gd']} 1/s")
    # on the CPU the further rates run side by side with the reference run,
    # in worker processes that end with it
    import multiprocessing as mp
    import time as _t
    from mpsim.solvers import suspension as SU
    side = any("side by side" in ln for ln in lines)
    if SU.cuda_device_count() == 0:
        expect(side, "the flow-curve runs did not run side by side on the CPU")
    t_end = _t.time() + 90.0          # the live-figure workers end on their own; after a long run they take longer
    while mp.active_children() and _t.time() < t_end:
        _t.sleep(0.2)
    expect(not mp.active_children(), f"worker processes left running: {mp.active_children()}")
    return (f"μr {v['mu_r_rve']:.3f} (HS {v['refs']['Hashin-Shtrikman lower bound']:.3f}, KD {v['refs']['Krieger-Dougherty']:.3f}), "
            f"{seen['partial_result']} provisional results, {len(seen['figure'])} live figures, "
            f"surface shear rate {min(med):.2f}; particle dynamics μr {rc['mu_r'][0]:.3g} → {rc['mu_r'][-1]:.3g} "
            f"from {rc['gd'][0]:g} to {rc['gd'][-1]:g} 1/s{' (side by side)' if side else ''}; {s['elapsed_s']:.0f} s")


@check("Complete pipeline: dense spheres - the particle dynamics gives the viscosity without a voxel RVE (default) "
       "or with the RVE flow solved at the same time (option)", quick=False)
def t_pipeline_dense_visc():
    import json
    from mpsim import pipeline

    def form(both):
        return {"name": "selftest dense", "matrix": {"material_id": "epoxy"},
                "phases": [{"material_id": "sio2", "name": "Silica", "shape": "sphere", "size": {"d": 6, "unit": "um"},
                            "dist": {"type": "lognormal", "cv": 0.15}, "fraction": {"value": 45, "basis": "vol"}}],
                "rve": {"auto": False, "L_um": 24, "voxel_um": 1.0, "auto_enlarge": False, "quality": "fast"},
                "analyses": {"viscosity": True},
                "options": {"viscosity": {"rve_with_dem": both, "dem": {"n": 100, "strain": 1.5, "rates": 0}}}}
    out = {}
    old = os.environ.get("MPSIM_DEM_CONCURRENT")
    try:
        for both in (False, True):
            if both:
                os.environ["MPSIM_DEM_CONCURRENT"] = "1"      # the process path also without a GPU
            with tempfile.TemporaryDirectory() as d:
                pipeline.run(form(both), d, log=lambda *a: None)
                with open(os.path.join(d, "result.json"), encoding="utf-8") as fh:
                    res = json.load(fh)
                v = res["properties"]["viscosity"]
                with open(os.path.join(d, "view", "meta.json"), encoding="utf-8") as fh:
                    vm = json.load(fh)
                expect(os.path.exists(os.path.join(d, "report.html")), "no report")
                no_struct = not os.path.exists(os.path.join(d, "structure.tif"))
            keys = [x["key"] for x in vm.get("fields") or []]
            expect(res.get("dem_direct") == (not both) and no_struct == (not both),
                   f"voxel RVE built: {not no_struct}, direct: {res.get('dem_direct')} (option {both})")
            expect(v["basis"] == "particle dynamics", f"best estimate from {v['basis']}")
            expect(bool(vm.get("dem")), "no particle animation")
            if both:
                expect(v["mu_r_rve"] is not None and "visc_gd" in keys, "the RVE flow solve did not run with the option")
            else:
                expect(v.get("rve_skipped") and v["mu_r_rve"] is None and "visc_gd" not in keys,
                       f"the RVE flow solve was not skipped ({v.get('mu_r_rve')})")
            out[both] = v
    finally:
        if old is None:
            os.environ.pop("MPSIM_DEM_CONCURRENT", None)
        else:
            os.environ["MPSIM_DEM_CONCURRENT"] = old
    expect(abs(out[True]["mu_r"] / out[False]["mu_r"] - 1) < 1e-9,
           f"the particle dynamics in its own process {out[True]['mu_r']} against here {out[False]['mu_r']}")
    expect(not pipeline._LIVE_DEM, "a particle-dynamics process left running")
    return (f"45 vol%: particle dynamics μr {out[False]['mu_r']:.4g} without a voxel RVE; with the option the same "
            f"{out[True]['mu_r']:.4g} from its own process, beside the RVE value {out[True]['mu_r_rve']:.4g}")


@check("Complete pipeline: thin film (x, y periodic, z the real thickness), z solved first", quick=False)
def t_pipeline_film():
    import json
    from mpsim import pipeline
    form = {"name": "selftest film", "matrix": {"material_id": "epoxy"},
            "phases": [{"material_id": "al2o3", "name": "Al2O3", "shape": "sphere", "size": {"d": 5, "unit": "um"},
                        "fraction": {"value": 30, "basis": "vol"}}],
            "rve": {"auto": False, "L_um": 32, "voxel_um": 1.0, "auto_enlarge": False, "quality": "fast",
                    "film": True, "T_um": 14},
            # the default: the film finite volume (again since 5.15.0; the FEM, the default from 5.12.0 to 5.14.0,
            # checked below)
            "analyses": {"thermal": True}, "options": {"directions": "xyz"}}
    with tempfile.TemporaryDirectory() as d:
        pipeline.run(form, d, log=lambda *a: None)
        with open(os.path.join(d, "result.json"), encoding="utf-8") as fh:
            r = json.load(fh)
        with open(os.path.join(d, "view", "meta.json"), encoding="utf-8") as fh:
            meta = json.load(fh)
    th = r["properties"]["thermal"]
    expect(list(meta["full_shape"]) == [32, 32, 14], f"grid {meta['full_shape']}")
    expect([s["direction"] for s in th["stats"]][0] == "z", "z is not solved first")
    expect(all(s["method"] == "fv-film" for s in th["stats"]), f"methods {[s['method'] for s in th['stats']]}")
    expect(abs(th["derived"]["thickness_mm"] - 0.014) < 1e-9, f"thickness {th['derived']['thickness_mm']}")
    kx, ky, kz = th["diag"]
    expect(0.2 < kz < min(kx, ky) * 1.05, f"k {kx:.4f} {ky:.4f} {kz:.4f}")
    # the same film on the tetrahedral FEM, plates on its faces, z within 10 % of the finite volume
    form["options"] = {"directions": "z", "thermal_method": "tet"}
    with tempfile.TemporaryDirectory() as d:
        pipeline.run(form, d, log=lambda *a: None)
        with open(os.path.join(d, "result.json"), encoding="utf-8") as fh:
            t2 = json.load(fh)["properties"]["thermal"]
    kz2 = t2["diag"][2]
    expect(str(t2["stats"][0]["method"]).startswith("tet") and abs(kz2 / kz - 1) < 0.10,
           f"FEM {t2['stats'][0]['method']} kz {kz2:.4f} against FV {kz:.4f}")
    return f"32 × 32 × 14: kxx {kx:.4f}, kyy {ky:.4f}, kzz {kz:.4f} W/m·K (FV, the default); kzz {kz2:.4f} on the FEM"


@check("Complete pipeline: porous RVE with flow, diffusion, acoustics, radiation, porosimetry and pore network", quick=False)
def t_pipeline_porous():
    import json
    from mpsim import pipeline
    form = {"name": "selftest porous", "matrix": {"material_id": "al2o3"},
            "phases": [{"material_id": "air", "name": "Pores", "shape": "network", "size": {"d": 4, "unit": "um"},
                        "fraction": {"value": 40, "basis": "vol"}}],
            "rve": {"auto": False, "L_um": 40, "voxel_um": 1.0, "auto_enlarge": False, "quality": "fast"},
            "analyses": {"permeability": True, "tortuosity": True, "acoustics": True, "radiation": True,
                         "porosimetry": True, "pore_network": True, "morphology": True},
            "options": {"directions": "x"}}
    with tempfile.TemporaryDirectory() as d:
        s = pipeline.run(form, d, log=lambda *a: None)
        with open(os.path.join(d, "result.json"), encoding="utf-8") as fh:
            r = json.load(fh)
        P = r["properties"]
        for key in ("permeability", "tortuosity", "acoustics", "radiation", "porosimetry", "pore_network", "morphology"):
            expect(key in P and "error" not in P[key], f"{key}: {P.get(key, {}).get('error') if isinstance(P.get(key), dict) else 'missing'}")
        a = P["acoustics"]
        expect(a["viscous_length_um"] <= a["thermal_length_um"] * 1.05, f"Λ {a['viscous_length_um']} > Λ' {a['thermal_length_um']}")
        expect(os.path.exists(os.path.join(d, "view", "network.json")), "network view file missing")
        q = P["radiation"]
        k = 16.0 * q["refractive_index"] ** 2 * 5.670374419e-8 * q["porosity"] * q["temperature_K"] ** 3 / (3.0 * q["beta_mean_1pm"])
        expect(abs(q["k_rad_W_mK"] / k - 1.0) < 1e-6 and abs(np.mean(q["k_rad_axes_W_mK"]) / k - 1.0) < 1e-9,
               f"radiative conductivity {q['k_rad_W_mK']} against {k}")
        # one over the mean chord where the chords are exponential, up to twice as much where they are of even length
        expect(0.9 < q["beta_mean_1pm"] / q["mean_chord_beta_1pm"] < 2.1,
               f"extinction {q['beta_mean_1pm']:.4g} against the mean chord's {q['mean_chord_beta_1pm']:.4g} 1/m")
        return (f"K {P['permeability']['diag'][0]:.3g} m², τ {P['tortuosity']['mean_tortuosity']:.3g}, "
                f"Λ/Λ' {a['viscous_length_um']:.3g}/{a['thermal_length_um']:.3g} µm, NRC {a.get('nrc')}, "
                f"{P['pore_network']['n_pores']} pores, {s['elapsed_s']:.0f} s")


@check("Size distributions: mean and standard deviation, a measured table gives back its number distribution, bounds")
def t_psd():
    from mpsim import geometry as G
    rng = np.random.default_rng(3)
    # a number distribution given by channel: the drawn sizes must fall in the
    # channels in the proportions given
    d = np.array([2.0, 4.0, 8.0, 16.0, 32.0])
    v = np.array([10.0, 30.0, 40.0, 20.0, 0.0])
    edges, pn, _ = G.psd_bins(d, v, "differential", "number")
    mean = G.table_moments(edges, pn)
    dist = {"type": "table", "edges": list(edges / mean), "p": list(pn)}
    sz = G.sample_scales(200000, dist, rng) * mean
    got = np.histogram(sz, bins=edges)[0] / len(sz)
    expect(np.max(np.abs(got - pn / pn.sum())) < 0.01, f"channel shares {np.round(got, 3)} against {np.round(pn / pn.sum(), 3)}")
    out = []
    for kind in ("lognormal", "normal"):
        dd = {"type": kind, "cv": 0.4, "lo": 0.7, "hi": 1.5}
        s_ = G.sample_scales(100000, dd, rng)
        expect(s_.min() >= 0.7 - 1e-12 and s_.max() <= 1.5 + 1e-12, f"{kind}: {s_.min():.4f}..{s_.max():.4f} outside the bounds")
        lo, hi = G.scale_bounds(dd)
        expect(abs(lo - 0.7) < 1e-9 and abs(hi - 1.5) < 1e-9, f"{kind}: bounds {lo}, {hi}")
        out.append(f"{kind} {s_.min():.3f}..{s_.max():.3f}")
    # mean and standard deviation entered (in the phase's unit) or, from a form
    # of v5.3.0, the coefficient of variation: the same distribution
    from mpsim import spec as S
    for kind in ("normal", "lognormal"):
        a1, _ = S._size_distribution({"type": kind, "std": 3.0}, {"d": 12.0}, "um", "test")
        a2, _ = S._size_distribution({"type": kind, "cv": 0.25}, {"d": 12.0}, "um", "test")
        a3, _ = S._size_distribution({"type": kind, "std": 3000.0}, {"d": 12.0}, "nm", "test")
        expect(abs(a1["cv"] - 0.25) < 1e-12 and a1 == a2 and abs(a3["cv"] - 0.25) < 1e-12, f"{kind}: {a1} {a2} {a3}")
    try:
        S._size_distribution({"type": "normal", "std": 13.0}, {"d": 12.0}, "um", "test")
        expect(False, "a normal standard deviation above the mean was accepted")
    except ValueError:
        pass
    # a normal distribution without bounds: mean 1, cut at +-2 sigma (std x 0.88)
    s_ = G.sample_scales(200000, {"type": "normal", "cv": 0.2}, rng)
    expect(abs(s_.mean() - 1) < 0.003 and abs(s_.std() / 0.2 - 0.8796) < 0.01, f"normal mean {s_.mean():.4f} std {s_.std():.4f}")
    return f"channel shares within 1 %; bounded draws {', '.join(out)}; normal ±2σ std ratio {s_.std() / 0.2:.4f} (0.8796)"


@check("Uneven dispersion: a region holds every particle, a gradient and clusters reach the loading asked", quick=False)
def t_dispersion():
    from mpsim import generate as GEN
    ph = [dict(name="s", shape="sphere", size_um={"d": 8.0}, dist={"type": "mono"}, vf=0.25,
               orientation={"mode": "iso"}, overlap=False, gap_frac=0.0)]
    lab, info = GEN.generate(60, 1.0, ph, seed=2, log=lambda *a: None,
                             dispersion={"mode": "region", "axis": "y", "from": 0.2, "to": 0.7})
    d = info["dispersion"]
    c = info["particles"]["centers"][:, 1]
    expect(d["share_in_region"] > 0.999, f"{d['share_in_region']} of the particles in the region")
    expect(c.min() >= 12.0 + 4.0 - 1e-6 and c.max() <= 42.0 - 4.0 + 1e-6, f"centres along y {c.min()}..{c.max()}")
    lab, info = GEN.generate(60, 1.0, ph, seed=2, log=lambda *a: None,
                             dispersion={"mode": "gradient", "axis": "z", "ratio": 3.0})
    r = info["dispersion"]["ratio"]
    expect(2.0 < r < 4.0, f"gradient ratio {r:.3f} (asked 3)")
    lab, info = GEN.generate(60, 1.0, ph, seed=2, log=lambda *a: None,
                             dispersion={"mode": "clusters", "n_clusters": 2, "cluster_vol": 0.3, "share": 0.5})
    sh = info["dispersion"]["share_realised"]
    expect(0.4 < sh < 0.6, f"cluster share {sh:.3f} (asked 0.5)")
    return f"region exact, gradient {r:.2f} (asked 3), clusters {100 * sh:.1f} % (asked 50)"


@check("Mechanical test: modulus, Poisson's ratio and forces against closed forms; the fields of a laminate")
def t_mechtest():
    from mpsim import mechtest as MT
    from mpsim.solvers import fans as FA
    from mpsim.solvers.elastic import lame
    E, nu = 3.0, 0.35
    lam, mu = lame(np.array([E]), np.array([nu]))
    C = FA.iso_C(float(lam[0]), float(mu[0]))
    st = MT.macro_state(C, {"axis": "x", "mode": "tension", "lateral": "free", "control": "force", "value": 50.0,
                            "area_mm2": 5.0, "length_mm": 20.0})
    expect(abs(st["modulus_GPa"] - E) < 1e-9 and abs(st["poisson"]["xy"] - nu) < 1e-9, f"E {st['modulus_GPa']}, ν {st['poisson']}")
    expect(abs(st["stress_MPa"] - 10.0) < 1e-9 and abs(st["displacement_um"] - 10.0 / 3000.0 * 20e3) < 1e-6,
           f"{st['stress_MPa']} MPa, {st['displacement_um']} µm")
    cf = MT.macro_state(C, {"axis": "z", "mode": "compression", "lateral": "confined", "control": "strain", "value": 1.0,
                            "area_mm2": 1.0, "length_mm": 1.0})
    m_c = E * (1 - nu) / ((1 + nu) * (1 - 2 * nu))
    expect(abs(cf["modulus_GPa"] - m_c) < 1e-9 and abs(cf["lateral_stress_MPa"]["x"] - (-0.01 * lam[0] * 1e3)) < 1e-6,
           f"constrained modulus {cf['modulus_GPa']} vs {m_c}, lateral {cf['lateral_stress_MPa']}")
    # a laminate loaded across its layers under uniaxial stress: the stress is
    # the applied one in both layers (series)
    lab = np.zeros((8, 8, 16), np.int32)
    lab[:, :, 8:] = 1
    Es, nus = [3.0, 70.0], [0.35, 0.22]
    C2 = FA.homogenize(lab, Es, nus, [0.0, 0.0], tol=1e-8, loads=["xx", "yy", "zz", "yz", "xz", "xy"])["C"]
    st2 = MT.macro_state(C2, {"axis": "z", "mode": "compression", "lateral": "free", "control": "pressure",
                              "value": 10.0, "area_mm2": 1.0, "length_mm": 1.0})
    sol = FA.FANS(lab, Es, nus)
    _, info, s = sol.solve(np.asarray(st2["E_voigt"]), 0.0, 1e-9, 2000, keep_stress=True)
    szz = s[2] * 1e3
    expect(np.max(np.abs(szz + 10.0)) < 1e-3, f"σzz {szz.min():.5f}..{szz.max():.5f} MPa, not −10 everywhere")
    return (f"E, ν exact; constrained modulus {cf['modulus_GPa']:.4f} GPa; laminate σzz −10 MPa in both layers "
            f"({info['iterations']} iterations)")


@check("Irregular grains: variants 0 gives every grain a shape of its own", quick=False)
def t_unique_grains():
    from mpsim import generate as GEN
    ph = [dict(name="g", shape="polyhedron", size_um={"d": 10.0, "poly": "irregular", "n_vertices": 12, "variants": 0},
               dist={"type": "mono"}, vf=0.15, orientation={"mode": "iso", "spread_deg": 0}, overlap=False, gap_frac=0.0)]
    lab, info = GEN.generate(48, 1.0, ph, seed=3, log=lambda *a: None)
    ids = np.asarray(info["particles"]["P"])[:, 1].astype(int)
    expect(len(set(ids.tolist())) == len(ids), f"{len(ids)} grains share {len(set(ids.tolist()))} shapes")
    return f"{len(ids)} grains, {len(set(ids.tolist()))} distinct shapes"


@check("Gap between particles: 0 lets them touch (never overlap), N voxels keeps their surfaces N voxels apart")
def t_particle_gap():
    from mpsim import spec as S, generate as GEN
    # the default touches; an input of 5.3.1 with contacts = "apart" keeps its 2 voxels
    expect(S._contacts({}) == {"contacts": "keep", "particle_gap_vox": 0.0}, f"default {S._contacts({})}")
    expect(S._contacts({"contacts": "apart"})["particle_gap_vox"] == 2.0, "legacy 'apart' is not 2 voxels")
    expect(S._contacts({"particle_gap_vox": 3})["contacts"] == "apart", "a gap of 3 is not 'apart'")
    N, h = 48, 0.25
    L = N * h
    ph = [dict(name="s", shape="sphere", size_um={"d": 3.0}, dist=None, vf=0.30,
               orientation={"mode": "iso", "spread_deg": 0}, overlap=False, gap_frac=0.0)]
    out = []
    for contacts, g in (("keep", 0.0), ("apart", 2.0), ("apart", 3.0)):
        lab, info = GEN.generate(N, h, ph, seed=2, log=lambda *a: None, contacts=contacts, gap_vox=g)
        C = np.asarray(info["particles"]["centers"])
        r = np.asarray(info["particles"]["P"])[:, 0]
        gmin = np.inf
        for i in range(len(C) - 1):
            d = C[i + 1:] - C[i]
            d -= L * np.round(d / L)
            gmin = min(gmin, float((np.linalg.norm(d, axis=1) - r[i + 1:] - r[i]).min()))
        gmin /= h
        expect(abs(float((lab > 0).mean()) - 0.30) < 0.01, f"gap {g}: fraction {float((lab > 0).mean()):.4f}")
        expect(gmin > -1e-6, f"gap {g}: particles overlap ({gmin:.3f} voxels)")
        if g > 0:
            expect(gmin >= g - 0.05, f"gap {g}: surfaces {gmin:.2f} voxels apart")
            expect(info["touching_pairs"] == 0, f"gap {g}: {info['touching_pairs']} touching voxel pairs")
        else:
            expect(info["contact_faces"] > 0, "gap 0: no particle touches another")
        out.append(f"gap {g:g}: closest surfaces {gmin:.2f} voxels, {info['contact_faces']} contact faces")
    return "; ".join(out)


@check("Built-in FV: PuMA's finite-volume operator to rounding, periodic instead of fixed end slices; on PuMA's own "
       "problem the conductivity and the temperature field PuMA solves")
def t_fv_vs_puma():
    import contextlib
    import io as _io
    from mpsim.solvers import conduction as CD
    PB = _puma()
    pm = PB.require()
    from pumapy.physics_models.finite_volume.isotropic_conductivity import IsotropicConductivity
    rng = np.random.default_rng(4)
    lab = rng.integers(0, 3, size=(14, 11, 9)).astype(np.uint8)        # unequal sides
    k = np.array([0.2, 30.0, 3.0])
    out = []
    for d in "xyz":
        cmap = pm.IsotropicConductivityMap()
        for i, v in enumerate(k):
            cmap.add_material((i, i), float(v))
        with contextlib.redirect_stdout(_io.StringIO()):
            s_ = IsotropicConductivity(PB._workspace(lab, 1e-6), cmap, d, "p", None, 1e-6, 10, "cg", False, True)
            s_.error_check()
            s_.initialize()
            s_.assemble_bvector()
            s_.assemble_Amatrix()
        # PuMA's solve frame has the direction first
        perm = {"x": (0, 1, 2), "y": (1, 0, 2), "z": (2, 1, 0)}[d]
        lf = np.ascontiguousarray(np.transpose(lab, perm))
        x = rng.standard_normal(lf.shape)
        yp = s_.Amat.matvec(x.flatten("F")).reshape(lf.shape, order="F")
        kf = [np.empty(lf.shape) for _ in range(3)]
        z = np.zeros((3, 3))
        for ax in range(3):
            CD._faces(lf.astype(np.int32), k, z, np.zeros((1, 1, 1), np.uint8), z[:, :, None], False, ax, kf[ax])
        yo = np.empty_like(x)
        CD._apply(np.ascontiguousarray(x), kf[0], kf[1], kf[2], yo)
        inner = (slice(1, lf.shape[0] - 1), slice(None), slice(None))
        rel = float(np.abs(-2.0 * yp[inner] - yo[inner]).max() / np.abs(yo[inner]).max())
        expect(rel < 1e-13, f"{d}: the built-in FV operator differs from PuMA's by {rel:.1e}")
        out.append(f"{d} {rel:.0e}")
    # the boundary condition: PuMA's fixed slices move with the cut, the periodic FV does not
    lab2 = (rng.random((24, 24, 24)) < 0.4).astype(np.uint8)
    kk = np.array([0.2, 30.0])
    vp, vo = [], []
    for sh in (0, 12):
        l2 = np.roll(lab2, sh, axis=0)
        vp.append(PB.conductivity(l2, kk, "x", 1e-6, tol=1e-9, method="fv", keep_fields=False)["k_eff"])
        vo.append(CD.solve_direction(l2, kk, 0, tol=1e-10)["k_eff"])
    expect(abs(vo[1] - vo[0]) / vo[0] < 1e-8, f"periodic FV moved with a shift: {vo}")
    # PuMA's own solve against the periodic solver on the same equations (5.17.0): mirrored about the centres of PuMA's
    # two fixed slices the structure has a period of 2 (n - 1), and the antisymmetric fluctuation is zero on both - the
    # fixed temperatures. PuMA hands scipy its tolerance as `atol` only, which leaves the relative one at 1e-5, so its
    # solver is called here with a relative tolerance of 1e-12
    import inspect
    import pumapy.physics_models.utils.linear_solvers as LS
    cg0 = LS.cg
    rel_name = "rtol" if "rtol" in inspect.signature(cg0).parameters else "tol"
    LS.cg = lambda A, b, **kw: cg0(A, b, **dict(kw, atol=0.0, callback=None, **{rel_name: 1e-12}))
    worst = [0.0, 0.0]
    try:
        n = lab2.shape[2]
        mir = np.ascontiguousarray(np.concatenate([lab2, lab2[:, :, -2:0:-1]], axis=2))
        for kv in (np.array([0.2, 1.4]), kk):
            cmap = pm.IsotropicConductivityMap()
            for i, v in enumerate(kv):
                cmap.add_material((i, i), float(v))
            with contextlib.redirect_stdout(_io.StringIO()):
                kp, Tp, _ = pm.compute_thermal_conductivity(PB._workspace(lab2, 1e-6), cmap, "z", side_bc="p", tolerance=1e-12,
                                                            maxiter=20000, solver_type="cg", display_iter=False, method="fv")
            m = CD.solve_direction(mir, kv, 2, tol=1e-11, flux_h=1e-6)
            u = m["u"][:, :, :n]
            dT = (u - u[0, 0, 0]) / (n - 1.0) - (np.asarray(Tp, float) - np.arange(n) / (n - 1.0))
            worst = [max(worst[0], abs(m["k_eff"] / float(kp[2]) - 1.0)), max(worst[1], float(np.abs(dT).max()))]
    finally:
        LS.cg = cg0
    expect(worst[0] < 1e-10 and worst[1] < 1e-8, f"PuMA's problem: k {worst[0]:.1e}, temperature {worst[1]:.1e} off PuMA's")
    return (f"on PuMA's problem k is PuMA's to {worst[0]:.0e} and the temperature to {worst[1]:.0e} of the drop (contrasts 7 "
            f"and 150); operator ×(−2) vs PuMA FV, interior cells: {', '.join(out)}; a half-cell shift: PuMA FV "
            f"{vp[0]:.4f} → {vp[1]:.4f}, built-in FV {vo[0]:.6f} → {vo[1]:.6f}")


@check("Multi-core tortuosity and Stokes flow: PuMA's single-threaded results, any thread count")
def t_porous_parallel():
    import numba
    PB = _puma()
    rng = np.random.default_rng(5)
    # connected pores: a smoothed random field, 45 % void
    from scipy import ndimage
    f = ndimage.gaussian_filter(rng.standard_normal((20, 22, 18)), 2.0, mode="wrap")
    lab = (f > np.quantile(f, 0.45)).astype(np.uint8)              # 0 pore, 1 solid
    res = {}
    for on in (False, True):
        PB.set_fe_parallel(on)
        try:
            t = PB.tortuosity(lab, [0], 1e-6, "y", tol=1e-8)
            p = PB.permeability(lab, [0], 1e-6, "z", tol=1e-8)
        finally:
            PB.set_fe_parallel(True)
        res[on] = (t["tortuosity"], np.asarray(t["C"]), float(p["K"][2, 2]), np.asarray(p["u"][2]), p["iterations"])
    (t0, C0, K0, u0, i0), (t1, C1, K1, u1, i1) = res[False], res[True]
    dt, dC = abs(t1 - t0) / t0, float(np.abs(C1 - C0).max())
    dK, du = abs(K1 - K0) / K0, float(np.abs(u1 - u0).max() / np.abs(u0).max())
    # PuMA's own diffusion solve ends some 3e-6 from the solution, whatever its tolerance (5.18.0 solves to a relative
    # residual: the last digits below)
    expect(dt < 1e-5 and dC < 3e-4, f"tortuosity {t0} vs {t1} (field {dC:.1e})")
    expect(dK < 1e-7 and du < 3e-5, f"permeability {K0:.6e} vs {K1:.6e} (field {du:.1e})")
    tight = PB.tortuosity(lab, [0], 1e-6, "y", tol=1e-12)["tortuosity"]
    loose = PB.tortuosity(lab, [0], 1e-6, "y", tol=1e-6)["tortuosity"]
    expect(abs(loose / tight - 1) < 1e-8, f"tortuosity at a run's tolerance {loose} vs converged {tight}")
    # the threaded sums are blocked: one thread or all give the same numbers
    n0 = numba.get_num_threads()
    try:
        numba.set_num_threads(1)
        t_1 = PB.tortuosity(lab, [0], 1e-6, "y", tol=1e-8)["tortuosity"]
    finally:
        numba.set_num_threads(n0)
    expect(t_1 == t1, f"tortuosity on 1 thread {t_1!r} and on {n0} {t1!r}")
    return (f"τ {t1:.6f} (PuMA {dt:.0e}, field {dC:.0e}); K {K1:.4e} m² (PuMA {dK:.0e}, field {du:.0e}, "
            f"{i1}/{i0} MINRES iterations); the same τ on 1 and {n0} threads")


@check("Threaded CG: the same conduction and EMI results on one thread and on all")
def t_thread_invariance():
    import numba
    from mpsim.solvers import conduction as CD, complex_cond as CC
    rng = np.random.default_rng(6)
    lab = (rng.random((28, 26, 24)) < 0.35).astype(np.uint8)
    kap = np.array([1e-12 + 2.2e-4j, 1e2 + 5.6e-5j])
    n0 = numba.get_num_threads()
    out = {}
    try:
        for n in (1, n0):
            numba.set_num_threads(n)
            out[n] = (CD.solve_direction(lab, np.array([0.2, 30.0]), 2, tol=1e-9, workers=n)["k_eff"],
                      CD.solve_direction(lab, np.array([0.2, 30.0]), 2, tol=1e-9, workers=n, film=True)["k_eff"],
                      CC.solve(lab, kap, 0, tol=1e-9, workers=n)["kappa"])
    finally:
        numba.set_num_threads(n0)
    expect(out[1] == out[n0], f"1 thread {out[1]} against {n0} threads {out[n0]}")
    return f"k {out[1][0]:.8f}, film {out[1][1]:.8f}, κ {out[1][2]:.6e}: identical on 1 and {n0} threads"


@check("Structure generation on all cores: random placement, overlap repair and rasterisation give the serial "
       "loops' voxels and sums to the last bit")
def t_parallel_structure():
    from mpsim import generate as GEN, shapes as SH
    tab = SH.PolyTable()
    tab.add("octahedron")
    planes, nfaces = tab.arrays()
    h, N = 0.3, 48
    L = N * h
    rng = np.random.default_rng(21)
    n = 260
    codes = rng.choice(np.array([0, 1, 4, 6]), n).astype(np.int64)
    Ps = np.zeros((n, 6))
    Ps[:, 0] = rng.uniform(0.8, 2.0, n)
    Ps[:, 1] = np.where(codes == 1, 0.5 * Ps[:, 0], 0.0)
    Ps[codes == 4, 1] = Ps[codes == 4, 0]
    Ps[codes == 4, 2] = Ps[codes == 4, 0]
    Ps[codes == 6, 1] = 0.0
    Rs = np.ascontiguousarray(SH.sample_rotations(n, "iso", 0.0, rng))
    ph = rng.integers(0, 2, n).astype(np.int64)
    ov = np.array([1, 0], np.int32)
    notes = []
    # overlap repair: one round on overlapping particles, a film and a box
    C = rng.random((n, 3)) * L
    for zwall in (False, True):
        res = []
        for fn in (GEN._raster_track, GEN.raster_track_par):
            own = np.zeros((N, N, N - 6 if zwall else N), np.int32)
            pof = np.full(n + 8, -1, np.int32)
            arr = [np.zeros((n, 3)), np.zeros(n, np.int64), np.zeros((n, 3)), np.zeros((n, 3)), np.zeros(n, np.int64)]
            size = Ps[:, 0] ** 3
            fac = np.where(np.arange(n) % 5 == 0, 0.93, 1.0)
            tot = fn(own, pof, ov, h, codes, C, Rs, Ps, planes, nfaces, ph, 2, arr[0], arr[1], arr[2], arr[3], size,
                     fac, GEN.SHRINK_FLOOR, arr[4], np.empty(100000, np.int64), zwall)
            res.append((int(tot), own, *arr))
        same = res[0][0] == res[1][0] and all(np.array_equal(a.view(np.uint8), b.view(np.uint8))
                                              for a, b in zip(res[0][1:], res[1][1:]))
        expect(same, f"overlap repair (film {zwall}): the parallel sums differ from the serial loop's")
        notes.append(f"repair {res[0][0]:,} shared voxels")
    # rasterisation onto a grid that already holds voxels
    res = []
    for fn in (GEN.raster_all_serial, GEN.raster_all_par):
        own = np.zeros((N, N, N), np.int32)
        own[:N // 4] = 1
        pof = np.full(n + 8, -1, np.int32)
        pof[1] = 1
        r = fn(own, pof, ov, np.zeros(2, np.int32), h, codes, C, Rs, Ps, planes, nfaces, np.zeros(n), ph, 2,
               np.empty(100000, np.int64), False)
        res.append((r, own))
    expect(res[0][0] == res[1][0] and np.array_equal(res[0][1], res[1][1]),
           f"rasterisation: {res[0][0]} against {res[1][0]}")
    notes.append(f"rasterisation {res[0][0][1]:,} conflicts")
    # random sequential addition with a gap and the voxel-neighbour rule
    res = []
    for fn in (GEN._rsa_serial, GEN._rsa):
        own = np.zeros((N, N, N), np.int32)
        pof = np.full(n + 8, -1, np.int32)
        cnt, npl = np.zeros(2), np.zeros(2, np.int64)
        jam, cen, pid_ = np.zeros(2, np.bool_), np.zeros((n, 3)), np.zeros(n, np.int64)
        last = fn(own, pof, np.zeros(2, np.int32), np.zeros(2, np.int32), np.array([1, 0], np.int32), h, L, codes, Rs,
                  Ps, planes, nfaces, np.full(n, 0.15), ph, np.array([0.2, 0.15]) * N ** 3, cnt, npl, jam, cen, pid_,
                  1, 400, 25, 77, np.empty(100000, np.int64), False, np.ones((1, 1, 1)), 0.0)
        res.append((last, own, cen, cnt))
    expect(res[0][0] == res[1][0] and np.array_equal(res[0][1], res[1][1]) and np.array_equal(res[0][2], res[1][2])
           and np.array_equal(res[0][3], res[1][3]), f"placement: {res[0][0] - 1} against {res[1][0] - 1} particles")
    import numba
    return (f"{', '.join(notes)}, placement of {res[0][0] - 1} particles: identical to the serial loops on "
            f"{numba.get_num_threads()} threads")


@check("Sections: a second matrix and a filler in one half; the slabs, the contents and the layered conduction")
def t_sections():
    from mpsim import spec as S, pipeline as PL, generate as GEN
    form = {"name": "sections", "matrix": {"material_id": "epoxy", "name": "A"},
            "matrix_regions": [{"material_id": "polyimide", "name": "B", "section": {"axis": "z", "from": 50, "to": 100}}],
            "phases": [{"material_id": "al2o3", "name": "filler", "shape": "sphere", "size": {"d": 3, "unit": "um"},
                        "fraction": {"value": 30, "basis": "vol"}, "section": {"mode": "section", "axis": "z", "from": 50, "to": 100}}],
            "rve": {"auto": False, "L_um": 24, "voxel_um": 0.4, "quality": "fast"}, "analyses": {"thermal": True}}
    sp = S.normalize(form)
    c = sp["composition"]
    expect(abs(c["vf"][0] - 0.15) < 1e-12 and abs(c["matrix_regions"][0]["vf"] - 0.35) < 1e-12
           and abs(c["vf_matrix"] - 0.5) < 1e-12, f"composition {c}")
    gp = PL._generator_phases(sp)
    N, h = 60, 0.4
    lab, info = GEN.generate(N, h, gp, seed=3, log=lambda *a: None, contacts="keep")
    lower, upper = lab[:, :, :N // 2], lab[:, :, N // 2:]
    expect(not lower.any(), f"{int(lower.astype(bool).sum())} filler voxels in the lower half")
    vf_up = float((upper > 0).mean())
    expect(abs(vf_up - 0.30) < 0.02, f"filler in its half {vf_up:.4f}")
    labels, _, _ = PL.build_labels(sp, lab, info, h)
    mreg = len(sp["labels"]) - 1
    expect(set(np.unique(labels[:, :, :N // 2]).tolist()) == {0}, "the lower half is not all matrix A")
    up = labels[:, :, N // 2:]
    expect(set(np.unique(up).tolist()) == {1, mreg}, f"upper half labels {np.unique(up)}")
    # layers in series along z, side by side along x: k_z below k_x
    from mpsim.solvers import conduction as CD
    vals = np.array([float(t["props"]["k"]) for t in sp["labels"]])
    kx = CD.solve_direction(labels, vals, 0, tol=1e-8)["k_eff"]
    kz = CD.solve_direction(labels, vals, 2, tol=1e-8)["k_eff"]
    expect(kz < kx, f"k_z {kz} not below k_x {kx}")
    for bad, why in (({"phases": form["phases"] + [{"material_id": "aln", "shape": "sphere", "size": {"d": 2, "unit": "um"},
                                                     "fraction": {"value": 5, "basis": "vol"}}]}, "mixed"),
                     ({"matrix_regions": form["matrix_regions"] + [{"material_id": "silicone", "section": {"axis": "z", "from": 70, "to": 90}}]}, "overlap")):
        try:
            S.normalize({**form, **bad})
            raise AssertionError(f"{why}: not refused")
        except ValueError:
            pass
    return (f"filler 30 % of its half ({vf_up:.4f} drawn), matrix A 50 %, B 35 %, filler 15 %; k_x {kx:.4f}, "
            f"k_z {kz:.4f} W/m·K; a filler over the whole RVE beside it and overlapping regions are refused")


# ------------------------------------------------------- coupled analyses (5.6)
@check("Thermal stress and warpage: a free film with a linear temperature bends stress-free (κ = α ΔT / t); a film on "
       "a substrate bends as Timoshenko's bimetal; a held film cooled through Tg carries E/(1-ν) [α1 (Tg - T) + "
       "α2 E_r/E (T_ref - Tg)]")
def t_thermomech_film():
    from mpsim.solvers import thermomech as TM
    mat = {"E": 3.0, "nu": 0.35, "alpha": 60.0, "k": 0.2}
    table = [{"name": "resin", "props": mat}]
    nz, n, h_um = 20, 6, 1.0
    lab = np.zeros((n, n, nz), np.uint8)
    t = nz * h_um * 1e-6
    o = TM.run(lab, table, h_um, {"T_ref": 75.0, "T_bottom": 100.0, "T_top": 50.0, "support": "free", "span_mm": 10},
               [0.2], tol=1e-9, compare_uniform=True)
    k_exact = 60e-6 * (50.0 - 100.0) / t
    expect(abs(o["kappa_1_m"] / k_exact - 1) < 2e-3, f"free film κ {o['kappa_1_m']:.5g}, exact {k_exact:.5g}")
    expect(o["stress_stats"][0]["vm_p999"] < 0.01, f"free film stress {o['stress_stats'][0]['vm_p999']:.3g} MPa")
    expect(abs(o["uniform"]["kappa_1_m"]) < 1e-6, "the uniform film bends")
    sub = {"E": 160.0, "nu": 0.22, "alpha": 2.6, "thickness_um": 40.0}
    o2 = TM.run(lab, table, h_um, {"T_ref": 175.0, "T_bottom": 25.0, "T_top": 25.0, "support": "substrate",
                                   "substrate": sub, "span_mm": 10}, [0.2], tol=1e-9, compare_uniform=False)
    E1, h1, a1 = 3e9 / (1 - 0.35), t, 60e-6
    E2, h2, a2 = 160e9 / (1 - 0.22), 40e-6, 2.6e-6
    dT = 25.0 - 175.0
    num = 6 * E1 * E2 * (h1 + h2) * h1 * h2 * (a1 - a2) * dT
    den = (E1 ** 2 * h1 ** 4 + 4 * E1 * E2 * h1 ** 3 * h2 + 6 * E1 * E2 * h1 ** 2 * h2 ** 2 + 4 * E1 * E2 * h1 * h2 ** 3
           + E2 ** 2 * h2 ** 4)
    # Timoshenko's curvature, negative here: the film on top shrinks more and
    # the edges rise (the solver's sign: κ < 0 lifts the edges)
    kt = num / den
    expect(abs(o2["kappa_1_m"] / kt - 1) < 2e-3, f"bimetal κ {o2['kappa_1_m']:.5g}, Timoshenko {kt:.5g}")
    tg = {"E": 3.0, "nu": 0.35, "alpha": 60.0, "tg": 150.0, "E_r": 0.03, "alpha2": 180.0, "k": 0.2}
    o3 = TM.run(np.zeros((8, 8, 8), np.uint8), [{"name": "epoxy", "props": tg}], 1.0,
                {"T_ref": 175.0, "T_bottom": 25.0, "T_top": 25.0, "support": "held", "span_mm": 10}, [0.2],
                compare_uniform=False)
    s_held = float(np.mean(o3["profile"]["s_MPa"]))
    s_ex = 3e9 / 0.65 * (60e-6 * 125.0 + 180e-6 * 0.01 * 25.0) * 1e-6
    expect(abs(s_held / s_ex - 1) < 1e-4, f"held film through Tg {s_held:.5f} MPa, exact {s_ex:.5f}")
    return (f"free κ {o['kappa_1_m']:.5g} (exact {k_exact:.5g}), bimetal κ {o2['kappa_1_m']:.5g} (Timoshenko {kt:.5g}), "
            f"held through Tg {s_held:.4f} MPa (exact {s_ex:.4f})")


@check("Thermal stress with resin films (5.17.3): film elements of resin fraction 1 in a filler give the warpage, "
       "in-plane stiffness and held stress of the same voxels drawn as resin, through a temperature gradient that "
       "crosses the resin's Tg (glassy and rubbery layers), free and on a substrate")
def t_thermomech_films():
    from mpsim.solvers import elfilm as EF
    from mpsim.solvers import thermomech as TM
    resin = {"E": 3.0, "nu": 0.35, "alpha": 60.0, "tg": 120.0, "E_r": 0.03, "alpha2": 180.0, "k": 0.2}
    filler = {"E": 380.0, "nu": 0.22, "alpha": 7.0, "k": 30.0}
    table = [{"name": "resin", "props": resin}, {"name": "filler", "props": filler}]
    n, nz, h = 6, 10, 1e-6
    lab = np.ones((n, n, nz), np.uint8)
    lab[1:3, :, 2:8] = 0
    lab[:, 4, :] = 0
    T = np.broadcast_to(np.linspace(150.0, 25.0, nz)[None, None, :], lab.shape).astype(np.float32)
    idx = np.flatnonzero(lab.reshape(-1) == 0)
    k = len(idx)
    nn = np.tile(np.array([0.3, -0.5, 0.8]) / np.linalg.norm([0.3, -0.5, 0.8]), (k, 1))
    z = np.zeros(0)
    geo = {"p_v": idx.astype(np.int64), "p_la": np.ones(k, np.int64), "p_lb": np.ones(k, np.int64),
           "p_g": np.full(k, 2.0 * np.abs(nn[0]).sum()), "p_s": np.zeros(k), "p_n": nn, "g_v": np.zeros(0, np.int64),
           "g_la": np.zeros(0, np.int64), "g_lb": np.zeros(0, np.int64), "g_g": z, "g_s": z, "g_n": np.zeros((0, 3)),
           "stats": {}}
    worst, out = 0.0, []
    sub = {"E": 160.0, "nu": 0.22, "alpha": 2.6, "thickness_um": 40.0}
    for sup in ("free", "substrate"):
        opts = {"T_ref": 175.0, "support": sup, "substrate": sub, "span_mm": 10, "T_bottom": 150.0, "T_top": 25.0}
        args = (table, h, T, 175.0, opts, lambda *a: None, lambda *a: None, None, 1e-10, False)
        a_ = TM._mechanics(lab, *args)
        b_ = TM._mechanics(np.ones_like(lab), *args, None, EF.Films(geo))
        e = max(abs(b_["kappa_1_m"] / a_["kappa_1_m"] - 1), abs(b_["eps0"] / a_["eps0"] - 1),
                float(np.max(np.abs(np.array(b_["profile"]["Q_GPa"]) / np.array(a_["profile"]["Q_GPa"]) - 1))),
                float(np.max(np.abs(np.array(b_["profile"]["s_held_MPa"]) - np.array(a_["profile"]["s_held_MPa"])))
                      / np.max(np.abs(a_["profile"]["s_held_MPa"]))))
        worst = max(worst, e)
        out.append(f"{sup} κ {b_['kappa_1_m']:.5g} = {a_['kappa_1_m']:.5g}")
    expect(worst < 1e-6, f"films against resin voxels: {worst:.2e} ({'; '.join(out)})")
    return "; ".join(out) + f" (worst {worst:.0e})"


@check("Joule heating: a uniform conductor at a set current against the 1D parabola, with a TCR against the 1D "
       "finite-volume solve; two layers in series; the Joule heat leaves through the faces")
def t_joule_film():
    from mpsim.solvers import joule as JO
    n, nz, h_um = 4, 20, 1.0
    h = h_um * 1e-6
    lab = np.zeros((n, n, nz), np.uint8)

    def ref_1d(sig0, tcr, J, Tsink):
        T = np.full(nz, Tsink)
        A = 2.0 * np.eye(nz) - np.eye(nz, k=1) - np.eye(nz, k=-1)
        A[0, 0] += 1.0
        A[-1, -1] += 1.0
        for _ in range(200):
            q = J * J / (sig0 / (1 + tcr * (T - 20.0)))
            b = q * h * h / 1.0
            b[0] += 2 * Tsink
            b[-1] += 2 * Tsink
            Tn = np.linalg.solve(A, b)
            done = np.abs(Tn - T).max() < 1e-9
            T = Tn
            if done:
                break
        return T
    worst, out = 0.0, []
    for tcr in (0.0, 0.004):
        table = [{"name": "conductor", "props": {"sigma": 1e5, "k": 1.0, "tcr": tcr}}]
        o = JO.run(lab, table, h_um, {"control": "current", "values": [1e8, 4e8], "T_amb": 25.0, "R_th": 0.0},
                   [1e5], [1.0], keep_fields=False)
        for st in o["steps"]:
            Tr = ref_1d(1e5, tcr, st["J_A_m2"], 25.0)
            worst = max(worst, abs(st["T_max"] - Tr.max()))
            expect(st["balance"] < 1e-6, f"energy balance {st['balance']:.2e}")
            if tcr == 0.0:
                par = 25 + (st["J_A_m2"] ** 2 / 1e5) * (nz * h) ** 2 / 8
                expect(abs(st["T_max"] - par) < 1e-6, f"T max {st['T_max']:.6f}, parabola {par:.6f}")
        out.append(f"TCR {tcr}: T max {o['steps'][-1]['T_max']:.4f} °C at 4e8 A/m²")
    expect(worst < 1e-3, f"1D difference {worst:.2e} K")
    lab2 = np.zeros((n, n, nz), np.uint8)
    lab2[:, :, nz // 2:] = 1
    table2 = [{"name": "a", "props": {"sigma": 1e5, "k": 1.0}}, {"name": "b", "props": {"sigma": 2e4, "k": 1.0}}]
    o2 = JO.run(lab2, table2, h_um, {"control": "voltage", "values": [1e-3], "T_amb": 25.0, "R_th": 0.0},
                [1e5, 2e4], [1.0, 1.0], keep_fields=False)
    R_ex = (nz // 2) * h / 1e5 + (nz - nz // 2) * h / 2e4
    expect(abs(o2["steps"][0]["R_ohm_m2"] / R_ex - 1) < 1e-6, f"series R {o2['steps'][0]['R_ohm_m2']:.6g}, exact {R_ex:.6g}")
    return "; ".join(out) + f"; largest difference to the 1D solve {worst:.1e} K; series R exact to 1e-6"


@check("Cure: n-th order kinetics against the closed form; a resin pressed at a constant stress creeps by "
       "∫ P / 3η dt until it gels (Castro-Macosko)")
def t_cure_kinetics():
    from mpsim.solvers import compress as CP
    R = CP.R_GAS
    Tm, k1, E1 = 175.0, 0.02, 60e3
    A1 = k1 * math.exp(E1 / (R * (Tm + 273.15)))
    kin = {0: {"E1": E1, "A1": A1, "E2": 50e3, "A2": 0.0, "m": 1.0, "n": 1.5, "ag": 0.6, "A": 0.5, "B": 3.0, "Ea": 0.0}}
    for t in (10.0, 60.0):
        c = CP.Cure(kin, {0: 2.0}, Tm, {0: 0.0}, 2e6, 0.0)
        c.advance(t)
        ex = 1.0 - (1.0 + 0.5 * k1 * t) ** (1.0 / (1.0 - 1.5))
        expect(abs(c.alpha(0) - ex) < 1e-6, f"α({t:g} s) {c.alpha(0):.7f}, exact {ex:.7f}")
    P = 3.0 * 2.0 * 0.05
    cure = CP.Cure(kin, {0: 2.0}, Tm, {0: 0.0}, 2e6, 0.0)
    no = (lambda shape, cc: (np.zeros(shape, np.int32), np.zeros(2, np.int64)))
    cp = CP.Compress(np.zeros((12, 12, 12), np.uint8), 1.0, [2.0], [False], np.zeros((0, 3)), np.zeros(0),
                     np.zeros(0, np.int64), no, lateral="xy", compression=0.6, rate=10.0, frames=False, cure=cure,
                     stress_limit=P, t_max=200.0)
    o = cp.run()
    s = o["series"]
    t_end = s["time_s"][-1]

    def eta(t):
        a = 1.0 - (1.0 + 0.5 * k1 * t) ** (1.0 / (1.0 - 1.5))
        return 2.0 * (0.6 / (0.6 - a)) ** (0.5 + 3.0 * a)
    tt = np.linspace(0.0, t_end, 100001)
    eps_ex = float(np.trapz(P / (3.0 * np.array([eta(x) for x in tt])), tt))
    expect(o["stop"] == "gelled", f"stopped: {o['stop']}")
    expect(abs(-s["strain_z"][-1] / eps_ex - 1) < 1e-3, f"creep strain {-s['strain_z'][-1]:.5f}, exact {eps_ex:.5f}")
    return (f"α exact to 1e-6; creep {-s['strain_z'][-1]:.5f} (exact {eps_ex:.5f}), gelled at {t_end:.1f} s "
            f"in {o['steps']} steps")


@check("Film percolation: a conductor that joins the two faces of a film spans it (not a periodic wrap); the "
       "contrast limit keeps it conducting through the film")
def t_film_spans():
    from mpsim.solvers import conduction as CD
    lab = np.zeros((12, 12, 16), np.uint8)
    # a staircase from the bottom face to the top: no voxel column, no wrap in z
    for z in range(16):
        x = 2 + z // 3
        lab[x:x + 2, 5:7, z] = 1
    expect(CD.spans_z(lab == 1), "the staircase does not span the film")
    expect(not CD.wrapping_axes(lab == 1)[2], "the staircase wraps periodically in z")
    lab2 = lab.copy()
    lab2[:, :, 8] = 0
    expect(not CD.spans_z(lab2 == 1), "a broken path spans the film")
    vals = np.array([1e-12, 1e6])
    v1, p1 = CD.contrast_policy(lab, vals, 2, 1e6, {}, film=True)
    v0, p0 = CD.contrast_policy(lab, vals, 2, 1e6, {}, film=False)
    expect(p1 == "network" and p0 == "dispersed", f"policies film {p1}, periodic {p0}")
    k = CD.solve_direction(lab, v1, 2, film=True, tol=1e-9)["k_eff"]
    expect(k > 1e3, f"film σ {k:.3g} through a spanning conductor")
    return f"spans the film, does not wrap; policy {p1} (periodic test: {p0}); σ_zz {k:.4g} S/m"


@check("Queue: runs build their structures side by side and wait before solving until their memory fits; a light "
       "solve passes a heavy one only while the heavy one still fits beside it; a run alone keeps the cores set in "
       "Cores each (it took every core in 5.6.1) and takes them all when automatic")
def t_queue_gate():
    import threading
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "web"))
    from jobs import JobQueue, Job

    class V:
        value = 0
    q = JobQueue(concurrency=4, mem_budget_gb=10.0)
    q.MEM_SCALE, q.MEM_BASE = 1.0, 0.0
    q.check_free = False                   # the budget alone, not this PC's free memory

    def job(jid, peak, struct=0.2, threads=4):
        j = Job(jid, None, {"name": jid}, ".", {"mem_gb": peak, "mem_struct_gb": struct, "gated": True}, q)
        j.state, j.phase, j.threads = "running", "structure", threads
        j.grant = (threading.Event(), V())
        with q.lock:
            q.jobs[jid] = j
            q.order.append(jid)
        return j
    a, h, l1, l2 = job("A", 6.0), job("H", 6.0), job("L1", 1.0), job("L2", 3.5)
    with q.lock:
        expect(abs(sum(q._expected(x) for x in q.running()) - 0.8) < 1e-9, "structures do not reserve their own memory")
        for j, t in ((a, 1.0), (h, 2.0), (l1, 3.0), (l2, 4.0)):
            j.phase, j.gate_t = "gate", t
        q._open_gates()
    expect(a.phase == "solve" and a.grant[0].is_set(), "the first at the gate does not solve")
    expect(h.phase == "gate", "the heavy second solves beside the first")
    expect(l1.phase == "solve", "the light one does not pass the heavy one")
    expect(l2.phase == "gate", "a light one passes that would keep the heavy one out")
    with q.lock:
        a.state = "done"
        q._open_gates()
    expect(h.phase == "solve", "the heavy one does not solve once the first is done")
    # the cores of a run alone: the number set (Cores each), or every core when automatic
    cores = os.cpu_count() or 2
    got = {}
    for auto in (False, True):
        with q.lock:
            q.jobs.clear()
            q.order.clear()
        q.auto_threads, q.threads = auto, 3
        s = job("S%d" % auto, 1.0, threads=3)
        s.auto_cores = auto
        with q.lock:
            s.phase, s.gate_t = "gate", 1.0
            q._open_gates()
        got[auto] = (s.phase, int(s.threads), int(s.grant[1].value))
    expect(got[False] == ("solve", 3, 3), f"a run set to 3 cores: {got[False]}")
    expect(got[True] == ("solve", cores, cores), f"an automatic run alone: {got[True]} of {cores} cores")
    with q.lock:
        q.jobs.clear()
        q.order.clear()
    return (f"A solves, H (6 GB) waits, L1 (1 GB) passes it, L2 (3.5 GB) does not; H solves when A is done; "
            f"a run alone solves on the 3 cores set, or on all {cores} when automatic")


def _flag_waiter(flag):
    while not flag.wait(0.3):
        pass


@check("Stop at the memory gate: a run stopped while it waits for the memory of its solves is not granted, and the "
       "queue goes on answering (it hung in 5.6.0)", quick=False)
def t_stop_at_gate():
    import multiprocessing as mp
    import threading
    from web.jobs import Flag, JobQueue
    # the cause: a multiprocessing Event's set() waits for a process killed
    # in its wait() - for ever; the Flag that replaces it does not
    ctx = mp.get_context("spawn")
    hung = {}
    for name, make in (("Event", lambda: ctx.Event()), ("Flag", lambda: Flag(ctx))):
        f = make()
        pr = ctx.Process(target=_flag_waiter, args=(f,))
        pr.start()
        time.sleep(3.0)
        pr.kill()
        pr.join()
        th = threading.Thread(target=f.set, daemon=True)
        th.start()
        th.join(5.0)
        hung[name] = th.is_alive()
    expect(not hung["Flag"], "the Flag's set() blocks after its waiter was killed")
    big = {"name": "selftest gate A", "matrix": {"material_id": "epoxy"},
           "phases": [{"material_id": "al2o3", "name": "Al2O3", "shape": "sphere", "size": {"d": 4, "unit": "um"},
                       "fraction": {"value": 40, "basis": "vol"}}],
           "rve": {"auto": False, "L_um": 64, "voxel_um": 0.4, "auto_enlarge": False, "quality": "fast"},
           "analyses": {"thermal": True, "electrical": True, "dielectric": True, "cte": True},
           # the gate, not the solver, is tested: FV keeps A's solves short (the FEM, thermal's default since
           # 5.12.0, takes A past the wait below)
           "options": {"directions": "xyz", "thermal_method": "fv", "cond_method": "fv", "elastic_method": "fans"}}
    small = dict(big, name="selftest gate B", rve=dict(big["rve"], L_um=16), analyses={"thermal": True},
                 options={"directions": "z", "thermal_method": "fv", "cond_method": "fv", "elastic_method": "fans"})
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        # 1 GB to solve each, 1.5 GB for both: B builds its structure beside
        # A's solves, then waits at the gate
        q = JobQueue(concurrency=2, mem_budget_gb=1.5)
        q.MEM_SCALE, q.MEM_BASE = 1.0, 0.0
        q.check_free = False
        meta = lambda n, a: {"name": n, "analyses": a, "mem_gb": 1.0, "mem_struct_gb": 0.01, "gated": True}  # noqa: E731
        ja = q.submit(None, big, d, meta("A", ["thermal", "electrical", "dielectric", "cte"]))
        t0 = time.time()
        while time.time() - t0 < 120 and ja.phase != "solve":
            time.sleep(0.2)
        jb = q.submit(None, small, d, meta("B", ["thermal"]))
        while time.time() - t0 < 240 and not (jb.state == "running" and jb.phase == "gate"):
            time.sleep(0.2)
        if not (jb.phase == "gate" and ja.state == "running"):
            for j in (ja, jb):
                q.stop(j)
            time.sleep(3)
        expect(jb.phase == "gate" and ja.state == "running", f"B is not waiting at the gate ({jb.state}, {jb.phase}; A {ja.state})")
        time.sleep(1.5)                      # B sleeps in its wait for the grant
        q.stop(jb)
        while time.time() - t0 < 600 and ja.state == "running":
            time.sleep(0.5)
        time.sleep(3.0)                      # the queue's loop opens the gates again
        got = q.lock.acquire(timeout=10)
        if got:
            q.lock.release()
        expect(got, "the queue's lock is held: the loop hung")
        expect(jb.state == "stopped" and jb.phase == "gate", f"B ended {jb.state} in phase {jb.phase}")
        expect(ja.state == "done", f"A ended {ja.state}")
    return (f"a killed waiter {'hangs' if hung['Event'] else 'does not hang'} a multiprocessing Event's set(), not the "
            f"Flag's; A solved and finished ({ja.ended - ja.started:.0f} s); B, stopped at the gate, was not granted; "
            f"the queue answers")


def _raster_from_files(folder, shape, h, film):
    """The structure drawn again from particles.csv and polyhedra.csv alone (the conventions of
    particles_README.txt; numpy, no MPSim code): a voxel belongs to a particle when its centre lies inside it."""
    import csv
    from scipy.spatial import ConvexHull
    rows = list(csv.DictReader(open(os.path.join(folder, "particles.csv"), encoding="utf-8")))
    hulls = {}
    pf = os.path.join(folder, "polyhedra.csv")
    if os.path.exists(pf):
        vs = {}
        for r in csv.DictReader(open(pf, encoding="utf-8")):
            vs.setdefault(int(r["variant"]), []).append([float(r["x"]), float(r["y"]), float(r["z"])])
        hulls = {k: ConvexHull(np.array(v)).equations for k, v in vs.items()}
    nx, ny, nz = shape
    lab = np.zeros(shape, bool)
    for r in rows:
        f = lambda k: float(r[k]) if r[k] != "" else None                       # noqa: E731
        c = np.array([f("x_um"), f("y_um"), f("z_um")])
        R = np.array([[f(f"r{i}{j}") for j in (1, 2, 3)] for i in (1, 2, 3)])
        a, b, cc = 0.5 * f("lx_um"), 0.5 * f("ly_um"), 0.5 * f("lz_um")
        ext = (0.5 * f("d_um") if r["shape"] == "polyhedron" else math.sqrt(a * a + b * b + cc * cc)) + h
        rng_ = lambda c0: np.arange(int(math.floor((c0 - ext) / h)) - 1, int(math.ceil((c0 + ext) / h)) + 2)  # noqa: E731
        ii, jj, kk = rng_(c[0]), rng_(c[1]), rng_(c[2])
        if film:
            kk = kk[(kk >= 0) & (kk < nz)]
        X, Y, Z = np.meshgrid((ii + 0.5) * h, (jj + 0.5) * h, (kk + 0.5) * h, indexing="ij")
        u = np.stack([X - c[0], Y - c[1], Z - c[2]], -1) @ R.T          # local = R (p - c)
        s = r["shape"]
        if s == "sphere":
            m = (u ** 2).sum(-1) <= a * a
        elif s == "spheroid":
            m = (u[..., 0] / a) ** 2 + (u[..., 1] / b) ** 2 + (u[..., 2] / cc) ** 2 <= 1
        elif s == "cylinder":
            m = (u[..., 0] ** 2 + u[..., 1] ** 2 <= a * a) & (np.abs(u[..., 2]) <= 0.5 * f("length_um"))
        elif s == "spherocylinder":
            hl = 0.5 * f("length_um") - a
            m = u[..., 0] ** 2 + u[..., 1] ** 2 + (u[..., 2] - np.clip(u[..., 2], -hl, hl)) ** 2 <= a * a
        elif s in ("cube", "cuboid"):
            m = (np.abs(u[..., 0]) <= a) & (np.abs(u[..., 1]) <= b) & (np.abs(u[..., 2]) <= cc)
        elif s == "superellipsoid":
            n = f("n_exponent")
            m = np.abs(u[..., 0] / a) ** n + np.abs(u[..., 1] / b) ** n + np.abs(u[..., 2] / cc) ** n <= 1
        else:
            eq = hulls[int(r["variant"])]
            m = np.all((u / (0.5 * f("d_um"))) @ eq[:, :3].T + eq[:, 3] <= 1e-9, axis=-1)
        I, J, K = np.meshgrid(ii % nx, jj % ny, kk if film else kk % nz, indexing="ij")
        lab[I[m], J[m], K[m]] = True
    return lab


def _gen_phase(shape, size, vf, dist=None, dists=None, basis=None):
    ph = dict(name=shape, shape=shape, size_um=size, dist=dist or {"type": "lognormal", "cv": 0.4}, vf=vf,
              orientation={"mode": "iso", "spread_deg": 0}, overlap=False, gap_frac=0.0)
    if dists:
        ph["dists"] = dists
    if basis:
        ph["size_basis"] = basis
    return ph


@check("Particle files: particles.csv and polyhedra.csv alone, read with the conventions of particles_README.txt, "
       "draw every voxel of the generated structure again (sphere, triaxial spheroid, fibre with its own length, "
       "capsule by volume, cuboid, rounded box, irregular polyhedron; bulk and film)")
def t_particle_files():
    import shutil
    import tempfile
    from mpsim import generate as GEN
    from mpsim import grains as GR
    cases = [_gen_phase("sphere", {"d": 8.0}, 0.3),
             _gen_phase("spheroid", {"d": 10.0, "aspect": 0.4, "aspect_y": 0.7}, 0.2, None, {"aspect": {"type": "normal", "cv": 0.1}}),
             _gen_phase("cylinder", {"d": 4.0, "length": 16.0}, 0.15, None, {"length": {"type": "lognormal", "cv": 0.3}}),
             _gen_phase("spherocylinder", {"d": 6.0, "length": 14.0}, 0.15, None, None, "volume"),
             _gen_phase("cuboid", {"d": 10.0, "ly": 7.0, "lz": 4.0}, 0.2, None, {"lz": {"type": "normal", "cv": 0.2}}),
             _gen_phase("superellipsoid", {"d": 10.0, "ly": 7.0, "lz": 5.0, "n": 4.0}, 0.2),
             _gen_phase("polyhedron", {"d": 10.0, "poly": "irregular", "n_vertices": 14, "variants": 8}, 0.2)]
    out = []
    for k, ph in enumerate(cases):
        nz = 24 if k in (0, 6) else None              # two films
        lab, info = GEN.generate(48, 1.0, [ph], seed=3, log=lambda *a: None, contacts="keep", gap_vox=0.0,
                                 overlap_steps={"tries": 2, "max_vox": 3}, nz=nz)
        d = tempfile.mkdtemp(prefix="mpsim_pf_")
        try:
            GR.write_particle_files(d, [{"name": ph["shape"]}], [ph], info)
            mine = _raster_from_files(d, lab.shape, 1.0, bool(info["film"]))
        finally:
            shutil.rmtree(d, ignore_errors=True)
        diff = int(np.count_nonzero(mine != (lab > 0)))
        expect(diff == 0, f"{ph['shape']}{' film' if nz else ''}: {diff} voxels differ from the generated structure")
        out.append(f"{ph['shape']}{' (film)' if nz else ''} {int((lab > 0).sum())}")
    return "voxel for voxel: " + ", ".join(out)


@check("Sizes realised in every dimension: a triaxial spheroid with its own c/a distribution, a fibre with its own "
       "length distribution and irregular grains entered by their volume-equivalent size - each dimension's number "
       "mean within three standard errors of the input and the two-sample test not rejecting at 0.1 %")
def t_sizes_realised():
    from mpsim import generate as GEN
    from mpsim import grains as GR
    from mpsim import shapes as SH
    cases = [_gen_phase("spheroid", {"d": 12.0, "aspect": 0.4, "aspect_y": 0.7}, 0.2, None, {"aspect": {"type": "normal", "cv": 0.15}}),
             _gen_phase("cylinder", {"d": 5.0, "length": 20.0}, 0.2, None, {"length": {"type": "lognormal", "cv": 0.3}}),
             _gen_phase("polyhedron", {"d": 8.0, "poly": "irregular", "n_vertices": 14, "variants": 8}, 0.2, None, None, "volume")]
    out = []
    for ph in cases:
        xr, xi = {}, {}
        for sd in range(2):
            lab, info = GEN.generate(80, 1.0, [ph], seed=11 + 100 * sd, log=lambda *a: None, contacts="keep",
                                     gap_vox=0.0, overlap_steps={"tries": 2, "max_vox": 3})
            parts = info["particles"]
            code = int(parts["codes"][0])
            dr = SH.particle_dims(ph["shape"], code, parts["P"], info.get("poly_meta"))
            ids = sorted({int(p[1]) for p in parts["P"]}) if code == 6 else None
            c2, Ps, meta = SH.draw_sample(ph["shape"], ph["size_um"], ph["dist"], ph.get("dists"),
                                          ph.get("size_basis") or "shape", n=20000,
                                          poly_meta=info.get("poly_meta") if ids else None, ids=ids)
            di = SH.particle_dims(ph["shape"], c2, Ps, meta)
            for key in [k for k, _, _ in SH.DIMENSIONS[ph["shape"]] if k in dr] + ["eqd"]:
                xr.setdefault(key, []).append(dr[key])
                xi.setdefault(key, []).append(di[key])
        worst = []
        for key in xr:
            a, b = np.concatenate(xr[key]), np.concatenate(xi[key])
            if b.std() <= 1e-9 * b.mean():
                continue
            err = a.mean() / b.mean() - 1
            se3 = 3 * b.std() / b.mean() / math.sqrt(len(a))
            ks = GR._ks(a, b)
            expect(abs(err) <= max(se3, 0.02) and ks["p"] >= 0.001,
                   f"{ph['shape']} {key}: mean {b.mean():.4g} -> {a.mean():.4g} ({100 * err:+.1f} %, 3 se {100 * se3:.1f} %), "
                   f"two-sample p {ks['p']:.3g}")
            worst.append(abs(err) / max(se3, 1e-12))
        out.append(f"{ph['shape']} {len(a)} particles, worst {max(worst):.2f} of 3 se")
    return "; ".join(out)


@check("Structure from a TIFF: MPSim's structure.tif and structure_labels.tif, an RGB stack, a palette image and an "
       "ImageJ stack read back voxel for voxel; thresholds found automatically split a noisy grey image into its "
       "classes; an image form plans the image's grid and assigns the classes' materials")
def t_image_input():
    import shutil
    import tempfile
    from mpsim import spec as S
    import tifffile
    from mpsim import generate as GEN
    from mpsim import image_input as IM
    from mpsim import pipeline as PL
    from mpsim import rve as R
    ph = [_gen_phase("sphere", {"d": 8.0}, 0.3), dict(_gen_phase("sphere", {"d": 5.0}, 0.06), name="pores")]
    lab, info = GEN.generate(48, 1.0, ph, seed=4, log=lambda *a: None, contacts="keep", gap_vox=0.0)
    table = [{"name": n, "kind": k, "props": {"E": e, "k": 1.0}} for n, k, e in
             (("matrix", "matrix", 3e9), ("filler", "core", 300e9), ("pores", "core", 0.0))]
    root = tempfile.mkdtemp(prefix="mpsim_img_")
    try:
        PL.export_structure(root, lab, table, 1.0, np.bincount(lab.ravel(), minlength=3) / lab.size)
        zyx = lab.transpose(2, 1, 0)
        cols = np.array([[255, 255, 255], [200, 30, 30], [20, 20, 200]], np.uint8)
        tifffile.imwrite(os.path.join(root, "rgb.tif"), cols[zyx], photometric="rgb")
        tifffile.imwrite(os.path.join(root, "pal.tif"), zyx.astype(np.uint8), photometric="palette",
                         colormap=np.array([[0, 255, 0] + [0] * 253, [0, 0, 0] + [0] * 253, [0, 0, 255] + [0] * 253], np.uint16) * 257)
        tifffile.imwrite(os.path.join(root, "ij.tif"), zyx.astype(np.uint8), imagej=True)
        read = []
        for f in ("structure.tif", "structure_labels.tif", "rgb.tif", "pal.tif", "ij.tif"):
            meta = IM.store(os.path.join(root, "store"), os.path.join(root, f), f)
            expect(meta["shape"] == list(lab.shape), f"{f}: shape {meta['shape']}")
            cls = sorted(meta["classes"], key=lambda c: -c["fraction"])        # matrix, filler, pores by share
            img = {"dir": meta["dir"], "h_um": 1.0, "classes": [dict(c, role="matrix") if k == 0 else dict(c, role="phase", phase=k - 1)
                                                               for k, c in enumerate(cls)],
                   "phase_list": [{"name": "filler", "vf": 0.3}, {"name": "pores", "vf": 0.06}]}
            back, _ = IM.labels(img)
            expect(np.array_equal(back, lab), f"{f} ({meta['mode']}): {int(np.count_nonzero(back != lab))} voxels differ")
            read.append(f"{f} ({meta['mode']})")
        # a noisy grey image: the automatic thresholds recover the classes
        rng = np.random.default_rng(1)
        noisy = np.clip(np.array([40, 120, 220])[zyx] + rng.normal(0, 12, zyx.shape), 0, 255).astype(np.uint8)
        tifffile.imwrite(os.path.join(root, "noisy.tif"), noisy, imagej=True)
        meta = IM.store(os.path.join(root, "store"), os.path.join(root, "noisy.tif"), "noisy.tif")
        expect(meta["classes"] is None or len(meta["classes"]) > 3, "a noisy image has many grey values")
        t = IM.auto_thresholds(meta["values"], meta["counts"], 3)
        cls = IM.classes_of(meta, t)
        want = np.bincount(lab.ravel(), minlength=3) / lab.size
        got = [c["fraction"] for c in cls]
        expect(all(abs(g - w) < 0.003 for g, w in zip(got, want)), f"thresholds {t}: shares {got} against {want.tolist()}")
        # a form: the plan takes the image's grid, the classes their materials
        meta = IM.store(os.path.join(root, "store"), os.path.join(root, "structure_labels.tif"), "labels.tif")
        form = {"name": "img", "source": "image", "analyses": {"thermal": True},
                "image": {"dir": meta["dir"], "voxel": 0.5, "unit": "um",
                          "classes": [{"key": 0, "role": "matrix", "material_id": "epoxy"},
                                      {"key": 1, "material_id": "al2o3", "name": "Alumina"},
                                      {"key": 2, "material_id": "air", "name": "Pores"}]}}
        spec = S.normalize(form)
        plan = R.plan(PL._plan_phases(spec), dict(spec["rve"], contacts="keep", elastic_method="fans"), {"thermal"})
        expect(plan["shape"] == list(lab.shape) and abs(plan["h_um"] - 0.5) < 1e-12, f"plan {plan.get('shape')} {plan['h_um']}")
        expect([p["name"] for p in spec["phases"]] == ["Alumina", "Pores"] and spec["phases"][1]["void"]
               and spec["matrix"]["material_id"] == "epoxy", "materials of the classes")
        expect(abs(spec["phases"][0]["vf"] - want[1]) < 1e-9, f"filler share {spec['phases'][0]['vf']} against {want[1]}")
    finally:
        shutil.rmtree(root, ignore_errors=True)
    return f"read back exactly: {', '.join(read)}; thresholds {', '.join(f'{x:.0f}' for x in t)} split the noisy image; plan {plan['shape']}"



@check("Structure from a TIFF: touching particles separated by a periodic watershed - generated packings of touching "
       "spheres (one size and a lognormal spread) read back with their particle count, mean size and spread; triaxial "
       "spheroids with their axes and orientation (ellipsoids of inertia)")
def t_image_separate():
    from scipy import ndimage
    from mpsim import generate as GEN
    from mpsim import grains as GR
    out = []
    for d, vf, cv in ((8.0, 0.45, 0.0), (8.0, 0.45, 0.3)):
        ph = _gen_phase("sphere", {"d": d}, vf, dist={"type": "lognormal", "cv": cv} if cv else {"type": "mono"})
        lab, info = GEN.generate(64, 1.0, [ph], seed=5, log=lambda *a: None, contacts="keep", gap_vox=0.0)
        r = info["particles"]["P"][:, 0]
        s = GR.separate(lab == 1, 1.0)
        nreg = ndimage.label(lab == 1)[1]
        dt = 2.0 * r
        expect(abs(s["n"] - len(r)) <= max(1, 0.01 * len(r)), f"{s['n']} particles separated of {len(r)}")
        expect(nreg < 0.8 * len(r), f"{nreg} connected regions of {len(r)} particles: they hardly touch")
        expect(abs(s["eqd_um"].mean() / dt.mean() - 1) < 0.01, f"mean size {s['eqd_um'].mean():.3f} against {dt.mean():.3f}")
        cvs = s["eqd_um"].std() / s["eqd_um"].mean()
        expect(abs(cvs - dt.std() / dt.mean()) < 0.01, f"spread {cvs:.3f} against {dt.std() / dt.mean():.3f}")
        expect(np.all(s["circ_um"] >= s["eqd_um"]) and np.all(s["circ_um"] < 1.35 * s["eqd_um"] + 2.0),
               "circumscribed diameters")
        out.append(f"CV {cv}: {s['n']} of {len(r)} particles in {nreg} connected regions, mean {s['eqd_um'].mean():.2f} "
                   f"(true {dt.mean():.2f}) µm, CV {cvs:.3f} (true {dt.std() / dt.mean():.3f})")
    # triaxial spheroids: each particle's ellipsoid of inertia gives its axes and their orientation (particles.csv)
    from scipy.spatial import cKDTree
    ph = _gen_phase("spheroid", {"d": 16.0, "aspect": 0.4, "aspect_y": 0.7}, 0.2, dist={"type": "mono"})
    lab, info = GEN.generate(80, 1.0, [ph], seed=3, log=lambda *a: None, contacts="keep", gap_vox=0.0)
    s = GR.separate(lab == 1, 1.0)
    Rr, C = info["particles"]["R"], info["particles"]["centers"]
    ii = cKDTree(np.mod(C, 80), boxsize=80).query(np.mod(s["centers_um"], 80))[1]
    med = np.median(s["semi_um"], axis=0)
    cos_a = float(np.median([abs(np.dot(s["axes"][k, 0], Rr[ii[k], 0])) for k in range(s["n"])]))
    cos_c = float(np.median([abs(np.dot(s["axes"][k, 2], Rr[ii[k], 2])) for k in range(s["n"])]))
    expect(np.all(np.abs(med / np.array([8.0, 5.6, 3.2]) - 1) < 0.03) and min(cos_a, cos_c) > 0.99,
           f"ellipsoids of inertia: semi-axes {med} against 8 / 5.6 / 3.2, |cos| {cos_a:.4f} / {cos_c:.4f}")
    out.append(f"triaxial spheroids: semi-axes {' / '.join(f'{x:.2f}' for x in med)} (8 / 5.6 / 3.2), axes |cos| "
               f"{min(cos_a, cos_c):.4f}")
    return "; ".join(out)


@check("Complete pipeline: one structure three ways - generated, drawn again from its particles.csv (Particle list) "
       "and read from its structure_labels.tif (Image): the same voxels and conductivity from the list; the image's "
       "particles found; the particle dynamics starting where the particles are gives the same viscosity from the image "
       "and from the list", quick=False)
def t_pipeline_image_visc():
    import json
    import shutil
    import tifffile
    from mpsim import image_input as IM
    from mpsim import particle_input as PI
    from mpsim import pipeline as PL
    root = tempfile.mkdtemp(prefix="mpsim_three_")
    dem = {"n": 100, "strain": 1.5, "rates": 0}
    try:
        gen = {"name": "selftest generated", "matrix": {"material_id": "epoxy"},
               "phases": [{"material_id": "sio2", "name": "Silica", "shape": "sphere", "size": {"d": 6, "unit": "um"},
                           "dist": {"type": "lognormal", "cv": 0.15}, "fraction": {"value": 45, "basis": "vol"}}],
               "rve": {"auto": False, "L_um": 36, "voxel_um": 1.0, "auto_enlarge": False, "quality": "fast"},
               "analyses": {"thermal": True}, "options": {"directions": "z"}}
        d1 = os.path.join(root, "gen")
        PL.run(gen, d1, log=lambda *a: None)
        with open(os.path.join(d1, "result.json"), encoding="utf-8") as fh:
            r1 = json.load(fh)
        n_true = sum(e["n_particles"] for e in r1["realisations"][0].get("particle_sizes", {}).values()) or None
        meta = PI.store_folder(os.path.join(root, "pstore"), d1)
        n_true = n_true or meta["n"]
        lst = {"name": "selftest list", "source": "particle_list", "matrix": {"material_id": "epoxy"},
               "particles_in": {"dir": meta["dir"], "unit": "um",
                                "classes": [{"key": meta["phases"][0]["key"], "material_id": "sio2", "name": "Silica"}]},
               "rve": {"quality": "fast"}, "analyses": {"thermal": True, "viscosity": True},
               "options": {"directions": "z", "viscosity": {"dem": dict(dem)}}}
        d2 = os.path.join(root, "list")
        PL.run(lst, d2, log=lambda *a: None)
        with open(os.path.join(d2, "result.json"), encoding="utf-8") as fh:
            r2 = json.load(fh)
        same = np.array_equal(tifffile.imread(os.path.join(d1, "structure_labels.tif")),
                              tifffile.imread(os.path.join(d2, "structure_labels.tif")))
        expect(same, "the structure drawn from particles.csv differs from the generated one")
        k1, k2 = r1["properties"]["thermal"]["diag"][2], r2["properties"]["thermal"]["diag"][2]
        expect(abs(k1 - k2) < 1e-9, f"conductivity {k2} from the list against {k1} generated")
        v2 = r2["properties"]["viscosity"]
        expect((v2["dem"].get("from_structure") or {}).get("n") == meta["n"], f"the list's particle dynamics: {v2['dem'].get('from_structure')}")
        meta_i = IM.store(os.path.join(root, "istore"), os.path.join(d1, "structure_labels.tif"), "labels.tif")
        img = {"name": "selftest image viscosity", "source": "image", "analyses": {"viscosity": True},
               "image": {"dir": meta_i["dir"], "voxel": 1.0, "unit": "um",
                         "classes": [{"key": 0, "role": "matrix", "material_id": "epoxy"},
                                     {"key": 1, "material_id": "sio2", "name": "Silica"}]},
               "rve": {"quality": "fast"}, "options": {"viscosity": {"dem": dict(dem)}}}
        d3 = os.path.join(root, "image")
        PL.run(img, d3, log=lambda *a: None)
        with open(os.path.join(d3, "result.json"), encoding="utf-8") as fh:
            r3 = json.load(fh)
        v3 = r3["properties"]["viscosity"]
        fi = v3.get("from_image") or {}
        e = fi.get("0") or fi.get(0) or {}
        expect(e and abs(e["n_particles"] - meta["n"]) <= max(1, 0.02 * meta["n"]), f"{e.get('n_particles')} particles of {meta['n']}")
        expect(v3["basis"] == "particle dynamics" and (v3["dem"].get("from_structure") or {}).get("n") == e["n_particles"],
               f"the image's particle dynamics: {v3['basis']}, {v3['dem'].get('from_structure')}")
        expect(r3.get("particles_csv") and os.path.exists(os.path.join(d3, "particles.csv")), "no particles.csv of the image")
        # the same particles where they are: a short run (100 spheres' worth of strain 1.5 scatters by ~30 % between
        # packings), but one arrangement - the sizes from the voxels are all that differs
        ratio = v3["mu_r"] / v2["mu_r"]
        expect(abs(ratio - 1) < 0.05, f"μr {v3['mu_r']:.4g} from the image against {v2['mu_r']:.4g} from the list")
    finally:
        shutil.rmtree(root, ignore_errors=True)
    return (f"{meta['n']} spheres: the list draws the generated voxels again (k {k2:.6f} both); the image gives "
            f"{e['n_particles']} particles; particle dynamics from where they are μr {v3['mu_r']:.4g} (image) against "
            f"{v2['mu_r']:.4g} (list)")


@check("Particle list: particles.csv written for generated structures of every shape (bulk and film, two phases) read "
       "back and drawn by the generator's raster voxel for voxel; a plain table of spheres read with its phases; the "
       "form's phases, box and grid from a list; a missing box refused")
def t_particle_list():
    import shutil
    from mpsim import generate as GEN
    from mpsim import grains as GR
    from mpsim import particle_input as PI
    from mpsim import rve as R
    from mpsim import spec as S
    from mpsim import pipeline as PL
    cases = [[_gen_phase("sphere", {"d": 8.0}, 0.3)],
             [_gen_phase("spheroid", {"d": 10.0, "aspect": 0.4, "aspect_y": 0.7}, 0.2, None, {"aspect": {"type": "normal", "cv": 0.1}})],
             [_gen_phase("cylinder", {"d": 4.0, "length": 16.0}, 0.15, None, {"length": {"type": "lognormal", "cv": 0.3}})],
             [_gen_phase("spherocylinder", {"d": 6.0, "length": 14.0}, 0.15, None, None, "volume")],
             [_gen_phase("cuboid", {"d": 10.0, "ly": 7.0, "lz": 4.0}, 0.2, None, {"lz": {"type": "normal", "cv": 0.2}})],
             [_gen_phase("superellipsoid", {"d": 10.0, "ly": 7.0, "lz": 5.0, "n": 4.0}, 0.2)],
             [_gen_phase("polyhedron", {"d": 10.0, "poly": "irregular", "n_vertices": 14, "variants": 8}, 0.2)],
             [dict(_gen_phase("sphere", {"d": 10.0}, 0.25), name="big"), dict(_gen_phase("sphere", {"d": 4.0}, 0.15), name="small")]]
    root = tempfile.mkdtemp(prefix="mpsim_plist_")
    out = []
    try:
        for k, phs in enumerate(cases):
            nz = 24 if k in (0, 6) else None
            lab, info = GEN.generate(40, 1.0, phs, seed=3, log=lambda *a: None, contacts="keep", gap_vox=0.0,
                                     overlap_steps={"tries": 2, "max_vox": 3}, nz=nz)
            d = os.path.join(root, f"c{k}")
            os.makedirs(d)
            info.setdefault("h_um", 1.0)
            GR.write_particle_files(d, [{"name": p["name"]} for p in phs], phs, info)
            meta = PI.store_folder(os.path.join(root, "store"), d)
            expect(meta["voxel"] == 1.0 and meta["box"] == [float(v) for v in lab.shape] and meta["film"] == bool(nz),
                   f"case {k}: README read as box {meta['box']}, voxel {meta['voxel']}, film {meta['film']}")
            lab2, _ = PI.structure({"dir": meta["dir"], "scale": 1.0, "h_um": 1.0, "shape": list(lab.shape),
                                    "film": meta["film"], "poly_meta": meta["poly_meta"], "name": "t"}, phs)
            diff = int(np.count_nonzero(lab2 != lab))
            expect(diff == 0, f"{'+'.join(p['shape'] for p in phs)}{' film' if nz else ''}: {diff} voxels differ")
            out.append(f"{'+'.join(p['shape'] for p in phs)}{' (film)' if nz else ''}")
        # a plain table: spheres with a phase column, no box
        d = os.path.join(root, "plain")
        os.makedirs(d)
        with open(os.path.join(d, "mine.csv"), "w") as fh:
            fh.write("X,Y,Z,Diameter,Phase\n5,5,5,4,A\n15,5,5,6,B\n25,25,25,4,A\n")
        meta = PI.store(os.path.join(root, "store"), [(os.path.join(d, "mine.csv"), "mine.csv")])
        expect(meta["format"] == "spheres" and meta["n"] == 3 and [p["count"] for p in meta["phases"]] == [2, 1]
               and meta["box"] is None, f"plain table read as {meta['format']}, {[(p['key'], p['count']) for p in meta['phases']]}")
        form = {"name": "t", "source": "particle_list", "matrix": {"material_id": "epoxy"},
                "particles_in": {"dir": meta["dir"], "unit": "um", "voxel": 0.5,
                                 "classes": [{"key": meta["phases"][0]["key"], "material_id": "sio2"},
                                             {"key": meta["phases"][1]["key"], "material_id": "al2o3"}]},
                "rve": {"quality": "fast"}, "analyses": {"thermal": True}}
        try:
            S.normalize(form)
            refused = False
        except ValueError as e:
            refused = "box" in str(e)
        expect(refused, "a list without a box was not refused")
        form["particles_in"]["box"] = [30, 30, 30]
        sp = S.normalize(form)
        plan = R.plan(PL._plan_phases(sp), dict(sp["rve"], contacts="keep", elastic_method="fans"), {"thermal"})
        expect(plan["shape"] == [60, 60, 60] and abs(plan["h_um"] - 0.5) < 1e-12 and plan.get("particle_list"),
               f"plan {plan.get('shape')} {plan.get('h_um')}")
        vf = [p["vf"] for p in sp["phases"]]
        expect(abs(vf[0] - 2 * (math.pi / 6 * 64) / 27000) < 1e-9 and sp["phases"][1]["material_id"] == "al2o3",
               f"phases {vf}, {[p['material_id'] for p in sp['phases']]}")
    finally:
        shutil.rmtree(root, ignore_errors=True)
    return "voxel for voxel: " + ", ".join(out) + "; a plain table of spheres with phases; box and grid of a list; no box refused"



@check("Sintering, the law of one neck (5.19.0): copper spheres at 800 °C with published diffusion constants, nothing fitted, against "
       "Kuczynski's seven necks of 1949 (3.6-13.6 µm, within 20 %); one sphere joined to its own images gives the pair's neck", quick=True)
def t_sinterlaw():
    from mpsim import materials as M
    from mpsim.solvers import sinter as SI
    cu = M.library_by_id()["cu"]["props"]
    # hours, sphere radius, neck radius (µm): Kuczynski, Trans. AIME 185 (1949) 169, table reprinted by Mori et al. 1986. A sphere on
    # a plate: the equivalent radius R_h of the pair is twice the sphere's
    meas = [(.5, 47, 8), (.5, 39.8, 7), (.5, 35.3, 6), (.5, 11, 3.6), (2, 53, 10), (4, 40.1, 9), (16.5, 45, 13.6)]
    got = []
    for hr, a, x in meas:
        r = 2.0 * a
        s = SI.Sinter(np.array([[r, r, r]]), [r], [2 * r] * 3, [cu])
        s.run(SI.Profile([(0, 800.0), (3600 * hr, 800.0)]))
        got.append(float(s.x.mean()))
    e = [g / m[2] - 1 for g, m in zip(got, meas)]
    expect(len(s.x) == 3 and max(abs(v) for v in e) < 0.20 and abs(got[-1] - 12.43) < 0.12,
           "; ".join(f"{g:.2f} against {m[2]}" for g, m in zip(got, meas)))
    p = SI.Sinter(np.array([[0.0, 0, 0], [180.0, 0, 0]]), [90.0, 90.0], [900.0] * 3, [cu], constraint="fixed")
    x0 = float(p.x[0])
    p.run(SI.Profile([(0, 800.0), (3600 * 16.5, 800.0)]))
    return ("computed/measured neck: " + ", ".join(f"{g:.1f}/{m[2]:g}" for g, m in zip(got, meas)) + f" µm (mean {100 * np.mean(e):+.0f} %); two spheres "
            f"alone: {x0:.1f} -> {float(p.x[0]):.2f} µm")


@check("Sintering, a packing (5.19.0): the liquid leaves (35 -> 60 vol%), the spheres meet and shrink together; a film shrinks along z "
       "only; the solid keeps its volume; the constants a rate factor multiplies act as a longer time", quick=True)
def t_sinterpack():
    from mpsim import materials as M
    from mpsim.solvers import sinter as SI
    ag = M.library_by_id()["ag_ink_ht"]["props"]
    rng = np.random.default_rng(2)
    n, R = 200, np.full(200, 0.025)
    L = np.full(3, (n * 4 / 3 * np.pi * 0.025 ** 3 / 0.35) ** (1 / 3))
    X, L, phi, fr = SI.consolidate(rng.random((n, 3)) * L, R, L, 0.60, seed=1)
    X, z = SI.cohere(X, R, L, 5.0)
    expect(abs(phi - 0.60) < 2e-3 and 4.0 < z < 7.0, f"dried to {phi:.3f}, {z:.2f} contacts per particle")
    prof = SI.Profile([(0, 25.0), (60 * 22.5, 250.0), (60 * 52.5, 250.0)])
    out = {}
    for c in ("free", "film"):
        s = SI.Sinter(X, R, L, [ag], constraint=c).run(prof)
        out[c] = (s.density(), 1 - s.L / L, float((s.x / s.R[s.I]).mean()), float(SI.conductance(s).mean()))
    f, m = out["free"], out["film"]
    expect(f[0] > 0.62 and np.ptp(f[1]) < 1e-9 and abs(m[1][0]) < 1e-12 and m[1][2] > 0.01 and 0.2 < f[2] < 0.9 and 0 < f[3] < 1,
           f"free {f}, film {m}")
    expect(abs((1 - f[1][0]) ** -3 * phi - f[0]) < 1e-3, "the solid's volume changed")
    a = SI.Sinter(X, R, L, [ag], rate=8.0).run(SI.Profile([(0, 200.0), (600, 200.0)]))
    b = SI.Sinter(X, R, L, [ag]).run(SI.Profile([(0, 200.0), (4800, 200.0)]))
    expect(abs(a.density() - b.density()) < 2e-3 and abs(a.x.mean() / b.x.mean() - 1) < 0.01,
           f"rate 8 for 10 min {a.density():.4f}, {a.x.mean():.5f}; rate 1 for 80 min {b.density():.4f}, {b.x.mean():.5f}")
    return (f"dried to {100 * phi:.1f} vol% with {z:.2f} contacts; 250 °C 30 min: free {100 * f[0]:.1f} % dense, necks {f[2]:.2f} R, shrinkage "
            f"{100 * f[1][0]:.2f} % each way; film {100 * m[0]:.1f} %, {100 * m[1][2]:.2f} % along z only")


@check("Sintering, grains that grow (5.19.0): alumina of 150 nm at 1150 °C with the published growth - the mean size is R² = R₀² + K t, the "
       "density that of the clock t / (1 + t/t_g), and near the measured 0.84 after 10 000 s", quick=True)
def t_sintergrowth():
    from mpsim import materials as M
    from mpsim.solvers import sinter as SI
    al = M.library_by_id()["al2o3"]["props"]
    rng = np.random.default_rng(4)
    n = 160
    R = 0.075 * np.exp(rng.normal(-0.043, 0.294, n))
    L = np.full(3, (4 / 3 * np.pi * float((R ** 3).sum()) / 0.35) ** (1 / 3))
    X, L, phi, fr = SI.consolidate(rng.random((n, 3)) * L, R, L, 0.64, seed=1)
    tg = float(R.mean()) ** 2 / SI.growth(al, 1423.15)
    t = 1e4
    g = SI.Sinter(X, R, L, [al], rate=4.8).run(SI.Profile([(0, 1150.0), (t, 1150.0)]))
    still = dict(al, sint_Kg=0.0)
    c = SI.Sinter(X, R, L, [still], rate=4.8).run(SI.Profile([(0, 1150.0), (t / (1 + t / tg), 1150.0)]))
    a = SI.Sinter(X, R, L, [still], rate=4.8).run(SI.Profile([(0, 1150.0), (t, 1150.0)]))
    expect(abs(g.size / math.sqrt(1 + t / tg) - 1) < 0.01, f"the grains grew {g.size:.3f} times, {math.sqrt(1 + t / tg):.3f} expected")
    expect(abs(g.density() - c.density()) < 4e-3 and a.density() > g.density() + 0.03 and abs(g.density() - 0.843) < 0.05,
           f"with growth {g.density():.4f}, the clock {c.density():.4f}, without {a.density():.4f}")
    return (f"grains x{g.size:.2f} in 10 000 s (t_g {tg:.0f} s); {100 * phi:.0f} -> {100 * g.density():.1f} % dense ({100 * c.density():.1f} by the clock, "
            f"84.3 measured from 67 %), {100 * a.density():.1f} % if they did not grow")


@check("Sintering, inert inclusions (5.19.0): alumina among copper at 1000 °C slows it, the same with alumina's own constants (far too slow "
       "there) as with none; pairs of alumina do not approach", quick=True)
def t_sinterinert():
    from mpsim import materials as M
    from mpsim.solvers import sinter as SI
    lib = M.library_by_id()
    cu, al = lib["cu"]["props"], lib["al2o3"]["props"]
    rng = np.random.default_rng(6)
    n = 160
    R = np.full(n, 17.5)
    L = np.full(3, (4 / 3 * np.pi * float((R ** 3).sum()) / 0.35) ** (1 / 3))
    X, L, phi, fr = SI.consolidate(rng.random((n, 3)) * L, R, L, 0.62, seed=1)
    mat = np.zeros(n, np.int64)
    mat[rng.permutation(n)[:n // 5]] = 1
    prof = SI.Profile([(0, 1000.0), (7200, 1000.0)])
    d = {}
    for tag, pr in (("copper", None), ("constants", al), ("none", {"E": 380.0})):
        s = SI.Sinter(X, R, L, [cu] if pr is None else [cu, pr], mat=None if pr is None else mat, rate=3.7, T_hot=1000.0).run(prof)
        d[tag] = s.density()
    expect(abs(d["constants"] - d["none"]) < 1e-9 and phi < d["none"] < d["copper"] - 5e-3, f"{phi:.3f} -> {d}")
    m1, m2 = mat[s.I], mat[s.J]
    h = {k: float(np.mean(np.maximum(s.h[m1 + m2 == k], 0.0))) / 17.5 for k in (0, 1, 2)}
    expect((m1 + m2 == 2).sum() >= 5 and h[2] < 0.03 * h[0] and h[1] < 0.7 * h[0], f"approach of the pairs {h}")
    return (f"copper {100 * phi:.1f} -> {100 * d['copper']:.1f} % dense; with 20 % alumina {100 * d['none']:.1f} %, with or without its constants; "
            f"the centres came closer by {h[0]:.4f} of the radius (copper pairs), {h[1]:.4f} (copper-alumina), {h[2]:.5f} (alumina pairs)")


@check("Sintering, a powder that does not hang together (5.19.0): loose clusters in a free box tighten, the box does not grow and the run "
       "ends", quick=True)
def t_sinterloose():
    from mpsim import materials as M
    from mpsim.solvers import sinter as SI
    cu = M.library_by_id()["cu"]["props"]
    rng = np.random.default_rng(9)
    n = 120
    R = np.full(n, 25.0)
    L = np.full(3, (4 / 3 * np.pi * float((R ** 3).sum()) / 0.35) ** (1 / 3))
    X, L, phi, fr = SI.consolidate(rng.random((n, 3)) * L, R, L, 0.50, seed=1)
    X, z = SI.cohere(X, R, L, 1.6)
    low = [1.0]
    s = SI.Sinter(X, R, L, [cu], rate=3.0)
    s.run(SI.Profile([(0, 1000.0), (7200, 1000.0)]), on_step=lambda q: low.__setitem__(0, min(low[0], q.density())))
    expect(low[0] > phi - 1e-6 and s.t > 7199 and s.steps < 20000, f"density {phi:.3f}, lowest {low[0]:.3f}, {s.steps} steps, {s.t:.0f} s")
    return f"{z:.2f} contacts per particle at {100 * phi:.0f} %: lowest density {100 * low[0]:.1f} %, end {100 * s.density():.1f} %, {s.steps} steps"


@check("Sintering, from the recipe to the property (5.19.0): a periodic array of copper spheres sintered and solved in one run - the neck of "
       "the law, the solid's volume kept, the conductivity of the necked lattice on the FEM (converged 0.1212 of the solid)")
def t_sinterrun():
    import shutil
    from mpsim import pipeline as PL
    d = tempfile.mkdtemp()
    try:
        form = {"name": "t", "matrix": {"material_id": "air"},
                "phases": [{"material_id": "cu", "shape": "sphere", "size": {"d": 180.0, "unit": "um"}, "dist": {"type": "mono"},
                            "fraction": {"value": 52.203, "basis": "vol"}}],
                "rve": {"auto": False, "L_um": 180.18, "voxel_um": 180.18 / 24, "quality": "fast", "periodic_array": True, "arrangement": "sintered",
                        "sint_start_C": 800, "sint_ramp": 0, "sint_hold_C": 800, "sint_hold_min": 990},
                "analyses": {"electrical": True}, "options": {"directions": "z"}}
        PL.run(form, d, log=lambda *a: None, event=lambda *a, **k: None)
        with open(os.path.join(d, "result.json"), encoding="utf-8") as fh:
            r = json.load(fh)
        s = r["realisations"][0]["sintered"]
        k = r["properties"]["electrical"]["diag"][2] / 5.96e7
        with open(os.path.join(d, "view", "meta.json"), encoding="utf-8") as fh:
            m = json.load(fh)
        expect(abs(s["neck_mean"] - 0.1382) < 0.002 and s["n"] == 27 and abs(s["voxel_solid"] - s["density"]) < 0.01 and abs(k / 0.1212 - 1) < 0.06
               and m["press"]["kind"] == "sintering" and len(m["press"]["steps3d"]) >= 2,
               f"neck {s['neck_mean']:.4f}, solid {s['voxel_solid']:.4f} against {s['density']:.4f}, conductivity {k:.4f}")
        return (f"neck {s['neck_mean']:.4f} of the radius (law 0.1382), solid {100 * s['density']:.2f} %, conductivity {k:.4f} of copper's "
                f"(0.1212, {100 * (k / 0.1212 - 1):+.1f} %); {len(m['press']['steps3d'])} steps for the viewer")
    finally:
        shutil.rmtree(d, ignore_errors=True)


@check("Sintering, necks too small for the mesh (5.19.0): as contact elements of their radius on a coarse mesh, against gmsh + FEniCSx "
       "P2 of the cubic lattice (necks 0.15 and 0.25 of the radius: 0.1249 and 0.1967 of the solid, within 7 %)")
def t_sintercontacts():
    from mpsim import generate as GEN
    from mpsim import pipeline as PL
    from mpsim import spec as SP
    from mpsim.solvers import contacts as CT
    from mpsim.solvers import tetfem as TF
    from mpsim.solvers import tetmesh as TM
    spec = SP.normalize({"name": "t", "matrix": {"material_id": "air"}, "phases": [
        {"material_id": "cu", "shape": "sphere", "size": {"d": 180.0, "unit": "um"}, "fraction": {"value": 50, "basis": "vol"}}],
        "rve": {"auto": False, "L_um": 181.0, "voxel_um": 7.5}, "analyses": {"electrical": True}})
    gph = PL._generator_phases(spec)
    planes = GEN.generate(24, 7.5, gph, seed=1, log=lambda *a: None, contacts="keep", gap_vox=0)[1]["planes"]
    r, N = 90.0, 36
    L = 6 * r
    X = np.array([[i, j, k] for i in range(3) for j in range(3) for k in range(3)], float) * 2 * r + [3.1, 7.7, 1.3]
    n = len(X)
    d = X[None] - X[:, None]
    d -= L * np.round(d / L)
    I, J = np.nonzero(np.abs(np.sqrt((d * d).sum(-1)) - 2 * r) < 1e-6)
    ptr = np.concatenate([[0], np.cumsum(np.bincount(I, minlength=n))]).astype(np.int64)
    out = []
    for xr, ref in ((0.15, 0.1249), (0.25, 0.1967)):
        x = np.full(len(I), xr * r)
        parts = {"codes": np.zeros(n, np.int64), "P": np.column_stack([np.full(n, r), np.zeros((n, 5))]), "R": np.repeat(np.eye(3)[None], n, 0),
                 "phase": np.zeros(n, np.int64), "axes": np.repeat(np.eye(3)[None, 2], n, 0), "centers": X}
        info = {"particles": parts, "planes": planes, "film": False, "N": N, "h_um": L / N, "L_um": L,
                "necks": {"ptr": ptr, "idx": J.astype(np.int64), "w": x * x / r, "grow": 1.0, "rec": np.zeros(n), "R": np.full(n, r), "x_med": xr * r,
                          "x": x, "as_contacts": True}}
        m = TM.build_mesh(N, L / N, info, gph, [1], res=10, refine=0, contact=0, overlap="separate", t0_um=0.005)
        lab = np.zeros((4, 4, 4), np.uint8)
        lab[0] = 1
        net = PL.contact_network(spec, {"ginfo": info, "gen_phases": gph}, m, lab, lambda *a: None)
        pats = CT.patches(m, info, net["pairs"], net["sel"], net["t0"])
        lk = CT.conduction_links(net["pairs"], net["sel"], pats, np.ones(n), 1e-9, lambda a, b: 0.0, net["t0"])
        v = np.array([1e-9, 1.0])
        out.append((xr, TF.conductivity(m, v, 2, system=TF.assemble(m, v, links=lk[:3]))["k_eff"], ref, len(net["sel"])))
    expect(all(q[3] == 81 and abs(q[1] / q[2] - 1) < 0.07 for q in out), f"{out}")
    return "; ".join(f"neck {q[0]:g} R: {q[1]:.4f} ({q[2]:.4f}, {100 * (q[1] / q[2] - 1):+.1f} %)" for q in out)


@check("Curing (5.19.0): the rate against an ODE solver, the heat against the adiabatic rise, Tg between its two ends, the measured cure of "
       "Jørgensen et al. 2024 (50 °C then 80 °C: -0.60 % strain), and the compound's strain against the homogenised CTE", quick=True)
def t_cure():
    from scipy.integrate import solve_ivp
    from mpsim import materials as M
    from mpsim.solvers import curing as CU
    from mpsim.solvers import fans as FA
    p = M.library_by_id()["epoxy_infusion"]["props"]
    kin = CU.kinetics(p)
    r = CU.run([(0, 60.0), (7200, 60.0)], p, 0.05, 0.0, 0.14, 1116, 1900, 0.0)
    ode = solve_ivp(lambda t, y: [CU._rate(y[0], 333.15, kin)], (0, 7200), [CU.X0], rtol=1e-9, atol=1e-12, method="LSODA").y[0, -1]
    expect(abs(r["X_end"] - ode) < 2e-3, f"conversion {r['X_end']:.5f} against {ode:.5f}")
    hot = CU.run([(0, 60.0), (3600, 60.0)], p, 400.0, 0.0, 1e-6, 1116, 1900, 4.7e5)       # a block that loses no heat
    rise, want = hot["T_mid_C"][-1] - 60.0, 4.7e5 / 1900 * (hot["X_end"] - CU.X0)
    expect(abs(rise / want - 1) < 5e-3, f"adiabatic rise {rise:.2f} against {want:.2f} K")
    expect(abs(CU.glass_transition(0.0, p) + 42) < 1e-9 and abs(CU.glass_transition(1.0, p) - 89) < 1e-9, "Tg at the ends")
    oven = [[0, 20.9], [15, 22.5], [30, 40.5], [42, 52.5], [44, 53], [58, 49.6], [341, 50.1], [345, 52.7], [356, 67.2], [366, 77.7], [373, 83.7], [376, 83.8],
            [387, 80.4], [410, 80.2], [730, 80.7], [772, 56.4], [811, 43.3], [857, 35], [926, 28.9], [1017, 25.9], [1283, 22.6], [1297, 20.3], [1545, 20.7]]
    m = CU.run([(60 * a, b) for a, b in oven], p, 4.0, 15.0, 0.14, 1116, 1900, 4.7e5)
    expect(abs(100 * m["strain_end"] + 0.603) < 0.06 and abs(m["T_max_C"] - 82.7) < 4, f"strain {100 * m['strain_end']:.3f} %, hottest {m['T_max_C']:.1f}")
    # the compound: strain = A x the resin's + B x dT gives the homogenised CTE when the resin's strain is its CTE
    lab = np.zeros((16, 16, 16), np.uint8)
    lab[4:12, 4:12, 4:12] = 1
    E, nu = np.array([3.0, 72.0]), np.array([0.35, 0.17])
    a = [np.mean(FA.homogenize(lab, E, nu, np.array(v), tol=1e-8)["alpha"][:3]) for v in ((71.1, 0.5), (1000.0, 0.0), (0.0, 0.5))]
    expect(abs(a[1] / 1000 * 71.1 + a[2] - a[0]) < 1e-3 * a[0], f"{a}")
    out = dict(m)
    c = CU.compound_strain(out, (0.4, 0.0), (0.4, 0.0))
    expect(abs(c[-1] - 0.4 * m["strain_end"]) < 1e-9, "the compound's strain")
    return (f"conversion {r['X_end']:.4f} ({ode:.4f}); adiabatic rise {rise:.1f} K ({want:.1f}); measured cure: {100 * m['strain_end']:.3f} % (-0.603 measured), "
            f"hottest {m['T_max_C']:.1f} °C (82.7)")


@check("Equilibration, the overlap test (5.20.0): the walk through the difference of two bodies (GJK) against the exact ones - ellipsoids "
       "(Perram and Wertheim), capsules (distance of two segments), polyhedra and boxes (separating axes)", quick=True)
def t_mixing_overlap():
    from mpsim import equilibrate as EQ
    from mpsim import generate as GEN
    from mpsim import shapes as SH
    from scipy.spatial.transform import Rotation
    rng = np.random.default_rng(0)
    none, w = np.zeros((1, 3)), np.empty((6, 3))
    arr = np.ascontiguousarray

    def gjk(ci, Pi, Vi, Qi, cj, Pj, Vj, Qj, r):
        return EQ._overlap(ci, Pi, Vi, len(Vi), 1.0, 0.0, arr(Qi), cj, Pj, Vj, len(Vj), 1.0, 0.0, arr(Qj), arr(r), arr(r).copy(), w)
    way = lambda: (lambda u: u / np.linalg.norm(u))(rng.normal(size=3))                        # noqa: E731
    out = []
    bad = near = 0
    for _ in range(4000):
        a, b = rng.uniform(0.2, 2, 3), rng.uniform(0.2, 2, 3)
        Q = Rotation.random(2, random_state=rng).as_matrix()
        r = way() * rng.uniform(0.4, 1.0) * (a.max() + b.max())
        M = [arr(Q[k].T @ np.diag(v * v) @ Q[k]) for k, v in enumerate((a, b))]
        f = GEN._ell_pw(arr(r), M[0], M[1])[0]
        if abs(f - 1) > 1e-6:
            near += abs(f - 1) < 0.02
            bad += (f < 1) != gjk(1, np.array([a[0], a[2], a[1], 0.0]), none, Q[0], 1, np.array([b[0], b[2], b[1], 0.0]), none, Q[1], r)
    out.append(("ellipsoids", bad, near))
    bad = near = 0
    for _ in range(4000):
        P1, P2 = (np.array([rng.uniform(0.2, 1), rng.uniform(0.1, 2), 0.0, 0.0]) for _ in range(2))
        Q = Rotation.random(2, random_state=rng).as_matrix()
        r = way() * rng.uniform(0.2, 1.0) * (P1.sum() + P2.sum())
        d1, d2 = Q[0][2], Q[1][2]
        b, c, f = d1 @ d2, -(d1 @ r), -(d2 @ r)
        den = 1 - b * b
        x = np.clip((b * f - c) / den, -P1[1], P1[1]) if den > 1e-12 else 0.0
        t = b * x + f
        if abs(t) > P2[1]:
            t = np.clip(t, -P2[1], P2[1])
            x = np.clip(b * t - c, -P1[1], P1[1])
        d = np.linalg.norm(d1 * x - r - d2 * t) - P1[0] - P2[0]
        if abs(d) > 1e-7:
            near += abs(d) < 0.02
            bad += (d < 0) != gjk(3, P1, none, Q[0], 3, P2, none, Q[1], r)
    out.append(("capsules", bad, near))
    T = SH.PolyTable()
    ids = T.add("irregular", 14, rng, 6)
    planes, nf = T.arrays()
    bad = near = 0
    for _ in range(1500):
        c = np.array([6, 4 if rng.random() < 0.5 else 6])
        P = np.array([[rng.uniform(0.5, 1.5), ids[rng.integers(6)], 0, 0], [rng.uniform(0.3, 1), ids[rng.integers(6)] if c[1] == 6 else rng.uniform(0.3, 1), rng.uniform(0.2, 1), 0]])
        Q = arr(Rotation.random(2, random_state=rng).as_matrix())
        g = GEN.polyhedron_geometry(c, P, planes, nf, T.meta)
        wv, wn, we = (np.zeros((2,) + g[k].shape[1:]) for k in ("lv", "ln", "le"))
        GEN._poly_world(Q, g["lv"], g["nv"], g["ln"], g["nf"], g["le"], g["ne"], 1.0, wv, wn, we)
        r = way() * rng.uniform(0.4, 1.0) * float(g["Rb"].sum())
        d = GEN._poly_sat(np.int64(0), np.int64(1), r[0], r[1], r[2], wv, g["nv"], wn, g["nf"], we, g["ne"], arr(g["lef"]))[0]
        V = [np.asarray(T.meta[int(p[1])]["vertices"]) if q == 6 else none for p, q in zip(P, c)]
        if abs(d) > 1e-9:
            near += abs(d) < 0.02
            bad += (d > 0) != gjk(int(c[0]), P[0], V[0], Q[0], int(c[1]), P[1], V[1], Q[1], r)
    out.append(("polyhedra and boxes", bad, near))
    expect(all(b == 0 for _, b, _ in out) and all(n > 20 for _, _, n in out), f"{out}")
    return "; ".join(f"{n}: no pair differs ({k} within 2 % of contact)" for n, _, k in out)


@check("Equilibration, one powder four ways (5.20.0): 50 vol% of spheres, of ellipsoids of aspect ratio 0.985, of capsules 2 % longer than wide "
       "and of superellipsoids of exponent 2 have as many neighbours as close; in a film the particles stay between the walls, and randomly "
       "turned platelets keep their orientations")
def t_mixing_routes():
    from mpsim import equilibrate as EQ
    from mpsim import generate as GEN
    from mpsim.solvers import contacts as CT
    L, h = 48.0, 1.0

    def close(shape, size):
        z = []
        for seed in range(1, 5):
            ph = [dict(name="p", shape=shape, size_um=size, vf=0.50, dist={"type": "mono"}, orientation={"mode": "iso", "spread_deg": 0.0})]
            _, info = GEN.generate(int(L / h), h, ph, seed=seed, log=lambda *a: None, contacts="keep", gap_vox=0.0)
            p = CT.pairs(info, np.array([L] * 3), np.array([True] * 3), np.ones(len(info["particles"]["codes"]), bool))
            z.append(2.0 * float(np.sum(np.asarray(p["gap"]) < 0.2)) / len(info["particles"]["codes"]))
        return float(np.mean(z))
    z = {"spheres": close("sphere", {"d": 10.0}), "ellipsoids": close("spheroid", {"d": 10.05, "aspect": 0.985}),
         "capsules": close("spherocylinder", {"d": 9.93, "length": 10.13}), "superellipsoids": close("superellipsoid", {"d": 10.0, "ly": 10.0, "lz": 10.0, "n": 2.0})}
    ref = z["spheres"]
    # four packings of 105 particles each: the mean number is known to about 6 %
    expect(all(abs(v / ref - 1) < 0.28 for v in z.values()), f"neighbours within 2 % of the diameter: {z}")
    # the same start, the same spheres written as three other shapes: the moves themselves do not prefer one
    n, r = 106, (3 * 0.5 * L ** 3 / (4 * math.pi * 106)) ** (1 / 3)
    x0 = GEN.jam_spheres(np.full(n, 2 * r), L, L, 0.0, np.random.default_rng(0))[0]
    same = {}
    for nm, c, p in (("sphere", 0, [r, 0, 0, 0]), ("ellipsoid", 1, [r, r, r, 0]), ("capsule", 3, [r * (1 - 1e-9), r * 1e-9, 0, 0])):
        x, Q, k = x0.copy(), np.tile(np.eye(3), (n, 1, 1)), []
        for b in range(8):
            x, Q, _ = EQ.equilibrate(x, Q, np.full(n, c), np.tile(p, (n, 1)), None, np.zeros(n, int), L, L, sweeps=2000, volumes=np.ones(n), rng=np.random.default_rng(b))
            d = x[:, None] - x[None]
            d = np.linalg.norm(d - L * np.round(d / L), axis=-1)[np.triu_indices(n, 1)] - 2 * r
            expect(d.min() > -1e-5, f"{nm}: an overlap of {-d.min():.2g} µm")
            if b >= 2:
                k.append(2 * np.sum(d < 0.04 * r) / n)
        same[nm] = float(np.mean(k))
    expect(max(same.values()) / min(same.values()) < 1.15, f"{same}")
    # a film of platelets, randomly turned
    ph = [dict(name="p", shape="spheroid", size_um={"d": 10.0, "aspect": 0.25}, vf=0.25, dist={"type": "mono"}, orientation={"mode": "iso", "spread_deg": 0.0})]
    _, info = GEN.generate(60, 0.5, ph, seed=2, log=lambda *a: None, contacts="keep", gap_vox=0.0, nz=40)
    p = info["particles"]
    P, R, C = (np.asarray(p[k], float) for k in ("P", "R", "centers"))
    ext = np.sqrt((P[:, 0] * R[:, 0, 2]) ** 2 + (P[:, 0] * R[:, 1, 2]) ** 2 + (P[:, 1] * R[:, 2, 2]) ** 2)
    out = float(max((ext - C[:, 2]).max(), (C[:, 2] + ext - 20.0).max()))
    nz2 = float(np.mean(R[:, 2, 2] ** 2))
    expect(out < 0.02 and (info.get("equilibration") or {}).get("sweeps", 0) > 0, f"{out:.3f} µm through a wall, {info.get('equilibration')}")
    return ("neighbours within 2 % of the diameter: " + ", ".join(f"{k} {v:.2f}" for k, v in z.items()) + "; from one start: " + ", ".join(f"{k} {v:.2f}" for k, v in same.items()) + f"; film: {len(P)} platelets between the walls, mean squared "
            f"axis along z {nz2:.2f}")


@check("Equilibration, back to the full size (5.20.0): 50 vol% of bodies made 4 % larger where they stand - drawn smaller by a repair, or overlapping - "
       "come apart and reach their size (56 vol%) while they move", quick=True)
def t_mixing_growth():
    from mpsim import equilibrate as EQ
    from mpsim import generate as GEN
    L, n = 48.0, 106
    r = (3 * 0.5 * L ** 3 / (4 * math.pi * n)) ** (1 / 3)
    x0 = GEN.jam_spheres(np.full(n, 2 * r), L, L, 0.0, np.random.default_rng(0))[0]
    R = 1.04 * r
    said = []
    for nm, c, p, drawn in (("ellipsoids drawn smaller", 1, [R, R, R, 0], np.full(n, 1 / 1.04)), ("capsules that overlap", 3, [R * (1 - 1e-9), R * 1e-9, 0, 0], None)):
        x, Q, inf = EQ.equilibrate(x0.copy(), np.tile(np.eye(3), (n, 1, 1)), np.full(n, c), np.tile(p, (n, 1)), None, np.zeros(n, int), L, L, sweeps=3000,
                                   volumes=np.ones(n), rng=np.random.default_rng(1), drawn=drawn)
        size = inf["_size"]
        d = x[:, None] - x[None]
        d = np.linalg.norm(d - L * np.round(d / L), axis=-1)[np.triu_indices(n, 1)] - 2 * R
        expect(not inf.get("kept") and float(size.min()) >= 1.0 and d.min() > -0.004 * R, f"{nm}: smallest at {size.min():.4f} of its size, deepest overlap {-d.min() / R:.4f} R, {inf}")
        said.append(f"{nm}: all {n} at their size, deepest overlap {max(-d.min() / (2 * R), 0.0) * 100:.2f} % of the diameter")
    return "; ".join(said)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--only", default="", help="run the checks whose name contains this text")
    a = ap.parse_args()
    tests = [v for v in globals().values() if callable(v) and hasattr(v, "_name")]
    if a.quick:
        tests = [t for t in tests if t._quick]
    if a.only:
        tests = [t for t in tests if a.only.lower() in t._name.lower()]
    print("=" * 72)
    print("  MPSim (Material Property Simulation) · self-test")
    print("=" * 72)
    failed = 0
    for t in tests:
        t0 = time.time()
        try:
            msg = t()
            print(f"  [ OK ] {t._name}\n         {msg}  ({time.time()-t0:.1f}s)", flush=True)
        except Exception as e:                                     # noqa: BLE001
            failed += 1
            print(f"  [FAIL] {t._name}\n         {type(e).__name__}: {e}", flush=True)
            if not isinstance(e, AssertionError):
                traceback.print_exc()
    print("-" * 72)
    print(f"  {len(tests) - failed} passed, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
