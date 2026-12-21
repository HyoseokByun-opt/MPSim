"""Where a periodic finite-volume solve runs (5.17.0): one entry for the pipeline, its parallel pool and the checks.

Three solvers of the same discretisation (conduction.solve_direction's arguments and result):

* the GPU's conjugate gradients with the FFT (amr_fv.solve_cg), about 44 bytes of device memory per voxel;
* the same algorithm on the CPU (conduction.solve_direction, fvcg.py), about 38 bytes per voxel;
* AMReX's adaptive grid with GMRES and its multigrid (amr_fv.solve_direction), 280 bytes per voxel and more - an
  independent open-source solver to compare with, on the user's choice.

options.fv_solver: "auto" takes the GPU when one answers and the grid fits in its free memory, the CPU otherwise;
"builtin" the CPU; "amrex" AMReX's grid where its memory fits, else as "auto". The run's log says before each solve
where it runs, with what memory, and why not on the GPU. A solve with links from voxel to voxel (contacts of the
network joined across the resin, bridges.py, 5.17.2) runs on the GPU's conjugate gradients where its worker has
passed the check with links (5.17.4, amr_fv.cg_links_on_gpu), on the CPU otherwise; the adaptive grid has no links.
"""
from __future__ import annotations

import os

from . import amr_fv as AF
from . import conduction as CD
from . import fvcg

# what a run writes after the numbers, by r["solver"] and r["device"]
METHOD_SUFFIX = {"gpu-cg": "-gpu", "amrex": "-amrex"}


def ran_on(r):
    """", on the GPU" ... for the line of a result."""
    s, gpu = r.get("solver"), r.get("device") == "gpu"
    return {"gpu-cg": ", on the GPU", "amrex": ", AMReX on the GPU" if gpu else ", AMReX on the CPU",
            "built-in": ", on the CPU"}.get(s, "")


def _threads():
    try:
        import numba
        return int(numba.get_num_threads())
    except Exception:                                                   # noqa: BLE001
        return max(1, (os.cpu_count() or 2) - 1)


def solve(labels, vals, direction, mode="auto", log=None, name="", h_um=1.0, threads=None, **kw):
    """conduction.solve_direction on the solver `mode` asks for; r["solver"] says which it was ("gpu-cg", "amrex",
    "built-in"). log: a line before the solve (where, how much memory) and the reason of a change."""
    say = (lambda t: log(f"    {name}{': ' if name else ''}{t}")) if log is not None else (lambda t: None)
    n = int(labels.size)
    threads = int(threads or _threads())
    plain = not kw.get("film") and not ((kw.get("aniso") or {}).get("aid") is not None
                                        and len((kw.get("aniso") or {}).get("K", ())))
    why = ""
    lk = kw.get("links")
    if lk is not None and len(lk["i"]) and mode != "builtin":
        ok_l, why_l = AF.cg_links_on_gpu()
        if not ok_l:
            if AF._gpu_command() is not None:
                why = f"contacts joined from voxel to voxel: {why_l or 'the GPU worker has no links'}"
            mode = "builtin"
        elif mode == "amrex":
            mode = "auto"                           # the adaptive grid has no links: the GPU's conjugate gradients
    if mode == "amrex" and plain:
        try:
            r = AF.solve_direction(labels, vals, direction, h_um=h_um, threads=threads, **kw)
            a = r["amr"]
            say(f"AMReX adaptive grid{' on the GPU' if r.get('device') == 'gpu' else ' on the CPU'}: {len(a['levels'])} "
                f"level(s), {a['cells']:,} cells for {int(a['uniform_cells']):,} voxels")
            return r
        except (AF.NotSupported, AF.WorkerFailed) as e:
            say(f"{e} -> conjugate gradients with the FFT")
    if mode != "builtin" and plain:
        ok, why = AF.cg_on_gpu()
        if ok:
            say(f"on the GPU ({AF.gpu_name()}), conjugate gradients with the FFT: {n:,} voxels, about "
                f"{n * AF.CG_BYTES_PER_VOXEL / 1e9:.1f} GB of its memory")
            try:
                return AF.solve_cg(labels, vals, direction, h_um=h_um, threads=threads, **kw)
            except (AF.NotSupported, AF.WorkerFailed) as e:
                why = str(e)
    byt = n * (fvcg.BYTES_PER_VOXEL if plain else 130) / 1e9
    say(f"on the CPU, {threads} threads, about {byt:.1f} GB" + (f" (not on the GPU: {why})" if why else ""))
    r = CD.solve_direction(labels, vals, direction, **kw)
    r["solver"] = "built-in"
    return r
