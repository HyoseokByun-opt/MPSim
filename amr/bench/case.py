"""Phase 1 benchmark: the adaptive FV worker (mpsim_amr) against MPSim's uniform finite volume on the same particles.

A bimodal sphere packing comes from MPSim's own generator (touching particles, gap 0). Its particle list goes to the
worker; the reference voxel model is rasterised from the same list with the worker's rule (a voxel takes the material
of the lowest-numbered particle containing its centre), so the two solve the same geometry and a single-level run of
the worker must reproduce the uniform FV to solver tolerance.

    python case.py --out <dir> [--L 38.4 --h 0.2 --dbig 10 --fbig 40 --dsmall 2 --fsmall 5 --kmat 0.2 --kfill 30
                               --levels 3 --res 10 --contact 1 --dirs 0 --uniform-check]

The worker runs through WSL on this laptop (CPU build, scripts/build_wsl.sh) or natively on Windows (--exe).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from numba import njit, prange

APP = Path(__file__).resolve().parents[2] / "app"
sys.path.insert(0, str(APP))
from mpsim import spec as S, generate as GEN, pipeline as PL          # noqa: E402
from mpsim.calibrate import fill_props                                 # noqa: E402
from mpsim.solvers import conduction as COND                           # noqa: E402

# the worker built in WSL by scripts/build_wsl.sh (its default place; MPSIM_AMR_WSL_EXE elsewhere)
WSL_EXE = os.environ.get("MPSIM_AMR_WSL_EXE", "~/mpsim_amr/build-cpu/mpsim_amr")


def packing(L, h, dbig, fbig, dsmall, fsmall, seed=1):
    """Spheres from MPSim's generator: (n, 5) records x, y, z, r, phase (1 = big, 2 = small) and MPSim's labels."""
    N = int(round(L / h))
    phases = [{"material_id": "al2o3", "name": "big", "shape": "sphere", "size": {"d": dbig, "unit": "um"},
               "dist": {"type": "mono"}, "fraction": {"value": fbig, "basis": "vol"}}]
    if fsmall > 0:
        phases.append({"material_id": "al2o3", "name": "small", "shape": "sphere", "size": {"d": dsmall, "unit": "um"},
                       "dist": {"type": "mono"}, "fraction": {"value": fsmall, "basis": "vol"}})
    form = {"name": "bimodal", "matrix": {"material_id": "epoxy"}, "phases": phases,
            "rve": {"auto": False, "L_um": L, "voxel_um": h, "quality": "standard", "auto_enlarge": False, "seed": seed},
            "analyses": {"thermal": True}}
    spec = S.normalize(fill_props(form))
    lab, ginfo = GEN.generate(N, h, PL._generator_phases(spec), seed=seed, log=lambda *a: None, contacts="keep",
                              gap_vox=0.0)
    p = ginfo["particles"]
    if len(p["codes"]) and int(np.max(p["codes"])) != 0:
        raise ValueError("spheres only")
    c = np.mod(np.asarray(p["centers"], float), L)
    r = np.asarray(p["P"], float)[:, 0]
    ph = np.asarray(p["phase"], int) + 1
    return np.column_stack([c, r, ph]).astype(np.float64), lab


@njit(parallel=True, cache=True)
def _raster(N, h, rec, out, best):
    L = N * h
    for m in range(rec.shape[0]):
        cx, cy, cz, r, ph = rec[m, 0], rec[m, 1], rec[m, 2], rec[m, 3], int(rec[m, 4])
        i0, i1 = int(np.floor((cx - r) / h - 0.5)) - 1, int(np.ceil((cx + r) / h - 0.5)) + 1
        j0, j1 = int(np.floor((cy - r) / h - 0.5)) - 1, int(np.ceil((cy + r) / h - 0.5)) + 1
        k0, k1 = int(np.floor((cz - r) / h - 0.5)) - 1, int(np.ceil((cz + r) / h - 0.5)) + 1
        for i in prange(i0, i1 + 1):
            x = (i + 0.5) * h
            dx = x - cx
            dx -= L * np.floor(dx / L + 0.5)
            for j in range(j0, j1 + 1):
                y = (j + 0.5) * h
                dy = y - cy
                dy -= L * np.floor(dy / L + 0.5)
                for k in range(k0, k1 + 1):
                    z = (k + 0.5) * h
                    dz = z - cz
                    dz -= L * np.floor(dz / L + 0.5)
                    if dx * dx + dy * dy + dz * dz < r * r:
                        ii, jj, kk = i % N, j % N, k % N
                        if m < best[ii, jj, kk]:
                            best[ii, jj, kk] = m
                            out[ii, jj, kk] = ph


def raster(N, h, rec):
    """The voxel model of the particle list under the worker's rule (lowest index wins at a voxel centre)."""
    out = np.zeros((N, N, N), np.uint8)
    best = np.full((N, N, N), np.iinfo(np.int32).max, np.int32)
    _raster(N, h, rec, out, best)          # particles in order: a later one never overwrites an earlier one
    return out


def to_wsl(p: Path) -> str:
    s = str(p.resolve()).replace("\\", "/")
    return "/mnt/" + s[0].lower() + s[2:]


def inputs(path: Path, L, N, levels, k, res, contact, dirs, particles: str, result: str, method="gmres", tol=1e-8,
           bf=8, mgs=64, nbuf=1, grid_eff=0.7, verbose=1, max_order=2):
    n0 = N >> levels
    if n0 << levels != N:
        raise ValueError(f"N={N} is not divisible by 2^{levels}")
    path.write_text("\n".join([
        f"amr.n_cell = {n0} {n0} {n0}", f"amr.max_level = {levels}", "amr.ref_ratio = 2",
        f"amr.blocking_factor = {bf}", f"amr.max_grid_size = {mgs}", f"amr.n_error_buf = {nbuf}",
        f"amr.grid_eff = {grid_eff}", "amr.v = 0",
        "geometry.coord_sys = 0", "geometry.prob_lo = 0 0 0", f"geometry.prob_hi = {L} {L} {L}",
        "geometry.is_periodic = 1 1 1",
        f"mpamr.particles = {particles}", "mpamr.k = " + " ".join(repr(float(v)) for v in k),
        f"mpamr.res = {res}", f"mpamr.contact = {contact}", "mpamr.dirs = " + " ".join(str(d) for d in dirs),
        f"mpamr.tol = {tol}", "mpamr.max_iter = 200", f"mpamr.method = {method}", f"mpamr.verbose = {verbose}",
        f"mpamr.max_order = {max_order}", f"mpamr.result = {result}", ""]), encoding="utf-8")


def run_worker(inp: Path, exe: str | None, log: Path, threads=6, extra=()):
    """Runs the worker, returns (result dict, wall seconds, peak resident MB)."""
    t0 = time.time()
    if exe:
        r = subprocess.run([exe, str(inp), *extra], cwd=inp.parent, capture_output=True, text=True,
                           env=dict(os.environ, OMP_NUM_THREADS=str(threads)))
        peak = None
    else:
        cmd = (f"cd '{to_wsl(inp.parent)}' && OMP_NUM_THREADS={threads} OMP_WAIT_POLICY=passive "
               f"/usr/bin/time -v {WSL_EXE} '{inp.name}' " + " ".join(extra))
        r = subprocess.run(["wsl.exe", "-d", "Ubuntu", "-e", "bash", "-lc", cmd], capture_output=True, text=True)
        peak = None
        for line in r.stderr.splitlines():
            if "Maximum resident set size" in line:
                peak = int(line.split()[-1]) / 1024.0
    log.write_text(r.stdout + "\n----\n" + r.stderr, encoding="utf-8")
    if r.returncode != 0:
        raise RuntimeError(f"worker failed ({r.returncode}); see {log}")
    res_file = inp.parent / inp.read_text().split("mpamr.result = ")[1].split("\n")[0].strip()
    return json.loads(res_file.read_text()), time.time() - t0, peak


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--L", type=float, default=38.4)
    ap.add_argument("--h", type=float, default=0.2)
    ap.add_argument("--dbig", type=float, default=10.0)
    ap.add_argument("--fbig", type=float, default=40.0)
    ap.add_argument("--dsmall", type=float, default=2.0)
    ap.add_argument("--fsmall", type=float, default=5.0)
    ap.add_argument("--kmat", type=float, default=0.2)
    ap.add_argument("--kfill", type=float, default=30.0)
    ap.add_argument("--levels", type=int, default=3)
    ap.add_argument("--res", type=float, default=10.0)
    ap.add_argument("--contact", type=int, default=99)
    ap.add_argument("--dirs", type=int, nargs="+", default=[0])
    ap.add_argument("--method", default="gmres")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--extra", nargs="*", default=[], help="extra key=value worker inputs")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--uniform-check", action="store_true", help="also run the worker on one uniform level")
    ap.add_argument("--no-reference", action="store_true")
    ap.add_argument("--exe", default=None, help="a native worker executable instead of the WSL build")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    N = int(round(a.L / a.h))
    k = [a.kmat, a.kfill, a.kfill]
    summary = {"case": vars(a), "N": N}

    t0 = time.time()
    rec, lab_mpsim = packing(a.L, a.h, a.dbig, a.fbig, a.dsmall, a.fsmall, a.seed)
    summary["gen_s"] = time.time() - t0
    summary["particles"] = int(len(rec))
    rec.tofile(out / "particles.bin")
    lab = raster(N, a.h, rec)
    summary["vf_raster"] = [float((lab == i).mean()) for i in range(3)]
    summary["vf_mpsim_labels"] = [float((lab_mpsim == i).mean()) for i in range(3)]
    summary["voxels_differing_from_mpsim_labels"] = float((lab != lab_mpsim).mean())
    del lab_mpsim
    print(json.dumps({k_: summary[k_] for k_ in ("N", "particles", "vf_raster", "voxels_differing_from_mpsim_labels")}),
          flush=True)

    if not a.no_reference:
        ref = {}
        for d in a.dirs:
            r = COND.solve_direction(lab, np.asarray(k, float), d, tol=1e-8, maxiter=20000)
            ref[d] = {"column": [float(v) for v in r["column"]], "iterations": r["iterations"],
                      "seconds": r["seconds"]}
            print(f"uniform FV  dir {d}: K = {r['column']}  it {r['iterations']}  {r['seconds']:.1f} s", flush=True)
        summary["reference"] = ref
    del lab

    runs = [("amr", a.levels)] + ([("uniform", 0)] if a.uniform_check else [])
    for name, lev in runs:
        inp = out / f"inputs_{name}.txt"
        inputs(inp, a.L, N, lev, k, a.res, a.contact, a.dirs, "particles.bin", f"result_{name}.json", method=a.method)
        res, wall, peak = run_worker(inp, a.exe, out / f"log_{name}.txt", a.threads, a.extra)
        summary[name] = {"result": res, "wall_s": wall, "peak_MB": peak}
        for drs in res["directions"]:
            d = drs["dir"]
            line = f"{name:8s} dir {d}: K = {drs['K']}  it {drs['iterations']}  {drs['seconds']:.1f} s"
            if "reference" in summary:
                kr = summary["reference"][d]["column"][d]
                line += f"  vs uniform FV {kr:.6g}: {100 * (drs['K'][d] / kr - 1):+.3f} %"
            print(line, flush=True)
        print(f"{name:8s} cells {res['cells_all_levels']} (uniform {res['uniform_cells']:.0f}, compression "
              f"{res['uniform_cells'] / res['cells_all_levels']:.2f}x), wall {wall:.1f} s, peak {peak} MB", flush=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
