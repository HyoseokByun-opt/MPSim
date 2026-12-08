"""The benchmark set for the analysis PC (Windows, NVIDIA GPU): MPSim voxel models of bimodal sphere packings, the
worker's inputs and a batch file that runs every case on one uniform level and on the adaptive grid, on the GPU and
(for the smaller cases) on the CPU. No Python is needed there; the result JSON files come back for the comparison.

    python make_gpu_bench.py <out dir> [--bin app/bin] [--only case ...]

The workers and their runtime libraries come from app/bin (amr/scripts/install_bin.ps1).
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

APP = Path(__file__).resolve().parents[2] / "app"
sys.path.insert(0, str(APP))
from mpsim import spec as S, generate as GEN, pipeline as PL          # noqa: E402
from mpsim.calibrate import fill_props                                 # noqa: E402

# name, box µm, voxel µm, big d, big vol%, small d, small vol%, run on the CPU too
CASES = [
    ("r10_f1_192", 48.0, 0.25, 20.0, 40.0, 2.0, 1.0, True),
    ("r10_f5_384", 76.8, 0.20, 20.0, 40.0, 2.0, 5.0, True),
    ("r20_f1_512", 102.4, 0.20, 40.0, 40.0, 2.0, 1.0, False),
]
K = [0.2, 30.0, 30.0]        # epoxy matrix, alumina fillers (contrast 150)


def labels_of(L, h, dbig, fbig, dsmall, fsmall, seed=1):
    N = int(round(L / h))
    ph = [{"material_id": "al2o3", "name": "big", "shape": "sphere", "size": {"d": dbig, "unit": "um"},
           "dist": {"type": "mono"}, "fraction": {"value": fbig, "basis": "vol"}},
          {"material_id": "al2o3", "name": "small", "shape": "sphere", "size": {"d": dsmall, "unit": "um"},
           "dist": {"type": "mono"}, "fraction": {"value": fsmall, "basis": "vol"}}]
    form = {"name": "bench", "matrix": {"material_id": "epoxy"}, "phases": ph,
            "rve": {"auto": False, "L_um": L, "voxel_um": h, "quality": "standard", "auto_enlarge": False,
                    "seed": seed}, "analyses": {"thermal": True}}
    spec = S.normalize(fill_props(form))
    lab, ginfo = GEN.generate(N, h, PL._generator_phases(spec), seed=seed, log=lambda *a: None, contacts="keep",
                              gap_vox=0.0)
    return lab.astype(np.uint8), int(len(ginfo["particles"]["codes"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--bin", default=str(APP / "bin"), help="the installed workers and their libraries (app/bin)")
    ap.add_argument("--only", nargs="*", default=None)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    binp = Path(a.bin)
    for f in list(binp.glob("*.exe")) + list(binp.glob("*.dll")) + [binp / "THIRD_PARTY.md"]:
        if f.exists():
            shutil.copy2(f, out / f.name)
    if (binp / "licenses").is_dir():
        shutil.copytree(binp / "licenses", out / "licenses", dirs_exist_ok=True)
    meta = {}
    for name, L, h, db, fb, ds, fs, cpu in CASES:
        if a.only and name not in a.only:
            continue
        t0 = time.time()
        lab, npart = labels_of(L, h, db, fb, ds, fs)
        n = lab.shape
        lab.tofile(out / f"{name}.u8")
        meta[name] = {"L_um": L, "h_um": h, "n": list(n), "particles": npart, "d_big": db, "vol_big": fb,
                      "d_small": ds, "vol_small": fs, "k": K,
                      "vf": [float((lab == i).mean()) for i in range(3)], "gen_s": round(time.time() - t0, 1)}
        print(name, meta[name], flush=True)
        (out / f"{name}.txt").write_text("\n".join([
            f"geometry.prob_hi = {n[0] * h!r} {n[1] * h!r} {n[2] * h!r}", "mpamr.source = labels",
            f"mpamr.labels = {name}.u8", f"mpamr.n = {n[0]} {n[1]} {n[2]}", "mpamr.nlab = 3",
            "mpamr.k = " + " ".join(repr(v) for v in K), "mpamr.dirs = 0", "mpamr.tol = 1e-9", "mpamr.verbose = 1",
            ""]), encoding="utf-8")
        del lab
    bs = chr(92)
    bat = ["@echo off",
           f"rem MPSim AMReX benchmark (adaptive finite volume, GPU and CPU). Results go to results{bs} - send it back.",
           "cd /d %~dp0", "if not exist results mkdir results",
           f"nvidia-smi > results{bs}nvidia-smi.txt 2>&1",
           f"nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv > results{bs}gpu.txt 2>&1",
           f"wmic cpu get name,numberofcores,numberoflogicalprocessors > results{bs}cpu.txt 2>&1",
           f"wmic computersystem get totalphysicalmemory >> results{bs}cpu.txt 2>&1"]
    for dev, exe in (("gpu", "mpsim_amr_cuda.exe"), ("cpu", "mpsim_amr_cpu.exe")):
        for name, L, h, db, fb, ds, fs, cpu in CASES:
            if name not in meta or (dev == "cpu" and not cpu):
                continue
            # a uniform grid that needs more than a card holds (8 (restart + 20) bytes per cell): automatic only
            uniform_ok = dev == "cpu" or np.prod(meta[name]["n"]) * 400 < 40e9
            for lv in (("0", "auto") if uniform_ok else ("auto",)):
                tag = f"{name}_{dev}_{'uniform' if lv == '0' else 'auto'}"
                arena = " amrex.the_arena_init_size=0" if dev == "gpu" else ""     # as MPSim runs it
                bat.append(f"echo %time% {tag}")
                bat.append(f"{exe} {name}.txt mpamr.levels={lv}{arena} mpamr.result=results{bs}{tag}.json "
                           f"> results{bs}{tag}.log 2>&1")
    bat.append("echo done - please send back the results folder")
    (out / "run_bench.bat").write_bytes(("\r\n".join(bat) + "\r\n").encode("utf-8"))
    (out / "cases.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    (out / "README.txt").write_bytes("\r\n".join([
        "MPSim - AMReX adaptive finite-volume benchmark",
        "",
        "Needs: Windows 10/11 x64 and the NVIDIA driver (527.41 or later). No CUDA toolkit, Python or installation.",
        "Run:   double-click run_bench.bat (or run it in a command prompt). It takes roughly 10-40 minutes.",
        f"Then:  send back the folder results{bs} (JSON and log files, a few hundred kB).",
        "",
        "Cases: bimodal sphere packings, large spheres 40 vol% (20 um; 40 um in the 512^3 case) + 2 um spheres (1 % or",
        "       5 %), k = 0.2 / 30 / 30 W/m.K, 192^3, 384^3 and 512^3 voxels. Each is solved on one uniform level and",
        "       with the automatic level choice; 512^3 only with the automatic choice (its uniform grid needs ~54 GB).",
        f"Files: mpsim_amr_cuda.exe / mpsim_amr_cpu.exe and the runtime libraries they load (licences in licenses{bs},",
        "       THIRD_PARTY.md).", ""]).encode("utf-8"))


if __name__ == "__main__":
    main()
