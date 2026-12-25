"""One job, end to end: form -> structure -> solves -> analyses -> files.

    run(form, out_dir, log, event, should_stop) -> summary dict

Files written to out_dir:
    spec.normalized.json   the validated specification actually solved
    result.json            every number, check and reference model
    layer_card.json        the homogenised layer, ready for multilayer stacking
    structure.tif          full-resolution label volume (ImageJ / PuMA / any voxel code)
    view/                  viewer data (see visual.py)
    figures/*.png          publication figures (PyVista / matplotlib)
    report.html            self-contained report
    logs/                  NASA PuMA solver logs

Solver policy: every property is computed with open-source libraries - NASA
PuMA for conduction, elasticity, Stokes flow, diffusion, radiation and surface
measures, PoreSpy for image analysis, porosimetry and pore networks,
scikit-rf for the shielding network - unless PuMA is unavailable or the
built-in verification solvers are selected explicitly. The report states
which was used.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import pickle
import shutil
import time
import traceback

import numpy as np

from . import __version__
from . import acoustics as AC
from . import analytical as AN
from . import bridges as BR
from . import generate as GEN
from . import fieldops as FO
from . import films as FL
from . import geometry as G
from . import morphology as MO
from . import parallel as PAR
from . import poro as PO
from . import rve as R
from . import spec as S
from . import live as LV
from . import materials as M
from . import mechtest as MT
from . import visual as V
from .solvers import complex_cond as CC
from .solvers import fv as FVS
from .solvers import conduction as CD
from .solvers import tetelast as TE
from .solvers import tetfem as TF
from .solvers import tetmesh as TM
from .solvers import elastic as EL
from .solvers import fans as FA
from .solvers import viscosity as VI
from .solvers import via as VIA
from .solvers import via_stress as VST
from . import figworker as FWK
from .solvers import emi as EMI
from .solvers import fullwave as FW
from .solvers import puma_backend as PB

EPS0 = 8.8541878128e-12
SIGMA_SB = 5.670374419e-8

COND = {
    "thermal":    {"prop": "k",     "title": "Thermal conductivity",    "unit": "W/m·K", "kind": "thermal",    "group": "Thermal"},
    "electrical": {"prop": "sigma", "title": "Electrical conductivity", "unit": "S/m",   "kind": "electrical", "group": "Electrical"},
    "dielectric": {"prop": "eps_r", "title": "Relative permittivity",   "unit": "-",     "kind": "electrical", "group": "Dielectric"},
    "magnetic":   {"prop": "mu_r",  "title": "Relative permeability",   "unit": "-",     "kind": "electrical", "group": "Magnetic"},
}


# =========================================================================
# small helpers
# =========================================================================
def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items() if not str(k).startswith("_")}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return _clean(o.tolist())
    if isinstance(o, (np.floating, float)):
        f = float(o)
        return f if math.isfinite(f) else None
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def _dump(path, obj):
    # aside and renamed: a stopped run's process ends at once, mid-write too.
    # Windows refuses the rename while a reader (the server serving the
    # partial result) has the file open: a few tries, then in place
    data = json.dumps(_clean(obj), ensure_ascii=False, indent=1)
    tmp = path + ".part"
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(data)
    for _ in range(20):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            time.sleep(0.05)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(data)
    try:
        os.remove(tmp)
    except OSError:
        pass


def settle_worst(samples):
    """The widest relative 95 % confidence interval of a mean over the
    realisations so far, and what it belongs to: (value, name) or (None, None)
    with fewer than two realisations."""
    worst, which = None, None
    for key, rows in samples.items():
        a = np.asarray(rows, float)
        if a.ndim == 1:
            a = a[:, None]
        if a.shape[0] < 2:
            continue
        mean, _std, ci = _mean_ci(a)
        for k, (m, c) in enumerate(zip(np.atleast_1d(mean), np.atleast_1d(ci))):
            if not np.isfinite(m) or abs(m) < 1e-300 or not np.isfinite(c):
                continue
            rel = float(c / abs(m))
            if worst is None or rel > worst:
                worst, which = rel, f"{key}" + (f" component {k + 1}" if a.shape[1] > 1 else "")
    return worst, which


def _mean_ci(samples):
    a = np.asarray(samples, float)
    n = a.shape[0]
    mean = a.mean(axis=0)
    if n < 2:
        return mean, None, None
    std = a.std(axis=0, ddof=1)
    tval = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 7: 2.447, 8: 2.365, 9: 2.306, 10: 2.262}.get(n, 2.0)
    return mean, std, tval * std / math.sqrt(n)


def _label_stats(field, labels, table):
    """Mean, 99th percentile and maximum of a field in every region."""
    n, mean, mn, mx, p = FO.summary(field, labels, len(table), (99,))
    return [{"label": t["name"], "mean": float(mean[li]), "p99": float(p[li, 0]), "max": float(mx[li]), "min": float(mn[li])}
            for li, t in enumerate(table) if n[li]]


class Progress:
    def __init__(self, event, total_units):
        self.event = event
        self.total = max(float(total_units), 1e-9)
        self.done = 0.0
        self.base = 0.0
        self.units = 0.0

    def stage(self, name, detail="", units=1.0):
        self.base = self.done
        self.units = float(units)
        self.event("stage", name=name, detail=detail, progress=min(self.base / self.total, 0.999))

    def sub(self, frac):
        return min((self.base + self.units * max(0.0, min(frac or 0.0, 1.0))) / self.total, 0.999)

    def end(self):
        self.done = self.base + self.units


# =========================================================================
# structure
# =========================================================================
# inradius of the unit-circumradius polyhedra: a shell of thickness t moves
# every face out by t, i.e. the circumradius by t / inradius
_POLY_INR = {"tetrahedron": 1 / 3, "octahedron": 3 ** -0.5, "dodecahedron": 0.7947, "icosahedron": 0.7947,
             "irregular": 0.62}


def _outer_size(shape, size, t):
    """Size dict of the particle with its shell (thickness t) included."""
    size = dict(size)
    if not t:
        return size
    d0 = size["d"]
    if shape == "spheroid":
        a, c, b = 0.5 * d0, 0.5 * d0 * size["aspect"], 0.5 * d0 * float(size.get("aspect_y", 1.0) or 1.0)
        size["aspect"] = (c + t) / (a + t)
        size["aspect_y"] = (b + t) / (a + t)
    if shape in ("cylinder", "spherocylinder"):
        size["length"] = size["length"] + 2 * t
    if shape in ("cuboid", "superellipsoid"):
        size["ly"] = size["ly"] + 2 * t
        size["lz"] = size["lz"] + 2 * t
    if shape == "polyhedron":
        size["d"] = d0 + 2 * t / _POLY_INR.get(size.get("poly", "icosahedron"), 0.62)
        return size
    size["d"] = d0 + 2 * t
    return size


def _generator_phases(spec):
    """Outer particle sizes (shell included) for the generator."""
    out = []
    for ph in spec["phases"]:
        t = ph["shell"]["thickness_um"] if ph["shell"] and ph["shape"] not in G.NON_PARTICLE else 0.0
        size = _outer_size(ph["shape"], ph["size_um"], t) if ph["shape"] not in G.NON_PARTICLE else dict(ph["size_um"])
        out.append({"name": ph["name"], "shape": ph["shape"], "size_um": size, "dist": ph["dist"],
                    "vf": ph["vf"], "orientation": ph["orientation"], "overlap": ph["overlap"],
                    "gap_frac": ph["gap_frac"]})
        # 5.6.6: the dimensions' own distributions and a volume-equivalent size, only where given (the
        # structures and their keys stay as they were without them)
        if ph.get("dists"):
            out[-1]["dists"] = ph["dists"]
        if ph.get("size_basis") == "volume":
            out[-1]["size_basis"] = "volume"
        if ph.get("section"):
            out[-1]["section"] = dict(ph["section"])
    return out


# ----------------------------------------------------------- kept structures
# Raised whenever the generator would build a different structure from the
# same inputs, so that a structure kept by an older version is not reused.
# 2: packing budgets in steps instead of seconds (large boxes reached the
#    target size; before, they could stop short of it on the clock)
# 3: no particle overlaps or is trimmed (v5.0.1): the clump repair pushes and
#    turns, shrinks what it cannot free; sphere packings are separated exactly
# 4: flat and slender particles (platelets, rods) pack as a lattice of spheres
#    of half their thickness through their whole body (v5.2): the 40-sphere
#    template covered a thin platelet in patches, and the exact-shape repair
#    then shrank nearly every particle (alumina + BN at 55 vol% reached 31.5)
# 5: thick ribbons pack as two layers of spheres; the exact-shape repair grows
#    the particles it shrank back where they fit (v5.2.1)
# 6: the generator audit of 5.9.0: the clump relaxation pushes particles apart from their centres too (irregular
#    grains at 60 vol% had locked and fallen back to 40 %), a phase of unequal volumes is drawn to its volume (a
#    fibre's fixed diameter came out 1.6 % small), overlapping and thin phases are topped up, a build with less
#    overlap that misses the loading is not taken, and the creep and repair hand over to the overlap steps sooner:
#    no structure of 5.8.0 or before is reused
STRUCTURE_VERSION = 6


def overlap_steps(opts):
    """The generator's progressive overlap setting, None when it is off.

    Auto (5.12.0): no voxel steps of overlap; a packing that stops within GROW_PCT (2 %) of its size is drawn at
    the full size where it is, and one that stops further off is not forced (generate.grow_in_place). A share or
    a value entered keeps the voxel steps of earlier versions."""
    o = opts.get("overlap_steps") or {}
    if not o.get("on", True):
        return None
    if o.get("share", "auto") == "auto":
        return {"grow_pct": float(o.get("grow_pct", GEN.GROW_PCT)), "max_vox": 0, "tries": int(o.get("tries", 2)),
                "auto": "Auto: grown in place up to {:g} % of the size".format(float(o.get("grow_pct", GEN.GROW_PCT)))}
    r = {"tries": int(o.get("tries", 2)), "max_vox": int(o.get("max_vox", 3))}
    if o.get("share", "auto") != "none" and o.get("max_pct") is not None:
        r["max_pct"] = float(o["max_pct"])      # the largest share in two particles, %
        if o.get("share", "auto") == "auto":
            r["auto"] = o.get("auto_text") or "Auto"
    return r


def resolve_overlap_share(spec, plan, log=None):
    """The overlap Auto as it applies to this run (5.12.0, overlap_share.auto_rule): no voxel steps of overlap; a
    packing within GROW_PCT of its size grown in place - written into the options for the log and the plan."""
    o = spec["options"].get("overlap_steps") or {}
    if not o.get("on", True) or o.get("share", "auto") != "auto":
        return None
    from . import overlap_share as OS
    a = OS.auto_rule(spec, plan)
    o.pop("max_pct", None)
    o["auto_text"] = a["text"]
    o["grow_pct"] = a["grow_pct"]
    if log is not None:
        log(f"   overlap (Auto): {a['text']}")
    return a


def kept_share_ok(ginfo, labels, h, gen_phases, film, opts):
    """Whether a kept structure may be used under the share in force: its
    voxels in two particles within it, and not built under a stricter one
    that held its overlap back (a fresh build could then go further)."""
    o = overlap_steps(opts)
    lim = None if o is None else o.get("max_pct")
    if lim is None and o is not None:
        lim = float("inf")
    oc = ginfo.get("overlap_check")
    if not oc or oc.get("error"):
        try:
            oc = ginfo["overlap_check"] = GEN.overlap_check(labels.shape, h, ginfo, gen_phases, film=film)
        except Exception:                                            # noqa: BLE001
            return True, None
    share = 100.0 * float(oc.get("of_particles") or 0.0)
    if ginfo.get("overlap_over_share") and o is not None:
        # kept above the share because less overlap missed the loading (5.9.0): a new build would end the same way
        return True, share
    if o is None:
        return share <= 0.0 or not ginfo.get("overlap_vox"), share
    kl = ginfo.get("overlap_limit") or {}
    held = bool(kl.get("without_overlap") or int(kl.get("n_builds") or 1) > 1)
    return share <= lim + 1e-9 and not (held and float(kl.get("max_pct") or 0.0) < lim), share


def contacts_key(opts):
    """The contact handling as it identifies a structure: the mode, and for
    "apart" a gap other than the 2 voxels it always had (older keys stay)."""
    c = opts.get("contacts", "keep")
    g = opts.get("particle_gap_vox")
    if c == "apart" and g not in (None, "") and abs(float(g) - 2.0) > 1e-9:
        c = f"apart:{float(g):g}"
    # progressive overlap other than its default (on, 2 packings per step,
    # up to 3 voxels): the keys of the default stay those of 5.6.0. The
    # largest share in two particles is not in the key - a kept structure is
    # checked against the share in force when it is loaded (kept_share_ok)
    o = overlap_steps(opts)
    if o is None:
        c += "|ov:off"
    elif o.get("grow_pct"):
        # the overlap Auto of 5.12.0: grown in place (structures of the earlier Auto are not reused)
        c += f"|ov:grow{float(o['grow_pct']):g}"
    elif (o["tries"], o["max_vox"]) != (2, 3):
        c += f"|ov:{o['tries']}x{o['max_vox']}"
    return c


def structure_key(gen_phases, plan, contacts, seed, want_cf, sheared=None, dispersion=None, pressed=None, sintered=None):
    """What identifies one generated realisation: the generator's own inputs
    (phase names aside), the grid, the contact handling and the seed - and,
    for the arrangement after shear flow, what it depends on (shear_key), and
    an uneven dispersion (rve.dispersion)."""
    geo = [{k: v for k, v in ph.items() if k != "name"} for ph in gen_phases]
    key = {"v": STRUCTURE_VERSION, "phases": geo, "N": int(plan["N"]),
           "h": float(f"{plan['h_um']:.12g}"), "nz": int(plan["Nz"]) if plan.get("film") else None,
           "contacts": contacts, "seed": int(seed), "cf": bool(want_cf)}
    if plan.get("skin"):
        key["skin"] = int(plan["skin"])          # only a film with a skin: other keys stay as they were
    if any((ph.get("dist") or {}).get("type") in ("lognormal", "normal", "table") for ph in gen_phases):
        # v5.3: particles of a size distribution are drawn until the target
        # volume (no common rescaling); monodisperse structures are unchanged
        key["psd"] = 2
    if any(ph.get("shape") not in ("sphere",) + G.NON_PARTICLE for ph in gen_phases):
        # 5.6.6: the random placement places every particle it draws (the smallest of every round were
        # dropped, narrowing a size distribution); spheres, packed otherwise, keep their keys
        key["rsa"] = 2
    parts = [ph for ph in gen_phases if ph.get("shape") not in G.NON_PARTICLE and float(ph.get("vf") or 0) > 0]
    if GEN.STAGED_RATIO and parts and all(ph.get("shape") == "sphere" and not ph.get("overlap") for ph in parts) and (
            key.get("psd") or len({round(float((ph.get("size_um") or {}).get("d") or 0), 9) for ph in parts}) > 1):
        # 5.6.5: spheres of different sizes packed largest first (generate.pack_by_size); one size keeps its key
        key["pack"] = "size"
    elif GEN.STAGED_RATIO and GEN.CLUMP_STAGED and parts and any(ph.get("shape") != "sphere" for ph in parts) and (
            key.get("psd") or len(parts) > 1):
        # other shapes too, when their placement jams and the clump relaxation packs them by size
        # (generate.pack_clumps_by_size, off by default); one phase of one size keeps its key
        key["pack"] = "size"
    if sheared:
        key["sheared"] = sheared                 # only a sheared one: random packings keep their keys
    if pressed:
        key["pressed"] = pressed
    if sintered:
        key["sintered"] = sintered
    if dispersion and dispersion.get("mode", "uniform") != "uniform":
        key["dispersion"] = {k: v for k, v in dispersion.items() if k != "peak_vf"}
    blob = json.dumps(key, sort_keys=True, default=float)
    return hashlib.sha1(blob.encode("utf-8")).hexdigest()[:16]


def shear_phases(spec):
    """The particle phases of a structure arranged by shear flow: spheres of
    a solid (no shells, no pores, no permitted overlap), at least one."""
    return [i for i, ph in enumerate(spec["phases"]) if ph["shape"] not in G.NON_PARTICLE and ph["vf"] > 0]


def shear_key(spec):
    """What the arrangement after shear flow depends on (None for a random
    packing): the strain, and what sets the forces between the particles
    against the viscous ones - the resin at the reference rate, roughness,
    closest approach, friction, bound layer, adhesion and Hamaker constants."""
    rv = spec["rve"]
    if rv.get("arrangement") != "sheared":
        return None
    vo = spec["options"]["viscosity"]
    do = vo["dem"]
    solid = shear_phases(spec)
    hks, _ = dem_hamaker(spec, solid, do)
    mu = float(VI.matrix_flow(vo["model"], [vo["gd_ref"]])[0])
    return {"strain": int(rv["shear_strain"]), "stress": float(f"{mu * vo['gd_ref']:.10g}"),
            "dem": {k: do[k] for k in ("roughness_nm", "hmin_nm", "mu_f", "bound_nm", "adhesion_mJ_m2")},
            "A": [float(f"{a:.10g}") for a in hks]}


def press_key(spec):
    """What the arrangement after compression depends on (None for any
    other): the compression, its rate and lateral condition, and the resins'
    viscosities."""
    rv = spec["rve"]
    if rv.get("arrangement") != "pressed":
        return None
    vo = spec["options"]["viscosity"]
    cure = None
    if rv.get("press_cure"):
        cure = {k: rv.get(k) for k in ("press_mold_C", "press_control", "press_stress_Pa", "press_part_mm", "press_time_s")}
        cure["kin"] = [{k: t["props"].get(k) for k in CURE_KEYS} for t in spec["labels"] if t["kind"] == "matrix"]
    return {"v": 3, "compression": float(rv["press_compression"]), "rate": float(rv["press_rate"]),
            "lateral": rv.get("press_lateral", "xy"), "steps": rv.get("press_steps"), "cure": cure,
            "model": vo["model"], "mu_regions": [m.get("mu_pas") for m in spec.get("matrix_regions") or []]}


CURE_KEYS = ("cure_E1", "cure_logA1", "cure_E2", "cure_logA2", "cure_m", "cure_n", "cure_dH", "gel_alpha", "cm_A",
             "cm_B", "visc_Ea")
CURE_NEEDED = ("cure_E1", "cure_logA1", "cure_E2", "cure_logA2", "cure_m", "cure_n", "gel_alpha", "cm_A", "cm_B")


# every step of the compression in 3D (the 3D view's step player): the
# first realisation's, written beside the run while it compresses, marked
# with the key of its structure, copied into the run's view
PRESS_STEPS = "press_steps"


def press_steps_ok(d, skey):
    """The folder of the compression's steps in `d` if it belongs to the structure `skey`."""
    p = os.path.join(d, PRESS_STEPS)
    try:
        with open(os.path.join(p, "key.txt"), encoding="utf-8") as fh:
            return p if fh.read().strip() == skey else None
    except OSError:
        return None


def press_cure(spec, base, mu, log):
    """The Cure of a compression with cure (solvers/compress.Cure), or
    (None, reason): every resin whose material carries the cure constants,
    its viscosity at the start the one of the compression; the heat of
    reaction per volume of the RVE from the resin's share of the box; the
    exchange time with the mould from the part thickness and a Maxwell
    estimate of the compound's conductivity."""
    from .solvers import compress as CP
    rv = spec["rve"]
    table = spec["labels"]
    n = base.size
    kin, eta0, heat, skipped = {}, {}, {}, []
    for li, t in enumerate(table):
        if mu[li] is None or not (base == li).any():
            continue
        pr = t["props"]
        if any(pr.get(k) in (None, "") for k in CURE_NEEDED):
            skipped.append(t["name"])
            continue
        kin[li] = {"E1": float(pr["cure_E1"]) * 1e3, "A1": 10.0 ** float(pr["cure_logA1"]),
                   "E2": float(pr["cure_E2"]) * 1e3, "A2": 10.0 ** float(pr["cure_logA2"]),
                   "m": float(pr["cure_m"]), "n": float(pr["cure_n"]), "ag": float(pr["gel_alpha"]),
                   "A": float(pr["cm_A"]), "B": float(pr["cm_B"]), "Ea": float(pr.get("visc_Ea") or 0.0) * 1e3}
        eta0[li] = float(mu[li])
        phi = float(np.count_nonzero(base == li)) / n
        heat[li] = phi * float(pr.get("rho") or 1.2) * 1e3 * float(pr.get("cure_dH") or 0.0) * 1e3
    if skipped:
        log(f"  (no cure constants for {', '.join(skipped)}: its viscosity stays as it is)")
    if not kin:
        return None, "no resin has cure constants (Material tab)"
    # rho c of the RVE and its conductivity (Maxwell, the fillers as spheres)
    rhocp, kf, phif = 0.0, 0.0, 0.0
    for li, t in enumerate(table):
        f = float(np.count_nonzero(base == li)) / n
        pr = t["props"]
        rhocp += f * float(pr.get("rho") or 1.0) * 1e3 * float(pr.get("cp") or 1000.0)
    for ph in spec["phases"]:
        if ph["void"] or ph["shape"] in G.NON_PARTICLE:
            continue
        phif += float(ph["vf"])
        kf += float(ph["vf"]) * float(ph["props"].get("k") or 1.0)
    km = float(spec["matrix"]["props"].get("k") or 0.2)
    kfil = kf / phif if phif > 0 else km
    kc = km * (kfil + 2 * km + 2 * phif * (kfil - km)) / (kfil + 2 * km - phif * (kfil - km)) if phif > 0 else km
    L = float(rv.get("press_part_mm") or 0.0) * 1e-3
    tau = rhocp * L * L / (math.pi ** 2 * kc) if L > 0 else 0.0
    return CP.Cure(kin, eta0, rv["press_mold_C"], heat, rhocp, tau), {"tau_s": tau, "rhocp": rhocp, "k_compound": kc}


def press_viscosities(spec, rate):
    """Viscosity per label of the table for the compression (None where the
    label is no resin): the main resin by its flow model, a matrix region by
    its viscosity before cure (else the main resin's), both at the equivalent
    shear rate of the compression, sqrt(3) times its strain rate."""
    vo = spec["options"]["viscosity"]
    gd = math.sqrt(3.0) * float(rate)
    mu_main = float(VI.matrix_flow(vo["model"], [gd])[0])
    mregs = spec.get("matrix_regions") or []
    out = []
    for t in spec["labels"]:
        if t["kind"] != "matrix":
            out.append(None)
        elif t.get("region") is None:
            out.append(mu_main)
        else:
            m_ = mregs[t["region"]].get("mu_pas") if t["region"] < len(mregs) else None
            out.append(float(m_) if m_ else mu_main)
    return out, gd


def press_structure(spec, plan, gen_labels, ginfo, log, event, prog, should_stop, steps_dir=None):
    """The RVE compressed along z while its resin flows (solvers/compress.py):
    a periodic three-dimensional creeping-flow solve per step on the structure
    as it deforms - the resins with their viscosities, the spheres rigid, the
    pores compressible - and the sides free to expand or held. Returns
    (labels, info) of the compressed periodic box (nx x ny x nz voxels of the
    same size), the resin of every voxel (info['region_map']) and the
    compression's record (info['pressed'])."""
    from .solvers import compress as CP
    rv = spec["rve"]
    table = spec["labels"]
    N, h = int(plan["N"]), float(plan["h_um"])
    phases = spec["phases"]
    gph = ginfo_phases_spec(spec)
    # the resin of every voxel at the start: the main matrix, the matrix
    # regions in their slabs (also under the particles); the pores as they
    # were generated (they flow with the resin and close)
    base = np.zeros((N, N, N), np.uint8)
    for li, t in enumerate(table):
        if t["kind"] == "matrix" and t.get("section"):
            sec = t["section"]
            ax = "xyz".index(sec["axis"])
            k0, k1 = int(round(sec["from"] * N)), int(round(sec["to"] * N))
            sl = [slice(None)] * 3
            sl[ax] = slice(k0, k1)
            base[tuple(sl)] = li
    pore = np.zeros(len(table), bool)
    for i, ph in enumerate(phases):
        if ph["void"]:
            pore[i + 1] = True
            base[gen_labels == i + 1] = i + 1
    parts = ginfo["particles"]
    solid = np.array([not phases[int(p)]["void"] for p in parts["phase"]], bool)
    sub = {k: np.asarray(v)[solid] for k, v in parts.items() if k in ("codes", "P", "R", "phase", "axes", "centers")}
    rad = np.asarray(sub["P"], float)[:, 0] if len(sub["codes"]) else np.zeros(0)
    planes, nfaces = ginfo["planes"]
    overlap_of, net_of, _ = GEN._phase_arrays(gph, "keep")
    n_sp = len(rad)
    ext = (2.0 * float(rad.max()) if n_sp else h)
    buf = np.empty(int(math.ceil(ext / h) + 6) ** 3, np.int64)
    sph_label = (np.asarray(sub["phase"], np.int64) + 1) if n_sp else np.zeros(0, np.int64)
    slab_of = np.zeros(n_sp + 2, np.int64)
    slab_of[1:n_sp + 1] = sph_label

    def raster(shape, centres):
        owner = np.zeros(shape, np.int32)
        if n_sp:
            phase_of = np.full(n_sp + 2, -1, np.int32)
            GEN.raster_all(owner, phase_of, overlap_of, net_of, float(h), sub["codes"].astype(np.int64),
                           np.ascontiguousarray(centres), np.ascontiguousarray(sub["R"]),
                           np.ascontiguousarray(sub["P"]), planes, nfaces, np.zeros(n_sp),
                           sub["phase"].astype(np.int64), 1, buf, False)
        return owner, slab_of
    rate = float(rv["press_rate"])
    comp = float(rv["press_compression"]) / 100.0
    lateral = rv.get("press_lateral", "xy")
    mu, gd = press_viscosities(spec, rate)
    name = "Structure generation · compression"
    side = {"xy": "x and y free", "x": "x free, y held", "none": "x and y held"}[lateral]
    detail = f"{n_sp} spheres, compressed {100 * comp:.0f} % along z ({side}), 3D periodic flow"
    event("stage", name=name, detail=detail, progress=prog.sub(0.2))
    resins = [(table[li]["name"], m) for li, m in enumerate(mu) if m is not None and (base == li).any()]
    log(f"  compression: the RVE ({N * h:.4g} µm) shortened by {100 * comp:.0f} % along z at {rate:g} 1/s, {side}; "
        f"{n_sp} rigid spheres; resins " + ", ".join(f"{n} {m:.4g} Pa·s" for n, m in resins)
        + f" (at the equivalent shear rate {gd:.3g} 1/s)"
        + (f"; pores {100 * float(np.mean(pore[base])):.1f} vol%" if pore.any() else ""))

    def cb(step, n, c, szz):
        # the steps are refined where the stress rises (a curing resin near its gel point), so a run can take more
        # than the n planned: the count then goes on without "of n", and the progress follows the compression
        cnt = f"step {step} of {n}" if step <= n else f"step {step} (steps refined as the stress rises)"
        event("stage", name=name, detail=f"{detail} · {cnt}, compression {100 * c:.1f} %",
              progress=prog.sub(0.2 + 0.8 * min(c / max(comp, 1e-9), 0.999)))
    cure, cure_info = (press_cure(spec, base, mu, log) if rv.get("press_cure") else (None, None))
    if rv.get("press_cure") and cure is None:
        log(f"  (the compression runs without cure: {cure_info})")
        cure_info = None
    if cure is not None:
        log(f"  cure at a mould temperature of {rv['press_mold_C']:g} °C: "
            + ", ".join(f"{table[li]['name']} (gel at {cure.kin[li]['ag']:g})" for li in cure.labels)
            + f"; heat exchange with the mould in {cure_info['tau_s']:.3g} s ({rv['press_part_mm']:g} mm part); "
            + ("closing at the strain rate" if rv["press_control"] == "rate" else
               f"closing at no more than {rv['press_stress_Pa']:g} Pa axial stress (at most {rate:g} 1/s)"))
    cpr = CP.Compress(base, h, mu, pore, np.ascontiguousarray(sub["centers"], float) if n_sp else np.zeros((0, 3)),
                      rad, sph_label, raster, lateral=lateral, compression=comp, rate=rate,
                      steps=rv.get("press_steps"), log=log, should_stop=should_stop, progress=cb, cure=cure,
                      stress_limit=(rv["press_stress_Pa"] if (cure is not None and rv["press_control"] == "stress")
                                    else None),
                      t_max=rv["press_time_s"] if cure is not None else None,
                      frame_dir=steps_dir)
    if steps_dir:
        shutil.rmtree(steps_dir, ignore_errors=True)
    out = cpr.run()
    shape = tuple(out["shape"])
    owner, fld = out["owner"], out["field"]
    # the generator's labels of the compressed box: the spheres, the pores
    lab = np.zeros(shape, np.uint8)
    for i, ph in enumerate(phases):
        if ph["void"]:
            lab[fld == i + 1] = i + 1
    inside = owner > 0
    lab[inside] = slab_of[owner[inside]].astype(np.uint8)
    region_map = np.where(np.isin(fld, [li for li, m in enumerate(mu) if m is not None]), fld, 0).astype(np.uint8)
    newp = {k: v.copy() for k, v in sub.items()}
    newp["centers"] = np.ascontiguousarray(out["centres_grid"]) if n_sp else np.zeros((0, 3))
    want_cf = ginfo.get("contact_mask") is not None
    cf = np.zeros(shape, np.uint8)
    phase_of = np.full(n_sp + 2, -1, np.int32)
    phase_of[1:n_sp + 1] = sub["phase"].astype(np.int32) if n_sp else phase_of[1:1]
    n_contact = int(GEN.contact_faces(owner, phase_of, net_of, cf, True)) if n_sp else 0
    n_touch = GEN.touching_pairs(owner, phase_of, net_of, True) if n_sp else 0
    nvox = int(np.prod(shape))
    counts = np.bincount(lab.ravel(), minlength=len(phases) + 1)
    pinfo = []
    for i, ph in enumerate(phases):
        m = lab == (i + 1)
        faces = sum(int(np.count_nonzero(m != np.roll(m, -1, axis=ax))) for ax in range(3))
        old = dict(ginfo["phases"][i])
        old.update({"vf_voxel": float(counts[i + 1] / nvox), "surface_voxel_um2": faces * h * h,
                    "n_particles": int(np.count_nonzero(newp["phase"] == i)) if n_sp else 0})
        if ph["void"]:
            old["surface_true_um2"] = None
        pinfo.append(old)
    shares = {}
    for li, rr in out["regions"].items():
        shares[table[li]["name"]] = {"volume0_um3": rr["volume0_um3"], "volume_um3": rr["volume_um3"][-1],
                                     "share0": rr["volume0_um3"] / float(N * h) ** 3,
                                     "share": rr["volume_um3"][-1] / float(np.prod(out["L_um"])),
                                     "strain": rr["strain"], "strain_all": rr["strain_all"],
                                     "share_all": rr["volume_all_um3"][-1] / float(np.prod(out["L_um"])),
                                     "vm_Pa": rr["vm_Pa"]}
    s = out["series"]
    eta_c = -s["sigma_zz_Pa"][-1] / rate
    # the same spheres with films of their real width and frictional contacts (particle dynamics)
    contact = None
    if rv.get("press_contact", True):
        why = None
        if n_sp < 2 or np.any(np.asarray(sub["codes"]) != 0):
            why = "the fillers are not all spheres"
        elif pore.any():
            why = "the structure has pores"
        elif len(resins) != 1:
            why = "there is more than one resin"
        elif cure is not None:
            why = "the resin cures during the compression"
        elif lateral not in ("xy", "x"):
            why = "both sides are held"
        if why:
            log(f"  (contacts and friction are not computed: {why}; the stress above is the resin's flow on the voxels alone)")
        else:
            from .solvers import presscontact as PCT
            do = spec["options"]["viscosity"]["dem"]
            solid_i = sorted({int(p) for p in sub["phase"]})
            hks, _ = dem_hamaker(spec, solid_i, do)
            hk_of = dict(zip(solid_i, hks))
            event("stage", name=name, detail=f"{detail} · contacts and friction (particle dynamics)", progress=prog.sub(0.999))
            try:
                cr = PCT.compress(np.asarray(sub["centers"], float), rad, [N * h] * 3, float(resins[0][1]), rate, comp,
                                  lateral=lateral, roughness_m=do["roughness_nm"] * 1e-9, hmin_m=do["hmin_nm"] * 1e-9,
                                  hamaker_J=np.array([hk_of[int(p)] for p in sub["phase"]]), mu_f=do["mu_f"],
                                  adhesion_J_m2=do["adhesion_mJ_m2"] * 1e-3, should_stop=should_stop, log=log)
                contact = {k: cr[k] for k in ("compression", "sigma_zz_Pa", "hydro_Pa", "contact_Pa", "contacts_per_particle",
                                              "eta_compression_Pa_s", "eta_start_Pa_s", "eta_end_Pa_s", "steps", "seconds",
                                              "mu_f", "roughness_nm", "phi", "n", "trouton", "mu_resin_Pa_s")}
                contact["max_overlap"] = float(max(cr["max_overlap"]))
            except InterruptedError:
                raise
            except Exception as e:                                   # noqa: BLE001
                log(f"  (the contact dynamics of the compression failed: {e})")
    info = {"particles": newp, "planes": ginfo["planes"], "poly_meta": ginfo.get("poly_meta"), "film": False,
            "shape": list(shape), "N": shape[0], "h_um": h, "L_um": shape[0] * h, "region_map": region_map,
            "phases": pinfo, "contact_faces": n_contact, "touching_pairs": n_touch,
            "contact_mask": cf if want_cf else None, "contacts_mode": "keep", "contacts_removed": 0,
            "voxel_conflicts": 0, "route": ginfo["route"] + f", then compressed {100 * comp:.0f} % along z ({side}; "
                                                            f"3D periodic resin flow, {out['steps']} steps)",
            "seconds": float(ginfo.get("seconds", 0.0)) + out["seconds"]}
    info["pressed"] = {
        "compression": comp, "rate_1_s": rate, "lateral": lateral, "steps": out["steps"], "seconds": out["seconds"],
        "box0_um": [N * h] * 3, "box_um": [n * h for n in shape], "shape": list(shape), "gd_eq": gd,
        "series": s, "regions": shares, "pore_fraction": out["pore_fraction"],
        "n_spheres": n_sp, "crossed_resin": out["crossed"], "max_overlap": out["max_overlap"],
        "eta_compression_Pa_s": eta_c, "resins": {n: m for n, m in resins},
        "cure": ({"mold_C": rv["press_mold_C"], "control": rv["press_control"], "stress_Pa": rv["press_stress_Pa"],
                  "part_mm": rv["press_part_mm"], "tau_s": cure_info["tau_s"], "stop": out.get("stop"),
                  "resins": {table[li]["name"]: {"alpha": s["alpha"][int(li)], "eta_Pa_s": s["eta_Pa_s"][int(li)],
                                                 "gel": cure.kin[li]["ag"], "gelled": cure.gelled(li)}
                             for li in cure.labels},
                  "time_s": s["time_s"], "T_C": s["T_C"], "rate_1_s": s["rate_1_s"]} if cure is not None else None),
        "frames": out["frames"], "von_mises": out["von_mises"], "pressure": out["pressure"], "contact": contact}
    log("  compression done: box " + " × ".join(f"{v:.4g}" for v in info["pressed"]["box_um"]) + " µm "
        f"({' × '.join(str(n) for n in shape)} voxels); axial stress {-s['sigma_zz_Pa'][-1]:.4g} Pa at the end "
        f"(compression viscosity {eta_c:.4g} Pa·s); "
        + "; ".join(f"{k}: {100 * v['share0']:.1f} -> {100 * v['share']:.1f} % of the box, strain with its particles "
                    f"z {v['strain_all'][2]:+.3f}, x {v['strain_all'][0]:+.3f}, y {v['strain_all'][1]:+.3f} (the resin "
                    f"alone z {v['strain'][2]:+.3f}), von Mises in the resin {v['vm_Pa'][-1]:.3g} Pa"
                    for k, v in shares.items())
        + (f"; pores {100 * out['pore_fraction'][0]:.1f} -> {100 * out['pore_fraction'][1]:.1f} vol%" if pore.any() else "")
        + f"; {out['crossed']} of {n_sp} spheres now surrounded by another resin ({out['seconds']:.0f} s)")
    return lab, info


SINT_KEYS = ("sint_green", "sint_profile", "sint_constraint", "sint_rate", "sint_stop", "sint_contacts", "sint_pressure_MPa")


def sinter_key(spec):
    """What the arrangement after sintering depends on (None for any other): the process and the constants of the
    materials that sinter."""
    rv = spec["rve"]
    if rv.get("arrangement") != "sintered":
        return None
    from .solvers import sinter as SI
    return {"v": 2, **{k: rv.get(k) for k in SINT_KEYS},
            "mat": [{k: ph["props"].get(k) for k in SI.KEYS} for ph in spec["phases"] if ph["vf"] > 0]}


def sinter_structure(spec, plan, gen_labels, ginfo, seed, log, event, prog, should_stop, steps_dir=None):
    """The packing as a paste of apart spheres whose liquid leaves, whose particles meet and grow necks over the
    temperature profile (solvers/sinter.py). Returns (labels, info) of the periodic box it ends in: the spheres where
    they went, the neck of every contact (info["necks"], read by the meshes and the rasters) and the record of the
    process (info["sintered"])."""
    from .solvers import sinter as SI
    t0 = time.time()
    rv, table, phases = spec["rve"], spec["labels"], spec["phases"]
    N, h = int(plan["N"]), float(plan["h_um"])
    gph = ginfo_phases_spec(spec)
    parts = {k: np.asarray(v).copy() for k, v in ginfo["particles"].items() if k in ("codes", "P", "R", "phase", "axes", "centers")}
    X, R = np.asarray(parts["centers"], float), np.asarray(parts["P"], float)[:, 0].copy()
    L = np.full(3, N * h)
    use = sorted({int(q) for q in parts["phase"]})
    props = [phases[q]["props"] for q in use]
    mat = np.array([use.index(int(q)) for q in parts["phase"]], np.int64)
    constraint = rv["sint_constraint"]
    prof = SI.Profile([(60.0 * a, b) for a, b in rv["sint_profile"]])
    array = len(R) <= 2 or bool(rv.get("periodic_array"))
    name = "Structure generation · sintering"
    log(f"  sintering: {len(R)} spheres; " + " -> ".join(f"{b:g} °C at {a:g} min" for a, b in rv["sint_profile"])
        + f"; {dict(free='free to shrink', film='shrinks along z only (a film on a substrate)', fixed='held at its size')[constraint]}")
    frames, series = [], {k: [] for k in ("time_s", "T_C", "density", "neck", "neck_p10", "neck_p90", "contacts",
                                          "shrink_x", "shrink_y", "shrink_z", "sigma_rel_x", "sigma_rel_y", "sigma_rel_z", "grain")}
    V = 4 / 3 * np.pi * float((R ** 3).sum())
    phi0 = V / float(np.prod(L))
    paste_box = [N * h] * 3

    # the player's grid: finer than the solver's while the box stays small to draw
    fine = max(1, min(4, int(200 // max(N, 1))))
    hd = h / fine

    def draw(X, R, L, nk=None):
        """The voxels of a state for the step player: labels and neck codes."""
        shp = [max(4, int(round(v / hd))) for v in L]
        s = np.array([n * hd for n in shp]) / L
        p = dict(parts, centers=np.mod(X, L) * s, P=np.column_stack([R * float(np.cbrt(np.prod(s)))] + [parts["P"][:, k] for k in
                                                                                                       range(1, parts["P"].shape[1])]))
        inf = {"particles": p, "planes": ginfo["planes"], "film": False}
        own, ph_of = GEN.rasterize_owner(shp[0], hd, inf, gph, shape=shp)
        code = np.zeros(own.shape, np.uint8)
        if nk is not None:
            inf["necks"] = dict(nk, R=p["P"][:, 0], rec=np.zeros(len(R)))
            code = SI.paint_necks(own, hd, inf)
        lut = np.where(ph_of >= 0, ph_of + 1, 0).astype(np.uint8)
        lut[0] = 0
        return lut[own], code, [n * hd for n in shp]

    def keep_frame(stage, X, R, L, nk=None, **q):
        if steps_dir is None:
            return
        lab, code, Lv = draw(X, R, L, nk)
        f = SI.step_faces(lab, code, Lv)
        f["vol"] = SI.step_files(steps_dir, len(frames), lab, code)
        f.update(stage=stage, **q)
        frames.append(f)
    if steps_dir:
        shutil.rmtree(steps_dir, ignore_errors=True)
    # ---- the liquid leaves: the spheres meet
    green, z0 = phi0, None
    if not array:
        limit = 0.995
        try:
            from .solvers.viscosity import rcp_farr_groot
            limit = float(rcp_farr_groot(2 * R, R ** 3 / float((R ** 3).sum())))
        except Exception:                                            # noqa: BLE001
            pass
        want = rv["sint_green"] / 100.0 if rv["sint_green"] else max(phi0, 0.97 * limit)
        event("stage", name=name, detail=f"the liquid leaves: {100 * phi0:.1f} -> {100 * want:.1f} vol% of solids",
              progress=prog.sub(0.2))
        if want < phi0 - 1e-3:
            log(f"   !! the solids content after the liquid left ({100 * want:.1f} vol%) is below the recipe's "
                f"({100 * phi0:.1f} vol%): the recipe's is kept")
            want = phi0
        X, L, green, fr = SI.consolidate(X, R, L, want, seed=seed, should_stop=should_stop,
                                         progress=lambda p: event("stage", name=name, detail=f"the liquid leaves: {100 * p:.1f} vol% "
                                                                  f"of solids", progress=prog.sub(0.2 + 0.2 * (p - phi0) / max(want - phi0, 1e-6))))
        for k in np.unique(np.round(np.linspace(0, len(fr) - 1, 4 if len(fr) > 3 else len(fr))).astype(int)):
            keep_frame("drying", fr[k][1], R, fr[k][2], density=fr[k][0], neck=0.0, time_s=None, T_C=None)
        X, z0 = SI.cohere(X, R, L, rv["sint_contacts"])
        log(f"  the liquid left: {100 * phi0:.2f} -> {100 * green:.2f} vol% of solids"
            + (f" (jammed below the {100 * want:.1f} asked for)" if green < want - 2e-3 else "")
            + f", {z0:.2f} contacts per particle")
    else:
        X, L = SI.touch(X, R, L)
        # the cell repeated until every contact joins two different spheres: necks are drawn between pairs
        m = np.maximum(1, np.ceil(4.2 * R.max() / L)).astype(int)
        if m.max() > 1:
            sh = np.stack(np.meshgrid(*[np.arange(k) for k in m], indexing="ij"), -1).reshape(-1, 3) * L
            X = (X[None] + sh[:, None]).reshape(-1, 3)
            R, mat = np.tile(R, len(sh)), np.tile(mat, len(sh))
            parts = {k: np.tile(v, (len(sh),) + (1,) * (v.ndim - 1)) for k, v in parts.items()}
            L, V = L * m, V * len(sh)
            log(f"  the array's cell is repeated {' × '.join(str(k) for k in m)}: {len(R)} spheres")
        green = phi0 = V / float(np.prod(L))
        paste_box = [float(v) for v in L]
        keep_frame("sintering", X, R, L, density=phi0, neck=0.0, time_s=0.0, T_C=prof(0.0))
    # ---- the necks
    s = SI.Sinter(X, R, L, props, mat=mat, rate=rv["sint_rate"], constraint=constraint, pressure_Pa=1e6 * rv["sint_pressure_MPa"],
                  T_hot=max(b for _, b in rv["sint_profile"]))
    inert = [(phases[q]["name"], SI.sinters(p)) for q, p, a in zip(use, props, s.active) if not a]
    if inert:
        log("  " + ", ".join(n for n, _ in inert) + (" does" if len(inert) == 1 else " do") + " not sinter ("
            + ("too slow at this temperature" if all(k for _, k in inert) else "no constants" if not any(k for _, k in inert)
               else "no constants, or too slow at this temperature") + "): inert inclusions, which hold the particles around them back")
    L1 = s.L.copy()
    stop = rv["sint_stop"] / 100.0 if rv["sint_stop"] else 0.95
    last = {"neck": 0.0, "rho": s.density(), "log": time.time()}

    def record(s, force=False):
        xr = s.x / np.minimum(s.R[s.I], s.R[s.J]) if len(s.x) else np.zeros(1)
        m, rho = float(xr.mean()), s.density()
        n = len(series["time_s"])
        # points of the curves: where the neck, the density or the time moved on
        if not force and n and abs(m - series["neck"][-1]) < 0.004 and abs(rho - series["density"][-1]) < 0.002 and (
                s.t < 1.15 * series["time_s"][-1]):
            return
        g = SI.conductance(s)
        sh = 1 - s.L / L1
        for k, v in zip(series, (s.t, prof(s.t), rho, m, float(np.quantile(xr, .1)), float(np.quantile(xr, .9)), 2 * len(s.x) / s.N,
                                 sh[0], sh[1], sh[2], g[0], g[1], g[2], s.size)):
            series[k].append(float(v))
        if force or m - last["neck"] > 0.08 or rho - last["rho"] > 0.03:
            last.update(neck=m, rho=rho)
            ptr, idx, w, grow = SI.joined(s, s.R)
            keep_frame("sintering", s.X, s.R, s.L, dict(ptr=ptr, idx=idx, w=w, grow=grow), density=rho, neck=m, time_s=s.t, T_C=prof(s.t))
        if time.time() - last["log"] > 1.0:
            last["log"] = time.time()
            event("stage", name=name, detail=f"{prof(s.t):.0f} °C, {s.t / 60:.4g} of {prof.end / 60:g} min · neck {m:.3f} of the radius · "
                  f"density {100 * rho:.1f} %", progress=prog.sub(0.4 + 0.6 * min(0.99, max(s.t / prof.end, (rho - green) / max(stop - green, 1e-6)
                                                                                       if rv["sint_stop"] else 0.0))))
    record(s, True)
    s.run(prof, rho_max=stop, on_step=record, should_stop=should_stop)
    record(s, True)
    # ---- the box on the solvers' grid: every length scaled by less than half a voxel in the box's edge
    rho = s.density()
    shp = [max(4, int(round(v / h))) for v in s.L]
    if constraint == "free":
        shp = [shp[0]] * 3
    fit = np.array([n * h for n in shp]) / s.L
    f1 = float(np.cbrt(np.prod(fit)))
    # what the overlaps took went to the necks: the radii at which the union of the spheres holds the solid
    lo_, hi_ = 1.0, 1.0
    while hi_ < 1.3 and SI.union_fraction(s.X, s.R * hi_, s.L) < rho:
        lo_, hi_ = hi_, 1.05 * hi_
    for _ in range(9 if hi_ > 1.0 else 0):
        f2 = 0.5 * (lo_ + hi_)
        lo_, hi_ = (f2, hi_) if SI.union_fraction(s.X, s.R * f2, s.L) < rho else (lo_, f2)
    f2 = 0.5 * (lo_ + hi_)
    r = s.R * f1 * f2
    s.X, s.r, s.L, s.x = np.mod(s.X, s.L) * fit, s.r * fit, s.L * fit, s.x * f1
    ptr, idx, w, grow = SI.joined(s, r)
    newp = dict(parts, centers=np.ascontiguousarray(s.X), P=np.ascontiguousarray(np.column_stack([r] + [parts["P"][:, k] for k in range(1, parts["P"].shape[1])])))
    info = {"particles": newp, "planes": ginfo["planes"], "poly_meta": ginfo.get("poly_meta"), "film": False, "N": shp[0], "h_um": h,
            "L_um": shp[0] * h}
    Lg, gper = np.array([n * h for n in shp], float), np.array([True, True, True])
    rec = np.zeros(len(r))
    content = None
    if grow > 0:
        nk, content = TF.keep_content(info, (ptr, idx, w, np.zeros(len(r))), grow, Lg, gper, keep=True)
        rec = nk[3]
    info["necks"] = {"ptr": ptr, "idx": idx, "w": w, "grow": grow, "rec": rec, "R": r,
                     "x_med": float(np.median(s.x)) if len(s.x) else 0.0, "x": getattr(s, "x_of_pairs", None)}
    if shp[2] != shp[0]:
        info["shape"] = list(shp)
    own, ph_of = GEN.rasterize_owner(shp[0], h, info, gph, shape=shp)
    lut = np.where(ph_of >= 0, ph_of + 1, 0).astype(np.uint8)
    lut[0] = 0
    lab = lut[own]
    net_of = GEN._phase_arrays(gph, "keep")[1]
    cf = np.zeros(own.shape, np.uint8)
    n_contact = int(GEN.contact_faces(own, ph_of, net_of, cf, True))
    n_touch = GEN.touching_pairs(own, ph_of, net_of, True)
    counts = np.bincount(lab.ravel(), minlength=len(phases) + 1)
    pinfo = []
    for i in range(len(phases)):
        m = lab == (i + 1)
        faces = sum(int(np.count_nonzero(m != np.roll(m, -1, axis=ax))) for ax in range(3))
        old = dict(ginfo["phases"][i])
        old.update({"vf_voxel": float(counts[i + 1] / lab.size), "surface_voxel_um2": faces * h * h, "surface_true_um2": None,
                    "n_particles": int(np.count_nonzero(newp["phase"] == i))})
        pinfo.append(old)
    xr = s.x / np.minimum(s.R[s.I], s.R[s.J]) / f1 if len(s.x) else np.zeros(0)
    vox_r = s.x / h
    info.update({"phases": pinfo, "contact_faces": n_contact, "touching_pairs": n_touch, "contacts_mode": "keep", "contacts_removed": 0,
                 "contact_mask": cf if ginfo.get("contact_mask") is not None else None, "voxel_conflicts": 0,
                 "route": ginfo["route"] + f", the liquid removed to {100 * green:.1f} vol%, sintered to {100 * rho:.1f} %",
                 "seconds": float(ginfo.get("seconds", 0.0)) + time.time() - t0})
    solid = float((lab > 0).mean())
    info["sintered"] = {
        "phi0": phi0, "green": green, "density": rho, "profile": [list(q) for q in rv["sint_profile"]], "constraint": constraint,
        "rate": rv["sint_rate"], "stopped_at_density": bool(rv["sint_stop"] and rho >= stop - 1e-6), "time_s": s.t, "z0": z0,
        "neck_mean": float(xr.mean()) if len(xr) else 0.0, "neck_hist": np.histogram(xr, bins=np.linspace(0, 1, 26))[0].tolist() if len(xr) else [],
        "neck_um": float(s.x.mean()) / f1 if len(s.x) else 0.0, "contacts_per_particle": 2 * len(s.x) / s.N, "n": s.N,
        "shrink": [series["shrink_x"][-1], series["shrink_y"][-1], series["shrink_z"][-1]], "box0_um": paste_box, "box_um": [n * h for n in shp],
        "neck_voxels": float(np.median(vox_r)) if len(vox_r) else 0.0, "voxel_solid": solid, "content": content, "dihedral": s.psi, "grain": s.size, "inert": [n for n, _ in inert],
        "constants": {phases[q]["name"]: {k: phases[q]["props"].get(k) for k in SI.KEYS} for q in use},
        "steps": s.steps, "seconds": time.time() - t0, "series": series, "frames": frames, "array": array, "step_h_um": hd}
    log(f"  sintered: density {100 * green:.1f} -> {100 * rho:.1f} %, neck {info['sintered']['neck_mean']:.3f} of the particle radius "
        f"(mean over {len(s.x)} contacts, {info['sintered']['contacts_per_particle']:.2f} per particle), linear shrinkage "
        + " / ".join(f"{100 * v:.2f}" for v in info["sintered"]["shrink"]) + f" % (x / y / z); {s.steps} steps, {time.time() - t0:.0f} s; "
        f"box {' × '.join(str(n) for n in shp)} voxels"
        + (f"; the particles grew to {s.size:.2f} times their size (the box keeps the size it started with)" if s.size > 1.005 else ""))
    if len(vox_r) and info["sintered"]["neck_voxels"] < 5:
        log(f"   the necks' radius spans {info['sintered']['neck_voxels']:.1f} voxels (median): the voxels cannot resolve them - at 1.9 voxels "
            f"they conduct 2.4 times too well, at 5 and more as the FEM; the tetrahedral FEM cuts every neck at its own size")
    return lab, info


def ginfo_phases_spec(spec):
    """The generator's phase dicts of a spec (the press redraws its film with them)."""
    return [dict(ph) for ph in _generator_phases(spec)]


def shear_packing(spec, log, event, prog, should_stop):
    """The function generate() calls to shear a sphere packing in the resin
    (None for a random packing): the particle dynamics of the viscosity
    analysis (its options: lubrication, contacts with friction, van der
    Waals, adhesion; on the GPU when there is one) starts from the packed
    spheres in the RVE's own box and shears them to a whole-number strain,
    where the sheared images line up with the periodic ones again. The flow
    runs along x with its velocity gradient through z - across the gap a
    compound flows in - and the vorticity along y."""
    if spec["rve"].get("arrangement") != "sheared":
        return None
    from .solvers import suspension as SU
    vo = spec["options"]["viscosity"]
    do = vo["dem"]
    solid = shear_phases(spec)
    hks, _ = dem_hamaker(spec, solid, do)
    hk_of = dict(zip(solid, hks))
    gd = vo["gd_ref"]
    mu = float(VI.matrix_flow(vo["model"], [gd])[0])
    S = float(int(spec["rve"]["shear_strain"]))

    def fn(pos, rad, ph, L):
        name = "Structure generation · shear flow"
        dev = SU.device_text(do["backend"], log)
        detail = (f"{len(rad)} spheres of the packing sheared in the resin to a strain of {S:g} on {dev} "
                  f"(particle dynamics, each sphere with half the packing's gap around it)")
        last = {"t": 0.0, "s": -1.0}

        def cb(strain, eta, its):
            now = time.time()
            if now - last["t"] >= 1.0:
                last["t"] = now
                event("stage", name=name, detail=f"{detail} · strain {strain:.2f} of {S:g}, μr {eta:.3g}",
                      progress=prog.sub(0.2 + 0.8 * min(strain / S, 0.999)))
            if strain >= last["s"] + 1.0:
                last["s"] = math.floor(strain)
                log(f"    strain {strain:.2f}: μr {eta:.4g}")
        event("stage", name=name, detail=detail, progress=prog.sub(0.2))
        log(f"  shear flow: {len(rad)} spheres sheared in the resin to a strain of {S:g} (flow along x, its gradient "
            f"through z), resin {mu:.4g} Pa·s at {gd:g} 1/s, friction {do['mu_f']:g}, roughness {do['roughness_nm']:g} nm")
        # the solver shears in its xy plane: x the flow, y the gradient, z the vorticity
        Xd = np.column_stack([pos[:, 0], pos[:, 2], np.mod(-pos[:, 1], L)])
        out = SU.shear_viscosity(np.asarray(rad, float) * 1e-6, 0.5, mu, gd, roughness_m=do["roughness_nm"] * 1e-9,
                                 hmin_m=do["hmin_nm"] * 1e-9,
                                 hamaker_J=np.array([hk_of.get(int(i), 1e-20) for i in ph]), mu_f=do["mu_f"],
                                 strain=S, backend=do["backend"], log=log, progress=cb, should_stop=should_stop,
                                 bound_m=do["bound_nm"] * 1e-9, adhesion_J_m2=do["adhesion_mJ_m2"] * 1e-3, frames=0,
                                 start_m=Xd * 1e-6, box_m=float(L) * 1e-6)
        F = np.asarray(out["final_m"], float) * 1e6
        SU.release()                       # the device memory goes back before the solves
        new = np.column_stack([F[:, 0], np.mod(-F[:, 2], L), F[:, 1]])
        # how far the flow rearranged them: the motion across the flow (y, z) -
        # along x each sphere is carried by the shear at the heights it passed
        d = (new - pos)[:, 1:]
        d -= L * np.round(d / L)
        st = np.asarray(out["strain"])
        m = st >= SU.settle_of(S)
        cpp = float(np.mean(np.asarray(out["contacts_per_particle"])[m])) if m.any() else None
        info = {"strain": float(out["final_strain"]), "mu_r": float(out["eta_mean"]), "mu_r_se": float(out["eta_se"]),
                "gd": gd, "mu_resin": mu, "n": int(len(rad)), "moved_um": float(np.median(np.linalg.norm(d, axis=1))),
                "contacts_per_particle": cpp, "backend": out["backend"], "seconds": float(out["seconds"]),
                "axes": "flow x, velocity gradient z, vorticity y"}
        log(f"  shear flow done: strain {info['strain']:.4g}; across the flow the spheres moved {info['moved_um']:.3g} µm "
            f"from the random packing (median, {info['moved_um'] / np.median(rad):.2f} radii); "
            f"{cpp if cpp is not None else 0:.2f} contacts per sphere ({out['backend']}, {info['seconds']:.0f} s)")
        return new, info
    return fn


def film_skin(spec, plan):
    """Voxels of matrix kept at each face of a film: rve.skin_um, or one voxel
    when it is not given (0 lets particles touch the faces).

    The default voxel is left out where the film is too thin for the largest spheres with it (5.14.0): a monolayer
    of 10 um spheres in a 10.5 um film on a 0.5 um grid kept 9.5 um between the skins, and the run stopped with
    "particles of 10.01 um do not fit in a film of 9.5 um" - a skin entered stays as entered."""
    if not plan.get("film"):
        return 0
    s = spec["rve"].get("skin_um")
    if s is not None:
        return int(round(float(s) / plan["h_um"]))
    h = float(plan["h_um"])
    T = float(plan.get("T_um") or (plan.get("Nz") or 0) * h)
    try:
        dmax = max((float(_outer_size(p["shape"], p["size_um"], ((p.get("shell") or {}).get("thickness_um")) or 0.0)["d"])
                    * G.scale_bounds(p.get("dist"))[1]
                    for p in spec["phases"] if p["shape"] == "sphere" and float(p.get("vf") or 0.0) > 0.0),
                   default=0.0)
    except Exception:                                                # noqa: BLE001
        dmax = 0.0
    return 0 if dmax > T - 2.0 * h + 1e-9 * h else 1


def wants_contact_faces(spec):
    return (any((p.get("r_contact") or 0) > 0 or (p.get("rc_elec") or 0) > 0 for p in spec["phases"])
            or any(v > 0 for v in (spec.get("contact_rc") or {}).values()))


def wants_thermal_contacts(spec):
    return (any((p.get("r_contact") or 0) > 0 for p in spec["phases"])
            or any(v > 0 for v in (spec.get("contact_rc") or {}).values()))


def electrical_contacts(spec, h_um):
    """Contact resistance of the electrical solve on the faces where two particles touch, divided by the voxel
    size (ohm m, as 1/sigma), or None (5.7.0). rc_elec [ohm m^2] is a resistance per area of contact: the
    constriction of the current into the small true contact and the film between the particles (oxide,
    binder) that a voxel face cannot resolve. Two particles of different phases take the mean of the two
    values. On a voxel grid the faces two touching particles share depend on the grid, so a value fitted to a
    measured paste (Calibration) holds for the grid it was fitted on."""
    if not any((p.get("rc_elec") or 0) > 0 for p in spec["phases"]):
        return None
    table = spec["labels"]
    nlab = len(table)
    h_m = h_um * 1e-6
    rc = np.zeros((nlab, nlab))
    regions = {}
    for li, t in enumerate(table):
        if t["kind"] in ("core", "shell") and t["phase"] is not None:
            regions.setdefault(t["phase"], []).append(li)
    for i in regions:
        for j in regions:
            v = 0.5 * (float(spec["phases"][i].get("rc_elec") or 0.0) + float(spec["phases"][j].get("rc_elec") or 0.0))
            for a in regions[i]:
                for b in regions[j]:
                    rc[a, b] = v / h_m
    return rc


def _particle_values(geo, vals):
    """Per particle of the structure the value of its material label."""
    table = geo["table"]
    lab_of_phase = {t["phase"]: li for li, t in enumerate(table) if t["kind"] == "core" and t["phase"] is not None}
    gph = [int(q) for q in geo["ginfo"]["particles"]["phase"]]
    vals = np.asarray(vals, float)
    return np.array([vals[lab_of_phase.get(q, 0)]
                     if q < len(geo["gen_phases"]) else vals[0] for q in gph], float)


def _count(n, word):
    """'1 contact', '2,401 contacts'."""
    return f"{int(n):,} {word}" + ("" if int(n) == 1 else "s")


def contact_rule(spec):
    """options.particle_contacts: "auto" (Z = Z_max phi / phi_m per particle), "touching" (only the pairs drawn
    touching) or a number of contacts per particle."""
    o = spec["options"]
    return o.get("particle_contacts", o.get("e_contacts", "auto"))


def contact_set(spec):
    """options.contact_set: which particles form contacts - "conductive" (default): the conductive fillers (metals,
    carbon; at least CONDUCTOR_SIGMA = 100 S/m and 1e3 x the matrix's), which flocculate in the uncured resin and
    touch, the case the contact model of Bueche, Janzen and Gurland was derived and measured for; the other fillers
    keep the arrangement as drawn (glass spheres in a cast epoxy: Smith's measured modulus 7.94 GPa is met as drawn,
    8.15, and missed with Auto contacts among them, 10.9-11.0). "all": every filler (a pressed or sintered powder)."""
    return "all" if spec["options"].get("contact_set") == "all" else "conductive"


def _sigma_of_labels(table):
    """The electrical conductivity of every material label (0 where none is given)."""
    return np.array([float(t["props"].get("sigma") or 0.0) for t in table], float)


# the contrast from which a pair of particles takes part in the contacts of a property: a conductor in an insulating
# matrix for the electrical conductivity; for the others a particle at least twice the matrix (below it a contact
# changes nothing measurable: the annulus is nil from alpha < 1.5 at the drawn gaps, the spot adds under 1 %)
CONTACT_CONTRAST = {"electrical": 1e3}
# the electrical conductivity from which a filler is an electronic conductor that flocculates in the resin and forms
# contacts (contact_set "conductive"): the library's metals and carbons are 1e3 S/m (carbon black) and above, its
# ferrites 0.2 S/m and below
CONDUCTOR_SIGMA = 1e2
CONTACT_CONTRAST_DEFAULT = 2.0


_JAM_MEMO = {}


def jammed_packing(phases, log=None, should_stop=None):
    """generate.jamming_fraction of these particle phases, kept: the packing is deterministic (its own seed) and takes
    minutes for flakes, rods and polyhedra (silver flakes 20 vol%: 7 to 20 min of a run whose solves took seconds), so
    each combination of shapes, sizes and relative amounts is packed once on a machine (mpsim_jamming.json in the temp
    folder, keyed by the phases and the source of the packing). Returns (phi_m, info)."""
    import inspect
    import tempfile
    tot = sum(float(p.get("vf", 0) or 0) for p in phases) or 1.0
    # what the packing does not depend on: the content of the run and the phase's properties. The resistances were part of
    # the key up to 5.17.4, so every R_int and R_c of a calibration or a DOE packed the same platelets again (4 min each)
    skip = {"vf", "vf_total", "fraction", "fines", "fines_mode", "name", "color", "colour", "material_id", "props", "label", "r_int",
            "r_contact", "rc_elec", "stack_layers", "size_unit"}
    desc = [dict({k: v for k, v in p.items() if k not in skip}, vf_rel=round(float(p.get("vf", 0) or 0) / tot, 6))
            for p in phases]
    try:
        src = inspect.getsource(GEN.jamming_fraction) + inspect.getsource(GEN.clump_pack)
    except (OSError, TypeError):
        src = __version__
    key = hashlib.sha1((json.dumps(desc, sort_keys=True, default=str) + src).encode("utf-8")).hexdigest()
    if key in _JAM_MEMO:
        return _JAM_MEMO[key]
    path = os.path.join(tempfile.gettempdir(), "mpsim_jamming.json")

    def stored():
        try:
            with open(path, encoding="utf-8") as fh:
                return json.load(fh)
        except (OSError, ValueError):
            return {}
    hit = stored().get(key)
    if hit is not None:
        phi, info = float(hit["phi_m"]), dict(hit["info"], cached=True)
        if log:
            log(f"    maximum packing fraction: {phi:.4f} (the jammed packing of these particles, packed before on this "
                "machine)")
        _JAM_MEMO[key] = (phi, info)
        return phi, info
    phi, info = GEN.jamming_fraction(phases, log=log, should_stop=should_stop)
    phi, info = float(phi), json.loads(json.dumps(info, default=float))
    _JAM_MEMO[key] = (phi, info)
    try:
        st = stored()
        st[key] = {"phi_m": phi, "info": info}
        tmp = f"{path}.{os.getpid()}.tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(st, fh)
        os.replace(tmp, path)
    except OSError:
        pass
    return phi, info


def contact_network(spec, geo, mesh, labels, log):
    """The contacts between particles on the tetrahedral mesh (solvers/contacts.py, 5.13.0): one network of the
    structure for every property solved there - the thermal and electrical conductivity, the permittivity, the
    permeability and the elasticity - made once and kept in geo. Every pair of particles is measured on the exact
    shapes; the rule (contact_rule) takes the closest pairs as contacts ("auto": Z = Z_max phi / phi_m per particle,
    phi the particles' content, phi_m their maximum packing; "touching"; a number); the pairs the mesh joins itself
    (overlap permitted, bonded necks) count towards Z and are part of the network."""
    from .solvers import contacts as CT
    if geo.get("contact_net") is not None:
        return geo["contact_net"]
    ginfo = geo["ginfo"]
    parts = ginfo["particles"]
    table = spec["labels"]
    lab_of_phase = {t["phase"]: li for li, t in enumerate(table) if t["kind"] == "core" and t["phase"] is not None}
    gen = geo["gen_phases"]
    gph = [int(q) for q in parts["phase"]]
    # the particles that form contacts: the conductive fillers by default (contact_set), every solid one on request;
    # pores drawn as particles never
    solid = np.array([q < len(spec["phases"]) and not spec["phases"][q].get("void") for q in gph], bool)
    cset = contact_set(spec)
    sig_l = _sigma_of_labels(table)
    # an electronic conductor (metals, carbon black upwards; ferrites, semiconductors and ceramics are not) in a
    # matrix a thousand times less conductive
    cond_l = (sig_l >= 1e3 * max(float(sig_l[0]), 1e-300)) & (sig_l >= CONDUCTOR_SIGMA)
    cond_l[0] = False
    if cset == "conductive":
        solid &= np.array([bool(cond_l[lab_of_phase.get(q, 0)]) for q in gph], bool)
    if not solid.any():
        # no filler forms contacts: the arrangement as drawn for every property
        log("    contacts between particles: none - " + ("no conductive filler (metal, carbon) forms them; the fillers keep "
                                                         "the arrangement as drawn (8.10)" if cset == "conductive" else
                                                         "no solid particles"))
        empty = np.zeros(0, np.int64)
        geo["contact_net"] = {"pairs": {"a": empty, "b": empty, "gap": np.zeros(0), "point": np.zeros((0, 3)),
                                        "dvec": np.zeros((0, 3)), "ra": np.zeros(0), "rb": np.zeros(0), "n": 0},
                              "sel": empty, "info": {"Z": 0.0, "n_contacts": 0, "n_particles": 0, "touching": 0,
                                                     "joined": 0}, "joined": (empty, empty, np.zeros((0, 3))),
                              "t0": float(mesh["t0_um"]), "gph": gph, "lab_of_phase": lab_of_phase,
                              "rule": contact_rule(spec), "phi": 0.0, "phi_m": None, "Lg": np.asarray(mesh["L"], float),
                              "gper": np.asarray(mesh["per"], np.bool_), "set": cset}
        return geo["contact_net"]
    Lg = np.asarray(mesh["L"], float)
    gper = np.asarray(mesh["per"], np.bool_)
    rule = contact_rule(spec)
    t0 = float(mesh["t0_um"])
    pr = CT.pairs(ginfo, Lg, gper, solid)
    # pairs the mesh joins already - particles of a phase whose overlap is permitted (agglomerates, sintered
    # contacts) and the bonded contacts (necks) - conduct and carry load through their joint, not a contact element
    if len(pr["a"]):
        keep = np.ones(len(pr["a"]), bool)
        meant = np.array([bool(gen[q].get("overlap")) if q < len(gen) else False for q in gph], bool)
        keep &= ~(meant[pr["a"]] & meant[pr["b"]]) | (pr["gap"] > 0)
        o = spec["options"]
        if float(o.get("tet_neck", 0.0)) > 0 or ginfo.get("necks") is not None:
            law = (float(o["tet_neck_ref_um"]), float(o.get("tet_neck_exp", 2.0 / 3.0))) if o.get("tet_neck_ref_um") else None
            nk, _ = TF.neck_pairs(ginfo, float(o["tet_neck"]), Lg, gper, law)
            bk = TF._bonded_keys(nk, len(gph))
            if len(bk):
                key_ = np.minimum(pr["a"], pr["b"]) * (len(gph) + 1) + np.maximum(pr["a"], pr["b"])
                keep &= ~np.isin(key_, bk)
        joined = (pr["a"][~keep], pr["b"][~keep], pr["dvec"][~keep])
        nks = ginfo.get("necks")
        if nks is not None:
            # a sintered structure: the necks are its contacts, other pairs stay apart. Cut by the mesh, or - finer than its
            # cells (as_contacts, _neck_levels) - contact elements of their own radius
            keep[:] = False
            if nks.get("as_contacts") and nks.get("x") is not None:
                a_ = np.repeat(np.arange(len(gph)), np.diff(nks["ptr"]))
                b_ = np.asarray(nks["idx"], np.int64)[:len(a_)]
                m_ = a_ < b_
                kn, xn = (a_ * (len(gph) + 1) + b_)[m_], np.asarray(nks["x"], float)[m_]
                o_ = np.argsort(kn)
                kn, xn = kn[o_], xn[o_]
                kp = np.minimum(pr["a"], pr["b"]) * (len(gph) + 1) + np.maximum(pr["a"], pr["b"])
                at = np.minimum(np.searchsorted(kn, kp), max(len(kn) - 1, 0))
                keep = kn[at] == kp if len(kn) else keep
                # a neck is not a spot between two half-spaces: its own length and the particle's size cost it (NECK_SPOT)
                sp = xn[at] if len(kn) else np.zeros(len(kp))
                pr = dict(pr, spot=sp / (1.0 + NECK_SPOT * (sp / np.minimum(pr["ra"], pr["rb"])) ** 2))
                joined = (np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros((0, 3)))
        if not keep.all():
            pr = {k: (v[keep] if isinstance(v, np.ndarray) and len(v) == len(keep) else v) for k, v in pr.items()}
    else:
        joined = (np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros((0, 3)))
    part_labels = sorted({lab_of_phase[q] for q in lab_of_phase if not spec["phases"][q].get("void")
                          and (cset == "all" or cond_l[lab_of_phase[q]])})
    phi = float(np.isin(labels, part_labels).mean()) if part_labels else 0.0
    # phi_m: the maximum packing of the filler itself (Janzen) - the random close packing of spheres (Farr-Groot), the
    # jammed packing of the particles' own shapes otherwise (as the viscosity's phi_m): flakes and rods pack far
    # less densely than spheres of their volume and form their network at lower contents (silver flakes 20 vol%
    # had gone without contacts with the spheres' 0.64)
    phi_m, phi_m_how = 0.637, "equal spheres"
    # the phases that form the network: the conductive fillers alone (contact_set "conductive"), every solid one
    # otherwise - a blend's other fillers neither enter phi nor phi_m (5.14.0 took them into phi_m: 1 vol% of
    # copper fibres in alumina grains had the blend's 0.74 for the fibres' own 0.43, and its jamming ran 9 min of a
    # 6-min run whose solves took 30 s)
    net_q = {q for q in lab_of_phase if not spec["phases"][q].get("void") and (cset == "all" or cond_l[lab_of_phase[q]])}
    net_phases = [ph for q, ph in enumerate(spec["phases"]) if q in net_q]
    try:
        sd = sphere_distribution(net_phases)
        if sd is not None:
            phi_m, phi_m_how = float(VI.rcp_farr_groot(*sd)), "random close packing of the spheres (Farr-Groot)"
        else:
            sol = [p for p in net_phases if not p.get("void") and p["shape"] not in G.NON_PARTICLE]
            phi_m = float(jammed_packing(sol)[0])
            phi_m_how = "jammed packing of these particles"
    except Exception as e:                                               # noqa: BLE001
        log(f"    (the maximum packing of the filler was not found ({e}); equal spheres' 0.637 is used)")
    idx = np.flatnonzero(solid)
    planes_, nfaces_ = ginfo["planes"]
    zmax = CT.z_max(parts["codes"][idx], np.asarray(parts["P"])[idx], planes_, nfaces_) if len(idx) else CT.Z_MAX
    sel, info = CT.choose(pr, rule, t0, phi, phi_m, joined=len(joined[0]), zmax=zmax)
    if pr.get("spot") is not None:
        sel = np.arange(len(pr["a"]))                                # every neck
        info.update(n_contacts=len(sel), Z=2.0 * len(sel) / max(len(idx), 1), short=False)
    a_spot = (pr["spot"][sel] if pr.get("spot") is not None else CT.spot_radius(pr["ra"][sel], pr["rb"][sel], t0)) if len(sel) else np.zeros(0)
    info["spot_um"] = float(np.median(a_spot)) if len(a_spot) else None
    if rule == "auto":
        how = (f"Auto: Z = Z_max φ / φ_m = {info['Z_max']:.3g} x {phi:.3f} / {phi_m:.3f} ({phi_m_how}) = "
               f"{info['Z_target']:.2f} contacts per particle (Bueche 1972, Janzen 1975; Z_max 6 for spheres, up to 10 for "
               f"elongated or flat particles, Donev 2004; a network forms at Gurland's 1.5, φ_c = {info['phi_c']:.3f})")
    elif pr.get("spot") is not None:
        how = "the necks of the sintered structure, each a contact element of its own radius"
    elif rule == "touching":
        how = "the pairs the structure has touching only (films of at most 1.5 t0)"
    else:
        how = f"{float(rule):g} contacts per particle (set)"
    n_j = len(joined[0])
    who = ("conductive particles (the fillers that flocculate in the resin; the others as drawn)" if cset == "conductive"
           else "particles (every filler)")
    log(f"    contacts between particles: {how}; {_count(info['n_contacts'], 'contact')} among {info['n_particles']:,} {who} "
        f"(Z = {info['Z']:.2f}; {info['touching']:,} drawn touching"
        + (f", {n_j:,} pairs joined by the mesh itself (overlap permitted, bonded) counted" if n_j else "")
        + "), the closest pairs"
        + (f" up to a gap of {1000 * info['gap_max_um']:.0f} nm ({100 * info['gap_rel_max']:.1f} % of 2 R_eff)"
           if info.get("gap_max_um") is not None else "")
        + (f"; contact spots of {1000 * info['spot_um']:.0f} nm radius" if info.get("spot_um") else "")
        + (" - fewer pairs were in reach than asked" if info.get("short") else "")
        + "; one network for every property on the mesh (8.10)")
    geo["contact_net"] = {"pairs": pr, "sel": sel, "info": info, "joined": joined, "t0": t0, "gph": gph,
                          "lab_of_phase": lab_of_phase, "rule": rule, "phi": phi, "phi_m": phi_m, "Lg": Lg,
                          "gper": gper, "set": cset}
    return geo["contact_net"]


# a neck of radius x as a contact element: the spot x / (1 + NECK_SPOT (x / R)^2). Against converged meshes that cut the necks
# (2026-12-25), a spot of x itself read +5.6 / +14 % in random packings (necks 0.29 / 0.44 R) and 0 to +3 % in a cubic
# lattice (0.15 to 0.4 R): with 0.4 the elements lie within 5 % of both up to 0.35 R, where they are used
NECK_SPOT, NECK_SPOT_MAX = 0.4, 0.35


def _contact_patches(net, mesh, ginfo):
    """Where the network's contacts join this mesh (contacts.patches), kept with the mesh."""
    from .solvers import contacts as CT
    if mesh.get("_contact_patches") is None or mesh["_contact_patches"][0] is not net:
        mesh["_contact_patches"] = (net, CT.patches(mesh, ginfo, net["pairs"], net["sel"], net["t0"]))
    return mesh["_contact_patches"][1]


def _contact_use(net, part_vals, matrix_val, prop):
    """Per contact of the network whether it takes part in this property: both particles at least
    CONTACT_CONTRAST x the matrix."""
    pr, sel = net["pairs"], net["sel"]
    c = CONTACT_CONTRAST.get(prop, CONTACT_CONTRAST_DEFAULT) * max(float(matrix_val), 1e-300)
    ok = np.asarray(part_vals, float) >= c
    return ok[pr["a"][sel]] & ok[pr["b"][sel]] if len(sel) else np.zeros(0, bool)


def electrical_subnet(spec, net, sig_part, matrix_sig, log):
    """The electrical side of the network: the contacts between conductive particles, whether they cross the cell
    (the contrast policy), the conductivity they carry at least, and the log line."""
    from .solvers import contacts as CT
    rcm = electrical_contacts_tet(spec)
    gph, lop = net["gph"], net["lab_of_phase"]

    def rc_pair(a, b):
        return max(float(rcm[lop.get(gph[a], 0), lop.get(gph[b], 0)]), 0.0)
    if net.get("e_sub") is not None:
        sub = net["e_sub"]
        if not np.array_equal(sub["rcm"], rcm):
            s_e = np.asarray(net["sel"])[sub["use"]]
            sub.update(rcm=rcm, rc_pair=rc_pair,
                       sigma_network_est=CT.network_sigma(net["pairs"], s_e, sig_part, rc_pair, net["t0"]))
        return sub
    pr, sel = net["pairs"], net["sel"]
    use = _contact_use(net, sig_part, matrix_sig, "electrical")
    conductive = np.asarray(sig_part, float) >= CONTACT_CONTRAST["electrical"] * max(float(matrix_sig), 1e-300)
    ja, jb, jd = net["joined"]
    jk = conductive[ja] & conductive[jb] if len(ja) else np.zeros(0, bool)
    s_e = np.asarray(sel)[use]
    Lg, gper = net.get("Lg"), net.get("gper")
    wraps = CT.spans(len(sig_part), np.concatenate([pr["a"][s_e], ja[jk]]), np.concatenate([pr["b"][s_e], jb[jk]]),
                     np.concatenate([pr["dvec"][s_e].reshape(-1, 3), jd[jk].reshape(-1, 3)]), Lg, gper)
    n_c = int(np.count_nonzero(conductive))
    z_e = 2.0 * (len(s_e) + int(np.count_nonzero(jk))) / max(n_c, 1)
    sub = {"use": use, "wraps": [bool(w) for w in wraps], "rc_pair": rc_pair, "rcm": rcm, "n": len(s_e), "Z": z_e,
           "n_particles": n_c, "joined": int(np.count_nonzero(jk)),
           "sigma_network_est": CT.network_sigma(pr, s_e, sig_part, rc_pair, net["t0"])}
    log(f"    electrical contacts: {len(s_e):,} of the network's contacts {'joins' if len(s_e) == 1 else 'join'} two of its "
        f"{n_c:,} conductive particles "
        f"(Z = {z_e:.2f}" + (f", {sub['joined']:,} pairs joined by the mesh itself counted" if sub["joined"] else "")
        + "); a metallic spot each, Holm's constriction" + (" and R_c,e" if np.any(rcm > 0) else "")
        + "; the network crosses the cell along " + (", ".join(ax for ax, w in zip("xyz", wraps) if w) or "no axis"))
    net["e_sub"] = sub
    return sub


def conduction_contact_links(spec, net, mesh, geo, prop, v_used, sig_real=None, r_c=None):
    """The contact elements of a conduction property on this mesh for the values used by the solver: (va, vb, g),
    with the number of contacts and their median resistance. sig_real: the electrical conductivities before the
    contrast policy (the contact resistances R_c,e scale with the particles' conductivities when these are lowered
    for the solver). r_c: per pair of material labels the thermal contact resistance (m²K/W) or None."""
    from .solvers import contacts as CT
    v_used = np.asarray(v_used, float)
    k_part = _particle_values(geo, v_used)
    key = ((id(mesh), prop) + tuple(np.round(np.log10(np.maximum(v_used, 1e-300)), 9).tolist())
           + (tuple(np.round(np.asarray(r_c, float).ravel(), 18).tolist()) if r_c is not None else ())
           + (tuple(np.round(net["e_sub"]["rcm"].ravel(), 24).tolist()) if prop == "electrical" and net.get("e_sub")
              else ()))
    cache = net.setdefault("links", {})
    if key in cache:
        return cache[key]
    pats = _contact_patches(net, mesh, geo["ginfo"])
    gph, lop = net["gph"], net["lab_of_phase"]
    rc_scale = 1.0
    if prop == "electrical":
        sub = net["e_sub"]
        use, rc_pair = sub["use"], sub["rc_pair"]
        if sig_real is not None:
            sr = _particle_values(geo, sig_real)
            m = sr > 0
            rc_scale = float(np.median(sr[m] / np.maximum(k_part[m], 1e-300))) if np.any(m) else 1.0
    else:
        use = _contact_use(net, k_part, v_used[0], prop)
        if r_c is not None:
            rcl = np.asarray(r_c, float)

            def rc_pair(a, b):
                return max(float(rcl[lop.get(gph[a], 0), lop.get(gph[b], 0)]), 0.0)
        else:
            def rc_pair(a, b):
                return 0.0
    va, vb, g, res, short = CT.conduction_links(net["pairs"], net["sel"], pats, k_part, float(v_used[0]), rc_pair,
                                                net["t0"], rc_scale=rc_scale, use=use)
    for k in [k for k in cache if k[:2] == key[:2]]:
        del cache[k]
    cache[key] = {"links": (va, vb, g), "n": int(np.count_nonzero(use)) - int(short), "short": int(short),
                  "R_median": float(np.median(res)) if len(res) else None}
    return cache[key]


def elastic_contact_links(spec, net, mesh, geo, E, nu):
    """The contact elements of the elasticity on this mesh for the moduli of the solve (below or above T_g): (va, vb,
    kn, kt, normal, label a, label b) and the number of contacts."""
    from .solvers import contacts as CT
    E = np.asarray(E, float)
    nu = np.asarray(nu, float)
    key = (id(mesh), "elastic") + tuple(np.round(E, 9).tolist()) + tuple(np.round(nu, 9).tolist())
    cache = net.setdefault("links", {})
    if key in cache:
        return cache[key]
    pats = _contact_patches(net, mesh, geo["ginfo"])
    Ep, nup = _particle_values(geo, E), _particle_values(geo, nu)
    use = _contact_use(net, Ep, E[0], "elastic")
    (va, vb, kn, kt, nv), short = CT.elastic_links(net["pairs"], net["sel"], pats, Ep, nup, float(E[0]), float(nu[0]),
                                                   net["t0"], use=use)
    gph, lop = net["gph"], net["lab_of_phase"]
    pr, sel = net["pairs"], np.asarray(net["sel"])
    # per contact element the material labels of its two particles (their expansion lengthens it)
    la_c = np.array([lop.get(gph[int(a)], 0) for a in pr["a"]], np.int64)
    lb_c = np.array([lop.get(gph[int(b)], 0) for b in pr["b"]], np.int64)
    counts = []
    for i, q in enumerate(sel):
        if use[i] and pats[i] is not None:
            A, B = pats[i][0], pats[i][1]
            counts.append((q, min(len(A), 32) * min(len(B), 32)))
    la = np.concatenate([np.full(c, la_c[q]) for q, c in counts]) if counts else np.zeros(0, np.int64)
    lb = np.concatenate([np.full(c, lb_c[q]) for q, c in counts]) if counts else np.zeros(0, np.int64)
    for k in [k for k in cache if k[:2] == key[:2]]:
        del cache[k]
    cache[key] = {"links": (va, vb, kn, kt, nv, la, lb), "n": len(counts), "short": int(short)}
    return cache[key]


def elastic_links_for(spec, geo, mesh, labels, log):
    """A function (E, nu) -> the contact elements of the elasticity on this mesh, or None when the contact model is
    not used (a mesh without particles at hand)."""
    if geo is None or mesh is None or mesh.get("t0_um") is None:
        return None
    net = contact_network(spec, geo, mesh, labels, log)
    if not len(net["sel"]):
        return None

    def f(E, nu):
        c = elastic_contact_links(spec, net, mesh, geo, E, nu)
        return c["links"] if c["n"] else None
    f.net = net
    return f


def electrical_contacts_tet(spec):
    """The electrical contacts on the tetrahedral FEM: per pair of material labels the contact resistance per area
    (ohm m², rc_elec, the mean of the two phases'; 0 = a perfect contact), -1 where one side is not a particle (no
    contact). Two particles that touch meet in a metallic contact, not through a resin film (tetfem.assemble)."""
    table = spec["labels"]
    nlab = len(table)
    rc = -np.ones((nlab, nlab))
    regions = {}
    for li, t in enumerate(table):
        if t["kind"] in ("core", "shell") and t["phase"] is not None:
            regions.setdefault(t["phase"], []).append(li)
    for i in regions:
        for j in regions:
            v = 0.5 * (float(spec["phases"][i].get("rc_elec") or 0.0) + float(spec["phases"][j].get("rc_elec") or 0.0))
            for a in regions[i]:
                for b in regions[j]:
                    rc[a, b] = v
    return rc


def contact_resistance(spec, i, j):
    """R_c [m^2 K/W] on the faces where a particle of phase i touches one of
    phase j: the phase's own R_c for i = j, the value set for the pair, or
    the mean of the two."""
    ph = spec["phases"]
    if i == j:
        return float(ph[i].get("r_contact") or 0.0)
    v = (spec.get("contact_rc") or {}).get(f"{min(i, j)}-{max(i, j)}")
    if v is not None:
        return float(v)
    return 0.5 * (float(ph[i].get("r_contact") or 0.0) + float(ph[j].get("r_contact") or 0.0))


def contact_pair_counts(gen_labels, contact_mask, nph):
    """Contact faces per pair of phases {"i-j": n} (i <= j, phase indices),
    from the generator's labels (phase + 1) and its contact-face bits."""
    out = {}
    if contact_mask is None:
        return out
    g = np.asarray(gen_labels).astype(np.int64)
    cm = np.asarray(contact_mask)
    for ax in range(3):
        m = (cm & (1 << ax)) != 0
        if not m.any():
            continue
        a = g[m]
        b = np.roll(g, -1, axis=ax)[m]
        ok = (a > 0) & (b > 0)
        lo, hi = np.minimum(a[ok], b[ok]) - 1, np.maximum(a[ok], b[ok]) - 1
        cnt = np.bincount(lo * nph + hi, minlength=nph * nph)
        for k in np.flatnonzero(cnt):
            key = f"{k // nph}-{k % nph}"
            out[key] = out.get(key, 0) + int(cnt[k])
    return out


def run_signature(spec):
    """Everything a result depends on except which analyses were chosen: two
    runs with the same signature give the same numbers for the analyses they
    share, so a later one may add to an earlier one."""
    s = {k: v for k, v in spec.items() if k not in ("analyses", "preview", "name")}
    return hashlib.sha1(json.dumps(s, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:16]


def save_structure(out_dir, key, gen_labels, ginfo, contact_mask):
    d = os.path.join(out_dir, "structure")
    os.makedirs(d, exist_ok=True)
    tmp = os.path.join(d, key + ".part.npz")
    np.savez_compressed(tmp, labels=gen_labels,
                        contact=(contact_mask if contact_mask is not None else np.zeros(0, bool)))
    os.replace(tmp, os.path.join(d, key + ".npz"))
    # written aside and renamed, as the labels: a stop ends the run's process
    # at once and must not leave half a file for the next run to reuse
    with open(os.path.join(d, key + ".part.pkl"), "wb") as fh:
        pickle.dump({k: v for k, v in ginfo.items() if k not in ("contact_mask", "_separated")}, fh, protocol=4)
    os.replace(os.path.join(d, key + ".part.pkl"), os.path.join(d, key + ".pkl"))


def load_structure(dirs, key):
    """A kept realisation from the first of `dirs` that has it, or None."""
    for d in dirs:
        p, q = os.path.join(d, "structure", key + ".npz"), os.path.join(d, "structure", key + ".pkl")
        if not (os.path.exists(p) and os.path.exists(q)):
            continue
        try:
            with np.load(p) as z:
                gen_labels, contact = z["labels"], z["contact"]
            with open(q, "rb") as fh:
                ginfo = pickle.load(fh)
        except Exception:                                            # noqa: BLE001
            continue
        if contact.size:
            ginfo["contact_mask"] = contact
        return gen_labels, ginfo, d
    return None


def _dilute_eta(phases, log, should_stop, workers, vf=0.04):
    """[eta] of these particles from a dilute RVE (vf in total, the same mix):
    mu_r = 1 + [eta] phi to first order. The box is five times the largest
    particle and the smallest feature gets eight voxels."""
    parts = [dict(p) for p in phases]
    tot = sum(float(p["vf"]) for p in parts)
    ext, dmin = 0.0, math.inf
    for p in parts:
        p["vf"] = float(p["vf"]) * vf / tot
        st = G.phase_size_stats(p["shape"], p["size_um"], p.get("dist"), p.get("dists"), p.get("size_basis"))
        ext = max(ext, st["extent_max"])
        dmin = min(dmin, st["min_dim_p10"])
    L = 5.0 * ext
    N = int(min(128, max(32, round(8.0 * L / dmin))))
    h = L / N
    lab, info = GEN.generate(N, h, parts, seed=17, log=lambda *a: None, should_stop=should_stop, contacts="apart")
    phi = float((lab > 0).mean())
    mu = [1.0] + [VI.RIGID_RATIO] * len(parts)
    vr = VI.effective_viscosity(lab.astype(np.int32), mu, tol=1e-6, keep_field=False, extension=False,
                                workers=workers, should_stop=should_stop)
    eta = VI.intrinsic_from_rve(vr["mu_r"], phi)
    log(f"    intrinsic viscosity from a dilute RVE: [η] = {eta:.3f} (φ {phi:.4f}, μr {vr['mu_r']:.4f}, {N}³)")
    return eta, {"phi": phi, "mu_r": vr["mu_r"], "N": N, "L_um": L}


def sphere_distribution(phases, n=4000):
    """(diameters, number weights) of the solid particles when every one is a
    sphere, else None: the generator's phases (outer sizes, a coating
    included) and its truncated size distribution."""
    ds, ws = [], []
    for p in phases:
        if p.get("void") or p["shape"] in G.NON_PARTICLE or float(p.get("vf", 0)) <= 0:
            continue
        if p["shape"] != "sphere":
            return None
        sc = G.sample_scales(n, p.get("dist"), np.random.default_rng(7))
        d = float(p["size_um"]["d"]) * sc
        ds.append(d)
        ws.append(np.full(n, float(p["vf"]) / (n * float(np.mean(d ** 3)))))
    if not ds:
        return None
    return np.concatenate(ds), np.concatenate(ws)


def max_packing(phases, vo, log, should_stop):
    """phi_m for the viscosity analysis and how it was found."""
    vx = {}
    sd = sphere_distribution(phases)
    mode = vo["phi_m_mode"]
    if mode == "manual":
        vx["phi_m_rcp"], vx["phi_m_basis"] = vo["phi_m"], "entered"
    elif sd is not None and mode in ("auto", "farr_groot"):
        vx["phi_m_rcp"] = VI.rcp_farr_groot(*sd)
        vx["phi_m_basis"] = "random close packing of the size distribution (Farr-Groot)"
        log(f"    random close packing of these spheres (Farr-Groot): {vx['phi_m_rcp']:.4f}")
    else:
        solid = [p for p in phases if not p.get("void") and p["shape"] not in G.NON_PARTICLE]
        try:
            vx["phi_m_rcp"], vx["jamming"] = jammed_packing(solid, log=log, should_stop=should_stop)
            vx["phi_m_basis"] = "jammed packing of these particles"
        except InterruptedError:
            raise
        except Exception as e:                                       # noqa: BLE001
            log(f"    maximum packing fraction not computed ({e}); {vo['phi_m']} is used")
            vx["phi_m_rcp"], vx["phi_m_basis"] = vo["phi_m"], "entered (the jammed packing failed)"
    if sd is not None:
        dw, delta, S = VI.rcp_desmond_weeks(*sd)
        vx["desmond_weeks"] = {"phi": dw, "delta": delta, "skewness": S, "in_range": bool(delta <= 0.4)}
        vx["farr_groot"] = (vx["phi_m_rcp"] if "Farr-Groot" in vx["phi_m_basis"] else VI.rcp_farr_groot(*sd))
    fr = vo.get("friction", "none") == "frictional" and mode != "manual"
    vx["phi_m"] = vx["phi_m_rcp"] * (VI.FRICTION_FACTOR if fr else 1.0)
    vx["friction"] = bool(fr)
    return vx



# =========================================================================
# moisture: uptake, diffusion and hygroscopic swelling
# =========================================================================
def crank_plate(D, L, t):
    """Fractional uptake M(t)/M_inf of a plate of thickness L exposed on both
    faces (Crank, The Mathematics of Diffusion, eq. 4.18)."""
    t = np.asarray(t, float)
    out = np.ones_like(t)
    s = np.zeros_like(t)
    for n in range(200):
        k = (2 * n + 1) ** 2
        s += 8.0 / (k * math.pi ** 2) * np.exp(-k * math.pi ** 2 * D * t / (L * L))
    out -= s
    return np.clip(out, 0.0, 1.0)


def _phase_groups(table, void_labels):
    """(key, name, label ids) of the pore space and of every filler phase
    (core with its shells), as the size and percolation analyses take them."""
    groups = []
    if void_labels:
        groups.append(("pores", "Pores", list(void_labels)))
    for li, t in enumerate(table):
        if t["kind"] == "core" and li not in void_labels:
            groups.append((f"phase{li}", t["name"],
                           [li] + [j for j, u in enumerate(table) if u["kind"] == "shell" and u["phase"] == t["phase"]]))
    return groups


def _moisture_values(table):
    """Density [kg/m3], D_w [m2/s], saturated concentration [kg/m3], CME and
    the permeability P = D_w c_sat of every label."""
    rho = np.array(S.label_values(table, "rho"), float) * 1e3
    Dw = np.array([float(t["props"].get("D_w") or 0.0) for t in table])
    cs = np.array([float(t["props"].get("c_sat") or 0.0) for t in table]) / 100.0 * rho
    cme = np.array([float(t["props"].get("cme") or 0.0) for t in table])
    return rho, Dw, cs, cme, Dw * cs


def _moisture_mesh(spec, geo, res_r, h_um, log):
    """The tetrahedral mesh of the moisture swelling (5.13.0): the elasticity's when it ran on the mesh; where it
    did not run, the mesh when the elastic method is the FEM and the structure can be meshed; None: FANS."""
    cte = res_r.get("cte")
    if cte is not None:
        return (geo or {}).get("mesh") if cte.get("method") == "tet-fe" else None
    if spec["options"].get("elastic_method") != "tet" or geo is None or spec["rve"].get("film"):
        return None
    if TF.supported(spec, geo["ginfo"], geo["table"]):
        return None
    return _tet_build(geo, spec, h_um, log)


def _moisture_solve(labels, table, spec, h_um, vf_labels, prog, log, event, should_stop, viewer, first,
                    C_known=None, pre=None, mesh=None, elinks=None):
    """Water in the composite moves by the gradient of its activity a = c/c_sat,
    which is continuous across an interface even where the two materials
    take up different amounts. The conduction analogue therefore carries the
    permeability P = D_w c_sat (a filler that takes up nothing is
    impermeable), and D_eff = P* / <c_sat> with <c_sat> the volume mean of the
    saturated concentration. Swelling: every region strains by CME x its own
    moisture mass fraction at saturation; the effective strain follows from
    the same thermo-elastic solve as the CTE with that eigenstrain."""
    from .solvers import fans as FA
    rho, Dw, cs, cme, P = _moisture_values(table)
    if not P.max() > 0:
        raise ValueError("no region takes up water (D_w and c_sat are not set)")
    opts = spec["options"]
    dirs = opts["directions"]
    Pd = np.full(3, np.nan)
    stats, cache = [], {}
    film = bool(spec["rve"].get("film"))
    for d in dirs:
        di = "xyz".index(d)
        v_used, policy = CD.contrast_policy(labels, P / P.max(), di, opts["contrast_cap"], cache, film=bool(spec["rve"].get("film")))
        prog.stage(f"Moisture diffusion · {d} direction", f"periodic FV · contrast policy {policy}",
                   units=0.0 if ("moisture", d) in (pre or {}) else 0.5)
        keep = first and viewer is not None and d == dirs[0]

        def cb(it, res, d=d):
            event("solver", name=f"Moisture {d}", it=it, res=res, target=opts["tol"], progress=None)
        r = (pre or {}).get(("moisture", d))
        if r is None:
            r = _fv(spec, labels, v_used, di, h_um, log=log, tol=opts["tol"], callback=cb, should_stop=should_stop,
                    flux_h=(h_um * 1e-6) if keep else None, film=film)
        Pd[di] = float(r["column"][di]) * P.max()
        stats.append({"direction": d, "policy": policy, **{k: r.get(k) for k in ("iterations", "residual",
                                                                               "converged", "seconds")}})
        if keep and r.get("u") is not None:
            u = r.pop("u")
            if r.get("absolute_potential"):
                act = u
            else:
                n = labels.shape[di]
                shp = [1, 1, 1]
                shp[di] = n
                act = ((np.arange(n) + 0.5) / n).reshape(shp) + u / n
            act = np.where(cs[labels] > 0, act, np.nan)
            # the activity is continuous across an interface and undefined inside a filler that takes up no water:
            # its surface reads the resin side (in_matrix), else every impermeable particle was drawn grey
            viewer.add_field(f"moist_{d}_a", act, f"Moisture activity c/c_sat ({d.upper()} gradient)", "-",
                             "Moisture", in_matrix=True)
            q = r.pop("q", None)
            if q is not None:
                jm = FO.norm3(q)
                jm = jm / max(float(np.mean(jm)), 1e-300)
                viewer.add_field(f"moist_{d}_j", jm, f"Moisture flux |j| / mean ({d.upper()} gradient)", "-",
                                 "Moisture")
                _vector_layer(viewer, f"moist_{d}_j", q, None, d, h_um, "Moisture flux j", "-", "Moisture",
                              f"moist_{d}_j")
            del u
        log(f"    moisture permeability {d}: {Pd[di]:.4g} kg/m·s per unit activity "
            f"({r.get('iterations')} iterations)")
        prog.end()
    c_mean = float(np.dot(vf_labels, cs))
    rho_c = float(np.dot(vf_labels, rho))
    wt = 100.0 * c_mean / rho_c
    out = {"P": Pd.tolist(), "D_eff": (Pd / c_mean).tolist(), "c_sat_kg_m3": c_mean, "wt_pct": wt,
           "rho_kg_m3": rho_c, "stats": stats, "D_label": Dw.tolist(), "c_label": cs.tolist(), "swelling": None}
    eps = cme * cs / np.maximum(rho, 1e-30)
    if eps.max() > 0:
        prog.stage("Moisture swelling", "eigenstrain at saturation" + (
            " · stiffness of the elastic solve reused" if C_known is not None else " · 7 load cases"), units=1.0)
        E = S.label_values(table, "E")
        nu = S.label_values(table, "nu")
        try:
            import numba
            workers = int(numba.get_num_threads())
        except Exception:                                                # noqa: BLE001
            workers = -1
        if mesh is not None:
            # the swelling eigenstrain on the mesh of the elasticity (5.13.0), with its stiffness when known
            rf = TE.homogenize(mesh, E, nu, eps * 1e6, tol=1e-6, should_stop=should_stop, C_known=C_known,
                               loads=["th"] if C_known is not None else None,
                               links=elinks(E, nu) if elinks is not None else None,
                               progress=lambda it, res: event("solver", name="Swelling (tetrahedral FE)", it=it,
                                                              res=res, target=1e-6, progress=None))
        else:
            rf = FA.homogenize(labels, E, nu, eps * 1e6, tol=1e-6, workers=workers, should_stop=should_stop,
                               C_known=C_known, films=_el_films(labels, log),
                               progress=lambda tag, it, res: event("solver", name=f"Swelling {tag}", it=it, res=res,
                                                                   target=1e-6, progress=None))
        e_h = np.asarray(rf["alpha"], float) * 1e-6
        out["swelling"] = {"strain": e_h.tolist(), "strain_vol": float(np.mean(e_h[:3])),
                           "cme_eff": (e_h[:3] / (wt / 100.0)).tolist() if wt > 0 else None,
                           "eps_label": eps.tolist(), "reused_stiffness": C_known is not None}
        log(f"    swelling at saturation {1e3 * np.mean(e_h[:3]):.3f} ‰ (CME "
            f"{np.mean(e_h[:3]) / (wt / 100.0):.3f} per mass fraction)")
        prog.end()
    log(f"    moisture: D_eff {np.nanmean(Pd / c_mean):.4g} m²/s, saturated uptake {wt:.3f} wt%")
    return out


def _shear_flow_layer(viewer, vel, h_um, n_lines=36):
    """The resin flow of simple shear in the xy plane for the viewer: speed
    over the wall speed (unit shear rate times half the RVE), arrows, and
    streamlines. The upper half moves in +x and the lower half in -x, so each
    half is traced on its own and the lower lines are reversed: every line,
    and every tracer the viewer moves along it, then runs the way the resin
    does."""
    from . import streamlines as SL
    ny = vel.shape[1]
    vmax = 0.5 * ny
    v = (vel / vmax).astype(np.float32)
    speed = FO.norm3(v)
    grp = "Viscosity"
    viewer.add_field("visc_v", speed, "Resin speed |v| / wall speed (simple shear, xy)", "-", grp,
                     note="Layers slide in x; the fillers deflect and squeeze the resin between them",
                     in_matrix=True)
    viewer.add_vector("visc_v", v, "Resin velocity (simple shear, xy)", "-", grp, field="visc_v",
                      note="Arrow length and colour follow the local speed")
    Y = np.arange(ny)[None, :, None]
    lines = []
    summ = {}
    for half, mask in (("upper", np.broadcast_to(Y >= ny // 2, vel.shape[:3])),
                       ("lower", np.broadcast_to(Y < ny // 2, vel.shape[:3]))):
        ls, sm = SL.trace(v, np.ascontiguousarray(mask), h_um, 0, n_lines=n_lines // 2, seed_quantile=0.15,
                          periodic=(True, False, True))         # the wall speed jumps between the periodic images in y
        if half == "lower":
            ls = [{**l, "points_um": l["points_um"][::-1], "speed": (l.get("speed") or [])[::-1]} for l in ls]
        lines += ls
        summ[half] = sm
    if lines:
        viewer.add_paths("visc_v", lines, "Resin streamlines (simple shear, xy)", grp, kind="streamline",
                         summary={"n_lines": sum(m.get("n_lines", 0) for m in summ.values())},
                         note="Animated: tracers move at the local resin speed",
                         speed_label="Resin speed / wall speed", speed_unit="-")
    return {"n_lines": sum(m.get("n_lines", 0) for m in summ.values())}


def _moisture_entry(spec, opts, table, realisations, results_first, checks):
    m0 = results_first["moisture"]
    mo = opts["moisture"]
    D = np.array(m0["D_eff"], float)
    Dz = float(D[2]) if np.isfinite(D[2]) else float(np.nanmean(D))
    vf = np.array(realisations[0]["vf_labels"], float)
    Dl = np.array(m0["D_label"])
    cl = np.array(m0["c_label"])
    i_m = 0
    Dm = float(Dl[i_m])
    # one face sealed: half of a plate twice as thick
    L = mo["thickness_mm"] * 1e-3 * (2.0 if mo["sides"] == "one" else 1.0)
    t95 = 1.0
    tt = np.logspace(-4, 1.5, 400) * L * L / Dz
    fr = crank_plate(Dz, L, tt)
    t50 = float(np.interp(0.5, fr, tt))
    t95 = float(np.interp(0.95, fr, tt))
    curve_t = np.logspace(math.log10(t50 / 100.0), math.log10(t95 * 3.0), 120)
    curve_f = crank_plate(Dz, L, curve_t)
    at = float(crank_plate(Dz, L, [mo["hours"] * 3600.0])[0])
    refs = {}
    others = [i for i in range(len(table)) if i != i_m and vf[i] > 0]
    phi = float(sum(vf[i] for i in others))
    if Dm > 0 and all(cl[i] == 0 for i in others):
        # impermeable, non-absorbing fillers (Maxwell, spheres): D*/D_m = 2/(2+phi)
        refs["Maxwell, impermeable spheres (D*/D_matrix)"] = 2.0 / (2.0 + phi)
        refs["Uptake if only the matrix absorbs (wt%)"] = 100.0 * (1 - phi) * cl[i_m] / m0["rho_kg_m3"]
    entry = {"title": "Moisture uptake, diffusion and swelling", "D_eff": D.tolist(), "D_z": Dz, "D_matrix": Dm,
             "ratio": (D / Dm).tolist() if Dm > 0 else None, "wt_pct": m0["wt_pct"],
             "c_sat_kg_m3": m0["c_sat_kg_m3"], "thickness_mm": mo["thickness_mm"], "sides": mo["sides"],
             "t50_h": t50 / 3600.0, "t95_h": t95 / 3600.0, "hours": mo["hours"], "fraction_at_hours": at,
             "wt_pct_at_hours": at * m0["wt_pct"],
             "curve": {"t_h": (curve_t / 3600.0).tolist(), "fraction": curve_f.tolist(),
                       "wt_pct": (curve_f * m0["wt_pct"]).tolist()},
             "swelling": m0.get("swelling"), "refs": refs, "stats": m0["stats"]}
    cte = results_first.get("cte")
    sw = m0.get("swelling")
    if cte is not None and sw:
        av = float(np.mean(cte["alpha"][:3]))
        if av > 0:
            # the temperature rise that strains the composite as much as saturation
            entry["equivalent_dT"] = sw["strain_vol"] / (av * 1e-6)
    if "Maxwell, impermeable spheres (D*/D_matrix)" in refs and Dm > 0:
        rat = float(np.nanmean(D)) / Dm
        ref = refs["Maxwell, impermeable spheres (D*/D_matrix)"]
        checks.append({"id": "moist_maxwell", "group": "Moisture", "label": "Diffusivity against Maxwell (impermeable spheres)",
                       "value": rat, "target": ref, "unit": "", "status": "pass" if rat <= 1.0 + 1e-6 else "warn",
                       "note": "Impermeable fillers can only slow the diffusion down (D*/D_matrix <= 1); Maxwell is "
                               "the dilute-sphere value, contacts and shape lower it further"})
    return entry

def _cure_solve(labels, table, spec, h_um, vf_labels, prog, log, event, should_stop, res_r, mesh=None, elinks=None):
    """The cure of the matrix over the oven's profile (solvers/curing.py): conversion, temperature through the part, Tg and
    the strain of the resin alone; with fillers, the strain of the compound too. The compound's response is linear in the
    resin's strain and in the fillers' expansion, so two eigenstrain solves of the RVE per state of the resin (glassy;
    rubbery where E above Tg is given) carry the whole history."""
    from .solvers import curing as CU
    cu = spec["options"]["cure"]
    pr = dict(table[0]["props"])
    rho = S.label_values(table, "rho")
    cp = S.label_values(table, "cp")
    f = np.asarray(vf_labels, float)
    rho_c = float((f * rho).sum())
    cp_c = float((f * rho * cp).sum()) / max(rho_c, 1e-12)
    w_m = float(f[0] * rho[0]) / max(rho_c, 1e-12)
    km = float(pr.get("k") or 0.2)
    phi = 1.0 - float(f[0])
    k, k_src = km, "the resin's"
    if res_r.get("thermal") is not None and res_r["thermal"].get("tensor") is not None:
        k, k_src = float(np.nanmean(np.diag(np.asarray(res_r["thermal"]["tensor"], float)))), "computed in this run"
    elif phi > 0:
        kv = S.label_values(table, "k")
        kf = float((f[1:] * kv[1:]).sum()) / phi
        k, k_src = km * (kf + 2 * km + 2 * phi * (kf - km)) / (kf + 2 * km - phi * (kf - km)), "Maxwell's estimate"
    heat = 1e3 * float(pr.get("cure_dH") or 0.0) * w_m
    prog.stage("Curing", f"{cu['thickness_mm']:g} mm part, {cu['profile'][-1][0]:g} min", units=0.2)
    out = CU.run([(60.0 * a, b) for a, b in cu["profile"]], pr, cu["thickness_mm"], cu["h_conv"], k, 1e3 * rho_c, cp_c, heat)
    prog.end()
    comp = None
    E, nu, al = (np.asarray(S.label_values(table, q), float) for q in ("E", "nu", "alpha"))
    solid = [i for i in range(1, len(table)) if f[i] > 0 and E[i] > 0]
    if cu["composite"] and solid and E[0] > 0 and not spec["rve"].get("film") and not spec.get("matrix_regions"):
        try:
            import numba
            workers = int(numba.get_num_threads())
        except Exception:                                                # noqa: BLE001
            workers = -1

        def state(E_, nu_, C, name, bbar):
            got = []
            for tag, a in (("the resin's strain", np.where(np.arange(len(table)) == 0, 1000.0, 0.0)),
                           ("the fillers' expansion", np.where(np.arange(len(table)) == 0, 0.0, al))):
                note = lambda *q: event("solver", name=f"Cure shrinkage, {name}: {tag}", it=q[-2], res=q[-1], target=1e-6,   # noqa: E731
                                        progress=None)
                if mesh is not None:
                    r = TE.homogenize(mesh, E_, nu_, a, tol=1e-6, should_stop=should_stop, C_known=C,
                                      loads=["th"] if C is not None else None, progress=note,
                                      links=elinks(E_, nu_) if elinks is not None else None)
                else:
                    r = FA.homogenize(labels, E_, nu_, a, tol=1e-6, workers=workers, should_stop=should_stop, C_known=C,
                                      films=_el_films(labels, log), progress=note, bbar=bbar)
                C = r["C"]
                got.append(np.asarray(r["alpha"], float)[:3])
            return float(got[0].mean()) / 1000.0, float(got[1].mean()) * 1e-6, (got[0] / 1000.0).tolist()
        prog.stage("Cure shrinkage of the compound", "the resin glassy" + (" and rubbery" if pr.get("E_r") else ""),
                   units=5.0 if pr.get("E_r") else 2.0)
        glass = state(E, nu, (res_r.get("cte") or {}).get("C"), "glassy resin", False)
        rubber = glass
        if pr.get("E_r"):
            E2, nu2 = E.copy(), nu.copy()
            E2[0], nu2[0] = float(pr["E_r"]), NU_RUBBERY
            rubber = state(E2, nu2, None, "rubbery resin", True)
        out["strain_compound"] = CU.compound_strain(out, glass, rubber)
        S_v = float(pr.get("cure_shrink") or 0.0) / 100.0
        comp = {"A_glass": glass[0], "B_glass_1_K": glass[1], "A_rubber": rubber[0], "B_rubber_1_K": rubber[1],
                "A_glass_xyz": glass[2], "A_rubber_xyz": rubber[2], "rubbery": bool(pr.get("E_r")),
                "strain_end": float(out["strain_compound"][-1]), "method": "tet-fe" if mesh is not None else "fans",
                "solids_before": phi, "solids_after": phi / (phi + (1 - phi) * (1 - S_v)) if S_v else None}
        prog.end()
    out = CU.thin(out, 500)
    out.update(title="Curing", profile=[list(q) for q in cu["profile"]], thickness_mm=cu["thickness_mm"], h_conv=cu["h_conv"], k=k,
               k_source=k_src, rho=rho_c, cp=cp_c, heat_J_g=heat / 1e3, resin_weight_share=w_m, composite=comp, resin=table[0]["name"],
               constants={q: pr.get(q) for q in M.OPTIONAL_META if q.startswith("cure_") or q in ("tg", "alpha2", "alpha2_gel", "gel_alpha")
                          if pr.get(q) not in (None, "")},
               has_shrinkage=pr.get("cure_shrink") not in (None, "") or pr.get("cure_shrink_set") not in (None, ""))
    log(f"    curing: conversion {out['X_end']:.3f} at mid-plane, hottest {out['T_max_C']:.1f} °C ({out['overshoot_K']:+.1f} K above the "
        f"oven)" + (f", Tg {out['Tg_end_C']:.1f} °C" if out.get("Tg_end_C") is not None else "")
        + f", strain of the resin {100 * out['strain_end']:+.3f} %"
        + (f", of the compound {100 * comp['strain_end']:+.3f} %" if comp else ""))
    return {q: (v.tolist() if isinstance(v, np.ndarray) else v) for q, v in out.items()}


def _dem_radii(spec, solid, n_target, seed=11):
    """Sphere radii (m) and phase of each particle for the particle dynamics:
    every phase in proportion to its volume fraction, sizes drawn from its
    distribution; a particle of another shape has the radius of the sphere
    of its volume (_dem_bodies gives its shape). A size spread of at least
    CV 0.1 is used - equal spheres order into sliding layers under shear,
    which no real powder does. The largest phase gets at least 40
    particles, so the box is several of its diameters wide, and the box is
    at least twice as wide as the longest particle (a platelet or a rod
    would otherwise meet its own periodic image)."""
    rng = np.random.default_rng(seed)
    phases = [spec["phases"][i] for i in solid]
    dists, mean_v, d_eq, ext = [], [], [], []
    for p in phases:
        dd = dict(p.get("dist") or {})
        if dd.get("type") != "table":
            # a measured distribution is used as it is; otherwise at least CV 0.1
            # (equal spheres order into sliding layers under shear)
            cv = float(dd.get("cv", 0.0) or 0.0) if dd.get("type") in ("lognormal", "normal") else 0.0
            dd = (dict(dd, cv=max(cv, 0.1)) if dd.get("type") in ("lognormal", "normal")
                  else {"type": "lognormal", "cv": 0.1})
        dists.append(dd)
        if p["shape"] == "sphere":
            d_eq.append(float(p["size_um"]["d"]))
            # the 40 largest set the box; a broad (measured) distribution's
            # largest sphere must still fit twice
            ext.append(float(p["size_um"]["d"]) * G.scale_bounds(dd)[1])
        else:
            st = G.phase_size_stats(p["shape"], p["size_um"], dd, p.get("dists"), p.get("size_basis"))
            d_eq.append(float(st["eqd_median"]))
            ext.append(float(st["extent_max"]))
        sc = G.sample_scales(20000, dd, rng)
        mean_v.append(float(np.mean((d_eq[-1] * sc) ** 3)))
    vf = np.array([p["vf"] for p in phases], float)
    has = vf > 0                                   # a phase at 0 % gets no particle at all
    share = vf / np.array(mean_v)
    share = share / share.sum()
    counts = np.where(has, np.maximum(1, np.round(share * n_target)), 0).astype(int)
    big = int(np.argmax(np.where(has, d_eq, -1.0)))
    if counts[big] < 40:
        counts = np.where(has, np.maximum(1, np.round(counts * 40.0 / counts[big])), 0).astype(int)
    box = (float(np.sum(counts * np.pi / 6.0 * np.array(mean_v))) / float(vf.sum())) ** (1.0 / 3.0)
    if box < 2.0 * max(ext):
        counts = np.maximum(1, np.round(counts * (2.0 * max(ext) / box) ** 3)).astype(int)
    radii, owner = [], []
    for k, (p, dd) in enumerate(zip(phases, dists)):
        radii.append(0.5e-6 * d_eq[k] * G.sample_scales(int(counts[k]), dd, rng))
        owner.append(np.full(int(counts[k]), k))
    return np.concatenate(radii), np.concatenate(owner)


def _dem_bodies(spec, solid, radii, owner, max_spheres=256, seed=11):
    """The particles of the particle dynamics that are not spheres (None when
    all are): each a rigid clump of overlapping spheres (shapes.dem_template:
    the packing template for compact shapes, a lattice of spheres of half
    the thickness through flat and slender ones, at most max_spheres),
    scaled to its volume-equivalent radius from _dem_radii and turned as
    its phase's orientation says. The format of
    solvers.suspension.pack_clumps."""
    from . import shapes as SH
    phs = [spec["phases"][i] for i in solid]
    if all(p["shape"] == "sphere" for p in phs):
        return None
    rng = np.random.default_rng(seed + 1)
    nominal, planes, nfaces, meta = GEN.phase_templates(phs, rng)
    nb = len(radii)
    tpl = np.zeros(nb, np.int64)
    scale = np.ones(nb)
    vol, area, circ = np.zeros(nb), np.zeros(nb), np.zeros(nb)
    rot = np.zeros((nb, 3, 3))
    rotmode = np.full(nb, -1, np.int64)
    templates, info = [], []
    for k, p in enumerate(phs):
        sel = np.flatnonzero(owner == k)
        if not len(sel):
            continue
        nom = nominal[k]
        code = int(nom["code"])
        ids = list(nom.get("poly_ids") or [0])
        var = (rng.choice(ids, len(sel)) if code == 6 and len(ids) > 1
               else np.full(len(sel), ids[0] if code == 6 else -1))
        nsph = []
        for t_id in np.unique(var):
            Pn = nom["P"].copy()
            if code == 6:
                Pn[1] = t_id
            q, r = SH.dem_template(code, Pn, planes, nfaces, max_spheres)
            v1 = float(SH.volume(code, Pn, meta))
            a1 = float(SH.surface(code, Pn, meta))
            req1 = (3.0 * v1 / (4.0 * math.pi)) ** (1.0 / 3.0) * 1e-6
            m = sel[var == t_id]
            tpl[m] = len(templates)
            templates.append((np.asarray(q, float) * 1e-6, np.asarray(r, float) * 1e-6))
            scale[m] = radii[m] / req1
            vol[m] = v1 * 1e-18 * scale[m] ** 3
            area[m] = a1 * 1e-12 * scale[m] ** 2
            circ[m] = float(SH.circumradius(code, Pn)) * 1e-6
            nsph.append(len(r))
        ori = p.get("orientation") or {}
        mode, spread = ori.get("mode", "iso"), float(ori.get("spread_deg", 0.0) or 0.0)
        rot[sel] = SH.sample_rotations(len(sel), mode, spread, rng)
        rotmode[sel] = -1 if code == 0 else GEN._rotmode(mode, spread)
        info.append({"phase": p["name"], "shape": p["shape"], "spheres": int(max(nsph)), "count": int(len(sel))})
    return {"templates": templates, "tpl": tpl, "scale": scale, "rot": rot, "rotmode": rotmode, "circ": circ,
            "vol": vol, "area": area, "phase": np.asarray(owner, np.int64), "info": info}


def _dem_from_rve(spec, solid, ginfo, max_spheres=256):
    """The particle dynamics' particles taken from a generated RVE - its
    particles where they are, with their sizes and orientations - so that
    particles of other shapes are not packed a second time (a 4 µm box of
    alumina and BN platelets is 150,000 member spheres to pack). (radii,
    owner, bodies) as _dem_radii and _dem_bodies give them, bodies with
    'X' and 'box_m'; None when the RVE cannot serve: spheres only (their own
    packing is quick and validated), a film, shells, or a box shorter than
    1.9 times the longest particle."""
    from . import shapes as SH
    if not ginfo or ginfo.get("film") or ginfo.get("shape") or not ginfo.get("particles"):
        return None
    phs = [spec["phases"][i] for i in solid]
    if all(p["shape"] == "sphere" for p in phs) or any(p.get("shell") for p in phs):
        return None
    parts = ginfo["particles"]
    pha = np.asarray(parts["phase"])
    sel = np.flatnonzero(np.isin(pha, solid))
    if not len(sel):
        return None
    codes, Pp, Rp, Cp = (np.asarray(parts[k])[sel] for k in ("codes", "P", "R", "centers"))
    L_um = float(ginfo["L_um"])
    ext = max(2.0 * SH.circumradius(int(c), P) for c, P in zip(codes, Pp))
    if L_um < 1.9 * ext:
        return None
    planes, nfaces = ginfo["planes"]
    meta = ginfo.get("poly_meta") or []
    kmap = {i: k for k, i in enumerate(solid)}
    owner = np.array([kmap[int(p)] for p in pha[sel]], np.int64)
    nominal, _, _, _ = GEN.phase_templates([dict(p, size_um=p["size_um"]) for p in phs], np.random.default_rng(1))
    nb = len(sel)
    tpl = np.zeros(nb, np.int64)
    scale, vol, area, circ = np.ones(nb), np.zeros(nb), np.zeros(nb), np.zeros(nb)
    rotmode = np.full(nb, -1, np.int64)
    templates, tkey, info = [], {}, []
    varied = [GEN.varied_proportions(p) for p in phs]
    for j in range(nb):
        k, code, P = int(owner[j]), int(codes[j]), Pp[j]
        # the particle's own proportions where its phase's vary (5.6.6): its clump has them
        Pn, prop = GEN.proportioned(code, nominal[k]["P"], P, varied[k])
        t_id = int(P[1]) if code == 6 else -1
        key = (k, t_id, prop)
        if key not in tkey:
            q, r = SH.dem_template(code, Pn, planes, nfaces, max_spheres)
            tkey[key] = len(templates)
            templates.append((np.asarray(q, float) * 1e-6, np.asarray(r, float) * 1e-6))
        tpl[j] = tkey[key]
        scale[j] = float(P[0]) / float(Pn[0])
        vol[j] = float(SH.volume(code, P, meta)) * 1e-18
        area[j] = float(SH.surface(code, P, meta)) * 1e-12
        circ[j] = float(SH.circumradius(code, Pn)) * 1e-6
        if code != 0:
            ori = phs[k].get("orientation") or {}
            rotmode[j] = GEN._rotmode(ori.get("mode", "iso"), float(ori.get("spread_deg", 0.0) or 0.0))
    for k, p in enumerate(phs):
        m = owner == k
        if m.any():
            info.append({"phase": p["name"], "shape": p["shape"], "count": int(m.sum()),
                         "spheres": int(max(len(templates[t][1]) for t in np.unique(tpl[m])))})
    radii = (3.0 * vol / (4.0 * math.pi)) ** (1.0 / 3.0)
    bodies = {"templates": templates, "tpl": tpl, "scale": scale, "rot": np.asarray(Rp, float), "rotmode": rotmode,
              "circ": circ, "vol": vol, "area": area, "phase": owner, "info": info,
              "X": np.mod(np.asarray(Cp, float), L_um) * 1e-6, "box_m": L_um * 1e-6}
    return radii, owner, bodies


# [eta] of shapes without a closed form in viscosity.intrinsic_viscosity:
# cubes 3.1 (Mallavajula, Archer and Koch, Phys. Rev. E 88 (2013) 052302)
_ETA_SHAPE = {"cube": 3.1}


def dem_intrinsic(spec, solid, given=None):
    """[eta] of the filler for the particle dynamics' own stresslet of its
    particles (volume-weighted), and where it comes from: the closed forms
    (Einstein, Simha, cubes), else `given` (the analysis' dilute RVE of the
    same particles), else the sphere value. `given` may be (value, basis)."""
    w, etas = [], []
    for i in solid:
        p = spec["phases"][i]
        e = None
        if p["shape"] in ("sphere", "spheroid", "cylinder", "spherocylinder"):
            e = VI.intrinsic_viscosity(p["shape"], G.aspect_ratio(p["shape"], p["size_um"]))
        etas.append(e if e is not None else _ETA_SHAPE.get(p["shape"]))
        w.append(float(p["vf"]))
    w = np.asarray(w)
    if all(e is not None for e in etas):
        return float(np.dot(w, etas) / w.sum()), "closed form"
    if given is not None:
        v_, b_ = given if isinstance(given, (tuple, list)) else (given, "dilute RVE")
        return float(v_), str(b_)
    return 2.5, "sphere value (no closed form for this shape here)"


def _eta_closed(spec, solid):
    """Volume-weighted [eta] of the solid phases from the closed forms
    (VI.intrinsic_viscosity), or None when a phase has none."""
    etas = [VI.intrinsic_viscosity(spec["phases"][i]["shape"],
                                   G.aspect_ratio(spec["phases"][i]["shape"], spec["phases"][i]["size_um"]))
            for i in solid]
    if not solid or any(e is None for e in etas):
        return None
    w = np.array([spec["phases"][i]["vf"] for i in solid], float)
    return float(np.dot(w, etas) / w.sum())


def dem_hamaker(spec, solid, do):
    """Hamaker constant of each solid phase across the resin (J) and where it
    comes from: entered, Lifshitz from refractive indices, or a typical value."""
    from .solvers import suspension as SU
    mat = spec["matrix"]
    hks, hk_basis = [], []
    for i in solid:
        p = spec["phases"][i]
        if do["hamaker_J"] is not None:
            hks.append(float(do["hamaker_J"]))
            hk_basis.append("entered")
            continue
        a = SU.hamaker(p.get("material_id"), mat.get("material_id"), eps_f=p["props"].get("eps_r"),
                       eps_r=mat["props"].get("eps_r"), sigma_f=float(p["props"].get("sigma", 0.0) or 0.0))
        if a is None:
            a = 1.0e-20
            hk_basis.append("typical value (no optical data for this material)")
        else:
            hk_basis.append("Lifshitz, refractive indices" if a != SU.A_CONDUCTOR else "conductor across a polymer")
        hks.append(float(a))
    return hks, hk_basis


def _cell_m(spec):
    """The edge of a structure's own periodic cell (m): an image's or a particle list's x edge."""
    g = spec.get("image") or spec.get("particles_in")
    return float(g["shape"][0]) * float(g["h_um"]) * 1e-6 if g else None


def _sphere_start(spec, solid, ginfo, image_found, log):
    """Where the particle dynamics' spheres start for a structure read from an image or a particle list (5.10.2,
    option dem.from_structure): its particles where they are, as spheres of their volume-equivalent sizes, in its
    own box. (radii m, owner, centres m, box m), or None - a generated structure (its spheres pack anew, as
    validated), the option off, a film or a box that is not cubic, a phase that is not of spheres in a list, or
    fewer than 40 particles."""
    do = spec["options"]["viscosity"]["dem"]
    if not do.get("from_structure", True) or not (spec.get("image") or spec.get("particles_in")):
        return None
    why = None
    if spec.get("image"):
        found = image_found or {}
        nx, ny, nz = spec["image"]["shape"]
        L = nx * float(spec["image"]["h_um"])
        rad, own, cen = [], [], []
        for k, i in enumerate(solid):
            sep = found.get(i)
            if sep is None:
                why = f"no particles were found for {spec['phases'][i]['name']}"
                break
            rad.append(0.5 * np.asarray(sep["eqd_um"], float))
            cen.append(np.asarray(sep["centers_um"], float))
            own.append(np.full(len(sep["eqd_um"]), k, np.int64))
        if why is None and not (nx == ny == nz):
            why = f"the image is not cubic ({nx} × {ny} × {nz} voxels)"
    else:
        pin = spec["particles_in"]
        nx, ny, nz = pin["shape"]
        L = nx * float(pin["h_um"])
        parts = (ginfo or {}).get("particles") or {}
        rad, own, cen = [], [], []
        if pin.get("film") or not (nx == ny == nz):
            why = "the list's box is a film or not cubic"
        elif any(spec["phases"][i]["shape"] != "sphere" for i in solid):
            return None                    # particles of other shapes start from the structure as rigid clumps
        else:
            pha = np.asarray(parts.get("phase", []))
            for k, i in enumerate(solid):
                sel = pha == i
                rad.append(np.asarray(parts["P"], float)[sel, 0])
                cen.append(np.asarray(parts["centers"], float)[sel])
                own.append(np.full(int(sel.sum()), k, np.int64))
    if why is None:
        radii = np.concatenate(rad) if rad else np.zeros(0)
        if len(radii) < 40:
            why = f"only {len(radii)} particles (at least 40)"
    if why is not None:
        log(f"    the particle dynamics packs spheres of the structure's sizes anew: {why}")
        return None
    own = np.concatenate(own)
    X = np.mod(np.concatenate(cen), L)
    # the structure is one periodic cell: repeated k x k x k it is the same arrangement with k^3 times the
    # particles, as many as the option asks at least (fewer particles scatter more: 90 spheres +-15 %), at most 4^3
    k = int(min(4, max(1, math.ceil((float(do["n"]) / len(radii)) ** (1.0 / 3.0) - 1e-9))))
    if k > 1:
        sh = np.array([(a_, b_, c_) for a_ in range(k) for b_ in range(k) for c_ in range(k)], float) * L
        X = (X[None, :, :] + sh[:, None, :]).reshape(-1, 3)
        radii, own = np.tile(radii, k ** 3), np.tile(own, k ** 3)
        log(f"    the structure's {len(radii) // k ** 3} particles repeated {k} × {k} × {k} (its periodic cell): "
            f"{len(radii)} particles for the particle dynamics (Particles {int(do['n'])} at least)")
    return radii * 1e-6, own, X * 1e-6, k * L * 1e-6


def _dem_viscosity(spec, solid, phi, vo, log, event, prog, should_stop, viewer=None, eta_int=None, start=None,
                   spheres_at=None):
    """The relative viscosity of the particles from the particle dynamics at
    the reference shear rate (solvers/suspension.py): spheres, and rigid
    multi-sphere particles for the other shapes. eta_int: the intrinsic
    viscosity of the analysis' dilute RVE, for shapes without a closed form.
    start: the generated RVE's info - particles of other shapes then start
    where the RVE has them (_dem_from_rve) instead of being packed again.
    spheres_at: (radii m, owner, centres m, box m) - spheres that start where a structure read from an image or
    a particle list has them (_sphere_start)."""
    from .solvers import suspension as SU
    do = vo["dem"]
    rve = None
    at = {}
    if spheres_at is not None:
        radii, owner, X0, box0 = spheres_at
        bodies = None
        at = {"start_m": X0, "box_m": box0}
        phi = float(4.0 / 3.0 * math.pi * np.sum(radii ** 3) / box0 ** 3)
        log(f"    the particle dynamics starts from the structure's own {len(radii)} particles where they are, as spheres "
            f"of their volume-equivalent sizes (box {1e6 * box0:.4g} µm, φ {phi:.3f}) - no packing of its own")
    elif start is not None:
        try:
            rve = _dem_from_rve(spec, solid, start)
        except Exception as e:                                           # noqa: BLE001
            log(f"    (the RVE's particles could not be taken over: {e}; the particle dynamics packs its own)")
    if spheres_at is not None:
        pass
    elif rve is not None:
        radii, owner, bodies = rve
        phi = float(np.sum(bodies["vol"]) / bodies["box_m"] ** 3)
        log(f"    the particle dynamics starts from the RVE's own {len(radii)} particles (box {1e6 * bodies['box_m']:.4g} µm, "
            f"φ {phi:.3f}) - no second packing")
    else:
        radii, owner = _dem_radii(spec, solid, do["n"])
        bodies = _dem_bodies(spec, solid, radii, owner)
    eta_b = None
    if bodies is not None:
        bodies["intrinsic"], eta_b = dem_intrinsic(spec, solid, eta_int)
        for b_ in bodies["info"]:
            if b_["shape"] != "sphere":
                log(f"    {b_['phase']}: {b_['count']} rigid {b_['shape']} particles of {b_['spheres']} spheres each "
                    f"(multi-sphere)")
        log(f"    their own stresslet: [η] = {bodies['intrinsic']:.3g} ({eta_b})")
    hks, hk_basis = dem_hamaker(spec, solid, do)
    gd = vo["gd_ref"]
    mu_res = float(VI.matrix_flow(vo["model"], [gd])[0])
    tot = do["strain"]
    stage_name = "Viscosity · particle dynamics"
    dev = SU.device_text(do["backend"], log)
    what = (f"{len(radii)} spheres" if bodies is None else
            f"{len(radii)} particles ({sum(len(bodies['templates'][t][1]) for t in bodies['tpl'])} spheres in rigid "
            f"clumps)")
    detail = (f"{what} sheared in the resin at {gd:g} 1/s on {dev} - lubrication, contacts with "
              f"friction {do['mu_f']:g}, van der Waals")
    prog.stage(stage_name, detail, units=3.0)
    last = {"t": 0.0, "s": -1.0}

    def cb(strain, eta, its):
        now = time.time()
        if now - last["t"] >= 1.0:
            last["t"] = now
            event("stage", name=stage_name, detail=f"{detail} · strain {strain:.2f} of {tot:g}, μr {eta:.3g}",
                  progress=prog.sub(min(strain / tot, 0.999)))
        if strain >= last["s"] + 1.0:
            last["s"] = math.floor(strain)
            log(f"    strain {strain:.2f}: μr {eta:.4g} (CG {its} iterations)")
    live = _dem_slot("dem", f"Particle dynamics, {gd:g} 1/s", spec, solid, owner, viewer)
    try:
        early = _dem_rates_start(radii, owner, hks, phi, vo, do, gd, bodies, log, at=at)
    except Exception as e_:                                            # noqa: BLE001
        early = None
        log(f"    (the flow-curve runs could not be started beside it: {e_}; they follow it)")
    log(f"    particle dynamics: {what}, φ {phi:.3f}, resin {mu_res:.4g} Pa·s at {gd:g} 1/s, "
        f"roughness {do['roughness_nm']:g} nm, closest approach {do['hmin_nm']:g} nm, friction {do['mu_f']:g}, "
        f"bound layer {do['bound_nm']:g} nm, adhesion {do['adhesion_mJ_m2']:g} mJ/m², "
        f"Hamaker " + ", ".join(f"{spec['phases'][i]['name']} {a:.3g} J" for i, a in zip(solid, hks)))
    try:
        out = SU.shear_viscosity(radii, phi, mu_res, gd, roughness_m=do["roughness_nm"] * 1e-9,
                                 hmin_m=do["hmin_nm"] * 1e-9, hamaker_J=np.asarray(hks)[owner], mu_f=do["mu_f"],
                                 strain=tot, backend=do["backend"], log=log, progress=cb, should_stop=should_stop,
                                 bound_m=do["bound_nm"] * 1e-9, adhesion_J_m2=do["adhesion_mJ_m2"] * 1e-3, live=live,
                                 bodies=bodies, **at)
    except BaseException:
        _dem_rates_kill(early)                 # Stop or an error: the side-by-side runs end with it
        raise
    if live is not None:
        live.done(eta=out["eta_mean"])
    prog.end()
    anim = False
    if viewer is not None and out.get("frames_um") is not None:
        # the solver's own box for the viewer: positions and speeds of the last
        # strain it ran, the phase colours of the structure
        labs = viewer.meta.get("labels") or []
        cols = []
        for k, i in enumerate(solid):
            nm = spec["phases"][i]["name"]
            lb = next((lb_ for lb_ in labs if lb_.get("name") == nm), None)
            cols.append(lb["color"] if lb else V.PHASE_COLORS[(k + 1) % len(V.PHASE_COLORS)])
        try:
            # every sphere drawn - the members of a rigid particle with its phase
            viewer.add_particles_anim(out["anim_radii_m"] * 1e6, owner[out["anim_body"]], out["frames_um"],
                                      out["frames_speed"], out["box_um"],
                                      out["frame_strain"], [spec["phases"][i]["name"] for i in solid], cols,
                                      mu_r=out["eta_mean"])
            anim = True
        except Exception as e_:                                          # noqa: BLE001
            log(f"    (the particle animation could not be written: {e_})")
    st = np.asarray(out["strain"])
    e = np.asarray(out["eta"])
    keep = max(1, len(st) // 200)
    s0 = SU.settle_of(tot)                    # the averaging starts here (as in the solver)
    res = {"mu_r": out["eta_mean"], "se": out["eta_se"], "n": out["n"], "phi": phi, "gd": gd, "mu_resin": mu_res,
           "backend": out["backend"], "gpu_fallback": out.get("gpu_fallback"),
           "seconds": out["seconds"], "steps": out["steps"], "box_um": out["box_um"],
           "strain": st[::keep].tolist(), "eta": e[::keep].tolist(),
           "eta_lub": float(np.mean(np.asarray(out["eta_lub"])[st >= s0])),
           "eta_contact": float(np.mean(np.asarray(out["eta_contact"])[st >= s0])),
           "contacts_per_particle": float(np.mean(np.asarray(out["contacts_per_particle"])[st >= s0])),
           "settle": s0,
           # over the strain the viscosity is averaged on: a start from the RVE
           # overlaps by up to a voxel (its particles are apart voxel by voxel),
           # which the contacts push apart before that
           "max_overlap": float(np.max(np.asarray(out["max_overlap"])[st >= s0])) if np.any(st >= s0)
           else float(max(out["max_overlap"])),
           "max_overlap_start": float(out["max_overlap"][0]),
           "roughness_nm": do["roughness_nm"], "hmin_nm": do["hmin_nm"], "mu_f": do["mu_f"],
           "bound_nm": do["bound_nm"], "adhesion_mJ_m2": do["adhesion_mJ_m2"], "phi_effective": out["phi_effective"],
           "hamaker": [{"phase": spec["phases"][i]["name"], "J": a, "basis": b} for i, a, b in zip(solid, hks, hk_basis)],
           "d_um": [float(2e6 * radii[owner == k].mean()) for k in range(len(solid))],
           "counts": [int((owner == k).sum()) for k in range(len(solid))], "anim": anim,
           "spheres": int(out.get("members") or len(radii)), "rigid": bodies["info"] if bodies is not None else None,
           "intrinsic": float(out.get("intrinsic", 2.5)), "intrinsic_basis": eta_b or "Einstein (spheres)"}
    # ---- the flow curve: the same particles at other shear rates ---------
    res["rate_curve"] = None
    if do["rates"] > 0:
        res["rate_curve"], res["rate_note"] = _dem_rates(radii, owner, hks, phi, vo, do, mu_res, gd, res, log, event,
                                                         prog, should_stop, bodies=bodies, early=early, at=at)
    if at:
        res["from_structure"] = {"n": int(len(radii)), "box_um": float(1e6 * at["box_m"]),
                                 "repeat": int(round((float(at["box_m"]) / float(_cell_m(spec))) if _cell_m(spec) else 1))}
    log(f"    particle dynamics: μr {res['mu_r']:.4g} ± {res['se']:.2g} (strain {s0:g}-{tot:g}; lubrication "
        f"{res['eta_lub']:.3g}, contacts {res['eta_contact']:.3g}; {res['contacts_per_particle']:.2f} contacts per particle; "
        f"{out['backend']}, {out['seconds']:.0f} s)")
    return res


def dem_direct(spec, need):
    """Viscosity alone, of particles (no shells, no bubbles) above 35 vol%:
    the particle dynamics gives the answer and packs its own particles, so
    no voxel RVE is needed at all - unless its resin flow is asked for."""
    vo = spec["options"]["viscosity"]
    if set(need) != {"viscosity"} or not vo["dem"]["on"] or vo["rve_with_dem"]:
        return False
    if spec.get("particles_in") or spec.get("image"):
        return False                       # the structure is given: its particles are the ones to shear
    # a phase set to 0 % takes no part (it stays in the form, but has no particles)
    solid = [ph for ph in spec["phases"] if not ph["void"] and ph["shape"] not in G.NON_PARTICLE and ph["vf"] > 0]
    if not solid or any((ph["void"] or ph.get("shell")) and ph["vf"] > 0 for ph in spec["phases"]):
        return False
    return float(sum(ph["vf"] for ph in solid)) > 0.35


def _dem_direct_run(spec, opts, gen_phases, table, out_dir, log, event, prog, should_stop):
    """The viscosity without a voxel RVE: the composition from the recipe,
    the maximum packing of the size distribution, the particle dynamics with
    its animation written as the run's view. Returns the first-realisation
    results and the realisation record."""
    import types
    vo = opts["viscosity"]
    # the phases with particles (a phase set to 0 % has none; it would otherwise
    # get the one particle every phase is given, or forty when its are the largest)
    solid = [i for i, ph in enumerate(spec["phases"]) if not ph["void"] and ph["shape"] not in G.NON_PARTICLE and ph["vf"] > 0]
    phi = float(sum(spec["phases"][i]["vf"] for i in solid))
    sph = all(spec["phases"][i]["shape"] == "sphere" for i in solid)
    why = f"{'spheres' if sph else 'particles'} at {100 * phi:.0f} vol%"
    prog.stage("Viscosity · no voxel RVE needed", f"the particle dynamics gives the answer ({why}) and packs its own "
               f"{'spheres' if sph else 'particles'}", units=0.5)
    prog.end()
    vf = [0.0] * len(table)
    for k, t in enumerate(table):
        if t["kind"] == "core":
            vf[k] = float(spec["phases"][t["phase"]]["vf"])
    vf[0] = max(0.0, 1.0 - sum(vf))
    rinfo = {"seed": spec["rve"]["seed"], "route": "particle dynamics only - no voxel RVE", "seconds": 0.0,
             "contact_pairs": {}, "contacts_mode": None, "contacts_removed": 0, "contact_faces": 0, "touching_pairs": 0,
             "voxel_conflicts": 0, "shrunk": None, "pack_scale": None, "phases": [], "vf_labels": vf,
             "interface_area_ratio": {}}
    res = {"viscosity": {"skipped": f"the particle dynamics gives the answer ({why}); no voxel RVE was generated",
                         "touching_pairs": 0}}
    prog.stage("Viscosity · maximum packing fraction", "random close packing of these particles", units=1.0)
    vx = dict(max_packing([dict(gen_phases[i], void=False) for i in solid], vo, log, should_stop))
    prog.end()
    vx["eta"], vx["eta_basis"] = dem_intrinsic(spec, solid)
    if vx["eta_basis"] != "closed form" and vo["dilute_rve"]:
        # another shape: [eta] from a dilute RVE of the same particles, as with an RVE
        prog.stage("Viscosity · intrinsic viscosity", "dilute RVE of the same particles", units=1.0)
        try:
            import numba
            vw = int(numba.get_num_threads())
        except Exception:                                                # noqa: BLE001
            vw = -1
        try:
            vx["eta"], vx["dilute"] = _dilute_eta([gen_phases[i] for i in solid], log, should_stop, vw)
            vx["eta_basis"] = "dilute RVE"
        except InterruptedError:
            raise
        except Exception as e:                                           # noqa: BLE001
            log(f"    dilute RVE failed ({e}); [η] = {vx['eta']:.3g} is used")
        prog.end()
    res["viscosity_extra"] = vx
    # the animation is the run's view: the player reads it from there
    vdir = os.path.join(out_dir, "view")
    os.makedirs(vdir, exist_ok=True)
    labs = [{"name": t["name"], "color": c} for t, c in zip(table, V.region_colors(table))]
    dv = types.SimpleNamespace(dir=vdir, meta={"labels": labs, "built": time.time()})
    dv.add_particles_anim = lambda *a, **k: V.ViewWriter.add_particles_anim(dv, *a, **k)
    try:
        res["viscosity_dem"] = _dem_viscosity(spec, solid, phi, vo, log, event, prog, should_stop, dv,
                                              eta_int=(vx["eta"], vx["eta_basis"]))
    except InterruptedError:
        raise
    except Exception as e:                                               # noqa: BLE001
        prog.end()
        res["viscosity_dem"] = {"error": f"the particle dynamics failed: {e}"}
        log(f"    particle dynamics not run: {e}")
    if dv.meta.get("dem"):
        _dump(os.path.join(vdir, "meta.json"), {"dem": dv.meta["dem"], "labels": labs, "built": dv.meta["built"]})
    return res, rinfo


def _dem_child(spec, solid, phi, vo, labels, want_anim, q, stop, live_dir=None, eta_int=None, start=None,
               spheres_at=None):
    """The particle dynamics in a process of its own (see _DemProcess): log
    lines, stage lines and the result go back through the queue; the live
    frames go to the run's live folder as here."""
    _LIVE["dir"] = live_dir
    try:
        def log(*a):
            q.put(("log", " ".join(str(x) for x in a)))

        def event(kind, **p):
            if kind == "stage":
                q.put(("stage", p.get("name"), p.get("detail"), p.get("progress")))

        class _Collect:                      # stands in for the viewer: keeps the animation
            def __init__(self):
                self.meta = {"labels": labels or []}
                self.anim = None

            def add_particles_anim(self, *a, **k):
                self.anim = (a, k)
        col = _Collect() if want_anim else None
        prog = Progress(event, 3.0 + float(vo["dem"]["rates"] or 0))
        res = _dem_viscosity(spec, solid, phi, vo, log, event, prog, stop.is_set, col, eta_int=eta_int, start=start,
                             spheres_at=spheres_at)
        q.put(("done", res, col.anim if col is not None else None))
    except InterruptedError:
        q.put(("stopped",))
    except BaseException as e:                                          # noqa: BLE001
        q.put(("error", f"{type(e).__name__}: {e}"))


_LIVE_DEM = set()                       # particle-dynamics processes not yet collected
_LIVE = {"dir": None}                   # the live/ folder of the run going on in this process


class _DemProcess:
    """The particle dynamics running on the GPU in its own process while this
    process solves the RVE flow (FANS: its GPU worker where one runs, else the
    CPU cores)."""

    def __init__(self, spec, solid, phi, vo, viewer, log, eta_int=None, start=None, spheres_at=None):
        import multiprocessing as mp
        ctx = mp.get_context("spawn")
        self.q = ctx.Queue()
        self.stop = ctx.Event()
        self.log = log
        self.latest = None                   # (stage name, detail, fraction of its own work)
        self.result = None
        self.t_said = 0.0
        labels = viewer.meta.get("labels") if viewer is not None else None
        self.p = ctx.Process(target=_dem_child, args=(spec, solid, phi, vo, labels, viewer is not None, self.q,
                                                      self.stop, _LIVE["dir"], eta_int, start, spheres_at),
                             daemon=True)
        self.p.start()
        _LIVE_DEM.add(self)

    def _take(self, m):
        if m[0] == "log":
            self.log(m[1])
        elif m[0] == "stage":
            self.latest = m[1:]
        else:
            self.result = m

    def poll(self):
        """Takes what the process has sent; True once it has finished."""
        import queue
        while self.result is None:
            try:
                self._take(self.q.get_nowait())
            except queue.Empty:
                break
        return self.result is not None

    def status(self):
        """One line on the particle dynamics for the flow solve's stage line, at
        most once a second (None in between)."""
        now = time.time()
        if self.latest is None or now - self.t_said < 1.0:
            return None
        self.t_said = now
        name, detail, _ = self.latest
        return f"{name.split('·', 1)[-1].strip()}: {detail}"

    def cancel(self):
        self.stop.set()
        self.p.join(timeout=15)
        if self.p.is_alive():
            self.p.terminate()
            self.p.join(timeout=5)
        _LIVE_DEM.discard(self)

    def wait(self, viewer, prog, event, should_stop, units):
        """The result, once the process has finished: a stage of its own for
        what is left after the flow solve."""
        import queue
        name = "Viscosity · particle dynamics (started with the flow solve)"
        self.poll()
        prog.stage(name, (self.latest[1] if self.latest else "finishing") if self.result is None
                   else "finished during the flow solve", units=units)
        while self.result is None:
            if should_stop is not None and should_stop():
                self.cancel()
                raise InterruptedError
            try:
                self._take(self.q.get(timeout=0.5))
            except queue.Empty:
                if not self.p.is_alive() and not self.poll():
                    self.result = ("error", f"its process ended unexpectedly (exit code {self.p.exitcode})")
            if self.result is None and self.latest and time.time() - self.t_said >= 1.0:
                self.t_said = time.time()
                event("stage", name=name, detail=f"{self.latest[0].split('·', 1)[-1].strip()}: {self.latest[1]}",
                      progress=prog.sub(self.latest[2] or 0.0))
        self.p.join(timeout=60)
        _LIVE_DEM.discard(self)
        prog.end()
        if self.result[0] == "stopped":
            raise InterruptedError
        if self.result[0] == "error":
            raise RuntimeError(self.result[1])
        res, anim = self.result[1], self.result[2]
        res["anim"] = False
        if anim is not None and viewer is not None:
            viewer.add_particles_anim(*anim[0], **anim[1])
            res["anim"] = True
        return res


def size_table(eqd):
    """Measured diameters (µm) as the table a form takes for a measured size distribution: logarithmic bins (6 to
    30, about 2 n^(1/3)), their mid diameters and counts, by number; None where they hardly differ or are fewer
    than 3 (one size)."""
    eqd = np.asarray(eqd, float)
    if len(eqd) < 3 or eqd.max() <= 1.02 * eqd.min():
        return None
    nb = int(min(30, max(6, round(2.0 * len(eqd) ** (1.0 / 3.0)))))
    edges = np.geomspace(eqd.min() / 1.0001, eqd.max() * 1.0001, nb + 1)
    cnt = np.histogram(eqd, edges)[0].astype(float)
    return {"type": "table", "d": np.sqrt(edges[1:] * edges[:-1]).tolist(), "v": cnt.tolist(), "basis": "number",
            "form": "differential"}


def sizes_as_table(eqd, where="particles"):
    """Measured diameters as a number distribution for a phase of spheres: (dist, size_um), the size_table read
    through spec._size_distribution, whose size is the number mean; one size where they hardly differ."""
    eqd = np.asarray(eqd, float)
    t = size_table(eqd)
    if t is None:
        return {"type": "mono"}, {"d": float(eqd.mean())}
    return S._size_distribution(t, {"d": float(eqd.mean())}, "um", where)


def _write_image_particle_files(out_dir, table, ginfo, h_um, shape, log):
    """particles.csv of a structure read from an image: the particles separated so far (viscosity, grain analysis),
    in the conventions of a generated structure's particle files (grains.write_image_particles)."""
    seps = (ginfo or {}).get("_separated") or {}
    if not seps:
        return None
    from . import grains as GR
    try:
        by_phase = {table[li]["phase"]: sp for li, sp in seps.items() if sp is not None and sp.get("n")}
        names = {table[li]["phase"]: table[li]["name"] for li in seps}
        files = GR.write_image_particles(out_dir, names, by_phase, h_um, shape)
        log(f"    particles.csv: {sum(int(sp['n']) for sp in by_phase.values())} particles found in the image, as "
            f"Structure - List (CSV) reads them")
        return files
    except Exception as e:                                               # noqa: BLE001
        log(f"    (particles.csv of the image could not be written: {e})")
        return None


def _image_particles(spec, labels, table, h_um, log, store=None):
    """The viscosity analysis of a structure read from an image (5.10.2): the particles of every solid phase,
    separated by a periodic watershed (grains.separate), become a phase of spheres with their measured
    volume-equivalent sizes - a measured number distribution - at the image's content. Returns (spec for the
    viscosity, {phase index: what was found}). The particle dynamics packs these spheres anew (as it does for
    spheres of a generated RVE); the voxel flow solve takes the image itself."""
    import copy
    from . import grains as GR
    sv = copy.deepcopy(spec)
    found = {}
    for li, t in enumerate(table):
        if t["kind"] != "core":
            continue
        i = t["phase"]
        ph = spec["phases"][i]
        if ph["void"] or float(ph["vf"]) <= 0:
            continue
        sep = (store or {}).get(li)
        if sep is None:
            sep = GR.separate(np.asarray(labels) == li, h_um)
            if store is not None:
                store[li] = sep                     # the grain analysis takes them too
        if sep["n"] == 0:
            continue
        eqd = np.asarray(sep["eqd_um"], float)
        mean = float(eqd.mean())
        q = sv["phases"][i]
        q.update(shape="sphere", shell=None)
        q["dist"], q["size_um"] = sizes_as_table(eqd, ph["name"])
        vw = np.asarray(sep["vol_um3"], float)
        found[int(i)] = {"name": ph["name"], "n_particles": int(sep["n"]), "eqd_um_mean": mean,
                         "eqd_um_d10_d50_d90_volume": [float(np.interp(p, np.cumsum(vw[np.argsort(eqd)]) / vw.sum(),
                                                                       np.sort(eqd))) for p in (0.1, 0.5, 0.9)],
                         "circ_um_mean": float(np.mean(sep["circ_um"])), "vf": float(ph["vf"]),
                         "seconds": float(sep["seconds"]), "specks": int(sep.get("specks", 0)),
                         "method": "marker watershed of the distance to the surface, periodic"}
        log(f"    {ph['name']}: {sep['n']} particles separated in the image (periodic watershed), volume-equivalent "
            f"diameters D10 / D50 / D90 {' / '.join(f'{x:.3g}' for x in found[int(i)]['eqd_um_d10_d50_d90_volume'])} µm "
            f"by volume ({sep['seconds']:.1f} s): the particle dynamics and the models take them as spheres of these sizes")
    return sv, found


def _dem_start(ginfo):
    """What the particle dynamics needs of a generated RVE (picklable for its
    own process): the particle list, the polyhedron planes, the box."""
    if not ginfo or not ginfo.get("particles"):
        return None
    return {k: ginfo.get(k) for k in ("particles", "planes", "poly_meta", "L_um", "film")}


def _dem_slot(slot, name, spec, solid, owner, viewer):
    """The live-view slot of a particle-dynamics run (None without a live
    folder): the phase names, colours and the phase of every sphere."""
    if not _LIVE["dir"]:
        return None
    nph = int(np.max(owner)) + 1 if len(owner) else 1
    names = [f"Filler {k + 1}" for k in range(nph)]
    if solid is not None:
        names = [spec["phases"][i]["name"] for i in solid]
    labs = (viewer.meta.get("labels") or []) if viewer is not None else []
    colors = []
    for k, nm in enumerate(names):
        lb = next((x for x in labs if x.get("name") == nm), None)
        colors.append(lb["color"] if lb else V.PHASE_COLORS[(k + 1) % len(V.PHASE_COLORS)])
    if solid is None and _LIVE.get("dem_info"):
        names, colors = _LIVE["dem_info"]                # the further rates: as the first run
    elif solid is not None:
        _LIVE["dem_info"] = (names, colors)
    s = LV.Slot(_LIVE["dir"], slot, name, kind="particles")
    s.static_info = {"names": names, "colors": colors, "phase": np.asarray(owner, np.uint8)}
    return s


def _dem_rate_plan(radii, hks, vo, do, gd_ref):
    """The further shear rates of the flow curve, or (None, note) when the
    attraction stays below 1 % of the viscous force over the whole range."""
    a = float(np.median(radii))
    rs = 0.5 * a
    f_att = max(hks) * rs / (6.0 * (do["hmin_nm"] * 1e-9) ** 2) + 2.0 * math.pi * do["adhesion_mJ_m2"] * 1e-3 * rs
    lo, hi = vo["gd_min"], vo["gd_max"]
    f_visc = 6.0 * math.pi * float(VI.matrix_flow(vo["model"], [lo])[0]) * a * a * lo
    if f_att < 0.01 * f_visc:
        return None, (f"the attraction stays below 1 % of the viscous force down to {lo:g} 1/s: the relative "
                      f"viscosity does not depend on the shear rate")
    rates = np.logspace(math.log10(lo), math.log10(hi), do["rates"])
    return [float(g) for g in rates if abs(math.log10(g / gd_ref)) > 0.15], None


def _dem_rate_worker(kw):
    """One flow-curve run in a worker process (the CPU, its share of the cores)."""
    os.environ["MPSIM_TI_THREADS"] = str(kw.pop("threads"))
    from .solvers import suspension as SU
    SU.init_backend("cpu")
    out = SU.shear_viscosity(**kw)
    return {"eta_mean": float(out["eta_mean"]), "eta_se": float(out["eta_se"]), "seconds": float(out["seconds"])}


def _dem_rates_start(radii, owner, hks, phi, vo, do, gd_ref, bodies, log, at=None):
    """Starts the flow-curve runs beside the reference run when the particle
    dynamics runs on the CPU: kernels on a few hundred particles keep only a
    few cores busy, so the runs at further rates go side by side in worker
    processes, each with its share of the cores. None on a GPU (one device:
    the runs follow each other) or without further rates."""
    if do["rates"] <= 0:
        return None
    from .solvers import suspension as SU
    if do["backend"] != "cpu" and SU.cuda_device_count() > 0:
        return None
    rates, _ = _dem_rate_plan(radii, hks, vo, do, gd_ref)
    if not rates:
        return None
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    try:
        cores = int(os.environ.get("MPSIM_JOB_CORES") or os.environ.get("NUMBA_NUM_THREADS") or 0) or (os.cpu_count() or 2)
    except ValueError:
        cores = os.cpu_count() or 2
    # as many at once as the free memory holds beside the reference run: a
    # process is Taichi's runtime and about 2 GB per 100 000 spheres
    n_sph = len(radii) if bodies is None else int(sum(len(bodies["templates"][t][1]) for t in bodies["tpl"]))
    per_gb = 0.4 + 2.0 * n_sph / 1e5
    try:
        import psutil
        fit = int(0.9 * psutil.virtual_memory().available / 2 ** 30 / per_gb) - 1
    except Exception:                                                  # noqa: BLE001
        fit = len(rates)
    workers = min(len(rates), fit)
    if workers < 1:
        log(f"    flow curve: the free memory holds no further run beside this one ({per_gb:.1f} GB each): "
            f"the runs follow it")
        return None
    share = max(1, cores // (workers + 1))
    ex = ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"))
    futs = {}
    for g in rates:
        mu_g = float(VI.matrix_flow(vo["model"], [g])[0])
        kw = dict(radii_m=np.asarray(radii, float), phi=phi, mu_resin=mu_g, gd=g, roughness_m=do["roughness_nm"] * 1e-9,
                  hmin_m=do["hmin_nm"] * 1e-9, hamaker_J=np.asarray(hks)[owner], mu_f=do["mu_f"], strain=do["strain"],
                  backend="cpu", bound_m=do["bound_nm"] * 1e-9, adhesion_J_m2=do["adhesion_mJ_m2"] * 1e-3,
                  frames=0.0, bodies=bodies, threads=share, **(at or {}))
        futs[g] = ex.submit(_dem_rate_worker, kw)
    log(f"    flow curve: {len(rates)} further shear rates started beside it"
        + (f", {workers} at a time (memory, {per_gb:.1f} GB each)" if workers < len(rates) else "")
        + f", {share} core(s) each")
    return {"ex": ex, "futs": futs}


def _dem_rates_kill(early):
    """Ends the side-by-side flow-curve runs at once (Stop, an error)."""
    if early is None:
        return
    for p_ in list((getattr(early["ex"], "_processes", None) or {}).values()):
        try:
            p_.terminate()
        except Exception:                                              # noqa: BLE001
            pass
    early["ex"].shutdown(wait=False, cancel_futures=True)


def _dem_rates(radii, owner, hks, phi, vo, do, mu_ref, gd_ref, res_ref, log, event, prog, should_stop, bodies=None,
               early=None, at=None):
    """The particle dynamics at further shear rates, log-spaced over the
    flow curve's range, with the resin's viscosity at each rate. Returns the
    curve {gd, mu_r, se} (the reference rate included) and a note; None when
    the attraction stays below 1 % of the viscous force over the whole range
    - the relative viscosity then does not depend on the rate."""
    from .solvers import suspension as SU
    rates, note = _dem_rate_plan(radii, hks, vo, do, gd_ref)
    if rates is None:
        log(f"    flow curve: {note}")
        return None, note
    pts = [(gd_ref, res_ref["mu_r"], res_ref["se"])]
    stage = "Viscosity · particle dynamics, flow curve"
    if early is not None:
        # the runs started beside the reference run: wait for them
        prog.stage(stage, f"{len(rates)} further shear rates, run side by side", units=float(len(rates)))
        from concurrent.futures import wait, FIRST_COMPLETED
        ex, futs = early["ex"], early["futs"]
        try:
            pending = set(futs.values())
            while pending:
                done, pending = wait(pending, timeout=1.0, return_when=FIRST_COMPLETED)
                if should_stop is not None and should_stop():
                    _dem_rates_kill(early)
                    raise InterruptedError
                event("stage", name=stage, detail=f"{len(futs) - len(pending)} of {len(futs)} shear rates done",
                      progress=prog.sub((len(futs) - len(pending)) / max(len(futs), 1)))
            for g, f_ in futs.items():
                out = f_.result()                     # a worker's error is raised here
                mu_g = float(VI.matrix_flow(vo["model"], [g])[0])
                pts.append((g, out["eta_mean"], out["eta_se"]))
                log(f"    flow curve: {g:.3g} 1/s, resin {mu_g:.4g} Pa·s -> μr {out['eta_mean']:.4g} ± "
                    f"{out['eta_se']:.2g} ({out['seconds']:.0f} s, side by side)")
        except BaseException:
            _dem_rates_kill(early)
            raise
        ex.shutdown(wait=False)
        prog.end()
        pts.sort()
        return ({"gd": [p[0] for p in pts], "mu_r": [p[1] for p in pts], "se": [p[2] for p in pts]},
                f"{len(pts)} shear rates from {pts[0][0]:.3g} to {pts[-1][0]:.3g} 1/s")
    prog.stage(stage, f"{len(rates)} further shear rates, {len(radii)} {'spheres' if bodies is None else 'particles'} "
               f"each, on {SU.device_text(do['backend'])}", units=float(len(rates)))
    for k, g in enumerate(rates):
        mu_g = float(VI.matrix_flow(vo["model"], [g])[0])
        last = {"t": 0.0}

        def cb(strain, eta, its, k=k, g=g):
            now = time.time()
            if now - last["t"] >= 1.0:
                last["t"] = now
                event("stage", name=stage, detail=f"{g:.3g} 1/s ({k + 1} of {len(rates)}) · strain {strain:.2f}, μr {eta:.3g}",
                      progress=prog.sub((k + min(strain / do["strain"], 0.999)) / len(rates)))
        live = _dem_slot(f"dem_rate{k + 1}", f"Particle dynamics, {g:.3g} 1/s", None, None, owner, None)
        out = SU.shear_viscosity(radii, phi, mu_g, g, roughness_m=do["roughness_nm"] * 1e-9,
                                 hmin_m=do["hmin_nm"] * 1e-9, hamaker_J=np.asarray(hks)[owner], mu_f=do["mu_f"],
                                 strain=do["strain"], backend=do["backend"], progress=cb, should_stop=should_stop,
                                 bound_m=do["bound_nm"] * 1e-9, adhesion_J_m2=do["adhesion_mJ_m2"] * 1e-3, frames=0.0,
                                 live=live, bodies=bodies, **(at or {}))
        if live is not None:
            live.done(eta=out["eta_mean"])
        pts.append((g, out["eta_mean"], out["eta_se"]))
        log(f"    flow curve: {g:.3g} 1/s, resin {mu_g:.4g} Pa·s -> μr {out['eta_mean']:.4g} ± {out['eta_se']:.2g} "
            f"({out['seconds']:.0f} s)")
    prog.end()
    pts.sort()
    return ({"gd": [p[0] for p in pts], "mu_r": [p[1] for p in pts], "se": [p[2] for p in pts]},
            f"{len(pts)} shear rates from {pts[0][0]:.3g} to {pts[-1][0]:.3g} 1/s")


def _mu_r_at(curve, gd, fallback):
    """The relative viscosity of a particle-dynamics rate curve at the shear
    rates gd: linear in log-log between its points, flat beyond its ends."""
    if not curve:
        return fallback
    lg = np.log(np.asarray(curve["gd"], float))
    lm = np.log(np.asarray(curve["mu_r"], float))
    return np.exp(np.interp(np.log(np.maximum(np.asarray(gd, float), 1e-12)), lg, lm))


def _via_stress_entry(vo, cte, fig_dir, checks, log):
    """The via's thermal stress (solvers/via_stress.py, 5.8.0): the wall's thickness, throwing power and sweep of
    the electrical via; the core this composite (stiffness and expansion of the cte analysis), entered, copper or
    empty."""
    so = vo["stress"]
    lib = M.library_by_id()
    cu = ((lib.get(vo["wall_material"]) or lib.get("cu") or {}).get("props") or {})
    wall = (so["wall_E"] or float(cu.get("E") or 120.0),
            so["wall_nu"] if so["wall_nu"] is not None else float(cu.get("nu") or 0.34),
            so["wall_alpha"] if so["wall_alpha"] is not None else float(cu.get("alpha") or 16.5))
    fill = None
    if so["core"] == "rve":
        if not cte:
            raise ValueError("the via's thermal stress with this composite as the core needs the elasticity and CTE analysis")
        k = cte["constants"]
        fill = (float(k["E_hill"]), float(k["nu_hill"]), float(cte["alpha_vol"]))
    elif so["core"] == "value":
        fill = (so["core_E"], so["core_nu"], so["core_alpha"])
    elif so["core"] == "cu":
        fill = wall
    png = os.path.join(fig_dir, "via_stress_map.png") if fig_dir else None
    st = VST.analyse(so, 0.5 * vo["hole_d_um"], 1000.0 * vo["length_mm"], vo["plating_um"], vo["throw"], vo["sweep_um"],
                     fill, wall, log=log, map_png=png)
    st["core_kind"] = so["core"]
    dev = st["lame_dev"]
    checks.append({"id": "via_stress_lame", "group": "Through via",
                   "label": "Thermal stress: mid-height against the concentric-cylinder solution (Lamé)",
                   "value": dev, "target": 0.01, "unit": "rel", "status": "pass" if dev <= 0.01 else "warn",
                   "note": "the substrate's radial stress at the interface, half way along the via, where the via is far "
                           "from its ends (generalized plane strain)"})
    return st


def _via_entry(spec, vo, el, checks, log, cte=None, fig_dir=None, stress=True):
    """The through via filled with this composite (solvers/via.py, 5.7.0): its fill conducts as the RVE does
    along z (the via's axis), or as the value entered; the wall is the library's (copper) or a value."""
    lib = M.library_by_id()
    s_wall = float(vo["wall_sigma"] or ((lib.get(vo["wall_material"]) or {}).get("props") or {}).get("sigma") or 5.96e7)
    if vo["fill"] == "value":
        s_fill = float(vo["fill_sigma"] or 0.0)
    else:
        d_ = el.get("diag") or [el.get("iso")] * 3
        s_fill = float(d_[2] if d_[2] is not None and np.isfinite(d_[2]) else el.get("iso") or 0.0)
    out = VIA.analyse(vo, max(s_fill, 0.0), s_wall, log=log)
    # the same via with each layout of return vias (5.8.0): Z0 and the S-parameters set by the layout
    lays = {}
    for lay, (txt, pos) in VIA.LAYOUTS.items():
        w = out if lay == vo["returns"] else VIA.analyse(dict(vo, returns=lay, sweep_um=[]), max(s_fill, 0.0), s_wall,
                                                         log=lambda *a: None)
        f_ = np.asarray(w["freq_hz"])
        s21 = np.asarray(w["S21_dB"])
        hi = f_ >= 1e9
        k_min = int(np.argmin(np.where(hi, s21, np.inf)))
        lays[lay] = {"text": txt, "n_returns": len(pos), "Z0_ohm": w["Z0_lossless_ohm"], "C_pF_m": w["C_pF_m"],
                     "L_ext_nH_m": w["L_ext_nH_m"], "S21_ref_dB": w["at_ref"]["S21_dB"], "S11_ref_dB": w["at_ref"]["S11_dB"],
                     "S21_max_dB": float(s21[-1]), "S11_max_dB": float(w["S11_dB"][-1]), "S21_low_dB": float(s21[k_min]),
                     "f_S21_low_GHz": float(f_[k_min] / 1e9), "L_loop_pH": w["at_ref"]["L_loop_pH"]}
    out["layouts"] = lays
    res = out["multipole_residual_V"]
    checks.append({"id": "via_cs", "group": "Through via",
                   "label": "Cross-section: the via surfaces at their potentials (multipole solution)",
                   "value": res, "target": 1e-4, "unit": "V", "status": "pass" if res <= 1e-4 else "warn",
                   "note": "largest deviation of the surface potentials from 1 V (signal) and 0 V (returns)"})
    if out["fill_share_dc"] < 0.01 and vo["fill"] == "rve":
        checks.append({"id": "via_fill", "group": "Through via", "label": "The fill carries part of the DC current",
                       "value": out["fill_share_dc"], "target": 0.01, "unit": "", "status": "warn",
                       "note": "less than 1 % of the current flows through the fill: the wall decides the via's "
                               "resistance (a thicker wall or a fill below its percolation threshold)"})
    if (vo.get("stress") or {}).get("on") and stress:
        # (not in the provisional results: the core's stiffness may still be missing, and the FEM is solved once)
        try:
            out["stress"] = _via_stress_entry(vo, cte, fig_dir, checks, log)
        except Exception as e:  # noqa: BLE001
            log(f"   via thermal stress failed: {e}")
            checks.append({"id": "via_stress", "group": "Through via", "label": "Thermal stress of the via",
                           "value": 0, "target": 1, "unit": "", "status": "fail", "note": str(e)})
    return out


def _viscosity_entry(spec, opts, table, realisations, results_first, mus, checks):
    """The viscosity section of the result: the RVE value, the closed forms,
    Krieger-Dougherty with the jammed phi_m, the best estimate, the flow curve
    of the compound, underfill filling and settling."""
    vo = opts["viscosity"]
    v0 = results_first["viscosity"]
    rve_skipped = v0.get("skipped")          # the particle dynamics gave the answer
    vx = results_first.get("viscosity_extra") or {}
    vf = realisations[0]["vf_labels"]
    phi = float(sum(v for v, t in zip(vf, table) if t["kind"] in ("core", "shell") and float(t["props"]["E"]) > 0))
    bubbles = float(sum(v for v, t in zip(vf, table) if float(t["props"]["E"]) <= 0 and t["kind"] != "matrix"))
    mu_r = float(np.mean(mus)) if mus else v0.get("mu_r")
    ci = None
    if len(mus) >= 2:
        _, _, c = _mean_ci([[m] for m in mus])
        ci = float(c[0])
    phi_m = float(vx.get("phi_m", vo["phi_m"]))
    eta = float(vx.get("eta", 2.5))
    kd = float(VI.krieger_dougherty(phi, phi_m, eta))
    dem = results_first.get("viscosity_dem")
    dem_ok = bool(dem) and not dem.get("error")
    if phi >= 0.97 * phi_m:
        if dem_ok:
            # the RVE holds these particles at phi: a jammed packing estimate
            # below it is too low (platelets and other clumps creep toward
            # jamming and stop at the step limit), and the particle dynamics
            # has the value Krieger-Dougherty cannot give here
            lower = bool((vx.get("jamming") or {}).get("step_limited"))
            checks.append({"id": "visc_phim", "group": "Viscosity", "label": "Filler fraction below the maximum packing fraction",
                           "value": phi, "target": phi_m, "unit": "", "status": "warn",
                           "note": f"The maximum packing fraction of the jammed packing, {phi_m:.3f}"
                                   + (" (a lower estimate: its step limit was reached)" if lower else "")
                                   + f", is not above the filler fraction {phi:.3f} the RVE holds: Krieger-Dougherty is "
                                     "not defined here. The particle dynamics gives the viscosity."})
        else:
            checks.append({"id": "visc_phim", "group": "Viscosity", "label": "Filler fraction below the maximum packing fraction",
                           "value": phi, "target": phi_m, "unit": "", "status": "fail",
                           "note": "At or above φm the compound does not flow (jammed paste); Krieger-Dougherty diverges"})
    # the same curve for frictional (or frictionless) particles, as a range
    phi_m_alt = (float(vx.get("phi_m_rcp", phi_m)) if vx.get("friction") else phi_m * VI.FRICTION_FACTOR)
    kd_alt = float(VI.krieger_dougherty(phi, phi_m_alt, eta)) if phi < 0.995 * phi_m_alt else None
    mp = float(VI.maron_pierce(phi, phi_m))
    touching = int(v0.get("touching_pairs") or 0)
    resolved = phi <= 0.35 and touching == 0
    if resolved and mu_r is not None:
        best, basis = mu_r, "RVE flow solve"
    elif dem_ok:
        best, basis = float(dem["mu_r"]), "particle dynamics"
    else:
        best, basis = kd, "Krieger-Dougherty with the jammed packing fraction"
    phis = np.linspace(0.0, 0.97 * phi_m, 60)
    curve = {"phi": phis.tolist(), "kd": VI.krieger_dougherty(phis, phi_m, eta).tolist(),
             "kd_alt": [float(VI.krieger_dougherty(p, phi_m_alt, eta)) if p < 0.97 * phi_m_alt else None for p in phis],
             "mp": VI.maron_pierce(phis, phi_m).tolist(), "hs": [VI.hs_lower(p) for p in phis],
             "batchelor": [VI.batchelor(p) for p in phis], "einstein": [VI.einstein(p) for p in phis]}
    gd = np.logspace(math.log10(vo["gd_min"]), math.log10(vo["gd_max"]), 40)
    mu_m = VI.matrix_flow(vo["model"], gd)
    # where the particle dynamics is the best estimate and ran at several
    # rates, the relative viscosity follows the rate along the curve
    rc = dem.get("rate_curve") if (dem_ok and basis == "particle dynamics") else None
    mu_s, _ = VI.suspension_flow(vo["model"], _mu_r_at(rc, gd, best), phi, gd, vo["yield_Pa"])
    _, A = VI.suspension_flow(vo["model"], best, phi, [vo["gd_ref"]], vo["yield_Pa"])
    mu_m_ref = float(VI.matrix_flow(vo["model"], [vo["gd_ref"]])[0])
    mu_s_ref = float(VI.suspension_flow(vo["model"], best, phi, [vo["gd_ref"]], vo["yield_Pa"])[0][0])
    uf = vo["underfill"]
    t_resin = VI.underfill_time(mu_m_ref, uf["length_mm"] * 1e-3, uf["gap_um"] * 1e-6, uf["gamma_mN_m"] * 1e-3,
                                uf["theta_deg"])
    t_comp = VI.underfill_time(mu_s_ref, uf["length_mm"] * 1e-3, uf["gap_um"] * 1e-6, uf["gamma_mN_m"] * 1e-3,
                               uf["theta_deg"])
    settle = []
    for i, ph in enumerate(spec["phases"]):
        if ph["void"] or ph["shape"] in G.NON_PARTICLE:
            continue
        st = G.phase_size_stats(ph["shape"], ph["size_um"], ph.get("dist"), ph.get("dists"), ph.get("size_basis"))
        d = float(st.get("eqd_median") or st.get("eqd_max") or st.get("min_dim_p10") or 1.0)
        s_ = VI.settling(d * 1e-6, float(ph["props"]["rho"]) * 1000.0, vo["density_resin"], mu_m_ref, phi,
                         vo["settle_min"] * 60.0)
        settle.append({"name": ph["name"], "d_um": d, "rho": float(ph["props"]["rho"]), **s_})
    entry = {"title": "Viscosity and flowability", "phi": phi, "bubbles": bubbles, "mu_r_rve": mu_r, "ci95": ci,
             "seeds": mus, "shear": v0.get("shear"), "extension": v0.get("extension"), "stats": v0.get("stats") or {},
             "rve_skipped": rve_skipped,
             "touching_pairs": touching, "phi_m": phi_m, "phi_m_basis": vx.get("phi_m_basis", "entered"),
             "phi_m_rcp": vx.get("phi_m_rcp", phi_m), "friction": bool(vx.get("friction")),
             "phi_m_alt": phi_m_alt, "kd_alt": kd_alt, "farr_groot": vx.get("farr_groot"),
             "desmond_weeks": vx.get("desmond_weeks"),
             "jamming": vx.get("jamming"), "eta": eta, "eta_basis": vx.get("eta_basis", "sphere value"),
             "dilute": vx.get("dilute"),
             "refs": {"Einstein": VI.einstein(phi), "Batchelor": VI.batchelor(phi), "Hashin-Shtrikman lower bound": VI.hs_lower(phi),
                      "Krieger-Dougherty": kd, "Maron-Pierce": mp,
                      **({"Particle dynamics": float(dem["mu_r"])} if dem_ok else {})},
             "dem": dem,
             "kd_phi_m_fit": VI.kd_phi_m_from(mu_r, phi, eta) if mu_r is not None else None, "mu_r": best,
             "basis": basis, "curve": curve,
             "flow": {"gd": gd.tolist(), "mu_resin": mu_m.tolist(), "mu_compound": mu_s.tolist(),
                      "amplification": A, "model": vo["model"], "yield_Pa": vo["yield_Pa"],
                      "dem_rates": rc,
                      "dem_points": ({"gd": rc["gd"], "mu": [float(VI.suspension_flow(vo["model"], m_, phi, [g_],
                                                                                     vo["yield_Pa"])[0][0])
                                                            for g_, m_ in zip(rc["gd"], rc["mu_r"])]} if rc else None)},
             "gd_ref": vo["gd_ref"], "mu_resin_ref": mu_m_ref, "mu_compound_ref": mu_s_ref,
             "underfill": dict(uf, t_resin_s=t_resin, t_compound_s=t_comp),
             "settling": settle, "settle_min": vo["settle_min"]}
    hs = VI.hs_lower(phi)
    mu_chk = mu_r if mu_r is not None else best
    checks.append({"id": "visc_hs", "group": "Viscosity", "label": "Relative viscosity above the Hashin-Shtrikman lower bound",
                   "value": mu_chk, "target": hs, "unit": "", "status": "pass" if mu_chk >= 0.99 * hs else "warn",
                   "note": "Rigid particles always raise the viscosity at least this much (isotropic suspension)"})
    if not rve_skipped:
        checks.append({"id": "visc_contacts", "group": "Viscosity", "label": "Particles in voxel contact in the flow solve",
                       "value": touching, "target": 0, "unit": "pairs", "status": "pass" if touching == 0 else "warn",
                       "note": ("No resin film is left between touching voxels: they move as one rigid body and the RVE "
                                "value is too high; the best estimate uses Krieger-Dougherty" if touching else
                                "Every particle is surrounded by resin on the grid")})
    if phi > 0.35:
        checks.append({"id": "visc_dense", "group": "Viscosity", "label": "Filler fraction within the range the voxel flow solve resolves",
                       "value": phi, "target": 0.35, "unit": "",
                       "status": "pass" if dem_ok else "warn",
                       "note": "Above about 35 vol% the resin films between particles are thinner than a voxel or two; "
                               + ("the best estimate is the particle dynamics, which resolves them" if dem_ok else
                                  "the best estimate is Krieger-Dougherty with the jammed packing fraction")})
    if dem_ok:
        st_d, et_d = np.asarray(dem["strain"], float), np.asarray(dem["eta"], float)
        s_set = float(dem.get("settle", 1.0))
        late = et_d[st_d >= s_set]
        third = max(1, len(late) // 3)
        mu_d = max(dem["mu_r"], 1e-9)
        drift = abs(float(np.mean(late[-third:])) - float(np.mean(late[third:2 * third]))) / mu_d
        # a trend is told from the noise of the two thirds: contact networks build and break over a strain of about
        # one, so batches of one strain give the scatter, and a third holds a third of them. A dense compound scatters
        # by 10-15 % per batch (2026-12-08: 5 runs, 2.9-14.8 %), so a fixed 10 % flagged noise as a trend.
        span = float(st_d[-1] - s_set) if len(st_d) else 0.0
        nb = int(span // 1.0)
        noise = None
        if nb >= 3:
            bat = [float(et_d[(st_d >= s_set + k) & (st_d < s_set + k + 1.0)].mean()) for k in range(nb)]
            noise = 2.0 * math.sqrt(2.0) * float(np.std(bat, ddof=1)) / math.sqrt(max(span / 3.0, 1.0)) / mu_d
        tgt = max(0.1, noise or 0.0)
        checks.append({"id": "visc_dem_steady", "group": "Viscosity", "label": "Particle dynamics at steady state",
                       "value": drift, "target": tgt, "unit": "rel",
                       "status": "pass" if drift <= tgt else "warn",
                       "note": "Change of the mean viscosity between the middle and the last third of the sheared strain, "
                               "against 10 % or twice its noise from batches of one strain, whichever is larger"
                               + (f" ({100 * noise:.0f} %)" if noise else "")
                               + "; a larger strain (Simulation tab) settles it further"})
        checks.append({"id": "visc_dem_overlap", "group": "Viscosity", "label": "Contact overlap in the particle dynamics",
                       "value": dem["max_overlap"], "target": 0.05, "unit": "radii",
                       "status": "pass" if dem["max_overlap"] <= 0.05 else "warn",
                       "note": "The stiff contact springs let surfaces overlap by this much of the largest radius "
                               "while the viscosity is averaged"
                               + (f" (at the start {dem['max_overlap_start']:.3f}: the RVE's particles are apart voxel by "
                                  "voxel, not exactly)" if dem.get("max_overlap_start", 0) > dem["max_overlap"] else "")})
    elif dem and dem.get("error"):
        checks.append({"id": "visc_dem", "group": "Viscosity", "label": "Particle dynamics", "value": None, "target": None,
                       "unit": "", "status": "warn", "note": dem["error"]})
    if bubbles > 0:
        checks.append({"id": "visc_bubbles", "group": "Viscosity", "label": "Bubbles treated as freely deforming",
                       "value": bubbles, "target": None, "unit": "", "status": "warn",
                       "note": "The flow solve has no surface tension: a bubble deforms freely (high capillary number) and "
                               "lowers the viscosity as 1 - 5/3 phi (dilute). Small bubbles kept spherical by surface "
                               "tension (low capillary number, Taylor) raise it as 1 + phi instead"})
    conv = [s.get("converged") for s in (v0.get("stats") or {}).values()]
    if conv:
        checks.append({"id": "visc_conv", "group": "Viscosity", "label": "Flow solves converged",
                       "value": sum(bool(c) for c in conv), "target": len(conv), "unit": "solves",
                       "status": "pass" if all(conv) else "fail", "note": ""})
    return entry


def view_feature_um(plan):
    """The smallest feature the 3D view must resolve: the P10 of the smallest
    particle dimension, or a coating or hollow wall where thinner. It sets
    the grid the particle surfaces are taken from, so a particle is drawn
    with the same detail in any size of RVE."""
    vals = []
    for f in plan.get("features") or []:
        if f.get("min_dim"):
            vals.append(float(f["min_dim"]))
        if f.get("shell"):
            vals.append(float(f["shell"]))
    return min(vals) if vals else None


def surface_owner(viewer, N, Nz, h, ginfo, gen_phases):
    """Particle numbers on the viewer's surface grid. A coarser grid is drawn
    directly, with the particles shifted so that it samples the very points
    the label pick samples - half a voxel apart otherwise, which left a skin
    of unnumbered voxels around the particles that was drawn as one extra
    surface. A grid that does not divide the box is drawn on the solver's
    grid and picked."""
    ss = viewer.surf_stride
    shape = ginfo.get("shape")
    if shape:
        # a compressed box: its own shape, periodic in all three directions
        if ss == 1 or any(n % ss for n in shape):
            own, _ = GEN.rasterize_owner(N, h, ginfo, gen_phases, shape=shape)
            return own
        own, _ = GEN.rasterize_owner(N, h * ss, ginfo, gen_phases, shape=[n // ss for n in shape],
                                     offset_um=V.pick_offset_um(ss, h))
        return own
    if ss == 1 or N % ss or (Nz and Nz % ss):
        own, _ = GEN.rasterize_owner(N, h, ginfo, gen_phases, Nz)
        return own
    own, _ = GEN.rasterize_owner(N // ss, h * ss, ginfo, gen_phases, (Nz // ss) if Nz else None,
                                 offset_um=V.pick_offset_um(ss, h))
    return own


def full_owner(N, Nz, h, ginfo, gen_phases):
    """The particle number of every voxel on the solver's grid (0 = none): a compressed box in its own shape."""
    shape = ginfo.get("shape")
    if shape:
        own, _ = GEN.rasterize_owner(N, h, ginfo, gen_phases, shape=shape)
    else:
        own, _ = GEN.rasterize_owner(N, h, ginfo, gen_phases, Nz)
    return own


def bounds_for_run(run_dir, log=print):
    """structure_bounds.tif for a run made before 5.16.0, from the structure it kept: where two particles meet,
    for the sections. Nothing is solved. Returns the voxel faces written, or None without particles."""
    with open(os.path.join(run_dir, "spec.normalized.json"), encoding="utf-8") as fh:
        spec = json.load(fh)
    with open(os.path.join(run_dir, "result.json"), encoding="utf-8") as fh:
        plan = json.load(fh)["plan"]
    gen_phases = _generator_phases(spec)
    plan.setdefault("skin", film_skin(spec, plan) if plan.get("film") else None)
    key = structure_key(gen_phases, plan, contacts_key(spec["options"]), spec["rve"]["seed"],
                        wants_contact_faces(spec), sheared=shear_key(spec), dispersion=spec["rve"].get("dispersion"))
    got = load_structure([run_dir], key)
    if got is None:
        raise FileNotFoundError("this run kept no structure")
    gen_labels, ginfo, _ = got
    if not len((ginfo.get("particles") or {}).get("codes", [])):
        return None
    h = plan["h_um"]
    Nz = int(plan["Nz"]) if plan.get("film") else None
    own = full_owner(plan["N"], Nz, h, ginfo, gen_phases)
    if tuple(own.shape) != tuple(gen_labels.shape):
        raise ValueError(f"the particles drawn again ({own.shape}) do not fit the structure ({gen_labels.shape})")
    n = V.write_particle_bounds(run_dir, own, h)
    log(f"   particle boundaries for the sections: {n:,} voxel faces where two particles meet")
    return n


def rebuild_view(run_dir, log=print):
    """Rebuild the 3D surfaces of a finished run from the structure it kept:
    the smooth per-particle skins, the voxel faces and the field values on
    them. The fields, arrows and lines already in view/ are kept; nothing is
    solved again. For runs made before a change in how surfaces are drawn."""
    with open(os.path.join(run_dir, "spec.normalized.json"), encoding="utf-8") as fh:
        spec = json.load(fh)
    with open(os.path.join(run_dir, "result.json"), encoding="utf-8") as fh:
        plan = json.load(fh)["plan"]
    gen_phases = _generator_phases(spec)
    plan.setdefault("skin", film_skin(spec, plan) if plan.get("film") else None)
    key = structure_key(gen_phases, plan, contacts_key(spec["options"]), spec["rve"]["seed"],
                        wants_contact_faces(spec), sheared=shear_key(spec), dispersion=spec["rve"].get("dispersion"))
    got = load_structure([run_dir], key)
    if got is None:
        raise FileNotFoundError("this run kept no structure (it was made before structures were kept)")
    gen_labels, ginfo, _ = got
    h = plan["h_um"]
    labels, _, _ = build_labels(spec, gen_labels, ginfo, h)
    viewer = V.ViewWriter(run_dir, labels, spec["labels"], h, film=bool(spec["rve"].get("film")), feature_um=view_feature_um(plan),
                          n_particles=len(ginfo.get("particles", {}).get("codes", [])))
    viewer.adopt()
    Nz = int(plan["Nz"]) if plan.get("film") else None
    viewer.set_owner(surface_owner(viewer, plan["N"], Nz, h, ginfo, gen_phases))
    viewer.build_surfaces(log=log)
    viewer.sample_surfaces()
    return viewer.finish()


def _plan_phases(spec):
    # the dimensions' own distributions and the size basis (5.6.6) size the RVE as they size the particles
    return [{"name": ph["name"], "shape": ph["shape"], "size_um": ph["size_um"], "dist": ph["dist"],
             "vf": ph["vf"], "shell": ph["shell"], "overlap": ph["overlap"], "gap_frac": ph["gap_frac"],
             "dists": ph.get("dists") or None, "size_basis": ph.get("size_basis") or "shape"}
            for ph in spec["phases"]]


def build_labels(spec, gen_labels, info, h_um):
    """Generator phase map -> full label map with shells.

    A shell is what lies between a particle's outer surface and the same
    shape moved inward by the shell thickness (an exact normal offset for
    spheres, cylinders, boxes, polyhedra and wires). Returns the label map, the
    voxel-to-true interface area ratio per phase (for interface resistances)
    and notes.
    """
    from . import shapes as SH
    table = spec["labels"]
    lab = gen_labels.copy()
    parts = info["particles"]
    planes, nfaces = info["planes"]
    notes = []
    rmap = info.get("region_map")
    if rmap is not None:
        # compressed: each matrix voxel takes the resin that flowed there
        free = lab == 0
        lab[free] = rmap[free]
        notes.append("the matrix regions are where the resins flowed in the compression")
    # further matrices: the matrix voxels of their slabs (sections)
    for li, t in enumerate(table if rmap is None else []):
        if t["kind"] == "matrix" and t.get("section"):
            sec = t["section"]
            ax = "xyz".index(sec["axis"])
            n_ax = lab.shape[ax]
            k0, k1 = int(round(sec["from"] * n_ax)), int(round(sec["to"] * n_ax))
            sl = [slice(None)] * 3
            sl[ax] = slice(k0, k1)
            sub = lab[tuple(sl)]
            sub[sub == 0] = li
            notes.append(f"{t['name']} fills the matrix of {sec['axis']} {k0 * h_um:.4g}-{k1 * h_um:.4g} µm")
    for li, t in enumerate(table):
        if t["kind"] != "shell":
            continue
        i = t["phase"]
        ph = spec["phases"][i]
        sh = ph["shell"]
        th = sh["thickness_um"]
        sel = parts["phase"] == i
        if not sel.any():
            continue
        codes = parts["codes"][sel]
        Ps = parts["P"][sel]
        insets = np.full(len(codes), th)
        if sh.get("scale_with_size"):
            # the nominal particle carries `th`; every other one keeps its t/size
            P_nom = SH.params(ph["shape"], _outer_size(ph["shape"], ph["size_um"], th), [0])[1]
            insets = th * Ps[:, 0] / P_nom[0]
        tmp = np.zeros(lab.shape, np.int32)
        n = len(codes)
        phase_of = np.full(n + 4, -1, np.int32)
        zeros = np.zeros(2, np.uint8)
        ext = max(2.0 * SH.circumradius(int(c), P) for c, P in zip(codes, Ps)) + 2 * h_um
        buf = np.empty(int(math.ceil(ext / h_um) + 4) ** 3, np.int64)
        GEN.raster_all(tmp, phase_of, zeros, zeros, float(h_um), codes.astype(np.int64),
                       np.ascontiguousarray(parts["centers"][sel]), np.ascontiguousarray(parts["R"][sel]),
                       np.ascontiguousarray(Ps), planes, nfaces, insets, np.zeros(n, np.int64), 1, buf,
                       bool(info.get("film")))
        shell_mask = (gen_labels == i + 1) & (tmp == 0)
        lab[shell_mask] = li
        del tmp
    ratios = {}
    for i, ph in enumerate(spec["phases"]):
        pinfo = info["phases"][i]
        if pinfo.get("surface_true_um2"):
            ratios[i] = pinfo["surface_voxel_um2"] / pinfo["surface_true_um2"]
        elif ph.get("r_int", 0) > 0:
            ratios[i] = 1.5
            notes.append(f"'{ph['name']}': the true interface area is unknown; the voxel area was corrected by 1.5.")
    return lab, ratios, notes


def grey_levels(n):
    """Grey value per region: spread over 0..255 so every material is visible
    in an image viewer and separable by a threshold in another program."""
    if n <= 1:
        return [0]
    return [int(round(255.0 * i / (n - 1))) for i in range(n)]


def export_structure(out_dir, labels, table, h_um, vf_labels):
    """Write the structure for other programs (ImageJ, PuMA, any voxel code).

    structure.tif         8-bit, one grey value per region (0 = matrix ... 255),
                          ImageJ stack with the voxel size in um
    structure_labels.tif  8-bit region id (0, 1, 2 ...) - the material ID map
    structure_legend.csv  region id, grey value, kind, name, material, volume
                          fraction and the properties used, so a benchmark in
                          another code assigns exactly the same materials

    v3 wrote only the region ids; with values 0..3 of 255 the stack looked
    black in every viewer.
    """
    import csv
    import tifffile
    n = len(table)
    grey = np.array(grey_levels(n), np.uint8)
    zyx = np.ascontiguousarray(labels.transpose(2, 1, 0))
    meta = {"spacing": h_um, "unit": "um", "axes": "ZYX"}
    tifffile.imwrite(os.path.join(out_dir, "structure.tif"), grey[zyx], imagej=True,
                     resolution=(1.0 / h_um, 1.0 / h_um), metadata=meta)
    tifffile.imwrite(os.path.join(out_dir, "structure_labels.tif"), zyx.astype(np.uint8), imagej=True,
                     resolution=(1.0 / h_um, 1.0 / h_um), metadata=meta)
    keys = ["k", "sigma", "eps_r", "tan_d", "mu_r", "E", "nu", "alpha", "rho", "cp"]
    with open(os.path.join(out_dir, "structure_legend.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["region_id", "grey_value", "kind", "name", "material_id", "volume_fraction", "void"]
                   + keys + ["voxel_size_um", "grid"])
        for li, t in enumerate(table):
            p = t["props"]
            w.writerow([li, int(grey[li]), t["kind"], t["name"], t.get("material_id") or "",
                        f"{float(vf_labels[li]):.6f}", int(p["E"] <= 0)]
                       + [p.get(k, "") for k in keys] + [h_um, "x".join(str(s) for s in labels.shape)])


def thermal_values(spec, gas_factor=None):
    """k per label, with the rarefied-gas (Knudsen) reduction applied to gas-filled regions."""
    table = spec["labels"]
    k = np.array(S.label_values(table, "k"), float)
    if gas_factor is not None:
        for li, t in enumerate(table):
            if t["props"]["E"] <= 0:
                k[li] *= gas_factor
    return k


def _fv(spec, labels, vals, di, h_um, log=None, name="", **kw):
    """A periodic finite-volume solve where options.fv_solver puts it (solvers/fv.py): the GPU where one answers and
    the grid fits in its memory, the CPU otherwise."""
    return FVS.solve(labels, vals, di, mode=spec["options"].get("fv_solver", "auto"), log=log, name=name, h_um=h_um,
                     threads=_threads(), **kw)


def _threads():
    """The cores this solve may use (the parallel pool gives each task its share)."""
    try:
        import numba
        return int(numba.get_num_threads())
    except Exception:                                                   # noqa: BLE001
        return max(1, (os.cpu_count() or 2) - 1)


def tet_unsupported(spec):
    """The reason the body-fitted tetrahedral mesh cannot be made of this case, read from its input (tetfem.supported
    says it of the generated structure), or None when it can. Coated and hollow particles, sections, compressed
    structures, images and networks stay on the voxels."""
    if spec.get("image") is not None:
        return "a structure from an image has no particle shapes to mesh"
    if spec["rve"].get("arrangement") == "pressed" or spec.get("matrix_regions"):
        return "a compressed structure or sections live on their voxels"
    pin = spec.get("particles_in")
    if pin and pin.get("shape") and len(set(pin["shape"])) > 1 and not pin.get("film"):
        # a particle list in a box that is not a cube (particle_input.structure: drawn as a compressed box)
        return "a box that is not a cube lives on its voxels"
    table = spec["labels"]
    if any(t["kind"] == "shell" for t in table):
        return "coated and hollow particles are not meshed yet"
    if sum(t["kind"] == "matrix" for t in table) > 1:
        return "sections with a further matrix are not meshed yet"
    if any(ph["shape"] in ("network", "image") and float(ph.get("vf") or 0) > 0 for ph in spec["phases"]):
        return "a network phase has no particle shapes to mesh"
    if spec.get("particles_in") is None and not any(float(ph.get("vf") or 0) > 0 for ph in spec["phases"]):
        return "there are no particles to mesh"
    return None


def pore_share(spec):
    """The share of the box the pores take by the contents entered, for the memory of the Stokes flow, which goes by the
    pore voxels (5.19.0; it was counted on every voxel: 72 GB for a ceramic of 35 % pores that takes 25)."""
    ph = spec["phases"]
    solid, pore = (sum(float(p.get("vf") or 0) for p in ph if bool(p.get("void")) == v) for v in (False, True))
    if spec.get("particles_in") is not None or solid + pore <= 0:
        return 1.0
    return min(1.0, max(0.01, 1.0 - solid if spec["matrix"].get("void") else pore))


def methods_used(spec):
    """The methods a run will use for the thermal conductivity, the other conduction properties and the elasticity,
    as the planner's memory estimate needs them (rve.plan's thermal_method, cond_method, elastic_method): what the
    tetrahedral mesh cannot be made of goes to the finite volume and FANS (_cond_solve, _elastic), anisotropic
    materials (k_x / k_y / k_z, stacked platelets) take the thermal conductivity to the finite volume with their
    tensors, and a film's elasticity is FANS. The options alone overstated a hollow-silica case 40-fold (135 GB of
    FEM it never built) and a BN-stack DOE case by 18 GB. turned_k: particles whose conductivity turns with them; pores: the share of the box
    they take (the memory of the flow)."""
    o = spec["options"]
    turned = any(t["kind"] == "core" and t["phase"] is not None
                 and (M.k_axes(t["props"]) is not None or int(spec["phases"][t["phase"]].get("stack_layers", 1) or 1) > 1)
                 for t in spec["labels"])
    th, co, el = o.get("thermal_method", "tet"), o.get("cond_method", "tet"), o.get("elastic_method", "tet")
    ov = o.get("tet_overlap", "separate")            # the planner's films_on_voxels (5.17.2)
    if tet_unsupported(spec):
        return {"thermal_method": "fv" if th == "tet" else th, "cond_method": "fv" if co == "tet" else co,
                "elastic_method": "fans" if el == "tet" else el, "tet_overlap": ov, "turned_k": turned, "pores": pore_share(spec)}
    if th == "tet":
        for t in spec["labels"]:
            ph_ = spec["phases"][t["phase"]] if t["kind"] == "core" and t["phase"] is not None else None
            if M.k_axes(t["props"]) is not None or (ph_ is not None and int(ph_.get("stack_layers", 1) or 1) > 1):
                th = "fv"
                break
    if el == "tet" and spec["rve"].get("film"):
        el = "fans"
    return {"thermal_method": th, "cond_method": co, "elastic_method": el, "tet_overlap": ov, "turned_k": turned, "pores": pore_share(spec)}


def thermal_aniso(spec, labels, ginfo, gen_phases, h, log=None, own=None, aid=None):
    """Anisotropic thermal conductivities for the FV solve (conduction.
    solve_direction's `aniso`), or None when every material is isotropic.
    A particle phase's k_x, k_y, k_z act along each particle's own axes,
    turned with it (the generator's rotation, rows = the particle axes:
    K = R^T diag(k) R); the matrix's along the box axes. A shell keeps its
    scalar k. A phase of stacked platelets (stack_layers n > 1) has, through
    each particle's thickness, its n layers and the n - 1 plate-plate
    contact resistances R_c in series: k_z = t / (t / k_z + (n - 1) R_c),
    t the particle's own thickness.

    own: the particle number of every voxel where the caller has it already; aid: the particles' cells of an
    earlier call on the same structure - only the tensors are made then (a calibration's parameter sets)."""
    table = spec["labels"]
    label_axes, core_of = {}, {}
    for li, t in enumerate(table):
        ax = M.k_axes(t["props"])
        ph_ = spec["phases"][t["phase"]] if t["kind"] == "core" and t["phase"] is not None else None
        if ax is None and ph_ is not None and int(ph_.get("stack_layers", 1) or 1) > 1:
            ax = [float(t["props"]["k"])] * 3
        if ax is None:
            continue
        if t["kind"] == "matrix":
            label_axes[li] = ax
        elif t["kind"] == "core" and t["phase"] is not None:
            core_of[li] = (t["phase"], ax)
    if not label_axes and not core_of:
        return None
    out = {"label_axes": label_axes, "aid": None, "K": np.zeros((0, 3, 3))}
    parts = (ginfo or {}).get("particles")
    if core_of and parts is not None and len(parts["codes"]):
        given = aid is not None
        if not given and (own is None or tuple(own.shape) != tuple(labels.shape)):
            own, _ = GEN.rasterize_owner(labels.shape[0], h, ginfo, gen_phases, labels.shape[2])
        ph_of = np.asarray(parts["phase"])
        Rp = np.asarray(parts["R"], float)
        if not given:
            aid = np.full(labels.shape, -1, np.int32)
        Ks, row = [], 0
        for li, (ip, ax) in core_of.items():
            sel = np.flatnonzero(ph_of == ip)
            if not len(sel):
                continue
            d = np.tile(np.asarray(ax, float), (len(sel), 1))
            nl = int(spec["phases"][ip].get("stack_layers", 1) or 1)
            if nl > 1:
                # each particle's thickness along its own z: spheroid / cylinder 2 P1, cuboid / superellipsoid 2 P2
                cds, Pp = np.asarray(parts["codes"])[sel], np.asarray(parts["P"], float)[sel]
                thick = np.where(np.isin(cds, (4, 5)), 2.0 * Pp[:, 2], 2.0 * Pp[:, 1]) * 1e-6
                rc = float(spec["phases"][ip].get("r_contact", 0.0) or 0.0)
                d[:, 2] = thick / (thick / ax[2] + (nl - 1) * rc)
                if log:
                    log(f"   stacked platelets: {spec['phases'][ip]['name']} as stacks of {nl}, through the thickness "
                        f"k {float(np.median(d[:, 2])):.3g} W/m·K ({nl} layers of {ax[2]:g} and {nl - 1} contacts of "
                        f"{rc:g} m²K/W in series), in the plane {ax[0]:g} / {ax[1]:g}")
            Ks.append(np.einsum("nj,nji,njl->nil", d, Rp[sel], Rp[sel]))
            row += len(sel)
            if given:
                continue
            lut = np.full(len(ph_of) + 1, -1, np.int32)
            lut[sel + 1] = row - len(sel) + np.arange(len(sel))
            m = labels == li
            aid[m] = lut[own[m]]
            if log:
                cover = float(np.mean(aid[m] >= 0)) if m.any() else 0.0
                log(f"   anisotropic thermal conductivity: {spec['phases'][ip]['name']} k {ax[0]:g} / {ax[1]:g} / "
                    f"{ax[2]:g} W/m·K along the particle axes x / y / z, {len(sel)} particles turned with them "
                    f"({100 * cover:.1f} % of its voxels)")
        if Ks:
            out["aid"], out["K"] = aid, np.concatenate(Ks)
    if log:
        for li, ax in label_axes.items():
            log(f"   anisotropic thermal conductivity: {table[li]['name']} k {ax[0]:g} / {ax[1]:g} / {ax[2]:g} W/m·K "
                f"along the box axes x / y / z")
        if spec["rve"].get("film") and core_of:
            log("   (a film: the particles' own anisotropy is not applied - their k is used; a matrix anisotropic "
                "along the box axes is)")
    return out


# Resin films between touching particles on the voxels (films.py, 5.16.0): on while a realisation's contact mask
# carries them; every conduction-type solve then takes the contact table with its film classes
_VOXEL_FILMS = {"on": False, "rn": None}
# the sub-voxel bridges of the current realisation's voxel conduction solves (voxel_bridges), or None
_BRIDGES = {"B": None}
# the resin films of the current realisation's voxel elasticity (voxel_elastic_films, 5.17.3): "ctx" what they are made
# from (set by the realisation), "films" the films once made (elfilm.Films, False where there are none)
_EL_FILMS = {"ctx": None, "films": None}


def voxel_films_wanted(spec, need):
    """Whether the voxel solves of this run separate touching particles by resin films: the overlap treatment
    "separate" (options.tet_overlap, the default; it is the FEM's too) and a conduction-type property on the voxels."""
    if (spec.get("options") or {}).get("tet_overlap", "separate") != "separate":
        return False
    return any(k in need for k in ("thermal", "electrical", "dielectric", "magnetic", "thermomech", "joule"))


def voxel_films(spec, ginfo, gen_phases, labels, own, h, log, keep=None):
    """The contact mask with the resin films of every pair of touching particles (films.film_mask), as the FEM
    separates them: the thinnest film t0 (film_t0) at the closest point, the gap of the surfaces beside it (never
    below t0); particles of a phase whose overlap is permitted stay joined where they overlap. The contacts of the network of conductive
    fillers (contact_network, as on the FEM) keep their films too, as the FEM's mesh keeps them: their spots are added
    beside them by the contact links (voxel_bridges, 5.17.2). keep: a dict that receives what voxel_bridges needs
    (the network, the solid particles, t0) and "rn", per film class the factor of the resistances in series with
    its films (films.rc_table). Returns (mask, stats) or None."""
    parts = (ginfo or {}).get("particles") or {}
    n = len(parts.get("codes", []))
    if n == 0:
        return None
    gph = np.asarray(parts["phase"], np.int64)
    nph = len(spec["phases"])
    solid = np.array([q < nph and not spec["phases"][q].get("void") for q in gph], bool)
    t0_um, why = film_t0(spec, ginfo)
    film = bool(ginfo.get("film"))
    Lg = [own.shape[0] * h, own.shape[1] * h, own.shape[2] * h]
    net = contact_network(spec, {"ginfo": ginfo, "gen_phases": gen_phases},
                          {"L": Lg, "per": [True, True, not film], "t0_um": t0_um}, labels, log)
    contacts = set()
    pr = net.get("pairs") or {}
    if len(net.get("sel", [])):
        for a, b in zip(np.asarray(pr["a"])[net["sel"]], np.asarray(pr["b"])[net["sel"]]):
            contacts.add((int(min(a, b)), int(max(a, b))))
    merged = set()
    ja, jb = net.get("joined", (np.zeros(0), np.zeros(0), None))[:2]
    for a, b in zip(ja, jb):
        merged.add((int(min(a, b)), int(max(a, b))))
    # particles of one phase whose overlap is permitted are joined where they overlap (film_mask)
    ovl = np.array([bool(gen_phases[q].get("overlap")) if q < len(gen_phases) else False for q in gph], bool)
    t = time.time()
    mask, st = FL.film_mask(own, ginfo, h, t0_um, solid, merged_pairs=merged,
                            merged_phase=np.where(ovl, gph, -1), zper=not film)
    st["contacts"] = len(contacts)
    rn = st.pop("rn", None)
    if keep is not None:
        keep.update({"net": net, "solid": solid, "t0": float(t0_um), "film": film,
                     "rn": None if rn is None else [float(x) for x in rn]})
    log(f"    resin films between touching particles (Separated, as on the FEM): {st['film_pairs']:,} pairs on "
        f"{st['film_faces']:,} voxel faces, the thinnest film {1000 * t0_um:.3g} nm ({why.split(':')[0]})"
        + (f", median film {1000 * st['gap_median_um']:.3g} nm" if st.get("gap_median_um") is not None else "")
        + (f"; {st['overlap_pairs']:,} overlapping pairs moved apart by their overlap" if st.get("overlap_pairs") else "")
        + (f"; {len(contacts):,} contacts of conductive fillers keep their films and conduct through their spots "
           f"(contact links)" if contacts else "")
        + f" ({time.time() - t:.1f} s)")
    return mask, st


def voxel_bridges(spec, ginfo, labels, own, h, cmask, keep, aid=None, log=None):
    """The sub-voxel bridges of the voxel conduction solves (bridges.py, 5.17.2): the gap voxels between particles
    closer than a voxel and the contact links of the network of conductive fillers, from what voxel_films kept.
    Returns the bridges or None."""
    from . import bridges as BR
    if not keep or keep.get("solid") is None:
        return None
    t = time.time()
    B = BR.build(own, labels, spec["labels"], ginfo, h, keep["t0"], keep["solid"], net=keep.get("net"), cmask=cmask,
                 zper=not keep.get("film"), aid=aid, log=log)
    if B is not None and log is not None:
        log(f"    sub-voxel bridges of the voxel solves: {BR.describe(B)} ({time.time() - t:.1f} s)")
    return B


def elastic_films_wanted(spec):
    """Whether the voxel elasticity (FANS) of this run separates touching particles by resin films (5.17.3): the
    overlap treatment "separate" (options.tet_overlap, the default; the FEM's and the voxel conduction's too)."""
    return (spec.get("options") or {}).get("tet_overlap", "separate") == "separate"


def voxel_elastic_films(spec, ginfo, gen_phases, labels, own, h, log, net=None):
    """The resin films of the voxel elasticity (films.elastic_films, solvers/elfilm.py), as the FEM separates touching
    particles: every element of a particle that shares a node with an element of another becomes a laminate of its
    material and the resin film of the pair there (max(t0, gap), film_t0), layers normal to the film. Particles of a
    phase whose overlap is permitted stay joined where they overlap, and so do the pairs the contact network joins
    (bonded necks), as on the FEM; the contacts of the network of conductive fillers keep their films (the FEM adds
    their spot's spring beside it; the voxels do not - a few per cent of the film's stiffness there). The film is the
    matrix's resin (label 0) with the matrix's values in each solve. net: the contact network when the conduction's
    films made it. Returns elfilm.Films or None."""
    from .solvers import elfilm as EF
    parts = (ginfo or {}).get("particles") or {}
    n = len(parts.get("codes", []))
    if n == 0:
        return None
    table = spec["labels"]
    if not table or table[0]["kind"] != "matrix":
        return None
    gph = np.asarray(parts["phase"], np.int64)
    nph = len(spec["phases"])
    solid = np.array([q < nph and not spec["phases"][q].get("void") for q in gph], bool)
    if not solid.any():
        return None
    t0_um, why = film_t0(spec, ginfo)
    film = bool(ginfo.get("film"))
    if net is None:
        Lg = [own.shape[0] * h, own.shape[1] * h, own.shape[2] * h]
        net = contact_network(spec, {"ginfo": ginfo, "gen_phases": gen_phases},
                              {"L": Lg, "per": [True, True, not film], "t0_um": t0_um}, labels, log)
    merged = set()
    ja, jb = net.get("joined", (np.zeros(0), np.zeros(0), None))[:2]
    for a, b in zip(ja, jb):
        merged.add((int(min(a, b)), int(max(a, b))))
    ovl = np.array([bool(gen_phases[q].get("overlap")) if q < len(gen_phases) else False for q in gph], bool)
    t = time.time()
    g = FL.elastic_films(own, labels, ginfo, h, t0_um, solid, res_label=0, merged_pairs=merged,
                         merged_phase=np.where(ovl, gph, -1), zper=not film)
    st = g["stats"]
    if not st.get("entries"):
        log("    resin films in the elasticity (voxels): no two particles share a voxel node - none needed")
        return None
    fl = EF.Films(g, res_label=0)
    ne, _, _, _ = fl.counts()
    log(f"    resin films in the elasticity (voxels, as on the FEM): {ne:,} elements beside another particle "
        f"({100.0 * ne / labels.size:.1f} % of the voxels, {st['pairs']:,} pairs) take a laminate of their material "
        f"and the film, the thinnest {1000 * t0_um:.3g} nm"
        + (f", median {1000 * st['gap_median_um']:.3g} nm" if st.get("gap_median_um") is not None else "")
        + (f"; {st['pairs_joined']:,} pairs joined (overlap permitted, bonded)" if st.get("pairs_joined") else "")
        + f" ({time.time() - t:.1f} s)")
    return fl


def _films_summary(films, labels):
    """What the resin films of a voxel elasticity solve were, for the result, or None."""
    if films is None:
        return None
    ne, _, _, _ = films.counts()
    st = films.stats
    return {"elements": int(ne), "share": float(ne) / labels.size, "pairs": st.get("pairs"),
            "pairs_joined": st.get("pairs_joined"), "t0_um": st.get("t0_um"), "gap_median_um": st.get("gap_median_um")}


def _el_films(labels, log):
    """The resin films of the realisation's voxel elasticity, made at the first solve that asks (voxel_elastic_films)
    and kept for the others; None without them."""
    got = _EL_FILMS.get("films")
    if got is not None:
        return got or None
    ctx = _EL_FILMS.get("ctx")
    if ctx is None:
        return None
    fl = None
    try:
        own = ctx.get("own")
        if own is None:
            own = full_owner(ctx["N"], ctx["Nz"], ctx["h"], ctx["ginfo"], ctx["gen_phases"])
        if tuple(own.shape) == tuple(labels.shape):
            fl = voxel_elastic_films(ctx["spec"], ctx["ginfo"], ctx["gen_phases"], labels, own, ctx["h"], log,
                                     net=ctx.get("net"))
        else:
            log(f"    (the resin films of the elasticity were not drawn: the particles' grid {tuple(own.shape)} is "
                f"not the solve's {tuple(labels.shape)})")
        del own
    except Exception as e:                                               # noqa: BLE001
        log(f"   !! the resin films of the elasticity could not be drawn ({type(e).__name__}: {e}); touching "
            f"particles are joined in the voxel elasticity of this run")
        fl = None
    _EL_FILMS["films"] = fl if fl is not None else False
    _EL_FILMS["ctx"] = None
    return fl


def _rc_lab(spec, key):
    """The contact resistance per area (m²K/W thermal, ohm m² electrical) between two material labels of particles,
    for the contact links, or None."""
    table = spec["labels"]
    ph_of = [t["phase"] if t["kind"] in ("core", "shell") and t["phase"] is not None else None for t in table]
    if key == "thermal" and wants_thermal_contacts(spec):
        def rc_lab(la, lb):
            pa, pb = ph_of[la], ph_of[lb]
            return contact_resistance(spec, pa, pb) if pa is not None and pb is not None else 0.0
        return rc_lab
    if key == "electrical" and any((p.get("rc_elec") or 0) > 0 for p in spec["phases"]):
        def rc_lab(la, lb):
            pa, pb = ph_of[la], ph_of[lb]
            if pa is None or pb is None:
                return 0.0
            return 0.5 * (float(spec["phases"][pa].get("rc_elec") or 0.0) + float(spec["phases"][pb].get("rc_elec") or 0.0))
        return rc_lab
    return None


def _gap_film_r(spec, key, h_um):
    """What a resin film adds in series on the FEM (tetfem.assemble), per pair of material labels: R_c + R_int,a +
    R_int,b (m²K/W) - thermal solves; None where nothing (and for the other properties, whose films stay resin)."""
    if key != "thermal":
        return None
    nlab = len(spec["labels"])
    fr = np.zeros((nlab, nlab))
    ri = film_rint(spec, h_um)
    if ri is not None:
        fr += np.asarray(ri, float) * (h_um * 1e-6)
    rcl = _rc_lab(spec, "thermal")
    if rcl is not None:
        for a in range(nlab):
            for b in range(nlab):
                fr[a, b] += float(rcl(a, b) or 0.0)
    return fr if np.any(fr > 0) else None


def bridged_inputs(B, spec, key, vals, rpair, rcpair, aniso=None):
    """The inputs of a voxel conduction solve with the bridges B (voxel_bridges): {"labels", "vals" (per label, a
    bridge label's along its axis), "axes" (label_axes), "links" (the link labels this property uses), "sat",
    "rpair", "rcpair", "aniso", "edges" (the links from voxel to voxel this property uses, or None),
    "edge_contacts"} - or None without bridges. vals are the base labels' values before the contrast
    policy (bridges.contrast applies it)."""
    from . import bridges as BR
    if B is None or key not in COND:
        return None
    bv = BR.values(B, vals, rc_lab=_rc_lab(spec, key), contrast=CONTACT_CONTRAST.get(key, CONTACT_CONTRAST_DEFAULT),
                   aniso=aniso, rcpair=rcpair, film_r=_gap_film_r(spec, key, B["h_um"]))
    rp, rc = BR.extend_pairs(B, rpair, rcpair, bv["links"], bv["patch_rc"], bv["gaps"])
    an = {"label_axes": bv["axes"], "K": np.zeros((0, 3, 3)), "aid": None}
    if aniso is not None:
        an.update({"K": aniso.get("K", an["K"]), "aid": aniso.get("aid")})
    return {"labels": B["labels"], "vals": bv["vals"], "axes": bv["axes"], "links": bv["links"], "sat": bv["sat"],
            "rpair": rp, "rcpair": rc, "aniso": an, "edges": bv["edges"], "edge_contacts": bv["edge_contacts"]}


def bridged_note(B, key, bi):
    """One line on the bridges a property uses."""
    if B is None or bi is None:
        return ""
    st = B["stats"]
    nl = len({q for i, d in enumerate(B["desc"]) if B["nbase"] + i in bi["links"] and d["kind"] in ("patch", "chain")
              for q in d.get("lids", ())}) + int(bi.get("edge_contacts") or 0)
    parts = []
    if st.get("links"):
        parts.append(f"{nl:,} of {st['links']:,} contact links take part" if nl else "no contact link takes part")
        if bi.get("edge_contacts"):
            parts[-1] += f", {bi['edge_contacts']:,} of them from voxel to voxel across the resin"
        if bi["sat"]:
            # a spot wider than its patch's filler voxel faces carry: capped, low (5.17.2: against a neck of 0.2 R
            # resolved by PuMA's voxels, spots of 1.2 / 2.2 / 3.3 voxels across their radius read +6 / +9 / -20 %; the
            # FEM carries it in full, guide 8.10)
            parts[-1] += (f" (!! {bi['sat']:,} at the cap of a filler voxel face per face: spots wider than the faces "
                          f"of their patch carry read low on the voxels, -20 % for a spot 3.3 voxels across its radius "
                          f"in a test; the FEM carries them in full, 8.10)")
    if st.get("gap_voxels"):
        parts.append(f"{st['gap_voxels']:,} gap voxels")
    return "; ".join(parts)


def film_value(spec, prop):
    """The value of the resin in the films between touching particles (5.17.1): the resin without the fines that the
    main matrix carries (spec.fines; the films are thinner than the fines), None when the matrix has none (the films
    then take the matrix's own value, label 0)."""
    pr = (spec.get("matrix") or {}).get("props_resin")
    return float(pr[prop]) if pr and pr.get(prop) not in (None, "") else None


def _film_rc(rcpair, vals, nlab=None, rfilm=None, on=None, v_film=None, rc_film=False, rn=None):
    """The contact table of a solve: with its film classes while the realisation's mask carries films (the film
    is the main matrix, label 0), as given otherwise. rfilm (film_rint): the filler-resin interface resistances on
    the two faces of every film, per voxel size (thermal solves). on: whether the mask carries films (default: the
    run's realisation; a calibration sample says it for itself). v_film (film_value): the resin's own value where
    the matrix carries fines. rc_film (thermal solves): R_c in series with every film as well, as on the FEM.
    rn: per film class the factor of those resistances (voxel_films' keep["rn"]; default: the run's realisation's)."""
    if not (_VOXEL_FILMS["on"] if on is None else on):
        return rcpair
    if rn is None and on is None:
        rn = _VOXEL_FILMS.get("rn")
    v = np.asarray(vals, float)
    return FL.rc_table(rcpair, int(nlab or len(v)), float(v[0]) if v_film is None else float(v_film), rfilm=rfilm,
                       rc_film=rc_film, rn=rn)


def film_rint(spec, h_um):
    """The two filler-resin interfaces of a resin film between two particles (5.17.1): R_int of the one particle's
    phase + R_int of the other's, per pair of labels, divided by the voxel size - what a film adds on the voxels
    (films.rc_table) as on the FEM (tetfem.assemble): heat leaves the one particle through its resin interface,
    crosses the film and enters the other through its own. None where no phase has an R_int."""
    table = spec["labels"]
    nlab = len(table)
    ri = np.zeros(nlab)
    for li, t in enumerate(table):
        if t["phase"] is None or t["kind"] not in ("core", "shell"):
            continue
        ph = spec["phases"][t["phase"]]
        if ph.get("void") or not float(ph.get("r_int") or 0.0) > 0:
            continue
        # the outer region of the particle meets the film: its shell where it has one, else its core
        if t["kind"] == "core" and ph.get("shell"):
            continue
        ri[li] = float(ph["r_int"])
    if not np.any(ri > 0):
        return None
    return (ri[:, None] + ri[None, :]) / (h_um * 1e-6)


def thermal_interfaces(spec, h_um, area_ratio):
    """Face resistances for the thermal solve, divided by the voxel size.

    R_int (filler-matrix) acts on every face between a filler's outer region
    (its shell if it has one) and the matrix. The voxelised surface is a
    staircase with more face area than the true surface (x1.5 for a sphere),
    so R is multiplied by that ratio to keep the total interface conductance
    A_true / R. R_c (contact) acts on the faces where two particles touch.
    Returns (rpair, rcpair) or (None, None) when no resistance is set.
    """
    table = spec["labels"]
    nlab = len(table)
    h_m = h_um * 1e-6
    rpair = np.zeros((nlab, nlab))
    rcpair = np.zeros((nlab, nlab))
    outer = {}
    for li, t in enumerate(table):
        if t["kind"] == "core" and t["phase"] is not None:
            outer.setdefault(t["phase"], li)
        if t["kind"] == "shell":
            outer[t["phase"]] = li
    regions = {i: [li for li, t in enumerate(table) if t["phase"] == i] for i in outer}
    any_r = any_c = False
    for i, ph in enumerate(spec["phases"]):
        if i not in outer:
            continue
        if ph.get("r_int", 0) > 0 and not ph["void"]:
            r = ph["r_int"] * area_ratio.get(i, 1.5) / h_m
            # against every matrix (the main one and the regions)
            for mi, tm in enumerate(table):
                if tm["kind"] == "matrix":
                    rpair[mi, outer[i]] = rpair[outer[i], mi] = r
            any_r = True
    if wants_thermal_contacts(spec):
        any_c = True
        for i in outer:
            for j in outer:
                v = contact_resistance(spec, i, j) / h_m
                for a in regions[i]:
                    for b in regions[j]:
                        rcpair[a, b] = v
    return (rpair if any_r else None), (rcpair if any_c else None)


# =========================================================================
# conduction-type solves
# =========================================================================
def emi_inputs(spec, table, f_hz, h_um, cmask):
    """The EMI sweep's inputs at one frequency with the resin films, gap voxels and contact links of the voxel solves
    (5.17.2): those of the electrical conductivity's solve, every value the complex admittivity
    sigma + j w eps0 eps_r (1 - j tan d) of its material (complex_cond.admittivity) - a film's its resin's
    (film_value: without the fines) - or None when the run draws no films (the labels as drawn are solved). Up to
    5.17.1 the sweep solved the labels as drawn, touching particles joined through their shared voxel faces and
    contacts across the resin left out. Returns {"labels", "vx", "rcpair", "cmask", "links", "link_labels",
    "bridged", "film"}."""
    if not _VOXEL_FILMS["on"] or cmask is None:
        return None
    from . import bridges as BR
    from .solvers import complex_cond as CC
    kap = CC.admittivity(table, f_hz)
    w = 2.0 * math.pi * f_hz
    p0 = table[0]["props"]

    def resin(prop, dflt):
        x = film_value(spec, prop)
        return float(x) if x is not None else float(p0.get(prop, dflt) or dflt)
    eps_f = resin("eps_r", 1.0)
    k_film = resin("sigma", 0.0) + w * CC.EPS0 * eps_f * resin("tan_d", 0.0) + 1j * w * CC.EPS0 * eps_f
    nlab = len(table)
    rc3 = np.zeros((nlab, nlab, FL.NCLS), np.complex128)
    rcp = electrical_contacts(spec, h_um)
    if rcp is not None:
        rc3[:, :, 0] = rcp
    rc3[:, :, 1:] = (FL.class_gaps()[1:] / k_film)[None, None, :]
    film = bool(spec["rve"].get("film"))
    B = _BRIDGES["B"]
    if B is None:
        return {"labels": None, "vx": np.stack([kap, kap, kap]), "rcpair": rc3, "cmask": cmask, "links": None,
                "link_labels": set(), "bridged": False, "film": film}
    bv = BR.values_c(B, kap, rc_lab=_rc_lab(spec, "electrical"), contrast=CONTACT_CONTRAST["electrical"],
                     rcpair=rc3)
    _, rc = BR.extend_pairs(B, None, rc3, bv["links"], bv["patch_rc"], bv["gaps"])
    return {"labels": B["labels"], "vx": bv["vx"], "rcpair": rc, "cmask": cmask, "links": bv["edges"],
            "link_labels": bv["links"], "bridged": True, "film": film}


def emi_directions(opts):
    """The in-plane directions of the EMI admittivity: those among the load
    directions asked for, x alone when only z is (the field in a shielding
    layer lies in its plane)."""
    return tuple(i for i, d in enumerate("xy") if d in opts["directions"]) or (0,)


def cond_backend(spec, backend):
    if spec["rve"].get("film"):
        # PuMA's finite elements are periodic in all three directions; a film
        # needs insulated faces in-plane and plates through the thickness,
        # which the finite-volume solver and the tetrahedral elements carry
        if spec["options"].get("cond_method") == "tet":
            return "tet" + ("+fv" if spec["options"].get("crosscheck") else "")
        return "fv"
    return _cond_backend(spec, backend)


def _cond_backend(spec, backend):
    """How the conduction-type properties are solved, as "primary[+check]".

    primary: "fv" the periodic finite volume (default with the PuMA backend:
    on voxel grids it came 2-3x closer to converged references than PuMA's
    finite elements, guide 7.2), "fe" PuMA's periodic finite elements
    (options.cond_method = "fe"), "puma_fv" PuMA's finite volume with fixed
    faces. Each problem is solved once; options.crosscheck adds a second solve
    with the other discretisation ("+fe" or "+fv") and reports the difference."""
    o = spec["options"]
    if o.get("cond_method") == "tet":
        # linear elements on the body-fitted tetrahedral mesh (solvers/tetfem.py), whatever the backend
        prim = "tet"
    elif backend == "puma":
        prim = "fe" if o.get("cond_method") == "fe" else "fv"
    elif backend == "puma_fv":
        prim = "puma_fv"
    else:
        prim = "fv"
    if o.get("crosscheck"):
        return prim + ("+fe" if prim == "fv" else "+fv")
    return prim


def thermal_backend(spec, backend):
    """How the thermal conductivity is solved (options.thermal_method): the body-fitted tetrahedral FEM by default
    (5.12.0), else as the other conduction-type properties with that method."""
    tm = spec["options"].get("thermal_method", "tet")
    if tm == "tet":
        return "tet" + ("+fv" if spec["options"].get("crosscheck") else "")
    sub = dict(spec, options=dict(spec["options"], cond_method=tm))
    return cond_backend(sub, backend)


def _entered_resistances(rpair, rcpair):
    """Whether a solve's tables carry resistances that were entered (R_int, R_c, R_c,e) - not just the resin films of
    the voxels (films.rc_table: class 0 is the entered contact resistance, the other classes the films)."""
    if rpair is not None:
        return True
    if rcpair is None:
        return False
    rc = np.asarray(rcpair, float)
    return bool(np.any(rc > 0)) if rc.ndim < 3 else bool(np.any(rc[:, :, 0] > 0))


def _voxel_conduction(spec, backend, need, tet_ok=True):
    """Whether a conduction-type solve of this run is on the voxels: a property on the finite volume (or another voxel
    method), the finite volume beside the FEM as its comparison (tet+fv; up to 5.17.1 it went without the films), the
    coupled analyses of a film, or a property asked of the FEM whose mesh cannot be made of this structure (tet_ok
    False: tetfem.supported of the drawn structure; tet_unsupported of the input) - it falls back to the finite volume
    (_cond_solve), with the films. (Up to 5.17.1 that fallback went without them: a square lattice of touching alumina
    spheres in epoxy, turned 45 deg in a box that is not a cube, 3.95 W/mK against 1.65 with the films.)"""
    tet_ok = bool(tet_ok) and tet_unsupported(spec) is None
    for k in COND:
        if k in need:
            prim, _, chk = cond_backend_of(spec, backend, k).partition("+")
            if prim != "tet" or chk == "fv" or not tet_ok:
                return True
    return bool(need & {"thermomech", "joule"})


def cond_backend_of(spec, backend, key):
    """The solver of one conduction-type property: the thermal conductivity its own, the others cond_method's."""
    return thermal_backend(spec, backend) if key == "thermal" else cond_backend(spec, backend)


def uses_tet(spec):
    """Whether any solve of this run may use the body-fitted tetrahedral mesh."""
    o = spec["options"]
    return "tet" in (o.get("cond_method"), o.get("elastic_method"), o.get("thermal_method"))


def thermal_resistances(spec):
    """The thermal resistances for the tetrahedral FEM, on the true surfaces (no voxel staircase, no 1/h):
    (R_int per material label or None, R_c per pair of material labels or None, the phases whose particle-matrix
    interface the mesh splits), all in m²K/W. R_c acts in series with the resin films between two particles."""
    table = spec["labels"]
    nlab = len(table)
    r_int = np.zeros(nlab)
    r_c = np.zeros((nlab, nlab))
    core = {t["phase"]: li for li, t in enumerate(table) if t["kind"] == "core" and t["phase"] is not None}
    split = set()
    for i, ph in enumerate(spec["phases"]):
        if i in core and float(ph.get("r_int") or 0.0) > 0 and not ph.get("void"):
            r_int[core[i]] = float(ph["r_int"])
            split.add(i)
    if wants_thermal_contacts(spec):
        for i in core:
            for j in core:
                r_c[core[i], core[j]] = contact_resistance(spec, i, j)
    return (r_int if split else None), (r_c if np.any(r_c > 0) else None), split


# the thinnest resin film between two particles when none is given: never below the closest approach of two
# surfaces, twice a bound resin layer, or the roughness - which on sub-micron particles is taken at most a hundredth
# of their smallest dimension (a 250 nm alumina is smoother than 5 nm)
FILM_ROUGH_FRACTION = 0.01


def film_t0(spec, ginfo=None):
    """(t0 in µm, the reason) - the thinnest resin film between two particles on the tetrahedral mesh.
    options.tet_film_nm a value: that. Auto: max(closest approach, 2 x bound layer, min(roughness, 1 % of the
    finest particle's smallest dimension)), with the particle-dynamics surface values (options.viscosity.dem:
    roughness 5 nm, closest approach 1 nm, bound layer 0 by default) so that one set of surface values describes
    both the flow and the contacts. The mesh raises it to GAP_FLOOR of its spacing if it is thinner (tetfem)."""
    o = spec["options"]
    v = o.get("tet_film_nm", "auto")
    if v != "auto":
        return float(v) * 1e-3, f"{float(v):g} nm (set)"
    dem = ((o.get("viscosity") or {}).get("dem") or {})
    rough = float(dem.get("roughness_nm", 5.0))
    hmin = float(dem.get("hmin_nm", 1.0))
    bound = float(dem.get("bound_nm", 0.0))
    dmin_nm = None
    parts = (ginfo or {}).get("particles") or {}
    if len(parts.get("codes", [])):
        from . import shapes as SH
        meta = (ginfo or {}).get("poly_meta")
        try:
            dmin_nm = 1000.0 * float(min(SH.min_dim(int(c), P, meta) for c, P in zip(parts["codes"], parts["P"])))
        except Exception:                                            # noqa: BLE001
            dmin_nm = None
    r_eff = rough if dmin_nm is None else min(rough, FILM_ROUGH_FRACTION * dmin_nm)
    t0 = max(hmin, 2.0 * bound, r_eff)
    why = (f"Auto: {t0:.3g} nm = max(closest approach {hmin:g}, 2 x bound layer {bound:g}, roughness {rough:g}"
           + (f" capped at 1 % of the finest particle {dmin_nm:.4g} nm" if dmin_nm is not None and r_eff < rough else "")
           + ")")
    return t0 * 1e-3, why


# the memory of a solve on the tetrahedral mesh per tetrahedron, bytes (measured 2026-12-25: 150-250 heat or current;
# stress about three times it) and the tetrahedra a leaf of the octree becomes in a necked packing
NECK_TET_BYTES, NECK_TETS_PER_LEAF = (250, 800), 30


def _neck_levels(geo, spec, h_um, res, log):
    """(halvings of the voxel, further levels at the contacts) of the graded mesh of a sintered structure: the cells at
    the contacts at most 0.4 of the median neck radius x and 1.3 x^2 / R (the gap beside a small neck is thin). A cubic
    lattice of spheres with necks of 0.138 R: +10 % with cells of 0.05 R, +1 % with 0.025 R, converged with 0.0125 R; 638
    spheres with necks of 0.76 R: -2.4 % with 2.8 cells across a neck's radius against 5.6. Where that mesh would not fit
    half the free memory, small necks become contact elements of their radius (Holm's constriction 1 / (2 sigma x), the
    spreading the mesh carries taken off; contacts.py) on a mesh that resolves the particles, and the log says so."""
    nk = geo["ginfo"]["necks"]
    x_n = float(nk["x_med"])
    want = min(x_n / 2.5, 1.3 * x_n ** 2 / float(np.median(nk["R"])))
    k = int(np.clip(math.ceil(math.log2(max(h_um / want, 1e-9)) - 1e-9), 0, 3))
    try:
        import psutil
        free = psutil.virtual_memory().available
    except Exception:                                                    # noqa: BLE001
        free = 8e9
    lim = 0.5 * free / NECK_TET_BYTES[1 if {"cte", "mechtest"} & set(spec["analyses"]) else 0] / NECK_TETS_PER_LEAF
    while True:
        near = max(0, int(TM.plan(geo["N"], h_um, geo["ginfo"], nz=geo.get("nz"), res=res, refine=k)[3].min()))
        cell = h_um / 2 ** k
        while near > 0 and 2 * cell <= want:
            near, cell = near - 1, 2 * cell
        n, _ = TM.count_cells(geo["N"], h_um, geo["ginfo"], nz=geo.get("nz"), res=res, refine=k, contact=near)
        if n <= lim or k == 0:
            break
        k -= 1
    if n > lim and near > 0:
        near, cell = near - 1, 2 * cell
    nk["as_contacts"] = bool(cell > 1.35 * want and x_n / float(np.median(nk["R"])) < NECK_SPOT_MAX)
    if nk["as_contacts"]:
        k, near = 0, 0
        log(f"    necks finer than the mesh can cut in this memory (cells of {cell:.3g} µm, {want:.3g} µm needed for the median neck radius "
            f"of {x_n:.3g} µm): every neck is a contact element of its own radius")
        return k, near
    log(f"    mesh at the necks: cells of {cell:.3g} µm, {x_n / cell:.1f} across the median neck radius of {x_n:.3g} µm"
        + ("" if cell <= 1.01 * want else f" ({want:.3g} µm asked for; more free memory, a smaller box or a finer voxel gives it)"))
    return k, near


def _tet_build(geo, spec, h_um, log, split=None):
    """The body-fitted mesh of the run, made once and kept in geo (options.tet_mesh: on the lattice of the voxel
    corners, or graded by the particles' sizes). split: the phases whose particle-matrix interfaces carry a thermal
    resistance - a mesh of their own, kept beside the plain one (the elasticity and the other properties do not
    split them)."""
    key = "mesh" if not split else "mesh_split:" + ",".join(str(i) for i in sorted(split))
    if geo.get(key) is None:
        o = spec["options"]
        mat_of = {t["phase"]: li for li, t in enumerate(geo["table"]) if t["kind"] == "core"}
        mats = [mat_of.get(i, 0) for i in range(len(geo["gen_phases"]))]
        # a neck that depends on the pair's size (sintering): neck x (r_small / r_ref)^-p
        law = (float(o["tet_neck_ref_um"]), float(o.get("tet_neck_exp", 2.0 / 3.0))) if o.get("tet_neck_ref_um") else None
        t0_um, why = film_t0(spec, geo["ginfo"])
        if "t0_note" not in geo:
            geo["t0_note"] = why
            log(f"    thinnest resin film between particles: {why}")
        kw = dict(nz=geo.get("nz"), log=log, neck=float(o.get("tet_neck", 0.0)), neck_law=law,
                  neck_keep=o.get("tet_neck_volume", "keep") != "add", overlap=o.get("tet_overlap", "separate"), split_phases=set(split or ()), t0_um=t0_um)
        res = tet_res(spec)
        mode, ref, near = o.get("tet_mesh", "auto"), o.get("tet_refine", "auto"), int(o.get("tet_contact", 0))
        x_n = float((geo["ginfo"].get("necks") or {}).get("x_med") or 0.0)
        if x_n > 0 and mode != "lattice" and ref in (None, "auto") and not near:
            mode = "graded"
            ref, near = _neck_levels(geo, spec, h_um, res, log)
        if mode == "auto":
            # the graded octree where it saves; its finest cell the voxel, so that it is never finer than the
            # lattice and its surfaces carry res cells across each particle (at most the voxel's resolution)
            ref = 0
            try:
                n_g, n_u = TM.count_cells(geo["N"], h_um, geo["ginfo"], nz=geo.get("nz"), res=res, refine=0,
                                          contact=int(o.get("tet_contact", 0)), neck=float(o.get("tet_neck", 0.0)),
                                          neck_law=law)
                frac = n_g / max(n_u, 1)
            except Exception as e:                                       # noqa: BLE001
                n_g, n_u, frac = 0, 0, 1.0
                log(f"    tetrahedral mesh Auto: the graded cells could not be counted ({e}); the lattice")
            mode = "graded" if frac < AUTO_GRADED_CELLS else "lattice"
            if n_u:
                log(f"    tetrahedral mesh Auto: {mode} - the graded octree has {n_g:,} cells against {n_u:,} voxels "
                    f"({100 * frac:.0f} %; graded below {100 * AUTO_GRADED_CELLS:.0f} %, where it has a quarter fewer "
                    f"tetrahedra or better), {res:g} cells across a particle's smallest dimension")
        if mode == "graded":
            geo[key] = TM.build_mesh(geo["N"], h_um, geo["ginfo"], geo["gen_phases"], mats,
                                     res=res, refine=None if ref in (None, "auto") else int(ref), contact=near, **kw)
        else:
            geo[key] = TF.build_mesh(geo["N"], h_um, geo["ginfo"], geo["gen_phases"], mats, **kw)
    return geo[key]


# Auto chooses the graded mesh below this share of graded cells to voxels. Measured 2026-12-08 (same voxel, the
# finest cell the voxel): cells 27 / 46 / 62 % of the voxels gave 57 / 79 / 93 % of the lattice's tetrahedra
# (15 vol% voids in solder; alumina 50 vol% 3-8 um; silica 50 vol% 12-32 um), at 0.05-0.4 % from its values
AUTO_GRADED_CELLS = 0.42
TET_RES_AUTO = {"fast": 6.0, "standard": 10.0, "accurate": 14.0}


def tet_res(spec):
    """Cells across a particle's smallest dimension on the graded mesh: the option, or by the accuracy level (the
    voxels the level puts across the smallest particle: Fast 6, Standard 10, Accurate 14)."""
    r = spec["options"].get("tet_res", "auto")
    if r in (None, "auto"):
        return TET_RES_AUTO.get(spec["rve"].get("quality", "standard"), 10.0)
    return float(r)


def _tet_info(m):
    """What a result keeps of the mesh it was solved on."""
    out = {k: (float(m[k]) if isinstance(m[k], float) else int(m[k])) for k in
           ("n_nodes", "n_cut", "n_film_edges", "n_film_tets", "n_clamped", "film_gap_um", "seconds")}
    out["n_tets"] = int(len(m["tets"]))
    out["n_vertices"] = int(len(m["points"]))
    out["neck"] = float(m.get("neck", 0.0))
    out["n_bonded"] = int(m.get("n_bonded", 0))
    if m.get("neck_content"):
        out["neck_content"] = dict(m["neck_content"])
    out["overlap"] = m.get("overlap", "merged")
    out["n_separated"] = int(m.get("n_separated", 0))
    out["n_iface"] = int(len(m.get("iface") if m.get("iface") is not None else []))
    out["t0_nm"] = float(1000.0 * m["t0_um"]) if m.get("t0_um") is not None else None
    if m.get("graded"):
        out.update(graded=True, finest_um=float(m["finest_um"]), coarsest_um=float(m["coarsest_um"]),
                   n_cells=int(m["n_leaves"]), levels=[int(v) for v in m["levels"]])
    return out


def _cond_solve(key, labels, vals, spec, h_um, backend, prog, log, event, should_stop,
                viewer, first, rpair=None, cmask=None, rcpair=None, pre=None, aniso=None, geo=None, bridges=None):
    """geo: {"ginfo", "gen_phases", "N", "nz", "table"} - what the body-fitted tetrahedral mesh is made of
    (options.cond_method = "tet"); its "mesh" is built once and kept there for the other properties. bridges: the
    sub-voxel bridges of these labels (voxel_bridges) for the finite volume, or None."""
    info = COND[key]
    iface = rpair is not None or rcpair is not None
    backend = cond_backend_of(spec, backend, key)
    tet_first = backend.partition("+")[0] == "tet"
    if aniso is not None and not iface:
        log(f"    {info['title']}: anisotropic materials -> the periodic finite volume with their tensors")
        backend = "fv"
    elif aniso is not None and tet_first:
        log(f"    {info['title']}: anisotropic materials -> the periodic finite volume with their tensors and "
            f"face resistances (the tetrahedral elements carry isotropic materials)")
        backend = "fv"
    # (a resin-film table alone does not move a property off the FEM: the mesh carries its own films; up to 5.17.1
    # the permittivity chosen on the FEM went to the voxels whenever the voxel films were drawn)
    if (iface and not tet_first) or (tet_first and key not in ("thermal", "electrical")
                                     and _entered_resistances(rpair, rcpair)):
        # An interface resistance lives on voxel faces. The finite-volume
        # operator has faces; PuMA's finite elements share nodes across them
        # and cannot carry it, so these solves use the periodic FV (AMReX's grid or the built-in one).
        # (The tetrahedral elements carry the thermal ones on the true surfaces, and the electrical contact
        # resistance on the contacts of touching particles.)
        why = ("interface resistances set" if _entered_resistances(rpair, rcpair)
               else "resin films between touching particles (5.5)")
        log(f"    {info['title']}: {why} -> the periodic finite volume with face resistances")
        backend = "fv"
    primary, _, check = backend.partition("+")
    tet_sys = {}
    tet_mesh = None
    r_int_l = r_c_l = None
    if primary == "tet":
        why = "the structure's particles are not at hand" if geo is None else TF.supported(spec, geo["ginfo"], geo["table"])
        if why:
            log(f"    {info['title']}: the tetrahedral mesh cannot be made ({why}) -> the periodic finite volume")
            primary, check = "fv", ""
        else:
            split = set()
            if key == "thermal" and iface:
                # the interface and contact resistances on the true surfaces: the particle-matrix interfaces of
                # the phases with an R_int get their own vertices, the films between particles R_c in series
                r_int_l, r_c_l, split = thermal_resistances(spec)
            tet_mesh = _tet_build(geo, spec, h_um, log, split=split)
    dirs = spec["options"]["directions"]
    cap = spec["options"]["contrast_cap"]
    tol = spec["options"]["tol"]
    cache = {}
    T = np.full((3, 3), np.nan)
    energy, stats = {}, []
    policies = {}
    field_stats = {}
    e_net = None
    c_net = None
    if primary == "tet":
        # the contacts between particles (8.10): one network of the structure, for every property on the mesh
        c_net = contact_network(spec, geo, tet_mesh, labels, log)
        # no network at all: neither contact elements nor pairs the mesh joins itself (a paste whose overlap is
        # permitted reaches Z through its joints alone, and they cross the cell)
        if not len(c_net["sel"]) and not len(c_net["joined"][0]):
            c_net = None
    # the electrical contact model is that of conductive particles in an insulating matrix; a conductive matrix
    # (solder with voids, sintered silver) carries the current itself (solder with 15 % voids had gone to 6e-18 S/m)
    if (c_net is not None and key == "electrical"
            and float(np.asarray(vals, float)[0]) < 1e-3 * float(np.max(vals))):
        e_net = electrical_subnet(spec, c_net, _particle_values(geo, vals), float(np.asarray(vals, float)[0]), log)
    elif primary == "tet" and key == "electrical" and float(np.asarray(vals, float)[0]) < 1e-3 * float(np.max(vals)):
        # no contact at all: nothing crosses the resin
        e_net = {"wraps": [False, False, False], "sigma_network_est": 0.0, "none": True}
    c_used = None
    # the sub-voxel bridges on the finite volume (gap voxels, contact links): their labels, values per axis and tables
    bri = None
    if bridges is not None and primary == "fv" and tuple(bridges["labels"].shape) == tuple(labels.shape):
        bri = bridged_inputs(bridges, spec, key, vals, rpair, rcpair, aniso)
        note = bridged_note(bridges, key, bri)
        if note and not all((key, d) in (pre or {}) for d in dirs):      # (the batch said it for its solves)
            log(f"    {info['title']}: {note} (sub-voxel bridges)")
    # the finite volume beside the FEM (Also solve with the other method) is the finite volume of a run that chose it
    bri_x = None
    if (bridges is not None and primary == "tet" and check == "fv"
            and tuple(bridges["labels"].shape) == tuple(labels.shape)):
        bri_x = bridged_inputs(bridges, spec, key, vals, rpair, rcpair, aniso)
    bcache, bxcache = {}, {}
    for d in dirs:
        di = "xyz".index(d)
        if bri is not None:
            vb_used, axes_used, policy, lk_used = BR.contrast(bri["labels"], bri["vals"], bri["axes"], bri["links"], di,
                                                              cap, bcache, film=bool(spec["rve"].get("film")),
                                                              edges=bri["edges"])
            v_used = np.asarray(vb_used, float)[:len(vals)]
            if "wraps" in bcache:
                cache["wraps"] = bcache["wraps"]
        else:
            v_used, policy = CD.contrast_policy(labels, vals, di, cap, cache, film=bool(spec["rve"].get("film")))
        if e_net is not None:
            # the contrast policy of the FEM by its own contact network, not by the voxels' (whose contacts are
            # the voxel faces): through a network that crosses the cell the resin is raised to max / cap, else the
            # particles are lowered to min x cap
            vv = np.maximum(np.asarray(vals, float), float(np.max(vals)) * 1e-30)
            if float(vv.max() / vv.min()) <= cap:
                v_used, policy = vv, "none"
            elif e_net["wraps"][di] or (spec["rve"].get("film") and di == 2 and e_net["wraps"][2]):
                # the resin raised for the solver, but far below what the network carries: max / cap alone left
                # it 1 % of a network with contact resistances (silver, R_c,e 1e-12 ohm m^2: +10 %)
                s_net = float(e_net.get("sigma_network_est") or 0.0)
                floor = vv.max() / cap if s_net <= 0 else min(vv.max() / cap, max(1e-7 * s_net, vv.min()))
                v_used, policy = np.maximum(vv, floor), "network"
            else:
                v_used, policy = np.minimum(vv, vv.min() * cap), "dispersed"
        policies[d] = policy
        how = {"fv": "periodic FV", "fe": "PuMA periodic FE", "puma_fv": "PuMA FV",
               "tet": "body-fitted tetrahedral FE"}[primary]
        if check:
            how += " + " + {"fv": "FV", "fe": "PuMA FE"}[check] + " check"
        prog.stage(f"{info['title']} · {d} direction", f"{how} · contrast policy {policy}",
                   units=0.0 if (key, d) in (pre or {}) else 1.0)

        def cb(tag, it, res, tgt, frac, d=d):
            event("solver", name=f"{info['title']} {d}", it=it, res=res, target=tgt,
                  progress=prog.sub(frac))
        done = (pre or {}).get((key, d))
        if primary in ("fe", "puma_fv"):
            if done is not None:
                r = done
            else:
                r = PB.conductivity(labels, v_used, d, h_um * 1e-6, kind=info["kind"], tol=tol,
                                    progress=cb, log=None, should_stop=should_stop, keep_fields=first,
                                    method="fe" if primary == "fe" else "fv")
                if check == "fv":
                    # an independent periodic FV discretisation of the same RVE
                    try:
                        xc = _fv(spec, labels, v_used, di, h_um, log=log, tol=1e-8, should_stop=should_stop)
                        r["crosscheck"], r["crosscheck_method"] = xc["k_eff"], "fv"
                        del xc
                    except InterruptedError:
                        raise
                    except Exception as e:                           # noqa: BLE001
                        log(f"    (the cross-check FV solve failed: {e})")
            T[:, di] = r["column"]
            pot, flux = r.get("T"), r.get("q")
        else:
            if done is not None:
                r = done
            else:
                def cb_d(it, res, d=d):
                    cb(d, it, res, tol, None)
                if first and _LIVE["dir"] and primary != "tet":
                    cb_d.snapshot = LV.cond_snapshot(LV.Slot(_LIVE["dir"], f"{key}_{d}", f"{COND[key]['title']} {d}"),
                                                     di, bool(spec["rve"].get("film")), LV.LABEL.get(key, "Potential"))
                if primary == "tet":
                    # the same mesh for every property and direction; the matrix once per set of values
                    kv = (key,) + tuple(np.asarray(v_used, float).tolist())
                    if kv not in tet_sys:
                        tet_sys.clear()
                        # electrons cross where two particles touch, not through the resin films between them
                        contact = ({"rc": electrical_contacts_tet(spec), "touch_um": 1.5 * float(tet_mesh["t0_um"])}
                                   if key == "electrical" else None)
                        lk = None
                        if c_net is not None and (key != "electrical" or not e_net.get("none")):
                            # the contacts of the network on the particles' values as used here
                            c_used = conduction_contact_links(spec, c_net, tet_mesh, geo, key, v_used,
                                                              sig_real=vals if key == "electrical" else None,
                                                              r_c=r_c_l if key == "thermal" else None)
                            lk = c_used["links"] if c_used["n"] else None
                        if key == "electrical" and e_net is not None:
                            # the contact elements replace the touching films' metallic contacts (no lattice edge)
                            lk = lk if lk is not None else (np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0))
                        tet_sys[kv] = TF.assemble(tet_mesh, v_used, r_int=r_int_l, r_c=r_c_l, contact=contact,
                                                  links=lk, k_film=film_value(spec, info["prop"]))
                        if c_used is not None and c_used["n"]:
                            unit = {"electrical": "ohm", "thermal": "K/W"}.get(key)
                            rr = (f"median {c_used['R_median']:.3g} {unit} each: " if unit and c_used.get("R_median")
                                  else "")
                            xr = (" and R_c,e" if key == "electrical" and np.any(contact["rc"] > 0) else
                                  " and R_c" if key == "thermal" and r_c_l is not None else "")
                            log(f"    {info['title']}: {_count(c_used['n'], 'contact')} as contact elements ({rr}Holm's "
                                f"constriction of the spot{xr}, the drawn gap closed through the matrix around it)"
                                + ("; every resin film insulates as the resin" if key == "electrical" else "")
                                + (f"; {_count(c_used['short'], 'contact')} of the network found no vertex of a "
                                   f"particle near the contact and stay unjoined" if c_used.get("short") else "")
                                + "; contrast policy " + policy)
                        elif contact is not None:
                            log(f"    {info['title']}: {tet_mesh.get('n_contact_springs', 0):,} interface elements of "
                                f"touching particles (films at the thinnest width) conduct as metallic contacts"
                                + (" with the contact resistance R_c,e" if np.any(contact["rc"] > 0) else "")
                                + "; wider resin films as the resin")
                    r = TF.conductivity(tet_mesh, v_used, di, tol=tol, callback=cb_d, should_stop=should_stop,
                                        fields=bool(first), system=tet_sys[kv], flux_h=h_um * 1e-6)
                    r["method"] = "tet-fe" + ("-interface" if (r_int_l is not None or r_c_l is not None) else
                                              "-contact" if (key == "electrical" or (c_used or {}).get("n")) else "")
                    xq = None
                    if check == "fv":
                        try:
                            if bri_x is not None:
                                vx, ax_x, _, lk_x = BR.contrast(bri_x["labels"], bri_x["vals"], bri_x["axes"], bri_x["links"],
                                                          di, cap, bxcache, film=bool(spec["rve"].get("film")),
                                                          edges=bri_x["edges"])
                                xc = _fv(spec, bri_x["labels"], vx, di, h_um, log=log, tol=tol, should_stop=should_stop,
                                         rpair=bri_x["rpair"], cmask=cmask, rcpair=bri_x["rcpair"],
                                         film=bool(spec["rve"].get("film")),
                                         flux_h=(h_um * 1e-6) if first and d == dirs[0] else None,
                                         aniso=dict(bri_x["aniso"], label_axes=ax_x), links=lk_x)
                            else:
                                xc = _fv(spec, labels, v_used, di, h_um, log=log, tol=tol, should_stop=should_stop,
                                         rpair=rpair, cmask=cmask, rcpair=rcpair,
                                         film=bool(spec["rve"].get("film")),
                                         flux_h=(h_um * 1e-6) if first and d == dirs[0] else None)
                            r["crosscheck"], r["crosscheck_method"] = xc["k_eff"], "fv"
                            xq = xc.get("q")
                            del xc
                        except InterruptedError:
                            raise
                        except Exception as e:                       # noqa: BLE001
                            log(f"    (the cross-check FV solve failed: {e})")
                elif bri is not None:
                    r = _fv(spec, bri["labels"], vb_used, di, h_um, log=log, name=f"{info['title']} {d}", tol=tol,
                            rpair=bri["rpair"], cmask=cmask, rcpair=bri["rcpair"], callback=cb_d,
                            should_stop=should_stop, flux_h=(h_um * 1e-6) if first else None,
                            film=bool(spec["rve"].get("film")), aniso=dict(bri["aniso"], label_axes=axes_used),
                            links=lk_used)
                    r["method"] = ("fv-film" if spec["rve"].get("film") else "fv-anisotropic" if aniso is not None
                                   else "fv-interface") + "-bridged" + FVS.METHOD_SUFFIX.get(r["solver"], "")
                else:
                    r = _fv(spec, labels, v_used, di, h_um, log=log, name=f"{info['title']} {d}", tol=tol, rpair=rpair,
                            cmask=cmask, rcpair=rcpair, callback=cb_d, should_stop=should_stop,
                            flux_h=(h_um * 1e-6) if first else None, film=bool(spec["rve"].get("film")), aniso=aniso)
                    r["method"] = ("fv-film" if spec["rve"].get("film") else "fv-anisotropic" if aniso is not None
                                   else ("fv-interface" if iface else "fv-periodic")
                                   ) + FVS.METHOD_SUFFIX.get(r["solver"], "")
                if check == "fe":
                    # PuMA's periodic finite elements on the same RVE, as the check
                    try:
                        xc = PB.conductivity(labels, v_used, d, h_um * 1e-6, kind=info["kind"], tol=tol,
                                             progress=None, log=None, should_stop=should_stop,
                                             keep_fields=False, method="fe")
                        r["crosscheck"], r["crosscheck_method"] = xc["k_eff"], "fe"
                        del xc
                    except InterruptedError:
                        raise
                    except Exception as e:                           # noqa: BLE001
                        log(f"    (the cross-check PuMA FE solve failed: {e})")
            qt = r.pop("q_tets", None) if primary == "tet" else None
            ut = r.pop("u_tets", None) if primary == "tet" else None
            if qt is not None and first and viewer is not None and d == dirs[0]:
                _tet_figure(key, viewer, tet_mesh, qt, xq if check == "fv" else None, v_used, d, h_um, labels,
                            r["column"][di], r.get("crosscheck"))
            if qt is not None and first and viewer is not None:
                try:
                    _fem_fields(key, viewer, tet_mesh, qt, ut, v_used, d, labels.shape, h_um, log)
                except Exception as e:                               # noqa: BLE001
                    log(f"    (the finite-element view of {COND[key]['title']} {d} failed: {e})")
            del qt, ut
            T[:, di] = r["column"]
            pot = None
            flux = r.pop("q", None)
            if first and r.get("u") is not None:
                u = r.pop("u")
                if r.get("absolute_potential"):
                    pot = u                  # a film between plates: the full field
                else:
                    n = labels.shape[di]
                    shape = [1, 1, 1]
                    shape[di] = n
                    ramp = ((np.arange(n) + 0.5) / n).reshape(shape)
                    pot = ramp + u / n
                del u
        ef = r.get("energy_frac")
        if bridges is not None and ef is not None and len(ef) > len(vals):
            ef = BR.fold(bridges, ef)                # the bridge labels as the materials they stand for
        energy[d] = ef
        stats.append({"direction": d, "policy": policy,
                      **{k: r.get(k) for k in ("iterations", "residual", "target", "converged", "seconds",
                                               "memory_mb", "method", "crosscheck", "crosscheck_method")}})
        log(f"    {info['title']} {d}: {T[di, di]:.6g} {info['unit']}  "
            f"({r.get('seconds', 0):.1f} s, {r.get('iterations')} iterations"
            + FVS.ran_on(r) + ")")
        if first and viewer is not None and pot is not None:
            st_f = _cond_fields(key, viewer, labels, spec["labels"], vals, pot, flux, d, h_um,
                                with_vectors=(d == dirs[0]))
            if d == dirs[0]:
                field_stats = st_f
        del pot, flux, r
        prog.end()
    out = {"tensor": T, "energy": energy, "stats": stats, "policies": policies,
           "percolation": cache.get("wraps"), "field_stats": field_stats}
    if primary == "tet":
        out["tet_mesh"] = _tet_info(tet_mesh)
        out["contacts"] = contact_summary(geo.get("contact_net"), c_used,
                                          e_net if key == "electrical" and e_net and not e_net.get("none") else None)
    return out


def contact_summary(net, used=None, e_sub=None):
    """What a result keeps of the contacts between particles: the rule, Z, the network's contacts and those of
    this property."""
    if net is None:
        return None
    ii = net["info"]
    out = {"rule": net["rule"], "set": net.get("set"), "Z": ii.get("Z"), "Z_target": ii.get("Z_target"), "n_contacts": ii.get("n_contacts"),
           "n_particles": ii.get("n_particles"), "touching": ii.get("touching"), "joined": ii.get("joined"),
           "phi": net.get("phi"), "phi_m": net.get("phi_m"), "gap_max_nm": (1000 * ii["gap_max_um"])
           if ii.get("gap_max_um") is not None else None, "spot_nm": (1000 * ii["spot_um"]) if ii.get("spot_um") else None}
    if used is not None:
        out["n_used"] = used.get("n")
        out["R_median"] = used.get("R_median")
    if e_sub is not None:
        out["electrical"] = {"n": e_sub["n"], "Z": e_sub["Z"], "n_particles": e_sub["n_particles"],
                             "wraps": e_sub["wraps"]}
    return out


def _grid(N, nz=None):
    """A grid as text: N³ for a cube, N × N × nz for a film."""
    return f"{N}³" if nz is None else f"{N} × {N} × {nz}"


EXTRAP_MAX = 0.10          # largest change on the finer grid that is extrapolated


def _fine_grid(spec, ginfo, gen_phases, N, h, n_max):
    """The same particles drawn on a 1.5x finer grid: {labels, N, h, nz}, or
    the reason it cannot be drawn."""
    if ginfo.get("shape"):
        return ("the box that shrank along z only is not redrawn on another grid" if ginfo.get("sintered") else
                "the compressed structure is not redrawn on another grid (its resins and pores flowed there)")
    Nf = int(round(1.5 * N / 2.0)) * 2
    if n_max and Nf > n_max:
        return f"the finer grid ({Nf}³) would exceed the grid limit {n_max}³"
    hf = h * N / Nf
    film = bool(ginfo.get("film"))
    nzf = max(2, int(round(ginfo["T_um"] / hf))) if film else None
    gen_f = GEN.rasterize(Nf, hf, ginfo, gen_phases, nz=nzf)
    if gen_f is None:
        return "a network phase cannot be redrawn on another grid"
    labels_f, _, _ = build_labels(spec, gen_f, ginfo, hf)
    out = {"labels": labels_f, "N": Nf, "h": hf, "nz": nzf}
    if _VOXEL_FILMS["on"]:
        # the resin films of the finer grid's faces (5.16.0): the same pairs, their films where these faces lie
        own_f, _ = GEN.rasterize_owner(Nf, hf, ginfo, gen_phases, nzf)
        kept = {}
        got = voxel_films(spec, ginfo, gen_phases, labels_f, own_f, hf, lambda *a: None, keep=kept)
        if got is not None:
            out["cmask"] = got[0]
            out["film_rn"] = kept.get("rn")
            if _BRIDGES["B"] is not None:
                # the same bridges on the finer grid: the run's model, only the grid changes
                try:
                    out["bridges"] = voxel_bridges(spec, ginfo, labels_f, own_f, hf, got[0], kept)
                except Exception:                                    # noqa: BLE001
                    out["bridges"] = None
    return out


def _resolution_check(spec, ginfo, gen_phases, N, h, need, gas_factor, area_ratio, results, backend, log,
                      should_stop, n_max, pre=None, fine=None, net=None):
    """The conduction-type properties once more, on the same particles drawn on
    a 1.5x finer grid (first direction, same method). Returns
    {key: {direction, N, N_fine, base, fine, change, extrapolated}} or a
    reason string when the check cannot run.

    extrapolated assumes an error proportional to the voxel size (first order,
    as a staircase interface gives): k_inf = k_fine + (k_fine - k_base) / (1.5 - 1).
    On one 50 vol% structure the FV values 0.891 (64^3) and 0.876 (128^3) give
    0.861, the value a third grid (192^3) also points to.

    It is given only while the change stays within EXTRAP_MAX and the value
    within the phases' own range. Particles kept half a voxel apart are
    further apart on the finer grid and lose contacts: 55 vol% of 250 nm
    spheres changed by -38 %, a different structure rather than a
    discretisation error, and the formula gave a negative conductivity."""
    fine = fine if fine is not None else _fine_grid(spec, ginfo, gen_phases, N, h, n_max)
    if isinstance(fine, str):
        return fine
    labels_f, Nf, hf, nzf = fine["labels"], fine["N"], fine["h"], fine["nz"]
    film = bool(ginfo.get("film"))
    nz = ginfo.get("nz") if film else None
    pre = pre or {}
    d = spec["options"]["directions"][0]
    di = "xyz".index(d)
    primary = cond_backend(spec, backend).partition("+")[0]
    out = {}
    for key in COND:
        if key not in need or key not in results:
            continue
        rpair = rcpair = None
        tet_k = key == "thermal" and thermal_backend(spec, backend).partition("+")[0] == "tet" and \
            TF.supported(spec, ginfo, spec["labels"]) is None and not any(M.k_axes(t["props"]) for t in spec["labels"])
        if tet_k:
            # the tetrahedral FEM again on the mesh of the finer grid (the same particles, their true surfaces)
            vals = thermal_values(spec, gas_factor)
            r_int_l, r_c_l, split = thermal_resistances(spec)
            t0 = time.time()
            geo_f = {"ginfo": ginfo, "gen_phases": gen_phases, "N": Nf, "nz": nzf, "table": spec["labels"]}
            mesh_f = _tet_build(geo_f, spec, hf, lambda *a: None, split=split)
            # the contacts of the run's network on the finer mesh (the same pairs: only the mesh changes)
            lk_f = None
            if net is not None and len(net["sel"]):
                cl = conduction_contact_links(spec, net, mesh_f, geo_f, "thermal", vals, r_c=r_c_l)
                lk_f = cl["links"] if cl["n"] else None
            kf = float(TF.conductivity(mesh_f, vals, di, tol=spec["options"]["tol"], should_stop=should_stop,
                                       system=TF.assemble(mesh_f, vals, r_int=r_int_l, r_c=r_c_l, links=lk_f,
                                                         k_film=film_value(spec, "k")))["k_eff"])
            del mesh_f, geo_f
            kb = float(results[key]["tensor"][di, di])
            change = kf / kb - 1.0 if kb else 0.0
            # the FEM converges at second order on smooth surfaces and slower at the contacts: no extrapolation
            out[key] = {"direction": d, "N": N, "N_fine": Nf, "grid": _grid(N, nz), "grid_fine": _grid(Nf, nzf),
                        "base": kb, "fine": kf, "change": change, "extrapolated": None, "method": "tet-fe",
                        "extrapolation_note": "the tetrahedral FEM: the finer mesh's value stands as it is",
                        "seconds": time.time() - t0}
            log(f"    resolution check {COND[key]['title']} {d} (tetrahedral FEM): mesh of {_grid(N, nz)} {kb:.6g} → "
                f"{_grid(Nf, nzf)} {kf:.6g} ({100 * change:+.2f} %)")
            continue
        if key == "thermal":
            vals = thermal_values(spec, gas_factor)
            rpair, rcpair = thermal_interfaces(spec, hf, area_ratio)
            if rcpair is not None and fine.get("cmask") is None:
                log(f"    resolution check: {COND[key]['title']} skipped (contact resistances need the contact "
                    f"faces of the finer grid)")
                continue
            if any(M.k_axes(t["props"]) for t in spec["labels"]):
                log(f"    resolution check: {COND[key]['title']} skipped (anisotropic materials need the particles' "
                    f"cells of the finer grid)")
                continue
        else:
            vals = np.array(S.label_values(spec["labels"], COND[key]["prop"]), float)
            if key == "electrical":
                rcpair = electrical_contacts(spec, hf)
                if rcpair is not None and fine.get("cmask") is None:
                    log(f"    resolution check: {COND[key]['title']} skipped (contact resistances need the contact "
                        f"faces of the finer grid)")
                    continue
        cm_f = fine.get("cmask")
        rcpair = (_film_rc(rcpair, vals, rfilm=film_rint(spec, hf) if key == "thermal" else None,
                           v_film=film_value(spec, COND[key]["prop"]), rc_film=key == "thermal",
                           rn=fine.get("film_rn"))
                  if cm_f is not None else None)
        v_used, _ = CD.contrast_policy(labels_f, vals, di, spec["options"]["contrast_cap"], {}, film=bool(spec["rve"].get("film")))
        bri_f = bridged_inputs(fine.get("bridges"), spec, key, vals, rpair, rcpair) if cm_f is not None else None
        t0 = time.time()
        if ("res:" + key, d) in pre:
            kf = pre[("res:" + key, d)]["k_eff"]
        elif bri_f is not None and (primary in ("fv", "tet") or rpair is not None):
            vb_f, ax_f, _, lk_f = BR.contrast(bri_f["labels"], bri_f["vals"], bri_f["axes"], bri_f["links"], di,
                                              spec["options"]["contrast_cap"], {}, film=film, edges=bri_f["edges"])
            kf = _fv(spec, bri_f["labels"], vb_f, di, hf, log=log, tol=spec["options"]["tol"], rpair=bri_f["rpair"],
                     cmask=cm_f if bri_f["rcpair"] is not None else None, rcpair=bri_f["rcpair"],
                     should_stop=should_stop, film=film, aniso=dict(bri_f["aniso"], label_axes=ax_f),
                     links=lk_f)["k_eff"]
        elif primary in ("fv", "tet") or rpair is not None:
            # (the tetrahedral elements: the voxel solve on the finer grid stands beside them as a second opinion)
            kf = _fv(spec, labels_f, v_used, di, hf, log=log, tol=spec["options"]["tol"], rpair=rpair,
                     cmask=cm_f if rcpair is not None else None, rcpair=rcpair,
                     should_stop=should_stop, film=film)["k_eff"]
        else:
            kf = PB.conductivity(labels_f, v_used, d, hf * 1e-6, kind=COND[key]["kind"], tol=spec["options"]["tol"],
                                 should_stop=should_stop, keep_fields=False,
                                 method="fe" if primary == "fe" else "fv")["k_eff"]
        kb = float(results[key]["tensor"][di, di])
        change = kf / kb - 1.0 if kb else 0.0
        extrap = kf + (kf - kb) / 0.5
        fin = np.asarray(v_used, float)[np.isfinite(v_used)]
        ok = abs(change) <= EXTRAP_MAX and (fin.size == 0 or float(fin.min()) <= extrap <= float(fin.max()))
        why_not = None if ok else (
            f"the change exceeds {100 * EXTRAP_MAX:.0f} %: contacts or gaps differ between the two grids, "
            f"which a first-order correction does not describe")
        out[key] = {"direction": d, "N": N, "N_fine": Nf, "grid": _grid(N, nz), "grid_fine": _grid(Nf, nzf),
                    "base": kb, "fine": float(kf), "change": change,
                    "extrapolated": float(extrap) if ok else None, "extrapolation_note": why_not,
                    "seconds": time.time() - t0}
        log(f"    resolution check {COND[key]['title']} {d}: {_grid(N, nz)} {kb:.6g} → {_grid(Nf, nzf)} {kf:.6g} "
            f"({100*change:+.2f} %), " + (f"extrapolated {extrap:.6g}" if ok else f"not extrapolated ({why_not})"))
    return out


def _vector_layer(viewer, key, vec, mask, d, h_um, label, unit, group, field_key, n_lines=40, faces=None):
    """Arrows and field lines for a solved vector field.

    The magnitude alone does not say where the transport goes; the arrows give
    the direction voxel by voxel and the field lines follow it through the
    structure, which is what makes a conduction or flow result readable at a
    glance.
    """
    if viewer is None or vec is None:
        return None
    from . import streamlines as SL
    D = d.upper()
    viewer.add_vector(key, vec, f"{label} ({D} gradient)", unit, group, field=field_key,
                      note="Arrow length and colour follow the local magnitude")
    try:
        # a flow solved in the pores comes with its velocities through the voxels' faces: its lines start in proportion to
        # the flow and meet no wall; the lines of a conduction field start where it is above its median
        lines, summary = SL.trace(vec if faces is None else faces, mask, h_um, "xyz".index(d), n_lines=n_lines,
                                  faces=faces is not None, periodic=(True, True, not getattr(viewer, "film", False)))
    except Exception:                                                # noqa: BLE001
        return None
    # A set of which almost none crosses pictures the discretisation, not the transport: it is measured and reported, but
    # not drawn.
    summary["published"] = bool(lines and summary.get("n_through", 0) >= max(3, 0.25 * summary.get("n_lines", 0)))
    if summary["published"]:
        viewer.add_paths(key, lines, f"{label} lines ({D} gradient)", group, kind="streamline",
                         summary=summary, note="Integrated from the solved field; colour is the local magnitude",
                         speed_label=f"{label} magnitude", speed_unit=unit)
    return summary


def _tet_figure(key, viewer, mesh, qt, xq, vals, d, h_um, labels, k_fem, k_vox):
    """The flux of a tetrahedral solve on its own mesh for a 3D figure, the voxel cross-check's beside it."""
    di = "xyz".index(d)
    D = d.upper()
    info = COND[key]
    grp = info["group"]
    vals = np.asarray(vals, float)
    mag = np.sqrt((np.asarray(qt, float) ** 2).sum(-1))
    vox = None if xq is None else np.sqrt((np.asarray(xq, float) ** 2).sum(-1))
    log = True
    if key == "thermal":
        label, unit = f"Heat flux magnitude |q| ({D} gradient)", "W/m²"
    elif key == "electrical":
        label, unit = f"Current density magnitude |J| ({D} gradient)", "A/m²"
    else:
        # the local field against the applied one, as in the voxel view
        L_m = labels.shape[di] * h_um * 1e-6
        mag = mag / vals[mesh["mat"]] * L_m
        if vox is not None:
            vox = vox / vals[labels] * L_m
        label, unit, log = (f"Local field enhancement {'|E|/E0' if key == 'dielectric' else '|H|/H0'} ({D} field)", "-",
                            False)
    u = info["unit"]
    viewer.add_tet(f"{key}_{d}_mesh", mesh, mag, label, unit, grp, log=log, voxel=vox,
                   voxel_title=(f"Finite volume on the voxels: {k_vox:.3g} {u}" if k_vox is not None else ""),
                   mesh_title=f"Finite elements on the mesh fitted to the particles: {k_fem:.3g} {u}")


def _fem_fields(key, viewer, mesh, qt, ut, vals, d, shape, h_um, log):
    """The fields of a tetrahedral conduction solve on the mesh itself, for the viewer's FEM style (5.11.0):
    the flux (or the local field) and the potential of every tetrahedron, each paired with the voxel field of
    the same quantity (`of`), with which the viewer swaps it."""
    di = "xyz".index(d)
    D = d.upper()
    grp = COND[key]["group"]
    mag = np.sqrt((np.asarray(qt, float) ** 2).sum(-1))
    fe = " — finite elements"
    if key == "thermal":
        viewer.add_fem(f"thermal_{d}_q_fem", mesh, mag, f"Heat flux magnitude |q| ({D} gradient){fe}", "W/m²", grp,
                       of=f"thermal_{d}_q", logf=log)
        if ut is not None:
            viewer.add_fem(f"thermal_{d}_T_fem", mesh, ut, f"Temperature ({D} gradient, ΔT = 1 K){fe}", "K", grp,
                           of=f"thermal_{d}_T", ramp_axis=di)
    elif key == "electrical":
        viewer.add_fem(f"electrical_{d}_J_fem", mesh, mag, f"Current density magnitude |J| ({D} gradient){fe}", "A/m²",
                       grp, of=f"electrical_{d}_J", log=True, logf=log)
        if ut is not None:
            viewer.add_fem(f"electrical_{d}_V_fem", mesh, ut, f"Electric potential ({D} gradient, 1 V){fe}", "V", grp,
                           of=f"electrical_{d}_V", ramp_axis=di)
    else:
        name = "Electric" if key == "dielectric" else "Magnetic"
        sym = "|E|/E₀" if key == "dielectric" else "|H|/H₀"
        L_m = shape[di] * h_um * 1e-6
        enh = mag / np.asarray(vals, float)[np.asarray(mesh["mat"]).astype(np.int64)] * L_m
        viewer.add_fem(f"{key}_{d}_E_fem", mesh, enh, f"Local field enhancement {sym} ({D} field){fe}", "-", grp,
                       of=f"{key}_{d}_E", logf=log)
        if ut is not None:
            viewer.add_fem(f"{key}_{d}_phi_fem", mesh, ut, f"{name} potential ({D} gradient){fe}", "-", grp,
                           of=f"{key}_{d}_phi", ramp_axis=di)


def _cond_fields(key, viewer, labels, table, vals, pot, flux, d, h_um, with_vectors=True):
    di = "xyz".index(d)
    L_m = labels.shape[di] * h_um * 1e-6
    D = d.upper()
    grp = COND[key]["group"]
    stats = {}
    # scalar fields are written for every solved direction so they can be
    # compared in the viewer; arrows and field lines are three times the size of
    # a scalar field, so they are kept for the first direction only
    vec_viewer = viewer if with_vectors else None
    if key == "thermal":
        viewer.add_field(f"thermal_{d}_T", pot, f"Temperature ({D} gradient, ΔT = 1 K)", "K", grp)
        if flux is not None:
            qm = FO.norm3(flux)
            viewer.add_field(f"thermal_{d}_q", qm, f"Heat flux magnitude |q| ({D} gradient)", "W/m²", grp)
            stats["flux"] = _label_stats(qm, labels, table)
            stats["field_lines"] = _vector_layer(vec_viewer, f"thermal_{d}_q", flux, None, d, h_um,
                                                 "Heat flux q", "W/m²", grp, f"thermal_{d}_q")
    elif key == "electrical":
        viewer.add_field(f"electrical_{d}_V", pot, f"Electric potential ({D} gradient, 1 V)", "V", grp)
        if flux is not None:
            jm = FO.norm3(flux)
            viewer.add_field(f"electrical_{d}_J", jm, f"Current density magnitude |J| ({D} gradient)", "A/m²", grp, log=True)
            stats["flux"] = _label_stats(jm, labels, table)
            stats["field_lines"] = _vector_layer(vec_viewer, f"electrical_{d}_J", flux, None, d, h_um,
                                                 "Current density J", "A/m²", grp, f"electrical_{d}_J")
    else:
        name = "Electric" if key == "dielectric" else "Magnetic"
        sym = "|E|/E₀" if key == "dielectric" else "|H|/H₀"
        viewer.add_field(f"{key}_{d}_phi", pot, f"{name} potential ({D} gradient)", "-", grp)
        if flux is not None:
            evec = FO.over_value(flux, labels, L_m / np.asarray(vals, float))
            enh = FO.norm3(evec)
            # The enhancement worth looking at is on the low-permittivity side of
            # each interface, where the field concentrates: the matrix around a
            # high-permittivity filler (measured on the 100^3 dielectric case,
            # 75.6 % of matrix voxels above 1 against 0.23 % of the particle's),
            # but the air inside a hollow particle (up to 1.57 x in the cores).
            viewer.add_field(f"{key}_{d}_E", enh, f"Local field enhancement {sym} ({D} field)", "-", grp,
                             low_side="eps_r" if key == "dielectric" else "mu_r")
            stats["enhancement"] = _label_stats(enh, labels, table)
            stats["field_lines"] = _vector_layer(vec_viewer, f"{key}_{d}_E", evec, None, d, h_um,
                                                 f"{name} field", sym, grp, f"{key}_{d}_E")   # the bar: field magnitude [|E|/E₀]
            del evec
    return stats


# =========================================================================
# thermo-elasticity
# =========================================================================
def _prefetch(box, need, labels, table, spec, h, backend, gas_factor, area_ratio, contact_mask, first,
              log, should_stop, log_dir, event=None, flow=None, prog=None, struct=None, rcheck=None, aniso=None):
    """Run the independent solves of this realisation side by side.

    Everything that does not depend on another solve goes into one pool: the
    conduction-type properties x directions, PuMA's seven elastic load cases,
    the moisture diffusion of each direction, the Stokes and the diffusion
    solve of each direction in the open pores, the EMI admittivity at each
    frequency and direction, and the ray casting. Heavy solves (a Stokes
    direction) and light ones (FV conduction) run at once on the cores of the
    job; each starts when its memory fits beside the ones running. The stages
    that follow then find their solves done.
    Returns ({key: result}, {load: (Ceff, s, t, stats)}); empty when parallel
    solves are off, when there is only one problem or when only one worker
    fits in memory - the stages then solve in turn.
    flow: {"labels", "void", "open"} of the open pore space, or None.
    struct: {"ginfo", "void"} for the structure analyses of the first
    realisation, or None. rcheck: {"fine": the finer grid} when the
    resolution check runs, or None.
    """
    from .solvers import complex_cond as CC
    opts = spec["options"]
    if opts.get("parallel_solves", "auto") == "off":
        return {}, {}
    try:
        # the cores the server's queue granted this run (MPSIM_JOB_CORES),
        # else those it was started with
        threads = int(os.environ.get("MPSIM_JOB_CORES") or os.environ.get("NUMBA_NUM_THREADS") or 0)
    except ValueError:
        threads = 0
    # without a job setting (the command line, a script): every core
    threads = threads or max(1, os.cpu_count() or 1)
    dirs = opts["directions"]
    n_vox = int(labels.size)
    el_used = methods_used(spec)["elastic_method"]           # FANS where the tetrahedral mesh cannot be made
    mem_est = R.memory_estimate(labels.shape[0], set(need) | {"thermal"}, nz=labels.shape[2], elastic=el_used)
    n_pore = (int(np.isin(flow["labels"], list(flow["void"])).sum()) if flow is not None and flow.get("labels") is not None
              else n_vox)
    # memory of one solve of each kind, GB: rve.memory_estimate per voxel;
    # the Stokes flow and the diffusion by the pore voxels, whose multigrid
    # hierarchy they hold (measured on 80^3 at 40 and 90 % pores, 2026-12-23:
    # 2.0-2.1 kB and 0.47-0.50 kB per pore voxel)
    mem_of = {"fv": mem_est.get("conduction", n_vox * 230 / 1e9), "fe": n_vox * 230 / 1e9,
              "elastic": n_vox * R.elastic_bytes(el_used) / 1e9, "stokes": 2150 * n_pore / 1e9,
              "tort": 500 * n_pore / 1e9, "emi": n_vox * 2 * 230 / 1e9, "radiation": n_vox * 16 / 1e9}
    for k in ("morph", "perc", "poros", "network", "grains"):
        mem_of[k] = n_vox * 100 / 1e9
    # the progress units the stages after the batch would have used for the
    # same work (they find it done and take none)
    units_of = {"fv": 1.0, "fe": 1.0, "elastic": 0.0, "stokes": 2.0, "tort": 0.5, "emi": 0.0, "radiation": 0.5,
                "morph": 1.0, "perc": 1.0, "poros": 1.0, "network": 1.0, "grains": 1.0}
    tasks = []
    bnotes = []                         # what the bridges do in each property: said once the batch runs

    def add(fn, kind, t, units=None):
        t["_kind"] = kind
        t["mem_gb"] = mem_of[kind]
        if first and fn is PAR.cond_task and _LIVE["dir"]:
            t["live_dir"] = _LIVE["dir"]
        if fn is PAR.cond_task:
            t["fv_solver"] = opts.get("fv_solver", "auto")          # where the finite volume runs (solvers/fv.py)
            if kind == "fv" and not t.get("_fine"):
                t["mem_gb"] = n_vox * R.fv_bytes(t.get("film"), (t.get("aniso") or {}).get("aid") is not None, t["d"]) / 1e9
        t["_units"] = units_of[kind] if units is None else units
        tasks.append((fn, t))
    for key in COND:
        if key not in need:
            continue
        rpair = rcpair = None
        if key == "thermal":
            vals = thermal_values(spec, gas_factor)
            rpair, rcpair = thermal_interfaces(spec, h, area_ratio)
        else:
            vals = np.array(S.label_values(table, COND[key]["prop"]), float)
            if key == "electrical":
                rcpair = electrical_contacts(spec, h)
        rcpair = _film_rc(rcpair, vals, rfilm=film_rint(spec, h) if key == "thermal" else None,
                          v_film=film_value(spec, COND[key]["prop"]), rc_film=key == "thermal")
        an = aniso if key == "thermal" else None
        be = cond_backend_of(spec, backend, key)
        if be.partition("+")[0] == "tet" and an is None and (key in ("thermal", "electrical")
                                                              or not _entered_resistances(rpair, rcpair)):
            continue          # the tetrahedral mesh is built once in the run's own process (AMG uses its cores)
        if rpair is not None or rcpair is not None or an is not None:
            be = "fv"
        film_run = bool(spec["rve"].get("film"))
        cache = {}
        B = _BRIDGES["B"]
        bri = (bridged_inputs(B, spec, key, vals, rpair, rcpair, an)
               if B is not None and be.partition("+")[0] == "fv" and tuple(B["labels"].shape) == tuple(labels.shape)
               else None)
        if bri is not None:
            note = bridged_note(B, key, bri)
            if note:
                bnotes.append(f"    {COND[key]['title']}: {note} (sub-voxel bridges)")
            bcache = {}
            for d in dirs:
                vb_used, axes_used, _, lk_used = BR.contrast(bri["labels"], bri["vals"], bri["axes"], bri["links"],
                                                    "xyz".index(d), opts["contrast_cap"], bcache, film=film_run,
                                                    edges=bri["edges"])
                add(PAR.cond_task, "fv",
                    {"key": key, "d": d, "kind": COND[key]["kind"], "backend": "fv",
                     "name": f"{COND[key]['title']} {d}", "_bridged": True,
                     "vals": np.asarray(vb_used, float), "voxel_m": h * 1e-6, "tol": opts["tol"],
                     "fields": bool(first), "rpair": bri["rpair"], "rcpair": bri["rcpair"],
                     "cmask": "use" if (bri["rcpair"] is not None and contact_mask is not None) else None,
                     "film": film_run, "bridged": True, "links": lk_used,
                     "aniso": {"label_axes": axes_used, "K": bri["aniso"]["K"],
                               "aid": "use" if bri["aniso"].get("aid") is not None else None}})
            continue
        for d in dirs:
            v_used, _ = CD.contrast_policy(labels, vals, "xyz".index(d), opts["contrast_cap"], cache, film=bool(spec["rve"].get("film")))
            add(PAR.cond_task, "fe" if "fe" in be.split("+") else "fv",
                {"key": key, "d": d, "kind": COND[key]["kind"], "backend": be,
                 "name": f"{COND[key]['title']} {d}",
                 "vals": np.asarray(v_used, float), "voxel_m": h * 1e-6, "tol": opts["tol"],
                 "fields": bool(first), "rpair": rpair, "rcpair": rcpair,
                 "cmask": "use" if (rcpair is not None and contact_mask is not None) else None,
                 "film": film_run,
                 "aniso": None if an is None else {"label_axes": an["label_axes"], "K": an["K"],
                                                   "aid": "use" if an.get("aid") is not None else None}})
    if "cte" in need and backend in ("puma", "puma_fv") and opts.get("elastic_method", "tet") == "puma":
        keep = ("free" if opts.get("thermal_bc") == "free" else "th") if first else None
        tol = 1e-5 if spec["rve"]["quality"] == "fast" else 1e-6
        for load in ("x", "y", "z", "yz", "xz", "xy", "th"):
            add(PAR.elastic_task, "elastic",
                {"load": load, "E": S.label_values(table, "E"), "name": f"Elastic load {load}",
                 "nu": S.label_values(table, "nu"), "alpha": S.label_values(table, "alpha"),
                 "voxel_m": h * 1e-6, "tol": tol,
                 "fields": keep == "free" or (keep == "th" and load == "th")})
    # moisture: the activity of each direction, solved as conduction
    if "moisture" in need:
        P = _moisture_values(table)[4]
        if P.max() > 0:
            cache = {}
            for d in dirs:
                v_used, _ = CD.contrast_policy(labels, P / P.max(), "xyz".index(d), opts["contrast_cap"], cache, film=bool(spec["rve"].get("film")))
                add(PAR.cond_task, "fv",
                    {"key": "moisture", "d": d, "kind": "thermal", "backend": "fv", "name": f"Moisture {d}",
                     "vals": np.asarray(v_used, float), "voxel_m": h * 1e-6, "tol": opts["tol"],
                     "fields": bool(first) and d == dirs[0], "rpair": None, "rcpair": None, "cmask": None,
                     "film": bool(spec["rve"].get("film"))}, units=0.5)
    # the open pore space: Stokes and diffusion of each direction
    if flow is not None and flow.get("labels") is not None:
        wr = CD.wrapping_axes(flow["open"])
        for d in dirs:
            if not wr["xyz".index(d)]:
                continue
            if "permeability" in need:
                add(PAR.stokes_task, "stokes", {"d": d, "void": flow["void"], "voxel_m": h * 1e-6, "tol": opts["tol"],
                                                "name": f"Stokes flow {d}", "_flow": True})
            if "tortuosity" in need:
                add(PAR.tort_task, "tort", {"d": d, "void": flow["void"], "voxel_m": h * 1e-6, "tol": opts["tol"],
                                            "name": f"Diffusion {d}", "fields": bool(first), "_flow": True})
    # EMI: the complex admittivity at every frequency and in-plane direction
    emi_pol = {}
    if first and "emi" in need and opts["emi"].get("method", "complex") == "complex":
        eo = opts["emi"]
        freqs = np.logspace(math.log10(eo["f_min_hz"]), math.log10(eo["f_max_hz"]), int(eo["n_freq"]))
        ebc = "film" if spec["rve"].get("film") else "periodic"
        cache = {}
        edirs = emi_directions(opts)
        from .solvers import cv_gpu as CVG
        on_card = CVG.wanted(n_vox, ebc)                    # the sweep as one task on the GPU (5.18.0)
        sweep = []
        for i, fq in enumerate(freqs):
            X = emi_inputs(spec, table, fq, h, contact_mask)
            for d in edirs:
                if X is None:
                    kap, pol = CC.cap_contrast(labels, CC.admittivity(table, fq), d, cache=cache)
                    t_ = {"kap": kap}
                else:
                    C, pol = CC.cap_contrast_x(X["labels"] if X["bridged"] else labels, X, d, cache=cache)
                    t_ = {"kap": None, "vx": C["vx"], "rcpair": X["rcpair"], "links": C["links"], "cmask": "use",
                          "_bridged": X["bridged"]}
                emi_pol[(i, d)] = pol
                if on_card:
                    sweep.append(dict(t_, i=i, d=d))
                    continue
                add(PAR.emi_task, "emi", dict(t_, i=i, d=d, bc=ebc, tol=min(opts["tol"], 1e-7),
                                              name=f"EMI {fq:.3g} Hz {'xyz'[d]}"),
                    units=1.0 / (len(edirs) * len(freqs)))
        if sweep:
            use = sweep[0].get("cmask")
            add(PAR.emi_batch_task, "emi",
                {"cases": [{k: v for k, v in c.items() if k not in ("cmask", "_bridged")} for c in sweep],
                 "film": ebc == "film", "tol": min(opts["tol"], 1e-7), "_bridged": bool(sweep[0].get("_bridged")),
                 "name": f"EMI, {len(sweep)} complex solves", **({"cmask": use} if use else {})}, units=1.0)
    # the structure analyses of the first realisation
    if first and struct is not None:
        void = list(struct.get("void") or [])
        groups = _phase_groups(table, void)
        if "morphology" in need:
            for gkey, gname, ids in groups:
                add(PAR.struct_task, "morph", {"what": "morph", "gkey": gkey, "ids": ids, "h": h, "fields": True,
                                               "name": f"Size distributions {gname}"})
        if "percolation" in need:
            for gkey, gname, ids in groups:
                add(PAR.struct_task, "perc", {"what": "perc", "gkey": gkey, "ids": ids, "h": h, "dirs": dirs,
                                              "full": gkey != "pores", "fields": True,
                                              "name": f"Percolation {gname}"})
        if "porosimetry" in need and void:
            po = opts["porosimetry"]
            add(PAR.struct_task, "poros", {"what": "poros", "void": void, "h": h, "gamma": po["surface_tension_N_m"],
                                           "theta": po["contact_angle_deg"], "steps": po["steps"], "dirs": dirs,
                                           "name": "Porosimetry"})
        if "pore_network" in need and void:
            add(PAR.struct_task, "network", {"what": "network", "void": void, "h": h, "name": "Pore network"})
        if "grains" in need:
            add(PAR.struct_task, "grains", {"what": "grains", "h": h, "spec": spec, "ginfo": struct["ginfo"],
                                            "table": table, "name": "Grain statistics"})
    # the resolution check: the first direction of each conduction property
    # on the finer grid
    if rcheck is not None and isinstance(rcheck.get("fine"), dict):
        fine = rcheck["fine"]
        d0 = dirs[0]
        primary = cond_backend(spec, backend).partition("+")[0]
        for key in COND:
            if key not in need:
                continue
            rpair = rcpair = None
            if key == "thermal":
                if thermal_backend(spec, backend).partition("+")[0] == "tet":
                    continue      # the finer tetrahedral mesh is solved in the run's own process (resolution_check)
                vals = thermal_values(spec, gas_factor)
                rpair, rcpair = thermal_interfaces(spec, fine["h"], area_ratio)
                if (rcpair is not None and fine.get("cmask") is None) or any(M.k_axes(t["props"]) for t in spec["labels"]):
                    continue
            else:
                vals = np.array(S.label_values(spec["labels"], COND[key]["prop"]), float)
                if key == "electrical":
                    rcpair = electrical_contacts(spec, fine["h"])
                    if rcpair is not None and fine.get("cmask") is None:
                        continue
            rcpair = (_film_rc(rcpair, vals, rfilm=film_rint(spec, fine["h"]) if key == "thermal" else None,
                               v_film=film_value(spec, COND[key]["prop"]), rc_film=key == "thermal",
                               rn=fine.get("film_rn"))
                      if fine.get("cmask") is not None else None)
            v_used, _ = CD.contrast_policy(fine["labels"], vals, "xyz".index(d0), opts["contrast_cap"], {}, film=bool(spec["rve"].get("film")))
            be = "fv" if (primary == "fv" or rpair is not None) else primary
            bri_f = (bridged_inputs(fine.get("bridges"), spec, key, vals, rpair, rcpair)
                     if be == "fv" and fine.get("cmask") is not None else None)
            if bri_f is not None:
                vb_f, ax_f, _, lk_f = BR.contrast(bri_f["labels"], bri_f["vals"], bri_f["axes"], bri_f["links"],
                                            "xyz".index(d0), opts["contrast_cap"], {}, film=bool(spec["rve"].get("film")),
                                            edges=bri_f["edges"])
                add(PAR.cond_task, "fv",
                    {"key": "res:" + key, "d": d0, "kind": COND[key]["kind"], "backend": "fv",
                     "name": f"Resolution check {COND[key]['title']} {d0}",
                     "vals": np.asarray(vb_f, float), "voxel_m": fine["h"] * 1e-6, "tol": opts["tol"],
                     "fields": False, "rpair": bri_f["rpair"], "rcpair": bri_f["rcpair"],
                     "cmask": "fine" if bri_f["rcpair"] is not None else None, "bridged": True,
                     "links": lk_f,
                     "film": bool(spec["rve"].get("film")), "_fine": True, "_bridged": True,
                     "aniso": {"label_axes": ax_f, "K": np.zeros((0, 3, 3)), "aid": None}},
                    units=1.0 / max(1, sum(1 for k in COND if k in need)))
                tasks[-1][1]["mem_gb"] = mem_of["fv"] * fine["labels"].size / max(n_vox, 1)
                continue
            add(PAR.cond_task, "fe" if be == "fe" else "fv",
                {"key": "res:" + key, "d": d0, "kind": COND[key]["kind"], "backend": be,
                 "name": f"Resolution check {COND[key]['title']} {d0}",
                 "vals": np.asarray(v_used, float), "voxel_m": fine["h"] * 1e-6, "tol": opts["tol"],
                 "fields": False, "rpair": rpair, "rcpair": rcpair, "cmask": "fine" if rcpair is not None else None,
                 "film": bool(spec["rve"].get("film")), "_fine": True},
                units=1.0 / max(1, sum(1 for k in COND if k in need)))
            tasks[-1][1]["mem_gb"] = mem_of["fv"] * fine["labels"].size / max(n_vox, 1)
    if first and "radiation" in need and flow is not None and flow.get("void"):
        ro = opts["radiation"]
        add(PAR.radiation_task, "radiation", {"void": flow["void"], "voxel_m": h * 1e-6,
                                              "sources": ro["sources"], "rays": ro["rays"], "name": "Ray casting"})
    if len(tasks) < 2:
        return {}, {}
    # longest first: a Stokes direction or an elastic load case costs many
    # conduction solves, and a pool that takes them last finishes on one
    # busy worker
    tasks.sort(key=lambda t: -PAR.TASK_COST[t[1]["_kind"]])
    costs = [PAR.TASK_COST[t["_kind"]] for _, t in tasks]
    pars = [PAR.TASK_PAR[t["_kind"]] for _, t in tasks]
    # as many workers as the lightest solve allows; the admission below keeps
    # the heavy ones within the free memory
    w_mem = PAR.plan_workers(threads, len(tasks), min(t["mem_gb"] for _, t in tasks))
    workers, th_each = PAR.plan_split(threads, costs, w_mem, pars)
    if workers < 2:
        heavy = max(t["mem_gb"] for _, t in tasks)
        why = (f"only one worker fits in memory (~{heavy:.2f} GB for the largest solve)" if w_mem < 2 else
               f"one solve at a time on all {threads} cores finishes first")
        log(f"    parallel solves: {why}; solving in turn")
        return {}, {}
    # the solves running at once must fit in the memory free now; the idle
    # workers' own memory (~0.1-0.2 GB each, measured) is already counted in
    # what the system reports once the pool is up
    try:
        import psutil
        budget = 0.9 * psutil.virtual_memory().available / 2 ** 30
    except Exception:                                                  # noqa: BLE001
        budget = None
    pool = box.get("pool")
    if pool is None or pool.workers != workers or pool.threads_each != th_each:
        if pool is not None:
            pool.close()
        pool = box["pool"] = PAR.SolvePool(workers, th_each, log_dir, cores=threads)
    lab_path = pool.share(labels)
    labc_path = (pool.share(_BRIDGES["B"]["labels"], "labels_c") if _BRIDGES["B"] is not None
                 and any(t.get("_bridged") for _, t in tasks) else None)
    flow_path = pool.share(flow["labels"], "flow") if any(t.get("_flow") for _, t in tasks) else None
    fine_path = pool.share(rcheck["fine"]["labels"], "fine") if any(t.get("_fine") for _, t in tasks) else None
    fine_c_path = (pool.share(rcheck["fine"]["bridges"]["labels"], "fine_c")
                   if any(t.get("_fine") and t.get("_bridged") for _, t in tasks) else None)
    cm_path = pool.share(contact_mask.astype(np.uint8), "cmask") if contact_mask is not None else None
    fcm_path = (pool.share(rcheck["fine"]["cmask"], "fcmask") if any(t.get("cmask") == "fine" for _, t in tasks)
                else None)
    aid_path = (pool.share(aniso["aid"], "aid") if aniso is not None and aniso.get("aid") is not None
                and any((t.get("aniso") or {}).get("aid") == "use" for _, t in tasks) else None)
    for _, t in tasks:
        t["labels"] = (flow_path if t.get("_flow") else
                       (fine_c_path if t.get("_bridged") else fine_path) if t.get("_fine") else
                       labc_path if t.get("_bridged") else lab_path)
        t["tmp"] = pool.tmp
        if "cmask" in t:
            t["cmask"] = cm_path if t.get("cmask") == "use" else fcm_path if t.get("cmask") == "fine" else None
        if (t.get("aniso") or {}).get("aid") == "use":
            t["aniso"] = dict(t["aniso"], aid=aid_path)
    kinds = {}
    for _, t in tasks:
        kinds[t["_kind"]] = kinds.get(t["_kind"], 0) + 1
    names = {"fv": "FV", "fe": "FE", "elastic": "elastic loads", "stokes": "Stokes", "tort": "diffusion",
             "emi": "EMI", "radiation": "ray casting", "morph": "size distributions", "perc": "percolation",
             "poros": "porosimetry", "network": "pore network", "grains": "grain statistics"}
    log(f"    parallel solves: {len(tasks)} independent problems ("
        + ", ".join(f"{n} {names[k]}" for k, n in kinds.items()) + f") on {workers} workers × {th_each} thread(s)"
        + (f" (memory allows {w_mem})" if w_mem < min(threads, len(tasks)) else ""))
    for n_ in bnotes:
        log(n_)
    t0 = time.time()
    batch_units = sum(t["_units"] for _, t in tasks)
    units_done = [0.0]
    stage_name = "Independent solves side by side"
    stage_detail = f"{len(tasks)} problems on {workers} workers × {th_each} thread(s)"
    if prog is not None:
        prog.stage(stage_name, stage_detail, units=batch_units)

    def done(res, i, n):
        units_done[0] += res.pop("_units", 0.0)
        if prog is not None and event is not None:
            event("stage", name=stage_name, detail=f"{stage_detail} · {i}/{n} done",
                  progress=prog.sub(units_done[0] / batch_units if batch_units else 1.0))
        if "failed" in res:
            log(f"      {i}/{n} {res.get('name') or 'a solve'} failed in the batch ({res['failed']}); "
                f"its stage solves it again")
            return
        kind = res.get("kind")
        what = (f"{res['key']} {res['d']}" if "key" in res else f"elastic load {res['load']}" if "load" in res
                else f"Stokes {res['d']}" if kind == "stokes" else f"diffusion {res['d']}" if kind == "tort"
                else f"EMI {res['i']}/{'xyz'[res['d']]}" if kind == "emi"
                else f"EMI, {len(res['cases'])} complex solves" if kind == "emi_batch"
                else f"{res['what']} {res.get('gkey') or ''}".strip() if kind == "struct" else str(kind))
        sec = (res.get("r", {}).get("worker_seconds") or res.get("r", {}).get("seconds")
               or (res.get("stats") or {}).get("seconds") or 0.0)
        rr = res.get("r") or {}
        how = FVS.ran_on(rr)
        log(f"      {i}/{n} {what} ({sec:.1f} s{how})")
        if res.get("note"):
            log(f"        {res['note']}")

    def progressed(name, it, res, tgt):
        if event is not None:
            event("solver", name=name, it=it, res=res, target=tgt)
    out = pool.run(tasks, should_stop=should_stop, on_done=done, on_progress=progressed, budget_gb=budget)
    log(f"    parallel solves finished in {time.time() - t0:.1f} s")
    if prog is not None:
        prog.end()

    def take(path):
        if not path:
            return None
        a = np.load(path)
        try:
            os.remove(path)
        except OSError:
            pass
        return a
    pre, pre_el = {}, {}
    for res in out:
        if res is None or "failed" in res:
            continue
        kind = res.get("kind")
        if "key" in res:
            r = res["r"]
            for k, pk in (("T", "T_path"), ("q", "q_path"), ("u", "u_path")):
                a = take(res.get(pk))
                if a is not None:
                    r[k] = a
            pre[(res["key"], res["d"])] = r
        elif "load" in res:
            pre_el[res["load"]] = (res["Ceff"], take(res.get("s_path")), take(res.get("t_path")), res["stats"])
        elif kind == "stokes":
            pre[("stokes", res["d"])] = {"K": res["K"], "stats": res["stats"],
                                         "faces": take(res["u_path"])}
        elif kind == "tort":
            r = dict(res["r"])
            r["C"] = take(res.get("C_path"))
            pre[("tort", res["d"])] = r
        elif kind == "emi":
            pre[("emi", res["i"], res["d"])] = {**res["r"], "policy": emi_pol.get((res["i"], res["d"]))}
        elif kind == "emi_batch":
            for c in res["cases"]:
                pre[("emi", c["i"], c["d"])] = {**c["r"], "policy": emi_pol.get((c["i"], c["d"]))}
        elif kind == "radiation":
            pre[("radiation",)] = res["r"]
        elif kind == "struct":
            for line in res.get("lines") or []:
                log(line)
            r = {"res": res["res"]}
            for k in ("lt_path", "field_path"):
                if res.get(k):
                    r[k[:-5]] = take(res[k])
            if res.get("field_paths"):
                r["fields"] = {k: take(p) for k, p in res["field_paths"].items()}
            if "view" in res:
                r["view"] = res["view"]
            pre[(res["what"], res.get("gkey"))] = r
    # the workers keep their imports and allocator pools; the stages after the
    # batch (FANS elasticity on all the job's cores) need that memory back. A
    # later realisation starts a new pool (a few seconds).
    try:
        pool.close()
    finally:
        box.pop("pool", None)
    return pre, pre_el


def _elastic_solve(labels, table, spec, h_um, backend, prog, log, event, should_stop, viewer, first,
                   pre_loads=None, geo=None):
    E = S.label_values(table, "E")
    nu = S.label_values(table, "nu")
    al = S.label_values(table, "alpha")
    # The tolerance is on the relative residual ||r|| / ||b||, which does not
    # depend on the grid or the units: 1e-5 gave C within 2e-6 of the
    # converged value on 48^3 and 96^3; PuMA's own test stopped after one or
    # two iterations there (C11 10x too high) once preconditioned.
    tol = 1e-5 if spec["rve"]["quality"] == "fast" else 1e-6
    method = spec["options"].get("elastic_method", "tet")
    if method == "tet":
        # linear elements on the body-fitted tetrahedral mesh (solvers/tetelast.py); what it cannot mesh goes to FANS
        why = "the structure's particles are not at hand" if geo is None else TF.supported(spec, geo["ginfo"], geo["table"])
        if not why and spec["rve"].get("film"):
            why = "a film is not periodic through its thickness"
        if why:
            log(f"    Elasticity: the tetrahedral mesh cannot be used ({why}) -> voxel finite elements (FANS)")
            method = "fans"
    prog.stage("Elasticity and thermal expansion",
               {"fans": "voxel FE · FFT-preconditioned CG", "puma": f"{backend} FE · MINRES",
                "fft": "FFT (Moulinec-Suquet)", "tet": "body-fitted tetrahedral FE · multigrid CG on all cores"
                }.get(method, method) + " · 7 load cases (6 strains + ΔT)", units=7.0)
    names = {"x": "εxx", "y": "εyy", "z": "εzz", "yz": "γyz", "xz": "γxz", "xy": "γxy", "th": "ΔT"}
    order = ["x", "y", "z", "yz", "xz", "xy", "th"]

    def cb(tag, it, res, tgt, frac):
        k = order.index(tag) if tag in order else 0
        event("solver", name=f"Elastic load {names.get(tag, tag)} ({k+1}/7)", it=it, res=res, target=tgt,
              progress=prog.sub((k + (frac or 0.0)) / 7.0))
    if method == "tet":
        free = spec["options"].get("thermal_bc") == "free"
        mesh = _tet_build(geo, spec, h_um, log)
        tnames = {"xx": "εxx", "yy": "εyy", "zz": "εzz", "yz": "γyz", "xz": "γxz", "xy": "γxy", "th": "ΔT"}

        def cbt(it, res):
            event("solver", name="Elastic loads (7 together, tetrahedral FE)", it=it, res=res, target=tol,
                  progress=prog.sub(min(0.95, it / 80.0)))
        # the contacts between particles (8.10, 12.x): Hertz-Mindlin springs at the spots of the network, and the
        # drawn gap closed through the matrix around them
        ef = elastic_links_for(spec, geo, mesh, labels, log)
        geo["elinks"] = ef
        lk = ef(E, nu) if ef is not None else None
        if lk is not None:
            log(f"    elasticity: {_count(elastic_contact_links(spec, ef.net, mesh, geo, E, nu)['n'], 'contact')} between "
                f"particles as springs (Hertz 2 E* a normal, Mindlin 8 G* a tangential at the spot, bonded at small "
                f"strain; the drawn gap closed through the matrix film around it)")
        need_ = set(spec.get("analyses") or [])
        rt = TE.homogenize(mesh, E, nu, al, tol=tol, progress=cbt, should_stop=should_stop,
                           keep_thermal_stress=bool(first), stress_bc="free" if free else "th", log=log, links=lk,
                           keep_u=bool(first) and "mechtest" in need_, keep_solver="moisture" in need_)
        geo["u_loads"] = rt.pop("u_loads", None)          # for the mechanical test: the same problem at another strain
        stats = [dict(st, load=tnames[k]) for k, st in rt["stats"].items()]
        its = [st["iterations"] for st in rt["stats"].values()]
        log(f"    tetrahedral FE: {rt['n_tets']:,} tetrahedra, {rt['n_dof']:,} unknowns, 7 loads together, "
            f"{min(its)}-{max(its)} iterations ({rt['seconds']:.1f} s)")
        fields = None
        if rt.get("thermal_stress") is not None:
            fields = list(rt.pop("thermal_stress"))          # xx yy zz yz xz xy
        r = {"C": rt["C"], "alpha": rt["alpha"], "sigma_th": rt["sigma_th"], "asymmetry": rt["asymmetry"],
             "stats": stats, "fields": fields, "void_phases": rt["void_phases"], "E_used": rt["E_used"],
             "nu_used": rt["nu_used"], "void_ratio": 1e-4, "method": "tet-fe", "tet_mesh": _tet_info(mesh),
             "contacts": contact_summary(geo.get("contact_net"),
                                         elastic_contact_links(spec, ef.net, mesh, geo, E, nu) if lk is not None else None)}
        sig_t = rt.pop("stress_tets", None)
        vm_vox = None
        if spec["options"].get("crosscheck"):
            # the voxel finite elements beside it (a second opinion on the same structure)
            try:
                import numba
                workers = int(numba.get_num_threads())
            except Exception:                                        # noqa: BLE001
                workers = -1
            rc = FA.homogenize(labels, E, nu, al, tol=tol, workers=workers, should_stop=should_stop,
                               keep_thermal_stress=bool(first), stress_bc="free" if free else "th",
                               films=_el_films(labels, log))
            if rc.get("thermal_stress") is not None:
                ts = rc.pop("thermal_stress")
                vm_vox = np.sqrt(0.5 * ((ts[0] - ts[1]) ** 2 + (ts[1] - ts[2]) ** 2 + (ts[2] - ts[0]) ** 2)
                                 + 3 * (ts[3] ** 2 + ts[4] ** 2 + ts[5] ** 2))
                del ts
            r["crosscheck"] = {"method": "fans", "E": EL.engineering_constants(rc["C"])["E"],
                               "alpha": np.asarray(rc["alpha"][:3], float).tolist(),
                               "C_diag": np.diag(rc["C"]).tolist()}
            log(f"    voxel FE (FANS) beside it: E = {np.round(r['crosscheck']['E'], 3)} GPa, "
                f"α = {np.round(r['crosscheck']['alpha'], 3)} ppm/K")
        if first and viewer is not None and sig_t is not None:
            dT = spec["options"]["delta_T"]
            sc = dT * 1e-3                                   # GPa * ppm = kPa per K -> MPa for dT
            vm_t = np.sqrt(0.5 * ((sig_t[:, 0] - sig_t[:, 1]) ** 2 + (sig_t[:, 1] - sig_t[:, 2]) ** 2
                                  + (sig_t[:, 2] - sig_t[:, 0]) ** 2)
                           + 3 * (sig_t[:, 3] ** 2 + sig_t[:, 4] ** 2 + sig_t[:, 5] ** 2)) * sc
            bc = "free expansion" if free else "constrained"
            Em = float(np.mean(EL.engineering_constants(rt["C"])["E"]))
            viewer.add_tet("cte_vm_mesh", mesh, vm_t, f"Thermal stress, von Mises (ΔT = {dT:g} K, {bc})", "MPa",
                           "Thermo-mechanical", voxel=None if vm_vox is None else vm_vox * sc,
                           voxel_title=("Voxel finite elements (FANS): E = "
                                        f"{float(np.mean(r['crosscheck']['E'])):.3g} GPa" if vm_vox is not None else ""),
                           mesh_title=f"Finite elements on the mesh fitted to the particles: E = {Em:.3g} GPa")
            # the same stresses on the elements for the viewer's FEM style, each beside its voxel field
            try:
                fe = " — finite elements"
                grp_ = "Thermo-mechanical"
                viewer.add_fem("cte_vm_fem", mesh, vm_t, f"Thermal stress, von Mises (ΔT = {dT:g} K, {bc}){fe}", "MPa",
                               grp_, of="cte_vm", logf=log)
                viewer.add_fem("cte_hyd_fem", mesh, (sig_t[:, 0] + sig_t[:, 1] + sig_t[:, 2]) / 3.0 * sc,
                               f"Hydrostatic stress σm (ΔT = {dT:g} K, {bc}){fe}", "MPa", grp_, of="cte_hyd",
                               diverging=True)
                viewer.add_fem("cte_szz_fem", mesh, sig_t[:, 2] * sc, f"Normal stress σzz (ΔT = {dT:g} K, {bc}){fe}",
                               "MPa", grp_, of="cte_szz", diverging=True)
                viewer.add_fem("cte_sxz_fem", mesh, sig_t[:, 4] * sc, f"Shear stress τxz (ΔT = {dT:g} K, {bc}){fe}",
                               "MPa", grp_, of="cte_sxz", diverging=True)
            except Exception as e:                                   # noqa: BLE001
                log(f"    (the finite-element view of the thermal stress failed: {e})")
        del sig_t, vm_vox
    elif method == "fans":
        free = spec["options"].get("thermal_bc") == "free"
        fnames = {"xx": "εxx", "yy": "εyy", "zz": "εzz", "yz": "γyz", "xz": "γxz", "xy": "γxy", "th": "ΔT",
                  "free": "free expansion"}
        forder = ["xx", "yy", "zz", "yz", "xz", "xy", "th", "free"]

        def cbf(tag, it, res):
            k = forder.index(tag)
            event("solver", name=f"Elastic load {fnames[tag]} ({min(k + 1, 7)}/7)", it=it, res=res, target=tol,
                  progress=prog.sub(min(k + 0.5, 6.99) / 7.0))
        try:
            import numba
            workers = int(numba.get_num_threads())
        except Exception:                                            # noqa: BLE001
            workers = -1
        if first and _LIVE["dir"]:
            cbf.snapshot = LV.Multi(_LIVE["dir"], "elastic", "Elasticity, load", "Displacement fluctuation |u| (voxels)")
        films = _el_films(labels, log)
        rf = FA.homogenize(labels, E, nu, al, tol=tol, workers=workers, progress=cbf, should_stop=should_stop,
                           keep_thermal_stress=bool(first), stress_bc="free" if free else "th", log=log, films=films)
        stats = [dict(st, load=fnames[k]) for k, st in rf["stats"].items()]
        its = [st["iterations"] for st in rf["stats"].values()]
        log(f"    FANS: {len(its)} solves, {min(its)}-{max(its)} iterations each "
            f"({sum(st['seconds'] for st in rf['stats'].values()):.1f} s"
            + (", on the GPU (AMReX, cuFFT)" if rf.get("device") == "gpu" else "") + ")")
        if rf.get("worker_note"):
            log(f"    (FANS on the GPU worker failed: {rf['worker_note']} - solved on the CPU)")
        fields = None
        if rf.get("thermal_stress") is not None:
            fields = list(rf.pop("thermal_stress"))
        r = {"C": rf["C"], "alpha": rf["alpha"], "sigma_th": rf["sigma_th"], "asymmetry": rf["asymmetry"],
             "stats": stats, "fields": fields, "void_phases": rf["void_phases"], "E_used": rf["E_used"],
             "nu_used": rf["nu_used"], "void_ratio": 1e-4, "method": "fans",
             "device": rf.get("device", "cpu"), "films": _films_summary(films, labels)}
    elif backend in ("puma", "puma_fv") and method == "puma":
        free = spec["options"].get("thermal_bc") == "free"
        r = PB.thermo_elastic(labels, E, nu, al, h_um * 1e-6, tol=tol, progress=cb, should_stop=should_stop,
                              keep_field=("free" if free else "th") if first else None, pre_loads=pre_loads)
    else:
        def cb2(name, k, it, res):
            event("solver", name=f"Elastic load (FFT) {name}", it=it, res=res, target=tol, progress=prog.sub(k / 7.0))
        r = EL.homogenize(labels, E, nu, al, tol=tol, progress=cb2, should_stop=should_stop)
        r["fields"] = None
        r["method"] = "fft"
    prog.end()
    if first and viewer is not None and r.get("fields"):
        six = r["fields"]
        if len(six) == 2:                                    # PuMA: normal and shear stresses, three values a voxel
            six = [f[..., k] for f in six for k in range(3)]
        dT = spec["options"]["delta_T"]
        bc = "free expansion" if spec["options"].get("thermal_bc") == "free" else "constrained"
        scale = dT * 1e-3          # GPa * ppm = kPa per K -> MPa for dT
        vm, hyd = FO.von_mises(six, scale)
        sz, txz = (np.asarray(six[k] * scale, np.float32) for k in (2, 4))
        grp = "Thermo-mechanical"
        viewer.add_field("cte_vm", vm, f"Thermal stress, von Mises (ΔT = {dT:g} K, {bc})", "MPa", grp)
        viewer.add_field("cte_hyd", hyd, f"Hydrostatic stress σm (ΔT = {dT:g} K, {bc})", "MPa", grp, diverging=True)
        viewer.add_field("cte_szz", sz, f"Normal stress σzz (ΔT = {dT:g} K, {bc})", "MPa", grp, diverging=True)
        viewer.add_field("cte_sxz", txz, f"Shear stress τxz (ΔT = {dT:g} K, {bc})", "MPa", grp, diverging=True)
        r["stress_stats"] = {"von_mises": _label_stats(vm, labels, table),
                             "hydrostatic": _label_stats(hyd, labels, table), "bc": bc}
        del six, sz, txz, vm, hyd
    r.pop("fields", None)
    return r


def _mech_test(labels, table, spec, st, h_um, prog, log, event, should_stop, viewer, mesh=None, elinks=None,
               u_loads=None):
    """The stress fields of the mechanical test (mechtest.py): one solve at
    the test's macroscopic strain - on the tetrahedral mesh of the elasticity
    when it was solved there (5.13.0), FANS otherwise; their statistics per
    region, and the fields for the viewer (von Mises, axial stress and
    strain, axial displacement of the RVE)."""
    mt = spec["options"]["mechtest"]
    E = S.label_values(table, "E")
    nu = S.label_values(table, "nu")
    tol = 1e-5 if spec["rve"]["quality"] == "fast" else 1e-6
    word = {"tension": "Tension", "compression": "Compression"}[mt["mode"]]
    prog.stage("Mechanical test", f"{word} along {mt['axis']} · " + (
        "from the six elastic loads on the tetrahedral mesh" if mesh is not None and u_loads is not None else
        "one solve at the test strain " + ("on the tetrahedral mesh" if mesh is not None else "(FANS)")), units=1.0)
    try:
        import numba
        workers = int(numba.get_num_threads())
    except Exception:                                                    # noqa: BLE001
        workers = -1

    def cb(it, res):
        event("solver", name=f"Mechanical test ({mt['mode']} along {mt['axis']})", it=it, res=res, target=tol,
              progress=prog.sub(0.5))
    Ev = np.asarray(st["E_voigt"], float)
    a = MT.AXES[mt["axis"]]
    b, c = [k for k in range(3) if k != a]
    if mesh is not None:
        rs = TE.strain_state(mesh, E, nu, Ev, tol=tol, progress=cb, should_stop=should_stop,
                             links=elinks(E, nu) if elinks is not None else None, loads=u_loads)
        sbar = rs["sbar"]
        info = {"iterations": rs["iterations"], "residual": rs["residual"], "converged": rs["converged"], "method": "tet-fe",
                "seconds": rs["seconds"]}
        E_used, nu_used = np.asarray(rs["E_used"], float), np.asarray(rs["nu_used"], float)
        # the stress of the tetrahedron at every voxel centre, and the displacement along the load (the mean
        # strain plus the solved fluctuation at the tetrahedron's centroid)
        s = TE.to_voxels(mesh, rs["stress"])
        ua_t = Ev[a] * rs["centroid"][:, a] + rs["u_mean"][:, a]
        ua = TE.to_voxels(mesh, ua_t)[0].astype(np.float32)
        del rs, ua_t
        if s.shape[1:] != labels.shape:
            raise ValueError(f"the mesh's grid {s.shape[1:]} is not the structure's {labels.shape}")
    else:
        sol = FA.FANS(labels, E, nu, None, 1e-4, workers, films=_el_films(labels, log))
        sbar, info, s = sol.solve(Ev, 0.0, tol, 5000, cb, should_stop, keep_stress=True, keep_disp=True)
        u = sol.last_disp
        E_used, nu_used = np.asarray(sol.E_used, float), np.asarray(sol.nu_used, float)
        sol.last_disp = None
        del sol
        # the displacement along the load: the mean strain over the RVE plus the
        # solved fluctuation (nodes at the lower voxel corners, voxel units)
        idx = np.arange(labels.shape[a], dtype=np.float32).reshape([-1 if k == a else 1 for k in range(3)])
        ua = ((Ev[a] * idx + u[a]) * h_um).astype(np.float32)
        del u
    vm, _hyd = FO.von_mises(s, 1e3)                                      # GPa -> MPa
    del _hyd
    saa = (s[a] * 1e3).astype(np.float32)
    # the local axial strain from each region's stress (isotropic regions)
    eaa = FO.axial_strain(s[a], s[b], s[c], labels, E_used, nu_used)
    del s
    nm, _, _, _, pm_ = FO.summary(vm, labels, 1, (99.9,))
    q999 = float(pm_[0, 0]) if nm[0] else None
    stats = {"von_mises": _label_stats(vm, labels, table), "axial_stress": _label_stats(saa, labels, table),
             "axial_strain": _label_stats(eaa, labels, table)}
    if viewer is not None:
        grp = "Mechanical test"
        what = f"{mt['mode']} along {mt['axis']}, {abs(st['stress_MPa']):.3g} MPa"
        ax = mt["axis"]
        viewer.add_field("mt_vm", vm, f"von Mises stress ({what})", "MPa", grp)
        viewer.add_field("mt_saa", saa, f"Axial stress σ{ax}{ax} ({what})", "MPa", grp, diverging=True)
        # one sign through the RVE (the load's): a full colour scale, not a
        # symmetric one; the axial stress can change sign around particles
        viewer.add_field("mt_eaa", 100.0 * eaa, f"Axial strain ε{ax}{ax} ({what})", "%", grp)
        viewer.add_field("mt_ua", ua, f"Displacement along {ax} in the RVE ({what})", "µm", grp)
    del vm, saa, eaa, ua
    sb = (np.asarray(sbar) * 1e3).tolist()
    ref = np.asarray(st["sigma_voigt_MPa"], float)
    dev = float(np.max(np.abs(np.asarray(sb) - ref)) / max(np.max(np.abs(ref)), 1e-30))
    prog.end()
    log(f"    mechanical test: {mt['mode']} along {mt['axis']}, apparent modulus {st['modulus_GPa']:.4g} GPa, "
        f"{st['stress_MPa']:.4g} MPa at strain {100 * st['strain']:.4g} %; matrix von Mises 99.9 % "
        f"{q999 if q999 is None else round(q999, 4)} MPa ({info['iterations']} iterations)")
    return {"state": st, "stats": stats, "solve": info, "sbar_MPa": sb, "mean_stress_dev": dev,
            "matrix_vm_q999": q999}


def _thermomech_solve(labels, table, spec, h_um, gas_factor, area_ratio, contact_mask, prog, log, event,
                      should_stop, viewer, aniso=None):
    """Thermal stress and warpage of the film (solvers/thermomech.py): the
    temperature field of the heat flowing between its faces with the thermal
    analysis's conductivities and interface resistances, the thermal stress
    of every voxel from the stress-free temperature, and the laminate release
    of the film (free, on a substrate, or held flat)."""
    from .solvers import thermomech as TM
    tm = spec["options"]["thermomech"]
    tol = 1e-5 if spec["rve"]["quality"] == "fast" else 1e-6
    k_vals = thermal_values(spec, gas_factor)
    rpair, rcpair = thermal_interfaces(spec, h_um, area_ratio)
    rcpair = _film_rc(rcpair, k_vals, rfilm=film_rint(spec, h_um), v_film=film_value(spec, "k"), rc_film=True)
    sub_name = str((tm.get("substrate") or {}).get("name") or "a substrate").split(" (")[0]
    sup = {"free": "free film", "held": "held flat", "substrate": f"on {sub_name}"}[tm["support"]]
    prog.stage("Thermal stress and warpage",
               f"heat {tm['T_bottom']:g} °C (bottom) → {tm['T_top']:g} °C (top) · stress from {tm['T_ref']:g} °C "
               f"(voxel FE) · laminate release, {sup}", units=3.0)
    if aniso is not None:
        log("    (thermal stress: the anisotropic conductivities are taken at their mean k)")
    frac = {"f": 0.0}

    def pr(tag, f):
        frac["f"] = float(f)

    def cb(name, it, res, tgt):
        event("solver", name=name, it=it, res=res, target=tgt, progress=prog.sub(min(frac["f"] + 0.05, 0.99)))
    B = _BRIDGES["B"]
    bri = (bridged_inputs(B, spec, "thermal", k_vals, rpair, rcpair)
           if B is not None and rcpair is not None and tuple(B["labels"].shape) == tuple(labels.shape) else None)
    out = TM.run(labels, table, h_um, tm, k_vals, rpair=rpair, cmask=contact_mask if rcpair is not None else None,
                 thermal=bri, films=_el_films(labels, log),
                 rcpair=rcpair, log=log, progress=pr, should_stop=should_stop, tol=tol, keep_fields=viewer is not None,
                 compare_uniform=tm["compare_uniform"], callback=cb, fv_mode=spec["options"].get("fv_solver", "auto"))
    f = out.pop("fields", None)
    T = out.pop("T", None)
    if viewer is not None and f is not None:
        grp = "Thermal stress and warpage"
        what = f"from {tm['T_ref']:g} to {tm['T_bottom']:g} / {tm['T_top']:g} °C, {sup}"
        viewer.add_field("tm_vm", f["vm"], f"von Mises stress ({what})", "MPa", grp)
        viewer.add_field("tm_T", T, f"Temperature ({tm['T_bottom']:g} °C bottom, {tm['T_top']:g} °C top)", "°C", grp)
        viewer.add_field("tm_p1", f["p1"], f"Largest principal stress ({what})", "MPa", grp, diverging=True)
        viewer.add_field("tm_sxx", f["sxx"], f"In-plane stress σxx ({what})", "MPa", grp, diverging=True)
        viewer.add_field("tm_szz", f["szz"], f"Through-thickness stress σzz, peeling ({what})", "MPa", grp,
                         diverging=True)
        if f["above"].any():
            viewer.add_field("tm_above", f["above"].astype(np.float32), "Above its Tg (1) or below (0)", "-", grp,
                             categorical=True)
    del f, T
    out["options"] = tm
    prog.end()
    w = out["warpage_um"]
    log(f"    thermal stress and warpage: T {out['T_min']:.4g} … {out['T_max']:.4g} °C, κ {out['kappa_1_m']:.4g} 1/m, "
        f"warpage {w:+.4g} µm over {out['span_mm']:g} mm ({'edges up' if w < 0 else 'edges down' if w > 0 else 'flat'})"
        + (f", uniform {out['uniform']['warpage_um']:+.4g} µm" if out.get("uniform") else "")
        + f" ({out['seconds']:.1f} s)")
    return out


def _joule_solve(labels, table, spec, h_um, gas_factor, area_ratio, contact_mask, prog, log, event,
                 should_stop, viewer):
    """Joule heating of the film (solvers/joule.py): the electric potential
    with every voxel's conductivity at its temperature, the heat of the
    current, the temperature it raises, repeated to a steady state at every
    step of the current or voltage."""
    from .solvers import joule as JH
    from . import bridges as BR
    jo = spec["options"]["joule"]
    sig = np.array(S.label_values(table, "sigma"), float)
    B = _BRIDGES["B"]
    elec = None
    if (B is not None and _VOXEL_FILMS["on"] and contact_mask is not None
            and tuple(B["labels"].shape) == tuple(labels.shape)):
        # (5.17.2) the potential with the films, gap voxels and contact links of the electrical conductivity's
        # solve, and its contrast policy: the conductor connects the faces through those links too. elec_at gives
        # them with every material's conductivity divided by fac (its 1 + TCR (T - 20 C) at its mean temperature):
        # the spot of a contact, on shared faces as across the resin, follows the silver's sigma(T)
        bcache_e = {}
        v_film_e = film_value(spec, "sigma")

        def elec_at(fac):
            fac = np.asarray(fac, float)
            s_t = sig / fac
            rce = _film_rc(electrical_contacts(spec, h_um), s_t,
                           v_film=None if v_film_e is None else v_film_e / float(fac[0]))
            ebi_ = bridged_inputs(B, spec, "electrical", s_t, None, rce)
            v_e, ax_e, pol_e, lk_e = BR.contrast(ebi_["labels"], ebi_["vals"], ebi_["axes"], ebi_["links"], 2,
                                                 spec["options"]["contrast_cap"], bcache_e, film=True,
                                                 edges=ebi_["edges"])
            vx = np.stack([np.asarray(v_e, float)] * 3)
            for li, t_ in (ax_e or {}).items():
                vx[:, int(li)] = t_
            return {"labels": ebi_["labels"], "vx": vx, "rcpair": ebi_["rcpair"],
                    "cmask": contact_mask if ebi_["rcpair"] is not None else None, "edges": lk_e,
                    "policy": pol_e, "bi": ebi_, "v": np.asarray(v_e, float)}
        elec = elec_at(np.ones(len(sig)))
        policy = elec["policy"]
        lat = np.arange(elec["vx"].shape[1])
        for i_, d_ in enumerate(B["desc"]):
            lat[B["nbase"] + i_] = int(d_["lat"])
        elec.update(lat=lat, at=elec_at)
        sig_used = elec["v"][:len(sig)]
        ebi = elec["bi"]
        note_e = bridged_note(B, "electrical", ebi)
    else:
        sig_used, policy = CD.contrast_policy(labels, sig, 2, spec["options"]["contrast_cap"], {}, film=True)
        note_e = ""
    k_vals = thermal_values(spec, gas_factor)
    rpair, rcpair = thermal_interfaces(spec, h_um, area_ratio)
    rcpair = _film_rc(rcpair, k_vals, rfilm=film_rint(spec, h_um), v_film=film_value(spec, "k"), rc_film=True)
    n = len(jo["values"])
    word = "current density" if jo["control"] == "current" else "voltage"
    prog.stage("Joule heating", f"{n} steps of the {word} · potential and temperature solved in turn to 1 mK "
                                f"(σ with temperature) · contrast policy {policy}", units=1.0 + 0.25 * n)
    frac = {"f": 0.0}

    def pr(si, nn):
        frac["f"] = si / max(nn, 1)

    def cb(name, it, res, tgt):
        event("solver", name=name, it=it, res=res, target=tgt, progress=prog.sub(min(frac["f"] + 0.5 / max(n, 1), 0.99)))
    if policy == "dispersed":
        # the contrast limit has lowered the conductor to the matrix's level:
        # no current path between the electrodes, nothing to heat
        why = ("the most conductive phase does not connect the two faces of the film, so no current path joins the "
               "electrodes (a matrix skin at the faces - Domain tab - or too few touching particles)")
        log(f"    Joule heating not computed: {why}")
        prog.end()
        return {"error": why, "steps": [], "policy": policy, "options": jo, "control": jo["control"]}
    bri = (bridged_inputs(B, spec, "thermal", k_vals, rpair, rcpair)
           if B is not None and rcpair is not None and tuple(B["labels"].shape) == tuple(labels.shape) else None)
    if note_e:
        log(f"    Joule heating, electric potential: {note_e} (sub-voxel bridges)")
    out = JH.run(labels, table, h_um, jo, sig_used, k_vals, rpair=rpair, thermal=bri,
                 cmask=contact_mask if rcpair is not None else None, rcpair=rcpair, log=log, progress=pr,
                 should_stop=should_stop, keep_fields=viewer is not None, callback=cb, elec=elec,
                 fv_mode=spec["options"].get("fv_solver", "auto"))
    f = out.pop("fields", None)
    if viewer is not None and f is not None:
        grp = "Joule heating"
        st = out["steps"][f["step"]]
        what = (f"{st['J_A_m2']:.3g} A/m², {st['V']:.3g} V")
        viewer.add_field("jh_T", f["T"], f"Temperature ({what})", "°C", grp)
        viewer.add_field("jh_q", f["q"], f"Joule heat per volume ({what})", "W/m³", grp, log=True)
        viewer.add_field("jh_J", f["J"], f"Current density |J| ({what})", "A/m²", grp, log=True)
        viewer.add_field("jh_phi", f["phi"], f"Electric potential ({what})", "V", grp)
    del f
    out.update({"policy": policy, "sigma_used": sig_used.tolist(), "options": jo})
    prog.end()
    last = out["steps"][-1] if out["steps"] else None
    if last:
        log(f"    Joule heating: {len(out['steps'])} steps, last {last['J_A_m2']:.4g} A/m² at {last['V']:.4g} V, "
            f"T max {last['T_max']:.5g} °C ({last['status']}; {out['seconds']:.1f} s)")
    return out


NU_RUBBERY = 0.45   # Poisson's ratio of a cured resin above Tg (0.45-0.49); B-bar elements keep it lock-free


def _above_tg(labels, table, prog, log, event, should_stop, mesh=None, elinks=None):
    """Elasticity and CTE with every region that has a glass transition in its
    rubbery state (E above Tg, alpha2, nu 0.45): the alpha2 and the hot
    modulus of an EMC, which set warpage and stress at reflow. mesh: the
    tetrahedral mesh of the elasticity below Tg (5.13.0) - the same method
    above and below Tg; FANS with B-bar elements otherwise."""
    from .solvers import fans as FA
    E = list(S.label_values(table, "E"))
    nu = list(S.label_values(table, "nu"))
    al = list(S.label_values(table, "alpha"))
    changed = []
    for i, t in enumerate(table):
        p = t["props"]
        if p.get("E_r") and p.get("alpha2") and E[i] > 0:
            E[i], nu[i], al[i] = float(p["E_r"]), NU_RUBBERY, float(p["alpha2"])
            changed.append(t["name"])
    if not changed:
        return None
    prog.stage("Elasticity above Tg", "rubbery " + ", ".join(changed) + (
        " · 7 load cases on the tetrahedral mesh" if mesh is not None else " · 7 load cases (B-bar)"), units=3.0)
    if mesh is not None:
        # the rubbery matrix (nu 0.45) on the mesh of the solve below Tg: linear tetrahedra on the lattice mesh
        # converge from above at nu 0.49 as at 0.35 (tetelast.py)
        # the contacts between particles with the rubbery matrix around them (the spots are the particles')
        rf = TE.homogenize(mesh, E, nu, al, tol=1e-6, should_stop=should_stop,
                           links=elinks(E, nu) if elinks is not None else None,
                           progress=lambda it, res: event("solver", name="Above Tg (7 loads, tetrahedral FE)", it=it,
                                                          res=res, target=1e-6, progress=None))
        rf["stats"] = {k: dict(v, method="tet-fe") for k, v in rf["stats"].items()}
    else:
        try:
            import numba
            workers = int(numba.get_num_threads())
        except Exception:                                                # noqa: BLE001
            workers = -1
        rf = FA.homogenize(labels, E, nu, al, tol=1e-6, workers=workers, should_stop=should_stop, bbar=True,
                           films=_el_films(labels, log),
                           progress=lambda tag, it, res: event("solver", name=f"Above Tg {tag}", it=it, res=res,
                                                               target=1e-6, progress=None))
    c = EL.engineering_constants(rf["C"])
    prog.end()
    log(f"    above Tg: α = {np.round(rf['alpha'][:3], 2)} ppm/K, E = {np.round(c['E'], 4)} GPa")
    return {"alpha": np.asarray(rf["alpha"]).tolist(), "C": np.asarray(rf["C"]).tolist(),
            "constants": {k: v for k, v in c.items() if k != "S"}, "rubbery": changed,
            "stats": {k: v for k, v in rf["stats"].items()}}


def _emi_se(sig, eps, mu, opts):
    t = opts["thickness_mm"] * 1e-3
    sp = EMI.spectrum(sig, eps, mu, t, opts["f_min_hz"], opts["f_max_hz"])
    f = np.asarray(sp["freq_hz"])
    se_tm = np.asarray(sp["se_db"])
    check = {"available": False}
    try:
        import skrf
        from skrf.media import DefinedGammaZ0
        fr = skrf.Frequency.from_f(f, unit="hz")
        gamma = EMI._gamma(f, eps, mu, sig)
        eta = EMI._eta(f, eps, mu, sig)
        media = DefinedGammaZ0(frequency=fr, gamma=gamma, z0_port=EMI.Z0, z0=eta)
        ntw = media.line(t, unit="m")
        s21 = np.abs(ntw.s[:, 1, 0])
        with np.errstate(divide="ignore"):
            se_rf = -20.0 * np.log10(s21)
        ok = np.isfinite(se_rf) & (se_rf < 250)
        diff = float(np.max(np.abs(se_rf[ok] - se_tm[ok]))) if ok.any() else None
        sp["se_db_skrf"] = [float(x) if np.isfinite(x) else None for x in se_rf]
        check = {"available": True, "version": skrf.__version__, "max_diff_db": diff,
                 "points_compared": int(ok.sum())}
    except Exception as e:                                      # noqa: BLE001
        check = {"available": False, "error": f"{type(e).__name__}: {e}"}
    return sp, check


# =========================================================================
# references and checks
# =========================================================================
def _isotropic_structure(spec):
    """Statistically isotropic: shapes turned at random, and an even dispersion
    (a region, a gradient or a few clusters make it directional on purpose)."""
    if ((spec.get("rve") or {}).get("dispersion") or {}).get("mode", "uniform") != "uniform":
        return False
    # sections and matrix regions layer the RVE on purpose
    if spec.get("matrix_regions") or any(ph.get("section") for ph in spec["phases"]):
        return False
    if (spec.get("rve") or {}).get("arrangement") == "sintered" and spec["rve"].get("sint_constraint") == "film":
        return False                                                 # it shrank along z alone
    return all(ph["shape"] in ("sphere",) + G.NON_PARTICLE or ph["orientation"]["mode"] == "iso"
               for ph in spec["phases"])


def _cond_refs(key, spec, vf_labels, vals):
    table = spec["labels"]
    phi = np.asarray(vf_labels, float)
    lo, hi = AN.wiener(phi, vals)
    refs = {"Wiener bounds": [lo, hi]}
    if key == "thermal":
        # anisotropic materials: bounds per direction - a material along the
        # box axes with its value along that axis, a turned particle with the
        # smallest and largest of its axes (rigorous whatever the turn)
        axes = [M.k_axes(t["props"]) for t in table]
        if any(a is not None for a in axes):
            per = []
            for d in range(3):
                lo_v, hi_v = [], []
                for t, a, v in zip(table, axes, vals):
                    if a is None:
                        lo_v.append(v); hi_v.append(v)
                    elif t["kind"] == "matrix":
                        lo_v.append(float(a[d])); hi_v.append(float(a[d]))
                    else:
                        lo_v.append(float(min(a))); hi_v.append(float(max(a)))
                per.append([AN.wiener(phi, lo_v)[0], AN.wiener(phi, hi_v)[1]])
            refs["_wiener_dir"] = per
    if _isotropic_structure(spec):
        refs["Hashin–Shtrikman"] = list(AN.hashin_shtrikman(phi, vals))
    # the mean-field models take one matrix with the fillers spread through it
    simple = (all(t["kind"] in ("matrix", "core") for t in table)
              and sum(1 for t in table if t["kind"] == "matrix") == 1 and _isotropic_structure(spec))
    if simple:
        km = vals[0]
        phs = []
        for li, t in enumerate(table[1:], start=1):
            ph = spec["phases"][t["phase"]]
            ar = 1.0 if ph["shape"] in ("sphere",) + G.NON_PARTICLE else G.aspect_ratio(ph["shape"], ph["size_um"])
            phs.append({"phi": phi[li], "k": vals[li], "aspect": ar,
                        "orientation": ph["orientation"]["mode"] if ph["shape"] not in ("sphere",) + G.NON_PARTICLE else "iso"})
        refs["Maxwell-Garnett / Mori–Tanaka"] = AN.mori_tanaka(km, phs)
        if all(spec["phases"][t["phase"]]["shape"] == "sphere" for t in table[1:]):
            refs["Bruggeman (EMA)"] = AN.bruggeman(phi, vals)
    return refs


def _interface_resistance(spec):
    """Whether the thermal solve carries interface or contact resistances."""
    return (any(float(ph.get("r_int") or 0) > 0 or float(ph.get("r_contact") or 0) > 0 for ph in spec["phases"])
            or any(float(v or 0) > 0 for v in (spec.get("contact_rc") or {}).values()))


def _cond_checks(key, tensor, refs, spec, stats):
    title = COND[key]["title"]
    out = []
    lo, hi = refs["Wiener bounds"]
    # interface and contact resistances act as further, thin phases of low
    # conductivity: the lower bounds of the phases alone no longer hold (Al/SiC
    # with R_int 1e-8 m2K/W came out below the series bound, as it should)
    upper_only = key == "thermal" and _interface_resistance(spec)
    for i, d in enumerate("xyz"):
        v = tensor[i, i]
        if not np.isfinite(v):
            continue
        if refs.get("_wiener_dir"):
            lo, hi = refs["_wiener_dir"][i]
        ok = (v <= hi * (1 + 1e-3)) if upper_only else (lo * (1 - 1e-3) <= v <= hi * (1 + 1e-3))
        out.append({"id": f"{key}_wiener_{d}", "group": title,
                    "label": f"{d}{d} component within the Wiener bounds" + (" (upper)" if upper_only else ""),
                    "value": v, "target": [lo, hi], "unit": COND[key]["unit"],
                    "status": "pass" if ok else "fail",
                    "note": "Rigorous bounds that every microstructure satisfies"
                            + ("; with interface resistances only the upper one (they add thin phases of low "
                               "conductivity, which can take the value below the lower bound of the phases alone)"
                               if upper_only else "")})
    if "Hashin–Shtrikman" in refs:
        hlo, hhi = refs["Hashin–Shtrikman"]
        diag = [tensor[i, i] for i in range(3) if np.isfinite(tensor[i, i])]
        if diag:
            m = float(np.mean(diag))
            ok = (m <= hhi * (1 + 0.01)) if upper_only else (hlo * (1 - 0.01) <= m <= hhi * (1 + 0.01))
            out.append({"id": f"{key}_hs", "group": title,
                        "label": "Isotropic mean within the Hashin–Shtrikman bounds" + (" (upper)" if upper_only else ""),
                        "value": m, "target": [hlo, hhi], "unit": COND[key]["unit"],
                        "status": "pass" if ok else "warn",
                        "note": "Bounds for statistically isotropic structures; a finite RVE may deviate slightly"})
        if len(diag) == 3:
            spread = (max(diag) - min(diag)) / max(np.mean(diag), 1e-300)
            out.append({"id": f"{key}_iso", "group": title, "label": "Directional scatter of an isotropic structure",
                        "value": spread, "target": 0.05, "unit": "rel",
                        "status": "pass" if spread <= 0.05 else ("warn" if spread <= 0.12 else "fail"),
                        "note": "A large scatter indicates an RVE that is too small or contains too few particles"})
    xs = [(s["direction"], s["crosscheck"], s.get("crosscheck_method")) for s in stats if s.get("crosscheck")]
    diffs = [abs(tensor["xyz".index(d), "xyz".index(d)] / v - 1.0) for d, v, _ in xs if v]
    if diffs:
        worst = max(diffs)
        other = "PuMA periodic finite elements" if xs[0][2] == "fe" else "an independent periodic finite volume"
        out.append({"id": f"{key}_xfv", "group": title, "label": f"Result against {other} on the same RVE",
                    "value": worst, "target": 0.05, "unit": "rel",
                    "status": "pass" if worst <= 0.05 else "warn",
                    "note": "Both discretisations converge to the same value as the voxels get finer, from "
                            "opposite sides (FE high, FV closer); the difference bounds the discretisation error. "
                            "A large one calls for a finer voxel size, or a resolution check."})
    conv = [s.get("converged") for s in stats if s.get("converged") is not None]
    if conv:
        out.append({"id": f"{key}_conv", "group": title, "label": "Linear solver convergence",
                    "value": sum(conv), "target": len(conv), "unit": "directions",
                    "status": "pass" if all(conv) else "fail", "note": ""})
    return out


# =========================================================================
# main entry
# =========================================================================
_GATE = {"fn": None, "done": False}


def set_gate(fn):
    """The server's gate (web/jobs.py): called once, after the structure of the
    first realisation is built and before its first solve; it returns when the
    queue has the memory for the solves, with the cores granted. None: no
    gate (the command line, the self-test)."""
    _GATE.update(fn=fn, done=False)


def _gate(log):
    if _GATE["fn"] is None or _GATE["done"]:
        return
    _GATE["done"] = True
    g = _GATE["fn"]()
    if g and g.get("waited_s", 0.0) > 1.0:
        log(f"   waited {g['waited_s']:.0f} s for the memory to solve; solving on {g['cores']} cores")
    elif g:
        log(f"   solving on {g['cores']} cores")


def run(form, out_dir, log=print, event=None, should_stop=None, limits=None):
    t_start = time.time()
    event = event or (lambda kind, **p: None)
    os.makedirs(out_dir, exist_ok=True)
    fig_dir = os.path.join(out_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    # the live frames of the solves going on (mpsim/live.py), for the browser
    _LIVE["dir"] = os.path.join(out_dir, "live")
    LV.clear(_LIVE["dir"])
    PB.set_log_dir(os.path.join(out_dir, "logs"))

    limits = limits or (form or {}).get("_limits") or {}
    reuse = dict((form or {}).get("_reuse") or {})
    spec = S.normalize(form)
    # A continued run: the analyses already in this folder, on the same inputs,
    # are kept, and only the ones not yet there are computed.
    prev = None
    if reuse.get("append"):
        try:
            with open(os.path.join(out_dir, "result.json"), encoding="utf-8") as fh:
                prev = json.load(fh)
        except (OSError, ValueError):
            prev = None
        # the inputs as that run normalised them before it began (spec.normalized.json, what the server compares
        # too): the spec kept in result.json carries what the run resolved on its way (the overlap Auto's share, a
        # film's thickness), so comparing it never matched - and the run overwrote the folder's earlier results
        old_sig = None
        try:
            with open(os.path.join(out_dir, "spec.normalized.json"), encoding="utf-8") as fh:
                old_sig = run_signature(json.load(fh))
        except (OSError, ValueError):
            old_sig = run_signature((prev or {}).get("spec") or {})
        if prev is not None and (prev.get("preview") or prev.get("error") or old_sig != run_signature(spec)):
            prev = None
    _dump(os.path.join(out_dir, "spec.normalized.json"), spec)
    wanted = set(spec["analyses"])
    kept = set(prev.get("analyses") or []) if prev else set()
    need = S.required_analyses(wanted - kept)
    if "emi" in (wanted - kept) and any(t["props"]["mu_r"] != 1.0 for t in spec["labels"]):
        need.add("magnetic")
    if prev is not None and not need and not spec.get("preview"):
        log(f"== {spec['name']}")
        log("   Every selected analysis is already in this run with the same inputs; nothing is computed again.")
        return _clean({k: prev.get(k) for k in ("name", "elapsed_s", "headline", "check_counts", "backend",
                                                 "loading_short")})
    opts = spec["options"]
    backend = opts["backend"]
    # PuMA is imported (1.4 s) only by a run that uses it
    uses_puma = (bool(need & {"permeability", "tortuosity", "acoustics", "filtration", "radiation", "morphology",
                              "grains", "porosimetry", "pore_network", "percolation"})
                 or (bool(need & set(COND)) and (backend == "puma_fv" or opts.get("cond_method") == "fe"
                                                  or opts.get("crosscheck")))
                 or ("cte" in need and opts.get("elastic_method") == "puma"))
    if backend in ("puma", "puma_fv") and uses_puma and not PB.available():
        log("!! NASA PuMA could not be imported; the built-in verification solvers are used instead: "
            + str(PB.unavailable_reason()))
        backend = "builtin"
    plan = R.plan(_plan_phases(spec), dict(spec["rve"], contacts=spec["options"]["contacts"], particle_gap_vox=spec["options"].get("particle_gap_vox"), **methods_used(spec)), need, limits)
    log(f"== {spec['name']}")
    resolve_overlap_share(spec, plan, log)
    if prev is not None:
        log(f"   Continuing this run: {', '.join(sorted(kept))} kept, {', '.join(sorted(need)) or 'nothing'} added.")
    direct = prev is None and not spec.get("preview") and dem_direct(spec, need)
    if direct:
        log("   Viscosity alone, of particles above 35 vol%: the particle dynamics gives the answer and packs its own "
            "particles, so no voxel RVE is generated (the option 'Also solve the resin flow on the RVE' builds one "
            "for its 3D resin flow)")
    elif plan.get("film"):
        log(f"   Film {plan['L_um']:.4g} × {plan['L_um']:.4g} µm (periodic in x and y) × {plan['T_um']:.4g} µm thick, "
            f"voxel {plan['h_um']:.4g} µm, grid {_grid(plan['N'], plan['Nz'])} "
            f"(level {plan['quality_label']}, {plan['seeds']} realisation(s))")
        # derived per-area quantities refer to the film itself
        opts["thickness_mm"] = plan["T_um"] * 1e-3
    else:
        log(f"   RVE {plan['L_um']:.4g} µm, voxel {plan['h_um']:.4g} µm, grid {plan['N']}³ "
            f"(level {plan['quality_label']}, {plan['seeds']} realisation(s))")
    for n in plan["notes"]:
        log("   · " + n)
    if spec.get("fines"):
        from . import fines as FN
        log("   · " + FN.describe(spec["fines"]))
    for ph in spec["phases"]:
        cut = float((ph.get("dist") or {}).get("vol_above") or 0.0)
        if cut > 0.02:
            log(f"   · {ph['name']}: {100 * cut:.3g} % of its volume lies above d_max and is drawn as the sizes below "
                f"it - a larger RVE with a higher d_max keeps it")
        if ph.get("fines_mode") == "spread" and float((ph.get("dist") or {}).get("vol_below") or 0.0) > 0.02:
            log(f"   · {ph['name']}: {100 * float(ph['dist']['vol_below']):.3g} % of its volume lies below d_min and is "
                f"drawn as the sizes above it (fines 'spread'); 'matrix' keeps them as fines in the resin")
    for c in plan["checks"]:
        if c["status"] != "pass":
            log(f"   [{c['status']}] {c['label']}: {c['value']:.4g} (criterion {c['target']})")
    event("partial", key="plan", value=_clean({k: plan[k] for k in ("N", "h_um", "L_um", "checks", "notes", "seeds",
                                                                     "film", "Nz", "T_um")}))

    seeds = plan["seeds"]
    settle = plan.get("settle")
    settled = (None, None)
    if settle:
        log(f"   Realisations until the means settle: at least {settle['n_min']}, at most {settle['n_max']}, until "
            f"every 95 % confidence interval is within {settle['target_pct']:g} % of its mean")
    dirs = opts["directions"]
    per_seed_units = 1.0 + sum(len(dirs) for k in COND if k in need) \
        + (7.0 if "cte" in need else 0.0) \
        + (2.0 * len(dirs) if "permeability" in need else 0.0) \
        + (0.5 * len(dirs) if "tortuosity" in need else 0.0) \
        + (0.5 * len(dirs) + 1.0 if "moisture" in need else 0.0) \
        + (3.0 / seeds if "thermomech" in need else 0.0) \
        + (5.2 / seeds if "cure" in need else 0.0) \
        + ((1.0 + 0.25 * len(opts["joule"]["values"])) / seeds if "joule" in need else 0.0) \
        + (3.0 if ("cte" in need and opts.get("above_tg")) else 0.0)         + (4.0 if "viscosity" in need else 0.0)         + (4.0 if spec["rve"].get("arrangement") == "sheared" else 0.0)
    vdem = opts["viscosity"]["dem"]
    once_units = (1.0 if "mechtest" in need else 0.0) + \
        (2.0 + (3.0 + vdem["rates"] if vdem["on"] else 0.0) if "viscosity" in need else 0.0) + sum(u for k, u in (("morphology", 1.0), ("porosimetry", 1.0), ("pore_network", 1.0),
                                    ("grains", 1.0), ("radiation", 0.5), ("acoustics", 0.3),
                                    ("percolation", 1.0), ("filtration", 0.7)) if k in need)
    prog = Progress(event, seeds * per_seed_units + once_units + 3.0)

    N, h = plan["N"], plan["h_um"]
    film = bool(plan.get("film"))
    Nz = int(plan["Nz"]) if film else None
    skin = film_skin(spec, plan)
    if plan.get("film") and spec["rve"].get("skin_um") is None and skin == 0:
        log(f"   the film ({plan.get('T_um', 0):.4g} µm) holds its largest spheres only without the default matrix skin of "
            f"one voxel: none is kept, and spheres may touch the faces (Domain - Matrix skin at each face sets one)")
    plan["skin"] = skin if film else None
    h_m = h * 1e-6
    gen_phases = _generator_phases(spec)
    table = spec["labels"]
    void_labels = [i for i, t in enumerate(table) if t["props"]["E"] <= 0]
    gas = opts["gas"]
    realisations = []
    samples = {}
    viewer = None
    results_first = {}
    visc_plan = {}                       # the viscosity's plan, set on the first realisation
    for j_ in list(_LIVE_DEM):           # left over from an earlier run in this process
        j_.cancel()
    checks = list(plan["checks"])
    labels = None
    # a structure that misses its loading and is solved as built (the default from 5.16.0): what each phase reached
    loading_short = None

    pool_box = {}
    # ------------------------------------------------------ live results
    # After every analysis of the first realisation the view is written, a
    # provisional result is saved for the Result Viewer, and the figures of the
    # analysis go to a background process; the browser shows each as it lands.
    live_box = {"fw": None, "figs": {}}

    def figure_done(name, ok, err, sec, title, group):
        if ok:
            live_box["figs"][name] = title
            event("figure", name=name, title=title, group=group, seconds=round(sec, 1))
        else:
            log(f"   (figure {name} failed: {err})")

    def live(tag):
        if not first or viewer is None:
            return
        try:
            meta_l = viewer.finish()
        except Exception as e:                                           # noqa: BLE001
            log(f"   (view not written after {tag}: {e})")
            return
        if live_box["fw"] is None and opts.get("live_figures", True):
            try:
                live_box["fw"] = FWK.FigureWorker(on_done=figure_done)
            except Exception as e:                                       # noqa: BLE001
                log(f"   (figures will be drawn at the end: {e})")
                live_box["fw"] = False
        if live_box["fw"]:
            for item in figure_plan(meta_l):
                live_box["fw"].submit(item["name"], item["kind"], os.path.join(out_dir, "view"), item["req"],
                                      os.path.join(out_dir, "figures", item["name"]), item["title"], item["group"])
        try:
            chk = list(checks)
            p_, comp_, _, _ = aggregate(dict(res_r), realisations + [rinfo], chk)
            partial = {"schema": "mpsim.result/2", "version": __version__, "name": spec["name"], "partial": True,
                       "created": time.strftime("%Y-%m-%d %H:%M:%S"), "elapsed_s": time.time() - t_start,
                       "backend": backend, "analyses": sorted(p_.keys()), "spec": spec, "plan": plan,
                       "versions": live_box.setdefault("versions", backend_versions()),
                       "realisations": realisations + [rinfo], "composition": comp_, "properties": p_,
                       "checks": chk, "headline": headline_numbers(p_, comp_, realisations + [rinfo]), "figures": dict(live_box["figs"]),
                       "view": True, "preview": bool(spec.get("preview")),
                       "check_counts": {s_: sum(1 for c in chk if c["status"] == s_) for s_ in ("pass", "warn", "fail")}}
            _dump(os.path.join(out_dir, "result.partial.json"), _clean(partial))
            event("partial_result", tag=tag, analyses=sorted(p_.keys()))
        except Exception as e:                                           # noqa: BLE001
            log(f"   (provisional result after {tag} not written: {type(e).__name__}: {e})")

    # ------------------------------------------------- aggregation (callable)
    def aggregate(results_first, realisations, checks):
        """Effective properties, composition and checks from the results so
        far. Called once at the end, and after every analysis of the first
        realisation for the provisional result the Result Viewer shows while
        the run goes on (a copy of the checks is passed then)."""
        props = {}
        comp_vf = realisations[0]["vf_labels"]
        rho = sum(v * t["props"]["rho"] for v, t in zip(comp_vf, table))
        mass = [v * t["props"]["rho"] for v, t in zip(comp_vf, table)]
        cp = (sum(m * t["props"]["cp"] for m, t in zip(mass, table)) / rho) if rho > 0 else 0.0
        thick_m = opts["thickness_mm"] * 1e-3
        composition = {"labels": [{"name": t["name"], "kind": t["kind"], "vf": v,
                                   "wt": (m / rho if rho > 0 else 0.0)} for t, v, m in zip(table, comp_vf, mass)],
                       "density": rho, "cp": cp,
                       "porosity": float(sum(comp_vf[i] for i in void_labels)),
                       "target": spec.get("composition")}
        if "porosity" in results_first:
            props["porosity"] = {"title": "Porosity", **results_first["porosity"]}
        # each realisation's own values, beside their mean (two or more)
        seeds_used = [int(z.get("seed", 0)) for z in realisations]

        def by_real(title, rows, labels, unit):
            rows = [[float(v) for v in np.atleast_1d(np.asarray(r_, float))] for r_ in (rows or [])]
            if len(rows) < 2:
                return None
            return {"title": title, "seeds": seeds_used[:len(rows)], "labels": labels, "rows": rows, "unit": unit}

        for key in COND:
            if key not in need or key not in results_first or not samples.get(key):
                continue
            mean, std, ci = _mean_ci(samples[key])
            f0 = results_first[key]
            Tm = f0["tensor"].copy()
            for i in range(3):
                if np.isfinite(Tm[i, i]):
                    Tm[i, i] = mean[i]
            diag = [Tm[i, i] for i in range(3)]
            fin = [x for x in diag if np.isfinite(x)]
            iso = float(np.mean(fin)) if fin else None
            entry = {"title": COND[key]["title"], "unit": COND[key]["unit"],
                     "tensor": Tm, "diag": diag, "iso": iso,
                     "std": std, "ci95": ci, "seeds": samples[key], "refs": f0["refs"],
                     "energy_frac": f0["energy"], "stats": f0["stats"], "policies": f0["policies"],
                     "percolation": f0["percolation"], "values_used": f0["values_used"],
                     "field_stats": f0.get("field_stats") or {}}
            if f0.get("resolution"):
                entry["resolution"] = f0["resolution"]
            if f0.get("tet_mesh"):
                entry["tet_mesh"] = f0["tet_mesh"]           # the body-fitted mesh the values were solved on
            fv_by = {s["direction"]: s.get("crosscheck") for s in f0["stats"]}
            fv_diag = [fv_by.get(d) for d in "xyz"]
            fv_fin = [v for v in fv_diag if v]
            if fv_fin and iso:
                entry["xc_method"] = next((s.get("crosscheck_method") for s in f0["stats"] if s.get("crosscheck")), None)
                entry["fv_diag"] = fv_diag
                entry["fv_iso"] = float(np.mean(fv_fin))
                entry["disc_band"] = [min(iso, entry["fv_iso"]), max(iso, entry["fv_iso"])]
            derived = {}
            # z against the plane from the directions solved (a run of x and z has no y: its x stands for the plane)
            inpl = [float(v) for v in diag[:2] if v is not None and np.isfinite(v)]
            z_ok = diag[2] is not None and np.isfinite(diag[2]) and diag[2] > 0
            if inpl and z_ok:
                derived["anisotropy_inplane_over_z"] = float(np.mean(inpl)) / diag[2]
            if key == "thermal" and wants_thermal_contacts(spec):
                # R_c of every pair of phases that touch, and how many voxel
                # faces carry it (the same filler and two different ones)
                pf = (realisations[0].get("contact_pairs") or {}) if realisations else {}
                rows_c = []
                nph = len(spec["phases"])
                for i_ in range(nph):
                    for j_ in range(i_, nph):
                        if spec["phases"][i_]["shape"] in G.NON_PARTICLE or spec["phases"][j_]["shape"] in G.NON_PARTICLE:
                            continue
                        rows_c.append({"pair": [i_, j_], "names": [spec["phases"][i_]["name"], spec["phases"][j_]["name"]],
                                       "r_c": contact_resistance(spec, i_, j_),
                                       "set": (i_ == j_) or f"{i_}-{j_}" in (spec.get("contact_rc") or {}),
                                       "faces": int(pf.get(f"{i_}-{j_}", 0))})
                entry["contacts"] = rows_c
            if key == "thermal" and iso:
                derived["resistivity_mK_W"] = 1.0 / iso
                derived["area_resistance_mm2K_W"] = thick_m / iso * 1e6
                # through the layer: k_z whenever z was solved beside another direction (z alone is the value above)
                if z_ok and inpl:
                    derived["area_resistance_z_mm2K_W"] = thick_m / diag[2] * 1e6
                if rho > 0 and cp > 0:
                    derived["diffusivity_mm2_s"] = iso / (rho * 1e3 * cp) * 1e6
                    entry["diffusivity_mm2s"] = derived["diffusivity_mm2_s"]
                derived["volumetric_heat_capacity_MJ_m3K"] = rho * 1e3 * cp * 1e-6
                if "knudsen_thermal" in results_first:
                    entry["knudsen"] = results_first["knudsen_thermal"]
            if key == "electrical" and iso:
                derived["resistivity_ohm_m"] = 1.0 / iso
                derived["sheet_resistance_ohm_sq"] = 1.0 / (iso * thick_m)
            if key == "dielectric" and iso:
                derived["capacitance_pF_mm2"] = EPS0 * iso / thick_m * 1e12 * 1e-6
                if z_ok and inpl:
                    derived["capacitance_z_pF_mm2"] = EPS0 * diag[2] / thick_m * 1e12 * 1e-6
            derived["thickness_mm"] = opts["thickness_mm"]
            entry["derived"] = derived
            if key == "dielectric":
                tand = np.array(S.label_values(table, "tan_d"))
                entry["tan_d"] = {d: float(np.dot(tand, w)) for d, w in f0["energy"].items()}
                entry["tan_d_iso"] = float(np.mean(list(entry["tan_d"].values())))
            entry["by_realisation"] = [b_ for b_ in [by_real(COND[key]["title"], samples[key], ["x", "y", "z"],
                                                               COND[key]["unit"])] if b_]
            props[key] = entry

        if "cte" in need and "cte" in results_first:
            el = results_first["cte"]
            a_mean, a_std, a_ci = _mean_ci(samples["cte_alpha"])
            e_mean, e_std, e_ci = _mean_ci(samples["cte_E"])
            consts = el["constants"]
            E_l = S.label_values(table, "E")
            nu_l = S.label_values(table, "nu")
            al_l = S.label_values(table, "alpha")
            refs = AN.cte_models(comp_vf, [max(e, 0.0) for e in E_l], nu_l, al_l, matrix=0)
            Kp, Gp = AN.bulk_shear(np.maximum(E_l, 1e-12), nu_l)
            hs = AN.hs_elastic(comp_vf, np.where(np.array(E_l) > 0, Kp, 0.0), np.where(np.array(E_l) > 0, Gp, 0.0))
            entry = {"title": "Elasticity and thermal expansion", "unit_alpha": "ppm/K", "unit_E": "GPa",
                     "alpha": el["alpha"], "alpha_diag_mean": a_mean, "alpha_ci95": a_ci,
                     "alpha_vol": float(np.mean(el["alpha"][:3])),
                     "C": el["C"], "S": consts["S"] * 1e3, "constants": {k: v for k, v in consts.items() if k != "S"},
                     "polar_E": EL.polar_moduli(consts["S"]),
                     "E_ci95": e_ci, "refs": refs, "hs": hs, "stats": el["stats"],
                     "asymmetry": el["asymmetry"], "void_ratio": el.get("void_ratio"),
                     "seeds_alpha": samples["cte_alpha"], "delta_T": opts["delta_T"],
                     "by_realisation": [b_ for b_ in (by_real("Thermal expansion", samples["cte_alpha"],
                                                              ["αx", "αy", "αz"], "ppm/K"),
                                                      by_real("Young's modulus", samples["cte_E"], ["Ex", "Ey", "Ez"],
                                                              "GPa")) if b_],
                     "stress_stats": el.get("stress_stats"), "above_tg": el.get("above_tg"),
                     "method": el.get("method")}
            for k_ in ("tet_mesh", "crosscheck"):
                if el.get(k_):
                    entry[k_] = el[k_]             # the body-fitted mesh, the voxel elements beside it
            solid = [i for i in range(len(table)) if E_l[i] > 0 and comp_vf[i] > 0]
            if len(solid) == 2 and not any(comp_vf[i] > 0 for i in void_labels):
                i1, i2 = solid
                K1, K2 = Kp[i1], Kp[i2]
                lev = EL.levin_alpha(np.linalg.inv(el["C"]), al_l[i1], al_l[i2], K1, K2)
                err = float(np.max(np.abs(lev[:3] - el["alpha"][:3])) / max(np.max(np.abs(el["alpha"][:3])), 1e-12))
                entry["levin"] = lev
                checks.append({"id": "cte_levin", "group": "Thermo-mechanics", "label": "Levin theorem (exact two-phase relation)",
                               "value": err, "target": 0.01, "unit": "rel",
                               "status": "pass" if err <= 0.01 else ("warn" if err <= 0.05 else "fail"),
                               "note": "Mutual consistency of the thermal load case and the six mechanical load cases"
                               + (f"; Levin's α from the computed stiffness: {', '.join(f'{v:.4g}' for v in lev[:3])} ppm/K. "
                                  "On the tetrahedral FEM a film of matrix thinner than the mesh is a thin layer held between "
                                  "two stiff faces, without the pull of the faces' own strain across it: a soft matrix "
                                  "with many films (PTFE with 60 vol% silica: about 3 %) departs from the exact relation "
                                  "by that much, an epoxy compound by under 1 %"
                                  if err > 0.01 and el.get("method") == "tet-fe" else "")})
            checks.append({"id": "cte_sym", "group": "Thermo-mechanics", "label": "Symmetry of the stiffness matrix",
                           "value": el["asymmetry"], "target": 1e-3, "unit": "rel",
                           "status": "pass" if el["asymmetry"] <= 1e-3 else "warn", "note": ""})
            if _isotropic_structure(spec) and hs["K"][1] > 0:
                Klo, Khi = hs["K"]
                Kh = consts["K_hill"]
                ok = Klo * 0.98 <= Kh <= Khi * 1.02
                checks.append({"id": "cte_hsK", "group": "Thermo-mechanics",
                               "label": "Hill bulk modulus within the Hashin–Shtrikman bounds",
                               "value": Kh, "target": [Klo, Khi], "unit": "GPa",
                               "status": "pass" if ok else "warn",
                               "note": "Bounds for statistically isotropic structures"})
                # The shear block needs its own check: the bulk modulus uses only
                # the normal entries, so shear columns wrong by a factor of two once
                # passed this test unnoticed.
                Glo, Ghi = hs["G"]
                Gh = consts["G_hill"]
                if Ghi > 0:
                    ok = Glo * 0.98 <= Gh <= Ghi * 1.02
                    checks.append({"id": "cte_hsG", "group": "Thermo-mechanics",
                                   "label": "Hill shear modulus within the Hashin–Shtrikman bounds",
                                   "value": Gh, "target": [Glo, Ghi], "unit": "GPa",
                                   "status": "pass" if ok else "warn",
                                   "note": "Bounds for statistically isotropic structures"})
            if "Schapery bounds" in refs:
                lo_, hi_ = refs["Schapery bounds"]
                av = entry["alpha_vol"]
                ok = lo_ - 0.02 * abs(lo_) <= av <= hi_ + 0.02 * abs(hi_)
                checks.append({"id": "cte_schapery", "group": "Thermo-mechanics", "label": "Volumetric mean α within the Schapery bounds",
                               "value": av, "target": [lo_, hi_], "unit": "ppm/K",
                               "status": "pass" if ok else ("warn" if not _isotropic_structure(spec) else "fail"),
                               "note": "Rigorous bounds for isotropic two-phase composites"})
            conv = [s.get("converged") for s in el["stats"] if s.get("converged") is not None]
            if conv:
                checks.append({"id": "cte_conv", "group": "Thermo-mechanics", "label": "Linear solver convergence (7 load cases)",
                               "value": sum(conv), "target": len(conv), "unit": "load cases",
                               "status": "pass" if all(conv) else "fail", "note": ""})
            # touching particles much stiffer than the matrix, on voxel elements joined through their faces (PuMA FE,
            # or FANS without films): each contact is a whole voxel face bonded on both sides, so the particles carry
            # load through it as a solid would - AlN spheres 8 um, 45 vol%, 60^3: in epoxy E 13.6 GPa against 10.0 on
            # the FEM; in silicone (3 MPa) 0.18 GPa against 0.021, alpha 113 against 161 ppm/K
            faces_ = int((realisations[0] if realisations else {}).get("contact_faces", 0) or 0)
            stiff_f = [float(E_l[i]) for i, t in enumerate(table) if t["kind"] in ("core", "shell") and float(E_l[i]) > 0]
            stiff_m = [float(E_l[i]) for i, t in enumerate(table) if t["kind"] == "matrix" and float(E_l[i]) > 0]
            ratio_ = (max(stiff_f) / min(stiff_m)) if (stiff_f and stiff_m) else 0.0
            # (5.17.3) FANS carries the resin films between touching particles (solvers/elfilm.py): it reads stiff
            # only where the matrix is very soft - AlN spheres 40 vol% (tim_aln), FEM against FANS at 10 / 20 voxels
            # a diameter: in epoxy (contrast 100) E +25 / +11 %; in silicone (3 MPa, contrast 1e5) E 0.092 / 0.030
            # GPa against 0.0196, alpha -8 / -4 %
            filmed = bool(el.get("films"))
            if (faces_ > 0 and not str(el.get("method") or "").startswith("tet")
                    and ratio_ >= (1000.0 if filmed else 20.0)):
                checks.append({"id": "cte_contacts", "group": "Thermo-mechanics",
                               "label": "Touching particles much stiffer than the matrix",
                               "value": faces_, "target": 0, "unit": "", "status": "warn",
                               "note": (f"{faces_:,} voxel faces of contact between particles up to {ratio_:.0f}x as "
                                        "stiff as the matrix. The voxel elasticity carries the resin films between "
                                        "them as laminate elements, which do not shear freely along a slanted film: "
                                        "in a matrix this soft the stiffness comes out high (AlN spheres 40 vol% in "
                                        "silicone: E 0.092 and 0.030 GPa at 10 and 20 voxels a diameter against "
                                        "0.020 on the tetrahedral FEM, CTE -8 and -4 %; in epoxy +25 and +11 %). "
                                        "The FEM (Simulation - Solver settings - Elasticity and CTE) meshes the films; "
                                        "it needs more memory and time." if filmed else
                                        f"{faces_:,} voxel faces of contact between particles up to {ratio_:.0f}x as "
                                        "stiff as the matrix: this solver joins touching particles through the voxel "
                                        "faces they share, so the particles carry load through it as one solid and "
                                        "the stiffness comes out high, the expansion low - the more so the softer the "
                                        "matrix (AlN spheres, 45 vol%: in epoxy E 13.6 GPa against 10.0 on the "
                                        "tetrahedral FEM; in silicone 0.18 GPa against 0.021, CTE 113 against 161 "
                                        "ppm/K). FANS with overlaps separated (the default) and the FEM (Simulation - "
                                        "Solver settings - Elasticity and CTE) carry the resin films between "
                                        "particles.")})
            props["cte"] = entry

        if "mechtest" in need and "mechtest" in results_first:
            m0 = results_first["mechtest"]
            st = m0["state"]
            mt = opts["mechtest"]
            m_mean, m_std, m_ci = _mean_ci([[v] for v in samples["mt_modulus"]])
            entry = {"title": "Mechanical test", **m0, "options": mt,
                     "modulus_mean_GPa": float(np.atleast_1d(m_mean)[0]),
                     "modulus_ci95": (float(np.atleast_1d(m_ci)[0]) if m_ci is not None else None),
                     "seeds_modulus": samples["mt_modulus"],
                     "onset": MT.onset(st, m0.get("matrix_vm_q999"), mt.get("strength_MPa")),
                     "curve": {"displacement_um": [0.0, st["displacement_um"]], "force_N": [0.0, st["force_N"]],
                               "strain": [0.0, st["strain"]], "stress_MPa": [0.0, st["stress_MPa"]]}}
            entry["by_realisation"] = [b_ for b_ in [by_real("Apparent modulus", [[v] for v in samples["mt_modulus"]],
                                                             [f"E{mt['axis']}"], "GPa")] if b_]
            checks.append({"id": "mt_conv", "group": "Mechanical test", "label": "Linear solver convergence (test load)",
                           "value": m0["solve"]["residual"], "target": 1e-5, "unit": "",
                           "status": "pass" if m0["solve"]["converged"] else "fail", "note": ""})
            checks.append({"id": "mt_mean", "group": "Mechanical test",
                           "label": "Mean stress of the fields against the macroscopic stress",
                           "value": m0["mean_stress_dev"], "target": 1e-3, "unit": "rel",
                           "status": "pass" if m0["mean_stress_dev"] <= 1e-3 else "warn",
                           "note": "The stress field averaged over the RVE reproduces the stress the effective "
                                   "stiffness gives for the test's strain"})
            on = entry["onset"]
            if on and on["fraction_of_load"] < 1.0:
                checks.append({"id": "mt_onset", "group": "Mechanical test",
                               "label": "Matrix strength reached below the test load",
                               "value": on["fraction_of_load"], "target": 1.0, "unit": "",
                               "status": "warn",
                               "note": f"0.1 % of the matrix reaches {on['strength_MPa']:.4g} MPa (von Mises) at "
                                       f"{100 * on['fraction_of_load']:.0f} % of the load: above it the matrix would "
                                       "yield or crack locally, which linear elasticity does not follow"})
            props["mechtest"] = entry

        if "emi" in wanted and "electrical" in props and "dielectric" in props:
            def inplane(key):
                e = props[key]
                vals_ = [e["diag"][i] for i in (0, 1) if e["diag"][i] is not None and np.isfinite(e["diag"][i])]
                return float(np.mean(vals_)) if vals_ else float(e["iso"])
            sig = inplane("electrical")
            eps = inplane("dielectric")
            mu = inplane("magnetic") if "magnetic" in props else 1.0
            sp, chk = _emi_se(sig, eps, mu, opts["emi"])
            cx = results_first.get("emi_complex")
            complex_info = None
            emi_note = None
            el_st = [s_ for s_ in (props["electrical"].get("stats") or []) if s_.get("direction") in ("x", "y")]
            if cx and el_st and all(str(s_.get("method", "")).startswith("tet-fe-contact") for s_ in el_st):
                # the complex admittivity is solved on the voxels, the electrical conductivity on the FEM, whose
                # contacts are those of a cured composite (5.13.0). Up to 5.17.1 the voxels' contacts were the voxel
                # faces; from 5.17.2 the sweep takes the same network (the films and contact links of the voxel
                # solves, emi_inputs), and the two still differ where the voxels miss a contact or the run draws no
                # films. Where they do not agree whether the filler is connected in the plane, the voxels' spectrum
                # would contradict the FEM's conductivity (example C up to 5.17.1: 7.6e4 S/m on the FEM, 1e-5 S/m on
                # the voxels, SE 83 against 0.13 dB at 1 GHz): the shielding then takes the FEM's sigma with the
                # permittivity and permeability solved
                fem_net = any(s_.get("policy") == "network" for s_ in el_st)
                vox_net = any(p_ == "network" for r_ in cx["records"] for p_ in r_["policy"])
                if fem_net != vox_net:
                    emi_note = ("the frequency-resolved admittivity on the voxels is not used: the filler is connected in "
                                "the plane on the FEM (its contacts) " + ("but not" if fem_net else "and") + " on the voxels; "
                                "the shielding uses the FEM's conductivity")
                    cx = None
            if cx:
                # kappa_eff(f) solved on the RVE, interpolated log-log onto the
                # spectrum grid: sigma' = Re kappa, eps' = Im kappa / (w eps0)
                f_sp = np.asarray(sp["freq_hz"])
                fk = np.asarray(cx["freq_hz"])
                kre = np.maximum(np.asarray(cx["kappa_re"]), 1e-300)
                kim = np.maximum(np.asarray(cx["kappa_im"]), 1e-300)
                lf, lk = np.log10(f_sp), np.log10(fk)
                sig_f = 10.0 ** np.interp(lf, lk, np.log10(kre))
                eps_f = 10.0 ** np.interp(lf, lk, np.log10(kim)) / (2.0 * math.pi * f_sp * EMI.EPS0)
                static_se = sp["se_db"]
                sp, chk = _emi_se(sig_f, eps_f, mu, opts["emi"])
                sp["se_db_static"] = static_se
                resolved = all(p_ != "network" for r_ in cx["records"] for p_ in r_["policy"])
                complex_info = {"freq_hz": cx["freq_hz"], "sigma_eff": list(kre),
                                "eps_eff": [float(k / (2.0 * math.pi * f_ * EMI.EPS0)) for k, f_ in zip(kim, fk)],
                                "eps_resolved": bool(resolved), "directions": cx["directions"], "bc": cx["bc"],
                                "policy": [r_["policy"] for r_ in cx["records"]],
                                "iterations": [r_["iterations"] for r_ in cx["records"]]}
            fillers = []
            for t in table:
                if t["kind"] == "core" and t["props"]["sigma"] > 1.0:
                    ph = spec["phases"][t["phase"]]
                    st = G.phase_size_stats(ph["shape"], ph["size_um"], ph["dist"], ph.get("dists"), ph.get("size_basis")) if ph["shape"] not in G.NON_PARTICLE else {"min_dim_p10": ph["size_um"]["d"]}
                    fillers.append((t["name"], t["props"]["sigma"], t["props"]["mu_r"], st["min_dim_p10"] * 1e-6))
            valid = EMI.validity(eps, mu, sig, N * h * 1e-6, fillers)
            f = np.asarray(sp["freq_hz"])
            marks = {}
            for fm in (1e6, 1e7, 1e8, 1e9, 1e10):
                if f[0] <= fm <= f[-1]:
                    marks[f"{fm:.0e}"] = float(np.interp(math.log10(fm), np.log10(f), sp["se_db"]))
            props["emi"] = {"title": "EMI shielding effectiveness", "sigma_inplane": sig, "eps_inplane": eps, "mu_inplane": mu,
                            "thickness_mm": opts["emi"]["thickness_mm"], "spectrum": sp,
                            "at": marks, "validity": valid, "skrf_check": chk,
                            "method": "complex" if complex_info else "static", "complex": complex_info,
                            **({"method_note": emi_note} if emi_note else {})}
            fwr = results_first.get("emi_fullwave")
            if fwr:
                if not fwr.get("error"):
                    # where the comparison cannot agree, say so instead of failing it
                    f_skin = min([x["f_skin_hz"] for x in valid["filler"]] or [math.inf])
                    notes_fw = []
                    if f_skin < max(fwr["freq_hz"]):
                        notes_fw.append(f"the skin depth of a conducting filler is smaller than the particle above "
                                        f"{f_skin:.3g} Hz; the homogenisation leaves out eddy currents there, the "
                                        f"full-wave run does not")
                    for ts_ in fwr.get("thin_skin") or []:
                        notes_fw.append(f"at 10 GHz the skin depth of {ts_['name']} ({ts_['skin_um']:.2g} µm) is below "
                                        f"the voxel ({ts_['voxel_um']:.3g} µm): the FDTD does not resolve its eddy "
                                        f"currents either, so neither result holds in this band")
                    if max(fwr["se_model_db"]) > 80.0:
                        notes_fw.append("the shielding exceeds about 80 dB, beyond what the FDTD run resolves "
                                        "(its signal ends at 1e-8 of the peak energy)")
                    fwr["notes"] = notes_fw
                    ok = fwr["max_diff_db"] <= 1.0
                    checks.append({"id": "emi_fullwave", "group": "EMI",
                                   "label": f"Full-wave ({fwr.get('engine') or 'openEMS'}) against the homogenised layer, "
                                            f"10-100 GHz",
                                   "value": fwr["max_diff_db"], "target": 1.0, "unit": "dB",
                                   "status": "pass" if ok else ("warn" if notes_fw or fwr["max_diff_db"] <= 3.0 else "fail"),
                                   "note": f"{fwr['thickness_um']:.3g} µm slab of the RVE, {fwr['cells']:,} cells, "
                                           f"{fwr['seconds']:.0f} s" + ("; " + "; ".join(notes_fw) if notes_fw else "")})
                props["emi"]["fullwave"] = fwr
            if chk.get("available") and chk.get("max_diff_db") is not None:
                checks.append({"id": "emi_skrf", "group": "EMI", "label": "scikit-rf transmission line against the transfer-matrix solution",
                               "value": chk["max_diff_db"], "target": 0.05, "unit": "dB",
                               "status": "pass" if chk["max_diff_db"] <= 0.05 else "warn",
                               "note": "Largest difference between two independent implementations"})

        if "permeability" in need and "permeability" in results_first:
            mean, std, ci = _mean_ci(samples["permeability"])
            p0 = results_first["permeability"]
            ptype = results_first.get("porosity", {})
            entry = {"title": "Permeability", "unit": "m²", "diag": mean, "ci95": ci,
                     "by_realisation": [b_ for b_ in [by_real("Permeability", samples["permeability"], ["Kx", "Ky", "Kz"],
                                                              "m²")] if b_],
                     "tensor": p0["tensor"], "percolation": p0["percolation"], "stats": p0["stats"],
                     "open_porosity": ptype.get("open"), "closed_porosity": ptype.get("closed"),
                     "darcy": [m / 9.869233e-13 for m in mean]}
            pos = [m for m in mean if m > 0]
            if pos:
                K_mean = float(np.mean(pos))
                entry["flow_resistivity_Pa_s_m2"] = gas["viscosity_Pa_s"] / K_mean
                sv = p0.get("specific_surface_open_1pm")
                phi_o = ptype.get("open")
                if sv and phi_o:
                    # Kozeny-Carman: K = phi^3 / (c S_v^2), S_v per unit bulk volume
                    entry["specific_surface_open_1pm"] = sv
                    entry["kozeny_constant"] = phi_o ** 3 / (K_mean * sv ** 2)
                ht = [s.get("hydraulic_tortuosity") for s in p0["stats"].values() if s.get("hydraulic_tortuosity")]
                if ht:
                    entry["hydraulic_tortuosity"] = float(np.mean(ht))
                # Two standard corrections on top of the computed K. Both are
                # correlations, not separate solves, and are reported as such:
                # Forchheimer says when the flow stops being linear in the velocity,
                # Klinkenberg how much a gas slips at the pore wall and so appears
                # to permeate faster than a liquid.
                rho_g = gas.get("density_kg_m3") or 1.204
                if phi_o and K_mean > 0:
                    beta_f = 1.75 / (phi_o ** 1.5 * math.sqrt(150.0 * K_mean))
                    u_nd = 0.1 * gas["viscosity_Pa_s"] / (rho_g * beta_f * K_mean)
                    entry["forchheimer_beta_1_m"] = beta_f
                    entry["non_darcy_velocity_m_s"] = u_nd
                    entry["non_darcy_reynolds"] = rho_g * u_nd * math.sqrt(K_mean) / gas["viscosity_Pa_s"]
                if sv and phi_o:
                    r_h = 2.0 * phi_o / sv                      # hydraulic radius [m]
                    lam_g = float(1.380649e-23 * opts["temperature_K"]
                                  / (math.sqrt(2.0) * math.pi * (gas["molecule_diameter_nm"] * 1e-9) ** 2
                                     * gas["pressure_Pa"]))
                    b_k = 4.0 * lam_g * gas["pressure_Pa"] / r_h
                    entry["klinkenberg_b_Pa"] = b_k
                    entry["apparent_gas_permeability_m2"] = K_mean * (1.0 + b_k / gas["pressure_Pa"])
                    entry["hydraulic_radius_um"] = r_h * 1e6
            props["permeability"] = entry

        if "tortuosity" in need and "tortuosity" in results_first:
            t0_ = results_first["tortuosity"]
            ptype = results_first.get("porosity", {})
            taus = [v["tortuosity"] for v in t0_.values() if v["tortuosity"]]
            deffs = [v["d_eff"] for v in t0_.values() if v["d_eff"]]
            entry = {"title": "Diffusion and tortuosity", "by_direction": t0_,
                     "by_realisation": [b_ for b_ in [by_real("Effective diffusivity / free diffusivity",
                                                              samples.get("tortuosity"), list(dirs), "-")] if b_],
                     "open_porosity": ptype.get("open"), "closed_porosity": ptype.get("closed")}
            if deffs:
                de = float(np.mean(deffs))
                F = 1.0 / de
                phi_o = ptype.get("open") or 0.0
                entry.update({"mean_tortuosity": float(np.mean(taus)) if taus else None, "mean_d_eff": de,
                              "formation_factor": F, "macmullin_number": F,
                              "archie_exponent": (-math.log(F) / math.log(phi_o)) if 0 < phi_o < 1 and F > 1 else None})
                dpo = results_first.get("open_pore_diameter_um")
                if dpo:
                    kn = PO.knudsen(dpo * 1e-6, gas, opts["temperature_K"])
                    kn["D_eff_molecular_m2_s"] = de * kn["D_molecular_m2_s"]
                    kn["D_eff_bosanquet_m2_s"] = de * kn["D_bosanquet_m2_s"]
                    entry["knudsen"] = kn
            props["tortuosity"] = entry

        for key, title in (("acoustics", "Acoustic absorption (JCA)"), ("radiation", "Radiative extinction"),
                           ("filtration", "Filtration efficiency"),
                           ("porosimetry", "Porosimetry and capillary pressure"), ("pore_network", "Pore network"),
                           ("grains", "Grain and filler analysis")):
            if key in results_first:
                props[key] = {"title": title, **results_first[key]}
        if "percolation" in results_first:
            props["percolation"] = results_first["percolation"]
            for gkey, g in props["percolation"].items():
                if "error" in g:
                    continue
                spans = [d for d, v in g["by_direction"].items() if v["percolates"]]
                checks.append({"id": f"perc_{gkey}", "group": "Percolation",
                               "label": f"{g['name']}: percolating directions ({g['connectivity']}-connectivity)",
                               "value": len(spans), "target": len(dirs), "unit": "directions",
                               "status": "pass" if len(spans) == len(dirs) else ("warn" if spans else "warn"),
                               "note": "Spanning along " + (", ".join(spans) if spans else "no direction")})
        if "moisture" in need and "moisture" in results_first:
            props["moisture"] = _moisture_entry(spec, opts, table, realisations, results_first, checks)
        if "cure" in need and "cure" in results_first:
            cr = results_first["cure"]
            props["cure"] = cr
            checks.append({"id": "cure_X", "group": "Curing", "label": "Conversion at the end, mid-plane", "value": cr["X_end"],
                           "target": 0.95, "unit": "", "status": "pass" if cr["X_end"] >= 0.95 else "warn",
                           "note": "" if cr["X_end"] >= 0.95 else "the resin is not fully cured: hotter or longer"})
            if cr["overshoot_K"] > 5:
                checks.append({"id": "cure_over", "group": "Curing", "label": "Exotherm: mid-plane above the oven",
                               "value": cr["overshoot_K"], "target": 20.0, "unit": "K",
                               "status": "pass" if cr["overshoot_K"] <= 20 else "warn",
                               "note": "the heat of reaction leaves a thick part slowly: a lower ramp, a dwell or a thinner part"})
        if "thermomech" in need and "thermomech" in results_first:
            tmr = results_first["thermomech"]
            props["thermomech"] = {"title": "Thermal stress and warpage", **tmr}
            conv_ = bool(tmr["heat"]["converged"]) and all(tmr["converged"])
            checks.append({"id": "tm_conv", "group": "Thermal stress and warpage",
                           "label": "Solver convergence (heat flow, stiffness, thermal stress)",
                           "value": max([tmr["heat"]["residual"]] + list(tmr["residual"])), "target": 1e-5, "unit": "",
                           "status": "pass" if conv_ else "fail", "note": ""})
            sub_ = tmr.get("stress_stats") or {}
            hot_ = [v["name"] for v in sub_.values() if v.get("above_tg")]
            if hot_:
                checks.append({"id": "tm_tg", "group": "Thermal stress and warpage",
                               "label": "Regions above their glass transition", "value": tmr.get("above_tg") or 0.0,
                               "target": 0.0, "unit": "", "status": "warn",
                               "note": ", ".join(hot_) + " partly above Tg: the rubbery modulus and the CTE above Tg "
                                       "are used there (elastic; no relaxation)"})
        if "joule" in need and "joule" in results_first:
            jr = results_first["joule"]
            props["joule"] = {"title": "Joule heating", **jr}
            st_ = jr["steps"]
            if st_:
                bal = max(x["balance"] for x in st_)
                checks.append({"id": "jh_balance", "group": "Joule heating",
                               "label": "Energy balance: Joule heat against the heat leaving through the faces",
                               "value": bal, "target": 1e-3, "unit": "rel",
                               "status": "pass" if bal <= 1e-3 else ("warn" if bal <= 1e-2 else "fail"), "note": ""})
                bad = [x for x in st_ if x["status"] != "converged"]
                checks.append({"id": "jh_conv", "group": "Joule heating",
                               "label": "Steady state at every step (potential and temperature)",
                               "value": len(st_) - len(bad), "target": len(st_), "unit": "steps",
                               "status": "pass" if not bad else "warn",
                               "note": "" if not bad else
                               (f"thermal runaway at {bad[0]['value']:.4g} "
                                f"{'A/m²' if jr['control'] == 'current' else 'V'}: the temperature kept rising"
                                if bad[0]["status"] == "runaway" else
                                f"above 1000 °C at {bad[0]['value']:.4g} {'A/m²' if jr['control'] == 'current' else 'V'}")
                               + ("; the sweep stopped there" if bad else "")})
            if jr.get("error"):
                checks.append({"id": "jh_perc", "group": "Joule heating", "label": "A conducting path joins the faces",
                               "value": 0, "target": 1, "unit": "", "status": "fail", "note": jr["error"]})
        if "via" in need and "electrical" in props:
            props["via"] = _via_entry(spec, opts["via"], props["electrical"], checks, log, cte=props.get("cte"),
                                      fig_dir=fig_dir, stress=live_box.get("final", False))
        if "viscosity" in need and "viscosity" in results_first:
            props["viscosity"] = _viscosity_entry(visc_plan.get("spec") or spec, opts, table, realisations, results_first,
                                                  samples.get("viscosity") or [], checks)
            if results_first.get("viscosity_image"):
                props["viscosity"]["from_image"] = results_first["viscosity_image"]
            props["viscosity"]["by_realisation"] = [b_ for b_ in [by_real(
                "Relative viscosity, RVE flow solve", [[m_] for m_ in samples.get("viscosity") or []], ["μr"], "-")]
                if b_]
        if "morphology" in need and "morphology" in results_first:
            props["morphology"] = results_first.get("morphology", {})
            props["profiles"] = results_first.get("profiles")

        # statistics across realisations
        if seeds >= 2:
            for key, e in props.items():
                ci = e.get("ci95") if isinstance(e, dict) else None
                if ci is None or key not in COND:
                    continue
                rel = [c / abs(m) for c, m in zip(ci, e["diag"]) if m and np.isfinite(m) and c is not None]
                if rel:
                    worst = float(max(rel))
                    tgt = (settle["target_pct"] / 100.0) if settle else 0.02
                    # Kanit et al. (2003), n = 4 D_Z(V)^2 / (Z^2 e^2): the
                    # realisations of this size a 1 % and a 2 % interval need
                    covs = [float(s_) / abs(float(m)) for s_, m in zip(e.get("std") if e.get("std") is not None
                                                                         else [0.0], e["diag"])
                            if m and np.isfinite(m) and s_ is not None and np.isfinite(s_)]
                    cov = max(covs) if covs else 0.0
                    n_for = lambda eps: max(2, int(math.ceil(4.0 * cov ** 2 / eps ** 2)))  # noqa: E731
                    checks.append({"id": f"{key}_stat", "group": "Statistics", "label": f"{e['title']}: relative 95 % confidence interval",
                                   "value": worst, "target": tgt, "unit": "rel",
                                   "status": "pass" if worst <= tgt else ("warn" if worst <= 2.5 * tgt else "fail"),
                                   "note": f"{seeds} independent realisations; scatter between them {100 * cov:.2f} % "
                                           f"(standard deviation over the mean): about {n_for(0.01)} realisations of this "
                                           f"size give ±1 %, {n_for(0.02)} give ±2 % (Kanit et al. 2003, n = 4 D²/(Z² e²))"
                                           + ("; the realisations stopped at the target" if settle and worst <= tgt else
                                              "; the most realisations allowed were reached first" if settle else "")})
            if settle:
                checks.append({"id": "settle", "group": "Statistics",
                               "label": "Statistical RVE: a smaller volume, realisations until the means settle",
                               "value": seeds, "target": settle["n_max"], "unit": "realisations",
                               "status": "pass" if (settled[0] is not None and settled[0] <= settle["target_pct"] / 100.0)
                               else "warn",
                               "note": (f"widest interval {100 * settled[0]:.2f} % ({settled[1]}) after {seeds} realisations, "
                                        f"target {settle['target_pct']:g} %. " if settled[0] is not None else "")
                                       + "A mean over small volumes estimates the effective property only when the "
                                         "volume is large enough not to bias it (Kanit et al. 2003 found a bias for "
                                         "too small volumes with every boundary condition, least with periodic ones): "
                                         "compare once with a larger RVE (Standard or Accurate) before relying on it."})
        return props, composition, rho, cp

    if direct:
        _gate(log)
        prog = Progress(event, 1.5 + 3.0 + float(opts["viscosity"]["dem"]["rates"] or 0))
        results_first, rinfo_d = _dem_direct_run(spec, opts, gen_phases, table, out_dir, log, event, prog,
                                                 should_stop)
        realisations.append(rinfo_d)
    for r in range(0 if direct else seeds):
        first = r == 0
        seed = spec["rve"]["seed"] + 1000 * r
        sheared = shear_key(spec)
        pressed = press_key(spec)
        sintered = sinter_key(spec)
        if sintered and plan.get("N_start"):
            # every realisation starts from the paste's box (the one before ended in the box it shrank to)
            N = int(plan["N_start"])
            plan.update(N=N, L_um=N * h)
            plan.pop("shape", None)
        prog.stage("Structure generation", f"realisation {r+1}/{seeds} · {_grid(N, Nz)} voxels"
                   + (f" · sheared to a strain of {sheared['strain']}" if sheared else "")
                   + (f" · pressed by {pressed['compression']:g} %" if pressed else "") + (" · sintered" if sintered else ""),
                   units=5.0 if (sheared or pressed or sintered) else 1.0)
        # the contact faces are kept whenever a contact resistance is set, not
        # only when this run solves heat: the structure stays the same one for
        # every selection of analyses
        want_cf = wants_contact_faces(spec)
        skey = structure_key(gen_phases, plan, contacts_key(opts), seed, want_cf, sheared=sheared,
                             dispersion=spec["rve"].get("dispersion"), pressed=pressed, sintered=sintered)
        got = (load_structure([out_dir] + list(reuse.get("from") or []), skey)
               if opts.get("reuse_runs", True) and not spec.get("image") and not spec.get("particles_in") else None)
        if got is not None:
            ok, sh = kept_share_ok(got[1], got[0], h, gen_phases, bool(plan.get("film")), opts)
            if not ok:
                log(f"   realisation {r+1}: the structure generated earlier has {sh:.3g} % of its particle voxels in two "
                    f"particles, against the share in force now; it is generated again")
                got = None
        if got is not None:
            gen_labels, ginfo, src = got
            log(f"   realisation {r+1}: the structure generated earlier is used "
                f"({'this run' if os.path.abspath(src) == os.path.abspath(out_dir) else os.path.basename(src)}); "
                f"no new generation")
            if (overlap_steps(opts) and (ginfo.get("pack_scale") or 1.0) < 1.0 and not ginfo.get("overlap_steps")
                    and first):
                log(f"   !! this structure was packed before progressive overlap existed and fell short of the "
                    f"loading (size scale {ginfo['pack_scale']:.3f}); untick 'Reuse the structure of a matching "
                    f"run' (Simulation) to pack it again with overlap allowed")
            if os.path.abspath(src) != os.path.abspath(out_dir):
                save_structure(out_dir, skey, gen_labels, ginfo, ginfo.get("contact_mask"))
                # the compression's steps in 3D come with its structure
                ps = press_steps_ok(src, skey) if ((pressed or sintered) and first) else None
                if ps and not press_steps_ok(out_dir, skey):
                    try:
                        shutil.rmtree(os.path.join(out_dir, PRESS_STEPS), ignore_errors=True)
                        shutil.copytree(ps, os.path.join(out_dir, PRESS_STEPS))
                    except OSError:
                        pass
        elif spec.get("particles_in"):
            # 5.10.2: the structure drawn from a particle list (particles.csv) by the generator's own raster
            from . import particle_input as PIN
            gen_labels, ginfo = PIN.structure(dict(spec["particles_in"], h_um=h), gen_phases, want_contact_faces=want_cf,
                                              log=log)
            shp = [int(v) for v in gen_labels.shape]
            plan.update(N=shp[0], shape=shp, L_um=shp[0] * h, box_um=[v * h for v in shp])
            try:
                import shutil as _sh
                _sh.copytree(spec["particles_in"]["dir"], os.path.join(out_dir, "input_particles"), dirs_exist_ok=True)
            except OSError:
                pass
        elif spec.get("image"):
            # 5.6.6: the structure is the image's, as its classes assign the matrix and the phases
            from . import image_input as IMG
            gen_labels, ginfo = IMG.labels(spec["image"], log=log)
            shp = [int(v) for v in ginfo["shape"]]
            plan.update(N=shp[0], shape=shp, L_um=shp[0] * h, box_um=[v * h for v in shp])
            try:
                # the image the run used, beside its results (a run folder stands on its own)
                import shutil as _sh
                _sh.copytree(spec["image"]["dir"], os.path.join(out_dir, "input_image"), dirs_exist_ok=True)
            except OSError:
                pass
        else:
            from . import gpu_pack as GPK
            GPK.set_mode(opts.get("gen_gpu", "auto"))
            gen_labels, ginfo = GEN.generate(N, h, gen_phases, seed=seed, log=log, should_stop=should_stop,
                                             contacts=opts["contacts"], gap_vox=opts.get("particle_gap_vox") or 2.0,
                                             overlap_steps=overlap_steps(opts),
                                             want_contact_faces=want_cf, nz=Nz,
                                             skin=skin, shear=shear_packing(spec, log, event, prog, should_stop),
                                             dispersion=spec["rve"].get("dispersion"))
            # the GPU memory the generation took goes back before the solves (5.16.0, gpu_pack.release)
            GPK.release(log)
            if pressed:
                gen_labels, ginfo = press_structure(spec, plan, gen_labels, ginfo, log, event, prog, should_stop,
                                                    steps_dir=os.path.join(out_dir, PRESS_STEPS) if first else None)
            if sintered:
                gen_labels, ginfo = sinter_structure(spec, plan, gen_labels, ginfo, seed, log, event, prog, should_stop,
                                                     steps_dir=os.path.join(out_dir, PRESS_STEPS) if first else None)
            if (pressed or sintered) and first and os.path.isdir(os.path.join(out_dir, PRESS_STEPS)):
                with open(os.path.join(out_dir, PRESS_STEPS, "key.txt"), "w", encoding="utf-8") as fh:
                    fh.write(skey)
            try:
                save_structure(out_dir, skey, gen_labels, ginfo, ginfo.get("contact_mask"))
            except Exception as e:                                   # noqa: BLE001
                log(f"   (the structure could not be kept for later runs: {e})")
        if pressed:
            # the compressed structure is a periodic box of nx x ny x nz
            # voxels of the same size: every solve from here takes its shape
            shp = [int(v) for v in ginfo["shape"]]
            plan.update(N=shp[0], shape=shp, L_um=shp[0] * h, box_um=[v * h for v in shp])
        if sintered:
            # the box the paste shrank to, on voxels of the same size; every realisation ends in its own
            shp = [int(v) for v in gen_labels.shape]
            N = shp[0]
            plan.setdefault("N_start", int(plan["N"]))
            plan.update(N=N, L_um=N * h, box_um=[v * h for v in shp])
            if shp[2] != N:
                plan["shape"] = shp
        # whatever made the structure: every particle drawn once more and the
        # voxels two particles claim counted (the labels keep one owner per
        # voxel, so an overlap does not show in them)
        if "overlap_check" not in ginfo:
            try:
                ginfo["overlap_check"] = GEN.overlap_check(gen_labels.shape, h, ginfo, gen_phases,
                                                           film=bool(plan.get("film")))
            except Exception as e:                                   # noqa: BLE001
                ginfo["overlap_check"] = {"error": f"{type(e).__name__}: {e}"}
        oc = ginfo["overlap_check"]
        if oc.get("error"):
            log(f"   (the voxel overlap check could not run: {oc['error']})")
        elif oc.get("particles"):
            log(f"   voxel overlap check: {oc['shared']:,} voxels claimed by two particles "
                f"({100 * oc['of_particles']:.3f} % of the {oc['particle_voxels']:,} particle voxels, "
                f"{100 * oc['of_rve']:.3f} % of the RVE)"
                + (f"; {oc['permitted']:,} more where overlap is permitted" if oc.get("permitted") else "")
                + f" ({oc['seconds']:.1f} s)")
        labels, area_ratio, notes = build_labels(spec, gen_labels, ginfo, h)
        contact_mask = ginfo.pop("contact_mask", None)
        aniso_th = (thermal_aniso(spec, labels, ginfo, gen_phases, h, log if first else None)
                    if "thermal" in need else None)
        pair_faces = contact_pair_counts(gen_labels, contact_mask, len(spec["phases"]))
        del gen_labels
        for n in notes:
            log("   · " + n)
        # resin films between touching particles on the voxels (5.16.0): the voxel solves separate them as the FEM
        # does (films.py); the contact mask then carries the film of every face two particles share
        own_r, film_stats, el_net = None, None, None
        _VOXEL_FILMS["on"] = False
        _VOXEL_FILMS["rn"] = None
        _BRIDGES["B"] = None
        _EL_FILMS["ctx"], _EL_FILMS["films"] = None, None
        tet_ok = not uses_tet(spec) or TF.supported(spec, ginfo, spec["labels"]) is None
        if voxel_films_wanted(spec, need) and _voxel_conduction(spec, backend, need, tet_ok=tet_ok):
            film_keep = {}
            try:
                own_r = full_owner(N, Nz, h, ginfo, gen_phases)
                if tuple(own_r.shape) == tuple(labels.shape):
                    got = voxel_films(spec, ginfo, gen_phases, labels, own_r, h, log, keep=film_keep)
                    if got is not None:
                        contact_mask, film_stats = got
                        _VOXEL_FILMS["on"] = True
                        _VOXEL_FILMS["rn"] = film_keep.get("rn")
            except Exception as e:                                   # noqa: BLE001
                log(f"   !! the resin films between touching particles could not be drawn ({type(e).__name__}: {e}); "
                    f"touching particles are joined on the voxels in this run")
            if _VOXEL_FILMS["on"]:
                try:
                    _BRIDGES["B"] = voxel_bridges(spec, ginfo, labels, own_r, h, contact_mask, film_keep,
                                                  aid=(aniso_th or {}).get("aid"), log=log)
                    if _BRIDGES["B"] is not None and film_stats is not None:
                        film_stats["bridges"] = dict(_BRIDGES["B"]["stats"])
                except Exception as e:                               # noqa: BLE001
                    log(f"   !! the sub-voxel bridges (gap voxels, contact links) could not be drawn "
                        f"({type(e).__name__}: {e}); the voxel solves of this run go without them")
            el_net = film_keep.get("net")
            del film_keep
        # the resin films of the voxel elasticity (5.17.3): made when a voxel elasticity solve first asks (_el_films)
        if elastic_films_wanted(spec) and any(k in need for k in ("cte", "mechtest", "moisture", "thermomech", "cure")):
            _EL_FILMS["ctx"] = {"spec": spec, "ginfo": ginfo, "gen_phases": gen_phases, "N": N, "Nz": Nz, "h": h,
                                "own": own_r if own_r is not None and tuple(own_r.shape) == tuple(labels.shape) else None,
                                "net": el_net}
        counts = np.bincount(labels.ravel(), minlength=len(table))
        vf_labels = counts / labels.size
        rinfo = {"seed": seed, "route": ginfo["route"], "seconds": ginfo["seconds"],
                 "contact_pairs": pair_faces,
                 "contacts_mode": ginfo.get("contacts_mode"), "gap_vox": ginfo.get("gap_vox"),
                 "overlap_vox": ginfo.get("overlap_vox", 0),
                 "contacts_removed": ginfo["contacts_removed"],
                 "contact_faces": ginfo.get("contact_faces", 0), "touching_pairs": ginfo.get("touching_pairs", 0),
                 "voxel_conflicts": ginfo.get("voxel_conflicts", 0),
                 "overlap_check": ginfo.get("overlap_check"),
                 "overlap_limit": ginfo.get("overlap_limit"),
                 "shrunk": ginfo.get("shrunk"),
                 "pack_scale": ginfo.get("pack_scale"),
                 "overlap_topup": ginfo.get("overlap_topup"),
                 "overlap_over_share": ginfo.get("overlap_over_share"),
                 "grown_in_place": ginfo.get("grown_in_place"),
                 "left_out": ginfo.get("left_out"),
                 "sheared": ginfo.get("sheared"),
                 "pressed": ({k: v for k, v in ginfo["pressed"].items() if k not in ("frames", "von_mises", "pressure")}
                             if ginfo.get("pressed") else None),
                 "sintered": ({k: v for k, v in ginfo["sintered"].items() if k != "frames"} if ginfo.get("sintered") else None),
                 "dispersion": ginfo.get("dispersion"),
                 "sections": ginfo.get("sections"),
                 "phases": ginfo["phases"], "vf_labels": vf_labels.tolist(),
                 "interface_area_ratio": {str(k): v for k, v in area_ratio.items()},
                 "voxel_films": film_stats}
        log(f"   realisation {r+1}: {ginfo['route']} · {ginfo['seconds']:.1f} s · "
            + ", ".join(f"{t['name']} {100*v:.2f}%" for t, v in zip(table, vf_labels)))
        if first:
            checks += R.post_checks(plan, ginfo, spec["rve"]["quality"])
            viewer = V.ViewWriter(out_dir, labels, table, h, film=bool(spec["rve"].get("film")), feature_um=view_feature_um(plan),
                                  n_particles=len(ginfo.get("particles", {}).get("codes", [])),
                                  full_fields=opts.get("view_full_fields", True))
            # particle numbers on the surface grid, for one surface per particle
            try:
                viewer.set_owner(surface_owner(viewer, N, Nz, h, ginfo, gen_phases))
            except Exception as e:                                   # noqa: BLE001
                log(f"   (particle surfaces are drawn per phase: {e})")
            if prev is not None:
                # the fields of the kept analyses stay in the view
                viewer.adopt(keep=lambda key: True)
            if (ginfo.get("pressed") or {}).get("frames"):
                try:
                    viewer.add_press_anim(ginfo["pressed"], table, steps_dir=press_steps_ok(out_dir, skey))
                    pr_ = ginfo["pressed"]
                    viewer.add_field("press_vm", pr_["von_mises"], "von Mises stress in the resins at the end of the compression",
                                     "Pa", "Compression", in_matrix=True,
                                     note=f"viscous stress at {(pr_['series'].get('rate_1_s') or [pr_['rate_1_s']])[-1]:.3g} 1/s; "
                                          f"spheres and pores are left out")
                    viewer.add_field("press_p", pr_["pressure"], "Pressure at the end of the compression", "Pa",
                                     "Compression", diverging=True)
                except Exception as e:                               # noqa: BLE001
                    log(f"   (the compression could not be written for the viewer: {e})")
            if (ginfo.get("sintered") or {}).get("frames"):
                try:
                    viewer.add_sinter_anim(ginfo["sintered"], table, steps_dir=press_steps_ok(out_dir, skey))
                except Exception as e:                               # noqa: BLE001
                    log(f"   (the sintering could not be written for the viewer: {e})")
            # The surfaces are built before any solve, so that every field is
            # read onto them from the solver's grid when it is added (at the
            # end only the browser volume's block means were left).
            try:
                # the Voxels style is the full-resolution volume (vol_labels.u8.gz)
                viewer.build_surfaces(log=log)
            except Exception as e:                                   # noqa: BLE001
                log(f"   !! the particle surfaces could not be built: {e}")
                log(traceback.format_exc())
            viewer.set_owner(None)
            try:
                export_structure(out_dir, labels, table, h, vf_labels)
            except Exception as e:                                   # noqa: BLE001
                log(f"   (structure.tif could not be written: {e})")
            # where two particles meet, for the sections (5.16.0): touching particles of one phase are told apart
            if len((ginfo.get("particles") or {}).get("codes", [])):
                try:
                    t_b = time.time()
                    own_b = own_r if own_r is not None else full_owner(N, Nz, h, ginfo, gen_phases)
                    if tuple(own_b.shape) == tuple(labels.shape):
                        nb_ = V.write_particle_bounds(out_dir, own_b, h)
                        log(f"   particle boundaries for the sections: {nb_:,} voxel faces where two particles meet "
                            f"({time.time() - t_b:.1f} s)")
                    del own_b
                except Exception as e:                               # noqa: BLE001
                    log(f"   (the particle boundaries of the sections could not be written: {e})")
            # 5.6.6: the sizes the structure holds against those the input draws (every dimension), and the
            # particles as files another program rebuilds the same structure from
            if len((ginfo.get("particles") or {}).get("codes", [])):
                try:
                    from . import grains as GR
                    psd_ = GR.size_report(spec["phases"], gen_phases, ginfo)
                    rinfo["particle_sizes"] = psd_
                    rinfo["particle_files"] = GR.write_particle_files(out_dir, spec["phases"], gen_phases, ginfo, psd_)
                    if not ginfo.get("sintered"):                     # sintered spheres are not those entered any more
                        checks += GR.size_checks(psd_)
                    for e_ in psd_.values():
                        d_ = next((x for x in e_["dimensions"] if x["key"] == (e_.get("basis") or "d")),
                                  e_["dimensions"][0])
                        log(f"   {e_['name']}: {e_['n_particles']} particles, {d_['label'].lower()} number mean "
                            f"{d_['real']['number_mean']:.4g} µm (input {d_['input']['number_mean']:.4g}), D50 by volume "
                            f"{d_['real']['d50v']:.4g} µm (input {d_['input']['d50v']:.4g}), CV {d_['real']['cv']:.3f} "
                            f"(input {d_['input']['cv']:.3f})")
                except Exception as e:                               # noqa: BLE001
                    log(f"   (the particle sizes and files could not be written: {type(e).__name__}: {e})")
        prog.end()
        res_r = {}

        live("structure")
        if first and not spec.get("particles_in"):
            # a particle phase far from its loading (the volume-fraction check fails). Up to 5.8.0 the run went on
            # with only a failed check in the list (irregular grains asked at 61.38 vol% were solved at the 40.6 %
            # the random placement had reached, and read as if at 61 %); from 5.9.0 to 5.15.0 the run stopped. From
            # 5.16.0 it is solved as built by default, and the loading reached is stated with every result (the
            # overview, the run list, the report); 'stop' keeps the stop.
            short_ = [c for c in checks if str(c.get("id", "")).startswith("vf_") and c.get("status") == "fail"]
            # a content the packing left out on purpose (the loading does not pack without overlap and the overlap
            # Auto does not force it) stops the run once it is beyond the level's tolerance, whatever the voxel
            # check reads: at Fast (3 %, failing at 9 %) equal spheres asked at 66 vol% were solved at 60.5 vol%
            tol_ = R.QUALITY.get(spec["rve"].get("quality"), R.QUALITY["standard"])["vf_tol"]
            short_ += [c for c in checks if c.get("id") == "left_out" and float(c.get("value") or 1.0) < 1.0 - tol_
                       and not short_]
            if short_ and opts.get("loading_short", "continue") != "stop":
                loading_short = {
                    "phases": [{"name": p_["name"], "target": float(p_["vf_target"]), "reached": float(p_["vf_voxel"])}
                               for p_ in ginfo["phases"] if float(p_.get("vf_target") or 0.0) > 0],
                    "content_factor": (float(ginfo["left_out"]["content_factor"]) if ginfo.get("left_out") else None)}
                tot_t = sum(p_["target"] for p_ in loading_short["phases"])
                tot_r = sum(p_["reached"] for p_ in loading_short["phases"])
                loading_short.update(target=tot_t, reached=tot_r)
                # the loading the particles hold (5.16.0): the densest packing of the random starts at the full
                # content, and for spheres their random close packing (Farr-Groot)
                lo_ = ginfo.get("left_out") or {}
                if lo_.get("scale_reached"):
                    loading_short["densest"] = tot_t * float(lo_["scale_reached"]) ** 3
                if lo_.get("starts"):
                    loading_short["starts"] = int(lo_["starts"])
                if lo_.get("rcp"):
                    loading_short["rcp"] = float(lo_["rcp"])
                lim_ = ""
                if loading_short.get("densest"):
                    lim_ += (f"; the densest packing found holds {100 * loading_short['densest']:.2f} vol%"
                             + (f" ({loading_short['starts']} random starts)" if loading_short.get("starts") else ""))
                if loading_short.get("rcp"):
                    lim_ += f"; random close packing of these spheres (Farr-Groot): {100 * loading_short['rcp']:.1f} vol%"
                log(f"  !! the structure misses the loading entered: solved as built at {100 * tot_r:.2f} vol% of "
                    f"particles (entered {100 * tot_t:.2f} vol%; "
                    + ", ".join(f"{p_['name']} {100 * p_['reached']:.2f} of {100 * p_['target']:.2f} %"
                                for p_ in loading_short["phases"])
                    + lim_
                    + "). Every result below is for the loading reached. What reaches the loading: progressive "
                      "overlap with a larger share (Structure - Gap between particles), a broader size distribution, "
                      "a finer voxel for particles a few voxels thin, or a lower loading")
            elif short_:
                why = "; ".join((f"{c['label'].split(':')[0]}: {c.get('note', '')}" if c.get("id") != "left_out" else
                                 f"{100 * float(c['value']):.1f} % of the target content packs with the sizes entered "
                                 f"(the overlap Auto does not force a loading further than 2 % of the size beyond what "
                                 f"the particles pack)") for c in short_)
                # the run ends here: its helper processes (figures, solves) with it
                try:
                    if live_box["fw"]:
                        live_box["fw"].close()
                    if pool_box.get("pool") is not None:
                        pool_box.pop("pool").close()
                except Exception:                                    # noqa: BLE001
                    pass
                raise RuntimeError(
                    f"The structure misses the loading entered ({why}), beyond the tolerance of the quality level, so "
                    f"it is not solved. The structure is kept in the run folder (structure.tif, particles.csv) for a "
                    f"look. What reaches the loading: progressive overlap with a larger share (Structure - Gap between "
                    f"particles), a broader size distribution, a finer voxel for particles a few voxels thin, or a "
                    f"lower loading. Simulation - Solver settings - 'A structure that misses its loading: is solved as built' "
                    f"(the default) solves it as it is.")

        # ---- pore space: total, open and closed -------------------------
        void_mask = np.isin(labels, void_labels) if void_labels else None
        open_mask = None
        if void_labels:
            ptypes, open_mask = PO.porosity_types(void_mask)
            res_r["porosity"] = ptypes
            if first:
                log(f"    porosity {100*ptypes['total']:.2f} % (open {100*ptypes['open']:.2f} %, "
                    f"closed {100*ptypes['closed']:.2f} %)")

        # ---- rarefied gas in small pores ---------------------------------
        gas_factor = None
        if "thermal" in need and opts["knudsen"] and void_labels and void_mask.any():
            lt = MO.local_thickness(void_mask)
            d_pore = float(lt[void_mask].mean()) * h * 1e-6
            del lt
            kn = PO.knudsen(d_pore, gas, opts["temperature_K"])
            gas_factor, beta_k = PO.gas_conductivity_factor(kn["knudsen_number"], gas["gamma"], gas["prandtl"])
            res_r["knudsen_thermal"] = {**kn, "gas_factor": gas_factor, "kaganer_beta": beta_k}
            log(f"    Knudsen: pore diameter {d_pore*1e6:.4g} µm, Kn = {kn['knudsen_number']:.3g}, "
                f"gas conductivity × {gas_factor:.3f}")

        # ---- flow and diffusion use the open porosity only ---------------
        flow_labels = None
        if need & {"permeability", "tortuosity", "acoustics"}:
            flow_labels = labels.copy()
            flow_labels[void_mask & ~open_mask] = 0
        pore_open = open_mask

        # ---- the resolution check's finer grid, drawn once, before the batch
        rc_fine = None
        rc_mode = opts.get("resolution_check", "off")
        if first and any(k in need for k in COND) and (
                rc_mode == "on" or (rc_mode == "auto" and ginfo.get("touching_pairs", 0) > 0)):
            try:
                rc_fine = _fine_grid(spec, ginfo, gen_phases, N, h,
                                     int((limits or {}).get("N_max", R.DEFAULT_LIMITS["N_max"]) or 0))
            except Exception as e:                                       # noqa: BLE001
                rc_fine = f"the finer grid could not be drawn: {e}"

        # ---- independent solves, side by side ----------------------------
        # (the first one waits here until the server's queue has its memory)
        if not spec.get("preview"):
            _gate(log)
        pre_cond, pre_el = _prefetch(pool_box, need, labels, table, spec, h, backend, gas_factor, area_ratio,
                                     contact_mask, first, log, should_stop, os.path.join(out_dir, "logs"),
                                     event=event,
                                     flow={"labels": flow_labels, "void": void_labels, "open": pore_open}
                                     if void_labels else None,
                                     prog=prog, struct={"ginfo": ginfo, "void": void_labels} if first else None,
                                     rcheck={"fine": rc_fine} if isinstance(rc_fine, dict) else None,
                                     aniso=aniso_th)

        # ---- conduction-type properties ----------------------------------
        tet_geo = ({"ginfo": ginfo, "gen_phases": gen_phases, "N": N, "table": table,
                    "nz": int(ginfo["shape"][2]) if ginfo.get("necks") is not None and ginfo.get("shape") else Nz}
                   if uses_tet(spec) else None)
        for key in COND:
            if key not in need:
                continue
            rpair = rcpair = None
            if key == "thermal":
                vals = thermal_values(spec, gas_factor)
                rpair, rcpair = thermal_interfaces(spec, h, area_ratio)
            else:
                vals = np.array(S.label_values(table, COND[key]["prop"]), float)
                if key == "electrical":
                    rcpair = electrical_contacts(spec, h)
            rcpair = _film_rc(rcpair, vals, rfilm=film_rint(spec, h) if key == "thermal" else None,
                              v_film=film_value(spec, COND[key]["prop"]), rc_film=key == "thermal")
            out = _cond_solve(key, labels, vals, spec, h, backend, prog, log, event, should_stop,
                              viewer if first else None, first, rpair=rpair,
                              cmask=contact_mask if rcpair is not None else None, rcpair=rcpair, pre=pre_cond,
                              aniso=aniso_th if key == "thermal" else None, geo=tet_geo, bridges=_BRIDGES["B"])
            res_r[key] = out
            samples.setdefault(key, []).append(np.diag(out["tensor"]))
            if first:
                out["refs"] = _cond_refs(key, spec, vf_labels, vals)
                out["values_used"] = vals.tolist()
                checks += _cond_checks(key, out["tensor"], out["refs"], spec, out["stats"])
                # touching particles much more conductive than the matrix, joined
                # through their voxel faces (Merged, a structure without exact
                # shapes): the area of each contact is a voxel face, so the value
                # follows the voxel size (AlN/epoxy, 7.5 voxels per diameter:
                # 2.57 W/m.K, 1.81 on a 1.5x finer grid, 0.64 with the particles
                # apart). With the resin films of 5.16.0 between them it does not
                faces_ = int(ginfo.get("contact_faces", 0) or 0)
                fill_v = [float(v) for v, t in zip(vals, table) if t["kind"] in ("core", "shell") and float(v) > 0]
                mat_v = [float(v) for v, t in zip(vals, table) if t["kind"] == "matrix" and float(v) > 0]
                contrast = (max(fill_v) / min(mat_v)) if (fill_v and mat_v) else 0.0
                # (on the tetrahedral FEM contacts are films or true contacts, not voxel faces: no such dependence)
                on_tet = any(str(s_.get("method") or "").startswith("tet") for s_ in (out.get("stats") or []))
                if (faces_ > 0 and contrast >= 20.0 and opts.get("resolution_check", "off") != "on" and not on_tet
                        and film_stats is None):
                    checks.append({"id": f"{key}_contacts", "group": COND[key]["title"],
                                   "label": "Touching particles much more conductive than the matrix",
                                   "value": faces_, "target": 0, "unit": "", "status": "warn",
                                   "note": f"{faces_:,} voxel faces of contact between particles up to {contrast:.0f}x "
                                           "as conductive as the matrix, joined without a resin film: each contact is a "
                                           "whole voxel face, so the value follows the voxel size and can fall by tens "
                                           "of per cent on a finer grid. Tick the resolution check to see by how much; "
                                           "a contact resistance R_c, a finer grid or a gap between particles bounds it, "
                                           "and films separate the particles where their exact shapes are known (guide "
                                           "5.5)."})
            event("partial", key=key, value=_clean(np.diag(out["tensor"])))
            live(key)

        # ---- frequency-resolved admittivity for EMI (first realisation) ----
        if first and "emi" in need and opts["emi"].get("method", "complex") == "complex":
            eo = opts["emi"]
            freqs = np.logspace(math.log10(eo["f_min_hz"]), math.log10(eo["f_max_hz"]), int(eo["n_freq"]))
            # the in-plane directions asked for (x when only z is): one
            # realisation of an "isotropic" structure can still differ 1.6x
            # between x and y near percolation, which x and y together show
            edirs = emi_directions(opts)
            ebc = "film" if film else "periodic"
            prog.stage("EMI · complex admittivity",
                       f"{len(freqs)} frequencies × {len(edirs)} in-plane direction(s), sigma + j w eps",
                       units=0.0 if any(k[0] == "emi" for k in pre_cond) else 1.0)
            def emi_x(fq):
                X = emi_inputs(spec, table, fq, h, contact_mask)
                if X is not None and not X["bridged"]:
                    X["labels"] = labels
                return X
            with_films = _VOXEL_FILMS["on"] and contact_mask is not None
            log(f"    EMI: the RVE solved with complex admittivity at {len(freqs)} frequencies (x and y, {ebc})"
                + ("; with the resin films, gap voxels and contact links of the voxel solves" if with_films else ""))
            kap, recs = CC.spectrum(labels, table, freqs, directions=edirs, bc=ebc, tol=min(opts["tol"], 1e-7),
                                    should_stop=should_stop, log=log,
                                    pre={k[1:]: v for k, v in pre_cond.items() if k[0] == "emi"},
                                    inputs=emi_x if with_films else None)
            res_r["emi_complex"] = {"freq_hz": freqs.tolist(), "kappa_re": kap.real.tolist(),
                                    "kappa_im": kap.imag.tolist(), "records": recs,
                                    "directions": ["xyz"[d] for d in edirs], "bc": ebc}
            prog.end()
            if eo.get("fullwave"):
                fw_eng = eo.get("fullwave_engine", "builtin")
                fw_name = "openEMS" if fw_eng == "openems" else "Full wave"
                prog.stage("EMI · full-wave simulation", ("openEMS: " if fw_eng == "openems" else "") + "FDTD of the RVE slab, "
                           "voxel by voxel, 10-100 GHz", units=1.0)
                fw_last = {"t": 0.0}

                def fwcb(tag, step, n_exc, e_db):
                    # the energy against its maximum falls to the end
                    # criterion (1e-6) once the pulse has passed: drawn as
                    # the residual of the run. The narrow reference run is
                    # quick; the slab run is nearly all of the time, about
                    # 1.25 pulse lengths
                    now = time.time()
                    if now - fw_last["t"] < 1.0:
                        return
                    fw_last["t"] = now
                    frac = 0.02 if tag == "ref" else (0.03 + 0.96 * min(step / (1.25 * n_exc), 0.99) if n_exc else 0.03)
                    event("solver", name=f"{fw_name}: {'incident wave' if tag == 'ref' else 'RVE slab'} (energy)",
                          it=int(step), res=10.0 ** (e_db / 10.0), target=1e-6, progress=prog.sub(frac))
                # a conducting filler whose skin depth at the lowest
                # full-wave frequency is below the voxel: the FDTD does not
                # resolve its eddy currents, the homogenisation leaves them
                # out, so the two can differ widely there
                thin_skin = []
                for t_ in table:
                    sg_ = float(t_["props"].get("sigma", 0.0) or 0.0)
                    if t_["kind"] != "matrix" and sg_ > 1e3:
                        mr_ = max(float(t_["props"].get("mu_r", 1.0) or 1.0), 1.0)
                        dl_ = 1.0 / math.sqrt(math.pi * 10e9 * 4e-7 * math.pi * mr_ * sg_)
                        if dl_ < h * 1e-6:
                            thin_skin.append((t_["name"], dl_ * 1e6))
                for nm_, dl_ in thin_skin:
                    log(f"    note: at 10 GHz the skin depth of {nm_} ({dl_:.2g} µm) is below the voxel ({h:.3g} µm); "
                        f"the FDTD does not resolve its eddy currents and the homogenisation leaves them out, "
                        f"so the two can differ widely")
                try:
                    if fw_eng == "openems" and not FW.find_openems():
                        raise FileNotFoundError("openEMS is not installed (tools\\openEMS; 1_INSTALL.bat downloads it, "
                                                "the offline package contains it)")
                    res_r["emi_fullwave"] = FW.check(labels, table, h, os.path.join(out_dir, "fullwave"), log=log,
                                                     should_stop=should_stop, progress=fwcb, engine=fw_eng)
                    res_r["emi_fullwave"]["thin_skin"] = [{"name": nm_, "skin_um": dl_, "voxel_um": h}
                                                          for nm_, dl_ in thin_skin]
                    log(f"    full-wave simulation: largest SE difference to the homogenised slab "
                        f"{res_r['emi_fullwave']['max_diff_db']:.2f} dB ({res_r['emi_fullwave']['seconds']:.0f} s)")
                except InterruptedError:
                    raise
                except Exception as e:                               # noqa: BLE001
                    res_r["emi_fullwave"] = {"error": str(e)}
                    log(f"    full-wave simulation skipped: {e}")
                prog.end()

        if "emi_complex" in res_r:
            live("emi")

        # ---- resolution check (first realisation) ------------------------
        rc_mode = opts.get("resolution_check", "off")
        cond_keys = [k for k in COND if k in need and k in res_r]
        if first and cond_keys and (rc_mode == "on" or (rc_mode == "auto" and ginfo.get("touching_pairs", 0) > 0)):
            why = "particles touch at voxel level" if rc_mode == "auto" else "requested"
            prog.stage("Resolution check", f"the same structure on a 1.5× finer grid ({why})",
                       units=0.0 if any(str(k[0]).startswith("res:") for k in pre_cond) else 1.0)
            rc = _resolution_check(spec, ginfo, gen_phases, N, h, need, gas_factor, area_ratio, res_r, backend,
                                   log, should_stop, int((limits or {}).get("N_max", R.DEFAULT_LIMITS["N_max"]) or 0),
                                   pre=pre_cond, fine=rc_fine, net=(tet_geo or {}).get("contact_net"))
            rc_fine = None
            prog.end()
            if isinstance(rc, str):
                log(f"    resolution check not run: {rc}")
            else:
                for key, v in rc.items():
                    res_r[key]["resolution"] = v
                    title = COND[key]["title"]
                    checks.append({"id": f"{key}_res", "group": title,
                                   "label": "Change on a 1.5× finer grid of the same structure",
                                   "value": abs(v["change"]), "target": 0.03, "unit": "rel",
                                   "status": "pass" if abs(v["change"]) <= 0.03 else "warn",
                                   "note": f"{v['direction']} direction: {v['grid']} {v['base']:.4g} → {v['grid_fine']} "
                                           f"{v['fine']:.4g}; "
                                           + (f"extrapolated to fine voxels {v['extrapolated']:.4g}. "
                                              if v.get("extrapolated") is not None
                                              else f"not extrapolated: {v['extrapolation_note']}. ")
                                           + f"Run because {why}."})

        # ---- elasticity and thermal expansion ----------------------------
        if "cte" in need:
            el = _elastic_solve(labels, table, spec, h, backend, prog, log, event, should_stop,
                                viewer if first else None, first, pre_loads=pre_el, geo=tet_geo)
            consts = EL.engineering_constants(el["C"])
            el["constants"] = consts
            res_r["cte"] = el
            samples.setdefault("cte_alpha", []).append(el["alpha"][:3])
            samples.setdefault("cte_E", []).append(consts["E"])
            log(f"    α = {np.round(el['alpha'][:3], 3)} ppm/K, E = {np.round(consts['E'], 3)} GPa")
            el_mesh = (tet_geo or {}).get("mesh") if el.get("method") == "tet-fe" else None
            if opts.get("above_tg"):
                el["above_tg"] = _above_tg(labels, table, prog, log, event, should_stop, mesh=el_mesh,
                                           elinks=(tet_geo or {}).get("elinks") if el_mesh is not None else None)
            event("partial", key="cte", value=_clean(el["alpha"][:3]))
            live("cte")

        # ---- mechanical test (tension or compression) --------------------
        if "mechtest" in need and "cte" in res_r:
            st = MT.macro_state(res_r["cte"]["C"], opts["mechtest"])
            samples.setdefault("mt_modulus", []).append(st["modulus_GPa"])
            if first:
                tet_el = res_r["cte"].get("method") == "tet-fe"
                res_r["mechtest"] = _mech_test(labels, table, spec, st, h, prog, log, event, should_stop, viewer,
                                               mesh=(tet_geo or {}).get("mesh") if tet_el else None,
                                               elinks=(tet_geo or {}).get("elinks") if tet_el else None,
                                               u_loads=(tet_geo or {}).pop("u_loads", None) if tet_el else None)
                event("partial", key="mechtest", value=_clean(st["modulus_GPa"]))
                live("mechtest")

        # ---- viscosity of the uncured compound ---------------------------
        if "viscosity" in need:
            vo = opts["viscosity"]
            vtol = 1e-5 if spec["rve"]["quality"] == "fast" else 1e-6
            # a structure from an image: its particles separated, as spheres of their measured sizes (5.10.2)
            spec_full = spec
            if spec.get("image") and first:
                spec, visc_image = _image_particles(spec_full, labels, table, h, log,
                                                    store=ginfo.setdefault("_separated", {}) if isinstance(ginfo, dict) else None)
                visc_plan["spec"], visc_plan["image"] = spec, visc_image
            elif spec.get("image"):
                spec = visc_plan.get("spec", spec)
            # is the particle dynamics the answer here? spheres (no bubbles) above
            # 35 vol% or touching: the voxel flow solve cannot resolve their
            # films, so its value is not used - it is skipped unless its 3D
            # resin flow is asked for (option), and then solved at the same time
            # as the particle dynamics when that runs on a GPU
            from .solvers import suspension as SU
            solid_v = [i for i, ph in enumerate(spec["phases"])
                       if not ph["void"] and ph["shape"] not in G.NON_PARTICLE and ph["vf"] > 0]
            dem_possible = (vo["dem"]["on"] and bool(solid_v)
                            and not any(ph["void"] and ph["vf"] > 0 for ph in spec["phases"]))
            if first:
                phi_v = float(sum(v for v, t in zip(vf_labels, table)
                                  if t["kind"] in ("core", "shell") and float(t["props"]["E"]) > 0))
                touch_v = int(rinfo.get("touching_pairs", 0) or 0)
                dem_answer = dem_possible and not (phi_v <= 0.35 and touch_v == 0)
                # a structure read from an image or a particle list: its spheres where they are (5.10.2)
                found_ = {table[li]["phase"]: sp_ for li, sp_ in ((ginfo or {}).get("_separated") or {}).items()}
                visc_plan["spheres_at"] = (_sphere_start(spec, solid_v, ginfo, found_, log)
                                           if dem_possible else None)
                visc_plan.update(phi=phi_v, touching=touch_v, dem_answer=dem_answer,
                                 skip_rve=dem_answer and not vo["rve_with_dem"],
                                 concurrent=bool(vo["rve_with_dem"] and dem_possible and vo["dem"]["backend"] != "cpu"
                                                 and (SU.cuda_device_count() > 0
                                                      or os.environ.get("MPSIM_DEM_CONCURRENT") == "1")))
            try:
                import numba
                vworkers = int(numba.get_num_threads())
            except Exception:                                            # noqa: BLE001
                vworkers = -1
            dem_job = None
            if first and visc_plan["concurrent"]:
                # [eta] for the stresslet before the analysis has its own: the
                # closed forms of the particle dynamics, else those of the
                # analysis (a platelet stack of aspect 10 took 2.5 here)
                eta_c, eta_cb = dem_intrinsic(spec, solid_v)
                if eta_cb != "closed form" and _eta_closed(spec, solid_v) is not None:
                    eta_c, eta_cb = _eta_closed(spec, solid_v), "closed form"
                dem_job = _DemProcess(spec, solid_v, float(sum(spec["phases"][i]["vf"] for i in solid_v)), vo,
                                      viewer, log, eta_int=(eta_c, eta_cb) if eta_cb == "closed form" else None,
                                      start=_dem_start(ginfo), spheres_at=visc_plan.get("spheres_at"))
                log("    the particle dynamics runs on the GPU in its own process, at the same time as the flow "
                    "solve below")
            if visc_plan["skip_rve"]:
                sph_v = all(spec["phases"][i]["shape"] == "sphere" for i in solid_v)
                why = (f"{'spheres' if sph_v else 'particles'} at {100 * visc_plan['phi']:.0f} vol%"
                       + (f", {visc_plan['touching']} touching pairs" if visc_plan["touching"] else ""))
                prog.stage("Viscosity · RVE flow solve not needed",
                           f"the particle dynamics gives the answer ({why}); the option 'Also solve the resin flow on "
                           f"the RVE' adds it", units=4.0)
                if first:
                    log(f"    RVE flow solve skipped: the particle dynamics gives the answer here ({why}); the "
                        f"voxel flow solve cannot resolve the resin films between such particles")
                res_r["viscosity"] = {"skipped": f"the particle dynamics gives the answer ({why})",
                                      "touching_pairs": visc_plan["touching"]}
                prog.end()
            else:
                prog.stage("Viscosity · creeping flow of the resin around the fillers",
                           "voxel FE (B-bar) · FFT-preconditioned CG · 3 shear planes + extension", units=4.0)
                vnames = ["yz", "xz", "xy", "extension"]

                def cbv(plane, it, res):
                    k = vnames.index(plane)
                    event("solver", name=f"Viscosity, shear {plane}" if plane != "extension" else "Viscosity, extension",
                          it=it, res=res, target=vtol, progress=prog.sub(min(k + 0.5, 3.99) / 4.0))
                    if dem_job is not None:
                        dem_job.poll()
                        st_ = dem_job.status()
                        if st_:
                            event("stage", name="Viscosity · creeping flow of the resin around the fillers",
                                  detail=f"voxel FE, {plane} · at the same time on the GPU, {st_}",
                                  progress=prog.sub(min(k + 0.5, 3.99) / 4.0))
                if first and _LIVE["dir"]:
                    cbv.snapshot = LV.Multi(_LIVE["dir"], "viscosity", "Viscosity, shear",
                                            "Resin velocity disturbance |v'| (wall speed per voxel)")
                try:
                    vr = VI.effective_viscosity(labels, VI.phase_viscosities(table), tol=vtol, progress=cbv,
                                                should_stop=should_stop, workers=vworkers, keep_field=first,
                                                log=log)
                except BaseException:
                    if dem_job is not None:              # stopped or failed: the GPU process ends too
                        dem_job.cancel()
                    raise
                vfield = vr.pop("field", None)
                vvel = vr.pop("velocity", None)
                if first and viewer is not None and vfield is not None:
                    # a quantity of the resin: the fillers are rigid and their
                    # inside is zero, so the particle surfaces read the resin
                    # beside them (read from inside, every particle came out the
                    # bottom colour of the scale)
                    viewer.add_field("visc_gd", vfield, "Local shear rate / applied shear rate (xy shear)", "-", "Viscosity",
                                     note="Where the resin is sheared hardest between the fillers", in_matrix=True)
                if first and viewer is not None and vvel is not None:
                    try:
                        vr["flow_lines"] = _shear_flow_layer(viewer, vvel, h)
                    except Exception as e:                                   # noqa: BLE001
                        log(f"    (the flow lines could not be drawn: {e})")
                del vfield, vvel
                vr["touching_pairs"] = rinfo.get("touching_pairs", 0)
                samples.setdefault("viscosity", []).append(vr["mu_r"])
                res_r["viscosity"] = vr
                sh_txt = " / ".join(f"{vr['shear'][p_]:.4g}" for p_ in ("yz", "xz", "xy"))
                log(f"    relative viscosity μr = {vr['mu_r']:.4g} (shear yz / xz / xy {sh_txt}, "
                    f"extension {vr['extension']:.4g})")
                event("partial", key="viscosity", value=_clean([vr["shear"][p] for p in ("yz", "xz", "xy")]))
                prog.end()
            if first:
                vx = {}
                solid = [i for i, ph in enumerate(spec["phases"])
                         if not ph["void"] and ph["shape"] not in G.NON_PARTICLE and ph["vf"] > 0]
                if solid:
                    prog.stage("Viscosity · maximum packing fraction", "random close packing of these particles", units=1.0)
                    sp_solid = ([dict(spec["phases"][i], void=False) for i in solid] if spec_full.get("image")
                                else [dict(gen_phases[i], void=False) for i in solid])          # outer sizes
                    try:
                        vx.update(max_packing(sp_solid, vo, log, should_stop))
                    except BaseException:
                        if dem_job is not None:
                            dem_job.cancel()
                        raise
                    prog.end()
                else:
                    vx["phi_m"] = vo["phi_m"]
                eta_cf = _eta_closed(spec, solid)
                if eta_cf is not None:
                    vx["eta"], vx["eta_basis"] = eta_cf, "closed form"
                elif solid and vo["dilute_rve"]:
                    prog.stage("Viscosity · intrinsic viscosity", "dilute RVE of the same particles", units=1.0)
                    try:
                        vx["eta"], vx["dilute"] = _dilute_eta([gen_phases[i] for i in solid], log, should_stop,
                                                              vworkers)
                        vx["eta_basis"] = "dilute RVE"
                    except InterruptedError:
                        raise
                    except Exception as e:                               # noqa: BLE001
                        log(f"    dilute RVE failed ({e}); [η] = 2.5 is used")
                        vx["eta"], vx["eta_basis"] = 2.5, "sphere value (dilute RVE failed)"
                    prog.end()
                else:
                    vx["eta"], vx["eta_basis"] = 2.5, "sphere value"
                res_r["viscosity_extra"] = vx
                # particle dynamics of the spheres (all solid phases spheres, no bubbles)
                if dem_job is not None and not (vo["dem"]["on"] and solid):
                    dem_job.cancel()
                if vo["dem"]["on"] and solid:
                    bubbles_ = any(ph["void"] for ph in spec["phases"])
                    if bubbles_:
                        res_r["viscosity_dem"] = {"error": "bubbles are not in the particle dynamics; the RVE flow solve and "
                                                           "Krieger-Dougherty are used"}
                    else:
                        phi_s = float(sum(spec["phases"][i]["vf"] for i in solid))
                        vo_run = vo
                        if dem_job is not None:
                            try:
                                res_r["viscosity_dem"] = dem_job.wait(viewer if first else None, prog, event,
                                                                      should_stop, 3.0 + float(vo["dem"]["rates"] or 0))
                            except InterruptedError:
                                raise
                            except Exception as e:                       # noqa: BLE001
                                # the GPU process failed: once more here, on the CPU
                                log(f"    the particle dynamics process failed ({e}); it is run again here on the CPU")
                                vo_run = dict(vo, dem=dict(vo["dem"], backend="cpu"))
                                dem_job = None
                        if dem_job is None:
                            try:
                                res_r["viscosity_dem"] = _dem_viscosity(
                                    spec, solid, phi_s, vo_run, log, event, prog, should_stop, viewer if first else None,
                                    eta_int=(vx["eta"], vx.get("eta_basis", "dilute RVE")) if vx.get("eta") is not None
                                    else None, start=_dem_start(ginfo), spheres_at=visc_plan.get("spheres_at"))
                            except InterruptedError:
                                raise
                            except Exception as e:                       # noqa: BLE001
                                prog.end()
                                res_r["viscosity_dem"] = {"error": f"the particle dynamics failed: {e}"}
                                log(f"    particle dynamics not run: {e}")
            if spec_full.get("image") and first:
                res_r["viscosity_image"] = visc_plan.get("image") or {}
                if "grains" not in need:
                    _write_image_particle_files(out_dir, table, ginfo, h, labels.shape, log)
            spec = spec_full

        # ---- moisture ------------------------------------------------------
        if "moisture" in need:
            mesh_m = _moisture_mesh(spec, tet_geo, res_r, h, log)
            ef_m = None
            if mesh_m is not None:
                ef_m = (tet_geo or {}).get("elinks") if "cte" in res_r else elastic_links_for(spec, tet_geo, mesh_m,
                                                                                             labels, log)
            res_r["moisture"] = _moisture_solve(labels, table, spec, h, vf_labels, prog, log, event, should_stop,
                                                viewer if first else None, first,
                                                C_known=(res_r.get("cte") or {}).get("C"), pre=pre_cond,
                                                mesh=mesh_m, elinks=ef_m)
            event("partial", key="moisture", value=_clean([res_r["moisture"]["wt_pct"]]))
            live("moisture")

        # ---- curing (first realisation) --------------------------------------
        if "cure" in need and first:
            mesh_c = _moisture_mesh(spec, tet_geo, res_r, h, log) if opts["cure"]["composite"] else None
            ef_c = None
            if mesh_c is not None:
                ef_c = (tet_geo or {}).get("elinks") if "cte" in res_r else elastic_links_for(spec, tet_geo, mesh_c, labels, log)
            res_r["cure"] = _cure_solve(labels, table, spec, h, vf_labels, prog, log, event, should_stop, res_r, mesh=mesh_c,
                                        elinks=ef_c)
            event("partial", key="cure", value=_clean([res_r["cure"]["X_end"]]))
            live("cure")

        # ---- coupled analyses of the film (first realisation) ---------------
        if "thermomech" in need and first:
            res_r["thermomech"] = _thermomech_solve(labels, table, spec, h, gas_factor, area_ratio, contact_mask,
                                                    prog, log, event, should_stop, viewer, aniso=aniso_th)
            event("partial", key="thermomech", value=_clean([res_r["thermomech"]["warpage_um"]]))
            live("thermomech")
        if "joule" in need and first:
            res_r["joule"] = _joule_solve(labels, table, spec, h, gas_factor, area_ratio, contact_mask, prog, log,
                                          event, should_stop, viewer)
            event("partial", key="joule", value=_clean([s_["T_max"] for s_ in res_r["joule"]["steps"]]))
            live("joule")

        if "permeability" in need:
            wr = CD.wrapping_axes(pore_open)
            # a direction that is not solved stays unknown (NaN, shown as "-"), not 0: a zero read as an
            # impermeable direction and pulled the mean permeability down by the unsolved directions
            Kt = np.full((3, 3), np.nan)
            flow_stats = {}
            u_filt = None
            for d in dirs:
                di = "xyz".index(d)
                prog.stage(f"Permeability · {d} direction", "NASA PuMA Stokes FE",
                           units=0.0 if ("stokes", d) in pre_cond else 2.0)
                if not wr[di]:
                    log(f"    no connected pore path along {d}: permeability = 0")
                    prog.end()
                    continue

                def cbp(tag, it, res, tgt, frac, d=d):
                    event("solver", name=f"Stokes flow {d}", it=it, res=res, target=tgt, progress=prog.sub(frac))
                pre_s = pre_cond.get(("stokes", d))
                if pre_s is not None:
                    # solved in the pool, side by side with the other directions
                    Kmat, faces, st = pre_s["K"], pre_s["faces"], dict(pre_s["stats"])
                else:
                    pr = PB.permeability(flow_labels, void_labels, h_m, d, tol=opts["tol"],
                                         progress=cbp, should_stop=should_stop)
                    Kmat, faces = pr["K"], pr["faces"]
                    st = {"seconds": pr["seconds"], "iterations": pr["iterations"], "converged": pr["converged"]}
                    del pr
                Kt[:, di] = Kmat[:, di] if Kmat.ndim == 2 else Kmat
                if faces is not None and faces.shape[:3] == labels.shape:
                    comps = [0.5 * (faces[..., k] + np.roll(faces[..., k], -1, k)) for k in range(3)]     # in the voxels
                    speed = np.sqrt(comps[0] ** 2 + comps[1] ** 2 + comps[2] ** 2)
                    u_d = float(comps[di][pore_open].mean(dtype=np.float64))
                    st["hydraulic_tortuosity"] = float(speed[pore_open].mean(dtype=np.float64) / abs(u_d)) if u_d else None
                    if first and viewer is not None:
                        viewer.add_field(f"perm_{d}_u", speed, f"Velocity magnitude |u| ({d.upper()} pressure gradient)",
                                         "m/s", "Flow", note="Unit pressure gradient (1 Pa/m) and viscosity 1 Pa·s")
                        viewer.add_field(f"perm_{d}_ud", comps[di], f"Velocity component u{d} ({d.upper()} pressure gradient)",
                                         "m/s", "Flow", diverging=True)
                        if d == dirs[0]:
                            # the streamlines are the flow path through the pore
                            # space, and their mean length is a second, independent
                            # estimate of the hydraulic tortuosity
                            st["field_lines"] = _vector_layer(viewer, f"perm_{d}_u", np.stack(comps, axis=-1),
                                                              pore_open, d, h, "Velocity u", "m/s", "Flow",
                                                              f"perm_{d}_u", faces=faces)
                    if first and d == dirs[0] and "filtration" in need:
                        u_filt = faces                      # carried into the filtration stage
                    del speed, comps
                del faces
                flow_stats[d] = st
                log(f"    permeability {d}: {Kt[di, di]:.4g} m² ({st['seconds']:.1f} s)")
                prog.end()
            res_r["permeability"] = {"tensor": Kt, "percolation": wr, "stats": flow_stats}
            if first and pore_open.any():
                try:
                    _area, sv_open = PB.surface_area(pore_open.astype(np.uint8), [1], h_m)
                    res_r["permeability"]["specific_surface_open_1pm"] = sv_open
                except Exception:                                      # noqa: BLE001
                    pass
            samples.setdefault("permeability", []).append(np.diag(Kt))

            # ---- filtration: particles carried by that same flow ----------
            if first and "filtration" in need and u_filt is not None:
                from . import filtration as FI
                prog.stage("Filtration efficiency", "particle tracking through the Stokes field", units=0.7)
                di0 = "xyz".index(dirs[0])
                try:
                    lam = float(1.380649e-23 * opts["temperature_K"]
                                / (np.sqrt(2.0) * np.pi * (gas["molecule_diameter_nm"] * 1e-9) ** 2
                                   * gas["pressure_Pa"]))
                    fopts = {**opts["filtration"], "direction": dirs[0],
                             "temperature_K": opts["temperature_K"]}
                    fres, fpaths = FI.analyse(u_filt, pore_open, h, {**gas, "mean_free_path_m": lam},
                                              fopts, K_m2=float(Kt[di0, di0]), log=log)
                    fres["mean_free_path_nm"] = lam * 1e9
                    res_r["filtration"] = fres
                    if viewer is not None and fpaths:
                        by_d = {}
                        for pth in fpaths:
                            by_d.setdefault(pth["diameter_um"], []).append(pth)
                        for i, (d0, lines) in enumerate(sorted(by_d.items())):
                            whole = {ln["line"]: ln.get("captured") for ln in lines}     # a track is drawn in pieces
                            n_cap = sum(1 for c in whole.values() if c)
                            viewer.add_paths(f"path_filt_{i}", lines,
                                             f"Particle tracks, {d0:g} µm ({n_cap} of {len(whole)} captured)",
                                             "Filtration", kind="particle", diameter_um=d0,
                                             note="Convection, inertia, Brownian motion and interception in the solved flow")
                        # the smallest particles are caught within a voxel or two
                        # of where they start, so their tracks show almost
                        # nothing; the most penetrating size is the one that
                        # travels through the structure and is worth opening
                        if fres.get("mpps_um") is not None:
                            keys = {d0: f"path_filt_{i}" for i, (d0, _ln) in enumerate(sorted(by_d.items()))}
                            if keys:
                                fres["mpps_path_key"] = keys[min(keys, key=lambda d: abs(d - fres["mpps_um"]))]
                except Exception as e:                                # noqa: BLE001
                    res_r["filtration"] = {"error": f"{type(e).__name__}: {e}"}
                    log(f"    filtration failed: {e}")
                del u_filt
                u_filt = None
                prog.end()

        C_first = None
        # sound enters a layer through its thickness: JCA uses z when solved
        ac_dir = "z" if "z" in dirs else dirs[0]
        if "permeability" in need:
            live("permeability")
        if "tortuosity" in need:
            tt = {}
            for d in dirs:
                prog.stage(f"Diffusion · {d} direction", "NASA PuMA continuum tortuosity",
                           units=0.0 if ("tort", d) in pre_cond else 0.5)

                def cbt(tag, it, res, tgt, frac, d=d):
                    event("solver", name=f"Diffusion {d}", it=it, res=res, target=tgt, progress=prog.sub(frac))
                tr = pre_cond.get(("tort", d))
                if tr is None:
                    tr = PB.tortuosity(flow_labels, void_labels, h_m, d, tol=opts["tol"],
                                       progress=cbt, should_stop=should_stop)
                tt[d] = {k: tr[k] for k in ("tortuosity", "d_eff", "porosity", "seconds", "converged")}
                tt[d]["formation_factor"] = 1.0 / tr["d_eff"] if tr["d_eff"] > 0 else None
                if first and viewer is not None:
                    # the pores only: the solve holds the end faces at 0 and 1 across the solid as well
                    C_ = np.asarray(tr["C"])
                    viewer.add_field(f"tort_{d}_C", np.where(pore_open, C_, 0.0) if C_.shape == pore_open.shape else C_,
                                     f"Concentration ({d.upper()} gradient)", "-", "Diffusion")
                if first and "acoustics" in need and d == ac_dir:
                    C_first = np.asarray(tr["C"], float)
                log(f"    diffusion {d}: τ = {tr['tortuosity']:.4g}, D_eff/D₀ = {tr['d_eff']:.4g}")
                del tr
                prog.end()
            res_r["tortuosity"] = tt
            samples.setdefault("tortuosity", []).append([tt[d]["d_eff"] for d in dirs])
            if first and pore_open is not None and pore_open.any():
                lt = MO.local_thickness(pore_open)
                res_r["open_pore_diameter_um"] = float(lt[pore_open].mean()) * h
                del lt

        if "tortuosity" in need:
            live("tortuosity")

        # ---- first realisation only: analyses of the image ---------------
        if first and "acoustics" in need and C_first is not None:
            prog.stage("Acoustic absorption", "Johnson–Champoux–Allard from the RVE fields", units=0.3)
            try:
                phi_o = float(pore_open.mean())
                Kd = [res_r["permeability"]["tensor"][i, i] for i in range(3) if res_r["permeability"]["tensor"][i, i] > 0]
                taus = [v["tortuosity"] for v in res_r["tortuosity"].values() if v["tortuosity"]]
                area, _sv = PB.surface_area(pore_open.astype(np.uint8), [1], h_m)
                ratio = area / max(AC.voxel_face_area(pore_open, h_m), 1e-300)
                lam = AC.viscous_length(C_first, pore_open, h_m, ac_dir, ratio)
                lam_p = 2.0 * float(pore_open.sum()) * h_m ** 3 / area
                ai = "xyz".index(ac_dir)
                K_dir = float(res_r["permeability"]["tensor"][ai, ai])
                K_mean = K_dir if K_dir > 0 else float(np.mean(Kd))
                sigma_f = gas["viscosity_Pa_s"] / K_mean
                t_dir = (res_r["tortuosity"].get(ac_dir) or {}).get("tortuosity")
                a_inf = float(t_dir) if t_dir else float(np.mean(taus))
                ao = opts["acoustics"]
                f = np.geomspace(ao["f_min_hz"], ao["f_max_hz"], 140)
                ab = AC.absorption(f, ao["thickness_mm"] * 1e-3, phi_o, sigma_f, a_inf, lam, lam_p, gas)
                res_r["acoustics"] = {"direction": ac_dir, "porosity": phi_o, "flow_resistivity_Pa_s_m2": sigma_f, "tortuosity": a_inf,
                                      "viscous_length_um": lam * 1e6, "thermal_length_um": lam_p * 1e6,
                                      "thickness_mm": ao["thickness_mm"], "spectrum": ab,
                                      "nrc": AC.nrc(f, ab["alpha"]),
                                      "alpha_at": {str(int(b)): float(np.interp(math.log10(b), np.log10(f), ab["alpha"]))
                                                   for b in (125, 250, 500, 1000, 2000, 4000, 8000) if f[0] <= b <= f[-1]}}
                log(f"    JCA: σ = {sigma_f:.4g} Pa·s/m², α∞ = {a_inf:.3g}, Λ = {lam*1e6:.3g} µm, Λ' = {lam_p*1e6:.3g} µm")
            except Exception as e:                                        # noqa: BLE001
                res_r["acoustics"] = {"error": f"{type(e).__name__}: {e}"}
                log(f"    acoustic analysis failed: {e}")
            prog.end()
        del C_first

        if first and "acoustics" in need:
            live("acoustics")
        if first and "radiation" in need:
            ro = opts["radiation"]
            prog.stage("Radiative extinction", f"NASA PuMA ray casting · {ro['sources']} sources × {ro['rays']} rays",
                       units=0.0 if ("radiation",) in pre_cond else 0.5)
            try:
                rr = pre_cond.get(("radiation",)) or PB.radiation(labels, void_labels, h_m, ro["sources"], ro["rays"],
                                                                   should_stop)
                beta = float(rr["beta_mean_1pm"])
                area, sv = PB.surface_area(labels, void_labels, h_m)
                phi_v = float(void_mask.mean())
                n2 = ro["refractive_index"] ** 2
                Ts = np.linspace(300.0, 2000.0, 35)
                # Rosseland's law for the pores, whose share of the section is phi: nothing passes through the solid
                rad_k = lambda T, be: 16.0 * n2 * SIGMA_SB * phi_v * T ** 3 / (3.0 * be)                      # noqa: E731
                T_ro = ro["temperature_K"]
                rr.update({"temperature_K": T_ro, "porosity": phi_v,
                           "refractive_index": ro["refractive_index"],
                           "k_rad_W_mK": rad_k(T_ro, beta),
                           "k_rad_axes_W_mK": [rad_k(T_ro, b) for b in rr["beta_1pm"]],
                           "k_rad_curve": {"T_K": Ts.tolist(), "k_W_mK": rad_k(Ts, beta).tolist()},
                           "mean_chord_beta_1pm": sv / (4.0 * phi_v) if phi_v > 0 else None,
                           "specific_surface_1pm": sv})
                # in an insulating material the two transport paths add: the
                # conduction solved above plus the Rosseland radiative term is
                # what a hot-plate measurement of this structure would read
                if res_r.get("thermal") is not None and res_r["thermal"].get("tensor") is not None:
                    kd = np.diag(np.asarray(res_r["thermal"]["tensor"], float))
                    on = np.isfinite(kd)                                  # the directions solved, both parts along them
                    if on.any():
                        k_cond, k_r = float(kd[on].mean()), float(np.asarray(rr["k_rad_axes_W_mK"])[on].mean())
                        rr["k_conduction_W_mK"] = k_cond
                        rr["k_total_W_mK"] = k_cond + k_r
                        rr["radiation_share"] = k_r / max(k_cond + k_r, 1e-300)
                res_r["radiation"] = rr
                log(f"    extinction coefficient β = {beta:.4g} 1/m, mean free path {rr['mean_free_path_um']:.4g} µm, Rosseland k_rad({ro['temperature_K']:g} K) = {rr['k_rad_W_mK']:.4g} W/m·K"
                    + (f", conduction + radiation = {rr['k_total_W_mK']:.4g} W/m·K" if rr.get("k_total_W_mK") else ""))
            except Exception as e:                                        # noqa: BLE001
                res_r["radiation"] = {"error": f"{type(e).__name__}: {e}"}
                log(f"    radiation analysis failed: {e}")
            prog.end()

        if first and "radiation" in need:
            live("radiation")
        if first and "morphology" in need:
            groups = _phase_groups(table, void_labels)
            prog.stage("Porosity and size distributions", "PoreSpy · NASA PuMA",
                       units=0.0 if any(("morph", g[0]) in pre_cond for g in groups) else 1.0)
            morph = {}
            for gkey, gname, ids in groups:
                if should_stop is not None and should_stop():
                    raise InterruptedError
                try:
                    pm_ = pre_cond.get(("morph", gkey))
                    if pm_ is not None:
                        mres, lt = pm_["res"], pm_.get("lt")
                    else:
                        mres, lt = MO.analyse_phase(labels, ids, h)
                        try:
                            area, sv = PB.surface_area(labels, ids, h_m)
                            mres["surface_area_m2"], mres["specific_surface_1pm"] = area, sv
                            mres["mean_intercept_length_um"] = [v * 1e6 for v in
                                                                PB.mean_intercept_length(labels, ids, h_m)]
                        except Exception as e:                       # noqa: BLE001
                            mres["surface_error"] = str(e)
                    if lt is not None and viewer is not None:
                        viewer.add_field(f"lt_{gkey}", lt * h, f"Local thickness ({gname})", "µm", "Structure")
                    morph[gkey] = {"name": gname, **mres}
                    sd = mres.get("size_distribution") or {}
                    log(f"    {gname}: volume fraction {100*mres['volume_fraction']:.2f} %, D50 {sd.get('d50_um', float('nan')):.3g} µm, "
                        f"{mres['clusters']['n_clusters']} clusters")
                except Exception as e:                               # noqa: BLE001
                    morph[gkey] = {"name": gname, "error": f"{type(e).__name__}: {e}"}
                    log(f"    {gname}: structure analysis failed ({e})")
            res_r["morphology"] = morph
            res_r["profiles"] = PO.fraction_profiles(labels, len(table), h)
            prog.end()

        if first and "morphology" in need:
            live("morphology")
        if first and "percolation" in need:
            from . import percolation as PC
            groups = [(k, n, ids, k != "pores") for k, n, ids in _phase_groups(table, void_labels)]
            prog.stage("Percolation paths", "connected clusters · geodesic shortest paths",
                       units=0.0 if any(("perc", g[0]) in pre_cond for g in groups) else 1.0)
            perc = {}
            for gkey, gname, ids, full in groups:
                if should_stop is not None and should_stop():
                    raise InterruptedError
                try:
                    pp_ = pre_cond.get(("perc", gkey))
                    if pp_ is not None:
                        m, pres, pfields = None, pp_["res"], pp_.get("fields") or {}
                    else:
                        m = np.isin(labels, ids)
                        # which particle can pass is a question about the pore
                        # space; a solid phase conducts, it does not let spheres through
                        pres, pfields = PC.analyse(m, h, dirs, full_connectivity=full,
                                                   want_fields=viewer is not None, want_paths=not full)
                    perc[gkey] = {"name": gname, **pres}
                    d0 = dirs[0]
                    if viewer is not None and not full:
                        for d in dirs:
                            rows = pres["by_direction"][d].get("passable_spheres") or []
                            top = next((r for r in rows if r.get("polyline_um")), None)
                            if not top:
                                continue
                            viewer.add_paths(f"path_{gkey}_{d}", [{"points_um": top["polyline_um"]}],
                                             f"Largest passing sphere, {top['diameter_um']:.3g} µm ({d.upper()})",
                                             "Percolation", kind="particle", diameter_um=top["diameter_um"],
                                             summary={k: top[k] for k in ("path_length_um", "tortuosity", "n_paths")},
                                             note="Route of the centre of the largest sphere that crosses the sample")
                    if viewer is not None:
                        for dd in dirs:
                            if f"class_{dd}" in pfields:
                                viewer.add_field(f"perc_{gkey}_{dd}", pfields[f"class_{dd}"],
                                                 f"Percolation class ({gname}, {dd.upper()}): 3 spanning, 2 dead end, 1 isolated",
                                                 "-", "Percolation", categorical=True)
                            if f"geodesic_{dd}" in pfields:
                                viewer.add_field(f"geo_{gkey}_{dd}", pfields[f"geodesic_{dd}"],
                                                 f"Geodesic path length from the {dd.upper()} inlet ({gname})", "µm", "Percolation")
                    del m, pfields
                    def _largest(v):
                        rows = v.get("passable_spheres") or []
                        return f", largest sphere {rows[0]['diameter_um']:.3g} µm" if rows else ""
                    txt = ", ".join(f"{d}: " + ("spanning" if v["percolates"] else "blocked")
                                    + (f", τ_geo {v['geodesic_tortuosity']:.3g}" if v.get("geodesic_tortuosity") else "")
                                    + _largest(v)
                                    for d, v in pres["by_direction"].items())
                    log(f"    percolation {gname} ({pres['connectivity']}-connectivity): {txt}")
                except Exception as e:                                # noqa: BLE001
                    perc[gkey] = {"name": gname, "error": f"{type(e).__name__}: {e}"}
                    log(f"    percolation analysis of {gname} failed: {e}")
            res_r["percolation"] = perc
            prog.end()

        if first and "percolation" in need:
            live("percolation")
        if first and "porosimetry" in need:
            po = opts["porosimetry"]
            pp_ = pre_cond.get(("poros", None))
            prog.stage("Porosimetry and capillary pressure", f"PoreSpy morphological drainage · {po['fluid']}",
                       units=0.0 if pp_ is not None else 1.0)
            try:
                if pp_ is not None:
                    pres, pfield = pp_["res"], pp_.get("field")
                else:
                    pres, pfield = PO.porosimetry(void_mask, h, po["surface_tension_N_m"], po["contact_angle_deg"],
                                                  po["steps"], dirs, log=log)
                pres["fluid"] = po["fluid"]
                if pfield is not None and viewer is not None:
                    viewer.add_field("mip_d", pfield, f"Pore-entry diameter ({po['fluid']} intrusion)", "µm", "Porosimetry")
                res_r["porosimetry"] = pres
            except Exception as e:                                        # noqa: BLE001
                res_r["porosimetry"] = {"error": f"{type(e).__name__}: {e}"}
                log(f"    porosimetry failed: {e}")
            prog.end()

        if first and "porosimetry" in need:
            live("porosimetry")
        if first and "pore_network" in need:
            pn_ = pre_cond.get(("network", None))
            prog.stage("Pore network extraction", "PoreSpy SNOW2", units=0.0 if pn_ is not None else 1.0)
            try:
                if pn_ is not None:
                    nres, nview = pn_["res"], pn_["view"]
                else:
                    nres, nview = PO.pore_network(void_mask, h, log=log)
                if viewer is not None:
                    viewer.add_network(nview)
                res_r["pore_network"] = nres
            except Exception as e:                                        # noqa: BLE001
                res_r["pore_network"] = {"error": f"{type(e).__name__}: {e}"}
                log(f"    pore network extraction failed: {e}")
            prog.end()

        if first and "pore_network" in need:
            live("pore_network")
        if first and "grains" in need:
            pg_ = pre_cond.get(("grains", None))
            prog.stage("Grain and filler analysis", "particle list · PoreSpy · NASA PuMA",
                       units=0.0 if pg_ is not None else 1.0)
            try:
                from . import grains as GR
                if pg_ is not None:
                    gres, glt = pg_["res"], pg_.get("lt")
                else:
                    gres, glt = GR.analyse(spec, ginfo, labels, table, h, log=log)
                if rinfo.get("particle_sizes"):
                    # every dimension realised against the input, by spec phase
                    gres = dict(gres, sizes=rinfo["particle_sizes"])
                comps = gres.pop("_components", None) if isinstance(gres, dict) else None
                if isinstance(gres, dict):
                    gres.pop("_particles", None)
                if comps is not None:
                    # an image: its particles (touching ones separated) and their size distribution as files
                    try:
                        GR.write_components(out_dir, comps)
                        GR.write_psa_files(out_dir, gres.get("sizes") or {})
                    except Exception as e:                            # noqa: BLE001
                        log(f"    (the grain files could not be written: {e})")
                    if first:
                        _write_image_particle_files(out_dir, table, ginfo, h, labels.shape, log)
                if glt is not None and viewer is not None:
                    viewer.add_field("grain_matrix_lt", glt * h, "Matrix ligament thickness between particles",
                                     "µm", "Grains", in_matrix=True)
                res_r["grains"] = gres
            except Exception as e:                                        # noqa: BLE001
                res_r["grains"] = {"error": f"{type(e).__name__}: {e}"}
                log(f"    grain analysis failed: {e}")
            prog.end()

        if first and "grains" in need:
            live("grains")
        realisations.append(rinfo)
        if first:
            results_first = res_r
        del void_mask, open_mask, flow_labels
        if settle and not direct:
            # a statistical RVE: realisations until the 95 % confidence
            # interval of every mean is within the target (Kanit et al. 2003,
            # e_rel = 2 D_Z(V) / (Z sqrt(n)); here with Student's t)
            worst, which = settle_worst(samples)
            if worst is not None:
                log(f"   after {r + 1} realisations: the widest relative 95 % confidence interval of a mean is "
                    f"{100 * worst:.2f} % ({which}); target {settle['target_pct']:g} %")
            if r + 1 >= settle["n_min"] and worst is not None and worst <= settle["target_pct"] / 100.0:
                log(f"   the means are settled after {r + 1} realisations")
                break
    if settle and not direct:
        seeds = len(realisations)
        settled = settle_worst(samples)

    # ------------------------------------------------------------------ view
    meta = None
    if not direct:
        prog.stage("Visualisation data", "field values on the surfaces", units=1.5)
        try:
            viewer.sample_surfaces()
            meta = viewer.finish()
        except Exception as e:                                       # noqa: BLE001
            log(f"   !! the visualisation data could not be written: {e}")
            log(traceback.format_exc())
        prog.end()

    # ---------------------------------------------------------- aggregation
    live_box["final"] = True
    props, composition, rho, cp = aggregate(results_first, realisations, checks)

    # --------------------------------------------------------------- layer
    layer = {"schema": "mpsim.layer/1", "name": spec["name"], "created": time.strftime("%Y-%m-%d %H:%M:%S"),
             "density_g_cm3": rho, "cp_J_kgK": cp, "porosity": composition["porosity"]}
    if plan.get("film"):
        # the tensors belong to this film as it stands (its surface layers
        # included), not to a bulk material that could be cut to any thickness
        layer["film"] = {"thickness_um": plan["T_um"], "lateral_um": plan["L_um"],
                         "conduction": "z between plates on the two faces; x and y periodic with insulated faces"}
    for key, tag in (("thermal", "k_W_mK"), ("electrical", "sigma_S_m"), ("dielectric", "eps_r"), ("magnetic", "mu_r")):
        if key in props:
            layer[tag] = props[key]["tensor"]
    if "dielectric" in props:
        layer["tan_d"] = props["dielectric"]["tan_d"]
    if "cte" in props:
        layer["C_GPa"] = props["cte"]["C"]
        layer["alpha_ppm_K"] = props["cte"]["alpha"]
    if "permeability" in props:
        layer["permeability_m2"] = props["permeability"]["tensor"]
    if "tortuosity" in props and props["tortuosity"].get("mean_d_eff"):
        layer["diffusivity_ratio"] = props["tortuosity"]["mean_d_eff"]
    if "acoustics" in props and "flow_resistivity_Pa_s_m2" in props["acoustics"]:
        a = props["acoustics"]
        layer["jca"] = {k: a[k] for k in ("porosity", "flow_resistivity_Pa_s_m2", "tortuosity",
                                          "viscous_length_um", "thermal_length_um")}
    if "radiation" in props and props["radiation"].get("beta_mean_1pm"):
        layer["extinction_1pm"] = props["radiation"]["beta_1pm"]
    if "emi" in props and props["emi"].get("complex"):
        cxi = props["emi"]["complex"]
        layer["admittivity_inplane"] = {"freq_hz": cxi["freq_hz"], "sigma_S_m": cxi["sigma_eff"],
                                        "eps_r": cxi["eps_eff"], "eps_resolved": cxi["eps_resolved"]}
    _dump(os.path.join(out_dir, "layer_card.json"), layer)

    # ------------------------------------------------------------- figures
    figures = {}
    done_figs = {}
    if live_box["fw"]:
        # the figures of the analyses that finished early are ready; the
        # last ones are waited for here instead of drawn a second time
        if meta:
            for item in figure_plan(meta):
                live_box["fw"].submit(item["name"], item["kind"], os.path.join(out_dir, "view"), item["req"],
                                      os.path.join(out_dir, "figures", item["name"]), item["title"], item["group"])
        prog.stage("Figures", "background renderer", units=1.5)
        done_figs = {k: v[0] for k, v in live_box["fw"].finish(should_stop=should_stop).items()}
        prog.end()
    if meta:
        prog.stage("Figures", "PyVista 3D · matplotlib sections", units=1.5)
        figures = default_figures(out_dir, meta, log, done=done_figs)
        prog.end()
    if ((props.get("via") or {}).get("stress") or {}).get("map_png") and os.path.exists(props["via"]["stress"]["map_png"]):
        figures["via_stress_map.png"] = "Through via: thermal stress near the top"
    try:
        os.remove(os.path.join(out_dir, "result.partial.json"))
    except OSError:
        pass

    if prev is not None:
        for k, v in (prev.get("properties") or {}).items():
            if k not in props:
                props[k] = v
        ids = {c.get("id") for c in checks}
        checks += [c for c in (prev.get("checks") or []) if c.get("id") not in ids]
        wanted = wanted | kept
    headline = headline_numbers(props, composition, realisations)
    versions = backend_versions()
    if pool_box.get("pool") is not None:
        pool_box.pop("pool").close()
    summary = {
        "schema": "mpsim.result/2", "version": __version__, "name": spec["name"],
        "created": time.strftime("%Y-%m-%d %H:%M:%S"), "elapsed_s": time.time() - t_start,
        "backend": backend, "versions": versions, "analyses": sorted(wanted),
        "spec": spec, "plan": plan, "realisations": realisations,
        "composition": composition, "properties": props, "checks": checks,
        "headline": headline, "layer_card": layer, "figures": figures,
        "view": bool(meta), "preview": bool(spec.get("preview")), "dem_direct": direct,
        # every particle as a list another case draws again (Structure - List (CSV)) or another program reads
        "particles_csv": os.path.exists(os.path.join(out_dir, "particles.csv")),
        "source": "image" if spec.get("image") else ("particle_list" if spec.get("particles_in") else "generated"),
        "check_counts": {s: sum(1 for c in checks if c["status"] == s) for s in ("pass", "warn", "fail")},
        # solved as built at a loading short of the one entered (None: the loading was reached)
        "loading_short": loading_short,
    }
    _dump(os.path.join(out_dir, "result.json"), summary)
    try:
        from . import report
        report.write(out_dir, json.loads(json.dumps(_clean(summary))))
    except Exception as e:                                           # noqa: BLE001
        log(f"   (the report could not be written: {e})")
        log(traceback.format_exc())
    log(f"== completed in {time.time() - t_start:.1f} s · checks: {summary['check_counts']['pass']} passed, "
        f"{summary['check_counts']['warn']} warnings, {summary['check_counts']['fail']} failed")
    return _clean({k: summary[k] for k in ("name", "elapsed_s", "headline", "check_counts", "backend", "loading_short")})


def headline_numbers(props, comp, realisations=None):
    out = [{"key": "density", "label": "Density", "value": comp["density"], "unit": "g/cm³"}]
    if comp["porosity"] > 0:
        item = {"key": "porosity", "label": "Porosity", "value": 100 * comp["porosity"], "unit": "%"}
        if "porosity" in props:
            item["sub"] = f"open {100*props['porosity']['open']:.3g} % · closed {100*props['porosity']['closed']:.3g} %"
        out.append(item)
    sn_ = [r_["sintered"] for r_ in realisations or [] if r_.get("sintered")]
    if sn_:
        m_ = lambda q: float(np.mean([q(v) for v in sn_]))                       # noqa: E731
        out.append({"key": "sint_density", "label": "Relative density after sintering", "value": 100 * m_(lambda v: v["density"]), "unit": "%",
                    "sub": f"{100 * m_(lambda v: v['green']):.4g} % once dried"})
        out.append({"key": "sint_neck", "label": "Neck radius / particle radius", "value": m_(lambda v: v["neck_mean"]), "unit": "-",
                    "sub": f"mean of the contacts, {m_(lambda v: v['contacts_per_particle']):.3g} per particle"})
        out.append({"key": "sint_neck_um", "label": "Neck radius (mean)", "value": m_(lambda v: v["neck_um"]), "unit": "µm"})
        out.append({"key": "sint_shrink", "label": "Linear shrinkage along z in sintering", "value": 100 * m_(lambda v: v["shrink"][2]), "unit": "%"})
    if "thermal" in props:
        out.append({"key": "k", "label": "Thermal conductivity", "value": props["thermal"]["iso"], "unit": "W/m·K",
                    "diag": props["thermal"]["diag"], "fv": props["thermal"].get("fv_iso")})
    if "electrical" in props:
        out.append({"key": "sigma", "label": "Electrical conductivity", "value": props["electrical"]["iso"], "unit": "S/m",
                    "diag": props["electrical"]["diag"], "fv": props["electrical"].get("fv_iso")})
    if "dielectric" in props:
        out.append({"key": "eps", "label": "Dielectric constant Dk", "value": props["dielectric"]["iso"], "unit": "-",
                    "diag": props["dielectric"]["diag"], "fv": props["dielectric"].get("fv_iso")})
        out.append({"key": "tand", "label": "Dissipation factor Df", "value": props["dielectric"]["tan_d_iso"], "unit": "-"})
    if "magnetic" in props:
        out.append({"key": "mu", "label": "Relative permeability μr", "value": props["magnetic"]["iso"], "unit": "-"})
    if "cte" in props:
        out.append({"key": "alpha", "label": "CTE (volumetric mean)", "value": props["cte"]["alpha_vol"], "unit": "ppm/K",
                    "diag": list(props["cte"]["alpha"][:3])})
        out.append({"key": "E", "label": "Young's modulus (Hill)", "value": props["cte"]["constants"]["E_hill"], "unit": "GPa",
                    "diag": props["cte"]["constants"]["E"]})
    if "mechtest" in props:
        m = props["mechtest"]
        st = m["state"]
        out.append({"key": "E_test", "label": f"Apparent modulus ({st['mode']} along {st['axis']}, "
                                              f"{'confined' if st['lateral'] == 'confined' else 'free sides'})",
                    "value": m["modulus_mean_GPa"], "unit": "GPa"})
        if m.get("onset"):
            out.append({"key": "F_onset", "label": "Load at the matrix strength (0.1 % of the matrix)",
                        "value": m["onset"]["force_N"], "unit": "N"})
    if "thermomech" in props:
        t_ = props["thermomech"]
        out.append({"key": "warp", "label": f"Warpage over {t_['span_mm']:g} mm (centre to edge)",
                    "value": t_["warpage_um"], "unit": "µm",
                    "sub": f"κ {t_['kappa_1_m']:.3g} 1/m · {'edges up' if t_['warpage_um'] < 0 else 'edges down'}"})
        vm_ = [v["vm_p999"] for v in (t_.get("stress_stats") or {}).values()]
        if vm_:
            out.append({"key": "vm_tm", "label": "Thermal stress, von Mises (99.9 %)", "value": max(vm_), "unit": "MPa"})
    if "joule" in props and props["joule"].get("steps"):
        j_ = props["joule"]
        ok_ = [x for x in j_["steps"] if x["status"] == "converged"] or j_["steps"]
        last = ok_[-1]
        out.append({"key": "T_joule", "label": f"Peak temperature at {last['J_A_m2']:.3g} A/m²", "value": last["T_max"],
                    "unit": "°C", "sub": f"{last['V']:.3g} V · {last['P_W_m2']:.3g} W/m²"
                                         + (" · the sweep stopped beyond" if j_.get("stopped") else "")})
        if last.get("sigma_eff"):
            out.append({"key": "rho_joule", "label": "Resistivity through the film at that step",
                        "value": 100.0 / last["sigma_eff"], "unit": "Ω·cm"})
    if "emi" in props:
        e = props["emi"]
        f = np.asarray(e["spectrum"]["freq_hz"])
        fm = 1e9 if f[0] <= 1e9 <= f[-1] else float(np.sqrt(f[0] * f[-1]))
        se = float(np.interp(math.log10(fm), np.log10(f), e["spectrum"]["se_db"]))
        out.append({"key": "se", "label": f"Shielding effectiveness at {fm/1e9:.3g} GHz", "value": se, "unit": "dB"})
    if "moisture" in props:
        m = props["moisture"]
        out.append({"key": "D_w", "label": "Moisture diffusivity (z)", "value": m["D_z"], "unit": "m²/s"})
        out.append({"key": "c_w", "label": "Saturated moisture uptake", "value": m["wt_pct"], "unit": "wt%"})
        if m.get("swelling") and m["swelling"].get("cme_eff"):
            out.append({"key": "cme", "label": "Moisture expansion CME", "value": float(np.mean(m["swelling"]["cme_eff"])),
                        "unit": "1/mass fr."})
    if "cure" in props:
        c_ = props["cure"]
        out.append({"key": "cure_X", "label": "Conversion at the end of the cure", "value": 100 * c_["X_end"], "unit": "%",
                    "sub": f"hottest {c_['T_max_C']:.4g} °C, {c_['overshoot_K']:+.3g} K above the oven"})
        if c_.get("Tg_end_C") is not None:
            out.append({"key": "cure_Tg", "label": "Glass transition after the cure", "value": c_["Tg_end_C"], "unit": "°C"})
        cc_ = c_.get("composite")
        # a resin without shrinkage constants held at one temperature does not strain: no row of round-off
        if c_.get("has_shrinkage") or abs(c_["strain_end"]) > 1e-9:
            out.append({"key": "cure_strain", "label": f"Strain at the end of the cure ({'compound' if cc_ else 'resin'})",
                        "value": 100 * (cc_["strain_end"] if cc_ else c_["strain_end"]), "unit": "%",
                        "sub": (f"resin alone {100 * c_['strain_end']:+.3g} %" if cc_ else
                                f"chemical {100 * c_['strain_chem_end']:+.3g}, thermal {100 * c_['strain_therm_end']:+.3g}")})
    if "via" in props:
        v_ = props["via"]
        out.append({"key": "via_R", "label": "Through via: DC resistance per via", "value": v_["R_dc_mohm"], "unit": "mΩ",
                    "sub": f"{100 * v_['fill_share_dc']:.1f} % through the fill · wall {v_['plating_um']:g} µm"})
        out.append({"key": "via_share", "label": "Through via: the fill's share of the DC current",
                    "value": 100.0 * v_["fill_share_dc"], "unit": "%",
                    "sub": f"fill {v_['sigma_fill_S_m'] / 1e6:.3g} MS/m · drops out above {v_['f_wall_Hz'] / 1e6:.3g} MHz"})
        out.append({"key": "via_Rf", "label": f"Through via: resistance at {v_['f_ref'] / 1e9:.3g} GHz",
                    "value": v_["at_ref"]["R_via_mohm"], "unit": "mΩ",
                    "sub": f"{100 * v_['at_ref']['fill_share']:.2g} % through the fill"})
        out.append({"key": "via_Z0", "label": "Through via: characteristic impedance", "value": v_["Z0_lossless_ohm"],
                    "unit": "Ω", "sub": f"{v_['n_returns']} return via(s) at {v_['pitch_um']:g} µm, εr {v_['eps_r']:g}"})
        out.append({"key": "via_S21", "label": f"Through via: S21 at {v_['f_ref'] / 1e9:.3g} GHz",
                    "value": v_["at_ref"]["S21_dB"], "unit": "dB",
                    "sub": f"S11 {v_['at_ref']['S11_dB']:.1f} dB · ports {v_['z_ref']:g} Ω"})
        if v_.get("stress"):
            st_ = v_["stress"]
            m_ = st_["main"]
            out.append({"key": "via_sg", "label": "Through via: largest tension in the substrate", "value": m_["glass_max"],
                        "unit": "MPa", "sub": f"ΔT {st_['dT']:g} K · the larger of mid-height and the top surface 5 µm from the hole"})
            out.append({"key": "via_sg_mid", "label": "Through via: substrate stress at mid-height", "value": m_["mid"]["rr"],
                        "unit": "MPa", "sub": "radial, at the interface"})
            out.append({"key": "via_sg_top", "label": "Through via: substrate stress at the top surface",
                        "value": m_["top_p1"][2], "unit": "MPa", "sub": "largest principal, 5 µm from the hole's edge"})
            out.append({"key": "via_wall_vm", "label": "Through via: wall von Mises stress", "value": m_["wall_mises_mid"],
                        "unit": "MPa", "sub": "mid-height, mid-thickness of the wall"})
            out.append({"key": "via_dz", "label": "Through via: top surface displacement", "value": m_["top_dz_nm"],
                        "unit": "nm", "sub": "the via's top against the substrate far away (negative: sinks)"})
    if "viscosity" in props:
        out.append({"key": "mu_r", "label": "Relative viscosity μ/μresin", "value": props["viscosity"]["mu_r"], "unit": "-"})
        out.append({"key": "mu_c", "label": f"Compound viscosity at {props['viscosity']['gd_ref']:g} 1/s",
                    "value": props["viscosity"]["mu_compound_ref"], "unit": "Pa·s"})
    if "permeability" in props:
        kd = [float(x) for x in props["permeability"]["diag"] if x is not None and np.isfinite(x)]
        out.append({"key": "K", "label": "Permeability", "value": float(np.mean(kd)) if kd else None, "unit": "m²",
                    "diag": list(props["permeability"]["diag"])})
    if "tortuosity" in props and props["tortuosity"].get("mean_tortuosity"):
        out.append({"key": "tau", "label": "Tortuosity factor", "value": props["tortuosity"]["mean_tortuosity"], "unit": "-"})
    if "acoustics" in props and props["acoustics"].get("nrc") is not None:
        out.append({"key": "nrc", "label": f"Noise reduction coefficient ({props['acoustics']['thickness_mm']:g} mm)",
                    "value": props["acoustics"]["nrc"], "unit": "-"})
    if "radiation" in props and props["radiation"].get("beta_mean_1pm"):
        rr = props["radiation"]
        out.append({"key": "beta", "label": "Extinction coefficient", "value": rr["beta_mean_1pm"], "unit": "1/m",
                    "sub": f"k_rad {rr['k_rad_W_mK']:.3g} W/m·K at {rr['temperature_K']:g} K"})
    if "porosimetry" in props and props["porosimetry"].get("d50_um"):
        out.append({"key": "mip", "label": "Median pore-entry diameter", "value": props["porosimetry"]["d50_um"], "unit": "µm"})
        tp = [v["diameter_um"] for v in (props["porosimetry"].get("through_pore") or {}).values() if v]
        if tp:
            out.append({"key": "bp", "label": "Largest through-pore diameter", "value": max(tp), "unit": "µm"})
    if "filtration" in props and props["filtration"].get("mpps_efficiency") is not None:
        fl = props["filtration"]
        # the efficiency at the most penetrating size is how a filter is
        # specified, so it is the headline a DOE or an optimisation targets
        out.append({"key": "eff_mpps", "label": "Efficiency at the most penetrating size",
                    "value": 100.0 * fl["mpps_efficiency"], "unit": "%",
                    "sub": f"{fl['mpps_um']:.3g} µm"
                           + (f" · Δp {fl['pressure_drop_Pa']:.3g} Pa" if fl.get("pressure_drop_Pa") else "")})
    if "percolation" in props:
        pores = props["percolation"].get("pores") or {}
        taus = [v.get("geodesic_tortuosity") for v in (pores.get("by_direction") or {}).values() if v.get("geodesic_tortuosity")]
        if taus:
            out.append({"key": "taugeo", "label": "Geodesic tortuosity (pores)", "value": float(np.mean(taus)), "unit": "-"})
    if "pore_network" in props and props["pore_network"].get("n_pores"):
        out.append({"key": "Z", "label": "Mean coordination number", "value": props["pore_network"]["coordination_mean"],
                    "unit": "-", "sub": f"{props['pore_network']['n_pores']} pores · {props['pore_network']['n_throats']} throats"})
    if "grains" in props and props["grains"].get("phases"):
        n = sum(p.get("n_particles", 0) for p in props["grains"]["phases"].values())
        if props["grains"].get("image"):
            # an image: its particles, touching ones separated (5.10.2; the connected regions before)
            out.append({"key": "np", "label": "Particles in the image", "value": n, "unit": ""})
        else:
            out.append({"key": "np", "label": "Particles in the RVE", "value": n, "unit": ""})
    # Per-direction values, whenever more than one direction was solved. They
    # are what a DOE or an optimisation has to aim at for an anisotropic
    # structure: a substrate is specified by its through-thickness Dk, not by an
    # average over directions the signal never sees. Flagged `dir` so the
    # result tiles, which already show the average, do not repeat them.
    for key, prop, label, unit in (("k", "thermal", "Thermal conductivity", "W/m·K"),
                                   ("eps", "dielectric", "Dk", "-")):
        if prop not in props:
            continue
        # a direction that was not solved is NaN here (None only after the JSON
        # clean-up), so both are filtered
        solved = [(d, v) for d, v in zip("xyz", props[prop].get("diag") or [])
                  if v is not None and math.isfinite(v)]
        if len(solved) < 2:
            continue
        for d, v in solved:
            out.append({"key": f"{key}_{d}", "label": f"{label} ({d})", "value": v, "unit": unit, "dir": True})
        if prop == "dielectric":
            td = props[prop].get("tan_d") or {}
            for d, _ in solved:
                if td.get(d) is not None:
                    out.append({"key": f"tand_{d}", "label": f"Df ({d})", "value": td[d], "unit": "-", "dir": True})
    return out


def backend_versions():
    """The versions behind a result, from the installed packages' metadata:
    importing PoreSpy, OpenPNM, PyVista and PuMA only to read them took about
    4.5 s of every run (5.5)."""
    from importlib.metadata import version as _v
    out = {"mpsim": __version__}
    for key, dist in (("puma", "pumapy"), ("numpy", "numpy"), ("scipy", "scipy"), ("pyvista", "pyvista"),
                      ("vtk", "vtk"), ("porespy", "porespy"), ("openpnm", "openpnm"), ("skrf", "scikit-rf"),
                      ("numba", "numba")):
        try:
            out[key] = _v(dist)
        except Exception:                                            # noqa: BLE001
            out[key] = None
    return out


def figure_plan(meta):
    """The report figures a view calls for, in the order they are drawn:
    [{name, kind ("scene" | "slice"), req, title, group}]. The live figure
    worker takes the ones of each analysis as soon as it finishes; the end of
    the run draws whatever is still missing."""
    mid = {a: meta["shape"][i] // 2 for i, a in enumerate("xyz")}
    plan = [{"name": "structure_3d.png", "kind": "scene", "group": "Structure", "title": "Structure (3D)",
             "req": {"mode": "structure", "width": 1400, "height": 1100, "title": "Structure (3D)"}},
            {"name": "structure_slice_z.png", "kind": "slice", "group": "Structure", "title": "Structure section (z)",
             "req": {"axis": "z", "index": mid["z"], "title": "Structure section (z)"}}]
    if meta.get("network"):
        plan.append({"name": "pore_network_3d.png", "kind": "scene", "group": "Pore network",
                     "title": "Extracted pore network",
                     "req": {"mode": "network", "show_particles": False, "width": 1400, "height": 1100,
                             "title": "Extracted pore network"}})
    seen = set()
    for f in meta["fields"]:
        grp = f["group"]
        if grp in seen:
            continue
        seen.add(grp)
        k = f["key"]
        plan.append({"name": f"{k}_3d.png", "kind": "scene", "group": grp, "title": f["label"],
                     "req": {"mode": "field", "field": k, "slices": {}, "box_faces": True, "show_particles": False,
                             "log": f["log"], "width": 1400, "height": 1100, "title": f["label"]}})
        plan.append({"name": f"{k}_slice_z.png", "kind": "slice", "group": grp, "title": f["label"] + " — section",
                     "req": {"axis": "z", "index": mid["z"], "field": k, "log": f["log"],
                             "title": f["label"] + " — section"}})
    # a finite-element field on its own mesh (the voxel solver's beside it when it was solved too)
    for t in meta.get("tet_figs") or []:
        title = t["label"] + (" — voxels and the fitted mesh" if t.get("compare") else " — on the fitted mesh")
        plan.append({"name": f"{t['key']}_3d.png", "kind": "tet", "group": t["group"], "title": title,
                     "req": dict(t, width=1300, height=1100, title=title)})
    # one path figure per group: a field line or a passing particle says more
    # about the transport than another contour of the same quantity
    seen_paths = set()
    for pth in meta.get("paths", []):
        if pth["group"] in seen_paths:
            continue
        seen_paths.add(pth["group"])
        plan.append({"name": f"{pth['key']}_paths.png", "kind": "scene", "group": pth["group"], "title": pth["label"],
                     "req": {"mode": "structure", "show_particles": True, "particle_opacity": 0.16,
                             "paths": pth["key"], "width": 1400, "height": 1100, "title": pth["label"]}})
    return plan


def default_figures(out_dir, meta, log, done=None):
    """Draws the figures of figure_plan; `done` names the ones the live
    worker has already written."""
    view = os.path.join(out_dir, "view")
    figdir = os.path.join(out_dir, "figures")
    figs = {}
    done = done or {}
    for item in figure_plan(meta):
        name = item["name"]
        path = os.path.join(figdir, name)
        if done.get(name) and os.path.exists(path):
            figs[name] = item["title"]
            continue
        try:
            if item["kind"] == "tet":
                from . import tetview as TV
                TV.render(view, item["req"], path)
            else:
                (V.slice_figure if item["kind"] == "slice" else V.render_scene)(view, item["req"], path)
            figs[name] = item["title"]
        except Exception as e:                                       # noqa: BLE001
            log(f"   (figure {name} failed: {e})")
    return figs
