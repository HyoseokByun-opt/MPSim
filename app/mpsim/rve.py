"""RVE planning: voxel size, domain size and the checks that justify them.

An RVE result is only as good as three ratios, and this module makes each one
explicit instead of leaving it to habit:

    resolution   voxels across the smallest feature (particle diameter,
                 platelet thickness, shell thickness, pore size)
    size         RVE edge / largest particle (volume-equivalent diameter)
    length       RVE edge / longest particle end-to-end (fibres, platelets):
                 a fibre longer than half the box interacts with its own
                 periodic image
    count        particles per phase, so one unlucky placement cannot move
                 the answer

`plan()` recommends a grid that satisfies all of them, adopts the user's own
values when given, enlarges the box when those values are too small (and says
why), and degrades gracefully - resolution first, then box size - when the
server's voxel budget is hit. Nothing is solved here; it runs in milliseconds
on every keystroke of the form.
"""
from __future__ import annotations

import math

from . import geometry as G

# Where "size" (RVE edge / largest particle) comes from. Kanit et al. (2003,
# Int. J. Solids Struct. 40, 3647) define an RVE by the error it allows: for n
# realisations of volume V the 95 % error of the mean is 2 D(V) / (Z sqrt(n)),
# with D(V) the scatter between realisations, which falls as D^2 ~ V^-alpha;
# a box too small is also biased, not only noisy. Measured with the defaults of
# 5.19.0 (monodisperse spheres that may touch, resin films, built-in FV and FANS,
# 10 voxels a diameter, 10 realisations per size, 6 for E; guide 6.4):
#
#   vol%  property  contrast   L/d = 2     3       4       5       7       10    (95 % scatter
#   30    k         150        4.6 %   2.6 %   1.6 %   1.5 %   0.84 %  0.38 %    of a single
#   50    k         150        5.7 %   3.7 %   2.5 %   0.93 %  0.98 %  0.46 %    realisation)
#   30    E         127       12.5 %   5.2 %   2.7 %   1.9 %   1.4 %   0.54 %
#
# The mean is within 1 % of that of L/d = 10 from 4 d on (3 d: -1.7 % k at 50 vol%; 2 d: +1.7 % k,
# +5 % E). alpha = 0.99 / 1.07 / 1.23. Anisotropy that only the finite box produces (spread of the
# three diagonal values): 1.1-1.6 % at 7 d, 0.9-1.0 % at 10 d (k). So Standard (7 d, one realisation) is
# within 1.5 %, Accurate (10 d) within 0.6 %. Particles joined where they meet on the grid, as before the
# resin films, scatter more: 4.3 % at 7 d and 1.9 % at 10 d for k at 50 vol%. Every level builds one
# structure unless more are asked for (Realisations).
#
# res_film (5.17.2): the voxels across a particle where touching particles conduct through the resin films drawn on
# the voxels (films_on_voxels). The films follow each face's own gap, but the thin resin beside a contact is drawn
# by whole voxels, and the finite volume approaches the converged value from below. Measured (touching, t0 5 nm,
# alumina in epoxy; k against the value the finite volume rises to and the FEM falls to, about 2.15 and 1.70 W/mK):
#
#   voxels a diameter     10      15      20      30      45
#   spheres 60 vol%      -7 %    -5 %    -3 %    -2 %    -1.5 %
#   polyhedra 55 vol%   -18 %   -12 %    -9 %    -6 %    -4 %
#
# (guide 5.5). The same particles 3 % of their size apart, where PuMA's plain voxels converge at 100 voxels a
# diameter: polyhedra -12 / -4 / -2 % at 10 / 20 / 30, spheres within 2 %.
# The voxel elasticity (FANS) carries the same resin films since 5.17.3 (solvers/elfilm.py): the elements of a
# particle beside another particle become a laminate of the particle and half the pair's film, as the FEM's
# interface springs are. It approaches the FEM from above - a staircase of laminate elements does not shear freely
# along a slanted film (guide 12.2) - and the same grid serves it. AlN spheres 40 vol% in epoxy (the tim_aln
# preset) against the FEM's films (E 8.7 GPa, alpha 30.8 ppm/K), the faces joined up to 5.17.2 in brackets:
#
#   voxels a diameter     10             20             30
#   E                    +25 % (+77)    +11 % (+24)    +5.5 % (+12)
#   alpha                 -6 % (-28)     -4 % (-11)     -3 % (-6)
#
# and in dense packings, where every particle has several contacts: alumina spheres 60 vol% E +17 / +14 / +11 %
# (were +230 / +140 / +105), irregular polyhedra 55 vol% +5 / +23 / +20 % (were +370 / +215 / +150) at 10 / 20 / 30.
# PuMA's FE elasticity (elastic_method "puma") still joins touching particles through the faces they share.
QUALITY = {
    "fast":     {"label": "Fast",     "res": 6,  "res_min": 4, "res_film": 10, "size": 4.0, "length": 1.5, "count": 20,  "seeds": 1, "vf_tol": 0.03},
    "standard": {"label": "Standard", "res": 10, "res_min": 6, "res_film": 20, "size": 7.0, "length": 2.0, "count": 50,  "seeds": 1, "vf_tol": 0.02},
    "accurate": {"label": "Accurate", "res": 14, "res_min": 8, "res_film": 30, "size": 10.0, "length": 2.5, "count": 100, "seeds": 1, "vf_tol": 0.01},
}

# the properties that solve their touching particles with the films on the voxels (pipeline.voxel_films_wanted)
FILM_PROPS = ("thermal", "electrical", "dielectric", "magnetic", "thermomech", "joule")


def films_on_voxels(rve, props):
    """Whether touching particles meet on the voxels in this run, where the grid decides their contact: particles
    left touching (contacts "keep", the default) and separated by films on the FEM (tet_overlap "separate", the
    default), with a conduction-type property solved on the voxels through resin films (pipeline.voxel_films) or the
    elasticity solved on the voxels - FANS through resin films too (5.17.3, pipeline.voxel_elastic_films), PuMA FE
    joining them through the faces they share (5.17.2: the planner's res_film; before, a run of the CTE alone kept
    the coarser grid of res and read E +77 % above the FEM for AlN 40 vol% where the same run with the thermal
    conductivity read +24 %)."""
    return bool(touch_props(rve, props))


def touch_props(rve, props):
    """The kinds of solve of films_on_voxels: a set of "films" (conduction through resin films), "elastic" (FANS
    through resin films, 5.17.3) and "joined" (PuMA FE, touching particles joined through their shared faces)."""
    props = set(props or [])
    out = set()
    if rve.get("contacts", "keep") != "keep" or rve.get("tet_overlap", "separate") != "separate":
        return out
    if "thermal" in props and rve.get("thermal_method", "fv") != "tet":
        out.add("films")
    if props & {"electrical", "dielectric", "magnetic"} and rve.get("cond_method", "fv") != "tet":
        out.add("films")
    if props & {"thermomech", "joule"}:
        out.add("films")
    if props & {"cte", "elastic"} and rve.get("elastic_method", "fans") != "tet":
        out.add("joined" if rve.get("elastic_method", "fans") == "puma" else "elastic")
    return out

# Safety ceilings on the grid, not physics: they exist so that a mistyped voxel
# size cannot start a run that exhausts the machine. They are deliberately
# generous - a workstation handles them - and any of them can be switched off
# completely with 0 (run_web.py --max-voxels / --max-voxels-elastic /
# --max-voxels-flow), after which only the memory estimate warns. Elasticity
# keeps the lowest ceiling because it solves seven load cases, flow the next
# because Stokes carries four fields per node.
# No ceiling by default (5.6.1; 500^3 before): the PCs this runs on take
# grids beyond 500 voxels per edge, and the planner warns with the memory
# estimate (a share of the RAM) instead of holding a grid back. A number set
# in Home -> Machine (or --max-voxels) caps every solver again.
DEFAULT_LIMITS = {"N_max": 0, "N_max_elastic": 0, "N_max_flow": 0}

_NICE = [1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0]


def nice_floor(x):
    if x <= 0:
        return x
    e = math.floor(math.log10(x))
    base = x / 10 ** e
    best = _NICE[0]
    for v in _NICE:
        if v <= base * (1 + 1e-9):
            best = v
    return best * 10 ** e


def nice_ceil(x):
    if x <= 0:
        return x
    e = math.floor(math.log10(x))
    base = x / 10 ** e
    for v in _NICE + [10.0]:
        if v >= base * (1 - 1e-9):
            return v * 10 ** e
    return 10.0 ** (e + 1)


def even_up(n):
    n = int(math.ceil(n - 1e-9))
    return n + (n % 2)


def grid_step(N):
    """The multiple a grid of N voxels is rounded to so that it halves into AMReX levels: 16 from 512 voxels,
    8 from 256, none below (a small grid gains little from coarser levels)."""
    return 16 if N >= 512 else 8 if N >= 256 else 1


def _status(value, target, warn_frac=0.7):
    if value >= target * (1 - 1e-9):
        return "pass"
    if value >= warn_frac * target:
        return "warn"
    return "fail"


def feature_stats(phases):
    """Per-phase numbers the planner needs, in um."""
    out = []
    for i, ph in enumerate(phases):
        vf = float(ph["vf"])
        name = ph.get("name") or f"Phase {i+1}"
        if ph["shape"] in G.NON_PARTICLE:
            # a network (its ligament width) or an image's phase (its voxel): no particles
            pore = float(ph["size_um"]["d"])
            out.append({"index": i, "name": name, "network": True, "vf": vf,
                        "min_dim": pore, "min_dim_min": pore, "eqd_max": 2.0 * pore,
                        "extent_max": 2.0 * pore, "elongated": False, "mean_volume": None,
                        "shell": None})
            continue
        st = G.phase_size_stats(ph["shape"], ph["size_um"], ph.get("dist"), ph.get("dists"), ph.get("size_basis"))
        ar = G.aspect_ratio(ph["shape"], ph["size_um"])
        shell = ph.get("shell") or None
        t_shell = float(shell["thickness_um"]) if shell else None
        if t_shell and shell.get("scale_with_size"):
            # walls grow with the particle, so the thin ones sit on the small
            # particles: plan the grid for the wall of the 10th percentile
            d_nom = float(ph["size_um"].get("d") or 0.0)
            if d_nom > 0:
                t_shell *= min(1.0, st["min_dim_p10"] / d_nom)
        out.append({"index": i, "name": name, "network": False, "vf": vf,
                    "min_dim": st["min_dim_p10"], "min_dim_min": st["min_dim_min"],
                    "eqd_max": st["eqd_max"] + (2 * t_shell if t_shell else 0.0),
                    "extent_max": st["extent_max"] + (2 * t_shell if t_shell else 0.0),
                    "elongated": ar >= 2.0 or ar <= 0.5,
                    "mean_volume": st["mean_volume"], "shell": t_shell})
    return out


def shell_voxels(props):
    """Voxels to put across a coating or hollow-particle wall.

    Measured, not assumed: one hollow silica sphere (wall t/R = 0.2) in a
    periodic cell, refined from 2 to 10 voxels across the wall. Permittivity was
    within 0.01 % of the finest grid already at 2 voxels - the particle radius
    is tuned so the voxel volume fractions are exact, and a conduction-type
    property is set by those. Young's modulus was 0.97 % high at 2 voxels and
    0.29 % at 4: a wall carries load in bending, which goes as thickness cubed,
    so its shape matters and not only its volume.
    """
    return 4.0 if set(props or []) & {"cte", "elastic"} else 2.0


def plan(phases, rve=None, props=None, limits=None):
    """Grid recommendation plus a-priori checks.

    phases : normalised phase list (shape, size_um, dist, vf, shell)
    rve    : {auto: bool, quality, L_um, voxel_um, auto_enlarge: bool}
    props  : set of requested analysis keys (budgets differ per solver)
    """
    rve = dict(rve or {})
    props = set(props or [])
    lim = dict(DEFAULT_LIMITS)
    lim.update(limits or {})
    q = QUALITY.get(rve.get("quality", "standard"), QUALITY["standard"])
    if rve.get("image"):
        return image_plan(rve, props, q)
    active = [p for p in phases if float(p["vf"]) > 0]
    feats = feature_stats(active)
    notes = []
    touch = touch_props(rve, props)
    films = bool(touch)

    def res_of(f):
        """The voxels a particle of this phase needs across: res_film where its contacts are resin films on the
        voxels (particles that may touch: not a network, not a phase whose overlap is permitted)."""
        if films and not f["network"] and not active[f["index"]].get("overlap"):
            return q["res_film"]
        return q["res"]

    # ---- recommended voxel size ------------------------------------------
    shell_vox = shell_voxels(props)
    if feats:
        h_res = min(f["min_dim"] / res_of(f) for f in feats)
        for f in feats:
            if f["shell"]:
                h_res = min(h_res, f["shell"] / shell_vox)
        h_rec = nice_floor(h_res)
    else:
        h_res = h_rec = 1.0

    # ---- recommended domain size ----------------------------------------
    # A film fixes z at its real thickness T; the lateral edge L then has to
    # hold the material of the cube the level asks for, L² T >= (size d)³, so
    # that the film averages over as many particles as that cube (the
    # statistical error of Kanit et al. 2003 depends on the volume, D²(V) ~
    # V^-alpha, not on its shape), and never less than size × d laterally.
    film = bool(rve.get("film"))
    T_film = float(rve.get("T_um") or 0.0) if film else None
    L_req, why = 0.0, ""
    for f in feats:
        Ls = q["size"] * f["eqd_max"]
        cand = [(Ls, f"{q['size']:g} × the largest particle of '{f['name']}' ({f['eqd_max']:.3g} µm)")]
        if film and T_film and T_film < Ls:
            cand.append((math.sqrt(Ls ** 3 / T_film),
                         f"the material volume of a {Ls:.3g} µm cube ({q['size']:g} × the largest particle of "
                         f"'{f['name']}') in a {T_film:.4g} µm film"))
        if f["elongated"]:
            cand.append((q["length"] * f["extent_max"],
                         f"{q['length']:g} × the longest particle of '{f['name']}' ({f['extent_max']:.3g} µm)"))
        if not f["network"] and f["mean_volume"]:
            if film and T_film:
                Lc = math.sqrt(q["count"] * f["mean_volume"] / (f["vf"] * T_film))
            else:
                Lc = (q["count"] * f["mean_volume"] / f["vf"]) ** (1.0 / 3.0)
            cand.append((Lc, f"at least {q['count']} particles of '{f['name']}'"))
        for v, w in cand:
            if v > L_req:
                L_req, why = v, w
    if L_req <= 0:
        L_req, why = 10.0 * h_rec, "matrix only"

    # 0 or negative switches a ceiling off; math.inf then simply never binds, so
    # the degradation below is skipped and the grid the accuracy level asks for
    # is the grid that is used
    def _ceiling(key):
        v = int(lim.get(key) or 0)
        return math.inf if v <= 0 else v

    budget = _ceiling("N_max")
    if props & {"cte", "elastic"}:
        budget = min(budget, _ceiling("N_max_elastic"))
    if props & {"permeability", "acoustics"}:
        budget = min(budget, _ceiling("N_max_flow"))

    auto = rve.get("auto", True)
    h = h_rec
    L = L_req
    if not auto:
        if rve.get("voxel_um"):
            h = float(rve["voxel_um"])
        if rve.get("N"):
            # the grid size is given directly: the voxel size follows from it
            h = float(rve.get("L_um") or L_req) / max(even_up(float(rve["N"])), 8)
        if rve.get("L_um"):
            L_user = float(rve["L_um"])
            if L_user < L_req * (1 - 1e-9) and rve.get("auto_enlarge", False):
                notes.append(f"The RVE edge length was enlarged from {L_user:.4g} µm to {L_req:.4g} µm ({why}).")
                L = L_req
            else:
                L = L_user
    N = even_up(L / h)

    # ---- voxel budget ---------------------------------------------------
    capped = False
    if N > budget:
        h_min_res = (min(f["min_dim"] for f in feats) / q["res_min"]) if feats else h
        h_try = nice_ceil(L / budget)
        if h_try <= h_min_res * (1 + 1e-9):
            notes.append(f"The grid of {N}³ voxels exceeds the server limit of {budget}³; the voxel size was increased "
                         f"from {h:.4g} µm to {h_try:.4g} µm while keeping the minimum resolution.")
            h = h_try
            N = even_up(L / h)
        if N > budget:
            h_new = max(h, nice_floor(h_min_res)) if feats else h
            N = budget - (budget % 2)
            L_new = N * h_new
            notes.append(f"Because of the server limit of {budget}³ voxels, the RVE was reduced from {L:.4g} µm to "
                         f"{L_new:.4g} µm. The size criterion is not met, so the results are indicative only. "
                         f"Larger particles or the 'Fast' accuracy level resolve this.")
            h = h_new
            capped = True
    N = max(N, 8)
    # ---- a large grid halves into the adaptive solver's levels (5.15.0) ----
    # AMReX coarsens a grid by halving it; a size with few factors of 2 (e.g. 2 x 131) leaves it one level. From
    # 256 voxels the grid is rounded up to a multiple of 8, from 512 to a multiple of 16: at most 2.7 % and 2.9 %
    # more edge length, the RVE only grows, the voxel size is kept. (Under the voxel ceiling it is rounded down.)
    step = grid_step(N)
    if N % step:
        N_new = N + (-N) % step
        if N_new > budget:
            N_new = N - N % step
        notes.append(f"The grid was rounded from {N} to {N_new} voxels along an edge ({N * h:.4g} → {N_new * h:.4g} µm) "
                     f"so that the adaptive solver can halve it {int(math.log2(step))} times into coarser levels.")
        N = N_new
    L = N * h
    Nz = max(2, int(round(T_film / h))) if film else N
    T = Nz * h
    if film:
        names = {"cte": "elasticity and thermal expansion", "permeability": "permeability",
                 "tortuosity": "diffusion", "acoustics": "acoustics"}
        stack = [v for k, v in names.items() if k in props]
        if stack:
            notes.append("Film: conduction and permittivity are solved with the film's own faces (insulated along "
                         "the film, between two plates through it). " + ", ".join(stack).capitalize()
                         + " treat the film as a stack of identical films bonded face to face (periodic in z).")

    # ---- checks ---------------------------------------------------------
    checks = []
    if film:
        # the default skin of one voxel, none where the largest spheres need the room (pipeline.film_skin)
        skin_def = h
        if rve.get("skin_um") is None:
            sph_max = max((f["eqd_max"] for f in feats if not f["network"]
                           and active[feats.index(f)].get("shape") == "sphere"), default=0.0)
            if sph_max > T - 2.0 * h + 1e-9 * h:
                skin_def = 0.0
        for f in feats:
            if f["network"]:
                continue
            # The thickness is the film's, not a choice of RVE size: two or
            # three particles across it are allowed (the size criterion is
            # applied laterally only). It fails only when no particle fits.
            skin = skin_def if rve.get("skin_um") is None else float(rve["skin_um"])
            T_in = max(T - 2.0 * skin, 1e-12)                  # room left inside the matrix skins
            tr = T_in / f["eqd_max"]
            d_mean = (6.0 * f["mean_volume"] / math.pi) ** (1.0 / 3.0) if f.get("mean_volume") else f["eqd_max"]
            tm = T_in / max(d_mean, 1e-12)
            checks.append({"id": f"film_{f['index']}", "group": "Film",
                           "label": f"{f['name']}: film thickness / largest particle", "value": tr,
                           "target": 1.0, "unit": "×",
                           "status": "fail" if tm < 1.0 else "pass",
                           "note": (f"{T_in:.4g} µm inside the matrix skins ({skin:.3g} µm at each face) / "
                                    f"{f['eqd_max']:.3g} µm: about {tm:.1f} particle diameters across the "
                                    f"film. The thickness is fixed by the film; the RVE size criterion applies in x and y. "
                                    + ("Particles of the size distribution larger than the film are drawn as thick as "
                                       "the film allows. " if tr < 1.0 <= tm else "")
                                    + ("Fewer than two layers: the result is the film's own, strongly anisotropic "
                                       "property, not a bulk value." if tm < 2.0 else ""))})
        checks.append({"id": "film_vox", "group": "Film", "label": "Voxels across the film thickness",
                       "value": Nz, "target": 4, "unit": "voxel", "status": "pass" if Nz >= 4 else "warn",
                       "note": f"{T:.4g} µm at {h:.3g} µm per voxel"})
    for f in feats:
        nm = f["name"]
        res_v = f["min_dim"] / h
        r_t = res_of(f)
        checks.append({"id": f"res_{f['index']}", "group": "Resolution",
                       "label": f"{nm}: voxels across the smallest dimension",
                       "value": res_v, "target": r_t, "unit": "voxel",
                       "status": ("pass" if res_v >= r_t - 1e-9 else
                                  "warn" if res_v >= q["res_min"] - 1e-9 else "fail"),
                       "note": f"smallest dimension (P10) {f['min_dim']:.3g} µm / voxel {h:.3g} µm"
                               + (f" · touching particles conduct through resin films, which the voxels approach from "
                                  f"below: about -3 % (spheres) and -9 % (polyhedra) at 20 voxels a diameter, -2 % and "
                                  f"-6 % at 30 (guide 5.5)" if r_t != q["res"] and "films" in touch else "")
                               + (f" · the voxel elasticity carries the resin films between touching particles and "
                                  f"approaches the FEM from above: E about +11 % and α -4 % at 20 voxels a diameter "
                                  f"for AlN 40 vol% in epoxy, +14 to +23 % in dense packings (alumina 55-60 vol%); "
                                  f"for a soft matrix (silicone, gel) take the FEM (guide 12.2)"
                                  if r_t != q["res"] and "elastic" in touch else "")
                               + (f" · PuMA's FE elasticity joins touching particles through the faces they share and "
                                  f"reads stiff: E about +24 % and α -11 % at 20 voxels a diameter for AlN 40 vol% in "
                                  f"epoxy, two to three times the FEM's E in dense packings; FANS carries the films "
                                  f"(guide 12.2)" if r_t != q["res"] and "joined" in touch else "")})
        if f["shell"]:
            sv = f["shell"] / h
            checks.append({"id": f"shell_{f['index']}", "group": "Resolution",
                           "label": f"{nm}: voxels across the shell thickness", "value": sv,
                           "target": shell_vox, "unit": "voxel",
                           "status": _status(sv, shell_vox, 0.5),
                           "note": ("elasticity needs more: a wall carries load in bending"
                                    if shell_vox > 2.0 else "")})
        sr = L / f["eqd_max"]
        checks.append({"id": f"size_{f['index']}", "group": "RVE size",
                       "label": f"{nm}: {'lateral edge' if film else 'RVE edge'} / largest particle", "value": sr,
                       "target": q["size"], "unit": "×", "status": _status(sr, q["size"]),
                       "note": f"{L:.4g} µm / {f['eqd_max']:.3g} µm"})
        if f["elongated"]:
            lr = L / f["extent_max"]
            checks.append({"id": f"len_{f['index']}", "group": "RVE size",
                           "label": f"{nm}: RVE edge / longest particle", "value": lr,
                           "target": q["length"], "unit": "×", "status": _status(lr, q["length"]),
                           "note": "A particle must not touch its own periodic image"})
        if not f["network"] and f["mean_volume"]:
            n_est = f["vf"] * L * L * T / f["mean_volume"]
            checks.append({"id": f"count_{f['index']}", "group": "Statistics",
                           "label": f"{nm}: expected number of particles", "value": n_est,
                           "target": q["count"], "unit": "", "status": _status(n_est, q["count"], 0.4),
                           "note": ""})
    if rve.get("periodic_array"):
        for c in checks:
            if str(c.get("id", "")).startswith(("size_", "len_", "count_")):
                c["status"] = "info"
                c["note"] = (c.get("note") or "") + (" · " if c.get("note") else "") + 'One cell of a periodic array (Domain - Periodic array): the array is the problem the benchmark solves, so the criteria of a random RVE do not apply.'
    checks.append({"id": "budget", "group": "Problem size", "label": "Grid size",
                   "value": N, "target": (None if budget == math.inf else budget),
                   "unit": "voxels per edge",
                   "status": "fail" if capped else "pass",
                   "note": (f"{N} × {N} × {Nz} = {N*N*Nz/1e6:.2f} M voxels (film)" if film else
                            f"{N}³ = {N**3/1e6:.2f} M voxels")
                           + ("" if budget == math.inf else f" · server limit {budget}³")})

    # feasibility of the loading
    # With contacts = "separate" (v3) non-overlapping particles are kept half a
    # voxel apart, and a minimum gap adds to that; either inflates the volume
    # they exclude above the volume they fill. contacts = "apart" only asks for
    # a separation where it fits and lets particles touch elsewhere, and
    # "keep" never separates, so for them only a gap the user asked for counts.
    sep = 0.5 * h if rve.get("contacts") == "separate" else 0.0
    excl = 0.0
    for f in feats:
        ph = active[feats.index(f)]
        if f["network"] or ph.get("overlap") or not f["min_dim"]:
            continue
        gap = sep + float(ph.get("gap_frac", 0.0) or 0.0) * f["min_dim"]
        excl += f["vf"] * ((f["min_dim"] + gap) / f["min_dim"]) ** 3
    if excl > 0.62 and excl > sum(f["vf"] for f in feats if not f["network"]) + 1e-9:
        checks.append({"id": "excl", "group": "Packing", "label": "Packing fraction including the separation gap",
                       "value": excl, "target": 0.62, "unit": "", "status": "fail" if excl > 0.68 else "warn",
                       "note": "The separation between particles inflates the packing demand above the random "
                               "close packing of spheres (≈ 0.64). A smaller gap, contacts = apart, larger particles "
                               "or permitted overlap resolves it."})

    hard = [f for f in feats if not f["network"]]
    total = sum(f["vf"] for f in active if not f.get("overlap"))
    # dense fillers joined where they touch scatter far more between realisations (see QUALITY)
    if (hard and total >= 0.40 and rve.get("quality", "standard") != "accurate" and not rve.get("n_seeds")
            and rve.get("tet_overlap", "separate") == "merged"
            and props & {"thermal", "electrical", "dielectric", "magnetic", "emi", "cte", "elastic"}):
        notes.append(f"At {100*total:.0f} vol% of particles joined where they touch, realisations of a 7-diameter RVE scattered by "
                     f"±4 % (50 vol%, contrast 150); the Accurate level (10 diameters) with 3 realisations narrowed "
                     f"it to ±1.1 %. Accurate, and 2-3 realisations (Realisations), is advisable for reported "
                     f"values.")
    if hard and total > 0.60:
        checks.append({"id": "loading", "group": "Packing", "label": "Non-overlapping packing fraction",
                       "value": total, "target": 0.60, "unit": "", "status": "warn",
                       "note": "Close to the random close packing of monodisperse spheres (≈ 0.64). "
                               "A broader (log-normal) size distribution facilitates packing."})
    # contacts = "apart" keeps particles particle_gap_vox voxels apart as far as
    # the loading allows. Where it cannot, particles touch at voxel level, and at a
    # high property contrast the FE and FV solutions then differ widely (guide
    # 5.5: +121 % at 50 vol%, 16 voxels per diameter; +19 % once the gap fits).
    # The generator cuts the gap so that the grown particles fill no more than
    # its fast-packing fraction; the same rule tells the voxel size needed.
    if rve.get("contacts", "keep") == "apart" and props & {"thermal", "electrical", "dielectric", "magnetic",
                                                           "emi", "cte", "elastic"}:
        from .generate import SEP_APART, _FAST_PACK
        sep_v = float(rve.get("particle_gap_vox") or SEP_APART)
        sep_ph = [(f, active[feats.index(f)]) for f in feats
                  if not f["network"] and not active[feats.index(f)].get("overlap") and f["mean_volume"]]
        if sep_ph:
            lim = _FAST_PACK["sphere" if all(ph["shape"] == "sphere" for _, ph in sep_ph) else "other"]
            d_eq = [(6.0 * f["mean_volume"] / math.pi) ** (1.0 / 3.0) for f, _ in sep_ph]

            def grown(g):
                return sum(f["vf"] * ((d + g) / d) ** 3 for (f, _), d in zip(sep_ph, d_eq))

            if grown(0.0) >= lim:
                checks.append({"id": "apart", "group": "Packing",
                               "label": f"Particles kept apart (gap between particles {sep_v:g} voxels)",
                               "value": grown(0.0), "target": lim, "unit": "", "status": "warn",
                               "note": "The loading leaves no room for a gap between the particles: they will touch "
                                       "at voxel level, and meet across the resin film between them (guide 5.5). "
                                       "Joined into one (Touching and overlapping particles: Merged) the result "
                                       "depends on the voxel size when the filler is much more conductive or stiffer than the "
                                       "matrix."})
            elif grown(sep_v * h) > lim:
                lo, hi = 0.0, sep_v * h
                for _ in range(50):
                    mid = 0.5 * (lo + hi)
                    lo, hi = (mid, hi) if grown(mid) <= lim else (lo, mid)
                h_need = lo / sep_v
                checks.append({"id": "apart", "group": "Packing", "label": "Voxel size that keeps every particle apart",
                               "value": h, "target": h_need, "unit": "µm", "status": "warn",
                               "note": f"A {sep_v:g}-voxel gap between the particles fits at a voxel size of "
                                       f"{h_need:.3g} µm or less ({min(d_eq) / h_need:.0f} voxels across the "
                                       f"smallest particle). At {h:.3g} µm some particles will touch at voxel "
                                       f"level, across the resin film between them (guide 5.5). Joined into one "
                                       f"(Touching and overlapping particles: Merged) a contact one voxel wide carries far "
                                       f"more heat than the thin gap it replaces."})

    for f in feats:
        ph = active[feats.index(f)]
        if f["elongated"] and not ph.get("overlap") and f["vf"] > 0.25:
            # 5.14.0: the dense routes beyond the random placement (generate) - spheroids and polyhedra are packed
            # exactly, any other shape as rigid clumps of spheres, whose corners can need the exact-shape overlap repair
            ell = ph["shape"] in ("sphere", "spheroid")
            poly = ph["shape"] in ("polyhedron", "cube", "cuboid")
            checks.append({"id": f"rsa_{f['index']}", "group": "Packing",
                           "label": f"{f['name']}: non-overlapping packing of non-spherical particles", "value": f["vf"],
                           "target": 0.25, "unit": "", "status": "info" if (ell or poly) else "warn",
                           "note": "The random placement of elongated or flat particles jams at about 25-40 vol%; beyond "
                                   "it they are packed densely - "
                                   + ("spheroids with their exact contact (aligned ones as spheres in a stretched box)."
                                      if ell else
                                      "cuboids and polyhedra with their exact overlap (separating axes) where every "
                                      "filler is one, without a gap or an overlapping phase; in a blend with other "
                                      "shapes as rigid clumps of spheres, whose corners the exact-shape repair pushes "
                                      "and turns apart (particles caught there are drawn smaller and reported)."
                                      if poly else
                                      "as rigid clumps of spheres, whose corners and rims the exact-shape repair "
                                      "pushes and turns apart; particles caught there are drawn smaller and reported "
                                      "(Generated structure).")})

    mem = memory_estimate(N, props, nz=Nz, elastic=rve.get("elastic_method", "tet"),
                          thermal=rve.get("thermal_method", "tet"), cond=rve.get("cond_method", "tet"),
                          film=bool(rve.get("film")), turned=bool(rve.get("turned_k")),
                          pores=float(rve.get("pores", 1.0)))
    # Once the ceilings are raised or switched off, the grid is no longer what
    # stops a run - memory is. So it is reported in the same place and with the
    # actual number, which leaves the decision with whoever knows the machine
    # instead of refusing on their behalf.
    peak = max(mem.values()) if mem else 0.0
    # Judged against this machine's RAM rather than a fixed figure: 40 GB is
    # routine on a 512 GB workstation and impossible on a 16 GB laptop.
    ram = machine_ram_gb()
    warn_at, fail_at = (0.5 * ram, 0.9 * ram) if ram else (8.0, 32.0)
    checks.append({"id": "memory", "group": "Problem size", "label": "Estimated peak memory",
                   "value": peak, "target": warn_at, "unit": "GB",
                   "status": "pass" if peak <= warn_at else ("warn" if peak <= fail_at else "fail"),
                   "note": " · ".join(f"{k} {v:.1f} GB" for k, v in mem.items())
                           + (f". This machine has {ram:.0f} GB (warning above half of it, failure above 90 %)"
                              if ram else "")
                           + ". Every solve that runs side by side needs its own share. It is counted from the "
                             "arrays each solver allocates, not measured, so allow some margin."
                           + (" The tetrahedral FEM of the thermal conductivity is the largest: about 10 tetrahedra "
                              "per voxel. Where the machine is short of it, Simulation → Solver settings → Thermal "
                              "conductivity → finite volume, or a coarser level, needs far less (the finite volume of a "
                              "dense conductive packing depends on the grid, guide 7.2)."
                              if mem and max(mem, key=mem.get) == "conduction (tetrahedral FEM)" and peak > warn_at
                              else "")})
    return {
        "N": int(N), "h_um": float(h), "L_um": float(L),
        "film": film, "Nz": int(Nz), "T_um": float(T),
        # h_exact: the voxel before rounding to a nice value, exactly the level's voxels across the smallest
        # dimension (a study of particle sizes keeps that count in every case)
        "recommended": {"h_um": float(h_rec), "h_exact": float(h_res), "L_um": float(L_req), "reason": why},
        "quality": rve.get("quality", "standard"), "quality_label": q["label"],
        "seeds": (int((rve.get("realisations") or {}).get("n_max") or 20)
                  if (rve.get("realisations") or {}).get("mode") == "settle" else int(rve.get("n_seeds") or q["seeds"])),
        "settle": (dict(rve["realisations"]) if (rve.get("realisations") or {}).get("mode") == "settle" else None),
        "vf_tol": q["vf_tol"],
        "features": feats, "checks": checks, "notes": notes, "periodic_array": bool(rve.get("periodic_array")),
        # None rather than math.inf: Infinity is not valid JSON and would reach
        # the browser as a parse error
        "capped": capped, "budget": (None if budget == math.inf else int(budget)),
        "memory_gb": mem,
    }


def image_plan(rve, props, q):
    """The plan of a structure read from an image: its own grid and voxel size, one realisation."""
    im = rve["image"]
    nx, ny, nz = (int(v) for v in im["shape"])
    h = float(im["h_um"])
    n = nx * ny * nz
    # an image has no particle shapes: its conduction stays on the voxels (a particle list is meshed)
    mem = memory_estimate(1, props, nz=n, elastic=rve.get("elastic_method", "tet"),
                          thermal=rve.get("thermal_method", "tet") if im.get("kind") == "particles" else "fv",
                          cond=rve.get("cond_method", "tet"), film=bool(rve.get("film")), turned=bool(rve.get("turned_k")),
                          pores=float(rve.get("pores", 1.0)))
    if props & {"grains", "viscosity"} and im.get("kind") != "particles":
        # its particles separated (grains.separate): about 100 bytes per voxel of the image at the peak, measured
        mem["particle separation (image)"] = n * 100 / 1e9
    peak = max(mem.values()) if mem else 0.0
    ram = machine_ram_gb()
    warn_at, fail_at = (0.5 * ram, 0.9 * ram) if ram else (8.0, 32.0)
    checks = [{"id": "memory", "group": "Problem size", "label": "Estimated peak memory",
               "value": peak, "target": warn_at, "unit": "GB",
               "status": "pass" if peak <= warn_at else ("warn" if peak <= fail_at else "fail"),
               "note": " · ".join(f"{k} {v:.1f} GB" for k, v in mem.items())
                       + (f". This machine has {ram:.0f} GB (warning above half of it, failure above 90 %)" if ram else "")}]
    plist = im.get("kind") == "particles"
    film = bool(im.get("film"))
    if plist:
        notes = [f"The structure is drawn from the particle list {im.get('name') or ''} ({int(im.get('n') or 0):,} "
                 f"particles): {nx} × {ny} × {nz} voxels of {h:.4g} µm, "
                 + ("a film (x, y periodic, z between its faces)." if film else
                    "one periodic cell, as the list's box was.")]
    else:
        notes = [f"The structure is the image {im.get('name') or ''}: {nx} × {ny} × {nz} voxels of {h:g} µm, taken as one "
                 f"periodic cell (the solvers wrap it around its faces as they wrap a generated RVE; an image cut from a "
                 f"larger sample meets a mismatched neighbour at its faces)."]
        if nz == 1 or min(nx, ny, nz) < 8:
            notes.append("The image is very thin in one direction; a 2D image should be extruded along z.")
    return {"N": nx, "h_um": h, "L_um": nx * h, "film": film, "Nz": nz, "T_um": nz * h,
            "shape": [nx, ny, nz], "box_um": [nx * h, ny * h, nz * h], "image": not plist, "particle_list": plist,
            "recommended": {"h_um": h, "h_exact": h, "L_um": nx * h,
                            "reason": "the particle list's box and the voxel size entered" if plist else "the image's own grid"},
            "quality": rve.get("quality", "standard"), "quality_label": q["label"], "seeds": 1, "settle": None,
            "vf_tol": q["vf_tol"], "features": [], "checks": checks, "notes": notes, "capped": False, "budget": None,
            "memory_gb": mem}


def machine_ram_gb():
    """Installed RAM of this machine in GB, or None when it cannot be read."""
    try:
        import psutil
        return psutil.virtual_memory().total / 2 ** 30
    except Exception:                                                  # noqa: BLE001
        return None


# FANS (the default elasticity; solvers/fanscg.py, 5.17.0): the labels, the displacement in double and r, p and the
# spectra in single precision, about 70 bytes per voxel; the stress field afterwards 24 (300 before 5.17.0)
FANS_BYTES = 75
PUMA_ELASTIC_BYTES = 3 * 24 * 8 * 4 + 240


# body-fitted tetrahedral elasticity (the default since 5.13.0): the peak commit of a run, 10 um alumina spheres
# 55 vol% in epoxy on voxels of 0.6 um, 2026-11-28: 1.23 / 2.70 / 5.03 GB at 48^3 / 64^3 / 80^3 with the Jacobi-smoothed
# multigrid on its own block matrices (2.09 / 4.78 / 9.22 GB with the energy-smoothed one and CSR copies of 5.10-5.12)
TET_ELASTIC_BYTES = 9800
TET_ELASTIC_BASE_GB = 0.2
# body-fitted tetrahedral conduction (the thermal conductivity by default since 5.12.0): about 10 tetrahedra per voxel.
# The peak commit of a run (psutil peak_pagefile), 10 um alumina spheres in epoxy on voxels of 0.6 um, 2026-11-28:
# 55 vol% 1.38 / 3.85 / 8.90 GB at 64^3 / 96^3 / 128^3, 40 vol% 1.11 / 3.39 / 7.83 GB - about 4.1 and 3.6 kB per
# voxel, the matrix's assembly and the multigrid hierarchy at the top. The 1.6 kB of the first estimate was a working
# set read while the run paged (it held 8.8 GB of a 17 GB commit on 168^3)
TET_COND_BYTES = 4300
TET_COND_BASE_GB = 0.3


def elastic_bytes(method="fans"):
    """Peak bytes per voxel of one elastic solve of the given method."""
    if method == "tet":
        return TET_ELASTIC_BYTES
    return FANS_BYTES if method in ("fans", "fft", None) else PUMA_ELASTIC_BYTES


FV_BYTES = 40                # the periodic finite volume per voxel (solvers/fvcg.py)
# with turned anisotropic particles (solvers/fvturn.py), and a film along and through its thickness (conduction.py's
# arrays): the peak above the start of one solve, 2026-12-22 on 200^3 and 200 x 200 x 150 voxels: 65, 135 and 219
FV_TURNED_BYTES, FV_FILM_BYTES, FV_FILM_Z_BYTES = 70, 140, 220


def fv_bytes(film=False, turned=False, direction=None):
    """Peak bytes per voxel of one finite-volume solve (direction None: the most of the three)."""
    if film:
        return FV_FILM_BYTES if direction in (0, 1, "x", "y") else FV_FILM_Z_BYTES
    return FV_TURNED_BYTES if turned else FV_BYTES


def memory_estimate(N, props, nz=None, elastic="fans", thermal="tet", cond="fv", film=False, turned=False, pores=1.0):
    """Rough peak memory per solver, GB. From the array counts of each
    solver, not from a probe run. nz: a film's voxels in z (N otherwise).
    elastic, thermal, cond: the elasticity, thermal-conductivity and other conduction methods (options). film: a film
    between walls; turned: particles whose conductivity turns with them; pores: their share of the voxels."""
    n = N * N * (N if nz is None else nz)
    out = {"structure": n * (4 + 1 + 8) / 1e9}
    # the multi-core FE path adds its DOF incidence tables: ~80 bytes per
    # voxel for conduction, ~240 for elasticity. Conduction by its method: the
    # finite volume 40 bytes per voxel (5.17.0, fvcg.py: measured 32; 130
    # before), PuMA's elements ~230, the complex fields of the EMI 250
    cond_props = props & {"thermal", "electrical", "dielectric", "magnetic", "emi"}
    if cond_props:
        fe = (thermal == "fe" and "thermal" in props) or (cond == "fe" and cond_props - {"thermal", "emi"})
        out["conduction"] = n * (230 if fe else fv_bytes(film, turned and "thermal" in props)) / 1e9
    if "emi" in props:
        out["EMI (complex finite volume)"] = n * 250 / 1e9
    if ("thermal" in props and thermal == "tet") or (cond == "tet" and cond_props - {"thermal", "emi"}):
        # the mesh is made of the particles (an image or a network stays on the voxels: an upper bound there)
        out["conduction (tetrahedral FEM)"] = TET_COND_BASE_GB + n * TET_COND_BYTES / 1e9
    if props & {"cte", "elastic"}:
        lab = {"tet": "thermo-elasticity (tetrahedral FEM)", "puma": "thermo-elasticity (PuMA FE)"}.get(
            elastic, "thermo-elasticity (FANS)")
        out[lab] = n * elastic_bytes(elastic) / 1e9 + (TET_ELASTIC_BASE_GB if elastic == "tet" else 0.0)
    if props & {"permeability", "acoustics"}:
        out["Stokes flow (PuMA FE)"] = n * pores * 2200 / 1e9   # about 2.1 kB per pore voxel (5.18.0)
    if props & {"porosimetry", "pore_network", "morphology", "grains"}:
        out["structure analysis (PoreSpy)"] = n * 48 / 1e9
    return out


def post_checks(plan_, gen_info, quality="standard"):
    """Checks on the realised structure."""
    q = QUALITY.get(quality, QUALITY["standard"])
    checks = []
    for i, p in enumerate(gen_info["phases"]):
        tgt = p["vf_target"]
        if tgt <= 0:
            continue
        err = abs(p["vf_voxel"] - tgt) / tgt
        if gen_info.get("sintered"):
            s_ = gen_info["sintered"]
            checks.append({"id": f"vf_{i}", "group": "Generated structure", "label": f"{p['name']}: content after sintering",
                           "value": p["vf_voxel"], "target": tgt, "unit": "frac", "status": "pass",
                           "note": f"{100*tgt:.2f} % in the paste → {100*s_['green']:.2f} % once dried → {100*s_['density']:.2f} % sintered "
                                   f"(all particles; this phase {100*p['vf_voxel']:.2f} % on the voxels)"})
            continue
        if gen_info.get("pressed"):
            # the compression changes the content on purpose: the box loses
            # volume where pores close (the spheres keep theirs)
            checks.append({"id": f"vf_{i}", "group": "Generated structure", "label": f"{p['name']}: content after compression",
                           "value": p["vf_voxel"], "target": tgt, "unit": "frac", "status": "pass",
                           "note": f"{100*tgt:.2f} % before the compression → {100*p['vf_voxel']:.2f} % in the compressed box"})
            continue
        checks.append({"id": f"vf_{i}", "group": "Generated structure", "label": f"{p['name']}: volume fraction error",
                       "value": err, "target": q["vf_tol"], "unit": "rel",
                       "status": "pass" if err <= q["vf_tol"] else ("warn" if err <= 3 * q["vf_tol"] else "fail"),
                       "note": f"target {100*tgt:.2f} % → voxels {100*p['vf_voxel']:.2f} %"
                               + (" · packing limit reached (jammed)" if p.get("jammed") else "")})
        if gen_info.get("dispersion"):
            continue                     # uneven on purpose: the dispersion check below instead
        cov = p.get("octant_cov", 0.0)
        n = max(p.get("n_particles", 1), 1)
        expected = 1.0 / math.sqrt(max(n / 8.0, 1.0))
        checks.append({"id": f"oct_{i}", "group": "Generated structure", "label": f"{p['name']}: homogeneity over octants (CoV)",
                       "value": cov, "target": max(0.15, 2.0 * expected * math.sqrt(max(1 - tgt, 0.05))),
                       "unit": "", "status": ("info" if plan_.get("periodic_array") else
                                              "pass" if cov <= max(0.15, 2.0 * expected) else "warn"),
                       "note": "Coefficient of variation of the volume fraction over the eight octants of the RVE"
                               + (" · " + 'One cell of a periodic array (Domain - Periodic array): the array is the problem the benchmark solves, so the criteria of a random RVE do not apply.' if plan_.get("periodic_array") else "")})
    dsp = gen_info.get("dispersion")
    if dsp:
        if dsp["mode"] == "clusters":
            got, want = dsp["share_realised"], dsp["share"]
            err = abs(got - want)
            checks.append({"id": "dispersion", "group": "Generated structure",
                           "label": "Share of the particle volume inside the clusters",
                           "value": got, "target": want, "unit": "", "status": "pass" if err <= 0.05 else "warn",
                           "note": f"asked {100 * want:.0f} %, realised {100 * got:.1f} % (particles whose centres "
                                   f"lie in the clusters, by volume). By voxels, {100 * dsp['vf_in']:.1f} vol% inside "
                                   f"the clusters (asked {100 * dsp['vf_in_target']:.1f}) and {100 * dsp['vf_out']:.1f} "
                                   f"vol% outside (asked {100 * dsp['vf_out_target']:.1f}); particles at the edge of a "
                                   "cluster reach out of it."
                                   + (" Below the share asked, the clusters filled up: the loading asked inside them "
                                      "is close to what particles can pack" if got < want - 0.05 else "")})
        elif dsp["mode"] == "gradient":
            got, want = dsp.get("ratio") or 0.0, dsp.get("ratio_target") or 1.0
            # the log of the ratio within 25 %: a profile of a few particles
            # per slice is noisy, and the densest end saturates near packing
            ok = abs(math.log(max(got, 1e-6) / want)) <= 0.25 * max(abs(math.log(want)), 0.2)
            checks.append({"id": "dispersion", "group": "Generated structure",
                           "label": f"Loading ratio along {dsp['axis']} (end / start, straight-line fit)",
                           "value": got, "target": want, "unit": "", "status": "pass" if ok else "warn",
                           "note": f"asked {want:.3g}, realised {got:.3g}; the loading profile over the box is shown "
                                   "with the structure in the results"})
        else:
            checks.append({"id": "dispersion", "group": "Generated structure",
                           "label": "Particle volume inside the region",
                           "value": dsp.get("share_in_region", 1.0), "target": 1.0, "unit": "",
                           "status": "pass" if dsp.get("share_in_region", 1.0) >= 0.999 else "warn",
                           "note": f"{100 * dsp.get('vf_in_region', 0.0):.1f} vol% inside the region, matrix "
                                   "elsewhere"})
    if gen_info.get("overlap_vox"):
        k = int(gen_info["overlap_vox"])
        st = gen_info.get("overlap_steps") or {}
        checks.append({"id": "overlap_steps", "group": "Generated structure",
                       "label": "Particle overlap allowed by the packing (progressive overlap)",
                       "value": k, "target": 0, "unit": "vox", "status": "warn",
                       "note": f"the loading could not be packed without overlap; particles overlap by up to {k} "
                               f"voxel{'s' if k > 1 else ''} (steps of 1 voxel, {st.get('tries', '?')} packings per "
                               f"step, at most {st.get('max_vox', '?')}). A voxel two particles share belongs to one "
                               "of them, so the loading is met with particles slightly merged where they overlap."})
    if gen_info.get("contacts_mode") == "separate":
        checks.append({"id": "contacts", "group": "Generated structure", "label": "Particle contacts separated by a matrix voxel",
                       "value": gen_info.get("contacts_removed", 0), "target": 0, "unit": "", "status": "pass",
                       "note": "contacts = separate (v3 behaviour): touching particles lose a voxel at the contact"})
    else:
        touch = gen_info.get("touching_pairs", 0) or 0
        faces = gen_info.get("contact_faces", 0) or 0
        apart = gen_info.get("contacts_mode") == "apart"
        checks.append({"id": "contacts", "group": "Generated structure",
                       "label": "Touching particles (voxel neighbour pairs of two particles)",
                       "value": touch, "target": 0, "unit": "",
                       "status": "pass" if touch == 0 or not apart else "warn",
                       "note": ("No two particles touch at this resolution" if touch == 0 else
                                f"{faces:,} of them across a voxel face. "
                                + ("The loading is too dense to keep every particle apart. " if apart else "")
                                + "Two touching particles meet across the resin film between them, conductive ones also "
                                  "at the contacts of their network (guide 5.5, 8.10). Joined into one (Touching and "
                                  "overlapping particles: Merged, or an image) they conduct as one body, and at a high contrast "
                                  "the value then depends on the voxel size. A contact resistance acts on the "
                                  "faces.")})
    conf = gen_info.get("voxel_conflicts", 0)
    oc = gen_info.get("overlap_check") or {}
    allowed = int(gen_info.get("overlap_vox") or 0)
    if oc.get("particles") and not oc.get("error"):
        # always reported: every particle drawn once more after the structure
        # was made (overlap_check), whatever the mode
        rel = float(oc["of_particles"])
        olim = gen_info.get("overlap_limit") or {}
        lim = float(olim.get("max_pct") or 0.0) / 100.0
        status = ("pass" if oc["shared"] == 0 or (olim and rel <= lim + 1e-12) else "warn" if (allowed or rel <= 1e-2)
                  else "fail")
        note = (f"{oc['shared']:,} of the {oc['particle_voxels']:,} particle voxels ({100 * rel:.3f} %; "
                f"{100 * oc['of_rve']:.3f} % of the RVE) lie in two particles, each kept by one of them")
        if oc["shared"] and allowed:
            note += f" - the overlap of up to {allowed} voxel{'s' if allowed > 1 else ''} the packing needed (progressive overlap)"
        elif oc["shared"]:
            note += " - corners the packing's clumps do not cover, or a contact rounded onto the grid"
        if oc.get("permitted"):
            note += f"; {oc['permitted']:,} more voxels where the phase's overlap is permitted (not counted)"
        if olim:
            ol = olim
            note += (f". At most {100 * lim:.2g} % allowed ("
                     + (f"Auto: {ol['auto']}" if ol.get("auto") else "set under Gap between particles") + ")"
                     + ("; no overlap allowed, so the structure was built without it" if lim <= 0 else
                        "; the overlap went beyond it, so the structure was built without overlap"
                        if ol.get("without_overlap") else
                        f"; built again {int(ol.get('n_builds') or 1) - 1} time(s) with less overlap to keep within it"
                        if int(ol.get("n_builds") or 1) > 1 else ""))
        if gen_info.get("overlap_over_share"):
            note += ("; with less overlap the loading was missed (particles shrunk or left out), so the build above the "
                     "share is kept: the content entered, with this much overlap")
        if gen_info.get("from_csv") is not None and oc["shared"]:
            # a particle list is drawn as it is: its overlaps are the list's (a warning, never a failure)
            status = "warn"
            note += " - the particles of the list overlap as listed (each shared voxel is kept by the first in the list)"
        if gen_info.get("sintered"):
            status, note = "info", (f"{100 * rel:.2f} % of the particle voxels lie in two spheres: the particles approached each other as they "
                                    "sintered, and what the overlaps took went into the necks (the solid's content is kept)")
        checks.append({"id": "overlap", "group": "Generated structure",
                       "label": "Voxel overlap check: voxels in two particles (every particle drawn again)",
                       "value": rel, "target": lim, "unit": "rel", "status": status, "note": note})
    elif conf:
        nvox = gen_info.get("N", 1) ** 3
        rel = conf / nvox
        checks.append({"id": "overlap", "group": "Generated structure", "label": "Voxels claimed by two particles",
                       "value": rel, "target": 1e-3, "unit": "rel",
                       # the overlap the progressive overlap allowed is reported by its own check
                       "status": "pass" if (allowed or rel <= 1e-3) else ("warn" if rel <= 5e-3 else "fail"),
                       "note": (f"{conf:,} voxels: the overlap of up to {allowed} voxel{'s' if allowed > 1 else ''} the "
                                f"packing needed (progressive overlap); each belongs to one of the two particles"
                                if allowed else
                                f"{conf:,} voxels; kept by the first particle (clump packing does not cover sharp corners)")})
    shr = gen_info.get("shrunk") or {}
    if shr.get("n"):
        n_all = sum(int(p.get("n_particles", 0)) for p in gen_info.get("phases", [])) or 1
        checks.append({"id": "shrunk", "group": "Generated structure",
                       "label": "Particles shrunk to clear corner overlaps",
                       "value": shr["n"] / n_all, "target": 0.0, "unit": "rel",
                       # a few particles a step below 90 % (two caught at the
                       # repair's floor both shrink once more) are a warning;
                       # many of them, or one far below, fail
                       "status": "warn" if (shr["min"] >= 0.9 or (shr["min"] >= 0.85 and
                                                                  shr.get("below_90", 0) <= 0.01 * n_all)) else "fail",
                       "note": f"{shr['n']} of {n_all} particles, to {100 * shr['min']:.0f} % of their size at most "
                               f"({100 * shr['mean']:.1f} % on average"
                               + (f"; {shr['below_90']} below 90 %" if shr.get("below_90") else "")
                               + "), shape and orientation kept: their corners were caught in each other and pushing "
                                 "and turning did not free them. The volume fraction table shows what the phases "
                                 "reached."})
    lo = gen_info.get("left_out")
    if lo:
        checks.append({"id": "left_out", "group": "Generated structure", "label": "Content packed with the sizes entered",
                       "value": float(lo["content_factor"]), "target": 1.0, "unit": "", "status": "warn",
                       "note": f"The target loading does not pack without overlap (the packing stopped at "
                               f"{float(lo['scale_reached']):.3f} of the particle size): the particles keep the sizes "
                               f"entered and fewer of them are drawn - packed again {int(lo.get('repacks') or 1)} "
                               f"time(s) with less content, {100 * float(lo['content_factor']):.1f} % of the target "
                               f"content of every particle phase. The volume fraction table gives each phase's content. "
                               f"The overlap Auto does not force a loading further than 2 % of the size beyond what "
                               f"the particles pack (an overlap that deep joins particles by necks real ones do not "
                               f"have); a broader size distribution packs denser, and voxel steps of overlap "
                               f"(Structure - Gap between particles) reach the loading for comparison"})
    gi = gen_info.get("grown_in_place")
    if gi:
        checks.append({"id": "grown_in_place", "group": "Generated structure",
                       "label": "Particles grown in place to the full size (overlap Auto)",
                       "value": float(gi["depth_pct"]), "target": float(gi.get("allowed_pct") or 2.0), "unit": "%",
                       "status": "pass",
                       "note": f"The packing stopped at {float(gi['scale']):.4f} of the particle size, within "
                               f"{float(gi.get('allowed_pct') or 2.0):g} % of it: every particle is drawn at its full "
                               f"size where it stands, and touching neighbours overlap by at most "
                               f"{float(gi['depth_pct']):.2f} % of their size - the depth of the roughness and resin "
                               f"between real particles. The tetrahedral FEM separates them at a face with a resin "
                               f"film (Solver settings - Touching and overlapping particles)"})
    ps = gen_info.get("pack_scale")
    if ps is not None and ps < 1.0:
        checks.append({"id": "pack", "group": "Generated structure", "label": "Particle size reached by the dense packing",
                       "value": ps, "target": 1.0, "unit": "", "status": "warn" if ps > 0.95 else "fail",
                       "note": "Below 1 the particles were packed smaller than requested: the target is above what "
                               "these shapes can reach without overlap"})
    return checks
