"""Job specification: browser form -> validated, solver-ready description.

The browser sends a loose JSON form. `normalize()` turns it into one strict
dict that every later stage reads, so validation lives in exactly one place:

* sizes converted to um, fractions resolved to volume fractions (vol % and
  wt % may be mixed),
* every property checked against its physical range,
* the **label table**: one integer per region that carries its own full set of
  properties. Besides matrix and phases it contains
    - shell labels for coated / hollow particles.
* interfacial thermal resistances (v4): R_int between a filler and the matrix
  and R_c between two touching fillers are not regions of the voxel map; the
  thermal solve puts them on the voxel faces where the regions meet.
* pores are not a shape: any phase - or the matrix - whose material is a gas
  (E = 0) is pore space, whatever its geometry.
"""
from __future__ import annotations

import copy

from . import fines as FN
from . import geometry as G
from . import materials as M
from . import shapes as SH

# key -> (label, module)
ANALYSES = {
    "thermal":      ("Thermal conductivity", "Conduction"),
    "electrical":   ("Electrical conductivity", "Conduction"),
    "dielectric":   ("Permittivity and dielectric loss", "Electromagnetics"),
    "magnetic":     ("Magnetic permeability", "Electromagnetics"),
    "emi":          ("EMI shielding effectiveness", "Electromagnetics"),
    "cte":          ("Elasticity and thermal expansion", "Mechanics"),
    "mechtest":     ("Mechanical test (tension or compression)", "Mechanics"),
    "permeability": ("Permeability (Stokes flow)", "Flow"),
    "filtration":   ("Filtration efficiency", "Flow"),
    "tortuosity":   ("Diffusion and tortuosity", "Diffusion"),
    "acoustics":    ("Acoustic absorption (JCA)", "Acoustics"),
    "radiation":    ("Radiative extinction", "Radiation"),
    "morphology":   ("Porosity and size distributions", "Structure analysis"),
    "percolation":  ("Percolation path and geodesic tortuosity", "Structure analysis"),
    "porosimetry":  ("Porosimetry and capillary pressure", "Structure analysis"),
    "pore_network": ("Pore network extraction", "Structure analysis"),
    "grains":       ("Grain and filler analysis", "Structure analysis"),
    "viscosity":    ("Viscosity and flowability (uncured compound)", "Rheology"),
    "moisture":     ("Moisture uptake, diffusion and swelling", "Reliability"),
    "cure":         ("Curing (conversion, exotherm, glass transition, shrinkage)", "Process"),
    # coupled analyses of a thin film (v5.6)
    "thermomech":   ("Thermal stress and warpage (heat flow coupled to stress)", "Multiphysics"),
    "joule":        ("Joule heating (current coupled to temperature)", "Multiphysics"),
    # a plated-through via filled with this composite (v5.7)
    "via":          ("Through via filled with this composite: resistance, impedance, S-parameters", "Electrical"),
}
FILM_ANALYSES = {"thermomech", "joule"}
PORE_ANALYSES = {"permeability", "tortuosity", "acoustics", "radiation", "porosimetry", "pore_network",
                 "filtration"}

FLUIDS = {
    # name: (surface tension N/m, contact angle deg) - drainage of the pore space
    "mercury": (0.485, 140.0),
    "water": (0.0728, 0.0),
    "isopropanol": (0.0217, 0.0),
}


def required_analyses(chosen):
    """The analyses a selection needs, including the ones it is built on."""
    need = set(chosen)
    if "emi" in need:
        need |= {"electrical", "dielectric"}
    if "acoustics" in need:
        need |= {"permeability", "tortuosity"}
    if "filtration" in need:
        # particles are carried by the flow, so the Stokes solution is required
        need |= {"permeability"}
    if "mechtest" in need:
        # the test's macroscopic state comes from the effective stiffness
        need |= {"cte"}
    if "via" in need:
        # the fill's conductivity is the composite's
        need |= {"electrical"}
    return need


def _num(x, what, lo=None, hi=None, allow_none=False):
    if x is None or x == "":
        if allow_none:
            return None
        raise ValueError(f"No value is given for the {what}")
    try:
        v = float(x)
    except (TypeError, ValueError):
        raise ValueError(f"The {what} is not a number: {x!r}")
    if lo is not None and v < lo:
        raise ValueError(f"The {what} of {v:g} must not be smaller than {lo:g}")
    if hi is not None and v > hi:
        raise ValueError(f"The {what} of {v:g} must not be larger than {hi:g}")
    return v


_LINEAR = ("d", "length", "ly", "lz")


def _rescale(size_um, d_new):
    """The size dict with its main size set to d_new and every other length
    scaled with it (the shape is kept)."""
    f = float(d_new) / float(size_um["d"])
    return {k: (v * f if k in _LINEAR else v) for k, v in size_um.items()}


# the separation an input of 5.3.1 or earlier meant by contacts = "apart"
LEGACY_GAP_VOX = 2.0


def _overlap_steps(opts):
    """Progressive overlap (Structure - Gap between particles): a loading the
    packing cannot reach with no overlap is packed again with an overlap of 1
    voxel allowed, then 2, ... up to max_vox, `tries` packings at each step
    (generate.escalate_overlap). On by default; off, the particles are drawn
    smaller instead, as before 5.6.1.

    The largest share of the particle voxels that may lie in two particles
    (generate._generate_share_limited): share "auto" (default) - set for the
    run from its analyses, materials, particle size in voxels and loading
    (overlap_share.auto_share, resolved with the plan by
    pipeline.resolve_overlap_share); "value" - max_pct as entered (0 = no
    overlap); "none" - no limit (5.6.1)."""
    o = opts.get("overlap_steps")
    o = o if isinstance(o, dict) else {}
    share = o.get("share") if o.get("share") in ("value", "none") else "auto"
    pct = (float(_num(o.get("max_pct") if o.get("max_pct") not in (None, "") else 0.5,
                      "largest share of voxels in two particles (%)", 0, 100)) if share == "value" else None)
    return {"on": bool(o.get("on", True)),
            "tries": int(_num(o.get("tries", 2), "packings per overlap step", 1, 50)),
            "max_vox": int(_num(o.get("max_vox", 3), "largest overlap (voxels)", 1, 20)),
            "share": share, "max_pct": pct}


def _realisations(r):
    r = r if isinstance(r, dict) else {}
    mode = "settle" if r.get("mode") == "settle" else "fixed"
    n_min = int(_num(r.get("n_min", 3), "fewest realisations", 2, 200))
    return {"mode": mode, "target_pct": float(_num(r.get("target_pct", 2.0), "confidence interval target (%)", 0.05, 50.0)),
            "n_min": n_min, "n_max": max(n_min, int(_num(r.get("n_max", 20), "most realisations", 2, 200)))}


def _contacts(opts):
    """{contacts, particle_gap_vox} from the options.

    particle_gap_vox (Structure tab) is the gap, in voxels, kept between the
    surfaces of non-overlapping particles: 0 (default) lets them touch, as
    they do in a filled compound; more moves them apart (never trims them)
    wherever the loading allows. An input without it keeps its meaning:
    contacts = "apart" was a 2-voxel gap, "keep" and "separate" stay."""
    c = opts.get("contacts")
    if c == "separate":
        return {"contacts": "separate", "particle_gap_vox": 0.0}
    g = opts.get("particle_gap_vox")
    if g in (None, ""):
        g = LEGACY_GAP_VOX if c == "apart" else 0.0
    g = float(_num(g, "gap between particles (voxels)", 0.0, 50.0))
    return {"contacts": "apart" if g > 0.0 else "keep", "particle_gap_vox": g}


def _mechtest(mt, rve, errors):
    """A tension or compression test (mechtest.py): direction, lateral
    condition, the load as a displacement (µm), strain (%), force (N) or
    pressure (MPa), the specimen's length along the load (mm; a film's
    thickness by default when loaded through it) and loaded area (mm²), and
    an optional strength of the matrix (MPa)."""
    axis = mt.get("axis") if mt.get("axis") in ("x", "y", "z") else "z"
    film_z = bool(rve.get("film")) and axis == "z" and rve.get("T_um")
    out = {"mode": "tension" if mt.get("mode") == "tension" else "compression", "axis": axis,
           "lateral": "confined" if mt.get("lateral") == "confined" else "free",
           "control": mt.get("control") if mt.get("control") in ("displacement", "strain", "force", "pressure")
           else "force",
           "value": 100.0, "length_mm": float(rve["T_um"]) * 1e-3 if film_z else 10.0, "area_mm2": 10.0,
           "strength_MPa": None}
    try:
        out["value"] = _num(mt.get("value", 100.0), "load of the mechanical test", lo=0.0)
        if out["control"] == "strain" and out["value"] > 20.0:
            raise ValueError("The strain of the mechanical test is limited to 20 % (small strains, linear elasticity)")
        if mt.get("length_mm") not in (None, ""):
            out["length_mm"] = _num(mt.get("length_mm"), "specimen length along the load", lo=1e-9)
        out["area_mm2"] = _num(mt.get("area_mm2", 10.0), "loaded area of the specimen", lo=1e-12)
        out["strength_MPa"] = _num(mt.get("strength_MPa"), "strength of the matrix", lo=0.0, allow_none=True) or None
    except ValueError as e:
        errors.append(str(e))
    return out


def _thermomech(tm, errors):
    """Thermal stress and warpage of a film (solvers/thermomech.py): the
    stress-free temperature (where the film was cured), the two face
    temperatures in service (z = 0 the bottom, the die side), how the film is
    supported, an optional substrate under it, the span of the warpage."""
    lib = None
    sub = tm.get("substrate") or {}
    out = {"T_ref": 175.0, "T_bottom": 25.0, "T_top": 25.0,
           "support": tm.get("support") if tm.get("support") in ("free", "substrate", "held") else "free",
           "span_mm": 10.0, "compare_uniform": bool(tm.get("compare_uniform", True)), "substrate": None}
    try:
        out["T_ref"] = _num(tm.get("T_ref", 175.0), "stress-free temperature", -273.0, 2000.0)
        out["T_bottom"] = _num(tm.get("T_bottom", 25.0), "temperature of the bottom face", -273.0, 2000.0)
        out["T_top"] = _num(tm.get("T_top", 25.0), "temperature of the top face", -273.0, 2000.0)
        out["span_mm"] = _num(tm.get("span_mm", 10.0), "span of the warpage", 1e-6, 1e5)
        if out["support"] == "substrate":
            mid = sub.get("material_id") or "si"
            props = {}
            if sub.get("E") in (None, "") or sub.get("nu") in (None, "") or sub.get("alpha") in (None, ""):
                lib = M.library_by_id()
                if mid not in lib:
                    raise ValueError(f"The substrate material '{mid}' is not in the library")
                props = lib[mid]["props"]
            name = sub.get("name") or (lib[mid]["name"] if lib and mid in lib else mid)
            out["substrate"] = {
                "material_id": mid, "name": name,
                "E": _num(sub.get("E") if sub.get("E") not in (None, "") else props.get("E"), "substrate Young's modulus", 1e-6, 1e4),
                "nu": _num(sub.get("nu") if sub.get("nu") not in (None, "") else props.get("nu"), "substrate Poisson's ratio", -0.99, 0.499),
                "alpha": _num(sub.get("alpha") if sub.get("alpha") not in (None, "") else props.get("alpha"), "substrate CTE", -100.0, 2000.0),
                "thickness_um": _num(sub.get("thickness_um", 775.0), "substrate thickness", 1e-3, 1e6)}
    except ValueError as e:
        errors.append(str(e))
    return out


def _profile(v, what, errors):
    """A temperature profile, [[minute, deg C], ...]: a table of pairs (lines "minute temperature"), or start, ramp
    (deg C/min, 0 = at once), hold, and for a cure the cooling back (cool, deg C/min; 0 = the profile ends hot)."""
    try:
        tab = v.get("table")
        if isinstance(tab, str) and tab.strip():
            if "\n" not in tab.strip():
                tab = tab.replace(";", "\n")                          # pairs on one line, separated by semicolons
            rows = [[float(x) for x in ln.replace(",", " ").replace(";", " ").split()] for ln in tab.splitlines() if ln.strip()]
            if any(len(r) != 2 for r in rows):
                raise ValueError(f"{what}: every line of the table is a time (min) and a temperature (°C)")
            tab = rows
        if tab:
            p = [[_num(a, f"{what}: time", 0.0, 1e7), _num(b, f"{what}: temperature", -273.0, 4000.0)] for a, b in tab]
            if len(p) < 2 or any(b[0] < a[0] for a, b in zip(p, p[1:])) or p[-1][0] <= p[0][0]:
                raise ValueError(f"{what}: the table needs two or more lines with growing times")
            if len(p) > 5000:
                raise ValueError(f"{what}: at most 5000 lines")
            return [[a - p[0][0], b] for a, b in p]
        T0 = _num(v.get("start_C", 25.0), f"{what}: start temperature", -273.0, 4000.0)
        T1 = _num(v.get("hold_C"), f"{what}: hold temperature", -273.0, 4000.0)
        r = _num(v.get("ramp", 10.0) or 0.0, f"{what}: heating rate", 0.0, 1e6)
        hold = _num(v.get("hold_min"), f"{what}: hold time", 0.0, 1e7)
        c = _num(v.get("cool", 0.0) or 0.0, f"{what}: cooling rate", 0.0, 1e6)
        p = [[0.0, T0]] if r > 0 and T1 != T0 else [[0.0, T1]]
        if len(p) and p[0][1] != T1:
            p.append([abs(T1 - T0) / r, T1])
        p.append([p[-1][0] + hold, T1])
        if c > 0:
            p.append([p[-1][0] + abs(T1 - 25.0) / c, 25.0])
        if p[-1][0] <= 0:
            raise ValueError(f"{what}: the profile has no duration")
        return [q for k, q in enumerate(p) if k == 0 or q[0] > p[k - 1][0]]
    except (TypeError, ValueError) as e:
        errors.append(str(e) if isinstance(e, ValueError) else f"{what}: the profile could not be read")
        return [[0.0, 25.0], [1.0, 25.0]]


def _sintered(rv, errors):
    """The arrangement after sintering (solvers/sinter.py): the paste's liquid leaves (sint_green: the solids content then,
    vol%; none = as dense as the spheres pack), the dried powder touches at sint_contacts per particle, and necks grow over
    the profile, the body free to shrink, a film (along z only) or fixed, under an outer pressure; sint_rate multiplies the
    materials' diffusion, sint_stop ends the process at a relative density (%)."""
    p = {k: rv.get("sint_" + k) for k in ("start_C", "ramp", "hold_C", "hold_min", "table")}
    if rv.get("sint_mode") == "steps":
        p["table"] = None
    d = {"start_C": 25.0, "ramp": 10.0, "hold_C": 250.0, "hold_min": 30.0}
    p = {k: (d.get(k) if v in (None, "") else v) for k, v in p.items()}
    out = {"sint_" + k: v for k, v in p.items()}
    out["sint_mode"] = "table" if p.get("table") else "steps"
    out["sint_profile"] = _profile(p, "Sintering", errors)
    try:
        out["sint_green"] = _num(rv.get("sint_green"), "solids content after the liquid has left", 1.0, 95.0, allow_none=True)
        out["sint_rate"] = _num(rv.get("sint_rate", 1.0) if rv.get("sint_rate") not in (None, "") else 1.0, "sintering rate factor", 1e-9, 1e9)
        out["sint_stop"] = _num(rv.get("sint_stop"), "relative density that ends the sintering", 1.0, 95.0, allow_none=True)
        out["sint_contacts"] = _num(rv.get("sint_contacts", 5.0) if rv.get("sint_contacts") not in (None, "") else 5.0,
                                    "contacts per particle of the dried powder", 0.0, 6.0)
        out["sint_pressure_MPa"] = _num(rv.get("sint_pressure_MPa", 0.0) or 0.0, "pressure during the sintering", 0.0, 1e4)
    except ValueError as e:
        errors.append(str(e))
        for k, v in (("sint_green", None), ("sint_rate", 1.0), ("sint_stop", None), ("sint_contacts", 5.0), ("sint_pressure_MPa", 0.0)):
            out.setdefault(k, v)
    out["sint_constraint"] = rv.get("sint_constraint") if rv.get("sint_constraint") in ("free", "film", "fixed") else "free"
    # the solves after it: "fem" the tetrahedral mesh, which cuts every neck at its own size (default); "voxel" the methods
    # of the Simulation tab (right where a neck's radius spans five voxels or more)
    out["sint_solver"] = "voxel" if rv.get("sint_solver") == "voxel" else "fem"
    return out


def _cure(cu, errors):
    """The cure analysis (solvers/curing.py): the oven's profile, the part's thickness (heated from both faces) and the
    heat transfer from the oven's air (0: the faces at the oven's temperature)."""
    d = {"start_C": 25.0, "ramp": 5.0, "hold_C": 150.0, "hold_min": 60.0, "cool": 5.0}
    p = {k: (d.get(k) if cu.get(k) in (None, "") else cu.get(k)) for k in ("start_C", "ramp", "hold_C", "hold_min", "cool", "table")}
    if cu.get("mode") == "steps":
        p["table"] = None
    out = dict(p, profile=_profile(p, "Cure", errors), mode="table" if p.get("table") else "steps")
    try:
        out["thickness_mm"] = _num(cu.get("thickness_mm", 1.0), "thickness of the curing part", 1e-4, 1e4)
        out["h_conv"] = _num(cu.get("h_conv", 0.0) or 0.0, "heat transfer from the oven to the part", 0.0, 1e6)
    except ValueError as e:
        errors.append(str(e))
        out.update(thickness_mm=1.0, h_conv=0.0)
    out["composite"] = bool(cu.get("composite", True))
    return out


def _joule(jo, errors):
    """Joule heating of a film (solvers/joule.py): a current density (A/m²)
    or a voltage (V) between its faces, stepped up through the values given;
    the ambient temperature and the thermal resistance per area from the
    film's faces to ambient (K m²/W)."""
    out = {"control": "voltage" if jo.get("control") == "voltage" else "current", "values": [1e5, 2e5, 5e5, 1e6],
           "T_amb": 25.0, "R_th": 1e-3}
    try:
        vals = jo.get("values", out["values"])
        if isinstance(vals, str):
            vals = [v for v in vals.replace(";", ",").replace(" ", ",").split(",") if v.strip()]
        vals = [_num(v, "current density" if out["control"] == "current" else "voltage", 0.0, 1e15) for v in vals]
        vals = sorted(v for v in vals if v > 0)
        if not vals:
            raise ValueError("Joule heating needs at least one current density or voltage above zero")
        if len(vals) > 30:
            raise ValueError("Joule heating takes at most 30 steps of current or voltage")
        out["values"] = vals
        out["T_amb"] = _num(jo.get("T_amb", 25.0), "ambient temperature", -273.0, 1000.0)
        out["R_th"] = _num(jo.get("R_th", 1e-3), "thermal resistance to ambient (per area)", 0.0, 1e3)
    except ValueError as e:
        errors.append(str(e))
    return out


VIA_RETURNS = ("coax4", "coax8", "gsg", "sg")


def _via(vo, errors):
    """The through via (solvers/via.py): a hole of diameter hole_d_um through a board length_mm thick, its wall
    plated plating_um thick at the hole's ends and throw times that in the middle (the throwing power of the
    plating), the rest filled with this composite (fill "rve": its conductivity along z) or a value (fill
    "value", fill_sigma S/m); return vias at the pitch in a layout; the laminate's eps_r and tan d; ports of
    z_ref; frequencies f_min..f_max; sweep_um the wall thicknesses compared."""
    out = {"hole_d_um": 100.0, "length_mm": 1.8, "plating_um": 20.0, "throw": 1.0, "sweep_um": [5.0, 10.0, 15.0, 20.0, 25.0],
           "wall_material": "cu", "wall_sigma": None, "fill": "rve", "fill_sigma": None, "pitch_um": 300.0,
           "returns": "coax4", "eps_r": 3.37, "tan_d": 0.002, "z_ref": 50.0, "f_min": 1e3, "f_max": 4e10, "n_f": 121,
           "f_ref": 1e10, "slices": 12}
    try:
        out["hole_d_um"] = _num(vo.get("hole_d_um", 100.0), "via hole diameter", 1.0, 1e5)
        out["length_mm"] = _num(vo.get("length_mm", 1.8), "via length (board thickness)", 1e-3, 100.0)
        out["plating_um"] = _num(vo.get("plating_um", 20.0), "via wall plating thickness", 0.01, 0.5 * out["hole_d_um"])
        out["throw"] = _num(vo.get("throw", 1.0), "throwing power of the plating (middle over end thickness)", 0.05, 1.0)
        sw = vo.get("sweep_um", out["sweep_um"])
        if isinstance(sw, str):
            sw = [v for v in sw.replace(";", ",").replace(" ", ",").split(",") if v.strip()]
        sw = sorted({_num(v, "wall thickness of the sweep", 0.01, 0.5 * out["hole_d_um"]) for v in (sw or [])})
        if len(sw) > 20:
            raise ValueError("The via's wall thickness sweep takes at most 20 values")
        out["sweep_um"] = sw
        out["wall_material"] = str(vo.get("wall_material") or "cu")
        if vo.get("wall_sigma") not in (None, ""):
            out["wall_sigma"] = _num(vo.get("wall_sigma"), "conductivity of the via wall", 1.0, 1e9)
        out["fill"] = "value" if vo.get("fill") == "value" else "rve"
        if out["fill"] == "value":
            out["fill_sigma"] = _num(vo.get("fill_sigma"), "conductivity of the via fill", 0.0, 1e9)
        out["pitch_um"] = _num(vo.get("pitch_um", 300.0), "via pitch", 1.0, 1e6)
        if out["pitch_um"] <= out["hole_d_um"]:
            raise ValueError("The via pitch must be larger than the hole diameter")
        out["returns"] = vo.get("returns") if vo.get("returns") in VIA_RETURNS else "coax4"
        out["eps_r"] = _num(vo.get("eps_r", 3.37), "laminate permittivity of the via", 1.0, 100.0)
        out["tan_d"] = _num(vo.get("tan_d", 0.002), "laminate loss tangent of the via", 0.0, 1.0)
        out["z_ref"] = _num(vo.get("z_ref", 50.0), "reference impedance of the via's ports", 1.0, 1e4)
        out["f_min"] = _num(vo.get("f_min", 1e3), "lowest frequency of the via", 1e-3, 1e12)
        out["f_max"] = _num(vo.get("f_max", 4e10), "highest frequency of the via", out["f_min"] * 1.0001, 1e13)
        out["n_f"] = int(_num(vo.get("n_f", 121), "frequencies of the via", 3, 2001))
        out["f_ref"] = _num(vo.get("f_ref", 1e10), "reference frequency of the via", out["f_min"], out["f_max"])
        # 5.10.3 (all off by default): plated caps over the fill at both ends, the wall's rms roughness, the
        # proximity effect, the wideband (Djordjevic-Sarkar) permittivity through eps_r / tan d at f_meas, and the
        # pad end elements (a shunt C and a series L at each end, from a 3D full-wave fit)
        out["cap_um"] = _num(vo.get("cap_um", 0.0) or 0.0, "depth of the plated caps of the via", 0.0, 500.0 * out["length_mm"])
        # an hourglass hole (5.10.3): the diameter at mid-depth (0 or empty = a straight hole)
        hm = vo.get("hole_d_mid_um")
        out["hole_d_mid_um"] = (_num(hm, "hole diameter at mid-depth (hourglass)", 1.0, out["hole_d_um"]) if hm not in (None, "", 0, "0") else None)
        out["rough_um"] = _num(vo.get("rough_um", 0.0) or 0.0, "rms roughness of the via wall", 0.0, 100.0)
        out["rough_model"] = "groiss" if vo.get("rough_model") == "groiss" else "hj"
        out["proximity"] = vo.get("proximity") in (True, "on", "true", 1)
        out["dispersion"] = "ds" if vo.get("dispersion") == "ds" else "none"
        out["f_meas"] = _num(vo.get("f_meas") or out["f_ref"], "frequency of the measured eps_r and tan d", 1.0, 1e13)
        out["pad_C_fF"] = _num(vo.get("pad_C_fF", 0.0) or 0.0, "pad capacitance at each via end", 0.0, 1e5)
        out["pad_L_pH"] = _num(vo.get("pad_L_pH", 0.0) or 0.0, "pad inductance at each via end", 0.0, 1e6)
        out["stress"] = _via_stress(vo.get("stress") or {})
        if out.get("hole_d_mid_um"):
            out["stress"]["a_mid_um"] = 0.5 * out["hole_d_mid_um"]
    except ValueError as e:
        errors.append(str(e))
    return out


def _via_stress(so):
    """The via's thermal stress (solvers/via_stress.py, 5.8.0): a uniform temperature change from T_free (stress
    free: the cure of the fill) to T_use; the substrate (a glass core by default: E, nu, alpha), the plated wall
    (the library's copper unless entered) and the core - this composite (its stiffness and expansion from the cte
    analysis), values entered, copper (a fully plated via) or none (a conformal via); the substrate disc R_factor
    hole radii wide; the conformal and fully plated vias compared at the same wall thicknesses."""
    out = {"on": bool(so.get("on")), "T_free": 150.0, "T_use": 25.0, "sub_E": 73.0, "sub_nu": 0.22, "sub_alpha": 3.8,
           "wall_E": None, "wall_nu": None, "wall_alpha": None, "core": "rve", "core_E": None, "core_nu": None,
           "core_alpha": None, "R_factor": 10.0, "compare": True, "mesh": "standard", "cap_um": 0.0}
    if not out["on"]:
        return out
    out["T_free"] = _num(so.get("T_free", 150.0), "stress-free temperature of the via", -273.0, 2000.0)
    out["T_use"] = _num(so.get("T_use", 25.0), "temperature of use of the via", -273.0, 2000.0)
    if out["T_free"] == out["T_use"]:
        raise ValueError("The via's temperature of use equals its stress-free temperature: there is no thermal stress")
    out["sub_E"] = _num(so.get("sub_E", 73.0), "Young's modulus of the via's substrate", 0.01, 2000.0)
    out["sub_nu"] = _num(so.get("sub_nu", 0.22), "Poisson's ratio of the via's substrate", 0.0, 0.49)
    out["sub_alpha"] = _num(so.get("sub_alpha", 3.8), "expansion coefficient of the via's substrate", -50.0, 500.0)
    for k, what, lo, hi in (("wall_E", "Young's modulus of the via wall", 0.01, 2000.0),
                            ("wall_nu", "Poisson's ratio of the via wall", 0.0, 0.49),
                            ("wall_alpha", "expansion coefficient of the via wall", -50.0, 500.0)):
        if so.get(k) not in (None, ""):
            out[k] = _num(so.get(k), what, lo, hi)
    out["core"] = so.get("core") if so.get("core") in ("rve", "value", "cu", "none") else "rve"
    if out["core"] == "value":
        out["core_E"] = _num(so.get("core_E"), "Young's modulus of the via core", 0.001, 2000.0)
        out["core_nu"] = _num(so.get("core_nu", 0.3), "Poisson's ratio of the via core", 0.0, 0.49)
        out["core_alpha"] = _num(so.get("core_alpha"), "expansion coefficient of the via core", -50.0, 500.0)
    out["R_factor"] = _num(so.get("R_factor", 10.0), "substrate disc around the via (hole radii)", 3.0, 100.0)
    out["compare"] = so.get("compare", True) not in (False, "off", "false", 0)
    out["mesh"] = "fine" if so.get("mesh") == "fine" else "standard"
    # 5.10.3: a plated cap of this depth over the filled core at the via's ends
    out["cap_um"] = _num(so.get("cap_um", 0.0) or 0.0, "depth of the plated caps of the via (stress)", 0.0, 1e4)
    return out


def _dispersion(dp, phases, rve, errors):
    """How evenly the particles fill the box (rve.dispersion; percentages in
    the form, fractions here):
      uniform  - an even random dispersion (as always);
      region   - particles only in a slab across `axis`, from `from` to `to`
                 % of the box edge; matrix elsewhere;
      gradient - the loading changes linearly along `axis`, `ratio` times as
                 high at the end of the axis as at its start;
      clusters - `n_clusters` spherical clusters taking `cluster_vol` % of the
                 box hold `share` % of the particles; the rest spread evenly.
    The loading where the particles are densest must stay below random close
    packing (64 vol%)."""
    mode = dp.get("mode") if dp.get("mode") in ("uniform", "region", "gradient", "clusters") else "uniform"
    out = {"mode": mode}
    if mode == "uniform":
        return out
    axis = dp.get("axis") if dp.get("axis") in ("x", "y", "z") else "z"
    vf = sum(float(ph.get("vf") or 0.0) for ph in phases if ph.get("shape") != G.NETWORK)
    try:
        if mode == "region":
            a = _num(dp.get("from", 0), "start of the particle region", 0.0, 100.0) / 100.0
            b = _num(dp.get("to", 50), "end of the particle region", 0.0, 100.0) / 100.0
            if b - a < 0.05:
                raise ValueError("The particle region must span at least 5 % of the box edge (end above start)")
            out.update({"axis": axis, "from": a, "to": b})
            peak = vf / (b - a)
            if rve.get("film"):
                errors.append("A particle region is set in a periodic cube; in a thin film use a gradient or "
                              "clusters")
        elif mode == "gradient":
            r = _num(dp.get("ratio", 3), "loading ratio along the axis", 0.02, 50.0)
            out.update({"axis": axis, "ratio": r})
            peak = vf * 2.0 * max(r, 1.0) / (1.0 + r)
        else:
            n = int(_num(dp.get("n_clusters", 4), "number of clusters", 1, 64))
            fv = _num(dp.get("cluster_vol", 30), "box volume taken by the clusters", 2.0, 80.0) / 100.0
            sh = _num(dp.get("share", 45), "share of the particles in the clusters", 0.0, 100.0) / 100.0
            out.update({"n_clusters": n, "cluster_vol": fv, "share": sh})
            peak = vf * max(sh / fv, (1.0 - sh) / (1.0 - fv))
        out["peak_vf"] = peak
        # the densest random packing of these particles: spheres by their size distribution (Farr-Groot - a broad
        # distribution packs well above 64 vol%), any other shape about 64 vol%
        lim, what = 0.64, "no random packing exceeds about 64 vol%"
        try:
            sph = [ph for ph in phases if ph.get("shape") != G.NETWORK and float(ph.get("vf") or 0.0) > 0.0]
            if sph and all(ph.get("shape") == "sphere" for ph in sph):
                import numpy as np
                from .solvers.viscosity import rcp_farr_groot
                ds, ws = [], []
                for ph in sph:
                    d = float(ph["size_um"]["d"]) * G.sample_scales(4000, ph.get("dist"), np.random.default_rng(7))
                    ds.append(d)
                    ws.append(np.full(len(d), float(ph["vf"]) / (len(d) * float(np.mean(d ** 3)))))
                lim = float(rcp_farr_groot(np.concatenate(ds), np.concatenate(ws)))
                what = (f"no random packing of these spheres exceeds about {100 * lim:.0f} vol% (their random close "
                        f"packing, Farr-Groot)")
        except Exception:                                            # noqa: BLE001
            pass
        out["peak_limit"] = lim
        if peak > lim * (1.0 + 1e-3):
            errors.append(f"With this dispersion the particles would fill {100 * peak:.0f} vol% where they are "
                          f"densest; {what}. Lower the contrast or widen the region")
    except ValueError as e:
        errors.append(str(e))
    if rve.get("arrangement") in ("sheared", "pressed", "sintered"):
        errors.append(f"The arrangement after {dict(sheared='shear flow', pressed='compression', sintered='sintering')[rve['arrangement']]} "
                      f"starts from an even dispersion; set the dispersion to even")
    return out


def _size_distribution(dist, size_um, unit, where, particles=True):
    """(dist, size_um) of a phase. The generator draws size factors of the
    nominal size with a number mean of 1 (geometry.sample_scales), so the
    nominal size becomes the number mean of the distribution:

    log-normal, normal: the entered size is the number mean of the diameter
      and 'std' its standard deviation (number basis, the phase's length
      unit; a form of v5.3.0 and earlier gives 'cv', std / mean, instead);
      'd_min', 'd_max' cut the distribution (the phase's length unit), +-2
      standard deviations without them. The generator takes the coefficient
      of variation std / mean.
    table: a measured distribution - diameters 'd' (in 'unit', default µm)
      and values 'v' per channel or cumulative ('form'), by 'volume' or by
      'number' ('basis'); 'd_min', 'd_max' cut it. The nominal size becomes its
      number mean."""
    kind = dist.get("type")
    if not particles or kind not in ("lognormal", "normal", "table"):
        return {"type": "mono"}, size_um
    bound = lambda key, u: (G.to_um(_num(dist.get(key), f"{key.replace('_', ' ')} of the sizes of {where}", lo=1e-9), u)  # noqa: E731
                            if dist.get(key) not in (None, "") else None)
    if kind in ("lognormal", "normal"):
        d_um = float(size_um["d"])
        if dist.get("std") not in (None, ""):
            std_um = G.to_um(_num(dist.get("std"), f"standard deviation of the sizes of {where}", lo=0.0), unit)
        else:
            std_um = float(_num(dist.get("cv", 0.2), f"size coefficient of variation of {where}", 0.0)) * d_um
        cv = std_um / d_um if d_um > 0 else 0.0
        # a normal diameter beyond std = mean would be half below zero; a
        # log-normal one stays positive, but beyond twice the mean the few
        # largest particles set the whole RVE
        cv_max = 1.0 if kind == "normal" else 2.0
        if cv > cv_max + 1e-12:
            raise ValueError(f"{where}: a standard deviation of {std_um:.4g} µm exceeds "
                             f"{'the mean' if kind == 'normal' else 'twice the mean'} ({cv_max * d_um:.4g} µm)")
        out = {"type": kind, "cv": cv}
        lo, hi = bound("d_min", unit), bound("d_max", unit)
        if lo is not None and hi is not None and hi <= lo:
            raise ValueError(f"{where}: the upper bound of the sizes must exceed the lower bound")
        if (lo is not None or hi is not None) and cv > 0:
            if lo is not None:
                out.update(lo=lo / size_um["d"], d_min_um=lo)
            if hi is not None:
                out.update(hi=hi / size_um["d"], d_max_um=hi)
            g_lo, g_hi = G.scale_bounds(out)
            if g_hi <= g_lo * (1 + 1e-9):
                raise ValueError(f"{where}: no size lies between the bounds of the distribution")
            # the volume cut off by the bounds; the part below d_min may join the matrix (fines, 5.17.1)
            cs = G.cut_shares(out)
            out.update(vol_below=cs["vol_below"], vol_above=cs["vol_above"])
            if "fine_edges" in cs:
                out["fines"] = {"edges_um": [x * float(size_um["d"]) for x in cs["fine_edges"]], "w": cs["fine_w"]}
        return out, size_um
    tu = dist.get("unit", "um")
    if tu not in G.UNIT_TO_UM:
        raise ValueError(f"{where}: unknown length unit '{tu}' of the size distribution")
    d = [G.to_um(x, tu) for x in (dist.get("d") or [])]
    v = list(dist.get("v") or [])
    if len(d) != len(v):
        raise ValueError(f"{where}: the size distribution needs as many values as diameters")
    if len(d) > 2000:
        raise ValueError(f"{where}: the size distribution has more than 2000 rows")
    basis = "number" if dist.get("basis") == "number" else "volume"
    form = dist.get("form") if dist.get("form") in ("differential", "cumulative") else "auto"
    try:
        edges, pn, info = G.psd_bins(d, v, form, basis, bound("d_min", tu), bound("d_max", tu))
    except ValueError as e:
        raise ValueError(f"{where}: {e}") from None
    mean = G.table_moments(edges, pn)
    size_um = _rescale(size_um, mean)
    out = {"type": "table", "edges": [float(x) for x in edges / mean], "p": [float(x) for x in pn],
           "basis": basis, "form": info["form"], "d_mean_um": mean,
           "file": str(dist.get("file") or "")[:120],
           # the volume cut off below d_min and above d_max; the part below may join the matrix (fines, 5.17.1)
           "vol_below": info["vol_below"], "vol_above": info["vol_above"]}
    if "fine_edges" in info and bound("d_min", tu) is not None:
        out["fines"] = {"edges_um": info["fine_edges"], "w": info["fine_w"]}
    return out, size_um


def _fill_from_library(entry, lib):
    """A form may name a material by id only (presets, command line)."""
    if not isinstance(entry, dict) or entry.get("props") or not entry.get("material_id"):
        return
    m = lib.get(entry["material_id"])
    if m is None:
        raise ValueError(f"The material library contains no material '{entry['material_id']}'")
    entry["props"] = dict(m["props"])
    entry.setdefault("name", m["name"])


def _image_form(form):
    """A structure from an image (5.6.6): the form's matrix and phases from the image's classes - the class
    marked as the matrix, every other class a phase of shape 'image' with its share of the voxels - and the
    RVE from the image's grid. Returns the image's description for the pipeline (spec['image'])."""
    import os
    from . import image_input as IM
    im = form.get("image") or {}
    d = im.get("dir")
    if (not d or not os.path.isfile(os.path.join(d, IM.META_FILE))) and im.get("example"):
        # an example shipped with MPSim (a preset's image), read once into a cache of its own
        d = IM.example_dir(im["example"])
    if not d or not os.path.isfile(os.path.join(d, IM.META_FILE)):
        raise ValueError("Structure from an image: no image is loaded (Structure tab, Load TIFF)")
    meta = IM.load_meta(d)
    unit = im.get("unit", "um")
    if unit not in G.UNIT_TO_UM:
        raise ValueError(f"Structure from an image: unknown length unit '{unit}'")
    h = G.to_um(_num(im.get("voxel"), "voxel size of the image", lo=1e-9), unit)
    thr = None
    if im.get("thresholds") and meta["mode"] == "gray":
        thr = sorted(float(x) for x in im["thresholds"])[:IM.MAX_THRESHOLDS]
    classes = IM.classes_of(meta, thr)
    if classes is None:
        raise ValueError(f"Structure from an image: the image has {meta['n_values']:,} grey values - split them "
                         f"into classes by thresholds (Structure tab)")
    extrude = 0
    if meta.get("is_2d"):
        extrude = int(_num(im.get("extrude"), "voxels of the 2D image along z", 1, 4096))
    nx, ny, nz = meta["shape"]
    nz = extrude or nz
    given = {str(c.get("key")): c for c in im.get("classes") or []}
    phases, cls, mx = [], [], None
    for c in classes:
        g = given.get(str(c["key"])) or {}
        role = "matrix" if g.get("role") == "matrix" else "phase"
        entry = {"key": c["key"], "label": c["label"], "role": role}
        if role == "matrix":
            mx = mx or g
        elif not c["count"]:
            # a range or value no voxel holds (a threshold beyond the image's values): no phase
            entry["role"] = "empty"
        else:
            entry["phase"] = len(phases)
            phases.append({"name": g.get("name") or c["label"], "material_id": g.get("material_id") or "al2o3",
                           "props": g.get("props"), "shape": G.IMAGE, "size": {"d": h, "unit": "um"},
                           "dist": {"type": "mono"}, "fraction": {"value": min(100.0 * c["fraction"], 99.0), "basis": "vol"},
                           "r_int": g.get("r_int") or 0.0, "r_contact": 0.0})
        cls.append(entry)
    if mx is None:
        raise ValueError("Structure from an image: mark one class as the matrix (Structure tab)")
    form["matrix"] = {"name": mx.get("name") or "Matrix", "material_id": mx.get("material_id") or "epoxy",
                      "props": mx.get("props")}
    form["phases"] = phases
    form.pop("matrix_regions", None)
    form.pop("contact_rc", None)
    rv = form.setdefault("rve", {})
    rv.update(auto=False, L_um=nx * h, voxel_um=h, N=None, film=False, arrangement="random", n_seeds=1,
              realisations={"mode": "fixed"}, dispersion={"mode": "uniform"}, auto_enlarge=False, stat_enlarge=False)
    return {"dir": os.path.abspath(d), "id": meta.get("id"), "name": meta.get("name"), "h_um": h,
            "shape": [int(nx), int(ny), int(nz)], "mode": meta["mode"], "thresholds": thr, "extrude": extrude,
            "classes": cls}


def _particles_form(form):
    """A structure from a particle list (5.10.2): the form's phases from the list's phases - each with its shape,
    the mean proportions of its particles, the measured distribution of their size d and the content of their
    volumes in the box - and the RVE from the box and the voxel size. Returns the list's description for the
    pipeline (spec['particles_in'])."""
    import os
    from . import particle_input as PI
    pin = form.get("particles_in") or {}
    d = pin.get("dir")
    if (not d or not os.path.isfile(os.path.join(d, PI.META_FILE))) and pin.get("example"):
        d = PI.example_dir(pin["example"])
    if not d or not os.path.isfile(os.path.join(d, PI.META_FILE)):
        raise ValueError("Structure from a particle list: no list is loaded (Structure tab, Load CSV)")
    meta = PI.load_meta(d)
    unit = pin.get("unit", "um")
    if unit not in G.UNIT_TO_UM:
        raise ValueError(f"Structure from a particle list: unknown length unit '{unit}'")
    s = G.UNIT_TO_UM[unit]
    box = pin.get("box") or meta.get("box")
    if not box or len(box) != 3:
        raise ValueError("Structure from a particle list: the file gives no box - enter its edges x, y, z "
                         "(Structure tab)")
    box = [_num(v, "box edge of the particle list", lo=1e-12) * s for v in box]
    h0 = pin.get("voxel") or meta.get("voxel")
    if not h0:
        raise ValueError("Structure from a particle list: enter the voxel size (Structure tab)")
    h0 = _num(h0, "voxel size of the particle list", lo=1e-12) * s
    nx = max(2, int(round(box[0] / h0)))
    h = box[0] / nx                         # a whole number of voxels along x
    ny, nz = max(2, int(round(box[1] / h))), max(2, int(round(box[2] / h)))
    for ax, n_, b_ in (("y", ny, box[1]), ("z", nz, box[2])):
        if abs(n_ * h - b_) > 0.01 * b_ + 1e-9:
            raise ValueError(f"Structure from a particle list: the box {box[0]:.4g} × {box[1]:.4g} × {box[2]:.4g} µm "
                             f"is no whole number of voxels of {h:.4g} µm along {ax}; choose a voxel size that "
                             f"divides every edge")
    film = bool(meta.get("film"))
    if film and nx != ny:
        raise ValueError("Structure from a particle list: a film needs equal x and y edges")
    arrays = PI.load_list(d)
    given = {str(c.get("key")): c for c in pin.get("classes") or []}
    phases = []
    for i, ph in enumerate(meta["phases"]):
        g = given.get(str(ph["key"])) or {}
        size, table = PI.phase_sizes(arrays, i, s)
        vf = ph["volume"] * s ** 3 / (box[0] * box[1] * box[2])
        phases.append({"name": g.get("name") or ph["name"], "material_id": g.get("material_id") or "sio2",
                       "props": g.get("props"), "shape": ph["shape"] if ph["shape"] not in ("ellipsoid", "fibre", "fiber",
                                                                                         "capsule") else
                       {"ellipsoid": "spheroid", "fibre": "cylinder", "fiber": "cylinder",
                        "capsule": "spherocylinder"}[ph["shape"]],
                       "size": dict(size, unit="um"), "dist": table or {"type": "mono"},
                       "fraction": {"value": min(100.0 * vf, 99.0), "basis": "vol"},
                       "orientation": {"mode": "iso"}, "r_int": g.get("r_int") or 0.0,
                       "r_contact": g.get("r_contact") or 0.0, "rc_elec": g.get("rc_elec") or 0.0})
    form["phases"] = phases
    form.pop("matrix_regions", None)
    rv = form.setdefault("rve", {})
    rv.update(auto=False, L_um=nx * h, voxel_um=h, N=None, film=film, T_um=nz * h if film else None,
              arrangement="random", n_seeds=1, realisations={"mode": "fixed"}, dispersion={"mode": "uniform"},
              auto_enlarge=False, stat_enlarge=False)
    return {"dir": os.path.abspath(d), "id": meta.get("id"), "name": meta.get("name"), "h_um": h,
            "shape": [nx, ny, nz], "box_um": [nx * h, ny * h, nz * h], "film": film, "scale": s, "unit": unit,
            "n": int(meta["n"]), "format": meta.get("format"), "poly_meta": meta.get("poly_meta") or [],
            "keys": [ph["key"] for ph in meta["phases"]]}


def _contact_rule(opts, form):
    """options.particle_contacts (e_contacts accepted): "auto", "touching" or a number of contacts per particle 0-12.
    Not given: "touching" for an arrangement taken as it is - a periodic array, a particle list or an image (the
    contacts are those it has) - "auto" for a structure the generator packs."""
    v = opts.get("particle_contacts", opts.get("e_contacts"))
    if v is None or str(v).strip() == "":
        given = (form.get("source") in ("image", "particle_list")
                 or bool((form.get("rve") or {}).get("periodic_array")))
        return "touching" if given else "auto"
    t = str(v).strip().lower()
    if t in ("auto", "touching"):
        return t
    return _num(v, "contacts between particles per particle", 0, 12)


def normalize(form):
    form = copy.deepcopy(form or {})
    errors = []
    lib = M.library_by_id()
    image = None
    plist = None
    if form.get("source") == "image":
        try:
            image = _image_form(form)
        except ValueError as e:
            errors.append(str(e))
    elif form.get("source") == "particle_list":
        try:
            plist = _particles_form(form)
        except ValueError as e:
            errors.append(str(e))
    try:
        _fill_from_library(form.get("matrix"), lib)
        for mr in form.get("matrix_regions") or []:
            _fill_from_library(mr, lib)
        for ph in form.get("phases") or []:
            _fill_from_library(ph, lib)
            if (ph.get("shell") or {}).get("enabled"):
                _fill_from_library(ph["shell"], lib)
    except ValueError as e:
        errors.append(str(e))
    out = {"name": str(form.get("name") or "Unnamed case")[:120],
           "preview": bool(form.get("preview"))}

    # ---- matrix -----------------------------------------------------------
    mx = form.get("matrix") or {}
    try:
        mprops = M.clean_props(mx.get("props") or {}, where="Matrix")
    except ValueError as e:
        errors.append(str(e))
        mprops = None
    out["matrix"] = {"name": mx.get("name") or "Matrix", "material_id": mx.get("material_id"),
                     "props": mprops, "void": bool(mprops and mprops["E"] <= 0)}

    # ---- phases -----------------------------------------------------------
    phases = []
    for i, ph in enumerate(form.get("phases") or []):
        where = f"Phase {i+1} ({ph.get('name') or ph.get('material_name') or ''})"
        try:
            props = M.clean_props(ph.get("props") or {}, where=where)
            shape = ph.get("shape", "sphere")
            if shape == "helix":
                raise ValueError(f"{where}: the helix shape was removed in MPSim 5.6.6; a cylinder or a capsule with "
                                 f"their own length distribution describes a fibre")
            if shape not in SH.USER_SHAPES and shape not in G.NON_PARTICLE:
                raise ValueError(f"{where}: unknown shape '{shape}'")
            unit = (ph.get("size") or {}).get("unit", "um")
            if unit not in G.UNIT_TO_UM:
                raise ValueError(f"{where}: unknown length unit '{unit}'")
            sz = ph.get("size") or {}
            size_um = {"d": G.to_um(_num(sz.get("d"), f"size of {where}", lo=1e-9), unit)}
            if shape == "spheroid":
                size_um["aspect"] = _num(sz.get("aspect", 1.0), f"aspect ratio of {where}", 0.01, 100.0)
                # the second aspect ratio b/a (5.6.6; 1: a spheroid of revolution, as before)
                size_um["aspect_y"] = _num(sz.get("aspect_y", 1.0) or 1.0, f"second aspect ratio of {where}", 0.01, 100.0)
            if shape in ("cylinder", "spherocylinder"):
                size_um["length"] = G.to_um(_num(sz.get("length"), f"length of {where}", lo=1e-9), unit)
            if shape in ("cuboid", "superellipsoid"):
                size_um["ly"] = G.to_um(_num(sz.get("ly"), f"second edge of {where}", lo=1e-9), unit)
                size_um["lz"] = G.to_um(_num(sz.get("lz"), f"third edge of {where}", lo=1e-9), unit)
            if shape == "superellipsoid":
                size_um["n"] = _num(sz.get("n", 4.0), f"blockiness of {where}", 2.0, 40.0)
            if shape == "polyhedron":
                kind = sz.get("poly", "icosahedron")
                if kind not in SH.POLY_KINDS:
                    raise ValueError(f"{where}: unknown polyhedron '{kind}'")
                size_um["poly"] = kind
                size_um["n_vertices"] = int(_num(sz.get("n_vertices", 14), f"vertices of {where}", 5, 60))
                # 0: every grain its own shape (generate.phase_templates)
                size_um["variants"] = int(_num(sz.get("variants", 8), f"shape variants of {where}", 0, 20000))
            if shape not in G.NON_PARTICLE:
                SH.validate(shape, size_um)                  # raises on inconsistent sizes
            dist, size_um = _size_distribution(ph.get("dist") or {"type": "mono"}, size_um, unit, where,
                                               shape not in G.NON_PARTICLE)
            # the other dimensions with a size distribution of their own (5.6.6): each independent of d, its
            # entered value the number mean (a fibre's length, a spheroid's aspect ratios, a box's edges)
            dists = {}
            for key in SH.SECONDARY.get(shape, ()):
                dd = (ph.get("dists") or {}).get(key) or {}
                if dd.get("type") not in ("normal", "lognormal", "table"):
                    continue
                ratio = key in ("aspect", "aspect_y")
                lab = {"aspect": "aspect ratio c/a", "aspect_y": "aspect ratio b/a", "length": "length",
                       "ly": "second edge", "lz": "third edge"}[key]
                dn, nom = _size_distribution(dd, {"d": size_um[key]}, "um" if ratio else unit,
                                             f"{where}, its {lab}", True)
                if dn.get("type") in ("normal", "lognormal", "table"):
                    dists[key] = dn
                    size_um[key] = float(nom["d"])
            if dists and shape not in G.NON_PARTICLE:
                SH.validate(shape, size_um)
            basis = "volume" if ph.get("size_basis") == "volume" and shape not in G.NON_PARTICLE else "shape"
            fr = ph.get("fraction") or {}
            fraction = {"value": _num(fr.get("value"), f"content of {where}", 0.0, 99.0),
                        "basis": "wt" if fr.get("basis") == "wt" else "vol"}
            ori = ph.get("orientation") or {}
            mode = ori.get("mode", "iso")
            if mode not in ("iso", "x", "y", "z", "xy"):
                mode = "iso"
            orientation = {"mode": mode, "spread_deg": _num(ori.get("spread_deg", 0.0), f"orientation spread of {where}", 0.0, 90.0)}
            shell = None
            sh = ph.get("shell") or {}
            if sh.get("enabled"):
                shell = {"thickness_um": G.to_um(_num(sh.get("thickness"), f"shell thickness of {where}", lo=1e-9), unit),
                         "name": sh.get("name") or "shell",
                         "material_id": sh.get("material_id"),
                         "props": M.clean_props(sh.get("props") or {}, where=f"{where}, shell"),
                         # False: every particle gets the same wall. True: the wall is
                         # `thickness` at the nominal size and scales with each particle,
                         # so t/R - and with it the hollow fraction - is one number for
                         # the whole population, as in a density grade of glass bubbles.
                         "scale_with_size": bool(sh.get("scale_with_size"))}
            # interfacial thermal resistances [m^2 K/W] (Kapitza): filler-matrix and
            # filler-filler contact; typical 1e-9..1e-6
            r_int = _num(ph.get("r_int", 0.0) or 0.0, f"interfacial thermal resistance of {where}", 0.0, 1e-2)
            r_contact = _num(ph.get("r_contact", 0.0) or 0.0, f"contact resistance of {where}", 0.0, 1e-2)
            # electrical contact resistance of the faces where two particles touch [ohm m^2] (5.7.0): the
            # constriction and the film (oxide, binder) between the particles of a paste or an adhesive
            rc_elec = _num(ph.get("rc_elec", 0.0) or 0.0, f"electrical contact resistance of {where}", 0.0, 1.0)
            # stacked platelets (v5.2.1): each particle is a stack of this many
            # platelets bonded face to face along its own z axis (thickness)
            layers = int(round(_num(ph.get("stack_layers", 1) or 1, f"stacked layers of {where}", 1, 100)))
            if layers > 1 and shape not in ("spheroid", "cylinder", "cuboid", "superellipsoid"):
                raise ValueError(f"{where}: stacked layers need a platelet shape (spheroid, cylinder, cuboid or "
                                 f"superellipsoid - the stack lies along the particle's z axis)")
            section = _section(ph.get("section"), where)
            if section is not None and fraction["basis"] != "vol":
                raise ValueError(f"{where}: a filler placed in a section is given in vol % of its section")
            phases.append({
                "name": ph.get("name") or ph.get("material_name") or f"Phase {i+1}",
                "material_id": ph.get("material_id"),
                "props": props, "void": props["E"] <= 0,
                "shape": shape, "size_um": size_um, "size_unit": unit, "dist": dist,
                "dists": dists, "size_basis": basis,
                "fraction": fraction, "orientation": orientation,
                "overlap": bool(ph.get("overlap")) and shape not in G.NON_PARTICLE,
                "gap_frac": _num(ph.get("gap_frac", 0.0) or 0.0, f"minimum gap of {where}", 0.0, 1.0),
                "shell": shell, "r_int": r_int, "r_contact": r_contact, "rc_elec": rc_elec, "stack_layers": layers,
                # the sizes below d_min (5.17.1): "matrix" - a fine suspension in the resin between the coarse
                # particles (fines.py, two-scale), "spread" - drawn as the sizes above (up to 5.17.0)
                "fines_mode": "spread" if (ph.get("fines") or (ph.get("dist") or {}).get("fines")) == "spread"
                else "matrix",
                # a slab of the RVE the filler is confined to (None: the whole RVE);
                # its content is then the vol % of that slab
                "section": section,
            })
        except ValueError as e:
            errors.append(str(e))
    out["phases"] = phases

    # ---- further matrices, each in a slab of the RVE ------------------------
    mregs = []
    for k, mr in enumerate(form.get("matrix_regions") or []):
        where = f"Matrix region {k + 1} ({mr.get('name') or ''})"
        try:
            props = M.clean_props(mr.get("props") or {}, where=where)
            sec = _section(mr.get("section") or {"axis": "z", "from": 50, "to": 100}, where)
            if sec is None:
                raise ValueError(f"{where}: a matrix region needs a section (the main matrix fills the rest)")
            # the viscosity before cure (Pa s) for the arrangement after
            # compression; None: that of the main resin
            mu_pas = mr.get("mu_pas")
            mu_pas = (None if mu_pas in (None, "") else
                      _num(mu_pas, f"{where}: viscosity before cure", 1e-6, 1e8))
            mregs.append({"name": mr.get("name") or f"Matrix {k + 2}", "material_id": mr.get("material_id"),
                          "props": props, "void": props["E"] <= 0, "section": sec, "mu_pas": mu_pas})
        except ValueError as e:
            errors.append(str(e))
    out["matrix_regions"] = mregs
    errors += _section_rules(phases, mregs)

    # ---- contact resistance between two different fillers ----------------
    # {"i-j": R} for phase indices i < j. A pair not listed takes the mean of
    # the two fillers' own R_c (the diagonal), as before.
    rc = {}
    for key, v in (form.get("contact_rc") or {}).items():
        try:
            i, j = (int(x) for x in str(key).split("-"))
        except ValueError:
            continue
        if v in (None, "") or i == j or not (0 <= i < len(phases) and 0 <= j < len(phases)):
            continue
        try:
            rc[f"{min(i, j)}-{max(i, j)}"] = _num(v, f"contact resistance between {phases[i]['name']} and "
                                                     f"{phases[j]['name']}", 0.0, 1e-2)
        except ValueError as e:
            errors.append(str(e))
    out["contact_rc"] = rc

    # ---- fractions --------------------------------------------------------
    if mprops is not None and len(phases) == len(form.get("phases") or []):
        try:
            if mregs and any(ph["fraction"]["basis"] == "wt" for ph in phases):
                raise ValueError("With matrix regions the contents are given in vol % (a wt % would need one "
                                 "matrix density)")
            # a filler in a section: its vol % of the section, as a share of the RVE
            as_box = [dict(ph, fraction={"value": ph["fraction"]["value"] * _span(ph["section"]), "basis": "vol"})
                      if ph["section"] else ph for ph in phases]
            fr = M.resolve_fractions(mprops, as_box)
            for ph, v in zip(phases, fr["vf"]):
                ph["vf"] = v
            if mregs:
                fr = _matrix_region_shares(fr, mprops, phases, mregs)
            out["composition"] = fr
            # the sizes below d_min as part of the matrix (5.17.1, fines.py): the coarse particles are drawn at
            # their own content, the resin with the fines is the matrix; a matrix region keeps the old way
            fl = [] if mregs or out["matrix"].get("void") else [(ph, FN.phase_fines(ph)) for ph in phases]
            fl = [(ph, fi) for ph, fi in fl if fi is not None and ph["vf"] > 0]
            if fl:
                fines = []
                for ph, fi in fl:
                    ph["vf_total"] = ph["vf"]
                    fines.append((ph, fi, ph["vf"] * fi["share"]))
                    ph["vf"] = ph["vf"] * (1.0 - fi["share"])
                    ph["fines"] = dict(fi, vf=ph["vf_total"] * fi["share"])
                props, summ = FN.effective(mprops, fines, sum(ph["vf"] for ph in phases))
                if summ is not None:
                    out["matrix"]["props_resin"] = dict(mprops)
                    out["matrix"]["props"] = props
                    out["fines"] = summ
        except ValueError as e:
            errors.append(str(e))

    # ---- RVE --------------------------------------------------------------
    rv = form.get("rve") or {}
    out["rve"] = {
        "auto": bool(rv.get("auto", True)),
        "quality": rv.get("quality") if rv.get("quality") in ("fast", "standard", "accurate") else "standard",
        "L_um": _num(rv.get("L_um"), "RVE edge length", lo=1e-9, allow_none=True) if not rv.get("auto", True) else None,
        "voxel_um": _num(rv.get("voxel_um"), "voxel size", lo=1e-9, allow_none=True) if not rv.get("auto", True) else None,
        "N": int(_num(rv.get("N"), "grid size", 8, 2048, allow_none=True) or 0) or None if not rv.get("auto", True) else None,
        # an RVE entered by hand is used as entered unless enlarging it is asked for
        "auto_enlarge": bool(rv.get("auto_enlarge", False)),
        # one cell of a periodic array (an analytical benchmark: Rayleigh's spheres, a laminate, a channel): the
        # size, count and octant checks of a random RVE are shown as not applicable
        "periodic_array": bool(rv.get("periodic_array", False)),
        "n_seeds": int(_num(rv.get("n_seeds", 0) or 0, "number of realisations", 0, 10)),
        # realisations until the mean settles (a statistical RVE): smaller
        # volumes, as many realisations as the 95 % confidence interval of
        # the mean needs to fall below target_pct, between n_min and n_max
        # (Kanit et al. 2003); "fixed": n_seeds realisations
        "realisations": _realisations(rv.get("realisations")),
        "seed": int(_num(rv.get("seed", 1) or 1, "random seed", 0, 2**31 - 1)),
        "stat_enlarge": bool(rv.get("stat_enlarge", False)),
        # a thin film: x and y periodic, z the real thickness, every particle
        # wholly inside it (not cut by the faces, not wrapping through them)
        "film": bool(rv.get("film")),
        "T_um": (_num(rv.get("T_um"), "film thickness", lo=1e-9) if rv.get("film") else None),
        # matrix kept at each face of a film; None = one voxel, 0 = particles may touch the faces
        "skin_um": (_num(rv.get("skin_um"), "matrix skin at the faces", lo=0.0, allow_none=True)
                    if rv.get("film") else None),
        # how the particles are arranged: a random packing, or that packing
        # sheared in the resin by the particle dynamics (the arrangement a
        # dispensed or moulded compound keeps when it cures); a whole-number
        # strain, so that the sheared box is periodic again
        "arrangement": rv.get("arrangement") if rv.get("arrangement") in ("sheared", "pressed", "sintered") else "random",
        "shear_strain": int(round(_num(rv.get("shear_strain", 10) or 10, "strain of the shear flow", 1, 100))),
        # or compressed while the resin flows (solvers/compress.py): the
        # periodic RVE shortened along z by this share at a constant strain
        # rate (1/s), its sides free to expand ("xy"), x free and y held
        # ("x") or both held ("none": the pores take the volume); the steps
        # of the flow solve (empty: one per 3 % of strain)
        "press_compression": _num(rv.get("press_compression", 30) or 30, "compression", 1, 80),
        "press_rate": _num(rv.get("press_rate", 1.0) or 1.0, "rate of the compression", 1e-6, 1e6),
        "press_lateral": rv.get("press_lateral") if rv.get("press_lateral") in ("xy", "x", "none") else "xy",
        "press_steps": (int(round(_num(rv.get("press_steps"), "steps of the compression", 2, 200)))
                        if rv.get("press_steps") not in (None, "", 0) else None),
        # the cure during the compression (solvers/compress.Cure): the resins
        # with cure constants in their material cure at the mould temperature
        # and thicken towards their gel point; the press closes at the strain
        # rate, or ("stress") no faster than an axial stress allows
        "press_cure": bool(rv.get("press_cure")),
        # the same spheres also pressed by particle dynamics with lubrication films of their real width and
        # Coulomb friction (solvers/presscontact.py; the contact inputs of Viscosity - particle dynamics): its
        # axial stress beside the flow solve's. Spheres in one resin, no pores, no cure, a side free
        "press_contact": bool(rv.get("press_contact", True)),
        "press_mold_C": _num(rv.get("press_mold_C") if rv.get("press_mold_C") not in (None, "") else 175,
                             "mould temperature", -50, 400),
        "press_control": rv.get("press_control") if rv.get("press_control") in ("rate", "stress") else "rate",
        "press_stress_Pa": _num(rv.get("press_stress_Pa") if rv.get("press_stress_Pa") not in (None, "") else 100,
                                 "axial stress of the press", 1e-9, 1e9),
        "press_part_mm": _num(rv.get("press_part_mm") if rv.get("press_part_mm") not in (None, "") else 1.0,
                              "part thickness (heat exchange with the mould)", 0.0, 1000.0),
        "press_time_s": _num(rv.get("press_time_s") if rv.get("press_time_s") not in (None, "") else 600,
                             "longest time of the compression", 0.001, 1e6),
    }
    if out["rve"]["arrangement"] == "sintered":
        out["rve"].update(_sintered(rv, errors))
    out["rve"]["dispersion"] = _dispersion(rv.get("dispersion") or {}, phases, out["rve"], errors)

    # ---- analyses -----------------------------------------------------------
    an = form.get("analyses") or {}
    chosen = [k for k in ANALYSES if an.get(k)]
    opts = form.get("options") or {}
    emi = opts.get("emi") or {}
    ac = opts.get("acoustics") or {}
    rad = opts.get("radiation") or {}
    por = opts.get("porosimetry") or {}
    gas = opts.get("gas") or {}
    filt = opts.get("filtration") or {}
    vis = opts.get("viscosity") or {}
    vmod = vis.get("model") or {}
    uf = vis.get("underfill") or {}
    dem = vis.get("dem") or {}
    f_dmin = _num(filt.get("d_min_um", 0.01), "smallest particle diameter", 1e-4, 1e3)
    f_dmax = _num(filt.get("d_max_um", 5.0), "largest particle diameter", 1e-4, 1e3)
    f_n = int(_num(filt.get("n_sizes", 8), "number of particle sizes", 2, 24))
    if f_dmax <= f_dmin:
        errors.append("The largest particle diameter must exceed the smallest")
        f_dmax = f_dmin * 10.0
    f_ratio = (f_dmax / f_dmin) ** (1.0 / (f_n - 1)) if f_n > 1 else 1.0
    thickness = _num(opts.get("thickness_mm", emi.get("thickness_mm", 1.0)), "layer thickness", 1e-6, 1e4)
    fluid = por.get("fluid") if por.get("fluid") in (*FLUIDS, "custom") else "mercury"
    gamma0, theta0 = FLUIDS.get(fluid, FLUIDS["mercury"])
    # the via's thermal stress with the composite as the core needs its stiffness and expansion (5.8)
    vst = ((opts.get("via") or {}).get("stress") or {})
    if "via" in chosen and vst.get("on") and (vst.get("core") or "rve") == "rve" and "cte" not in chosen:
        chosen.append("cte")
    out["analyses"] = chosen
    out["options"] = {
        # z first: the fields, arrows, field lines and the resolution check
        # use the first direction, and through-thickness (z) is what a film or
        # a layer is most often asked for
        # z only unless more are asked for: one solve per property
        "directions": [d for d in "zxy" if d in (opts.get("directions") or "z")] or ["z"],
        # a run with the same geometry reuses the structure an earlier run
        # generated, and more analyses on the same inputs continue that run
        "reuse_runs": bool(opts.get("reuse_runs", True)),
        # a structure whose particle phases miss their loadings (the volume-fraction check fails): "continue"
        # (the default from 5.16.0) solves it as built and states the loading reached with every result; "stop"
        # ends the run before the solves with what was reached (the default from 5.9.0 to 5.15.0)
        "loading_short": "stop" if opts.get("loading_short") == "stop" else "continue",
        # every field also kept on the solver's grid (2 bytes per voxel), so
        # the viewer's sections and voxel volume show its full resolution
        "view_full_fields": bool(opts.get("view_full_fields", True)),
        # the figures of each analysis drawn by a background process as soon as
        # it finishes, shown in the browser while the run goes on
        "live_figures": bool(opts.get("live_figures", True)),
        "backend": opts.get("backend") if opts.get("backend") in ("puma", "puma_fv", "builtin") else "puma",
        "tol": _num(opts.get("tol", 1e-6), "solver tolerance", 1e-12, 1e-2),
        # conduction-type properties (k, sigma, eps_r, mu_r): "fv" solves them once
        # with the periodic finite-volume discretisation (default; on voxel grids
        # it came 2-3x closer to converged references than PuMA's finite
        # elements, guide 7.2), "fe" with PuMA's periodic finite elements
        # "tet" (5.9.0): linear finite elements on a tetrahedral mesh that follows the particles' exact surfaces
        # the voxel solvers are the default again since 5.15.0 (the FEM from 5.12.0 / 5.13.0 to 5.14.0): the FEM took
        # several times the time and memory, more than real cases could wait for; it stays one choice away
        "cond_method": opts.get("cond_method") if opts.get("cond_method") in ("fe", "tet", "fv") else "fv",
        # the contacts between particles on the tetrahedral FEM (5.13.0, solvers/contacts.py) - one network of the
        # structure for every property solved there: "auto" the contacts of a cured composite, Z = Z_max phi / phi_m
        # per particle (Bueche 1972, Janzen 1975; the network at Gurland's 1.5); "touching" the pairs the structure
        # has touching only (the default of an arrangement given as it is: a periodic array, a particle list, an
        # image); a number: that many contacts per particle. e_contacts: its name before the release
        "particle_contacts": _contact_rule(opts, form),
        # which particles form them: "conductive" the conductive fillers (metals, carbon), which flocculate in the
        # uncured resin - the case the model was derived and measured for; the others as drawn (default); "all" every
        # filler (a pressed or sintered powder)
        "contact_set": "all" if opts.get("contact_set") == "all" else "conductive",
        # the thermal conductivity (5.12.0): "tet" the body-fitted tetrahedral FEM at every content (default 5.12.0-5.14.0) - the
        # particles' true surfaces, the resin films between touching particles, the interface and contact
        # resistances on the true surfaces; "fv" / "fe" the voxel solvers (cond_method sets the other conduction
        # properties only). What the mesh cannot carry (an image, a network, coated particles, anisotropic
        # particles) is solved on the voxels, and the log says why.
        "thermal_method": opts.get("thermal_method") if opts.get("thermal_method") in ("tet", "fv", "fe") else "fv",
        # elasticity and thermal expansion: "fans" voxel finite elements with an
        # FFT-preconditioned CG (default: PuMA's elements, iterations independent
        # of the grid), "puma" PuMA's own solve (MINRES; its isotropic material
        # doubles the shear modulus inside the solve, see solvers/fans.py),
        # "fft" the Moulinec-Suquet spectral scheme
        # "tet" (5.10.0): linear elements on the body-fitted tetrahedral mesh (solvers/tetelast.py)
        "elastic_method": opts.get("elastic_method") if opts.get("elastic_method") in ("fans", "puma", "fft", "tet") else "fans",
        # the body-fitted mesh of the "tet" methods: "lattice" one node per voxel corner everywhere; "graded" an
        # octree whose cells follow the particles' sizes (solvers/tetmesh.py) - cells across the smallest dimension
        # of a particle (tet_res), halvings of the voxel for the finest cell ("auto": as many as the finest
        # particle needs, three at most), further levels where two particles meet (tet_contact)
        # "auto" (default, 5.15.0): the graded octree where it has a quarter fewer tetrahedra than the lattice or
        # better (counted before the mesh is made), the lattice otherwise - with the finest cell the voxel, so it is
        # never finer than the lattice; tet_res "auto": the cells across a particle of the accuracy level
        # (Fast 6, Standard 10, Accurate 14 - the voxels the level puts across the smallest particle)
        "fv_solver": opts.get("fv_solver") if opts.get("fv_solver") in ("auto", "builtin", "amrex") else "auto",
        "tet_mesh": opts.get("tet_mesh") if opts.get("tet_mesh") in ("graded", "lattice") else "auto",
        "tet_res": ("auto" if str(opts.get("tet_res", "auto")).strip() in ("", "auto") else
                    _num(opts.get("tet_res"), "cells across a particle (graded mesh)", 2, 16)),
        "tet_refine": (int(opts["tet_refine"]) if str(opts.get("tet_refine", "auto")).strip() in ("0", "1", "2", "3", "4")
                       else "auto"),
        "tet_contact": int(_num(opts.get("tet_contact", 0), "levels at a contact (graded mesh)", 0, 3)),
        # bonded contacts on the tetrahedral mesh: two particles are joined where their surfaces are closer than
        # the gap that two touching spheres of their sizes have at tet_neck x the smaller radius from the contact -
        # a neck of that radius where they touch (0: particles meet at points with matrix around them, a filler
        # wetted by its resin; 0.1-0.3: sintered or pressed contacts; fitted to a measurement where one exists)
        "tet_neck": float(_num(opts.get("tet_neck", 0), "neck of a bonded contact / particle radius", 0, 0.9)),
        # the neck by the pair's size (sintering, 5.10.3): tet_neck at the radius tet_neck_ref_um of the smaller
        # particle, neck x (r / r_ref)^-tet_neck_exp elsewhere (2/3 grain-boundary, 4/7 surface diffusion); 0 = off
        "tet_neck_ref_um": float(_num(opts.get("tet_neck_ref_um", 0), "radius at which the neck is tet_neck (um)", 0, 1e4)),
        # where the necks' material comes from (5.18.2): "keep" - their particles, so that the content stays as entered
        # (a sintered part held by its walls, a compound); "add" - on top of them (a powder free to shrink)
        "tet_neck_volume": "add" if opts.get("tet_neck_volume") == "add" else "keep",
        "tet_neck_exp": float(_num(opts.get("tet_neck_exp", 2.0 / 3.0), "exponent of the neck's size law", 0, 2)),
        # overlapping particles on the tetrahedral mesh: "separate" (default, 5.12.0) met as touching particles -
        # their films widened by the overlap depth, so an overlap is geometry only and the contact conducts and holds
        # as a contact (tetfem._separate_overlaps); "merged" one solid where they overlap (a neck of the overlap's
        # size: a sintered contact, whose neck is better given by tet_neck)
        "tet_overlap": "merged" if opts.get("tet_overlap") == "merged" else "separate",
        # the thinnest resin film between two particles on the tetrahedral mesh, nm: "auto" from the surfaces
        # (pipeline.film_t0: the roughness, a bound layer, the closest approach - the particle-dynamics surface
        # values - and the size of the finest particles), or a value
        "tet_film_nm": ("auto" if str(opts.get("tet_film_nm", "auto")).strip().lower() in ("", "auto", "none")
                        else _num(opts.get("tet_film_nm"), "thinnest resin film between particles (nm)", 0.01, 1e4)),
        # elasticity and CTE also with the regions that have a glass transition
        # in their rubbery state (E above Tg, alpha2): the alpha2 of an EMC
        "above_tg": bool(opts.get("above_tg", False)),
        "mechtest": _mechtest(opts.get("mechtest") or {}, out["rve"], errors),
        "thermomech": _thermomech(opts.get("thermomech") or {}, errors),
        "joule": _joule(opts.get("joule") or {}, errors),
        "cure": _cure(opts.get("cure") or {}, errors),
        "via": _via(opts.get("via") or {}, errors),
        # moisture: plate thickness and exposure for the uptake curve
        "moisture": {"thickness_mm": _num((opts.get("moisture") or {}).get("thickness_mm", 1.0), "moisture plate thickness", 1e-4, 1e3),
                     "hours": _num((opts.get("moisture") or {}).get("hours", 168.0), "moisture exposure time", 0.0, 1e6),
                     "sides": "one" if (opts.get("moisture") or {}).get("sides") == "one" else "both"},
        # solve every conduction problem a second time with the other method and
        # report the difference (a discretisation check; doubles the cost)
        "crosscheck": bool(opts.get("crosscheck")) and opts.get("crosscheck") != "off",
        # re-solve the conduction-type properties (first direction) on the same
        # particles drawn 1.5x finer - only when asked for ("on" or true); the
        # "auto" of 5.4 and earlier (whenever particles touched) is "off"
        "resolution_check": "on" if opts.get("resolution_check") in ("on", True) else "off",
        "delta_T": _num(opts.get("delta_T", 100.0), "temperature change ΔT", -1000.0, 1000.0),
        # thermal-stress maps: "constrained" holds the RVE at zero mean strain,
        # "free" lets it expand by alpha* dT so only the phase mismatch remains
        "thermal_bc": "free" if opts.get("thermal_bc") == "free" else "constrained",
        # touching particles: "keep" (default) lets them touch where the
        # packing puts them, never overlapping - the usual state of a filled
        # compound; "apart" moves them so that their surfaces stay
        # particle_gap_vox voxels apart wherever the loading allows;
        # "separate" trims touching voxels to matrix as v3 did
        **_contacts(opts),
        "overlap_steps": _overlap_steps(opts),
        # independent solves (properties x directions, elastic load cases) side
        # by side on the run's cores; "off" solves them one after another
        "parallel_solves": "off" if opts.get("parallel_solves") == "off" else "auto",
        # the clump relaxation of the structure generation on an NVIDIA GPU where one answers and passes its
        # check (5.16.0, gpu_pack); "off" keeps it on the CPU
        "gen_gpu": "off" if opts.get("gen_gpu") == "off" else "auto",
        "thickness_mm": thickness,
        "temperature_K": _num(opts.get("temperature_K", 298.15), "temperature", 1.0, 5000.0),
        "knudsen": bool(opts.get("knudsen", False)),
        "gas": {"molar_mass_g_mol": _num(gas.get("molar_mass_g_mol", 28.97), "gas molar mass", 1.0, 1000.0),
                "viscosity_Pa_s": _num(gas.get("viscosity_Pa_s", 1.81e-5), "gas viscosity", 1e-7, 1.0),
                "diffusivity_m2_s": _num(gas.get("diffusivity_m2_s", 2.0e-5), "molecular diffusivity", 1e-12, 1.0),
                "pressure_Pa": _num(gas.get("pressure_Pa", 101325.0), "gas pressure", 1e-3, 1e8),
                "molecule_diameter_nm": _num(gas.get("molecule_diameter_nm", 0.37), "molecule diameter", 0.05, 5.0),
                "density_kg_m3": _num(gas.get("density_kg_m3", 1.204), "gas density", 1e-6, 2e4),
                "sound_speed_m_s": _num(gas.get("sound_speed_m_s", 343.2), "speed of sound", 1.0, 1e5),
                "gamma": _num(gas.get("gamma", 1.4), "ratio of specific heats", 1.0, 2.0),
                "prandtl": _num(gas.get("prandtl", 0.71), "Prandtl number", 0.01, 100.0)},
        "emi": {"thickness_mm": _num(emi.get("thickness_mm", thickness), "EMI layer thickness", 1e-6, 1e4),
                "f_min_hz": _num(emi.get("f_min_hz", 1e6), "minimum frequency", 1.0, 1e13),
                "f_max_hz": _num(emi.get("f_max_hz", 1e10), "maximum frequency", 1.0, 1e13),
                # "complex": the RVE solved with sigma + j w eps at n_freq
                # frequencies (default); "static": DC sigma and static eps
                # solved apart and combined (v1-v3)
                "method": emi.get("method") if emi.get("method") in ("complex", "static") else "complex",
                "n_freq": int(_num(emi.get("n_freq", 10), "number of EMI frequencies", 2, 40)),
                # a full-wave run of the RVE slab - Maxwell's equations on the
                # voxels, no homogenisation - against the homogenised slab
                # (10-100 GHz). On by default (user, 2026-10-07): a
                # shielding analysis is expected to include the wave
                # simulation
                "fullwave": bool(emi.get("fullwave", True)),
                # by the built-in solver (GPU or all cores of the CPU), or by
                # openEMS where it is installed
                "fullwave_engine": "openems" if emi.get("fullwave_engine") == "openems" else "builtin"},
        "acoustics": {"thickness_mm": _num(ac.get("thickness_mm", 20.0), "absorber thickness", 1e-3, 1e4),
                      "f_min_hz": _num(ac.get("f_min_hz", 100.0), "minimum acoustic frequency", 1.0, 1e6),
                      "f_max_hz": _num(ac.get("f_max_hz", 10000.0), "maximum acoustic frequency", 1.0, 1e6)},
        "radiation": {"temperature_K": _num(rad.get("temperature_K", 1000.0), "radiation temperature", 1.0, 5000.0),
                      "refractive_index": _num(rad.get("refractive_index", 1.0), "refractive index", 1.0, 10.0),
                      "sources": int(_num(rad.get("sources", 200), "number of ray sources", 10, 5000)),
                      "rays": int(_num(rad.get("rays", 500), "rays per source", 10, 20000))},
        "filtration": {"face_velocity_m_s": _num(filt.get("face_velocity_m_s", 0.05), "filtration face velocity", 1e-5, 100.0),
                       "n_particles": int(_num(filt.get("n_particles", 2000), "number of tracked particles", 20, 100000)),
                       "particle_density_kg_m3": _num(filt.get("particle_density_kg_m3", 1000.0), "particle density", 1.0, 3e4),
                       "d_min_um": f_dmin, "d_max_um": f_dmax, "n_sizes": f_n,
                       "diameters_um": [f_dmin * f_ratio ** i for i in range(f_n)]},
        "porosimetry": {"fluid": fluid,
                        "surface_tension_N_m": _num(por.get("surface_tension_N_m", gamma0) if fluid == "custom" else gamma0,
                                                    "surface tension", 1e-4, 10.0),
                        "contact_angle_deg": _num(por.get("contact_angle_deg", theta0) if fluid == "custom" else theta0,
                                                  "contact angle", 0.0, 180.0),
                        "steps": int(_num(por.get("steps", 40), "number of pressure steps", 5, 200))},
        "contrast_cap": _num(opts.get("contrast_cap", 1e6), "property contrast limit", 10.0, 1e9),
        # the matrix as the uncured liquid resin, the fillers rigid
        "viscosity": {
            "model": {"type": vmod.get("type") if vmod.get("type") in ("newtonian", "power", "carreau", "cross") else "newtonian",
                      "mu": _num(vmod.get("mu", 1.0), "resin viscosity", 1e-6, 1e8),
                      "K": _num(vmod.get("K", 1.0), "power-law consistency", 1e-6, 1e8),
                      "n": _num(vmod.get("n", 0.7), "flow index", 0.05, 2.0),
                      "mu0": _num(vmod.get("mu0", 1.0), "zero-shear viscosity", 1e-6, 1e8),
                      "mu_inf": _num(vmod.get("mu_inf", 0.0), "infinite-shear viscosity", 0.0, 1e8),
                      "lam": _num(vmod.get("lam", 1.0), "time constant", 1e-9, 1e6)},
            "yield_Pa": _num(vis.get("yield_Pa", 0.0), "resin yield stress", 0.0, 1e6),
            "gd_min": _num(vis.get("gd_min", 0.01), "lowest shear rate", 1e-6, 1e6),
            # the RVE flow solve also where the particle dynamics gives the
            # answer: its 3D resin flow, at the same time as the particle
            # dynamics when that runs on a GPU (off: skipped there)
            "rve_with_dem": bool(vis.get("rve_with_dem", False)),
            "gd_max": _num(vis.get("gd_max", 1000.0), "highest shear rate", 1e-5, 1e7),
            "gd_ref": _num(vis.get("gd_ref", 10.0), "reference shear rate", 1e-6, 1e7),
            # maximum packing fraction phi_m: auto = Farr-Groot for spheres of
            # any size distribution, the jammed packing of the particles
            # otherwise; or one of them, or a number entered by the user
            "phi_m_mode": vis.get("phi_m_mode") if vis.get("phi_m_mode") in ("auto", "farr_groot", "jamming", "manual") else "auto",
            # frictional particles jam in shear below the random close packing
            "friction": vis.get("friction") if vis.get("friction") in ("none", "frictional") else "none",
            "phi_m": _num(vis.get("phi_m", 0.64), "maximum packing fraction", 0.2, 0.99),
            # intrinsic viscosity of non-spherical fillers from a dilute RVE
            "dilute_rve": bool(vis.get("dilute_rve", True)),
            "density_resin": _num(vis.get("density_resin", 1150.0), "resin density", 100.0, 3e4),
            "settle_min": _num(vis.get("settle_min", 60.0), "settling time", 0.0, 1e6),
            # particle dynamics (solvers/suspension.py): every filler particle
            # moving, turning and colliding in the sheared resin - the best
            # estimate for spheres where the voxel flow solve cannot resolve
            # the films between them, and the source of the particle-size
            # effect (roughness and van der Waals are lengths). 0 reproduces
            # Krieger-Dougherty with phi_m 0.64 (11.8 against 11.4 at 50 vol%).
            # The measured law of non-Brownian spheres (Boyer et al. 2011, eq. 8:
            # 7.39 / 31.9 / 145 at 40 / 50 / 55 vol%) is followed by no single
            # coefficient: 0.25 gives 6.1 / 22.9 / 104, 0.5 6.4 / 30.3 / 409
            # (earlier versions compared with 20.7 / 103, the law without its
            # (mu2 - mu1) term). Fit it to a measured viscosity where there is one.
            "dem": {"on": bool(dem.get("on", True)),
                    "n": int(_num(dem.get("n", 500), "number of particles", 50, 10_000_000)),
                    "strain": _num(dem.get("strain", 10.0), "sheared strain", 1.0, 100.0),
                    "roughness_nm": _num(dem.get("roughness_nm", 5.0), "surface roughness", 0.01, 1e4),
                    "hmin_nm": _num(dem.get("hmin_nm", 1.0), "closest approach of the surfaces", 0.1, 1e3),
                    "mu_f": _num(dem.get("mu_f", 0.25), "friction coefficient", 0.0, 2.0),
                    # surface chemistry that bulk data cannot give - fitted to a
                    # measured viscosity (0: none): a resin layer bound to the
                    # surface, and the work of adhesion of touching surfaces
                    "bound_nm": _num(dem.get("bound_nm", 0.0), "bound resin layer", 0.0, 1e4),
                    "adhesion_mJ_m2": _num(dem.get("adhesion_mJ_m2", 0.0), "work of adhesion", 0.0, 1e4),
                    # further shear rates for the flow curve (0: only the reference
                    # rate); skipped where the attraction is negligible
                    "rates": int(_num(dem.get("rates", 4), "shear rates of the flow curve", 0, 12)),
                    # a structure read from an image or a particle list: the particle dynamics starts from its
                    # particles where they are (spheres of their volume-equivalent sizes in its box) instead of
                    # packing spheres of the same sizes anew (5.10.2)
                    "from_structure": bool(dem.get("from_structure", True)),
                    "hamaker_J": (None if dem.get("hamaker_J") in (None, "", "auto") else
                                  _num(dem.get("hamaker_J"), "Hamaker constant", 0.0, 1e-17)),
                    "backend": dem.get("backend") if dem.get("backend") in ("auto", "cpu", "cuda") else "auto"},
            "underfill": {"gap_um": _num(uf.get("gap_um", 50.0), "underfill gap", 0.1, 1e5),
                          "length_mm": _num(uf.get("length_mm", 10.0), "underfill flow length", 1e-3, 1e4),
                          "gamma_mN_m": _num(uf.get("gamma_mN_m", 35.0), "surface tension", 0.1, 1000.0),
                          "theta_deg": _num(uf.get("theta_deg", 30.0), "contact angle", 0.0, 89.9)},
        },
    }
    if out["options"]["emi"]["f_max_hz"] <= out["options"]["emi"]["f_min_hz"]:
        errors.append("The maximum EMI frequency must exceed the minimum frequency")
    if out["options"]["acoustics"]["f_max_hz"] <= out["options"]["acoustics"]["f_min_hz"]:
        errors.append("The maximum acoustic frequency must exceed the minimum frequency")
    if abs(out["options"]["porosimetry"]["contact_angle_deg"] - 90.0) < 1e-6:
        errors.append("A contact angle of 90° gives no capillary pressure; porosimetry needs another angle")
    if not chosen and not out["preview"]:
        errors.append("At least one analysis must be selected")
    if out["preview"]:
        chosen = []
        out["analyses"] = []
    pores = [p for p in phases if p["void"]]
    need_pores = sorted(PORE_ANALYSES & set(chosen))
    if need_pores and not pores and not out["matrix"]["void"]:
        errors.append("The analyses " + ", ".join(ANALYSES[k][0] for k in need_pores)
                      + " require a pore (void) phase")
    if "grains" in chosen and not any(p["shape"] != G.NETWORK for p in phases):
        errors.append("Grain analysis requires at least one particle phase")
    if image is not None and "viscosity" in chosen and not any(not p["void"] for p in phases):
        # an image's viscosity: its filler particles are separated and sheared as spheres of their measured sizes
        errors.append(f"{ANALYSES['viscosity'][0]} needs a filler: the image has no solid class besides its matrix")
    if "moisture" in chosen:
        mp_ = out["matrix"]["props"]
        if not out["matrix"]["void"] and not (mp_.get("D_w") and mp_.get("c_sat")):
            errors.append("The moisture analysis needs the matrix's moisture diffusivity D_w and saturated uptake c_sat "
                          "(Material tab, optional properties)")
    film_only = sorted(FILM_ANALYSES & set(chosen))
    if film_only and not out["rve"]["film"]:
        errors.append(", ".join(ANALYSES[k][0] for k in film_only) + " solve a thin film between its two faces: "
                      "tick 'Thin film' in the Domain tab and give its thickness")
    if "joule" in chosen:
        sig_ = [out["matrix"]["props"].get("sigma") or 0.0] + [p["props"].get("sigma") or 0.0 for p in phases if p["vf"] > 0]
        if max(sig_) <= 1e-6:
            errors.append("Joule heating needs a conducting material (electrical conductivity above 1e-6 S/m)")
    if out["options"]["above_tg"] and "cte" in chosen:
        if not any(t.get("E_r") and t.get("alpha2") for t in [out["matrix"]["props"]] + [p["props"] for p in phases]):
            errors.append("Elasticity above Tg needs E above Tg and the CTE above Tg of at least one material "
                          "(Material tab, optional properties)")
    if any(ph["section"] for ph in phases) or mregs:
        if out["rve"]["film"]:
            errors.append("Sections are slabs of a periodic cube; a thin film is not divided into sections in this "
                          "version")
        if out["rve"]["arrangement"] == "sheared":
            errors.append("Sections are not combined with the arrangement after shear flow")
        if (out["rve"].get("dispersion") or {}).get("mode", "uniform") != "uniform":
            errors.append("Sections place the fillers themselves; they are not combined with an uneven dispersion "
                          "(Domain tab)")
        if "viscosity" in chosen:
            errors.append("Viscosity takes one resin with an even suspension; it is not computed for sections or "
                          "matrix regions")
    if out["rve"]["arrangement"] == "pressed":
        solid_ = [p for p in phases if p["shape"] != G.NETWORK and p["vf"] > 0 and not p["void"]]
        what = "The arrangement after compression"
        if out["rve"]["film"]:
            errors.append(f"{what} compresses a periodic cube into a periodic box; leave the thin film off")
        if out["matrix"]["void"]:
            errors.append(f"{what} needs a liquid matrix (the resin); the matrix here is a gas")
        if any(p["shape"] != "sphere" for p in solid_):
            errors.append(f"{what} moves solid fillers as rigid spheres; "
                          + ", ".join(p["name"] for p in solid_ if p["shape"] != "sphere") + " are not spheres "
                          "(pores of any shape flow with the resin)")
        if any(p["shape"] == G.NETWORK and p["vf"] > 0 for p in phases):
            errors.append(f"{what} is made of particles and pores; a network phase cannot flow")
        if any(p.get("shell") or p.get("overlap") for p in solid_):
            errors.append(f"{what} needs solid spheres apart from each other (no shells or permitted overlap)")
        pore_vf = sum(p["vf"] for p in phases if p["void"] and p["vf"] > 0)
        if out["rve"]["press_lateral"] == "none" and pore_vf <= out["rve"]["press_compression"] / 100.0:
            errors.append(f"{what} with both sides held needs room: the volume lost "
                          f"({out['rve']['press_compression']:g} % of the RVE) must come from pores, and the structure "
                          f"has {100 * pore_vf:.3g} vol% - add pores (Structure tab) or let a side expand")
        if out["rve"]["n_seeds"] > 1 or out["rve"]["realisations"]["mode"] == "settle":
            errors.append(f"{what} makes one realisation (set the realisations to 1, a fixed number)")
        if "viscosity" in chosen:
            errors.append("Viscosity is that of the uncured compound: run it with the random arrangement, not on "
                          "the pressed film")
    if out["rve"]["arrangement"] == "sintered":
        from .solvers import sinter as SI
        parts_ = [p for p in phases if p["vf"] > 0]
        what = "The arrangement after sintering"
        if out["rve"]["film"]:
            errors.append(f"{what} is made in a periodic cube; for a film on a substrate choose 'shrinks along z only' there and "
                          "leave the thin film off")
        if not parts_:
            errors.append(f"{what} needs particles")
        if any(p["shape"] != "sphere" for p in parts_):
            errors.append(f"{what} is made for spheres; " + ", ".join(p["name"] for p in parts_ if p["shape"] != "sphere")
                          + " are not spheres")
        if any(p.get("shell") or p["void"] or p.get("overlap") for p in parts_):
            errors.append(f"{what} needs solid spheres (no shells, pores or permitted overlap); the pores are what the liquid leaves")
        none = [p for p in parts_ if all(p["props"].get(k) in (None, "") for k in SI.NEEDED)]
        for p in parts_:
            miss = [M.OPTIONAL_META[k][0].replace("sintering: ", "") for k in SI.NEEDED if p["props"].get(k) in (None, "")]
            # beside a material that sinters, one without any constant is an inert inclusion
            if miss and not p["void"] and (p not in none or len(none) == len(parts_)):
                errors.append(f"{p['name']} has no sintering constants (Material tab, Sintering): " + ", ".join(miss)
                              + " - copper and alumina carry published ones; for other materials enter values from the literature or fitted ones")
        if "viscosity" in chosen:
            errors.append("Viscosity is that of the paste before it dries: run it with the random arrangement")
        if image is not None or plist is not None:
            errors.append(f"{what} starts from a generated packing, not from an image or a particle list")
        if out["rve"]["sint_solver"] == "fem":
            # the necks are the contacts: pairs without one stay apart
            out["options"].update(cond_method="tet", thermal_method="tet", elastic_method="tet", particle_contacts=0, tet_overlap="separate")
        else:
            # on the voxels the two halves of a neck meet at a face two particles share: no films there
            out["options"].update(particle_contacts="touching", tet_overlap="merged")
    if "cure" in chosen:
        from .solvers import curing as CU
        if CU.kinetics(out["matrix"].get("props_resin") or out["matrix"]["props"]) is None:
            errors.append("Curing needs the cure constants of the matrix (Material tab, Cure): E2, log10 A2, m and n; Epoxy carries a "
                          "published set")
    if out["rve"]["arrangement"] == "sheared":
        parts_ = [p for p in phases if p["shape"] != G.NETWORK and p["vf"] > 0]
        if out["rve"]["film"]:
            errors.append("The arrangement after shear flow is made in a periodic cube, not in a thin film")
        if out["matrix"]["void"]:
            errors.append("The arrangement after shear flow needs a liquid matrix (the resin); the matrix here is a gas")
        if not parts_:
            errors.append("The arrangement after shear flow needs particles")
        if any(p["shape"] != "sphere" for p in parts_):
            errors.append("The arrangement after shear flow is made for spheres; "
                          + ", ".join(p["name"] for p in parts_ if p["shape"] != "sphere") + " are not spheres")
        if any(p["shape"] == G.NETWORK and p["vf"] > 0 for p in phases):
            errors.append("The arrangement after shear flow is made of particles; a network phase cannot flow")
        if any(p.get("shell") or p["void"] or p.get("overlap") for p in parts_):
            errors.append("The arrangement after shear flow needs solid spheres apart from each other "
                          "(no shells, pores or permitted overlap)")
    if "viscosity" in chosen:
        if out["matrix"]["void"]:
            errors.append("Viscosity needs a liquid matrix (the resin); the matrix here is a gas")
        if any(p["shape"] == G.NETWORK and not p["void"] for p in phases):
            errors.append("Viscosity treats the fillers as particles in a liquid; a solid network phase is not a suspension")
        if out["options"]["viscosity"]["gd_max"] <= out["options"]["viscosity"]["gd_min"]:
            errors.append("The highest shear rate must exceed the lowest one")

    if image is not None:
        image["phase_list"] = [{"name": ph["name"], "vf": float(ph.get("vf") or 0.0)} for ph in phases]
        out["image"] = image
        # the plan takes the image's grid (rve.plan)
        out["rve"]["image"] = {"shape": image["shape"], "h_um": image["h_um"], "name": image["name"]}
    if plist is not None:
        out["particles_in"] = plist
        # the plan takes the list's grid as an image's (rve.plan), with a film's walls
        out["rve"]["image"] = {"shape": plist["shape"], "h_um": plist["h_um"], "name": plist["name"],
                               "film": plist["film"], "kind": "particles", "n": plist["n"]}
    if errors:
        raise ValueError("\n".join(errors))
    out["labels"] = label_table(out)
    return out


def label_table(spec):
    """Region list; index in the list is the label value in the voxel map."""
    table = [{"kind": "matrix", "phase": None, "name": spec["matrix"]["name"],
              "material_id": spec["matrix"].get("material_id"), "props": dict(spec["matrix"]["props"])}]
    for i, ph in enumerate(spec["phases"]):
        table.append({"kind": "core", "phase": i, "name": ph["name"], "material_id": ph.get("material_id"),
                      "props": dict(ph["props"])})
    for i, ph in enumerate(spec["phases"]):
        if ph["shell"]:
            table.append({"kind": "shell", "phase": i, "name": f"{ph['name']} · {ph['shell']['name']}",
                          "material_id": ph["shell"].get("material_id"), "props": dict(ph["shell"]["props"])})
    for k, mr in enumerate(spec.get("matrix_regions") or []):
        table.append({"kind": "matrix", "phase": None, "region": k, "name": mr["name"],
                      "material_id": mr.get("material_id"), "props": dict(mr["props"]), "section": mr["section"]})
    return table


def label_values(table, key):
    return [float(t["props"][key]) for t in table]


# ---- sections: a slab of the RVE ---------------------------------------------
def _section(sec, where):
    """{"axis", "from", "to"} in % of the edge -> {"axis", "from", "to"} as
    fractions of it, or None for the whole RVE."""
    if not sec or sec.get("mode", "section") == "whole":
        return None
    ax = sec.get("axis", "z")
    if ax not in ("x", "y", "z"):
        raise ValueError(f"{where}: the section's axis is x, y or z")
    a = _num(sec.get("from", 0.0), f"start of the section of {where}", 0.0, 100.0) / 100.0
    b = _num(sec.get("to", 100.0), f"end of the section of {where}", 0.0, 100.0) / 100.0
    if b - a < 0.02:
        raise ValueError(f"{where}: the section must end after it starts (at least 2 % of the edge)")
    if a <= 0.0 and b >= 1.0:
        return None
    return {"axis": ax, "from": a, "to": b}


def _span(sec):
    return 1.0 if not sec else float(sec["to"]) - float(sec["from"])


def _overlap(a, b):
    return max(0.0, min(a["to"], b["to"]) - max(a["from"], b["from"]))


def _section_rules(phases, mregs):
    """What sections can do in this version: slabs along one axis; fillers in
    sections or none of them in one, the sections of different fillers
    either equal or apart; matrix regions apart."""
    errs = []
    secs = [ph["section"] for ph in phases if ph["section"]] + [m["section"] for m in mregs]
    if not secs:
        return errs
    if len({s_["axis"] for s_ in secs}) > 1:
        errs.append("Sections are slabs along one axis: every filler section and matrix region of a structure "
                    "uses the same axis")
    parts = [ph for ph in phases if ph["shape"] != G.NETWORK]
    if any(ph["section"] for ph in phases if ph["shape"] == G.NETWORK):
        errs.append("A network phase fills the whole RVE; it cannot be placed in a section")
    elif any(ph["section"] for ph in parts) and any(ph["shape"] == G.NETWORK and float(ph["fraction"]["value"]) > 0
                                                    for ph in phases):
        errs.append("A network phase is not combined with fillers in sections in this version")
    placed = [ph for ph in parts if float(ph["fraction"]["value"]) > 0]
    if any(ph["section"] for ph in placed) and not all(ph["section"] for ph in placed):
        errs.append("Place every filler in a section, or none: fillers over the whole RVE and fillers in "
                    "sections are not packed together in this version (a section from 0 to 100 % is the "
                    "whole RVE)")
    groups = []
    for ph in placed:
        sec = ph["section"]
        if sec and not any(sec == g for g in groups):
            groups.append(sec)
    for i in range(len(groups)):
        for j in range(i + 1, len(groups)):
            if _overlap(groups[i], groups[j]) > 1e-9:
                errs.append("The sections of different fillers overlap; fillers that share a slab are given the "
                            "same section")
    for i in range(len(mregs)):
        for j in range(i + 1, len(mregs)):
            if _overlap(mregs[i]["section"], mregs[j]["section"]) > 1e-9:
                errs.append(f"The matrix regions {mregs[i]['name']} and {mregs[j]['name']} overlap")
    return errs


def _matrix_region_shares(fr, mprops, phases, mregs):
    """The composition with matrix regions: each region holds the matrix
    voxels of its slab - its share of the RVE less the fillers inside it."""
    out = dict(fr)
    regs = []
    for m in mregs:
        sec = m["section"]
        filler = 0.0
        for ph, v in zip(phases, fr["vf"]):
            if ph["section"]:
                filler += v * _overlap(ph["section"], sec) / _span(ph["section"])
            else:
                filler += v * _span(sec)
        regs.append(max(_span(sec) - filler, 0.0))
    vf_main = fr["vf_matrix"] - sum(regs)
    if vf_main < -1e-9:
        raise ValueError("The matrix regions hold more matrix than the RVE has")
    vf_main = max(vf_main, 0.0)
    mass = [v * ph["props"]["rho"] for ph, v in zip(phases, fr["vf"])]
    m_main = vf_main * mprops["rho"]
    m_reg = [v * m["props"]["rho"] for v, m in zip(regs, mregs)]
    density = m_main + sum(mass) + sum(m_reg)
    cp = ((m_main * mprops["cp"] + sum(mm * ph["props"]["cp"] for mm, ph in zip(mass, phases))
           + sum(mm * m["props"]["cp"] for mm, m in zip(m_reg, mregs))) / density if density > 0 else 0.0)
    out.update(vf_matrix=vf_main, wt_matrix=(m_main / density if density > 0 else 0.0),
               wt=[mm / density if density > 0 else 0.0 for mm in mass], density=density, cp=cp,
               matrix_regions=[{"name": m["name"], "vf": v, "wt": (mm / density if density > 0 else 0.0)}
                               for m, v, mm in zip(mregs, regs, m_reg)])
    return out
