"""Material library, property validation and fraction bookkeeping.

A job never refers to the library by id alone: the browser sends the full
property set of every phase, so a value edited on screen is the value solved,
and a finished result stays reproducible even if the library changes later.
"""
from __future__ import annotations

import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
LIB_PATH = os.path.join(HERE, "data", "materials.json")

# key -> (label, unit, minimum, maximum)
PROP_META = {
    "k":     ("thermal conductivity", "W/m·K", 0.0, 1e5),
    "sigma": ("electrical conductivity", "S/m", 0.0, 1e9),
    "eps_r": ("relative permittivity", "-", 1.0, 1e5),
    "tan_d": ("loss tangent", "-", 0.0, 10.0),
    "mu_r":  ("relative permeability", "-", 1.0, 1e6),
    "E":     ("Young's modulus", "GPa", 0.0, 5000.0),
    "nu":    ("Poisson's ratio", "-", 0.0, 0.4999),
    "alpha": ("coefficient of thermal expansion", "ppm/K", -100.0, 1000.0),
    "rho":   ("density", "g/cm³", 0.0, 30.0),
    "cp":    ("specific heat", "J/kg·K", 0.0, 1e4),
}
PROP_KEYS = list(PROP_META)
# Optional: only the analyses that use them ask for them, and a material
# without them is taken as not absorbing water and without a glass transition.
OPTIONAL_META = {
    "D_w":    ("moisture diffusivity", "m²/s", 0.0, 1e-3),
    "c_sat":  ("saturated moisture content", "wt%", 0.0, 100.0),
    "cme":    ("coefficient of moisture expansion", "1/(mass fraction)", 0.0, 10.0),
    "tg":     ("glass transition temperature", "°C", -150.0, 600.0),
    "E_r":    ("Young's modulus above Tg (rubbery)", "GPa", 0.0, 100.0),
    "alpha2": ("CTE above Tg", "ppm/K", -100.0, 2000.0),
    # anisotropic thermal conductivity (v5.2): along the particle's own axes
    # (a cuboid's edges d, ly, lz; the symmetry axis z of a spheroid,
    # cylinder or platelet), along the box axes for the matrix. Any one set
    # makes the material anisotropic; k is then the orientation average the
    # closed-form estimates use.
    "k_x":    ("thermal conductivity along x (particle axes)", "W/m·K", 0.0, 1e5),
    "k_y":    ("thermal conductivity along y (particle axes)", "W/m·K", 0.0, 1e5),
    "k_z":    ("thermal conductivity along z (particle axes)", "W/m·K", 0.0, 1e5),
    # electro-thermal coupling (v5.6): sigma(T) = sigma / (1 + tcr (T - 20 C))
    "tcr":    ("temperature coefficient of resistivity", "1/K", -0.1, 0.1),
    # cure of a resin (v5.6, the compression with cure): Kamal-Sourour
    # d(alpha)/dt = (k1 + k2 alpha^m)(1 - alpha)^n, k_i = A_i exp(-E_i / R T);
    # Castro-Macosko viscosity eta0 (alpha_g / (alpha_g - alpha))^(A + B alpha)
    "cure_E1":    ("cure: activation energy E1", "kJ/mol", 0.0, 500.0),
    "cure_logA1": ("cure: log10 of the pre-exponential factor A1 (1/s)", "-", -10.0, 40.0),
    "cure_E2":    ("cure: activation energy E2 (autocatalytic)", "kJ/mol", 0.0, 500.0),
    "cure_logA2": ("cure: log10 of the pre-exponential factor A2 (1/s)", "-", -10.0, 40.0),
    "cure_m":     ("cure: autocatalytic order m", "-", 0.0, 10.0),
    "cure_n":     ("cure: reaction order n", "-", 0.0, 10.0),
    "cure_dH":    ("cure: heat of reaction per mass of resin", "J/g", 0.0, 2000.0),
    "gel_alpha":  ("cure: conversion at the gel point", "-", 0.01, 1.0),
    "cm_A":       ("cure: Castro-Macosko exponent A", "-", -50.0, 50.0),
    "cm_B":       ("cure: Castro-Macosko exponent B", "-", -50.0, 50.0),
    "visc_Ea":    ("cure: activation energy of the uncured viscosity", "kJ/mol", 0.0, 500.0),
    # the cure analysis (5.19.0, solvers/curing.py): diffusion control 1/(1 + exp(C (X - Xc0 - XcT T))), DiBenedetto's
    # Tg from cure_tg0 to tg, the volume shrinkage and the expansion of the rubber while it forms
    "cure_C":      ("cure: diffusion control C (0: none)", "-", 0.0, 1000.0),
    "cure_XcT":    ("cure: critical conversion per kelvin", "1/K", -1.0, 1.0),
    "cure_Xc0":    ("cure: critical conversion at 0 K", "-", -100.0, 100.0),
    "cure_tg0":    ("cure: Tg of the uncured resin", "°C", -200.0, 300.0),
    "cure_lambda": ("cure: DiBenedetto's parameter", "-", 0.01, 1.0),
    "cure_shrink": ("cure: volume shrinkage from liquid to cured", "%", 0.0, 50.0),
    "cure_shrink_set": ("cure: volume shrinkage after the resin carries load", "%", 0.0, 50.0),
    "cure_X_load": ("cure: conversion at which the resin carries load", "-", 0.01, 0.999),
    "alpha2_gel":  ("cure: CTE above Tg when the resin first carries load", "ppm/K", -100.0, 2000.0),
    # sintering (5.19.0, solvers/sinter.py): delta D = delta D0 exp(-Q / R T) of the surface and the grain boundary, D of
    # the lattice, the surface energy, the volume of an atom, the dihedral angle where a boundary meets the surface
    "sint_dDs":   ("sintering: surface diffusion δD₀", "m³/s", 0.0, 1.0),
    "sint_Qs":    ("sintering: surface diffusion, activation energy", "kJ/mol", 0.0, 1000.0),
    "sint_dDb":   ("sintering: grain-boundary diffusion δD₀", "m³/s", 0.0, 1.0),
    "sint_Qb":    ("sintering: grain-boundary diffusion, activation energy", "kJ/mol", 0.0, 1000.0),
    "sint_Dv":    ("sintering: lattice diffusion D₀", "m²/s", 0.0, 1.0),
    "sint_Qv":    ("sintering: lattice diffusion, activation energy", "kJ/mol", 0.0, 1000.0),
    "sint_gamma": ("sintering: surface energy", "J/m²", 0.001, 20.0),
    "sint_omega": ("sintering: volume of an atom", "10⁻²⁹ m³", 0.01, 100.0),
    "sint_psi":   ("sintering: dihedral angle", "°", 60.0, 180.0),
    "sint_Kg":    ("sintering: growth of the particles K₀ (R² = R₀² + K t)", "m²/s", 0.0, 1e6),
    "sint_Qg":    ("sintering: growth of the particles, activation energy", "kJ/mol", 0.0, 1000.0),
}


def k_axes(props):
    """(k_x, k_y, k_z) of an anisotropic material, None for an isotropic one
    (an axis not given takes k)."""
    if not any(props.get(a) not in (None, "") for a in ("k_x", "k_y", "k_z")):
        return None
    return [float(props[a]) if props.get(a) not in (None, "") else float(props["k"]) for a in ("k_x", "k_y", "k_z")]


def load_library():
    with open(LIB_PATH, encoding="utf-8") as fh:
        return json.load(fh)


def library_by_id():
    return {m["id"]: m for m in load_library()["materials"]}


def clean_props(props, where="material"):
    """Validated float copy of a property dict. Raises ValueError listing
    every problem at once, so the user fixes a form in one pass."""
    out, errors = {}, []
    for key, (label, unit, lo, hi) in PROP_META.items():
        if key not in props or props[key] is None or props[key] == "":
            errors.append(f"{where}: the {label} is missing")
            continue
        try:
            v = float(props[key])
        except (TypeError, ValueError):
            errors.append(f"{where}: the {label} is not a number ({props[key]!r})")
            continue
        if not math.isfinite(v) or v < lo or v > hi:
            errors.append(f"{where}: the {label} of {v:g} {unit} lies outside the "
                          f"permitted range [{lo:g}, {hi:g}]")
            continue
        out[key] = v
    for key, (label, unit, lo, hi) in OPTIONAL_META.items():
        if props.get(key) in (None, ""):
            continue
        try:
            v = float(props[key])
        except (TypeError, ValueError):
            errors.append(f"{where}: the {label} is not a number ({props[key]!r})")
            continue
        if not math.isfinite(v) or v < lo or v > hi:
            errors.append(f"{where}: the {label} of {v:g} {unit} lies outside the permitted range [{lo:g}, {hi:g}]")
            continue
        out[key] = v
    if errors:
        raise ValueError("\n".join(errors))
    return out


def resolve_fractions(matrix_props, phases):
    """Volume fraction of every phase and of the matrix.

    Each phase states its amount as vol % or wt % of the *whole composite*.
    Pores are naturally given in vol %, fillers often in wt %, and both may
    appear together, so the conversion is solved exactly rather than by the
    common two-phase shortcut:

        volume:  sum_vol v_i + M sum_wt w_j/rho_j + m_m/rho_m = 1
        mass:    m_m = M (1 - sum_wt w_j) - sum_vol rho_i v_i

    with M the composite mass per unit volume (= density). Returns a dict with
    volume and mass fractions and the composite density / specific heat.
    """
    rho_m = matrix_props["rho"]
    vol_v, wt_w = {}, {}
    for i, ph in enumerate(phases):
        val = float(ph["fraction"]["value"]) / 100.0
        if val < 0:
            raise ValueError(f"Phase {i+1}: the content is negative")
        if ph["fraction"].get("basis", "vol") == "wt":
            wt_w[i] = val
        else:
            vol_v[i] = val
    sum_v = sum(vol_v.values())
    sum_w = sum(wt_w.values())
    if sum_w >= 1.0:
        raise ValueError("The mass fractions add up to 100 % or more")
    rho = {i: ph["props"]["rho"] for i, ph in enumerate(phases)}
    if wt_w:
        if rho_m <= 0 or any(rho[j] <= 0 for j in wt_w):
            raise ValueError("A conversion from wt % requires the densities of the matrix and of the phase")
        denom = sum(w / rho[j] for j, w in wt_w.items()) + (1.0 - sum_w) / rho_m
        num = 1.0 - sum_v + sum(rho[i] * v for i, v in vol_v.items()) / rho_m
        M = num / denom
    else:
        M = None
    vf = [0.0] * len(phases)
    for i, v in vol_v.items():
        vf[i] = v
    for j, w in wt_w.items():
        vf[j] = w * M / rho[j]
    vf_matrix = 1.0 - sum(vf)
    if vf_matrix < 0.0 - 1e-12:
        raise ValueError(f"The phase volume fractions add up to {100*sum(vf):.1f} %, which exceeds 100 %")
    vf_matrix = max(vf_matrix, 0.0)

    mass = [vf[i] * rho[i] for i in range(len(phases))]
    m_matrix = vf_matrix * rho_m
    density = m_matrix + sum(mass)
    wt = ([m / density for m in mass] if density > 0 else [0.0] * len(phases))
    cp = ((m_matrix * matrix_props["cp"]
           + sum(mass[i] * phases[i]["props"]["cp"] for i in range(len(phases))))
          / density if density > 0 else 0.0)
    return {
        "vf": vf, "vf_matrix": vf_matrix,
        "wt": wt, "wt_matrix": (m_matrix / density if density > 0 else 0.0),
        "density": density, "cp": cp,
    }
