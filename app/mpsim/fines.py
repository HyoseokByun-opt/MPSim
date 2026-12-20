"""Particles below the smallest size drawn, as part of the matrix (5.17.1): two-scale homogenisation.

A measured size distribution reaches far below what a voxel grid resolves - the fines of a broad filler grade
can be a tenth of its volume. Cutting them off at d_min and drawing their volume as larger particles (as up to
5.17.0) puts too much filler into the coarse fraction: 50 vol% with a tenth fines became 50 vol% of coarse
particles instead of 45 vol% coarse in a resin holding 9 vol% fines. Here the particles below d_min stay what
they are: a fine suspension in the resin between the coarse particles. The coarse particles are drawn at their
own content, phi (1 - f), and the resin with the fines is one effective matrix (scale separation: the fines are
small against the coarse particles and the pockets of resin between them).

The effective matrix:
  conduction (k, sigma, eps_r with tan_d, mu_r): Maxwell-Garnett for ellipsoids of the phase's shape and
    orientation, the thermal conductivity with the phase's filler-resin interfacial resistance R_int on every fine
    particle of its own size - k_i / (1 + R_int k_i h_i), h_i the Kapitza factor of the ellipsoid axis (Nan,
    Birringer, Clarke & Gleiter, J. Appl. Phys. 81, 6692 (1997), doi:10.1063/1.365209; for spheres 2/d,
    Hasselman & Johnson). A calibration that fits R_int or k changes the fines with it (spec.normalize per
    parameter set), so the calibration and the run compute the same.
  elasticity and expansion: Mori-Tanaka for spheres (bulk and shear), the expansion by Levin's exact relation in
    its many-phase Mori-Tanaka form.
  density by volume, specific heat by mass; moisture: the fines take none up and block diffusion (Maxwell).
The resin films between touching coarse particles stay resin (the films are thinner than the fines).
"""
from __future__ import annotations

import math

import numpy as np

from . import materials as M

MODES = ("matrix", "spread")


def phase_fines(ph):
    """The fines of a phase that join the matrix: {"share" (of the phase's volume), "edges_um", "w"} or None."""
    d = ph.get("dist") or {}
    fn = d.get("fines")
    if ph.get("fines_mode", "matrix") != "matrix" or not fn or not float(d.get("vol_below") or 0) > 0:
        return None
    if ph.get("void") or ph.get("shell") or ph.get("section") or ph.get("shape") in ("network", "image"):
        return None
    return {"share": float(d["vol_below"]), "edges_um": list(fn["edges_um"]), "w": list(fn["w"])}


def _geometry(ph):
    """(L (3,), h at the nominal size (3,) in 1/m, W (3, 3)) of the phase's particles (calibrate._phase_geometry)."""
    from . import calibrate as CAL
    L, h, W, _p, _ax = CAL._phase_geometry(ph)
    return np.asarray(L, float), np.asarray(h, float), np.asarray(W, float)


def _mg(km, classes, key):
    """Maxwell-Garnett of the matrix value km (scalar, may be complex) with the fine classes [(phi, value per own
    axis (3,), L (3,), W (3, 3))]: per global direction km (1 + sum phi W (1 - L) b) / (1 - sum phi W L b),
    b = (v - km) / (km + L (v - km))."""
    A = np.zeros(3, complex if np.iscomplexobj(km) else float)
    B = np.zeros_like(A)
    for phi, v, L, W in classes:
        den = km + L * (v - km)
        b = np.where(np.abs(den) > 0, (v - km) / np.where(np.abs(den) > 0, den, 1.0), 0.0)
        A = A + phi * (W @ ((1.0 - L) * b))
        B = B + phi * (W @ (L * b))
    return km * (1.0 + A) / (1.0 - B)


def _mt(Km, Gm, fl):
    """Mori-Tanaka bulk and shear moduli and the dilute strain factors of spherical inclusions [(phi, K, G)] in a
    matrix (Km, Gm) of volume share 1 - sum phi."""
    phim = 1.0 - sum(f[0] for f in fl)
    fm = Gm * (9.0 * Km + 8.0 * Gm) / (6.0 * (Km + 2.0 * Gm))
    a = [(3.0 * Km + 4.0 * Gm) / (3.0 * K + 4.0 * Gm) for _, K, _ in fl]
    b = [(Gm + fm) / (G + fm) for _, _, G in fl]
    K = (phim * Km + sum(f[0] * f[1] * ai for f, ai in zip(fl, a))) / (phim + sum(f[0] * ai for f, ai in zip(fl, a)))
    G = (phim * Gm + sum(f[0] * f[2] * bi for f, bi in zip(fl, b))) / (phim + sum(f[0] * bi for f, bi in zip(fl, b)))
    return K, G, a, phim


def _kg(E, nu):
    E = float(E) * 1e9
    return E / (3.0 * (1.0 - 2.0 * nu)), E / (2.0 * (1.0 + nu))


def effective(mprops, fines, vf_coarse):
    """The matrix with its fines. mprops: the resin's properties; fines: [(phase, info, vf)] - every phase's fines
    (phase_fines) and their volume fraction of the composite; vf_coarse: the volume fraction of everything drawn
    (the particles and pores). Returns (props, summary)."""
    vm = 1.0 - float(vf_coarse)                  # the matrix with its fines, share of the composite
    if vm <= 0 or not fines:
        return dict(mprops), None
    out = dict(mprops)
    km = float(mprops["k"])
    k_cls, iso_cls, rows, el = [], {"sigma": [], "eps": [], "mu_r": []}, [], []
    phi_tot, rho, rcp = 0.0, (1.0 - sum(f[2] for f in fines) / vm) * float(mprops["rho"]), 0.0
    rcp = rho * float(mprops["cp"])
    for ph, info, vf in fines:
        phi = float(vf) / vm                     # its share of the matrix with the fines
        if phi <= 0:
            continue
        phi_tot += phi
        pp = ph["props"]
        L, h0, W = _geometry(ph)
        d0 = float((ph.get("size_um") or {}).get("d") or 1.0)
        e = np.asarray(info["edges_um"], float)
        w = np.asarray(info["w"], float)
        dm = np.sqrt(e[1:] * e[:-1])
        kax = np.asarray(M.k_axes(pp) or [float(pp["k"])] * 3, float)
        R = float(ph.get("r_int") or 0.0)
        for db, wb in zip(dm, w):
            # an interfacial resistance acts on every particle by its own size: h ~ 1 / size
            ks = kax / (1.0 + R * kax * h0 * (d0 / db))
            k_cls.append((phi * wb, ks, L, W))
        iso_cls["sigma"].append((phi, np.full(3, float(pp["sigma"])), L, W))
        eps = float(pp["eps_r"]) * (1.0 - 1j * float(pp["tan_d"]))
        iso_cls["eps"].append((phi, np.full(3, eps), L, W))
        iso_cls["mu_r"].append((phi, np.full(3, float(pp["mu_r"])), L, W))
        rho += phi * float(pp["rho"])
        rcp += phi * float(pp["rho"]) * float(pp["cp"])
        el.append((phi, pp))
        rows.append({"phase": ph["name"], "vf": float(vf), "phi_local": phi,
                     "d_min_um": float(e[-1]), "d_lo_um": float(e[0]),
                     "d50_um": float(np.interp(0.5, np.concatenate([[0.0], np.cumsum(w)]), e)),
                     "k_fine_mean": float(np.sum(w[:, None] * (kax / (1.0 + R * kax * h0 * (d0 / dm[:, None])))) / 3.0)})
    if phi_tot <= 0:
        return dict(mprops), None
    if phi_tot >= 0.6:
        raise ValueError(f"the fines below d_min would fill {100 * phi_tot:.0f} % of the resin between the coarse "
                         f"particles - more than a random packing holds; lower d_min")
    kv = _mg(km, k_cls, "k").real
    if np.ptp(kv) > 1e-9 * max(kv.max(), 1e-30) or M.k_axes(mprops) is not None:
        ax0 = np.asarray(M.k_axes(mprops) or [km] * 3, float)
        kv = np.array([_mg(float(ax0[j]), k_cls, "k").real[j] for j in range(3)])
        out.update(k_x=float(kv[0]), k_y=float(kv[1]), k_z=float(kv[2]))
    out["k"] = float(np.mean(kv))
    out["sigma"] = float(np.mean(_mg(float(mprops["sigma"]), iso_cls["sigma"], "sigma").real))
    em = float(mprops["eps_r"]) * (1.0 - 1j * float(mprops["tan_d"]))
    ee = complex(np.mean(_mg(em, iso_cls["eps"], "eps")))
    out["eps_r"] = max(1.0, float(ee.real))
    out["tan_d"] = float(max(0.0, -ee.imag / ee.real))
    out["mu_r"] = max(1.0, float(np.mean(_mg(float(mprops["mu_r"]), iso_cls["mu_r"], "mu").real)))
    out["rho"] = rho
    out["cp"] = rcp / rho if rho > 0 else float(mprops["cp"])
    # elasticity and expansion: Mori-Tanaka, spheres
    if float(mprops["E"]) > 0:
        def moduli(Ekey, akey):
            Km, Gm = _kg(mprops[Ekey], float(mprops["nu"]))
            fl, al = [], []
            for phi, pp in el:
                Kp, Gp = _kg(pp.get(Ekey) if pp.get(Ekey) not in (None, "") else pp["E"], float(pp["nu"]))
                fl.append((phi, Kp, Gp))
                al.append(float(pp.get(akey) if pp.get(akey) not in (None, "") else pp["alpha"]))
            K, G, a, phim = _mt(Km, Gm, fl)
            am = float(mprops[akey])
            alpha = ((phim * Km * am + sum(f[0] * f[1] * ai * x for f, ai, x in zip(fl, a, al)))
                     / (phim * Km + sum(f[0] * f[1] * ai for f, ai in zip(fl, a))))
            return 9.0 * K * G / (3.0 * K + G) / 1e9, (3.0 * K - 2.0 * G) / (2.0 * (3.0 * K + G)), alpha
        out["E"], out["nu"], out["alpha"] = moduli("E", "alpha")
        if mprops.get("E_r") not in (None, "") and mprops.get("alpha2") not in (None, ""):
            out["E_r"], _, out["alpha2"] = moduli("E_r", "alpha2")
    # moisture: the fines take none up and block the diffusion (Maxwell, spheres)
    if mprops.get("D_w") not in (None, ""):
        out["D_w"] = float(mprops["D_w"]) * 2.0 * (1.0 - phi_tot) / (2.0 + phi_tot)
    if mprops.get("c_sat") not in (None, ""):
        out["c_sat"] = float(mprops["c_sat"]) * (1.0 - phi_tot) * float(mprops["rho"]) / rho
    summary = {"vf": float(sum(f[2] for f in fines)), "phi_local": phi_tot, "phases": rows,
               "k_resin": km, "k": out["k"], "E_resin": float(mprops["E"]), "E": float(out["E"]),
               "alpha_resin": float(mprops["alpha"]), "alpha": float(out["alpha"])}
    return out, summary


def describe(summary):
    """One line for the log."""
    if not summary:
        return ""
    parts = [f"{r['phase']} {100 * r['vf']:.3g} vol% below {r['d_min_um']:.3g} µm (d50 {r['d50_um']:.3g} µm)"
             for r in summary["phases"]]
    return (f"fines in the matrix (two-scale): {'; '.join(parts)} - {100 * summary['phi_local']:.3g} vol% of the "
            f"resin between the coarse particles; the matrix as an effective medium: k {summary['k_resin']:.4g} → "
            f"{summary['k']:.4g} W/m·K, E {summary['E_resin']:.4g} → {summary['E']:.4g} GPa, α "
            f"{summary['alpha_resin']:.4g} → {summary['alpha']:.4g} ppm/K; the resin films between touching "
            f"particles stay resin")
