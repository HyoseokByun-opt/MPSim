"""Cure of a thermosetting resin through a part (5.19.0): conversion, temperature, glass transition, shrinkage.

    dX/dt = ( k1 + k2 X^m ) (1 - X)^n / ( 1 + exp( C ( X - Xc0 - XcT T ) ) ),     k_i = A_i exp( -E_i / R T )
    rho cp dT/dt = d/dz ( k dT/dz ) + rho H dX/dt,        the faces at the oven's temperature or by h ( T_oven - T )
    Tg = Tg0 + lam X ( Tg1 - Tg0 ) / ( 1 - (1 - lam) X )

The rate is Kamal and Sourour's (Polym. Eng. Sci. 13 (1973) 59, doi:10.1002/pen.760130110) with the diffusion control of a
resin that vitrifies (C = 0: none), the glass transition DiBenedetto's (J. Polym. Sci. B 25 (1987) 1949,
doi:10.1002/polb.1987.090250914). The strain counts from the conversion X_s at which the resin carries load:

    chemical    (1 + V(X))^(1/3) - 1,    V = -S_set ( (X - X_s) / (X_end - X_s) )^2       (S_set the volume shrinkage left there)
    thermal     alpha dT,   alpha the glass's more than 50 K below Tg, rising as the square to the rubber's at Tg; the rubber's
                alpha grows with the cure from alpha2_gel at X_s to alpha2 when cured, (2 s - s^2) with s = (X - X_s)/(1 - X_s)

which is the model of Jorgensen, Maes, Mikkelsen and Andersen (Polymers 16 (2024) 2435, doi:10.3390/polym16172435) with its
piecewise expansion near Tg replaced by one parabola. With the constants of that paper and nothing but its oven records, the
eight published cures give the resin's temperature to 0.5 - 0.9 K rms and the final strain within 8 % on average.
"""
from __future__ import annotations

import math

import numpy as np
from numba import njit

RG = 8.314462618
X0 = 1e-6                      # the conversion a cure starts from (an autocatalytic law at 0 never starts)
RISE_K = 50.0                  # width below Tg over which the expansion rises from the glass's to the rubber's
X_END = 0.98                   # the conversion at which the shrinkage left at X_s is complete


def kinetics(p):
    """The rate's constants from a material's properties (SI), or None where they are missing."""
    if any(p.get(k) in (None, "") for k in ("cure_E2", "cure_logA2", "cure_m", "cure_n")):
        return None
    f = lambda k, d=0.0: float(p[k]) if p.get(k) not in (None, "") else d   # noqa: E731
    return np.array([10.0 ** f("cure_logA1", -30.0), 1e3 * f("cure_E1"), 10.0 ** f("cure_logA2"), 1e3 * f("cure_E2"),
                     f("cure_m"), f("cure_n"), f("cure_C"), f("cure_XcT"), f("cure_Xc0", 1.0)])


@njit(cache=True)
def _rate(X, T, p):
    X = min(max(X, X0), 1 - 1e-9)
    r = (p[0] * math.exp(-p[1] / (RG * T)) + p[2] * math.exp(-p[3] / (RG * T)) * X ** p[4]) * (1 - X) ** p[5]
    if p[6] > 0:
        r /= 1 + math.exp(min(p[6] * (X - (p[7] * T + p[8])), 50.0))
    return r


@njit(cache=True)
def _plate(t, Ta, p, half, rcp, k, rH, hc, nz):
    """Half the thickness (symmetry at z = 0), implicit conduction, the reaction at mid-step; T and X at every node."""
    n = len(t)
    T, X = np.full(nz, Ta[0]), np.full(nz, X0)
    oT, oX = np.empty((n, nz)), np.empty((n, nz))
    oT[0], oX[0] = T, X
    dz = half / (nz - 1)
    for q in range(1, n):
        D = t[q] - t[q - 1]
        ns = max(1, int(math.ceil(D / 20.0)), int(math.ceil(abs(Ta[q] - Ta[q - 1]))))
        for i in range(nz):                               # a fast reaction: at most 2 % of conversion a step
            ns = max(ns, int(math.ceil(D * _rate(X[i], T[i], p) / 0.02)))
        ns = min(ns, 20000)
        dt = D / ns
        for s in range(ns):
            Tair = Ta[q - 1] + (Ta[q] - Ta[q - 1]) * (s + 1) / ns
            r = np.empty(nz)
            for i in range(nz):
                a = _rate(X[i], T[i], p)
                r[i] = _rate(X[i] + 0.5 * dt * a, T[i], p)
                X[i] = min(X[i] + dt * r[i], 1.0)
            f = k * dt / (rcp * dz * dz)
            a, b, c, d = np.full(nz, -f), np.full(nz, 1 + 2 * f), np.full(nz, -f), T + dt * rH * r / rcp
            c[0], a[-1] = -2 * f, -2 * f
            if hc > 0:
                g = 2 * hc * dt / (rcp * dz)
                b[-1] += g
                d[-1] += g * Tair
            else:
                a[-1], b[-1], d[-1] = 0.0, 1.0, Tair
            for i in range(1, nz):
                w = a[i] / b[i - 1]
                b[i] -= w * c[i - 1]
                d[i] -= w * d[i - 1]
            T[-1] = d[-1] / b[-1]
            for i in range(nz - 2, -1, -1):
                T[i] = (d[i] - c[i] * T[i + 1]) / b[i]
        oT[q], oX[q] = T, X
    return oT, oX


def glass_transition(X, p):
    """Tg [deg C] over the conversion, or None without its constants (the cured Tg alone does not say how it rises)."""
    if p.get("tg") in (None, "") or p.get("cure_tg0") in (None, ""):
        return None
    lam = float(p["cure_lambda"]) if p.get("cure_lambda") not in (None, "") else 0.5
    a, b = float(p["cure_tg0"]), float(p["tg"])
    return a + lam * X * (b - a) / (1 - (1 - lam) * X)


def strain(t, T_C, X, p):
    """(chemical, thermal) linear strain of the free resin from the conversion at which it carries load; that conversion."""
    f = lambda k, d: float(p[k]) if p.get(k) not in (None, "") else d   # noqa: E731
    Xs = f("cure_X_load", f("gel_alpha", 0.6))
    S = f("cure_shrink", 0.0) / 100.0
    # the volume lost after the load point: given, or in proportion to the conversion left
    S_set = f("cure_shrink_set", 100.0 * S * max(X_END - Xs, 0.0) / X_END) / 100.0
    ag, a2 = f("alpha", 0.0) * 1e-6, f("alpha2", f("alpha", 0.0)) * 1e-6
    a2g = f("alpha2_gel", 1e6 * a2) * 1e-6
    Tg = glass_transition(X, p)
    V = -S_set * np.clip((X - Xs) / max(X_END - Xs, 1e-9), 0, 1) ** 2
    ch, th = np.zeros(len(t)), np.zeros(len(t))
    for i in range(1, len(t)):
        ch[i], th[i] = ch[i - 1], th[i - 1]
        if X[i] < Xs:
            continue
        ch[i] += (1 + V[i] - V[i - 1]) ** (1 / 3) - 1
        s = min(max((X[i] - Xs) / max(1 - Xs, 1e-9), 0.0), 1.0)
        ar = a2g + (a2 - a2g) * (2 * s - s * s)
        d = (T_C[i] - Tg[i]) if Tg is not None else (-1e9 if p.get("tg") in (None, "") else T_C[i] - float(p["tg"]))
        a = ar if d >= 0 else ag + max(a2 - ag, 0.0) * max(1 + d / RISE_K, 0.0) ** 2
        th[i] += a * (T_C[i] - T_C[i - 1])
    return ch, th, Xs


def run(profile, props, thickness_mm, h_conv, k, rho, cp, heat_J_kg, dt_max=60.0, nz=11, points=None):
    """The cure of a plate of a resin (or of a compound: k, rho, cp and the heat per kg of the compound) heated from both
    faces. profile: [(s, deg C), ...]. Returns the histories and the events."""
    kin = kinetics(props)
    if kin is None:
        raise ValueError("the resin has no cure constants")
    p = np.asarray(profile, float)
    n = int(min(max(p[-1, 0] / dt_max, 400), 6000))
    t = np.unique(np.concatenate([np.linspace(0, p[-1, 0], n), p[:, 0]]))
    Ta = np.interp(t, p[:, 0], p[:, 1])
    T, X = _plate(t, Ta + 273.15, kin, 0.5e-3 * float(thickness_mm), float(rho) * float(cp), float(k),
                  float(rho) * float(heat_J_kg), float(h_conv or 0.0), int(nz))
    T = T - 273.15
    Tm, Xm = T[:, 0], X[:, 0]
    Tg = glass_transition(Xm, props)
    ch, th, Xs = strain(t, Tm, Xm, props)
    gel = props.get("gel_alpha")

    def when(mask):
        i = np.flatnonzero(mask)
        return float(t[i[0]]) if len(i) else None
    out = {"t_s": t, "T_oven_C": Ta, "T_mid_C": Tm, "T_face_C": T[:, -1], "X_mid": Xm, "X_face": X[:, -1], "Tg_C": Tg,
           "strain_chem": ch, "strain_therm": th, "X_load": Xs, "T_max_C": float(T.max()),
           "overshoot_K": float((T[:, 0] - Ta).max()), "X_end": float(Xm[-1]),
           "Tg_end_C": float(Tg[-1]) if Tg is not None else None,
           "gel_s": when(Xm >= float(gel)) if gel not in (None, "") else None, "load_s": when(Xm >= Xs),
           "vitrify_s": when((Tg >= Tm) & (Xm > 0.05)) if Tg is not None else None,
           "strain_chem_end": float(ch[-1]), "strain_therm_end": float(th[-1]), "strain_end": float(ch[-1] + th[-1])}
    if all(props.get(q) not in (None, "") for q in ("gel_alpha", "cm_A", "cm_B")):
        ag = float(gel)
        with np.errstate(divide="ignore", invalid="ignore"):
            r = np.where(Xm < ag, (ag / np.maximum(ag - Xm, 1e-12)) ** (float(props["cm_A"]) + float(props["cm_B"]) * Xm), np.inf)
        E = 1e3 * float(props.get("visc_Ea") or 0.0)
        out["eta_rel"] = r * np.exp(E / RG * (1 / (Tm + 273.15) - 1 / (Tm[0] + 273.15)))
    return thin(out, points) if points else out


def thin(out, points):
    """Shorter histories for the result file; the events stay exact."""
    n = len(out["t_s"])
    if n > points:
        i = np.unique(np.round(np.linspace(0, n - 1, points)).astype(int))
        for q, v in list(out.items()):
            if isinstance(v, np.ndarray) and len(v) == n:
                out[q] = v[i]
    return out


def rubbery(T_C, Tg):
    """The rubbery share of the resin's response at T: 0 more than 50 K below Tg, 1 from Tg on (the parabola of the strain)."""
    return np.clip(1 + (np.asarray(T_C, float) - np.asarray(Tg, float)) / RISE_K, 0, 1) ** 2


def compound_strain(out, glass, rubber):
    """The strain of the compound over the same cure. glass, rubber: (A, B) of the RVE with the resin glassy and rubbery -
    A its strain per unit strain of the resin alone, B its strain per kelvin from the fillers' own expansion. The cured
    resin's Tg where the resin has no Tg over the conversion."""
    de = np.diff(out["strain_chem"] + out["strain_therm"], prepend=0.0)
    dT = np.diff(out["T_mid_C"], prepend=out["T_mid_C"][0])
    dT = np.where(out["X_mid"] >= out["X_load"], dT, 0.0)
    w = rubbery(out["T_mid_C"], out["Tg_C"]) if out.get("Tg_C") is not None else np.ones(len(de))
    A, B = glass[0] + (rubber[0] - glass[0]) * w, glass[1] + (rubber[1] - glass[1]) * w
    return np.cumsum(A * de + B * dT)
