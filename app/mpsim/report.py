"""Self-contained HTML report (figures embedded, no external files).

Written for a reader who was not at the keyboard: what was modelled, how
large the RVE was and why, what came out, which checks passed, and which
open-source code produced each number.
"""
from __future__ import annotations

import base64
import html
import time
import json
import math
import os

REFS = [
    ("NASA PuMA", "J. C. Ferguson et al., “Update 3.0 to PuMA: Porous Microstructure Analysis software”, SoftwareX 15 (2021) 100775. "
                  "Finite-element elasticity: P. C. Lopes et al., Comput. Mater. Sci. 219 (2023) 112021."),
    ("PoreSpy", "J. T. Gostick et al., “PoreSpy: A Python toolkit for quantitative analysis of porous media images”, JOSS 4 (2019) 1296. "
                "SNOW network extraction: J. T. Gostick, Phys. Rev. E 96 (2017) 023307. "
                "Morphological drainage: M. Hilpert, C. T. Miller, Adv. Water Resour. 24 (2001) 243."),
    ("OpenPNM", "J. Gostick et al., “OpenPNM: A pore network modeling package”, Comput. Sci. Eng. 18 (2016) 60."),
    ("PyVista / VTK", "C. B. Sullivan, A. A. Kaszynski, “PyVista: 3D plotting and mesh analysis through a streamlined interface for VTK”, JOSS 4 (2019) 1450."),
    ("scikit-rf", "A. Arsenovic et al., “scikit-rf: An open source Python package for microwave network creation, analysis, and calibration”, IEEE Microwave Magazine 23 (2022) 98."),
    ("SciPy / NumPy / Numba", "P. Virtanen et al., Nature Methods 17 (2020) 261; C. R. Harris et al., Nature 585 (2020) 357; S. K. Lam et al., LLVM-HPC (2015)."),
    ("Homogenisation theory", "Z. Hashin, S. Shtrikman, J. Appl. Phys. 33 (1962) 3125; V. M. Levin, Mech. Solids 2 (1967) 58; "
                              "R. A. Schapery, J. Compos. Mater. 2 (1968) 380; T. Mori, K. Tanaka, Acta Metall. 21 (1973) 571; "
                              "S. I. Ranganathan, M. Ostoja-Starzewski, Phys. Rev. Lett. 101 (2008) 055504."),
    ("Porous-media acoustics", "D. L. Johnson, J. Koplik, R. Dashen, J. Fluid Mech. 176 (1987) 379; Y. Champoux, J.-F. Allard, "
                               "J. Appl. Phys. 70 (1991) 1975; J.-F. Allard, N. Atalla, Propagation of Sound in Porous Media, 2nd ed., Wiley (2009)."),
    ("Rarefied gas transport", "M. G. Kaganer, Thermal Insulation in Cryogenic Engineering, IPST (1969); "
                               "W. G. Pollard, R. D. Present, Phys. Rev. 73 (1948) 762 (Bosanquet interpolation)."),
]

CSS = """
body{font:14px/1.6 "Segoe UI",Roboto,Arial,sans-serif;color:#1f2328;margin:0;background:#ffffff}
.wrap{max-width:1120px;margin:0 auto;padding:30px 28px 70px}
h1{font-size:25px;margin:0 0 4px;color:#0d1117}h2{font-size:18px;margin:38px 0 10px;padding-bottom:6px;border-bottom:2px solid #0b62c4;color:#0d1117}
h3{font-size:15px;margin:22px 0 6px;color:#0d1117}.sub{color:#59636e;font-size:12.5px}
.cards{display:grid;grid-template-columns:repeat(auto-fill,minmax(200px,1fr));gap:10px;margin:16px 0}
.card{background:#f6f8fa;border:1px solid #d8dee4;border-radius:8px;padding:10px 12px}
.card .v{font:600 20px Consolas,monospace;color:#0d1117}.card .l{color:#0b62c4;font-size:11.5px;font-weight:700;letter-spacing:.01em}
.card .d{color:#59636e;font-size:11.5px}
table{border-collapse:collapse;width:100%;background:#fff;margin:6px 0 14px;font-size:13px}
th,td{border:1px solid #d8dee4;padding:5px 8px;text-align:left;vertical-align:top}th{background:#f6f8fa;font-weight:600}
td.n{text-align:right;font-family:Consolas,monospace;white-space:nowrap}
.pass{color:#1a7f37;font-weight:700}.warn{color:#9a6700;font-weight:700}.fail{color:#cf222e;font-weight:700}
.figs{display:grid;grid-template-columns:repeat(auto-fill,minmax(330px,1fr));gap:12px}
.figs figure{margin:0;background:#fff;border:1px solid #d8dee4;border-radius:8px;padding:6px}
.figs img{width:100%;display:block}.figs figcaption{font-size:12px;color:#424a53;padding:4px}
pre{background:#f6f8fa;color:#1f2328;border:1px solid #d8dee4;padding:10px;border-radius:6px;overflow:auto;font-size:12px}
.note{background:#f0f6ff;border-left:3px solid #0b62c4;padding:8px 12px;margin:10px 0;font-size:13px}
svg{max-width:100%}
"""


def _dispersion_text(rve):
    """The uneven dispersion of the particles in words ('' when even)."""
    d = (rve or {}).get("dispersion") or {}
    m = d.get("mode", "uniform")
    if m == "region":
        return (f"Particles only for {d['axis']} from {100 * d['from']:.0f} to {100 * d['to']:.0f} % of the box edge "
                f"(matrix elsewhere).")
    if m == "gradient":
        return f"Particle loading graded along {d['axis']}: {d['ratio']:.3g} x as high at the end of the axis as at its start."
    if m == "clusters":
        return (f"{d['n_clusters']} particle clusters taking {100 * d['cluster_vol']:.0f} % of the box hold "
                f"{100 * d['share']:.0f} % of the particles.")
    return ""


def _dist_text(dist, d_um=None):
    """The size distribution of a phase in words (d above is its number mean)."""
    t = (dist or {}).get("type")
    if t in ("lognormal", "normal"):
        std = f"standard deviation {_fmt(dist['cv'] * d_um)} µm" if d_um else f"CV {_fmt(dist['cv'])}"
        txt = f", {'log-normal' if t == 'lognormal' else 'normal'} by number (d = mean), {std}"
        if dist.get("d_min_um") or dist.get("d_max_um"):
            txt += f", bounds {_fmt(dist.get('d_min_um'))}–{_fmt(dist.get('d_max_um'))} µm"
        return txt
    if t == "table":
        src = f" {dist['file']}" if dist.get("file") else ""
        return f", measured distribution{src} by {dist.get('basis', 'volume')} ({len(dist.get('p') or [])} bins; d = number mean)"
    return ""


def _fmt(v, unit=""):
    unit = "" if unit == "-" else unit           # dimensionless: no unit shown
    if v is None:
        return "—"
    if isinstance(v, (list, tuple)):
        return " / ".join(_fmt(x) for x in v) + (f" {unit}" if unit else "")
    try:
        f = float(v)
    except (TypeError, ValueError):
        return html.escape(str(v))
    if not math.isfinite(f):
        return "—"
    a = abs(f)
    s = f"{f:.4g}" if (a == 0 or 1e-3 <= a < 1e5) else f"{f:.3e}"
    return s + (f" {unit}" if unit else "")


def _img(path):
    with open(path, "rb") as fh:
        return "data:image/png;base64," + base64.b64encode(fh.read()).decode()


def _svg_lines(series, xlabel, ylabel, xlog=False, ylog=False, ymin=None, ymax=None, W=760, H=320):
    """Minimal SVG line chart: series = [(label, xs, ys, colour, dash)]."""
    L, B, T, Rm = 64, 44, 26, 18
    tx = (lambda v: math.log10(v)) if xlog else (lambda v: v)
    ty = (lambda v: math.log10(v)) if ylog else (lambda v: v)
    pts = [(tx(x), ty(y)) for _, xs, ys, _, _ in series for x, y in zip(xs, ys)
           if x is not None and y is not None and math.isfinite(x) and math.isfinite(y)
           and (not xlog or x > 0) and (not ylog or y > 0)]
    if not pts:
        return ""
    x0, x1 = min(p[0] for p in pts), max(p[0] for p in pts)
    y0 = ty(ymin) if ymin is not None else min(p[1] for p in pts)
    y1 = ty(ymax) if ymax is not None else max(p[1] for p in pts)
    if x1 == x0:
        x1 = x0 + 1
    if y1 == y0:
        y1 = y0 + 1
    X = lambda v: L + (v - x0) / (x1 - x0) * (W - L - Rm)
    Y = lambda v: H - B - (v - y0) / (y1 - y0) * (H - B - T)
    out = [f'<svg viewBox="0 0 {W} {H}" width="100%" style="background:#fff;border:1px solid #d8dee4;border-radius:8px" font-family="Segoe UI" font-size="11">']
    for k in range(6):
        gx = x0 + (x1 - x0) * k / 5
        gy = y0 + (y1 - y0) * k / 5
        lx = f"1e{gx:.1f}" if xlog else _fmt(gx)
        ly = f"1e{gy:.1f}" if ylog else _fmt(gy)
        out.append(f'<line x1="{X(gx):.1f}" x2="{X(gx):.1f}" y1="{T}" y2="{H-B}" stroke="#eef1f4"/>'
                   f'<text x="{X(gx):.1f}" y="{H-B+15}" text-anchor="middle" fill="#59636e">{lx}</text>'
                   f'<line x1="{L}" x2="{W-Rm}" y1="{Y(gy):.1f}" y2="{Y(gy):.1f}" stroke="#eef1f4"/>'
                   f'<text x="{L-6}" y="{Y(gy)+4:.1f}" text-anchor="end" fill="#59636e">{ly}</text>')
    lx0 = L + 8
    for label, xs, ys, col, dash in series:
        d = []
        for x, y in zip(xs, ys):
            if x is None or y is None or not (math.isfinite(x) and math.isfinite(y)) or (xlog and x <= 0) or (ylog and y <= 0):
                continue
            d.append(("M" if not d else "L") + f"{X(tx(x)):.1f},{max(T, min(H-B, Y(ty(y)))):.1f}")
        out.append(f'<path d="{" ".join(d)}" fill="none" stroke="{col}" stroke-width="2.2" stroke-dasharray="{dash or ""}"/>')
        out.append(f'<rect x="{lx0}" y="9" width="14" height="3" fill="{col}"/><text x="{lx0+18}" y="14" fill="#1f2328">{html.escape(label)}</text>')
        lx0 += 30 + 6.2 * len(label)
    out.append(f'<text x="{L+(W-L-Rm)/2}" y="{H-8}" text-anchor="middle" fill="#1f2328">{html.escape(xlabel)}</text>'
               f'<text x="14" y="{T+(H-B-T)/2}" transform="rotate(-90 14 {T+(H-B-T)/2})" text-anchor="middle" fill="#1f2328">{html.escape(ylabel)}</text></svg>')
    return "".join(out)


def _flow_model(m):
    """The resin's flow model in words."""
    m = m or {}
    t = m.get("type", "newtonian")
    if t == "power":
        return f"power law, K {_fmt(m.get('K'))} Pa·sⁿ, n {_fmt(m.get('n'))}"
    if t in ("carreau", "cross"):
        return (f"{t.capitalize()}, μ₀ {_fmt(m.get('mu0'))} Pa·s, μ∞ {_fmt(m.get('mu_inf'))} Pa·s, "
                f"λ {_fmt(m.get('lam'))} s, n {_fmt(m.get('n'))}")
    return f"Newtonian, {_fmt(m.get('mu', 1.0))} Pa·s"


def _table(head, rows):
    h = "<table><tr>" + "".join(f"<th{' class=n' if i else ''}>{c}</th>" for i, c in enumerate(head)) + "</tr>"
    for r in rows:
        h += "<tr>" + "".join(f"<td{' class=n' if i else ''}>{c}</td>" for i, c in enumerate(r)) + "</tr>"
    return h + "</table>"


SHAPES = {"sphere": "sphere", "spheroid": "spheroid", "cylinder": "cylinder", "spherocylinder": "spherocylinder",
          "cube": "cube", "cuboid": "cuboid", "superellipsoid": "rounded box (superellipsoid)", "polyhedron": "polyhedron",
          "network": "bicontinuous network", "image": "voxels of the image"}


def write(out_dir, r):
    e = html.escape
    spec, plan, props = r["spec"], r["plan"], r["properties"]
    P = []
    P.append(f"<!doctype html><html lang='en'><head><meta charset='utf-8'><title>{e(r['name'])} — analysis report</title>"
             f"<style>{CSS}</style></head><body><div class='wrap'>")
    P.append(f"<h1>{e(r['name'])}</h1><div class='sub'>MPSim {e(r['version'])} · {e(r['created'])} · "
             f"elapsed {r['elapsed_s']:.0f} s · methods {e(_methods_short(r))}</div>")
    cc = r["check_counts"]
    P.append(f"<div class='note'>Verification: <span class='pass'>{cc['pass']} passed</span> · "
             f"<span class='warn'>{cc['warn']} warnings</span> · <span class='fail'>{cc['fail']} failed</span></div>")
    ls = r.get("loading_short")
    if ls:
        # solved as built short of the loading entered (5.16.0): said before any value
        ph = ", ".join(f"{e(p['name'])} {100 * p['reached']:.2f} of {100 * p['target']:.2f} %" for p in ls.get("phases") or [])
        P.append(f"<div class='note' style='border-left-color:#d97706;background:#fff7ed'><b>Solved at the loading reached: "
                 f"{100 * ls['reached']:.2f} vol% of particles, against {100 * ls['target']:.2f} vol% entered</b> ({ph}). "
                 + (f"The densest packing found holds {100 * ls['densest']:.2f} vol%"
                    + (f" ({ls['starts']} random starts)" if ls.get("starts") else "") + ". " if ls.get("densest") else "")
                 + (f"Random close packing of these spheres (Farr-Groot): {100 * ls['rcp']:.1f} vol%. " if ls.get("rcp")
                    else "")
                 + "The structure missed the loading entered; every value of this report is that of the loading reached.</div>")
    P.append("<div class='cards'>")
    for h in r["headline"]:
        d = ("xx/yy/zz " + " / ".join(_fmt(x) for x in h["diag"])) if h.get("diag") else (h.get("sub") or "")
        P.append(f"<div class='card'><div class='l'>{e(h['label'])}</div><div class='v'>{_fmt(h['value'])}</div>"
                 f"<div class='d'>{e(h['unit'] if h['unit'] != '-' else '')} {e(d)}</div></div>")
    P.append("</div>")

    # ---------------------------------------------------------------- input
    P.append("<h2>1. Input</h2><table><tr><th>Role</th><th>Name</th><th>Shape and size</th><th>Content</th><th>Principal properties</th></tr>")
    mp = spec["matrix"]["props"]
    P.append(f"<tr><td>Matrix</td><td>{e(spec['matrix']['name'])}</td><td>—</td><td class='n'>{_fmt(100*r['composition']['labels'][0]['vf'])} vol%</td>"
             f"<td>k {_fmt(mp['k'])} W/m·K, σ {_fmt(mp['sigma'])} S/m, εr {_fmt(mp['eps_r'])}, E {_fmt(mp['E'])} GPa, α {_fmt(mp['alpha'])} ppm/K</td></tr>")
    labs = r["composition"]["labels"]
    for li, t in enumerate(spec["labels"]):
        if t["kind"] == "matrix" and t.get("section"):
            sec, mp_ = t["section"], t["props"]
            P.append(f"<tr><td>Matrix region</td><td>{e(t['name'])}</td><td>{sec['axis']} {_fmt(100 * sec['from'])}–"
                     f"{_fmt(100 * sec['to'])} % of the edge</td><td class='n'>{_fmt(100 * labs[li]['vf'])} vol%</td>"
                     f"<td>k {_fmt(mp_['k'])} W/m·K, σ {_fmt(mp_['sigma'])} S/m, εr {_fmt(mp_['eps_r'])}, "
                     f"E {_fmt(mp_['E'])} GPa, α {_fmt(mp_['alpha'])} ppm/K</td></tr>")
    for ph in spec["phases"]:
        sz = ph["size_um"]
        own = ph.get("dists") or {}
        desc = ("voxels of the image" if ph["shape"] == "image" else f"{SHAPES[ph['shape']]}, d {_fmt(sz['d'])} µm") + \
               (" (volume-equivalent)" if ph.get("size_basis") == "volume" else "") + \
               (f", aspect ratio c/a {_fmt(sz.get('aspect'))}" if "aspect" in sz else "") + \
               (f", b/a {_fmt(sz.get('aspect_y'))}" if sz.get("aspect_y") not in (None, 1.0) else "") + \
               "".join(f"; {k}{_dist_text(dd, None if k.startswith('aspect') else sz.get(k))}" for k, dd in own.items()) + \
               (f", length {_fmt(sz.get('length'))} µm" if "length" in sz else "") + \
               _dist_text(ph["dist"], sz.get("d")) + \
               (f", orientation {ph['orientation']['mode']}" if ph["shape"] not in ("sphere", "network", "image") else "") + \
               (f", shell {_fmt(ph['shell']['thickness_um'])} µm" if ph.get("shell") else "") + \
               (f" × {_fmt(sz['ly'])} × {_fmt(sz['lz'])} µm" if "ly" in sz else "") +                (f", n {_fmt(sz['n'])}" if ph["shape"] == "superellipsoid" else "") +                (f", {sz.get('poly')}" if ph["shape"] == "polyhedron" else "") +               (f", R<sub>int</sub> {_fmt(ph['r_int'])} m²K/W" if ph.get("r_int") else "") +                (f", R<sub>c</sub> {_fmt(ph['r_contact'])} m²K/W" if ph.get("r_contact") else "") +                (f", in {ph['section']['axis']} {_fmt(100 * ph['section']['from'])}–{_fmt(100 * ph['section']['to'])} % "
                f"of the edge" if ph.get("section") else "")
        p = ph["props"]
        P.append(f"<tr><td>{'Pore phase' if ph['void'] else ('Network' if ph['shape'] == 'network' else 'Filler')}</td><td>{e(ph['name'])}</td><td>{desc}</td>"
                 f"<td class='n'>{_fmt(100*ph['vf'])} vol%</td><td>k {_fmt(p['k'])} W/m·K, σ {_fmt(p['sigma'])} S/m, εr {_fmt(p['eps_r'])}, "
                 f"E {_fmt(p['E'])} GPa, α {_fmt(p['alpha'])} ppm/K</td></tr>")
    P.append("</table>")

    # ------------------------------------------------------------------ RVE
    grid_ = " × ".join(str(v) for v in plan["shape"]) if plan.get("shape") else f"{plan['N']}³"
    P.append(f"<h2>2. RVE model</h2><p>Grid <b>{grid_}</b>, voxel size <b>{_fmt(plan['h_um'])} µm</b>, RVE edge length <b>{_fmt(plan['L_um'])} µm</b> "
             f"(accuracy level {e(plan['quality_label'])}, {plan['seeds']} independent realisation(s)). Recommended voxel size {_fmt(plan['recommended']['h_um'])} µm; "
             f"recommended edge length {_fmt(plan['recommended']['L_um'])} µm, governed by {e(plan['recommended']['reason'])}.</p>")
    for n in plan["notes"]:
        P.append(f"<div class='note'>{e(n)}</div>")
    rz = r["realisations"][0]
    mode = rz.get("contacts_mode") or "keep"
    if mode == "separate":
        ctxt = f"{rz['contacts_removed']} particle contacts were separated by clearing voxels to matrix (contacts = separate)."
    else:
        tp = rz.get("touching_pairs", 0) or 0
        ctxt = ((f"Particles were kept {rz.get('gap_vox') or 2:g} voxels apart where the loading allows "
                  f"(gap between particles). " if mode == "apart" else
                 "Particles may touch, never overlapping (gap between particles 0). ")
                + (f"{tp:,} voxel neighbour pairs of two particles remain, {rz.get('contact_faces', 0):,} across a face."
                   if tp else "No two particles touch at this resolution."))
    P.append(f"<p>Placement method: {e(rz['route'] or '-')}. {e(ctxt)}</p>")
    psz = rz.get("particle_sizes") or {}
    if psz:
        # 5.6.6: every dimension of the particles the structure holds against the input
        P.append("<p>Particle sizes of the first realisation against the input (the input sampled as the generator samples "
                 "it; number statistics unless stated; p: two-sample Kolmogorov-Smirnov test of the number distributions). "
                 "particles.csv and psa.csv in the run folder hold every particle and both distributions."
                 + (" After sintering the realised sizes are those of the spheres as drawn: larger than the powder's, because what the "
                    "approaching particles gave up is part of them and of their necks." if rz.get("sintered") else "") + "</p>"
                 "<table><tr><th>Phase</th><th>Dimension</th><th class='n'>Particles</th><th class='n'>Mean input / realised</th>"
                 "<th class='n'>CV input / realised</th><th class='n'>D50 by volume input / realised</th><th class='n'>p</th></tr>")
        for _i, pe in sorted(psz.items(), key=lambda kv: int(kv[0])):
            for dm in pe.get("dimensions") or []:
                si, sr = dm.get("input") or {}, dm.get("real") or {}
                un = " µm" if dm.get("unit") == "um" else ""
                P.append(f"<tr><td>{e(pe.get('name') or '')}</td><td>{e(dm['label'])}</td><td class='n'>{sr.get('count', '')}</td>"
                         f"<td class='n'>{_fmt(si.get('number_mean'))} / {_fmt(sr.get('number_mean'))}{un}</td>"
                         f"<td class='n'>{_fmt(si.get('cv'))} / {_fmt(sr.get('cv'))}</td>"
                         f"<td class='n'>{_fmt(si.get('d50v'))} / {_fmt(sr.get('d50v'))}{un}</td>"
                         f"<td class='n'>{_fmt((dm.get('ks') or {}).get('p'))}</td></tr>")
        P.append("</table>")
    sh = rz.get("sheared")
    if sh:
        fab = sh.get("fabric") or {}
        pp = fab.get("pairs_per_sphere") or []
        stxt = (f"Arrangement after shear flow: the random packing was sheared in the resin to a strain of "
                f"{_fmt(sh['strain'])} by particle dynamics (flow along x, velocity gradient through z, {sh['n']:,} spheres, "
                f"{e(sh.get('backend') or '')}, {_fmt(sh.get('seconds'))} s); across the flow the spheres moved "
                f"{_fmt(sh.get('moved_um'))} µm (median), and {_fmt(sh.get('separation_um'))} µm on average to restore the "
                f"packing's gap.")
        if len(pp) == 3 and fab.get("random") and fab.get("sheared"):
            # a packing with no close pair has no tilt (None)
            tilt = lambda f: "–" if f is None else f"{f:+.3f}"                       # noqa: E731
            stxt += (f" Close pairs (surfaces within 5 % of their radii): {_fmt(pp[0])} per sphere in the random packing, "
                     f"{_fmt(pp[2])} after the flow; their tilt ⟨n_x n_z⟩ {tilt(fab['random'][0][2])} → "
                     f"{tilt(fab['sheared'][0][2])} (0 at random, below 0 along the flow's compression axis).")
        P.append(f"<p>{stxt}</p>")
    pz = rz.get("pressed")
    if pz:
        side = {"xy": "x and y free", "x": "x free, y held", "none": "x and y held"}.get(pz.get("lateral"), pz.get("lateral"))
        ptxt = (f"Arrangement after compression: the periodic RVE was shortened by {_fmt(100 * pz['compression'])} % along z "
                f"({side}) while its resins flowed - three-dimensional creeping flow of every resin on the voxels, the "
                f"filler spheres rigid, the pores a compressible gas - in {pz['steps']} steps; box "
                + " × ".join(_fmt(v) for v in pz["box0_um"]) + " → " + " × ".join(_fmt(v) for v in pz["box_um"])
                + f" µm, axial stress at the end {_fmt(-pz['series']['sigma_zz_Pa'][-1])} Pa by the resin's flow on the voxels"
                + (f"; {_fmt(-pz['contact']['sigma_zz_Pa'][-1])} Pa by particle dynamics with lubrication films of their real width "
                   f"and frictional contacts (friction coefficient {_fmt(pz['contact']['mu_f'])})" if pz.get("contact") else "") + ".")
        if (pz.get("pore_fraction") or [0])[0] > 0:
            ptxt += f" Pores {_fmt(100 * pz['pore_fraction'][0])} → {_fmt(100 * pz['pore_fraction'][1])} vol%."
        cu = pz.get("cure")
        if cu:
            stop = {"compressed": "the compression was reached", "gelled": "every resin gelled first",
                    "time": "the longest time passed first", "stalled": "the press stalled",
                    "steps": "the step limit was reached"}.get(cu.get("stop"), cu.get("stop"))
            ptxt += (f" The resins cured meanwhile at a mould temperature of {_fmt(cu['mold_C'])} °C "
                     f"(Kamal-Sourour kinetics, Castro-Macosko viscosity; exchange time with the mould "
                     f"{_fmt(cu['tau_s'])} s for a {_fmt(cu['part_mm'])} mm part), the press closing "
                     + (f"at no more than {_fmt(cu['stress_Pa'])} Pa" if cu.get("control") == "stress"
                        else f"at {_fmt(pz['rate_1_s'])} 1/s")
                     + f"; after {_fmt(cu['time_s'][-1])} s {stop}: "
                     + "; ".join(f"{e(n)} α {_fmt(v['alpha'][-1])} (gel {_fmt(v['gel'])}"
                                 + (", gelled)" if v.get("gelled") else f", {_fmt(v['eta_Pa_s'][-1])} Pa·s)")
                                 for n, v in (cu.get("resins") or {}).items())
                     + f"; temperature {_fmt(max(cu['T_C']))} °C at most.")
        P.append(f"<p>{e(ptxt)}</p>")
    sz_ = rz.get("sintered")
    if sz_:
        s_ = sz_["series"]
        side = {"free": "free to shrink", "film": "shrinking along z only (a film on a substrate)", "fixed": "held at its size"}[sz_["constraint"]]
        P.append("<p>" + e(
            f"Arrangement after sintering: {sz_['n']} spheres, apart in the liquid at {_fmt(100 * sz_['phi0'])} vol%, "
            + ("one cell of a periodic array in contact" if sz_.get("array") else
               f"brought to {_fmt(100 * sz_['green'])} vol% as the liquid left ({_fmt(sz_.get('z0'))} contacts per particle)")
            + ", then sintered over " + " → ".join(f"{_fmt(b)} °C at {_fmt(a)} min" for a, b in sz_["profile"][:8])
            + (" …" if len(sz_["profile"]) > 8 else "") + f", {side}"
            + (f", rate factor {_fmt(sz_['rate'])}" if sz_["rate"] != 1 else "")
            + (", stopped at the relative density asked for" if sz_.get("stopped_at_density") else "")
            + f". Relative density {_fmt(100 * sz_['density'])} %, necks of {_fmt(sz_['neck_mean'])} of the particle radius on average "
              f"({_fmt(sz_['neck_um'])} µm; {_fmt(sz_['contacts_per_particle'])} contacts per particle), linear shrinkage "
            + " / ".join(_fmt(100 * v) for v in sz_["shrink"]) + " % (x / y / z), box " + " × ".join(_fmt(v) for v in sz_["box0_um"]) + " → "
            + " × ".join(_fmt(v) for v in sz_["box_um"]) + " µm."
            + (f" The particles (one grain each) grew to {_fmt(sz_['grain'])} times their mean size; the box is drawn at the size it started with, since all rates "
               "are scaled with the growth." if (sz_.get("grain") or 1) > 1.005 else "")
            + (" " + ", ".join(sz_["inert"]) + (" does not sinter here and holds the particles around it back (an inert inclusion)." if len(sz_["inert"]) == 1
                                                   else " do not sinter here and hold the particles around them back (inert inclusions).") if sz_.get("inert") else "")) + "</p>")
        P.append(_svg_lines([("Mean", [v / 60 for v in s_["time_s"]], s_["neck"], "#0b62c4", ""),
                             ("90 % below", [v / 60 for v in s_["time_s"]], s_["neck_p90"], "#e8590c", "5 4"),
                             ("10 % below", [v / 60 for v in s_["time_s"]], s_["neck_p10"], "#1a7f37", "5 4")],
                            "Time (min)", "Neck radius / particle radius", ymin=0))
        P.append(_svg_lines([("Relative density", [v / 60 for v in s_["time_s"]], [100 * v for v in s_["density"]], "#8250df", "")],
                            "Time (min)", "Relative density (%)"))
        P.append(_table(["Sintering constants", "Surface δD₀ (m³/s), Q (kJ/mol)", "Grain boundary δD₀, Q", "Lattice D₀ (m²/s), Q",
                         "Surface energy (J/m²)", "Atom (10⁻²⁹ m³)", "Dihedral angle (°)", "Particle growth K₀ (m²/s), Q"],
                        [[e(n_ + " (inert inclusion)")] + ["–"] * 7 if n_ in (sz_.get("inert") or []) else
                         [e(n_), f"{_fmt(c_['sint_dDs'])}, {_fmt(c_['sint_Qs'])}", f"{_fmt(c_['sint_dDb'])}, {_fmt(c_['sint_Qb'])}",
                          f"{_fmt(c_['sint_Dv'])}, {_fmt(c_['sint_Qv'])}" if c_.get("sint_Dv") else "–", _fmt(c_["sint_gamma"]), _fmt(c_["sint_omega"]),
                          _fmt(c_.get("sint_psi")), f"{_fmt(c_['sint_Kg'])}, {_fmt(c_['sint_Qg'])}" if c_.get("sint_Kg") else "–"]
                         for n_, c_ in sz_["constants"].items()]))
    dtxt = _dispersion_text(r["spec"].get("rve"))
    dz = rz.get("dispersion") or {}
    if dtxt:
        if dz.get("mode") == "clusters":
            dtxt += (f" Realised: {_fmt(100 * dz['share_realised'])} % of the particle volume centred in the clusters; "
                     f"by voxels {_fmt(100 * dz['vf_in'])} vol% inside them and {_fmt(100 * dz['vf_out'])} vol% between "
                     f"them (asked {_fmt(100 * dz['vf_in_target'])} and {_fmt(100 * dz['vf_out_target'])}).")
        elif dz.get("mode") == "gradient":
            dtxt += f" Realised ratio {_fmt(dz.get('ratio'))} (straight line through the loading profile of the voxels)."
        elif dz.get("mode") == "region":
            dtxt += f" Realised loading in the region {_fmt(100 * dz.get('vf_in_region', 0))} vol%."
        P.append(f"<p>Particle dispersion: {e(dtxt)}</p>")
    P.append(_table(["Region", "Kind", "Volume fraction", "Mass fraction"],
                    [[e(l["name"]), e(l["kind"]), _fmt(100 * l["vf"], "%"), _fmt(100 * l["wt"], "%")] for l in r["composition"]["labels"]]))
    P.append(f"<p>Density {_fmt(r['composition']['density'])} g/cm³ · specific heat {_fmt(r['composition']['cp'])} J/kg·K"
             f" · porosity {_fmt(100*r['composition']['porosity'])} %</p>")

    # -------------------------------------------------------------- results
    P.append("<h2>3. Results</h2>")
    if "porosity" in props:
        p = props["porosity"]
        P.append("<h3>Porosity</h3>" + _table(["Quantity", "Value"], [
            ["Total porosity", _fmt(100 * p["total"], "%")], ["Open porosity (spanning the periodic cell)", _fmt(100 * p["open"], "%")],
            ["Closed porosity", _fmt(100 * p["closed"], "%")],
            ["Connected along x / y / z", " ".join("●" if p["connected_axes"].get(a) else "○" for a in "xyz")]]))
    for key in ("thermal", "electrical", "dielectric", "magnetic"):
        if key not in props:
            continue
        p = props[key]
        P.append(f"<h3>{e(p['title'])} [{e(p['unit'])}]</h3>")
        rows = []
        for i, d in enumerate("xyz"):
            v = p["diag"][i]
            if v is None:
                continue
            ci = p["ci95"][i] if p.get("ci95") else None
            fv = (p.get("fv_diag") or [None] * 3)[i]
            rows.append([f"{d}{d}", _fmt(v), ("±" + _fmt(ci)) if ci else "—", _fmt(fv)])
        solved = [d for d, v in zip("xyz", p["diag"]) if v is not None and v == v]
        mlab = ("isotropic mean" if len(solved) == 3 else f"along {solved[0]} (one direction solved)" if len(solved) == 1
                else f"mean of {' and '.join(solved)} (the directions solved)")
        rows.append([f"<b>{mlab}</b>", f"<b>{_fmt(p['iso'])}</b>", "", _fmt(p.get("fv_iso"))])
        xc_fe = p.get("xc_method") == "fe"
        meth = ((p.get("stats") or [{}])[0] or {}).get("method")
        prim = {"fe": "PuMA FE", "fv": "PuMA FV", "fv-film": "Film FV", "tet-fe": "Body-fitted tetrahedral FE",
                }.get(meth, "Body-fitted tetrahedral FE" if str(meth or "").startswith("tet-fe") else "Periodic FV")
        other = "PuMA periodic FE" if xc_fe else "Independent periodic FV"
        P.append(_table(["Component", prim, "95 % CI", other], rows))
        if p.get("fv_iso"):
            P.append(f"<p>The same RVE solved with {'PuMA periodic finite elements' if xc_fe else 'an independent periodic finite-volume discretisation'} "
                     f"gives {_fmt(p['fv_iso'])} ({100*(p['fv_iso']/p['iso']-1):+.1f} %). The interval between both values bounds the "
                     f"discretisation error at this resolution and narrows as the resolution increases; on converged references the "
                     f"finite-volume value was the closer one.</p>")
        rs = p.get("resolution")
        if rs:
            P.append(f"<p>Resolution check: the same particles drawn on a {rs.get('grid_fine') or str(rs['N_fine']) + '³'} grid "
                     f"instead of {rs.get('grid') or str(rs['N']) + '³'} give "
                     f"{_fmt(rs['fine'])} in {rs['direction']} ({100*rs['change']:+.2f} % against {_fmt(rs['base'])}); "
                     + (f"extrapolated to fine voxels {_fmt(rs['extrapolated'])}.</p>" if rs.get("extrapolated") is not None
                        else f"not extrapolated: {e(rs.get('extrapolation_note') or 'the change is too large')}.</p>"))
        der = p.get("derived") or {}
        # the layer values of the mean k (of the directions solved) and, when z was solved beside another, of k_z
        z_row = "area_resistance_z_mm2K_W" in der or "capacitance_z_pF_mm2" in der
        dg = p.get("diag") or [None] * 3
        no_y = not (dg[1] is not None and math.isfinite(dg[1]))
        names = {"resistivity_mK_W": ("Thermal resistivity", "m·K/W"),
                 "area_resistance_mm2K_W": ("Area-specific thermal resistance (mean k)" if z_row else "Area-specific thermal resistance", "mm²·K/W"),
                 "area_resistance_z_mm2K_W": ("Area-specific thermal resistance (through-plane z)", "mm²·K/W"),
                 "diffusivity_mm2_s": ("Thermal diffusivity", "mm²/s"), "volumetric_heat_capacity_MJ_m3K": ("Volumetric heat capacity", "MJ/m³·K"),
                 "resistivity_ohm_m": ("Electrical resistivity", "Ω·m"), "sheet_resistance_ohm_sq": ("Sheet resistance", "Ω/sq"),
                 "capacitance_pF_mm2": ("Capacitance per area (mean)" if z_row else "Capacitance per area", "pF/mm²"), "capacitance_z_pF_mm2": ("Capacitance per area (z)", "pF/mm²"),
                 "anisotropy_inplane_over_z": ("Anisotropy ratio xx : zz" if no_y else "Anisotropy ratio (xx+yy)/2 : zz", "-")}
        drows = [[names[k][0], _fmt(v, names[k][1])] for k, v in der.items() if k in names]
        if drows:
            P.append(f"<p>Layer-based quantities refer to a thickness of {_fmt(der.get('thickness_mm'))} mm.</p>" + _table(["Derived quantity", "Value"], drows))
        if key == "dielectric":
            P.append(f"<p>Dissipation factor tan δ (energy-weighted, first order): {_fmt(p['tan_d_iso'])}</p>")
        if p.get("knudsen"):
            kn = p["knudsen"]
            P.append(f"<p>Rarefied gas in the pores: mean pore diameter {_fmt(kn['d_pore_um'])} µm, mean free path {_fmt(kn['mean_free_path_nm'])} nm, "
                     f"Kn = {_fmt(kn['knudsen_number'])} ({e(kn['regime'])} regime); the gas conductivity was multiplied by {_fmt(kn['gas_factor'])} (Kaganer).</p>")
        fs = (p.get("field_stats") or {})
        if fs.get("enhancement"):
            P.append(_table(["Region", "Mean |E|/E₀", "99th percentile", "Maximum"],
                            [[e(s["label"]), _fmt(s["mean"]), _fmt(s["p99"]), _fmt(s["max"])] for s in fs["enhancement"]]))
        P.append(_table(["Reference model", "Value"], [[e(n), _fmt(v)] for n, v in p["refs"].items()]))
        if p.get("contacts"):
            P.append("<p>Contact resistance between touching particles (every pair of fillers; a pair that was not set "
                     "takes the mean of both fillers' own values)</p>" +
                     _table(["Pair", "R<sub>c</sub> [m²K/W]", "Set for the pair", "Contact voxel faces"],
                            [[e(" – ".join(c["names"])), _fmt(c["r_c"]), "●" if c["set"] else "○", f"{c['faces']:,}"]
                             for c in p["contacts"]]))
    if "cte" in props:
        p = props["cte"]
        c = p["constants"]
        P.append("<h3>Elasticity and thermal expansion</h3>")
        P.append(_table(["Quantity", "x", "y", "z"], [
            ["α [ppm/K]"] + [_fmt(v) for v in p["alpha"][:3]], ["E [GPa]"] + [_fmt(v) for v in c["E"]],
            ["G (yz / xz / xy) [GPa]"] + [_fmt(v) for v in c["G"]],
            ["ν (xy / yz / zx)", _fmt(c.get("nu_xy")), _fmt(c.get("nu_yz")), _fmt(c.get("nu_zx"))]]))
        P.append(_table(["Average", "K [GPa]", "G [GPa]"], [["Voigt", _fmt(c.get("K_voigt")), _fmt(c.get("G_voigt"))],
                                                            ["Reuss", _fmt(c.get("K_reuss")), _fmt(c.get("G_reuss"))],
                                                            ["Hill", _fmt(c["K_hill"]), _fmt(c["G_hill"])]]))
        P.append(f"<p>Volumetric mean α {_fmt(p['alpha_vol'])} ppm/K · Hill Young's modulus {_fmt(c['E_hill'])} GPa, Poisson's ratio {_fmt(c['nu_hill'])} · "
                 f"universal anisotropy index A<sup>U</sup> = {_fmt(c.get('anisotropy_index'))} (zero for isotropy).</p>")
        P.append(_table(["Reference model (α, ppm/K)", "Value"], [[e(n), _fmt(v)] for n, v in p["refs"].items()]))
        at = p.get("above_tg")
        if at:
            ca = at["constants"]
            av = sum(at["alpha"][:3]) / 3.0
            P.append(f"<p>Above Tg (rubbery: {e(', '.join(at['rubbery']))}; ν 0.45, B-bar elements)</p>" +
                     _table(["Quantity", "Below Tg", "Above Tg"],
                            [["α volumetric mean [ppm/K]", _fmt(p["alpha_vol"]), _fmt(av)],
                             ["α xx / yy / zz", " / ".join(_fmt(v) for v in p["alpha"][:3]), " / ".join(_fmt(v) for v in at["alpha"][:3])],
                             ["Hill E [GPa]", _fmt(c["E_hill"]), _fmt(ca["E_hill"])]]))
        P.append("<p>Stiffness matrix C* [GPa] (Voigt order xx, yy, zz, yz, xz, xy)</p><table>" +
                 "".join("<tr>" + "".join(f"<td class='n'>{_fmt(v)}</td>" for v in row) + "</tr>" for row in p["C"]) + "</table>")
        ss = p.get("stress_stats") or {}
        if ss.get("von_mises"):
            hyd = {s["label"]: s for s in ss.get("hydrostatic", [])}
            P.append(f"<p>Thermal stresses for ΔT = {_fmt(p['delta_T'])} K under zero macroscopic strain [MPa]</p>" +
                     _table(["Region", "Mean von Mises", "99th percentile", "Maximum", "Mean hydrostatic"],
                            [[e(s["label"]), _fmt(s["mean"]), _fmt(s["p99"]), _fmt(s["max"]), _fmt(hyd.get(s["label"], {}).get("mean"))]
                             for s in ss["von_mises"]]))
    if "mechtest" in props:
        p = props["mechtest"]
        st = p["state"]
        side = "confined sides (uniaxial strain)" if st["lateral"] == "confined" else "free sides (uniaxial stress)"
        P.append("<h3>Mechanical test</h3>")
        P.append(f"<p>{e(st['mode'].capitalize())} along {st['axis']}, {side}, controlled by {e(st['control'])} "
                 f"({_fmt(st['value'])}); specimen length {_fmt(st['length_mm'])} mm, loaded area "
                 f"{_fmt(st['area_mm2'])} mm². Linear elastic: the force-displacement line is straight.</p>")
        rows = [["Apparent modulus [GPa]", _fmt(p["modulus_mean_GPa"])], ["Force [N]", _fmt(st["force_N"])],
                ["Displacement [µm]", _fmt(st["displacement_um"])], ["Engineering stress [MPa]", _fmt(st["stress_MPa"])],
                ["Engineering strain [%]", _fmt(100 * st["strain"])]]
        for k, v in (st.get("poisson") or {}).items():
            rows.append([f"Poisson's ratio ν<sub>{k}</sub>", _fmt(v)])
        for k, v in (st.get("lateral_stress_MPa") or {}).items():
            rows.append([f"Lateral stress σ<sub>{k}{k}</sub> held by the platens [MPa]", _fmt(v)])
        on = p.get("onset")
        if on:
            rows.append([f"Load at the matrix strength {_fmt(on['strength_MPa'])} MPa (0.1 % of the matrix) [N]",
                         _fmt(on["force_N"])])
        P.append(_table(["Quantity", "Value"], rows))
        vm = (p.get("stats") or {}).get("von_mises") or []
        if vm:
            P.append("<p>von Mises stress by region at the test load [MPa]</p>" +
                     _table(["Region", "Mean", "99th percentile", "Maximum"],
                            [[e(s["label"]), _fmt(s["mean"]), _fmt(s["p99"]), _fmt(s["max"])] for s in vm]))
    if "thermomech" in props:
        p = props["thermomech"]
        o = p.get("options") or {}
        sup = {"free": "free film", "held": "held flat",
               "substrate": f"on {(o.get('substrate') or {}).get('name', 'a substrate')} "
                            f"({_fmt((o.get('substrate') or {}).get('thickness_um'))} µm)"}.get(o.get("support"), o.get("support"))
        P.append("<h3>Thermal stress and warpage</h3>")
        P.append(f"<p>The film, stress-free at {_fmt(o.get('T_ref'))} °C, with its bottom face at {_fmt(o.get('T_bottom'))} °C "
                 f"and its top face at {_fmt(o.get('T_top'))} °C, {e(sup)}. Steady heat flow through the film, every voxel's "
                 f"thermal strain from its own temperature (α1 below its Tg, α2 above, with the rubbery modulus), the "
                 f"film released by classical laminate theory. Warpage over a span of {_fmt(p['span_mm'])} mm; negative: "
                 f"the edges rise.</p>")
        rows = [["Warpage [µm]", _fmt(p["warpage_um"])], ["Curvature κ [1/m]", _fmt(p["kappa_1_m"])],
                ["In-plane strain of the bottom face [µε]", _fmt(1e6 * p["eps0"])],
                ["Temperature in the film [°C]", f"{_fmt(p['T_min'])} … {_fmt(p['T_max'])}"],
                ["Heat flux through the film [W/m²]", _fmt(p["q_W_m2"])], ["Through-thickness k [W/m·K]", _fmt(p["k_eff"])]]
        if p.get("substrate_stress"):
            rows.append(["Substrate stress, top / bottom face [MPa]",
                         f"{_fmt(p['substrate_stress']['top_MPa'])} / {_fmt(p['substrate_stress']['bottom_MPa'])}"])
        if p.get("uniform"):
            rows.append(["Warpage at the uniform mean temperature [µm]", _fmt(p["uniform"]["warpage_um"])])
        P.append(_table(["Quantity", "Value"], rows))
        st = list((p.get("stress_stats") or {}).values())
        if st:
            P.append("<p>Stresses by region after the release [MPa]</p>" +
                     _table(["Region", "Mean von Mises", "von Mises 99.9 %", "Largest principal 99.9 %",
                             "Peeling |σzz| 99.9 %", "Mean T [°C]"],
                            [[e(x["name"]), _fmt(x["vm_mean"]), _fmt(x["vm_p999"]), _fmt(x["p1_max"]), _fmt(x["szz_p999"]),
                              _fmt(x["T_mean"])] for x in st]))
    if "joule" in props:
        p = props["joule"]
        P.append("<h3>Joule heating</h3>")
        if p.get("error"):
            P.append(f"<p>Not computed: {e(p['error'])}.</p>")
        else:
            cur = p.get("control") == "current"
            P.append(f"<p>Direct current through the film between its faces, driven by the "
                     f"{'current density' if cur else 'voltage'}; each step solved to a steady state (potential with every "
                     f"voxel's conductivity at its temperature, Joule heat, temperature; to 1 mK). The faces at "
                     f"{_fmt(p['T_amb'])} °C + {_fmt(p['R_th'])} K·m²/W × the heat per area."
                     + (f" The sweep stopped: {'thermal runaway' if p.get('stopped') == 'runaway' else 'above 1000 °C'}."
                        if p.get("stopped") else "") + "</p>")
            P.append(_table(["J [A/m²]", "V [V]", "R [Ω·mm²]", "Heat [W/m²]", "Faces [°C]", "Peak [°C]", "State"],
                            [[_fmt(x["J_A_m2"]), _fmt(x["V"]), _fmt((x["R_ohm_m2"] or 0) * 1e6), _fmt(x["P_W_m2"]),
                              _fmt(x["T_sink"]), _fmt(x["T_max"]), e(x["status"])] for x in p["steps"]]))
            lu = p.get("lumped")
            if lu:
                P.append(f"<p>As one resistor R(T) = R<sub>20</sub> (1 + a (T - 20 °C)): a = {_fmt(lu['tcr_eff'])} 1/K, "
                         f"R<sub>20</sub> = {_fmt(lu['R20_ohm_m2'] * 1e6)} Ω·mm²"
                         + (f"; a set current runs away above J ≈ 1/√(a R<sub>20</sub> R<sub>th</sub>) = "
                            f"{_fmt(lu['J_crit_A_m2'])} A/m²" if lu.get("J_crit_A_m2") else "") + ".</p>")
    if "via" in props:
        p = props["via"]
        P.append("<h3>Through via filled with this composite</h3>")
        P.append(f"<p>A hole of {_fmt(p['hole_d_um'])} µm through {_fmt(p['length_mm'])} mm (aspect ratio "
                 f"{_fmt(p['aspect_ratio'])}:1), its wall plated {_fmt(p['plating_um'])} µm at the ends and "
                 f"{_fmt(p['throw'] * p['plating_um'])} µm in the middle (throwing power {_fmt(p['throw'])}), the rest filled "
                 f"with {'this composite' if p['fill_from'] == 'rve' else 'a fill'} of σ = {_fmt(p['sigma_fill_S_m'])} S/m "
                 f"(wall {_fmt(p['sigma_wall_S_m'])} S/m); {e(p['layout_text'])}, pitch {_fmt(p['pitch_um'])} µm, laminate "
                 f"εr {_fmt(p['eps_r'])}, tan δ {_fmt(p['tan_d'])}, ports {_fmt(p['z_ref'])} Ω.</p>")
        P.append(_table(["Quantity", "Value"], [
            ["DC resistance per via", f"{_fmt(p['R_dc_mohm'])} mΩ"],
            ["Wall alone (no fill)", f"{_fmt(p['R_dc_wall_only_mohm'])} mΩ"],
            ["Share of the DC current in the fill", f"{_fmt(100 * p['fill_share_dc'])} %"],
            ["Loop with the return vias, DC", f"{_fmt(p['loop_R_dc_mohm'])} mΩ"],
            ["Characteristic impedance (lossless)", f"{_fmt(p['Z0_lossless_ohm'])} Ω"],
            ["Delay through the board", f"{_fmt(p['delay_ps'])} ps"],
            ["Skin depth = wall (mid-hole) above", f"{_fmt(p['f_wall_Hz'] / 1e6)} MHz"],
            [f"At {_fmt(p['f_ref'] / 1e9)} GHz: via resistance, loop inductance",
             f"{_fmt(p['at_ref']['R_via_mohm'])} mΩ, {_fmt(p['at_ref']['L_loop_pH'])} pH"],
            [f"At {_fmt(p['f_ref'] / 1e9)} GHz: S21, S11", f"{_fmt(p['at_ref']['S21_dB'])} dB, {_fmt(p['at_ref']['S11_dB'])} dB"]]))
        P.append(_svg_lines([("via resistance", p["freq_hz"], [x * 1e3 for x in p["R_via_ohm"]], "#d1242f", "")],
                            "frequency [Hz]", "resistance of one via [mΩ]", xlog=True, ylog=True))
        P.append(_svg_lines([("S21", p["freq_hz"], p["S21_dB"], "#0969da", ""), ("S11", p["freq_hz"], p["S11_dB"], "#8250df", "4 3")],
                            "frequency [Hz]", "S-parameters [dB]", xlog=True))
        P.append(_table(["Wall at the ends [µm]", "in the middle [µm]", "DC per via [mΩ]", "wall alone [mΩ]", "fill share DC",
                         f"R at {_fmt(p['f_ref'] / 1e9)} GHz [mΩ]", f"S21 at {_fmt(p['f_ref'] / 1e9)} GHz [dB]"],
                        [[_fmt(s["t_um"]), _fmt(s["t_mid_um"]), _fmt(s["R_dc_mohm"]), _fmt(s["R_dc_wall_only_mohm"]),
                          f"{_fmt(100 * s['fill_share_dc'])} %", _fmt(s["R_ref_mohm"]), _fmt(s["S21_ref_dB"])] for s in p["sweep"]]))
        P.append("<p>The via as a transmission line along its axis (quasi-TEM): the Bessel solution of the plated wall "
                 "around the fill for its internal impedance, the cross-section's capacitance by the multipole method, "
                 "slices along the via cascaded. Not included: pads, antipads and planes of the stack-up and the "
                 "transitions to traces (a 3D full-wave problem), the proximity effect between vias, the frequency "
                 "dependence of the fill and of the laminate.</p>")
        if p.get("stress"):
            st = p["stress"]
            m = st["main"]
            mt = st["materials"]
            P.append(f"<h4>Thermal stress (ΔT {_fmt(st['dT'])} K, {_fmt(st['T_free'])} → {_fmt(st['T_use'])} °C)</h4>")
            P.append(_table(["Quantity", "Value"], [
                ["Substrate, radial tension at the interface, mid-height", f"{_fmt(m['mid']['rr'])} MPa"],
                ["Substrate top surface, largest principal 1 / 5 / 10 µm from the hole", " / ".join(_fmt(v) for v in m["top_p1"][:4:1][:1] + m["top_p1"][2:4]) + " MPa"],
                ["Wall von Mises stress, mid-height", f"{_fmt(m['wall_mises_mid'])} MPa"],
                ["Top of the via against the substrate far away", f"{_fmt(m['top_dz_nm'])} nm"],
                ["Mid-height against the concentric-cylinder solution", f"{_fmt(100 * st['lame_dev'])} %"]]))
            rows = []
            names = {"fill": "this via", "none": "conformal (empty)", "cu": "fully plated"}
            for k, arr in (st.get("compare") or {}).items():
                for c in arr:
                    rows.append([names.get(k, k), _fmt(c["t_um"]), _fmt(c["mid"]["rr"]), _fmt(c["top_p1"][2]), _fmt(c["wall_mises_mid"]),
                                 _fmt(c["top_dz_nm"])])
            if rows:
                P.append(_table(["Via", "Wall [µm]", "Mid-height [MPa]", "Top 5 µm [MPa]", "Wall von Mises [MPa]", "Top Δz [nm]"], rows))
            P.append(f"<p>Axisymmetric linear elastic finite elements (9-node quadrilaterals) on half the via; wall E "
                     f"{_fmt(mt['wall']['E_GPa'])} GPa, ν {_fmt(mt['wall']['nu'])}, α {_fmt(mt['wall']['alpha_ppm'])} ppm/K; substrate E "
                     f"{_fmt(mt['sub']['E_GPa'])} GPa, ν {_fmt(mt['sub']['nu'])}, α {_fmt(mt['sub']['alpha_ppm'])} ppm/K"
                     + (f"; core E {_fmt(mt['fill']['E_GPa'])} GPa, ν {_fmt(mt['fill']['nu'])}, α {_fmt(mt['fill']['alpha_ppm'])} ppm/K"
                        if mt.get("fill") else "; empty core") +
                     ". Not included: plasticity and creep of the copper, debonding, pads and build-up layers.</p>")
    if "viscosity" in props:
        p = props["viscosity"]
        P.append("<h3>Viscosity and flowability of the uncured compound</h3>")
        P.append(f"<p>Rigid filler fraction φ = {_fmt(100 * p['phi'])} vol%"
                 + (f", bubbles {_fmt(100 * p['bubbles'])} vol%" if p.get("bubbles") else "")
                 + f". Best estimate of the relative viscosity μ/μ<sub>resin</sub> = <b>{_fmt(p['mu_r'])}</b> ({e(p['basis'])}).</p>")
        if p.get("from_image"):
            P.append("<p>The structure is an image: its touching particles were separated by a periodic watershed of the "
                     "distance to their surface, and the particle dynamics, the maximum packing fraction, the closed forms "
                     "and the settling take them as spheres of their volume-equivalent diameters (their shapes are not "
                     "kept there); the RVE flow solve, when it runs, takes the image itself.</p>")
            P.append(_table(["Filler", "Particles", "Mean diameter (µm)", "D10 / D50 / D90 by volume (µm)"],
                            [[e(s["name"]), str(s["n_particles"]), _fmt(s["eqd_um_mean"]),
                              " / ".join(_fmt(x) for x in s["eqd_um_d10_d50_d90_volume"])]
                             for s in p["from_image"].values()]))
        sh = p.get("shear") or {}
        rows = [[f"Simple shear {k}", _fmt(sh.get(k))] for k in ("yz", "xz", "xy") if sh.get(k) is not None]
        if p.get("extension") is not None:
            rows.append(["Uniaxial extension (as a shear viscosity)", _fmt(p["extension"])])
        if p.get("mu_r_rve") is not None:
            rows.append(["<b>RVE mean</b>" + (f" ± {_fmt(p['ci95'])} (95 % CI)" if p.get("ci95") else ""),
                         f"<b>{_fmt(p['mu_r_rve'])}</b>"])
            P.append(_table(["Stokes flow solve on the RVE", "μ/μ<sub>resin</sub>"], rows))
        elif p.get("rve_skipped"):
            P.append(f"<p>The Stokes flow solve on the RVE was not run: {e(p['rve_skipped'])}.</p>")
        P.append(_table(["Closed-form model", "μ/μ<sub>resin</sub>"], [[e(n), _fmt(v)] for n, v in p["refs"].items()]))
        jm = p.get("jamming") or {}
        P.append(f"<p>Maximum packing fraction φ<sub>m</sub> = {_fmt(p['phi_m'])} ({e(p['phi_m_basis'])}"
                 + (f"; {jm.get('n_particles')} particles of the same mix jammed in {_fmt(jm.get('seconds'))} s, "
                    f"raw {_fmt(jm.get('phi_m_raw'))} × calibration {_fmt(jm.get('calibration'))}" if jm else "")
                 + f"). Intrinsic viscosity [η] = {_fmt(p['eta'])} ({e(p['eta_basis'])})."
                 + (f" The φ<sub>m</sub> that makes Krieger-Dougherty reproduce the RVE value: {_fmt(p.get('kd_phi_m_fit'))}."
                    if p.get("kd_phi_m_fit") is not None else "") + "</p>")
        mrows = []
        if p.get("farr_groot") is not None:
            mrows.append(["Farr-Groot random close packing (spheres)", _fmt(p["farr_groot"])])
        dw = p.get("desmond_weeks")
        if dw:
            mrows.append([f"Desmond-Weeks (δ {_fmt(dw['delta'])}, S {_fmt(dw['skewness'])}"
                          + ("" if dw["in_range"] else ", outside its fitted range δ ≤ 0.4") + ")", _fmt(dw["phi"])])
        if p.get("kd_alt") is not None:
            mrows.append([f"Krieger-Dougherty for {'frictionless' if p.get('friction') else 'frictional'} particles "
                          f"(φm {_fmt(p['phi_m_alt'])})", _fmt(p["kd_alt"])])
        if mrows:
            P.append(_table(["Maximum packing and its effect", "Value"], mrows))
        c = p["curve"]
        P.append(_svg_lines([("Krieger-Dougherty", c["phi"], c["kd"], "#0b62c4", "")]
                            + ([("KD, other friction case", c["phi"], c["kd_alt"], "#0b62c4", "2 3")] if c.get("kd_alt") else [])
                            + [
                             ("Maron-Pierce", c["phi"], c["mp"], "#e36209", "6 4"),
                             ("Hashin-Shtrikman lower bound", c["phi"], c["hs"], "#1a7f37", "2 3"),
                             ("Batchelor", c["phi"], c["batchelor"], "#8c959f", "4 3")],
                            "Filler volume fraction φ", "μ/μresin", ylog=True, ymin=1))
        fl = p["flow"]
        P.append(f"<p>Flow curve (resin: {e(_flow_model(fl['model']))}" + (f", yield stress {_fmt(fl['yield_Pa'])} Pa" if fl.get("yield_Pa") else "")
                 + f"); at {_fmt(p['gd_ref'])} 1/s the resin has {_fmt(p['mu_resin_ref'])} Pa·s and the compound "
                 f"<b>{_fmt(p['mu_compound_ref'])} Pa·s</b>.</p>")
        P.append(_svg_lines([("Compound", fl["gd"], fl["mu_compound"], "#0b62c4", ""),
                             ("Resin", fl["gd"], fl["mu_resin"], "#8c959f", "6 4")],
                            "Shear rate (1/s)", "Viscosity (Pa·s)", xlog=True, ylog=True))
        uf = p["underfill"]
        P.append(_table(["Capillary underfill (Washburn, parallel plates)", "Value"], [
            ["Gap / flow length", f"{_fmt(uf['gap_um'])} µm / {_fmt(uf['length_mm'])} mm"],
            ["Surface tension / contact angle", f"{_fmt(uf['gamma_mN_m'])} mN/m / {_fmt(uf['theta_deg'])}°"],
            ["Filling time, resin alone", _fmt(uf["t_resin_s"], "s")], ["Filling time, compound", _fmt(uf["t_compound_s"], "s")]]))
        if p.get("settling"):
            P.append(_table(["Filler", "Diameter", "Stokes velocity", "Hindered velocity (Richardson-Zaki)", f"Settled in {_fmt(p['settle_min'])} min"],
                            [[e(s_["name"]), _fmt(s_["d_um"], "µm"), _fmt(1e6 * s_["v0_m_s"], "µm/s"),
                              _fmt(1e6 * s_["v_m_s"], "µm/s"), _fmt(1e6 * s_["distance_m"], "µm")] for s_ in p["settling"]]))
    if "moisture" in props:
        p = props["moisture"]
        P.append("<h3>Moisture uptake, diffusion and swelling</h3>")
        rows = [["Effective diffusivity D_eff (x / y / z)", " / ".join(_fmt(v) for v in p["D_eff"]) + " m²/s"],
                ["Saturated uptake", f"{_fmt(p['wt_pct'])} wt% ({_fmt(p['c_sat_kg_m3'])} kg/m³)"],
                [f"Half / 95 % saturation, {_fmt(p['thickness_mm'])} mm plate ({'one face' if p['sides'] == 'one' else 'both faces'})",
                 f"{_fmt(p['t50_h'])} h / {_fmt(p['t95_h'])} h"],
                [f"Uptake after {_fmt(p['hours'])} h", f"{_fmt(p['wt_pct_at_hours'])} wt% ({_fmt(100 * p['fraction_at_hours'])} % of saturation)"]]
        if p.get("ratio"):
            rows.insert(1, ["D_eff / D_matrix", " / ".join(_fmt(v) for v in p["ratio"])])
        sw = p.get("swelling")
        if sw:
            rows += [["Swelling strain at saturation (x / y / z)", " / ".join(_fmt(1e3 * v) for v in sw["strain"][:3]) + " ‰"],
                     ["Effective CME", " / ".join(_fmt(v) for v in (sw.get("cme_eff") or [])) + " per mass fraction"]]
            if p.get("equivalent_dT"):
                rows.append(["Same strain as a temperature rise of", f"{_fmt(p['equivalent_dT'])} K"])
        P.append(_table(["Quantity", "Value"], rows))
        P.append(_svg_lines([("Uptake", p["curve"]["t_h"], p["curve"]["wt_pct"], "#0b62c4", "")],
                            "Exposure time (h)", "Moisture uptake (wt%)", xlog=True, ymin=0))
        if p.get("refs"):
            P.append(_table(["Reference", "Value"], [[e(k), _fmt(v)] for k, v in p["refs"].items()]))
        P.append("<p>The water moves by the gradient of its activity c/c<sub>sat</sub>; the solve carries the permeability "
                 "D·c<sub>sat</sub> and D<sub>eff</sub> = P<sub>eff</sub>/⟨c<sub>sat</sub>⟩. The uptake curve is Crank's solution "
                 "for a plate; swelling is the RVE's response to every material straining by CME × its moisture mass fraction.</p>")
    if "cure" in props:
        p = props["cure"]
        c_ = p.get("composite")
        t_ = [v / 60 for v in p["t_s"]]
        pct = lambda v: f"{100 * v:+.3g} %"                                      # noqa: E731
        when = lambda v: "not reached" if v is None else f"{_fmt(v / 60)} min"     # noqa: E731
        P.append("<h3>Curing</h3>")
        rows = [["Conversion at the end (mid-plane)", _fmt(p["X_end"])],
                ["Hottest point", f"{_fmt(p['T_max_C'])} °C ({_fmt(p['overshoot_K'])} K above the oven)"]]
        if p.get("Tg_end_C") is not None:
            rows.append(["Glass transition at the end", f"{_fmt(p['Tg_end_C'])} °C"])
        rows.append([f"The resin carries load (conversion {_fmt(p['X_load'])})", when(p.get("load_s"))])
        if p.get("Tg_C"):
            rows.append(["Vitrification", when(p.get("vitrify_s"))])
        rows.append(["Strain of the resin alone at the end", f"{pct(p['strain_end'])} (chemical {pct(p['strain_chem_end'])}, thermal "
                                                             f"{pct(p['strain_therm_end'])})"])
        if c_:
            rows.append(["Strain of the compound at the end", pct(c_["strain_end"])])
            rows.append(["The compound's strain / the resin's", f"{_fmt(c_['A_glass'])} with the resin glassy"
                         + (f", {_fmt(c_['A_rubber'])} rubbery" if c_.get("rubbery") else "")])
            if c_.get("solids_after"):
                rows.append(["Solids, before and after the resin's shrinkage", f"{_fmt(100 * c_['solids_before'])} → {_fmt(100 * c_['solids_after'])} vol%"])
        P.append(_table(["Quantity", "Value"], rows))
        P.append(_svg_lines([("Oven", t_, p["T_oven_C"], "#8c959f", "5 4"), ("Resin, mid-plane", t_, p["T_mid_C"], "#d1242f", "")]
                            + ([("Tg", t_, p["Tg_C"], "#0b62c4", "")] if p.get("Tg_C") else []), "Time (min)", "Temperature (°C)"))
        P.append(_svg_lines([("Mid-plane", t_, p["X_mid"], "#0b62c4", ""), ("Face", t_, p["X_face"], "#1a7f37", "5 4")], "Time (min)", "Conversion", ymin=0))
        P.append(_svg_lines([("Resin alone", t_, [100 * (a + b) for a, b in zip(p["strain_chem"], p["strain_therm"])], "#d1242f", ""),
                             ("chemical part", t_, [100 * a for a in p["strain_chem"]], "#8250df", "5 4")]
                            + ([("Compound", t_, [100 * a for a in p["strain_compound"]], "#0b62c4", "")] if p.get("strain_compound") else []),
                            "Time (min)", "Linear strain (%)"))
        P.append("<p>Kamal and Sourour's rate with diffusion control, the heat through the part, DiBenedetto's glass transition; the strain "
                 "counts from the conversion at which the resin carries load"
                 + ("" if p.get("has_shrinkage") else " and holds no chemical shrinkage, for which the resin has no constant")
                 + (". The compound's strain follows from elastic solves of the filled RVE with the resin's strain and the fillers' expansion "
                    "as eigenstrains" if c_ else "") + ".</p>")
    if "emi" in props:
        p = props["emi"]
        sp = p["spectrum"]
        P.append(f"<h3>EMI shielding effectiveness (thickness {_fmt(p['thickness_mm'])} mm, normal plane-wave incidence)</h3>")
        cx = p.get("complex")
        if cx:
            P.append(f"<p>Frequency-resolved: the RVE was solved with the complex admittivity σ + jωε of every region at "
                     f"{len(cx['freq_hz'])} frequencies ({', '.join(cx['directions'])}); the layer uses the resulting "
                     f"σ′(f) and ε′(f). Static values (DC σ and static ε solved apart): σ {_fmt(p['sigma_inplane'])} S/m, "
                     f"εr {_fmt(p['eps_inplane'])}, μr {_fmt(p['mu_inplane'])}.</p>")
            P.append(_table(["Frequency", "σ′ (S/m)", "ε′ (-)"],
                            [[f"{_fmt(f)} Hz", _fmt(s), _fmt(e_) if cx["eps_resolved"] else "—"]
                             for f, s, e_ in zip(cx["freq_hz"], cx["sigma_eff"], cx["eps_eff"])]))
        else:
            P.append(f"<p>In-plane effective σ {_fmt(p['sigma_inplane'])} S/m, εr {_fmt(p['eps_inplane'])}, μr {_fmt(p['mu_inplane'])}</p>")
        P.append(_svg_lines([("Total SE", sp["freq_hz"], sp["se_db"], "#0b62c4", ""),
                             ("Reflection SE_R", sp["freq_hz"], sp["se_r_db"], "#e36209", "6 4"),
                             ("Absorption SE_A", sp["freq_hz"], sp["se_a_db"], "#1a7f37", "2 3")]
                            + ([("Static σ, ε (for comparison)", sp["freq_hz"], sp["se_db_static"], "#8c959f", "4 3")]
                               if sp.get("se_db_static") else []),
                            "Frequency (Hz)", "SE (dB)", xlog=True, ymin=0))
        P.append(_table(["Frequency", "SE (dB)"], [[f"{k} Hz", _fmt(v)] for k, v in p["at"].items()]))
        fw = p.get("fullwave")
        if fw and not fw.get("error"):
            P.append(f"<h4>Full-wave check ({e(fw.get('engine') or 'openEMS')}, {_fmt(fw['thickness_um'])} µm slab of the RVE)</h4>")
            P.append(_svg_lines([("Full wave (voxel structure)", fw["freq_hz"], fw["se_fullwave_db"], "#d1242f", ""),
                                 ("Homogenised slab", fw["freq_hz"], fw["se_model_db"], "#0b62c4", "6 4")],
                                "Frequency (Hz)", "SE (dB)", xlog=False))
            P.append(f"<p>Largest difference {_fmt(fw['max_diff_db'])} dB (mean {_fmt(fw['mean_diff_db'])} dB), "
                     f"{fw['cells']:,} FDTD cells, {_fmt(fw['seconds'])} s.</p>"
                     + "".join(f"<div class='note'>{e(n)}</div>" for n in fw.get("notes", [])))
        elif fw:
            P.append(f"<p>Full-wave check not run: {e(fw['error'])}</p>")
        v = p["validity"]
        P.append(f"<div class='note'>Validity of the quasi-static homogenisation: wavelength condition f &lt; {_fmt(v['f_wavelength_hz'])} Hz" +
                 "".join(f"; skin-depth condition of {e(x['name'])} f &lt; {_fmt(x['f_skin_hz'])} Hz" for x in v["filler"]) + "</div>")
    if "permeability" in props:
        p = props["permeability"]
        P.append("<h3>Permeability (Stokes flow)</h3>" + _table(["Component", "m²", "darcy", "Connected"],
                 [[f"{d}{d}", _fmt(p["diag"][i]), _fmt(p["darcy"][i]), "●" if p["percolation"][i] else "○"] for i, d in enumerate("xyz")]))
        P.append(_table(["Derived quantity", "Value"], [
            ["Static flow resistivity (gas viscosity)", _fmt(p.get("flow_resistivity_Pa_s_m2"), "Pa·s/m²")],
            ["Kozeny–Carman constant φ³/(K·S_v²)", _fmt(p.get("kozeny_constant"))],
            ["Hydraulic tortuosity ⟨|u|⟩/⟨u∥⟩", _fmt(p.get("hydraulic_tortuosity"))],
            ["Open-pore specific surface", _fmt(p.get("specific_surface_open_1pm"), "1/m")]]))
    if "tortuosity" in props:
        p = props["tortuosity"]
        P.append("<h3>Diffusion and tortuosity</h3>" + _table(["Direction", "Tortuosity factor τ", "D_eff/D₀", "Formation factor F"],
                 [[d, _fmt(v["tortuosity"]), _fmt(v["d_eff"]), _fmt(v.get("formation_factor"))] for d, v in p["by_direction"].items()]))
        rows = [["MacMullin number", _fmt(p.get("macmullin_number"))], ["Archie cementation exponent m", _fmt(p.get("archie_exponent"))]]
        kn = p.get("knudsen")
        if kn:
            rows += [["Mean open-pore diameter", _fmt(kn["d_pore_um"], "µm")], ["Knudsen number", f"{_fmt(kn['knudsen_number'])} ({e(kn['regime'])})"],
                     ["Effective diffusivity, molecular", _fmt(kn["D_eff_molecular_m2_s"], "m²/s")],
                     ["Effective diffusivity, Bosanquet (Knudsen included)", _fmt(kn["D_eff_bosanquet_m2_s"], "m²/s")]]
        P.append(_table(["Quantity", "Value"], rows))
    if "acoustics" in props and "spectrum" in props["acoustics"]:
        p = props["acoustics"]
        sp = p["spectrum"]
        P.append(f"<h3>Acoustic absorption (hard-backed layer, {_fmt(p['thickness_mm'])} mm, normal incidence)</h3>")
        P.append(_table(["JCA parameter", "Value"], [["Open porosity φ", _fmt(p["porosity"])], ["Static flow resistivity σ", _fmt(p["flow_resistivity_Pa_s_m2"], "Pa·s/m²")],
                                                    ["Tortuosity α∞", _fmt(p["tortuosity"])], ["Viscous characteristic length Λ", _fmt(p["viscous_length_um"], "µm")],
                                                    ["Thermal characteristic length Λ'", _fmt(p["thermal_length_um"], "µm")],
                                                    ["Noise reduction coefficient", _fmt(p.get("nrc"))]]))
        P.append(_svg_lines([("Absorption coefficient", sp["freq_hz"], sp["alpha"], "#0b62c4", "")], "Frequency (Hz)", "α", xlog=True, ymin=0, ymax=1))
    if "radiation" in props and props["radiation"].get("beta_1pm"):
        p = props["radiation"]
        P.append("<h3>Radiative extinction (ray casting)</h3>" + _table(["Quantity", "Value"], [
            ["Extinction coefficient β (x / y / z)", _fmt(p["beta_1pm"], "1/m")],
            ["Mean β", _fmt(p["beta_mean_1pm"], "1/m") + (f" ± {_fmt(p['beta_mean_se_1pm'])} (standard error of the ray sources)" if p.get("beta_mean_se_1pm") else "")],
            *([["Mean free path 1/β", _fmt(p["mean_free_path_um"], "µm")]] if p.get("mean_free_path_um") else []),
            ["Geometric reference S_v/(4φ) (mean chord)", _fmt(p.get("mean_chord_beta_1pm"), "1/m")],
            [f"Rosseland radiative conductivity at {_fmt(p['temperature_K'])} K (n = {_fmt(p['refractive_index'])})", _fmt(p["k_rad_W_mK"], "W/m·K")],
            *([["… along x / y / z", _fmt(p["k_rad_axes_W_mK"], "W/m·K")]] if p.get("k_rad_axes_W_mK") else [])]))
    if props.get("morphology"):
        P.append("<h3>Size distributions and structure measures</h3><table><tr><th>Phase</th><th class='n'>Volume fraction</th><th class='n'>D10 / D50 / D90 (µm)</th>"
                 "<th class='n'>Specific surface (1/m)</th><th class='n'>Mean intercept length x/y/z (µm)</th><th class='n'>Clusters</th><th>Connected (x, y, z)</th></tr>")
        for m in props["morphology"].values():
            if "error" in m:
                P.append(f"<tr><td>{e(m['name'])}</td><td colspan='6'>{e(m['error'])}</td></tr>")
                continue
            sd = m.get("size_distribution") or {}
            perc = m.get("percolates", {})
            P.append(f"<tr><td>{e(m['name'])}</td><td class='n'>{_fmt(100*m['volume_fraction'])} %</td>"
                     f"<td class='n'>{_fmt(sd.get('d10_um'))} / {_fmt(sd.get('d50_um'))} / {_fmt(sd.get('d90_um'))}</td>"
                     f"<td class='n'>{_fmt(m.get('specific_surface_1pm'))}</td><td class='n'>{_fmt(m.get('mean_intercept_length_um'))}</td>"
                     f"<td class='n'>{m['clusters']['n_clusters']}</td>"
                     f"<td>{' '.join('●' if perc.get(a) else '○' for a in 'xyz')}</td></tr>")
        P.append("</table>")
    if props.get("percolation"):
        P.append("<h3>Percolation paths</h3><table><tr><th>Phase</th><th>Connectivity</th><th>Direction</th><th class='n'>Spanning</th>"
                 "<th class='n'>Geodesic tortuosity</th><th class='n'>Spanning share</th><th class='n'>Dead end</th><th class='n'>Isolated</th></tr>")
        for g in props["percolation"].values():
            if "error" in g:
                P.append(f"<tr><td>{e(g['name'])}</td><td colspan='7'>{e(g['error'])}</td></tr>")
                continue
            for d, v in g["by_direction"].items():
                P.append(f"<tr><td>{e(g['name'])}</td><td class='n'>{g['connectivity']}</td><td class='n'>{d}</td>"
                         f"<td class='n'>{'yes' if v['percolates'] else 'no'}</td><td class='n'>{_fmt(v.get('geodesic_tortuosity'))}</td>"
                         f"<td class='n'>{_fmt(100 * v['spanning_fraction'], '%') if v.get('spanning_fraction') else '—'}</td>"
                         f"<td class='n'>{_fmt(100 * v['dead_end_fraction'], '%')}</td><td class='n'>{_fmt(100 * v['isolated_fraction'], '%')}</td></tr>")
        P.append("</table><p class='hint'>The geodesic tortuosity is the mean shortest path through the spanning cluster divided by the "
                 "straight distance; it is a lower bound for the diffusive tortuosity factor of the same structure.</p>")
    if "porosimetry" in props and props["porosimetry"].get("intrusion"):
        p = props["porosimetry"]
        it = p["intrusion"]
        P.append(f"<h3>Porosimetry ({e(p.get('fluid', ''))}, γ = {_fmt(p['fluid_gamma_N_m'])} N/m, θ = {_fmt(p['contact_angle_deg'])}°)</h3>")
        ser = [("Intrusion", it["pressure_Pa"], it["saturation"], "#0b62c4", "")]
        if p.get("extrusion"):
            ser.append(("Extrusion", p["extrusion"]["pressure_Pa"], p["extrusion"]["saturation"], "#e36209", "6 4"))
        P.append(_svg_lines(ser, "Pressure (Pa)", "Intruded fraction of the pore volume", xlog=True, ymin=0, ymax=1))
        P.append(_table(["Quantity", "Value"], [["Pore-entry diameter at 10 / 50 / 90 % intrusion", _fmt([p.get("d10_um"), p.get("d50_um"), p.get("d90_um")], "µm")],
                                                ["Threshold pressure (1 % of the pore volume filled)", _fmt(p.get("threshold_pressure_Pa"), "Pa")],
                                                ["Maximum intruded fraction of the pore volume", _fmt(p.get("max_intrusion"))]]))
        tp = p.get("through_pore") or {}
        P.append(_table(["Direction", "Largest through-pore diameter", "Bubble point, water", "Bubble point, isopropanol"],
                        [[d, _fmt(v["diameter_um"], "µm"), _fmt(v["bubble_point_water_Pa"], "Pa"), _fmt(v["bubble_point_ipa_Pa"], "Pa")] if v else [d, "no through-pore", "—", "—"]
                         for d, v in tp.items()]))
    if "pore_network" in props and props["pore_network"].get("n_pores") is not None:
        p = props["pore_network"]
        g = lambda k: (p.get(k) or {})
        P.append("<h3>Pore network (SNOW2)</h3>" + _table(["Quantity", "Value"], [
            ["Pores / throats", f"{p['n_pores']} / {p['n_throats']}"], ["Mean / maximum coordination number", f"{_fmt(p['coordination_mean'])} / {p['coordination_max']}"],
            ["Isolated pores", str(p["isolated_pores"])], ["Pore density", _fmt(p["pore_density_per_mm3"], "1/mm³")],
            ["Pore inscribed diameter, mean / median", _fmt([g("pore_inscribed_diameter_um").get("mean"), g("pore_inscribed_diameter_um").get("d50")], "µm")],
            ["Throat inscribed diameter, mean / median", _fmt([g("throat_inscribed_diameter_um").get("mean"), g("throat_inscribed_diameter_um").get("d50")], "µm")],
            ["Throat length, mean", _fmt(g("throat_length_um").get("mean"), "µm")]]))
    if "grains" in props and props["grains"].get("phases"):
        p = props["grains"]
        rows = []
        for gph in p["phases"].values():
            if not gph.get("n_particles"):
                continue
            her = gph.get("hermans") or {}
            rows.append([e(gph["name"]), str(gph["n_particles"]), _fmt(gph.get("number_density_per_mm3")),
                         _fmt([gph["eq_diameter_um"]["number"].get("d50"), gph["eq_diameter_um"]["volume"].get("d50")]),
                         _fmt(gph.get("sphericity")), _fmt(gph.get("aspect_ratio")),
                         _fmt([her.get("x"), her.get("y"), her.get("z")]) if her else "—",
                         _fmt((gph.get("nearest_neighbour_um") or {}).get("mean")), _fmt(gph.get("clark_evans_index")),
                         str(gph["voxel"]["clusters"]["n_clusters"])])
        P.append("<h3>Grain and filler analysis</h3>" + _table(["Phase", "Particles", "Number density (1/mm³)", "D50 number / volume (µm)", "Sphericity",
                                                               "Aspect ratio", "Hermans x / y / z", "Nearest neighbour (µm)", "Clark–Evans index", "Clusters"], rows))
        drows = []
        for gph in p["phases"].values():
            for key, lab_ in (("volume_equivalent", "Volume-equivalent diameter"), ("circumscribed", "Circumscribed diameter")):
                st = (gph.get("diameters") or {}).get(key)
                if not st or not st.get("count"):
                    continue
                drows.append([e(gph["name"]), lab_, _fmt(st["number_mean"]), _fmt(st["std"]), _fmt(st["cv"]),
                              _fmt([st["d10"], st["d50"], st["d90"]]), _fmt(st["volume_mean"]),
                              _fmt([st["d10v"], st["d50v"], st["d90v"]])])
        if drows:
            P.append("<p>Diameters of the particles as built, by number and by volume (µm):</p>" + _table(
                ["Phase", "Diameter", "Mean", "Std", "CV", "D10 / D50 / D90", "Mean by volume", "D10 / D50 / D90 by volume"], drows))
        srows = []
        for se in (p.get("sizes") or {}).values():
            for dd in se.get("dimensions") or []:
                si, sr, ks = dd.get("input") or {}, dd.get("real") or {}, dd.get("ks") or {}
                if not si:
                    continue
                srows.append([e(se.get("name", "")), e(dd.get("label", dd.get("key", ""))), _fmt(si.get("number_mean")),
                              _fmt(sr.get("number_mean")), _fmt([si.get("d50"), sr.get("d50")]), _fmt([si.get("d50v"), sr.get("d50v")]),
                              _fmt(ks.get("p"))])
        if srows:
            P.append("<p>Sizes realised against the input (the input sampled as the generator samples it; p of the two-sample "
                     "Kolmogorov–Smirnov test below 0.01: unlikely to be a sample of the input):</p>" + _table(
                         ["Phase", "Dimension", "Mean, input", "Mean, realised", "D50 input / realised", "D50 by volume input / realised",
                          "KS p"], srows))
        ml = p.get("matrix_ligament")
        if ml:
            P.append(f"<p>Matrix ligament thickness between particles (local thickness of the matrix): D10 {_fmt(ml['d10_um'])} µm, "
                     f"D50 {_fmt(ml['d50_um'])} µm, D90 {_fmt(ml['d90_um'])} µm.</p>")

    # -------------------------------------------------------------- figures
    figs = r.get("figures") or {}
    if figs:
        P.append("<h2>4. Figures</h2><div class='figs'>")
        for name, title in figs.items():
            path = os.path.join(out_dir, "figures", name)
            if os.path.exists(path):
                P.append(f"<figure><img src='{_img(path)}'><figcaption>{e(title)}</figcaption></figure>")
        P.append("</div>")

    # --------------------------------------------------------------- checks
    # "info": a criterion that does not apply (one cell of a periodic array is not a random RVE)
    lab = {"pass": "passed", "warn": "warning", "fail": "failed", "info": "not applicable"}
    P.append("<h2>5. Verification</h2><table><tr><th>Group</th><th>Check</th><th class='n'>Value</th><th class='n'>Criterion</th><th>Status</th><th>Note</th></tr>")
    for c in r["checks"]:
        st = c.get("status", "")
        P.append(f"<tr><td>{e(c['group'])}</td><td>{e(c['label'])}</td><td class='n'>{_fmt(c.get('value'))}</td>"
                 f"<td class='n'>{_fmt(c.get('target'))}</td><td class='{e(st)}'>{lab.get(st, e(st))}</td><td>{e(c.get('note', ''))}</td></tr>")
    P.append("</table>")

    # -------------------------------------------------------------- methods
    v = r["versions"]
    P.append("<h2>6. Methods and open-source software</h2><ul>" + "".join(f"<li>{m}</li>" for m in _methods(r)) + "</ul>")
    P.append(_table(["Package", "Version"], [[e(k), e(str(val))] for k, val in v.items()]))
    P.append("<h3>References</h3><ul>" + "".join(f"<li><b>{e(a)}</b> — {e(b)}</li>" for a, b in REFS) + "</ul>")
    P.append("<h3>Scope and limitations</h3><ul><li>Interfaces are perfectly bonded, with an optional interfacial resistance "
             "R<sub>int</sub> between a filler and the matrix and a contact resistance R<sub>c</sub> where particles touch "
             "(thermal conduction); tunnelling and debonding are not modelled.</li>"
             "<li>Properties are linear representative values; a temperature dependence is not included (the rubbery state "
             "above Tg is an option of elasticity and thermal expansion). A filler's conductivity may be anisotropic in "
             "its own axes (thermal conduction).</li>"
             "<li>On the voxels touching particles meet through resin films drawn by the rules of the FEM (the conduction "
             "from 5.16.0, the FANS elasticity from 5.17.3); where no film is drawn (overlaps permitted, PuMA FE) a contact "
             "is a whole voxel face, so its conductance and stiffness depend on the voxel size - the resolution check or "
             "a gap between particles bounds it.</li>"
             "<li>EMI: the RVE is homogenised with complex admittivities frequency by frequency and the slab of the given "
             "thickness evaluated under normal incidence; enclosures with apertures and seams need an analysis of their "
             "own.</li>"
             "<li>Acoustic results assume a rigid frame; porosimetry assumes quasi-static invasion from the sample faces; "
             "ray casting assumes an opaque, diffusely absorbing solid.</li></ul>")
    P.append("<h3>Layer card (input for multilayer analyses)</h3><pre>" + e(json.dumps(r["layer_card"], ensure_ascii=False, indent=1)) + "</pre>")
    P.append("</div></body></html>")
    with open(os.path.join(out_dir, "report.html"), "w", encoding="utf-8") as fh:
        fh.write("".join(P))



# the options of each analysis worth listing before a run (the rest are defaults)
_AN_OPTS = {
    "emi": "emi", "acoustics": "acoustics", "radiation": "radiation", "filtration": "filtration",
    "porosimetry": "porosimetry", "moisture": "moisture", "mechtest": "mechtest", "thermomech": "thermomech",
    "joule": "joule", "via": "via", "cure": "cure",
}


def _opt_text(d, skip=()):
    """A dict of options as 'key value, key value' (nested dicts in brackets)."""
    out = []
    for k, v in (d or {}).items():
        if k in skip or v is None or v == "":
            continue
        if isinstance(v, dict):
            inner = _opt_text(v)
            if inner:
                out.append(f"{k} ({inner})")
        elif isinstance(v, (list, tuple)):
            out.append(f"{k} " + ", ".join(_fmt(x) for x in v[:12]) + (" …" if len(v) > 12 else ""))
        elif isinstance(v, bool):
            out.append(f"{k} {'on' if v else 'off'}")
        else:
            out.append(f"{k} {_fmt(v) if isinstance(v, (int, float)) else html.escape(str(v))}")
    return ", ".join(out)


def input_html(spec, plan, meta=None, state="queued", created=None):
    """The inputs of a run before it has a result - a queued case, or one still
    running: what it will build and compute, as entered, so that a list of
    cases waiting in the queue can be told apart. The full report replaces it
    when the run is done."""
    e = html.escape
    meta = meta or {}
    rv = spec.get("rve") or {}
    o = spec.get("options") or {}
    P = [f"<!doctype html><html lang='en'><head><meta charset='utf-8'><title>{e(spec['name'])} — input</title>"
         f"<style>{CSS}</style></head><body><div class='wrap'>",
         f"<h1>{e(spec['name'])}</h1><div class='sub'>Input of a run that is {e(state)}"
         + (f" · submitted {e(time.strftime('%Y-%m-%d %H:%M', time.localtime(created)))}" if created else "")
         + "</div>",
         "<div class='note'>The run has no result yet. This page lists what it will build and compute; the full "
         "report takes its place when the run is done.</div>"]
    # ------------------------------------------------------------ materials
    P.append("<h2>1. Materials and composition</h2><table><tr><th>Role</th><th>Name</th><th>Shape and size</th>"
             "<th>Content</th><th>Principal properties</th></tr>")

    def props_txt(p):
        main = (f"k {_fmt(p.get('k'))} W/m·K, σ {_fmt(p.get('sigma'))} S/m, εr {_fmt(p.get('eps_r'))}, "
                f"E {_fmt(p.get('E'))} GPa, ν {_fmt(p.get('nu'))}, α {_fmt(p.get('alpha'))} ppm/K")
        extra = [k for k in ("tg", "E_r", "alpha2", "D_w", "c_sat", "cme", "tcr") if p.get(k) not in (None, "")]
        cure = all(p.get(k) not in (None, "") for k in ("cure_E1", "cure_logA1", "gel_alpha"))
        if all(p.get(k) not in (None, "") for k in ("sint_dDs", "sint_dDb")):
            main += "; sintering constants"
        if p.get("cure_shrink") not in (None, ""):
            main += f"; cure shrinkage {_fmt(p['cure_shrink'])} vol%"
        if extra:
            main += "; also " + ", ".join(f"{k} {_fmt(p[k])}" for k in extra)
        if cure:
            main += "; cure kinetics (gel at α " + _fmt(p.get("gel_alpha")) + ")"
        return main
    m = spec["matrix"]
    P.append(f"<tr><td>Matrix</td><td>{e(m['name'])}</td><td>—</td><td class='n'>the rest</td>"
             f"<td>{props_txt(m['props'])}</td></tr>")
    for mr in spec.get("matrix_regions") or []:
        sec = mr.get("section") or {}
        P.append(f"<tr><td>Matrix region</td><td>{e(mr['name'])}</td><td>{e(str(sec.get('axis', '')))} "
                 f"{_fmt(100 * (sec.get('from') or 0))}–{_fmt(100 * (sec.get('to') or 0))} % of the edge</td><td>—</td>"
                 f"<td>{props_txt(mr['props'])}</td></tr>")
    for ph in spec["phases"]:
        sz = ph["size_um"]
        desc = (f"{SHAPES.get(ph['shape'], ph['shape'])}, d {_fmt(sz['d'])} µm"
                + (f", aspect ratio {_fmt(sz.get('aspect'))}" if "aspect" in sz else "")
                + (f", length {_fmt(sz.get('length'))} µm" if "length" in sz else "")
                + _dist_text(ph["dist"], sz.get("d"))
                + (f", shell {_fmt(ph['shell']['thickness_um'])} µm" if ph.get("shell") else "")
                + (f", R<sub>int</sub> {_fmt(ph['r_int'])} m²K/W" if ph.get("r_int") else "")
                + (f", R<sub>c</sub> {_fmt(ph['r_contact'])} m²K/W" if ph.get("r_contact") else "")
                + (f", in {ph['section']['axis']} {_fmt(100 * ph['section']['from'])}–{_fmt(100 * ph['section']['to'])} % "
                   f"of the edge" if ph.get("section") else ""))
        P.append(f"<tr><td>{'Pore phase' if ph['void'] else ('Network' if ph['shape'] == 'network' else 'Filler')}</td>"
                 f"<td>{e(ph['name'])}</td><td>{desc}</td><td class='n'>{_fmt(100 * ph['vf'])} vol%</td>"
                 f"<td>{props_txt(ph['props'])}</td></tr>")
    P.append("</table>")
    # --------------------------------------------------------------- domain
    P.append("<h2>2. Domain</h2>")
    if plan:
        grid = (" × ".join(str(v) for v in plan["shape"]) if plan.get("shape") else
                f"{plan['N']} × {plan['N']} × {plan['Nz']}" if plan.get("film") else f"{plan['N']}³")
        P.append(f"<p>Grid <b>{grid}</b>, voxel <b>{_fmt(plan['h_um'])} µm</b>, edge <b>{_fmt(plan['L_um'])} µm</b>"
                 + (f", film <b>{_fmt(plan['T_um'])} µm</b> thick" if plan.get("film") else "")
                 + f" (level {e(str(plan.get('quality_label') or rv.get('quality')))}, {plan.get('seeds', 1)} realisation(s), "
                   f"seed {rv.get('seed', 1)}).</p>")
        for n in plan.get("notes") or []:
            P.append(f"<div class='note'>{e(n)}</div>")
        bad = [c for c in plan.get("checks") or [] if c.get("status") != "pass"]
        if bad:
            P.append(_table(["Criterion before solving", "Value", "Target", "State"],
                            [[e(c["label"]), _fmt(c.get("value")), e(str(c.get("target"))), e(c["status"])] for c in bad]))
    arr = rv.get("arrangement") or "random"
    if arr == "sheared":
        P.append(f"<p>Arrangement after shear flow: sheared to a strain of {_fmt(rv.get('shear_strain'))}.</p>")
    elif arr == "pressed":
        side = {"xy": "x and y free", "x": "x free, y held", "none": "x and y held"}.get(rv.get("press_lateral"), "")
        txt = (f"Arrangement after compression: {_fmt(rv.get('press_compression'))} % along z at "
               f"{_fmt(rv.get('press_rate'))} 1/s, {side}")
        if rv.get("press_cure"):
            txt += (f"; cure at a mould temperature of {_fmt(rv.get('press_mold_C'))} °C, closing "
                    + (f"at no more than {_fmt(rv.get('press_stress_Pa'))} Pa" if rv.get("press_control") == "stress"
                       else "at the strain rate")
                    + f", part {_fmt(rv.get('press_part_mm'))} mm, at most {_fmt(rv.get('press_time_s'))} s")
        P.append(f"<p>{e(txt)}.</p>")
    elif arr == "sintered":
        P.append("<p>" + e("Arrangement after sintering: the liquid leaves to "
                           + (f"{_fmt(rv.get('sint_green'))} vol% of solids" if rv.get("sint_green") else "97 % of the random close packing")
                           + "; " + " → ".join(f"{_fmt(b)} °C at {_fmt(a)} min" for a, b in (rv.get("sint_profile") or [])[:8])
                           + "; " + {"free": "free to shrink", "film": "shrinks along z only", "fixed": "held at its size"}[rv.get("sint_constraint", "free")]
                           + f"; rate factor {_fmt(rv.get('sint_rate'))}"
                           + (f"; stops at {_fmt(rv.get('sint_stop'))} % of the solid's density" if rv.get("sint_stop") else "")) + ".</p>")
    else:
        P.append("<p>Random packing.</p>")
    dtxt = _dispersion_text(rv)
    if dtxt:
        P.append(f"<p>Particle dispersion: {e(dtxt)}</p>")
    gap = o.get("particle_gap_vox") or 0
    P.append(f"<p>Particles {'kept ' + _fmt(gap) + ' voxels apart' if gap else 'may touch (gap 0)'}"
             + (f"; matrix skin {_fmt(rv.get('skin_um'))} µm at the film faces" if rv.get("film") and rv.get("skin_um") is not None else "")
             + ".</p>")
    # ------------------------------------------------------------ analyses
    an = list(spec.get("analyses") or [])
    P.append("<h2>3. Analyses</h2>")
    if not an:
        P.append("<p>The structure alone (no analysis).</p>")
    else:
        from .spec import ANALYSES
        rows = []
        for k in an:
            title = ANALYSES.get(k, (k,))[0]
            opt = _opt_text(o.get(_AN_OPTS[k])) if k in _AN_OPTS else ""
            if k == "cte":
                opt = f"ΔT {_fmt(o.get('delta_T'))} K, stress maps {e(str(o.get('thermal_bc')))}" + \
                      (", also above Tg" if o.get("above_tg") else "")
            if k == "viscosity":
                vo = o.get("viscosity") or {}
                opt = (f"resin {_opt_text(vo.get('model'))}; shear rates {_fmt(vo.get('gd_min'))}–{_fmt(vo.get('gd_max'))} "
                       f"1/s (reference {_fmt(vo.get('gd_ref'))}); particle dynamics "
                       + ("on" if (vo.get("dem") or {}).get("on") else "off"))
            rows.append([e(title), opt or "—"])
        P.append(_table(["Analysis", "Its options"], rows))
        P.append(f"<p>Directions {e(str(o.get('directions')))} · solvers {e(str(o.get('backend')))} · conduction "
                 f"{e(str(o.get('cond_method')))} · elasticity {e(str(o.get('elastic_method')))} · tolerance "
                 f"{_fmt(o.get('tol'))}" + (" · resolution check" if o.get("resolution_check") == "on" else "") + ".</p>")
    if meta.get("mem_gb"):
        P.append(f"<p>Memory expected for the largest solve: about {_fmt(meta['mem_gb'])} GB.</p>")
    if meta.get("doe_label"):
        P.append(f"<p>A case of a DOE study: {e(str(meta['doe_label']))}.</p>")
    P.append("</div></body></html>")
    return "".join(P)


def _methods(r):
    """The methods behind this run's numbers, from its own analyses and options."""
    spec = r["spec"]
    import json as _json
    props = _json.dumps(r.get("properties") or {}, default=str)
    on_amrex = "-amrex" in props                         # a finite-volume solve ran on AMReX's adaptive grid
    on_gpu = "-gpu" in props                             # ... or by conjugate gradients on the GPU (5.17.0)
    o = spec.get("options") or {}
    an = set(spec.get("analyses") or [])
    be = r.get("backend") or o.get("backend", "puma")
    out = []
    rz = (r.get("realisations") or [{}])[0]
    gap = o.get("particle_gap_vox") or 0
    out.append("Microstructure: periodic voxel RVE. Spheres are packed by growth with overlap relaxation followed by "
               "Monte-Carlo equilibration, other shapes by voxel random sequential addition, by an exact packing of their "
               "shapes or by rigid clump relaxation, each followed by random moves and turns of every particle without "
               "overlap (hard-particle Monte-Carlo), "
               "networks are thresholded Gaussian random fields. Particles never overlap; "
               + (f"they are kept {gap:g} voxels apart where the loading allows." if gap else
                  "they may touch, as in a filled compound.")
               + (" Fillers or further matrices fill sections (slabs) of the RVE." if rz.get("sections")
                  or spec.get("matrix_regions") else ""))
    cond = an & {"thermal", "electrical", "dielectric", "magnetic", "emi", "moisture"}
    if cond:
        if be == "puma_fv":
            m = "NASA PuMA finite volumes (the two faces normal to the gradient held at fixed potentials)"
        elif o.get("cond_method") == "fe" and be != "builtin":
            m = "NASA PuMA periodic Q1 finite elements (MINRES on all cores, relative-residual stop)"
        elif o.get("cond_method") == "tet":
            m = ("linear finite elements on a tetrahedral mesh fitted to the particles (conformal decomposition of the "
                 "lattice of the voxel corners at the particles' exact surfaces; a film of matrix between two particles "
                 "thinner than a voxel as an interface element of its width), conjugate gradients with "
                 "smoothed-aggregation algebraic multigrid (PyAMG); properties with interface or contact resistances, "
                 "anisotropic fillers, coated particles, networks or images are solved by the periodic finite "
                 "volume")
        elif on_amrex:
            m = ("the periodic finite volume - one value per voxel, harmonic-mean face conductances (PuMA's "
                 "finite-volume operator with periodic instead of fixed faces), interface and contact resistances on "
                 "the voxel faces - solved on the adaptive grid of AMReX (Zhang et al., J. Open Source Softw. 4, 1370 "
                 "(2019)): cells coarser than a voxel only inside uniform regions, as many levels as the structure and "
                 "the memory call for (one, the uniform grid, for a dense structure); GMRES preconditioned by an MLMG "
                 "V-cycle, on the GPU where one is present; the same discretisation and the same values as MPSim's "
                 "built-in solver")
        else:
            m = ("the built-in periodic finite volume: one value per voxel, harmonic-mean face conductances - PuMA's "
                 "finite-volume operator with periodic instead of fixed faces - solved by conjugate gradients "
                 "preconditioned with the exact inverse of a homogeneous periodic Laplacian (FFT), "
                 + ("on the GPU (AMReX's kernels and cuFFT; the preconditioner in single, the solution in double "
                    "precision); " if on_gpu else "on all cores; ")
                 + "interface and contact resistances act on the voxel faces")
        out.append("Thermal and electrical conductivity, permittivity and magnetic permeability"
                   + (", moisture diffusion" if "moisture" in an else "") + f": {m}."
                   + (" Each problem is also solved with the other method for comparison." if o.get("crosscheck") else "")
                   + (" The first direction is solved again on a 1.5x finer grid (resolution check)."
                      if o.get("resolution_check") == "on" else ""))
    if an & {"cte", "mechtest"}:
        em = o.get("elastic_method", "fans")
        m = {"fans": "FANS - PuMA's periodic Q1 voxel elements solved by conjugate gradients preconditioned with a "
                     "homogeneous reference medium (FFT)",
             "puma": "NASA PuMA periodic Q1 finite elements with a thermal eigenstrain load from PuMA's element matrices",
             "fft": "the Moulinec-Suquet spectral scheme",
             "tet": "linear finite elements on a tetrahedral mesh fitted to the particles' exact surfaces (films of "
                    "matrix between particles as interface elements), multigrid-preconditioned conjugate gradients"
             }.get(em, em)
        out.append(f"Elasticity and thermal expansion: {m}; six unit strains and an isotropic thermal load"
                   + ("; the mechanical test from the same stiffness" if "mechtest" in an else "") + ".")
    if "thermomech" in an:
        out.append("Thermal stress and warpage: steady film heat flow (periodic FV in x and y, the faces held at their "
                   "temperatures, interface and contact resistances on the voxel faces), each voxel's thermal strain as "
                   "an eigenstrain of the FANS voxel elements with void layers above and below, and classical laminate "
                   "theory on the slab averages for the release.")
    if "joule" in an:
        out.append("Joule heating: the film's electric potential and temperature by the same film FV, σ(T) = σ/(1 + TCR "
                   "(T - 20 °C)) per voxel, the heat of every face split by its two halves' resistances, alternated to "
                   "1 mK.")
    if "via" in an:
        out.append("Through via: the fill's conductivity from the electrical solve along z; the internal impedance of "
                   "the plated wall around the fill by its Bessel solution (Schelkunoff 1934), the cross-section's "
                   "capacitance by the multipole method, the via as a transmission line cascaded in slices."
                   + (" Thermal stress: axisymmetric linear elastic finite elements (9-node quadrilaterals), the thermal "
                      "strain as an eigenstrain, checked at mid-height against the concentric-cylinder solution."
                      if ((spec.get("options") or {}).get("via") or {}).get("stress", {}).get("on") else ""))
    if any((p.get("rc_elec") or 0) > 0 for p in spec.get("phases") or []):
        out.append("Electrical contact resistance on the faces where two particles touch (per area of contact).")
    if (spec.get("rve") or {}).get("arrangement") == "pressed":
        out.append("Compression: three-dimensional creeping flow of the resins on the voxels (FANS, B-bar), rigid "
                   "spheres, the pores a compressible gas, material markers"
                   + ("; cure by Kamal-Sourour kinetics with the Castro-Macosko viscosity and a lumped energy balance"
                      if (spec.get("rve") or {}).get("press_cure") else "") + ".")
    if (spec.get("rve") or {}).get("arrangement") == "sintered":
        out.append("Sintering: the liquid between the spheres removed by shrinking the box, the spheres pushing each other apart; then "
                   "every contact with a neck radius and an approach of its own, growing by surface, grain-boundary and lattice "
                   "diffusion (law fitted to a front-tracking solution of two spheres, neck radius within 2 % rms), all particles and "
                   "the box in force balance. The force of a neck after Bouvard and McMeeking (J. Am. Ceram. Soc. 79 (1996) 666). One particle is "
                   "one grain; the mean grain grows where the material has growth constants, small particles are not taken up by large ones; "
                   "no rotation, no reactions of oxide or organics.")
    if "cure" in an:
        out.append("Curing: Kamal and Sourour's kinetics (Polym. Eng. Sci. 13 (1973) 59) with diffusion control, one-dimensional heat "
                   "conduction with the heat of reaction, DiBenedetto's glass transition (J. Polym. Sci. B 25 (1987) 1949), chemical and thermal "
                   "strain after Jørgensen et al. (Polymers 16 (2024) 2435).")
    if "viscosity" in an:
        out.append("Viscosity: lubrication particle dynamics of the fillers in the resin (Taichi); Krieger-Dougherty with "
                   "the maximum packing fraction of the size distribution; the resin flow through the RVE with FANS "
                   "where it applies.")
    if an & {"permeability", "filtration", "acoustics"}:
        out.append("Permeability: NASA PuMA Stokes finite elements on the open porosity (matrix-free product and MINRES "
                   "on all cores, PuMA's own stopping test).")
    if "tortuosity" in an:
        out.append("Diffusion: NASA PuMA continuum tortuosity (finite volumes, CG on all cores).")
    if "acoustics" in an:
        out.append("Acoustic absorption: Johnson-Champoux-Allard model with parameters from the RVE fields.")
    if "radiation" in an:
        out.append("Radiative extinction: rays cast through the pore space to an opaque solid (NASA PuMA's rays), the "
                   "extinction coefficient from their mean length; Rosseland approximation for the radiative "
                   "conductivity, over the pores' share of the section.")
    if an & {"morphology", "porosimetry", "pore_network", "percolation", "grains"}:
        out.append("Structure analyses: PoreSpy (size distributions, chords, porosimetry by morphological drainage, "
                   "SNOW2 pore network), PuMA surface areas and mean intercept lengths.")
    if "emi" in an:
        out.append("EMI shielding: the RVE solved with complex admittivities σ + jωε at each frequency (COCG), the slab "
                   "evaluated with a scikit-rf transmission-line model"
                   + ("; a full-wave (FDTD) simulation of the RVE slab as a check, by "
                      + ("openEMS" if (o.get("emi") or {}).get("fullwave_engine") == "openems" else "the built-in solver (Yee's "
                         "scheme, Mur's absorbing planes)") if (o.get("emi") or {}).get("fullwave") else "") + ".")
    out.append("Rendering: PyVista (VTK) for the report figures, vtk.js in the browser viewer.")
    return out



def _methods_short(r):
    """One line: the solvers this run used (as the result page shows them)."""
    spec = r["spec"]
    o = spec.get("options") or {}
    an = set(spec.get("analyses") or [])
    be = r.get("backend") or o.get("backend", "puma")
    out = []
    if an & {"thermal", "electrical", "dielectric", "magnetic", "emi", "moisture"}:
        out.append("conduction " + ("NASA PuMA FV" if be == "puma_fv" else "NASA PuMA FE"
                                    if o.get("cond_method") == "fe" and be != "builtin" else "built-in periodic FV"))
    if an & {"cte", "mechtest"}:
        out.append("elasticity " + {"fans": "FANS", "puma": "NASA PuMA FE", "fft": "FFT", "tet": "body-fitted tetrahedral FE"}.get(o.get("elastic_method", "fans"), ""))
    if an & {"permeability", "filtration", "acoustics"}:
        out.append("flow NASA PuMA Stokes FE")
    if "tortuosity" in an:
        out.append("diffusion NASA PuMA FV")
    if "viscosity" in an:
        out.append("viscosity particle dynamics")
    if "thermomech" in an:
        out.append("thermal stress FV + FANS + laminate")
    if "joule" in an:
        out.append("Joule heating FV potential and heat")
    if "via" in an:
        out.append("through via Bessel wall + multipole line")
    return " · ".join(out) or "structure analyses"
