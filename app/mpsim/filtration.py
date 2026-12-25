"""Filtration of an aerosol by the structure.

Particles are followed one by one through the solved Stokes velocity field, so
the efficiency comes out of the same geometry and the same flow solution as the
permeability, not out of a correlation:

    convection     the fluid velocity at the particle position, from the
                   velocities through the faces of the voxels
                   (solvers/faceflow.py), which lead no streamline into a wall
    inertia        a relaxation time tau = rho_p d_p^2 Cc / (18 mu); a heavy or
                   fast particle cannot follow a bend, which is impaction
    Brownian       a random step of sqrt(2 D dt) per axis with the
                   Stokes-Einstein diffusivity D = k_B T Cc / (3 pi mu d_p);
                   this is what captures the smallest particles
    interception   a particle is caught when its *surface* reaches the solid,
                   that is when its centre comes within d_p/2 of it, which is
                   what captures the largest particles

(5.19.0. Up to 5.18.2 the velocity was read half a voxel beside the particle
and ended in the walls, so that particles too small to touch the solid were
caught by it, and the distance to the solid was that of the voxel.)

Because the first mechanism grows and the last falls with particle size, the
efficiency has a minimum: the most penetrating particle size (MPPS), the number
a filter is actually specified by.

Reported per size: single-pass efficiency, penetration, and the quality factor
-ln(P)/dp, which weighs the efficiency against the pressure drop it costs. The
pressure drop itself comes from the computed permeability (Darcy), so the
quality factor is consistent with the flow solve.

Not modelled: electrostatic capture, particle rebound, loading (the structure
does not change as particles deposit), and gravity, which is negligible for
the sub-micrometre sizes that decide a filter.
"""
from __future__ import annotations

import time

import numpy as np
from numba import njit

from . import streamlines as SL
from . import voxops as VX
from .solvers import faceflow as FF

K_B = 1.380649e-23


def cunningham(d_p_m, mean_free_path_m):
    """Slip correction: a particle smaller than the mean free path of the gas
    feels less drag than Stokes' law predicts."""
    kn = 2.0 * mean_free_path_m / np.maximum(d_p_m, 1e-12)
    return 1.0 + kn * (1.257 + 0.4 * np.exp(-1.1 / np.maximum(kn, 1e-12)))


@njit(cache=True)
def _depth(sd, x, y, z):
    """Distance from the point to the solid in voxels, trilinear between the voxel centres, periodic: 0 on a flat wall."""
    n0, n1, n2 = sd.shape
    x, y, z = x - 0.5, y - 0.5, z - 0.5
    x -= n0 * np.floor(x / n0)
    y -= n1 * np.floor(y / n1)
    z -= n2 * np.floor(z / n2)
    i, j, k = min(int(x), n0 - 1), min(int(y), n1 - 1), min(int(z), n2 - 1)
    a, b, c = x - i, y - j, z - k
    ii, jj, kk = (i + 1 if i + 1 < n0 else 0), (j + 1 if j + 1 < n1 else 0), (k + 1 if k + 1 < n2 else 0)
    return ((1 - a) * ((1 - b) * ((1 - c) * sd[i, j, k] + c * sd[i, j, kk]) + b * ((1 - c) * sd[i, jj, k] + c * sd[i, jj, kk]))
            + a * ((1 - b) * ((1 - c) * sd[ii, j, k] + c * sd[ii, j, kk]) + b * ((1 - c) * sd[ii, jj, k] + c * sd[ii, jj, kk])))


@njit(cache=True, nogil=True)
def _walk(F, sd, pos, rng, tau, D, r_p, axis, length, max_steps, state, keep, tr, tn):
    """The particles' steps (track), lengths in voxels: state 0 still inside, 1 captured, 2 passed, 3 back out of the inlet.
    Each step lasts as long as the particle takes for a quarter of a voxel, or its Brownian displacement for 0.3; the
    equation of motion with the drag is integrated exactly over it, for the fluid velocity at its middle. A Brownian path
    that touches the solid between two positions clear of it by d0 and d1 is caught with the probability
    exp(-d0 d1 / (D dt)). The coordinates run on beyond the periodic side faces. tr, tn: the first `keep` particles'
    positions and their number."""
    u, um, v, new = np.empty(3), np.empty(3), np.empty(3), np.empty(3)
    for i in range(pos.shape[0]):
        p = pos[i]
        FF.velocity(F, p[0], p[1], p[2], v)
        d0 = _depth(sd, p[0], p[1], p[2]) - r_p
        if d0 <= 0.0:
            state[i] = 1
            continue
        for _ in range(max_steps):
            FF.velocity(F, p[0], p[1], p[2], u)
            w = max(np.sqrt(u[0] ** 2 + u[1] ** 2 + u[2] ** 2), np.sqrt(v[0] ** 2 + v[1] ** 2 + v[2] ** 2))
            dt = 0.045 / D if D > 0 else np.inf                                      # 0.3 voxel per axis
            if w * dt > 0.25:
                dt = 0.25 / w
            if not dt < np.inf:
                break
            h = 0.5 * dt
            e = np.exp(-h / tau) if tau > 0 else 0.0
            for q in range(3):
                new[q] = p[q] + u[q] * h + (v[q] - u[q]) * tau * (1.0 - e)
            FF.velocity(F, new[0], new[1], new[2], um)
            e = np.exp(-dt / tau) if tau > 0 else 0.0
            sig = np.sqrt(2.0 * D * dt)
            for q in range(3):
                new[q] = p[q] + um[q] * dt + (v[q] - um[q]) * tau * (1.0 - e) + (rng.normal(0.0, sig) if D > 0 else 0.0)
                v[q] = um[q] + (v[q] - um[q]) * e
            if new[axis] >= length:
                state[i] = 2
                break
            if new[axis] < 0.0:
                # diffused back upstream: the stream brings it in again, so that all that arrives with the flow stays counted
                # (no diffusive flux through the inlet, P. V. Danckwerts' condition); carried back by the flow: it is out
                if not (D > 0 and um[axis] > 0.0):
                    state[i] = 3
                    break
                new[axis] = -new[axis]
            d1 = _depth(sd, new[0], new[1], new[2]) - r_p
            hit = d1 <= 0.0
            if not hit and D > 0:
                g = 2.0 * d0 * d1 / (sig * sig)
                hit = g < 20.0 and rng.random() < np.exp(-g)
            for q in range(3):
                p[q] = new[q]
            d0 = d1
            if i < keep and tn[i] < tr.shape[1]:
                for q in range(3):
                    tr[i, tn[i], q] = p[q]
                tn[i] += 1
            if hit:
                state[i] = 1
                break


def _seed(F, axis, n, rng):
    """Start positions on the inlet face, chosen in proportion to the flow that
    enters there - an aerosol arrives with the air, not uniformly over a face."""
    w = np.maximum(np.take(F[..., axis], 0, axis=axis), 0.0)
    if not w.any():
        return None
    pick = np.stack(np.unravel_index(rng.choice(w.size, size=n, p=(w / w.sum()).ravel()), w.shape), 1)
    other = [k for k in range(3) if k != axis]
    pos = np.zeros((n, 3))
    pos[:, other[0]] = pick[:, 0] + rng.random(n)
    pos[:, other[1]] = pick[:, 1] + rng.random(n)
    return pos


def depth(mask, reach):
    """Distance of every voxel centre to the solid's surface in voxels, negative inside the solid, around the periodic box as
    far as `reach` voxels."""
    pad = [min(int(n), int(np.ceil(reach)) + 2) for n in mask.shape]
    m = np.pad(mask, [(q, q) for q in pad], mode="wrap")
    cut = tuple(slice(q, q + n) for q, n in zip(pad, mask.shape))
    out = VX.edt(m)[cut] - 0.5
    return np.where(mask, out, 0.5 - VX.edt(~m)[cut]).astype(np.float32)


def track(F, sd, voxel_m, d_p_m, gas, axis=0, n_particles=2000,
          temperature_K=298.15, rho_p=1000.0, seed=0, max_steps=200000, keep_tracks=0):
    """Follow `n_particles` of one diameter through the velocities F of the voxels' faces (m/s, faceflow.faces) and return
    the captured fraction. sd: the distance to the solid (depth)."""
    mu = float(gas["viscosity_Pa_s"])
    lam = float(gas.get("mean_free_path_m") or 6.8e-8)
    cc = float(cunningham(d_p_m, lam))
    tau = rho_p * d_p_m ** 2 * cc / (18.0 * mu)
    D = K_B * temperature_K * cc / (3.0 * np.pi * mu * d_p_m)

    rng = np.random.default_rng(int(seed))
    sign = 1.0 if float(F[..., axis].sum()) >= 0 else -1.0
    pos = _seed(sign * F, axis, n_particles, rng)
    if pos is None:
        return None
    n = len(pos)
    state = np.zeros(n, np.int64)
    keep = min(int(keep_tracks), n)
    tr = np.empty((keep, 20001, 3))
    tn = np.ones(max(keep, 1), np.int64)
    tr[:, 0] = pos[:keep]
    _walk(sign * F / voxel_m, sd, pos, rng, float(tau), float(D / voxel_m ** 2), float(0.5 * d_p_m / voxel_m), int(axis),
          float(F.shape[axis]), int(max_steps), state, keep, tr, tn)
    alive, captured, passed, returned = (int((state == q).sum()) for q in (0, 1, 2, 3))
    resolved = captured + passed
    eff = captured / resolved if resolved else None
    return {"diameter_m": float(d_p_m), "efficiency": eff,
            "penetration": (1.0 - eff) if eff is not None else None,
            "efficiency_se": float(np.sqrt(eff * (1.0 - eff) / resolved)) if resolved else None,
            "n_particles": n, "captured": captured, "passed": passed,
            "returned_to_inlet": returned, "still_inside": alive,
            "relaxation_time_s": float(tau), "diffusivity_m2_s": float(D), "cunningham": cc,
            "tracks": [tr[q, :tn[q]].copy() for q in range(keep)], "track_captured": (state[:keep] == 1).tolist()}


def analyse(F, mask, voxel_um, gas, options, K_m2=None, log=None, want_tracks=6):
    """Efficiency over a range of particle sizes, with the MPPS and quality factor. F: the velocities through the lower faces
    of the voxels (faceflow.faces), in any unit."""
    t0 = time.time()
    voxel_m = float(voxel_um) * 1e-6
    axis = "xyz".index(options.get("direction", "x"))
    u = np.asarray(F, float)
    mask = np.asarray(mask, bool)
    if not mask.any():
        return {"error": "The pore space is empty"}, []

    # the solve uses a unit pressure gradient; scale it so the superficial
    # velocity through the sample is the face velocity the user specified
    U0 = float(options.get("face_velocity_m_s", 0.05))
    mean_u = float(u[..., axis].mean())                   # over the whole RVE = superficial
    if abs(mean_u) < 1e-300:
        return {"error": "The velocity field is zero"}, []
    u = u * (U0 / mean_u)

    diameters = [float(d) for d in (options.get("diameters_um")
                 or [0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0, 2.0, 5.0])]
    sd = depth(mask, max(16.0, 0.5e-6 * max(diameters) / voxel_m))
    n_particles = int(options.get("n_particles", 2000))
    rho_p = float(options.get("particle_density_kg_m3", 1000.0))
    T = float(options.get("temperature_K", 298.15))
    thickness_m = mask.shape[axis] * voxel_m

    d_pore = 2.0 * float(np.percentile(sd[mask], 50)) * voxel_m
    rows, paths, lines = [], [], []

    def one(q):
        # a few trajectories are kept for every size: which size is the
        # interesting one only becomes clear once the efficiencies are known
        i, d_um = q
        return track(u, sd, voxel_m, d_um * 1e-6, gas, axis=axis,
                     n_particles=n_particles, temperature_K=T, rho_p=rho_p, seed=1000 + i,
                     keep_tracks=want_tracks)
    # the sizes side by side, each with a random stream of its own (5.18.0)
    from concurrent.futures import ThreadPoolExecutor
    from .solvers.conduction import _threads
    sizes = list(enumerate(sorted(diameters)))
    with ThreadPoolExecutor(max(1, min(len(sizes), _threads()))) as ex:
        done = list(ex.map(one, sizes))
    for (i, d_um), r in zip(sizes, done):
        if r is None:
            continue
        # Stokes number on the pore scale: the classic impaction parameter
        r["stokes_number"] = float(r["relaxation_time_s"] * U0 / d_pore) if d_pore > 0 else None
        r["peclet"] = float(U0 * d_pore / r["diffusivity_m2_s"]) if r["diffusivity_m2_s"] > 0 else None
        r["diameter_um"] = d_um
        for t, caught in zip(r.pop("tracks"), r.pop("track_captured")):
            if len(t) > 3:
                every = int(np.ceil(len(t) / 250))
                for q, _ in SL._pieces(t, np.zeros(len(t)), mask.shape, (True, True, True), axis):
                    keep = np.unique(np.append(np.arange(0, len(q), every), len(q) - 1))
                    paths.append({"points_um": [[round(float(c), 4) for c in p] for p in q[keep] * voxel_um],
                                  "captured": bool(caught), "diameter_um": d_um, "line": len(lines)})
                lines.append(d_um)
        rows.append(r)
        if log:
            log(f"    filtration {d_um:g} µm: efficiency " + ("-" if r["efficiency"] is None else f"{100*r['efficiency']:.1f} % ")
                + f"({r['captured']} caught, {r['passed']} passed, {r['returned_to_inlet']} back out of the inlet, {r['still_inside']} inside; "
                f"Stk {r['stokes_number'] or 0:.3g}, Pe {r['peclet'] or 0:.3g})")

    out = {"face_velocity_m_s": U0, "n_particles": n_particles, "direction": options.get("direction", "x"),
           "particle_density_kg_m3": rho_p, "thickness_um": thickness_m * 1e6,
           "by_size": rows, "seconds": time.time() - t0}
    if K_m2 and K_m2 > 0:
        dp = float(gas["viscosity_Pa_s"]) * U0 * thickness_m / K_m2
        out["pressure_drop_Pa"] = dp
        for r in rows:
            if r["penetration"] is None or not dp > 0:
                continue
            # none of the particles passed: only that the penetration is below one of them is known
            r["quality_factor_1_Pa"] = float(-np.log(r["penetration"]) / dp) if r["passed"] else None
            r["quality_factor_min_1_Pa"] = float(np.log(r["captured"]) / dp) if not r["passed"] else None
    eff = [(r["diameter_um"], r["efficiency"]) for r in rows if r["efficiency"] is not None]
    if eff:
        d_mpps, e_mpps = min(eff, key=lambda t: t[1])
        out["mpps_um"] = d_mpps
        out["mpps_efficiency"] = e_mpps
        out["worst_penetration"] = 1.0 - e_mpps
    return out, paths
