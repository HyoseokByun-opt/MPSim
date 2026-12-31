"""Equilibration of a finished packing of any particle shapes (5.20.0): hard-particle Monte-Carlo.

A generator that fits particles into a box ends the moment nothing overlaps any more. The particles then stand where they were
pushed apart, many of them face to face, as no mixed resin holds them. Spheres have always been moved at random afterwards;
up to 5.19.0 the exact packings of ellipsoids, polyhedra and aligned cylinders, the clump packings and the random placements
were not. At 40 to 50 vol% the same bodies conducted 22 to 26 % better that way: spheroids of aspect ratio 0.985 against
spheres of the same sizes and content.

Every particle is moved and turned at random by small steps; a move after which it overlaps a neighbour, leaves the film or
its cone of orientations, or comes closer than the gap asked for, is taken back. The test is exact for every shape: the
Gilbert-Johnson-Keerthi walk (IEEE J. Robot. Autom. 4 (1988) 193) needs only the farthest point of a body in a direction,
which each shape has in closed form (a polyhedron: its corner). The last separating axis of every pair is tried first, so most
pairs cost one evaluation.

The moves run side by side on a board of cells (one colour of cells at a time, cells wider than the largest particle), with
random numbers that belong to the cell: the result does not depend on the number of threads.
"""
from __future__ import annotations

import math
import time

import numpy as np
from numba import njit, prange

MOVES = 5.0e6               # moves of a crowded packing of similar sizes ...
SWEEPS_MIN, SWEEPS_MAX = 200, 15000
WIDE = 2.5                  # largest over smallest particle beyond which a crowded packing gets four times as many
MAX_OVERLAP = 0.50          # of their size: bodies that overlap more at the start stay where they are
KEEP = 0.003                # bodies that came back to within this of their size are drawn at it
LEFT = 0.25                 # a packing whose bodies keep more than this part of their overlaps stays as it was


# ------------------------------------------------------------------------------------------------- bodies
@njit(cache=True, inline="always")
def _next(st):
    """The next number of a splitmix64 sequence on [0, 1)."""
    st[0] += np.uint64(0x9E3779B97F4A7C15)
    z = st[0]
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    z = z ^ (z >> np.uint64(31))
    return float(z >> np.uint64(11)) * 1.1102230246251565e-16


@njit(cache=True)
def _far(code, P, corners, nc, g, rho, Q, dx, dy, dz, out):
    """The farthest point of a body (about its centre, its axes the rows of Q) in the direction d; g scales the body, rho is
    a layer around it. Returns the distance along d (times |d|)."""
    a = Q[0, 0] * dx + Q[0, 1] * dy + Q[0, 2] * dz
    b = Q[1, 0] * dx + Q[1, 1] * dy + Q[1, 2] * dz
    c = Q[2, 0] * dx + Q[2, 1] * dy + Q[2, 2] * dz
    if code == 0:
        s = P[0] / math.sqrt(a * a + b * b + c * c + 1e-300)
        x, y, z = a * s, b * s, c * s
    elif code == 1:
        sx, sz = P[0], P[1]
        sy = P[2] if P[2] > 0.0 else P[0]
        x, y, z = sx * sx * a, sy * sy * b, sz * sz * c
        s = 1.0 / math.sqrt(x * a + y * b + z * c + 1e-300)
        x, y, z = x * s, y * s, z * s
    elif code == 2:
        s = P[0] / math.sqrt(a * a + b * b + 1e-300)
        x, y, z = a * s, b * s, (P[1] if c >= 0.0 else -P[1])
    elif code == 3:
        s = P[0] / math.sqrt(a * a + b * b + c * c + 1e-300)
        x, y, z = a * s, b * s, c * s + (P[1] if c >= 0.0 else -P[1])
    elif code == 4:
        x, y, z = (P[0] if a >= 0.0 else -P[0]), (P[1] if b >= 0.0 else -P[1]), (P[2] if c >= 0.0 else -P[2])
    elif code == 5:
        n = P[3]
        q = 1.0 / (n - 1.0)
        u, v, w = abs(P[0] * a), abs(P[1] * b), abs(P[2] * c)
        m = max(u, v, w) + 1e-300
        u, v, w = (u / m) ** q, (v / m) ** q, (w / m) ** q
        s = (u ** n + v ** n + w ** n) ** (-1.0 / n)
        x, y, z = math.copysign(P[0] * u * s, a), math.copysign(P[1] * v * s, b), math.copysign(P[2] * w * s, c)
    else:
        best, k0 = -1e300, 0
        for k in range(nc):
            t = corners[k, 0] * a + corners[k, 1] * b + corners[k, 2] * c
            if t > best:
                best, k0 = t, k
        x, y, z = P[0] * corners[k0, 0], P[0] * corners[k0, 1], P[0] * corners[k0, 2]
    h = g * (x * a + y * b + z * c)
    for k in range(3):
        out[k] = g * (x * Q[0, k] + y * Q[1, k] + z * Q[2, k])
    if rho > 0.0:
        n_ = math.sqrt(dx * dx + dy * dy + dz * dz + 1e-300)
        out[0] += rho * dx / n_
        out[1] += rho * dy / n_
        out[2] += rho * dz / n_
        h += rho * n_
    return h


@njit(cache=True)
def _overlap(ci, Pi, Vi, ni, gi, ri, Qi, cj, Pj, Vj, nj, gj, rj, Qj, r, d, w, cap=48):
    """Whether body i (about the origin) and body j (about r) overlap. d: the axis to begin with, on return the axis that
    separates them. A pair still undecided after `cap` steps touches to round-off and counts as overlapping."""
    S = w[2:6]
    pa, pb = w[0], w[1]
    m = 0
    for _ in range(cap):
        if d[0] * d[0] + d[1] * d[1] + d[2] * d[2] < 1e-280:
            return True
        hi = _far(ci, Pi, Vi, ni, gi, ri, Qi, d[0], d[1], d[2], pa)
        hj = _far(cj, Pj, Vj, nj, gj, rj, Qj, -d[0], -d[1], -d[2], pb)
        if hi + hj - (r[0] * d[0] + r[1] * d[1] + r[2] * d[2]) < 0.0:
            return False
        for c in range(3):
            S[m, c] = pa[c] - pb[c] - r[c]
        m += 1
        if m == 1:
            for c in range(3):
                d[c] = -S[0, c]
            continue
        a0, a1, a2 = S[m - 1, 0], S[m - 1, 1], S[m - 1, 2]
        if m == 4:
            hit = -1
            for f in range(3):
                i, j, o = (0, 1, 2) if f == 0 else ((1, 2, 0) if f == 1 else (2, 0, 1))
                ux, uy, uz = S[i, 0] - a0, S[i, 1] - a1, S[i, 2] - a2
                vx, vy, vz = S[j, 0] - a0, S[j, 1] - a1, S[j, 2] - a2
                nx, ny, nz = uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx
                so = nx * (S[o, 0] - a0) + ny * (S[o, 1] - a1) + nz * (S[o, 2] - a2)
                sa = -(nx * a0 + ny * a1 + nz * a2)
                if so == 0.0:
                    return True
                if (so > 0.0) != (sa > 0.0) and sa != 0.0:
                    hit = f
                    break
            if hit < 0:
                return True
            i, j = (0, 1) if hit == 0 else ((1, 2) if hit == 1 else (2, 0))
            q0, q1, q2, p0, p1, p2 = S[i, 0], S[i, 1], S[i, 2], S[j, 0], S[j, 1], S[j, 2]
            S[0, 0], S[0, 1], S[0, 2], S[1, 0], S[1, 1], S[1, 2], S[2, 0], S[2, 1], S[2, 2] = q0, q1, q2, p0, p1, p2, a0, a1, a2
            m = 3
        if m == 3:
            ux, uy, uz = S[0, 0] - a0, S[0, 1] - a1, S[0, 2] - a2
            vx, vy, vz = S[1, 0] - a0, S[1, 1] - a1, S[1, 2] - a2
            nx, ny, nz = uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx
            ex, ey, ez = uy * nz - uz * ny, uz * nx - ux * nz, ux * ny - uy * nx
            if ex * vx + ey * vy + ez * vz > 0.0:
                ex, ey, ez = -ex, -ey, -ez
            gx, gy, gz = vy * nz - vz * ny, vz * nx - vx * nz, vx * ny - vy * nx
            if gx * ux + gy * uy + gz * uz > 0.0:
                gx, gy, gz = -gx, -gy, -gz
            pe, pg = -(ex * a0 + ey * a1 + ez * a2), -(gx * a0 + gy * a1 + gz * a2)
            if pe > 0.0 and (pg <= 0.0 or -(ux * a0 + uy * a1 + uz * a2) > 0.0):
                S[1, 0], S[1, 1], S[1, 2] = a0, a1, a2
                m = 2
            elif pg > 0.0:
                S[0, 0], S[0, 1], S[0, 2] = S[1, 0], S[1, 1], S[1, 2]
                S[1, 0], S[1, 1], S[1, 2] = a0, a1, a2
                m = 2
            else:
                t = -(nx * a0 + ny * a1 + nz * a2)
                if t == 0.0:
                    return True
                s = 1.0 if t > 0.0 else -1.0
                d[0], d[1], d[2] = s * nx, s * ny, s * nz
                continue
        if m == 2:
            ux, uy, uz = S[0, 0] - a0, S[0, 1] - a1, S[0, 2] - a2
            t = -(ux * a0 + uy * a1 + uz * a2)
            if t > 0.0:
                cx, cy, cz = -(uy * a2 - uz * a1), -(uz * a0 - ux * a2), -(ux * a1 - uy * a0)
                d[0], d[1], d[2] = cy * uz - cz * uy, cz * ux - cx * uz, cx * uy - cy * ux
            else:
                S[0, 0], S[0, 1], S[0, 2] = a0, a1, a2
                m = 1
                d[0], d[1], d[2] = -a0, -a1, -a2
    return True


@njit(cache=True)
def _turn(Q, out, u, v, w, t):
    """The rows of Q turned by t about the axis (u, v, w). The axis is brought to length 1 first: a particle turned about its own
    axis takes it from Q, and what rounding adds to its length would otherwise grow with every turn."""
    n = 1.0 / math.sqrt(u * u + v * v + w * w)
    u, v, w = u * n, v * n, w * n
    c, s = math.cos(t), math.sin(t)
    k = 1.0 - c
    r00, r01, r02 = c + u * u * k, u * v * k - w * s, u * w * k + v * s
    r10, r11, r12 = v * u * k + w * s, c + v * v * k, v * w * k - u * s
    r20, r21, r22 = w * u * k - v * s, w * v * k + u * s, c + w * w * k
    for a in range(3):
        x, y, z = Q[a, 0], Q[a, 1], Q[a, 2]
        out[a, 0], out[a, 1], out[a, 2] = r00 * x + r01 * y + r02 * z, r10 * x + r11 * y + r12 * z, r20 * x + r21 * y + r22 * z


@njit(cache=True)
def _square(Q):
    """Axes at right angles and of length 1 again (Gram and Schmidt, from the last axis)."""
    for i in range(len(Q)):
        q = Q[i]
        for n in range(3):
            a = (n + 2) % 3                                                      # 2, 0, 1
            for m in range(n):
                b = (m + 2) % 3
                t = q[a, 0] * q[b, 0] + q[a, 1] * q[b, 1] + q[a, 2] * q[b, 2]
                for k in range(3):
                    q[a, k] -= t * q[b, k]
            t = 1.0 / math.sqrt(q[a, 0] ** 2 + q[a, 1] ** 2 + q[a, 2] ** 2)
            for k in range(3):
                q[a, k] *= t


# ------------------------------------------------------------------------------------------------- moves
@njit(cache=True)
def _move(i, x, Q, code, P, tid, corners, nc, g, rho, Rb, rin, mode, cone, z0, cosmax, L, Lz, Wt, start, lst, ax, x_ref, half_skin,
          dt, dr, st, lo, hi, tmp, Qt):
    """One trial move of particle i; its centre stays between lo and hi (its cell; unwrapped). 1: taken."""
    xt, r, d, w = tmp[0], tmp[1], tmp[2], tmp[3:9]
    for a in range(3):
        xt[a] = x[i, a]
    if _next(st) < 0.5:                                # half the moves along one axis: a particle held between flat faces slides
        k = min(int(_next(st) * 3.0), 2)
        xt[k] += dt * (2.0 * _next(st) - 1.0)
    else:
        for a in range(3):
            xt[a] += dt * (2.0 * _next(st) - 1.0)
    far = 0.0
    for a in range(3):
        if xt[a] < lo[a] or xt[a] >= hi[a]:
            return 0
        far += (xt[a] - x_ref[i, a]) ** 2
    if far > half_skin * half_skin:
        return 0
    md = mode[i]
    q = Q[i]
    if md >= 0 and code[i] != 0:
        t = dr / Rb[i] * (2.0 * _next(st) - 1.0)       # dr: the way of the farthest point
        if md == 0:
            z = 2.0 * _next(st) - 1.0
            f = 6.283185307179586 * _next(st)
            s = math.sqrt(max(1.0 - z * z, 0.0))
            _turn(Q[i], Qt, s * math.cos(f), s * math.sin(f), z, t)
        elif md == 2 and _next(st) < 0.5:
            _turn(Q[i], Qt, 0.0, 0.0, 1.0, t)
        else:
            _turn(Q[i], Qt, Q[i, 2, 0], Q[i, 2, 1], Q[i, 2, 2], t)
        if cone[i] and Qt[2, 0] * z0[i, 0] + Qt[2, 1] * z0[i, 1] + Qt[2, 2] * z0[i, 2] < cosmax:
            return 0
        q = Qt
    if Wt > 0.0:
        up = _far(code[i], P[i], corners[tid[i]], nc[tid[i]], g[i], 0.0, q, 0.0, 0.0, 1.0, r)
        dn = _far(code[i], P[i], corners[tid[i]], nc[tid[i]], g[i], 0.0, q, 0.0, 0.0, -1.0, r)
        if xt[2] - dn < 0.0 or xt[2] + up > Wt:
            return 0
    for e in range(start[i], start[i + 1]):
        j = lst[e]
        d2 = 0.0
        for a in range(3):
            t = x[j, a] - xt[a]
            p = Lz if a == 2 else L
            t -= p * math.floor(t / p + 0.5)
            r[a] = t
            d2 += t * t
        s = Rb[i] + Rb[j] + rho[i] + rho[j]
        if d2 >= s * s:
            continue
        s = (g[i] * (rin[i] + rin[j]) if g[i] == g[j] else g[i] * rin[i] + g[j] * rin[j]) + rho[i] + rho[j]
        if d2 < s * s:
            return 0
        if code[i] == 0 and code[j] == 0:
            continue                                   # two spheres: the bounding radii said it
        if ax[e, 0] == 0.0 and ax[e, 1] == 0.0 and ax[e, 2] == 0.0:
            d[0], d[1], d[2] = r[0], r[1], r[2]
        else:
            d[0], d[1], d[2] = ax[e, 0], ax[e, 1], ax[e, 2]
        if _overlap(code[i], P[i], corners[tid[i]], nc[tid[i]], g[i], rho[i], q, code[j], P[j], corners[tid[j]], nc[tid[j]], g[j], rho[j], Q[j], r, d, w):
            return 0
        s = 1.0 / math.sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2] + 1e-300)
        ax[e, 0], ax[e, 1], ax[e, 2] = d[0] * s, d[1] * s, d[2] * s
    for a in range(3):
        x[i, a] = xt[a]
    if md >= 0 and code[i] != 0:
        for a in range(3):
            for b in range(3):
                Q[i, a, b] = Qt[a, b]
    return 1


@njit(cache=True)
def _serial(x, Q, code, P, tid, corners, nc, g, rho, Rb, rin, mode, cone, z0, cosmax, L, Lz, Wt, start, lst, ax, x_ref, half_skin, dt, dr,
            pick, trials, seed):
    st = np.empty(1, np.uint64)
    st[0] = seed
    tmp, Qt = np.empty((9, 3)), np.empty((3, 3))
    lo, hi = np.full(3, -1e300), np.full(3, 1e300)
    acc = 0
    for _ in range(trials):
        i = pick[min(int(_next(st) * len(pick)), len(pick) - 1)]
        acc += _move(i, x, Q, code, P, tid, corners, nc, g, rho, Rb, rin, mode, cone, z0, cosmax, L, Lz, Wt, start, lst, ax, x_ref, half_skin,
                     dt, dr, st, lo, hi, tmp, Qt)
    return acc


@njit(cache=True, parallel=True)
def _colour(blocks, bstart, blist, sh, B, nb, times, x, Q, code, P, tid, corners, nc, g, rho, Rb, rin, mode, cone, z0, cosmax, L, Lz, Wt, start, lst,
            ax, x_ref, half_skin, dt, dr, seed, acc):
    """One colour of cells, side by side: in each as many moves as it holds particles, `times` over."""
    for t in prange(len(blocks)):
        b = blocks[t]
        n = bstart[b + 1] - bstart[b]
        if n == 0:
            continue
        st = np.empty(1, np.uint64)
        st[0] = seed ^ (np.uint64(b + 1) * np.uint64(0xD1B54A32D192ED03))
        tmp, Qt = np.empty((9, 3)), np.empty((3, 3))
        lo, hi = np.empty(3), np.empty(3)
        k = b
        bz = k // (nb[0] * nb[1])
        k -= bz * nb[0] * nb[1]
        by = k // nb[0]
        bx = k - by * nb[0]
        cell = (bx, by, bz)
        a_ = 0
        for _ in range(times * n):
            i = blist[bstart[b] + min(int(_next(st) * n), n - 1)]
            for c in range(3):
                if nb[c] == 1:
                    lo[c], hi[c] = -1e300, 1e300
                else:
                    # the cell's bounds beside the particle (its coordinates are not wrapped during a sweep)
                    p = Lz if c == 2 else L
                    e = sh[c] + cell[c] * B[c]
                    e += p * math.floor((x[i, c] - e) / p)
                    lo[c], hi[c] = e, e + B[c]
            a_ += _move(i, x, Q, code, P, tid, corners, nc, g, rho, Rb, rin, mode, cone, z0, cosmax, L, Lz, Wt, start, lst, ax, x_ref, half_skin,
                        dt, dr, st, lo, hi, tmp, Qt)
        acc[t] = a_


@njit(cache=True)
def _cells(x, pick, sh, B, nb, L, Lz, bstart, blist):
    """The particles of every cell of the shifted board."""
    n = len(pick)
    c = np.empty(n, np.int64)
    bstart[:] = 0
    for q in range(n):
        i = pick[q]
        k = 0
        f = 1
        for a in range(3):
            if nb[a] > 1:
                p = Lz if a == 2 else L
                t = x[i, a] - sh[a]
                t -= p * math.floor(t / p)
                k += f * min(int(t / B[a]), nb[a] - 1)
            f *= nb[a]
        c[q] = k
        bstart[k + 1] += 1
    for k in range(len(bstart) - 1):
        bstart[k + 1] += bstart[k]
    fill = bstart.copy()
    for q in range(n):
        blist[fill[c[q]]] = pick[q]
        fill[c[q]] += 1


@njit(cache=True)
def _hits(i, gi, x, Q, code, P, tid, corners, nc, g, rho, Rb, L, Lz, start, lst, moves, r, d, w):
    """Whether particle i at the scale gi overlaps a neighbour at its own scale (two that are both held do not count)."""
    for e in range(start[i], start[i + 1]):
        j = lst[e]
        if not (moves[i] or moves[j]):
            continue
        d2 = 0.0
        for a in range(3):
            t = x[j, a] - x[i, a]
            p = Lz if a == 2 else L
            t -= p * math.floor(t / p + 0.5)
            r[a] = t
            d2 += t * t
        s = (gi * (Rb[i] + Rb[j]) if gi == g[j] else gi * Rb[i] + g[j] * Rb[j]) + rho[i] + rho[j]
        if d2 >= s * s:
            continue
        if code[i] == 0 and code[j] == 0:
            return True
        d[0], d[1], d[2] = r[0], r[1], r[2]
        if _overlap(code[i], P[i], corners[tid[i]], nc[tid[i]], gi, rho[i], Q[i], code[j], P[j], corners[tid[j]], nc[tid[j]], g[j], rho[j], Q[j], r, d, w):
            return True
    return False


@njit(cache=True, parallel=True)
def _start_overlaps(x, Q, code, P, tid, corners, nc, g, rho, Rb, L, Lz, start, lst, moves, bad):
    """bad[i]: particle i overlaps a neighbour, every particle at its scale g[i]."""
    for i in prange(len(x)):
        r, d, w = np.empty(3), np.empty(3), np.empty((6, 3))
        bad[i] = _hits(i, g[i], x, Q, code, P, tid, corners, nc, g, rho, Rb, L, Lz, start, lst, moves, r, d, w)


@njit(cache=True)
def _grow(small, full, x, Q, code, P, tid, corners, nc, g, rho, Rb, L, Lz, Wt, start, lst, moves):
    """The particles drawn smaller, one after the other, back towards their size as far as their neighbours leave room:
    to the full size, half the way or an eighth of it."""
    r, d, w = np.empty(3), np.empty(3), np.empty((6, 3))
    for q in range(len(small)):
        i = small[q]
        for part in (1.0, 0.5, 0.125):
            gi = full if part == 1.0 else g[i] + part * (full - g[i])
            if Wt > 0.0:
                up = _far(code[i], P[i], corners[tid[i]], nc[tid[i]], gi, 0.0, Q[i], 0.0, 0.0, 1.0, r)
                dn = _far(code[i], P[i], corners[tid[i]], nc[tid[i]], gi, 0.0, Q[i], 0.0, 0.0, -1.0, r)
                if x[i, 2] - dn < 0.0 or x[i, 2] + up > Wt:
                    continue
            if not _hits(i, gi, x, Q, code, P, tid, corners, nc, g, rho, Rb, L, Lz, start, lst, moves, r, d, w):
                g[i] = gi
                break


# ------------------------------------------------------------------------------------------------- how much
def jam_estimate(codes, P, volumes):
    """A rough densest random packing of these bodies: that of spheres of the same volumes (Farr and Groot, J. Chem. Phys. 131
    (2009) 244104), less for bodies that are flat, long or angular. It only sets how long a packing is stirred."""
    from .solvers.viscosity import rcp_farr_groot
    v = np.asarray(volumes, float)
    d = (6.0 * v / math.pi) ** (1.0 / 3.0)
    if len(d) > 4000:
        d = np.sort(d)[:: len(d) // 4000]
    f = np.ones(len(codes))
    for c in set(int(q) for q in codes):
        m = codes == c
        p = np.asarray(P, float)[m]
        if c == 1:
            b = np.where(p[:, 2] > 0, p[:, 2], p[:, 0])
            e = np.sort(np.column_stack([p[:, 0], b, p[:, 1]]), axis=1)
        elif c in (2, 3):
            hl = p[:, 1] + (p[:, 0] if c == 3 else 0.0)
            e = np.sort(np.column_stack([p[:, 0], p[:, 0], hl]), axis=1)
        elif c in (4, 5):
            e = np.sort(p[:, :3], axis=1)
        else:
            f[m] = 1.0 if c == 0 else 0.92
            continue
        flat, long_ = e[:, 1] / e[:, 0], e[:, 2] / e[:, 1]
        f[m] = (0.94 if c == 4 else 1.0) / (1.0 + 0.055 * (flat - 1.0) + 0.09 * (long_ - 1.0))
    return float(rcp_farr_groot(d) * v.sum() / np.sum(v / f))


def sweeps_for(n, crowd, wide, moves=None):
    """Moves of every particle. crowd: the content over the densest packing. Below 0.86 a quarter of MOVES brings the
    conductivity to where it stays (spheres at 56 vol%: 1.18, 1.15, 1.16 W/m·K with a quarter, all and four times as many;
    at 60 vol% 1.52, 1.38, 1.37); a blend of a coarse and a fine powder gets up to four times as many, as its few coarse
    particles wait for the many fine ones."""
    ramp = lambda a, b: 4.0 ** min(max((crowd - a) / (b - a), 0.0), 1.0)                       # noqa: E731
    m = 0.25 * (moves or MOVES) * ramp(0.86, 0.93) * (ramp(0.70, 0.85) if wide else 1.0)
    return int(min(SWEEPS_MAX, max(SWEEPS_MIN, m / max(n, 1))))


# ------------------------------------------------------------------------------------------------- the equilibration
def equilibrate(C, Rs, codes, P, poly_meta, rotmode, L, Lz, Wt=0.0, gap=None, mobile=None, cone=None, cone_deg=30.0, volumes=None,
                sweeps=None, rng=None, log=None, should_stop=None, drawn=None):
    """Random moves without overlap of the particles of a packing. C centres, Rs axes (rows), codes and P the shapes
    (shapes.py), rotmode as generate._rotmode (0 free, 1 about its own axis, 2 its own axis or z, below 0 not at all), Wt > 0 a film
    with walls at 0 and Wt in a period Lz, gap per particle the distance kept between surfaces, mobile which may move, cone which
    keep their axis within cone_deg of where it is now. drawn: the size every particle is drawn at so far, of the one it should have
    (a repair shrank it); it grows back as the moves make room. Returns (C, Rs, info); info["_size"]: the sizes reached, of P's."""
    from . import generate as GEN
    t0 = time.time()
    x = np.ascontiguousarray(C, float).copy()
    Q = np.ascontiguousarray(Rs, float).copy()
    n = len(x)
    code = np.ascontiguousarray(codes, np.int64)
    P = np.asarray(P, float)
    P = np.ascontiguousarray(P if P.shape[1] >= 4 else np.column_stack([P, np.zeros((n, 4 - P.shape[1]))]))
    L, Lz, Wt = float(L), float(Lz), float(Wt)
    # the corners of the polyhedra, one table a template, at circumradius 1
    used = sorted(set(int(p) for p in P[code == 6][:, 1])) if (code == 6).any() else []
    vs = [np.asarray(poly_meta[t]["vertices"], float) for t in used]
    corners = np.zeros((max(len(vs), 1), max([len(v) for v in vs] + [1]), 3))
    nc = np.ones(max(len(vs), 1), np.int64)
    for k, v in enumerate(vs):
        corners[k, :len(v)], nc[k] = v, len(v)
    tid = np.zeros(n, np.int64)
    for k, t in enumerate(used):
        tid[(code == 6) & (P[:, 1] == t)] = k
    Rb, rin = np.empty(n), np.empty(n)
    for c in set(code.tolist()):
        m = code == c
        p = P[m]
        if c == 0:
            Rb[m] = rin[m] = p[:, 0]
        elif c == 1:
            b = np.where(p[:, 2] > 0, p[:, 2], p[:, 0])
            e = np.column_stack([p[:, 0], b, p[:, 1]])
            Rb[m], rin[m] = e.max(1), e.min(1)
        elif c == 2:
            Rb[m], rin[m] = np.hypot(p[:, 0], p[:, 1]), np.minimum(p[:, 0], p[:, 1])
        elif c == 3:
            Rb[m], rin[m] = p[:, 0] + p[:, 1], p[:, 0]
        elif c in (4, 5):
            Rb[m], rin[m] = np.linalg.norm(p[:, :3], axis=1), p[:, :3].min(1)
        else:
            inr = np.array([float(poly_meta[int(t)]["inradius"]) for t in p[:, 1]])
            Rb[m], rin[m] = p[:, 0], p[:, 0] * inr
    rho = np.zeros(n) if gap is None else 0.5 * np.maximum(np.asarray(gap, float), 0.0)
    mode = np.ascontiguousarray(rotmode, np.int64).copy()
    # turning a body of revolution about its own axis changes nothing
    mode[(mode == 1) & ((code == 2) | (code == 3) | ((code == 1) & ((P[:, 2] <= 0) | (P[:, 2] == P[:, 0]))))] = -1
    cone = np.zeros(n, bool) if cone is None else np.ascontiguousarray(cone, bool)
    z0 = Q[:, 2, :].copy()
    cosmax = math.cos(math.radians(cone_deg))
    pick = np.flatnonzero(np.ones(n, bool) if mobile is None else np.asarray(mobile, bool)).astype(np.int64)
    info = {"n": n, "sweeps": 0, "acceptance": 0.0, "seconds": 0.0}
    base = np.ones(n) if drawn is None else np.clip(np.asarray(drawn, float), 0.05, 1.0)
    info["_size"] = base
    if n < 2 or len(pick) == 0:
        return x, Q, info
    rng = rng or np.random.default_rng(1)
    s0 = float(np.median(np.sqrt(rin * Rb)))            # the length of a step's scale: between thickness and reach
    skin = 0.35 * s0
    moves = np.zeros(n, bool)
    moves[pick] = True
    reach = float((Rb + rho).max())

    def lists():
        rc = max(float(np.mean(Rb)), 0.25 * reach)
        nx, nz = (max(3, min(int(l_ / (2.0 * rc)), 160)) for l_ in (L, Lz))
        head, nxt = np.empty(nx * nx * nz, np.int64), np.empty(n, np.int64)
        cnt, start = np.zeros(n, np.int64), np.zeros(n + 1, np.int64)
        x[:, :2] %= L
        if Wt <= 0.0:
            x[:, 2] %= Lz
        r_ = np.ascontiguousarray(Rb + rho)
        GEN._jam_cells(x, L, Lz, nx, nz, head, nxt)
        GEN._jam_neighbours(x, r_, L, Lz, nx, nz, reach, skin, head, nxt, cnt, True, start, start)
        start[1:] = np.cumsum(cnt)
        lst = np.empty(int(start[-1]), np.int64)
        GEN._jam_neighbours(x, r_, L, Lz, nx, nz, reach, skin, head, nxt, cnt, False, start, lst)
        return start, lst
    # A body that overlaps a neighbour at the start - clumps or voxels stood for the shapes - is drawn smaller until it does not,
    # and grows back to its size while the bodies move. The others keep their size. Bodies deeper in each other stay where they are
    x0, Q0 = x.copy(), Q.copy()
    start, lst = lists()
    bad = np.zeros(n, bool)
    full = 1.0 - 1e-6
    g0 = np.where(base > 1.0 - 1e-9, full, base * full)
    g = g0.copy()
    if rho.any():
        # the gap as far as the packing holds it: it was measured on voxels, or given up in part where the content needed it
        whole = rho.copy()
        for f_ in (1.0, 0.95, 0.9, 0.8, 0.7, 0.6, 0.45, 0.3, 0.15, 0.0):
            rho[:] = f_ * whole
            _start_overlaps(x, Q, code, P, tid, corners, nc, g, rho, Rb, L, Lz, start, lst, moves, bad)
            if not bad.any():
                break
        info["gap_kept"] = float(f_)
    for g_ in (1.0, 1.0 - 1e-4, 1.0 - 1e-3, 0.995, 0.99, 0.98, 0.96, 0.93, 0.90, 0.85, 0.80, 0.70, 0.60, 1.0 - MAX_OVERLAP):
        g[bad] = g0[bad] * g_
        _start_overlaps(x, Q, code, P, tid, corners, nc, g, rho, Rb, L, Lz, start, lst, moves, bad)
        if not bad.any():
            break
    if bad.any():
        g[bad] = g0[bad]
        held = bad.copy()
        _start_overlaps(x, Q, code, P, tid, corners, nc, g, rho, Rb, L, Lz, start, lst, moves, bad)
        bad |= held
    small = np.flatnonzero((g < full) & ~bad)
    low = (g < g0) & ~bad                                                       # overlapped at the size it was drawn at
    n_low, deep = int(low.sum()), float((1.0 - g[low] / g0[low]).max()) if low.any() else 0.0
    n_drawn = int((base < 1.0 - 1e-9).sum())
    lost0 = float((g0 - g)[low].sum())
    Rg = Rb * g
    if sweeps is None:
        V = L * L * (Wt if Wt > 0.0 else Lz)
        vol = np.asarray(volumes, float)
        size = (vol / vol.max()) ** (1.0 / 3.0)
        sweeps = sweeps_for(len(pick), float(vol.sum()) / V / max(jam_estimate(code, P, vol), 1e-9), float(size.min()) * WIDE < 1.0)
    nb = np.ones(3, np.int64)
    ok = True
    for a, ext in enumerate((L, L, Lz)):
        if a == 2 and Wt > 0.0:
            continue
        k = int(ext / (2.0 * reach + skin) * (1.0 - 1e-9))
        k -= k % 2
        if k < 4:
            ok = False
        nb[a] = max(k, 1)
    board = ok and len(pick) > 1500
    B = np.array([L / nb[0], L / nb[1], Lz / nb[2]])
    if board:
        k = np.arange(int(np.prod(nb)))
        cz = k // (nb[0] * nb[1])
        r_ = k - cz * nb[0] * nb[1]
        cy = r_ // nb[0]
        cx = r_ - cy * nb[0]
        col = (cx % 2) + 2 * (cy % 2) + 4 * (cz % 2)
        blocks = [np.flatnonzero(col == c).astype(np.int64) for c in range(8)]
        bstart, blist = np.zeros(int(np.prod(nb)) + 1, np.int64), np.empty(len(pick), np.int64)
    dt, dr = 0.12 * s0, 0.12 * s0
    done, taken, every, t_log = 0, 0, 4, time.time()
    while done < sweeps or (len(small) and done < 3 * sweeps):
        if should_stop is not None and should_stop():
            raise InterruptedError
        if done:
            _square(Q)
            start, lst = lists()
            if len(small):
                _grow(small, full, x, Q, code, P, tid, corners, nc, g, rho, Rb, L, Lz, Wt, start, lst, moves)
                small = small[g[small] < full]
                Rg = Rb * g
        ax = np.zeros((len(lst), 3))
        ref = x.copy()
        if board:
            acc = 0
            for _ in range(2):
                sh = np.where(nb > 1, rng.random(3) * B, 0.0)
                _cells(x, pick, sh, B, nb, L, Lz, bstart, blist)
                for c in range(8):
                    if len(blocks[c]):
                        a_ = np.zeros(len(blocks[c]), np.int64)
                        _colour(blocks[c], bstart, blist, sh, B, nb, every // 2, x, Q, code, P, tid, corners, nc, g, rho, Rg, rin, mode, cone, z0,
                                cosmax, L, Lz, Wt, start, lst, ax, ref, 0.5 * skin, dt, dr, np.uint64(rng.integers(1 << 62)), a_)
                        acc += int(a_.sum())
        else:
            acc = _serial(x, Q, code, P, tid, corners, nc, g, rho, Rg, rin, mode, cone, z0, cosmax, L, Lz, Wt, start, lst, ax, ref, 0.5 * skin,
                          dt, dr, pick, every * len(pick), np.uint64(rng.integers(1 << 62)))
        taken += acc
        done += every
        rate = acc / (every * len(pick))
        if rate > 0.45:
            dt, dr = min(dt * 1.25, 0.45 * skin), min(dr * 1.25, 0.5 * s0)
        elif rate < 0.25:
            dt, dr = dt * 0.75, dr * 0.75
        if log is not None and time.time() - t_log > 15.0:
            log(f"    equilibration: {done:,} of {sweeps:,} moves of every particle" + (f", {len(small):,} particles not at their size yet" if len(small) else ""))
            t_log = time.time()
    _square(Q)
    left = np.flatnonzero((g < g0 * (1.0 - KEEP)) & low)
    lost = float((g0 - g)[left].sum())
    if n_low:
        info.update(overlapped=n_low, deepest=round(deep, 4), left=int(len(left)), left_deepest=round(float((1.0 - g[left] / g0[left]).max()), 4) if len(left) else 0.0)
    if len(left) and lost > LEFT * lost0:
        info.update(sweeps=int(done), seconds=round(time.time() - t0, 1), kept=True)
        if log is not None:
            log(f"  not mixed: {n_low:,} particles overlapped a neighbour by up to {100 * deep:.0f} % of their size where the packing put them, and {len(left):,} of them found no room to come apart; all keep their places")
        return x0, Q0, info
    size = np.where(g > 1.0 - KEEP, 1.0, np.maximum(g, base))
    info["_size"] = size
    grown = ""
    if n_drawn:
        n_back = int(((base < 1.0 - 1e-9) & (size >= 1.0)).sum())
        info.update(drawn_smaller=n_drawn, back_at_size=n_back)
        grown = f"; {n_back:,} of the {n_drawn:,} particles that had been drawn smaller are back at their size"
    x[:, :2] %= L
    if Wt <= 0.0:
        x[:, 2] %= Lz
    info.update(sweeps=int(done), acceptance=float(taken / (done * len(pick))), seconds=round(time.time() - t0, 1), scale=float(g.min()), locked=int(bad.sum()), board=bool(board))
    if log is not None:
        log(f"  equilibrated: every particle moved and turned at random {done:,} times without overlap, as in a mixed resin ({100 * info['acceptance']:.0f} % of the moves taken, "
            f"{info['seconds']} s" + (f"; {n_low:,} that overlapped a neighbour by up to {100 * deep:.1f} % of their size came apart" + (f", all but {len(left):,} that keep up to {100 * info['left_deepest']:.1f} %" if len(left) else "") if n_low else "") + grown
            + (f"; {info['locked']} particles that overlap deeper than {100 * MAX_OVERLAP:.0f} % of their size hold their neighbours" if info["locked"] else "") + ")")
    return x, Q, info
