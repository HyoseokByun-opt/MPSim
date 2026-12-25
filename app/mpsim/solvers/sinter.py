"""Sintering of a packing of spheres: apart in a liquid -> in contact -> joined by necks (5.19.0).

Every contact carries two numbers, the radius x of its neck and the distance h by which the two centres have come closer
than their radii. Lengths in units of R_h = 2 R1 R2 / (R1 + R2), times in R_h^4 / B_s, psi the dihedral angle:

    gap at the rim of the neck   g  = 2 (1 - sqrt(1 - x^2)) - h                       (x^2 - h to first order)
    approach of the centres      h' = [ (8 B_b/x^2) (sin(psi/2)/x + 2 K/g) - 8 B_b F / (pi x^4) ] / (1 + 4 lam (B_b/B_s) g/x)
    growth of the neck           x' = ( x h'/2 + 2 c B_s/g^2 ) / g                    (volume: gap filled = overlap + surface)
    B_s = delta D_s gamma Omega / kT,   B_b = delta D_b gamma Omega / kT,   F the pull on the contact / gamma

The first line is the balance of forces on the grain boundary with its parabolic pressure (Bouvard and McMeeking, J. Am.
Ceram. Soc. 79 (1996) 666, doi:10.1111/j.1151-2916.1996.tb07927.x; the viscous term pi a^4 / 8 Delta of the published
particle models, Paredes-Goyes et al., J. Theor. Comput. Appl. Mech. (2025), doi:10.46298/jtcam.13721). K(x, psi), the
curvature of the neck, and c(x, psi), the supply from the surface, are not assumed: they are tables (data/sinter_law.json)
taken from an axisymmetric front-tracking solution of two spheres that exchange material by surface and grain-boundary
diffusion. Checked against that solution over B_b/B_s 0 to 100 and psi 120 to 180 deg: the neck radius to 2.0 % rms, 6.9 %
at most; with a load on the contact 4.3 %; radii 1:20 apart 6 % up to x = 0.5 of the smaller one.

Lattice diffusion adds a layer of half the gap to the surface and a slab of half the neck's radius to the boundary. A
particle whose necks cover half of its surface gets no more from surface diffusion (3-D phase field of SC, BCC and FCC
lattices: growth ends at 45, 51 and 56 %). All particles are in equilibrium at every step (overdamped); the box shrinks
freely, along z only (a film on a substrate) or not at all.

Growth of the particles, optional: the mean radius grows as R^2 = R0^2 + int K dt, K = K0 exp(-Q / RT), and every rate
falls with the size it goes with, surface and boundary diffusion as (R0/R)^4, lattice diffusion as (R0/R)^3. The packing
keeps its proportions: all particles grow alike (Wonisch et al., Acta Mater. 55 (2007) 5187,
doi:10.1016/j.actamat.2007.05.038).

A material without the constants is inert, a ceramic among metal powder, and so is one whose diffusion at the hottest point
is less than a millionth of another's: no pull and no diffusion where it touches; the metal beside it still creeps, so that
contact resists as the metal's do and widens only as the two come closer, and two inert particles in contact cannot approach
each other (Olmos, Martin, Bouvard, Powder Technol. 190 (2009) 134, doi:10.1016/j.powtec.2008.04.057).

Not in it: the coarsening of small particles into large ones (it matters for wide size ratios sintered long), rotations,
the removal of oxides and organics (they are part of a fitted rate).
"""
from __future__ import annotations

import json
import math
import os

import numpy as np
from numba import njit

_T = json.load(open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "sinter_law.json"),
                    encoding="utf-8"))
XG = np.array(_T["x"], float)
PSI = tuple(float(p) for p in _T["psi"])
K0 = np.array(_T["K0"], float)
C0 = np.array(_T["C0"], float)
LAM = float(_T["lam"])
KB, RG = 1.380649e-23, 8.314462618
INERT = 1e-6                         # diffusion / the fastest material's below which a material does not sinter in the run
COVER, COVER_M = 0.5, 6.0            # the share of its surface a particle's necks may cover before surface diffusion ends
SLIDE = 0.01                         # tangential resistance of a contact / its normal one of radius R (grain-boundary sliding)
X_START = 0.03                       # neck radius of a contact when it forms / R_h (forgotten within a few per cent of a run)

# the constants of a material that sinters (materials.py, optional): what they are and how they enter
KEYS = ("sint_dDs", "sint_Qs", "sint_dDb", "sint_Qb", "sint_Dv", "sint_Qv", "sint_gamma", "sint_omega", "sint_psi", "sint_Kg", "sint_Qg")
NEEDED = ("sint_dDs", "sint_Qs", "sint_dDb", "sint_Qb", "sint_gamma", "sint_omega")


def table(psi):
    """K and c over x at the dihedral angle psi (degrees), between the angles of the reference (120 to 180)."""
    f = float(np.interp(psi, PSI, np.arange(len(PSI))))
    i = min(int(f), len(PSI) - 2)
    w = f - i
    return K0[i] * (1 - w) + K0[i + 1] * w, C0[i] * (1 - w) + C0[i + 1] * w


def mobilities(props, T_K, rate=1.0):
    """(B_s [um^4/s], B_b [um^4/s], B_v [um^3/s]) of a material at T_K; rate multiplies the three."""
    f = rate * props["sint_gamma"] * props["sint_omega"] * 1e-29 / (KB * T_K) * 1e24
    a = lambda d, q: float(props.get(d) or 0.0) * math.exp(-1e3 * float(props.get(q) or 0.0) / (RG * T_K))  # noqa: E731
    return a("sint_dDs", "sint_Qs") * f, a("sint_dDb", "sint_Qb") * f, a("sint_Dv", "sint_Qv") * f * 1e-6


def sinters(props):
    """Whether a material has the constants to sinter (none of them: an inert inclusion)."""
    return all(props.get(k) not in (None, "") for k in NEEDED)


def growth(props, T_K, rate=1.0):
    """K of the growth R^2 = R0^2 + K t [um^2/s] at T_K (0 where the material has none)."""
    if not props.get("sint_Kg"):
        return 0.0
    return rate * float(props["sint_Kg"]) * math.exp(-1e3 * float(props.get("sint_Qg") or 0.0) / (RG * T_K)) * 1e12


class Profile:
    """Temperature (deg C) against time (s), straight lines between the points."""

    def __init__(self, points):
        p = np.asarray(points, float)
        self.t, self.T = p[:, 0], p[:, 1]
        self.end = float(self.t[-1])

    def __call__(self, t):
        return float(np.interp(t, self.t, self.T))

    def next_corner(self, t):
        k = np.searchsorted(self.t, t * (1 + 1e-12) + 1e-12, side="right")
        return float(self.t[k]) if k < len(self.t) else self.end


# ---- the law of a contact ---------------------------------------------------------------------------------------------
@njit(cache=True)
def _interp(x, X, Y):
    n = len(X)
    if x <= X[0]:
        return Y[0]
    if x >= X[n - 1]:
        return Y[n - 1]
    lo, hi = 0, n - 1
    while hi - lo > 1:
        m = (lo + hi) // 2
        if X[m] > x:
            hi = m
        else:
            lo = m
    w = (x - X[lo]) / (X[hi] - X[lo])
    return Y[lo] * (1 - w) + Y[hi] * w


@njit(cache=True)
def _gap(x, h):
    return max(2 * (1 - math.sqrt(max(1 - x * x, 1e-9))) - h, 2e-2 * x * x)


@njit(cache=True)
def _forces(x, h, Rh, Bs, Bb, Bv, s2, lam, X, TK, eta):
    """Per contact (x, h, R_h in um; B in um^4/s): the sintering pull / gamma [um], the normal and tangential resistances
    / gamma [s]."""
    m = len(x)
    Fs, cn, ct = np.empty(m), np.empty(m), np.empty(m)
    for c in range(m):
        xx, hh = x[c] / Rh[c], h[c] / Rh[c]
        g = _gap(xx, hh)
        bs = Bs[c] + 0.5 * Bv[c] * g * Rh[c]
        bb = Bb[c] + 0.5 * Bv[c] * x[c]
        K = _interp(xx, X, TK)
        Fs[c] = math.pi * xx * xx * (s2 / xx + 2 * K / g) * Rh[c]
        cn[c] = math.pi * xx ** 4 / 8 * (Rh[c] ** 4 / bb + 4 * lam * g / xx * Rh[c] ** 4 / bs)
        ct[c] = eta * math.pi * xx * xx / 8 * Rh[c] ** 4 / bb
    return Fs, cn, ct


@njit(cache=True)
def _grow(x, h, hd, Rh, dt, Bs, Bb, Bv, X, TC, phi):
    """The necks over dt with every contact's approach rate hd [um/s] held; phi: what surface diffusion still gives."""
    out = x.copy()
    for c in range(len(x)):
        xx, hh = x[c] / Rh[c], h[c] / Rh[c]
        bs = Bs[c] + 0.5 * Bv[c] * _gap(xx, hh) * Rh[c]
        ts = Rh[c] ** 4 / bs
        T, v = dt / ts, hd[c] / Rh[c] * ts
        t, n = 0.0, 0
        while t < T and n < 400:
            g = _gap(xx, hh)
            xd = (xx * v / 2 + 2 * phi[c] * _interp(xx, X, TC) / g ** 2) / g
            d = T - t
            if xd != 0:
                d = min(d, 0.04 * xx / abs(xd))
            if v != 0:
                d = min(d, 0.15 * g / abs(v))
            xm, hm = xx + 0.5 * d * xd, hh + 0.5 * d * v
            if xm > 1e-3:
                g = _gap(xm, hm)
                xd = (xm * v / 2 + 2 * phi[c] * _interp(xm, X, TC) / g ** 2) / g
            xx = min(max(xx + d * xd, 1e-3), 0.95)
            hh += d * v
            t += d
            n += 1
        out[c] = xx * Rh[c]
    return out


@njit(cache=True)
def _cover(x, I, J, R, feq, m):
    f = np.zeros(len(R))
    for c in range(len(x)):
        for i in (I[c], J[c]):
            q = min(x[c] / R[i], 0.99)
            f[i] += 0.5 * (1 - math.sqrt(1 - q * q))
    p = np.empty(len(x))
    for c in range(len(x)):
        p[c] = max(0.0, 1 - (max(f[I[c]], f[J[c]]) / feq) ** m)
    return p


def pair(R1, R2, B, psi, times, x0=X_START, load=0.0):
    """(x, h) [um] of two free spheres (a plate: R2 = inf) at the times [s], the temperature held; B from mobilities."""
    Rh = np.array([2 * R1 if math.isinf(R2) else 2 * R1 * R2 / (R1 + R2)], float)
    TK, TC = table(psi)
    s2 = math.sin(math.radians(psi / 2))
    Bs, Bb, Bv = (np.array([max(float(b), 1e-300)]) for b in B)
    x, h, t = x0 * Rh, np.zeros(1), 0.0
    dt = 1e-9 * Rh[0] ** 4 / max(Bs[0], Bb[0])
    ox, oh = [], []
    one = np.ones(1)
    for te in np.asarray(times, float):
        while t < te * (1 - 1e-12):
            Fs, cn, _ = _forces(x, h, Rh, Bs, Bb, Bv, s2, LAM, XG, TK, 0.0)
            v = (Fs - load) / cn
            d = min(1.2 * dt, te - t, 0.004 * Rh[0] / max(abs(v[0]), 1e-300))
            xn = _grow(x, h, v, Rh, d, Bs, Bb, Bv, XG, TC, one)
            while abs(xn[0] / x[0] - 1) > 0.03:
                d *= 0.5
                xn = _grow(x, h, v, Rh, d, Bs, Bb, Bv, XG, TC, one)
            x, h, t, dt = xn, h + v * d, t + d, d
        ox.append(x[0])
        oh.append(h[0])
    return np.array(ox), np.array(oh)


# ---- neighbours -------------------------------------------------------------------------------------------------------
@njit(cache=True)
def _pairs_classes(X, R, L, reach):
    """_pairs for sizes far apart: a grid for every class of radii (each half the one before), every sphere looks into the
    grids of its own class and of the smaller ones."""
    N = len(X)
    rmax = R.max()
    cl = np.empty(N, dtype=np.int64)
    for i in range(N):
        cl[i] = min(int(math.floor(math.log(rmax / R[i]) / math.log(2.0) + 1e-12)), 20)
    nk = cl.max() + 1
    I, J = [], []
    nxt = -np.ones(N, dtype=np.int64)
    lo, span = np.empty(3, dtype=np.int64), np.empty(3, dtype=np.int64)
    for c in range(nk):
        rc = 0.0
        for i in range(N):
            if cl[i] == c:
                rc = max(rc, R[i])
        if rc == 0.0:
            continue
        size = 2 * rc + reach
        nc = np.array([min(max(1, int(L[k] / size)), 200) for k in range(3)])
        head = -np.ones((nc[0], nc[1], nc[2]), dtype=np.int64)
        F = np.empty((N, 3))
        for i in range(N):
            for k in range(3):
                F[i, k] = X[i, k] / L[k] - math.floor(X[i, k] / L[k])
            if cl[i] == c:
                a, b, e = [int(F[i, k] * nc[k]) % nc[k] for k in range(3)]
                nxt[i] = head[a, b, e]
                head[a, b, e] = i
        for i in range(N):
            if cl[i] > c:
                continue
            far = R[i] + rc + reach
            for k in range(3):
                u, v = F[i, k] * nc[k], far / L[k] * nc[k]
                lo[k] = int(math.floor(u - v))
                span[k] = min(int(math.floor(u + v)) - lo[k] + 1, nc[k])
            for da in range(span[0]):
                for db in range(span[1]):
                    for dc in range(span[2]):
                        j = head[(lo[0] + da) % nc[0], (lo[1] + db) % nc[1], (lo[2] + dc) % nc[2]]
                        while j >= 0:
                            if cl[i] < c or j > i:
                                d2 = 0.0
                                for k in range(3):
                                    d = X[j, k] - X[i, k]
                                    d -= L[k] * round(d / L[k])
                                    d2 += d * d
                                if d2 < (R[i] + R[j] + reach) ** 2:
                                    I.append(min(i, j))
                                    J.append(max(i, j))
                            j = nxt[j]
    return np.array(I, dtype=np.int64), np.array(J, dtype=np.int64)


@njit(cache=True)
def _pairs(X, R, L, reach):
    """Pairs of spheres whose surfaces are closer than reach [um], periodic box."""
    if len(X) > 200 and R.max() > 3 * np.median(R):
        return _pairs_classes(X, R, L, reach)
    N = len(X)
    rm = 2 * R.max() + reach
    nc = np.array([max(1, int(L[k] / rm)) for k in range(3)])
    I, J = [], []
    if nc.min() < 3:
        for i in range(N):
            for j in range(i + 1, N):
                d2 = 0.0
                for k in range(3):
                    d = X[j, k] - X[i, k]
                    d -= L[k] * round(d / L[k])
                    d2 += d * d
                if d2 < (R[i] + R[j] + reach) ** 2:
                    I.append(i)
                    J.append(j)
        return np.array(I, dtype=np.int64), np.array(J, dtype=np.int64)
    head = -np.ones((nc[0], nc[1], nc[2]), dtype=np.int64)
    nxt = -np.ones(N, dtype=np.int64)
    C = np.empty((N, 3), dtype=np.int64)
    for i in range(N):
        for k in range(3):
            C[i, k] = int((X[i, k] / L[k] - math.floor(X[i, k] / L[k])) * nc[k]) % nc[k]
        a, b, c = C[i]
        nxt[i] = head[a, b, c]
        head[a, b, c] = i
    for i in range(N):
        for da in range(-1, 2):
            for db in range(-1, 2):
                for dc in range(-1, 2):
                    j = head[(C[i, 0] + da) % nc[0], (C[i, 1] + db) % nc[1], (C[i, 2] + dc) % nc[2]]
                    while j >= 0:
                        if j > i:
                            d2 = 0.0
                            for k in range(3):
                                d = X[j, k] - X[i, k]
                                d -= L[k] * round(d / L[k])
                                d2 += d * d
                            if d2 < (R[i] + R[j] + reach) ** 2:
                                I.append(i)
                                J.append(j)
                        j = nxt[j]
    return np.array(I, dtype=np.int64), np.array(J, dtype=np.int64)


@njit(cache=True)
def _moved(X, X0, f, L):
    """The farthest any sphere has moved against the box since X0."""
    m = 0.0
    for i in range(len(X)):
        s = 0.0
        for k in range(3):
            u = X[i, k] - X0[i, k] * f[k]
            u -= L[k] * round(u / L[k])
            s += u * u
        m = max(m, s)
    return math.sqrt(m)


@njit(cache=True)
def _closer(X, R, L, I, J, keep):
    """The pairs of the list whose surfaces are closer than keep, and the vectors between their centres."""
    n = 0
    A, B, D = np.empty(len(I), dtype=np.int64), np.empty(len(I), dtype=np.int64), np.empty((len(I), 3))
    for c in range(len(I)):
        i, j = I[c], J[c]
        s = 0.0
        for k in range(3):
            d = X[j, k] - X[i, k]
            d -= L[k] * round(d / L[k])
            D[n, k] = d
            s += d * d
        if s < (R[i] + R[j] + keep) ** 2:
            A[n], B[n] = i, j
            n += 1
    return A[:n].copy(), B[:n].copy(), D[:n].copy()


def _self_images(R, L):
    """A sphere in contact with its own periodic image (an ordered array of one sphere): (sphere, axis)."""
    return [(i, k) for i, r in enumerate(R) for k in range(3) if 2 * r > L[k] * (1 - 1e-3)]


# ---- from the liquid to the contact -------------------------------------------------------------------------------------
@njit(cache=True)
def _push(X, R, L, I, J, nit, tol):
    N = len(X)
    worst = 0.0
    for it in range(nit):
        D, C = np.zeros((N, 3)), np.zeros(N)
        worst = 0.0
        for c in range(len(I)):
            i, j = I[c], J[c]
            d0, d1, d2 = X[j, 0] - X[i, 0], X[j, 1] - X[i, 1], X[j, 2] - X[i, 2]
            d0 -= L[0] * round(d0 / L[0])
            d1 -= L[1] * round(d1 / L[1])
            d2 -= L[2] * round(d2 / L[2])
            ln = math.sqrt(d0 * d0 + d1 * d1 + d2 * d2)
            o = R[i] + R[j] - ln
            if o > 0 and ln > 0:
                worst = max(worst, o / min(R[i], R[j]))
                w = R[j] ** 3 / (R[i] ** 3 + R[j] ** 3)
                D[i, 0] -= o * w * d0 / ln
                D[i, 1] -= o * w * d1 / ln
                D[i, 2] -= o * w * d2 / ln
                D[j, 0] += o * (1 - w) * d0 / ln
                D[j, 1] += o * (1 - w) * d1 / ln
                D[j, 2] += o * (1 - w) * d2 / ln
                C[i] += 1
                C[j] += 1
        if worst < tol:
            break
        for i in range(N):
            if C[i] > 0:
                for k in range(3):
                    X[i, k] += 1.3 * D[i, k] / max(1.0, 0.6 * C[i])
    return X, worst


@njit(cache=True)
def _shake(X, R, L, sweeps, dmax, seed):
    """Hard-sphere Monte Carlo: spheres in a liquid move about and keep their distance; every sphere by at most
    dmax of its own radius."""
    np.random.seed(seed)
    N = len(R)
    acc = 0
    step = dmax * R
    far = R + 4 * step                      # as far as two spheres can come nearer to each other in four sweeps
    n = np.zeros(N + 1, dtype=np.int64)
    lst = np.empty(0, dtype=np.int64)
    for s in range(sweeps):
        if s % 4 == 0:
            I, J = _pairs(X, far, L, 0.0)
            n = np.zeros(N + 1, dtype=np.int64)
            for c in range(len(I)):
                n[I[c] + 1] += 1
                n[J[c] + 1] += 1
            for i in range(N):
                n[i + 1] += n[i]
            lst = np.empty(n[N], dtype=np.int64)
            q = n.copy()
            for c in range(len(I)):
                lst[q[I[c]]] = J[c]
                q[I[c]] += 1
                lst[q[J[c]]] = I[c]
                q[J[c]] += 1
        for i in range(N):
            p0 = X[i, 0] + step[i] * (2 * np.random.random() - 1) / 1.7320508
            p1 = X[i, 1] + step[i] * (2 * np.random.random() - 1) / 1.7320508
            p2 = X[i, 2] + step[i] * (2 * np.random.random() - 1) / 1.7320508
            ok = True
            for u in range(n[i], n[i + 1]):
                j = lst[u]
                e0, e1, e2 = X[j, 0] - p0, X[j, 1] - p1, X[j, 2] - p2
                e0 -= L[0] * round(e0 / L[0])
                e1 -= L[1] * round(e1 / L[1])
                e2 -= L[2] * round(e2 / L[2])
                if e0 * e0 + e1 * e1 + e2 * e2 < (R[i] + R[j]) ** 2:
                    ok = False
                    break
            if ok:
                acc += 1
                X[i, 0], X[i, 1], X[i, 2] = p0, p1, p2
    return X, acc / (N * sweeps)


def consolidate(X, R, L, phi, seed=1, step=0.012, tol=3e-3, sweeps=40, progress=None, should_stop=None):
    """The liquid between the spheres loses volume until the solids fill phi of the box, or until they jam: the box
    shrinks in all directions, overlapping spheres push each other apart, and every step is shaken as spheres in a
    liquid are. Returns (X, L, phi reached, [(phi, X, L), ...])."""
    X, R, L = np.array(X, float), np.asarray(R, float), np.array(L, float)
    V = 4 / 3 * np.pi * float((R ** 3).sum())
    p = V / float(np.prod(L))
    frames = [(p, X.copy(), L.copy())]
    dm, k = 0.05, 0

    def relax(X, L):
        w = 0.0
        for _ in range(60):
            I, J = _pairs(X, R, L, 0.3 * R.min())
            X, w = _push(X, R, L, I, J, 60, tol)
            if w < tol:
                break
        return X, w
    if len(R) > 1:
        for _ in range(6):                  # the generator may leave spheres in contact: the liquid parts them
            X, a = _shake(X, R * (1 - tol), L, sweeps, dm, 1000 * seed + k)
            k += 1
            dm = min(max(dm * (1.4 if a > 0.5 else 0.7), 1e-4), 0.3)
        frames[0] = (p, X.copy(), L.copy())
    while p < phi - 1e-9:
        if should_stop and should_stop():
            raise InterruptedError
        q = min(phi, p * (1 + step))
        f = (p / q) ** (1 / 3)
        Xn, w = relax(X * f, L * f)
        if w >= tol:
            if step < 1e-3:
                break
            step /= 2
            continue
        k += 1
        Xn, a = _shake(Xn, R * (1 - tol), L * f, sweeps, dm, 1000 * seed + k)
        dm = min(max(dm * (1.4 if a > 0.5 else 0.7), 1e-4), 0.3)
        X, L, p = Xn % (L * f), L * f, q
        frames.append((p, X.copy(), L.copy()))
        if progress:
            progress(p)
    return X, L, p, frames


@njit(cache=True)
def _draw_together(X, R, L, I, J, sel, nit):
    N = len(X)
    worst = 0.0
    for it in range(nit):
        D, C = np.zeros((N, 3)), np.zeros(N)
        worst = 0.0
        for c in range(len(I)):
            i, j = I[c], J[c]
            d0, d1, d2 = X[j, 0] - X[i, 0], X[j, 1] - X[i, 1], X[j, 2] - X[i, 2]
            d0 -= L[0] * round(d0 / L[0])
            d1 -= L[1] * round(d1 / L[1])
            d2 -= L[2] * round(d2 / L[2])
            ln = math.sqrt(d0 * d0 + d1 * d1 + d2 * d2)
            g = ln - R[i] - R[j]
            if (g < 0 or sel[c]) and ln > 0:
                w = R[j] ** 3 / (R[i] ** 3 + R[j] ** 3)
                worst = max(worst, abs(g) / min(R[i], R[j]))
                D[i, 0] += g * w * d0 / ln
                D[i, 1] += g * w * d1 / ln
                D[i, 2] += g * w * d2 / ln
                D[j, 0] -= g * (1 - w) * d0 / ln
                D[j, 1] -= g * (1 - w) * d1 / ln
                D[j, 2] -= g * (1 - w) * d2 / ln
                C[i] += 1
                C[j] += 1
        for i in range(N):
            if C[i] > 0:
                for k in range(3):
                    X[i, k] += 0.6 * D[i, k] / max(1.0, 0.5 * C[i])
        if worst < 5e-4:
            break
    return X, worst


def cohere(X, R, L, Z0=5.0, nit=4000):
    """A dried powder holds itself together: in the fixed box the nearest pairs, Z0 per particle on average, are drawn
    into contact (attraction between the surfaces as the last liquid leaves). Returns (X, contacts per particle)."""
    X, R, L = np.array(X, float), np.asarray(R, float), np.asarray(L, float)
    n = len(R)
    if n < 3:
        return X, 0.0
    z = 0.0
    for _ in range(3):
        I, J = _pairs(X, R, L, 0.8 * R.min())
        if not len(I):
            return X, 0.0
        d = X[J] - X[I]
        d -= L * np.round(d / L)
        rh = 2 * R[I] * R[J] / (R[I] + R[J])
        g = (np.linalg.norm(d, axis=1) - R[I] - R[J]) / rh
        sel = np.zeros(len(I), np.bool_)
        sel[np.argsort(g)[:int(Z0 * n / 2)]] = True
        X, _w = _draw_together(X, R, L, I, J, sel, nit)
        d = X[J] - X[I]
        d -= L * np.round(d / L)
        g = (np.linalg.norm(d, axis=1) - R[I] - R[J]) / rh
        z = 2 * float((g < 3e-3).sum()) / n
    return X, z


def touch(X, R, L):
    """One or two spheres as a periodic array: the box scaled so that the closest surfaces meet. Returns (X, L)."""
    X, R, L = np.array(X, float), np.asarray(R, float), np.array(L, float)
    q = float((L / (2 * R.max())).min())                      # a sphere and its own image
    for i in range(len(R)):
        for j in range(i + 1, len(R)):
            d = X[j] - X[i]
            d -= L * np.round(d / L)
            q = min(q, float(np.sqrt((d * d).sum())) / (R[i] + R[j]))
    return X / q, L / q


# ---- all particles ------------------------------------------------------------------------------------------------------
@njit(cache=True)
def _matvec(v, e, I, J, n, r, cn, ct, drag, Rm, iso):
    f, s = np.zeros_like(v), np.zeros(3)
    for c in range(len(I)):
        i, j = I[c], J[c]
        w0 = v[j, 0] - v[i, 0] + e[0] / Rm * r[c, 0]
        w1 = v[j, 1] - v[i, 1] + e[1] / Rm * r[c, 1]
        w2 = v[j, 2] - v[i, 2] + e[2] / Rm * r[c, 2]
        a = (cn[c] - ct[c]) * (w0 * n[c, 0] + w1 * n[c, 1] + w2 * n[c, 2])
        g0, g1, g2 = a * n[c, 0] + ct[c] * w0, a * n[c, 1] + ct[c] * w1, a * n[c, 2] + ct[c] * w2
        f[j, 0] += g0
        f[j, 1] += g1
        f[j, 2] += g2
        f[i, 0] -= g0
        f[i, 1] -= g1
        f[i, 2] -= g2
        s[0] += g0 * r[c, 0] / Rm
        s[1] += g1 * r[c, 1] / Rm
        s[2] += g2 * r[c, 2] / Rm
    for i in range(len(v)):
        for k in range(3):
            f[i, k] += drag * v[i, k]
    if iso:
        s[:] = (s[0] + s[1] + s[2]) / 3
    return f, s


@njit(cache=True)
def _solve(I, J, n, r, Fs, cn, ct, drag, Rm, iso, free, bs, v, e, tol, maxit):
    """The velocities of the spheres and the strain rates of the box that balance every sphere and the stress on the box:
    preconditioned conjugate gradients on the contacts."""
    N = len(v)
    b, bb = np.zeros((N, 3)), np.zeros(3)
    D, De = np.full((N, 3), drag), np.zeros(3)
    for c in range(len(I)):
        i, j = I[c], J[c]
        for k in range(3):
            q = -Fs[c] * n[c, k]
            b[j, k] += q
            b[i, k] -= q
            bb[k] += q * r[c, k] / Rm
            d = (cn[c] - ct[c]) * n[c, k] ** 2 + ct[c]
            D[i, k] += d
            D[j, k] += d
            De[k] += d * (r[c, k] / Rm) ** 2
    bb += bs
    if iso:
        bb[:] = (bb[0] + bb[1] + bb[2]) / 3
        De[:] = (De[0] + De[1] + De[2]) / 3
    for k in range(3):
        if not free[k]:
            bb[k] = 0.0
            De[k] = 1.0
            e[k] = 0.0
    Av, Ae = _matvec(v, e, I, J, n, r, cn, ct, drag, Rm, iso)
    for k in range(3):
        if not free[k]:
            Ae[k] = 0.0
    De = np.maximum(De, 1e-300)
    rv, re = b - Av, bb - Ae
    zv, ze = rv / D, re / De
    pv, pe = zv.copy(), ze.copy()
    rz = (rv * zv).sum() + (re * ze).sum()
    b2 = ((b * b) / D).sum() + ((bb * bb) / De).sum()
    it = 0
    while it < maxit and rz > tol * tol * b2:
        Av, Ae = _matvec(pv, pe, I, J, n, r, cn, ct, drag, Rm, iso)
        for k in range(3):
            if not free[k]:
                Ae[k] = 0.0
        al = rz / ((pv * Av).sum() + (pe * Ae).sum())
        v += al * pv
        e += al * pe
        rv -= al * Av
        re -= al * Ae
        zv, ze = rv / D, re / De
        rn = (rv * zv).sum() + (re * ze).sum()
        be = rn / rz
        rz = rn
        pv, pe = zv + be * pv, ze + be * pe
        it += 1
    return v, e, it


class Sinter:
    """The packing as it sinters. X, R, L in um; mat: the material of every sphere; props: their constants."""

    def __init__(self, X, R, L, props, mat=None, rate=1.0, constraint="free", pressure_Pa=0.0, T_hot=None):
        self.X, self.R, self.L = np.array(X, float), np.array(R, float), np.array(L, float)
        self.L0 = self.L.copy()
        self.props, self.rate, self.P = list(props), float(rate), float(pressure_Pa)
        self.active = np.array([sinters(p) for p in self.props])
        if not self.active.any():
            raise ValueError("no material of the packing has sintering constants")
        if T_hot is not None and self.active.sum() > 1:
            b = np.array([sum(mobilities(p, T_hot + 273.15)[:2]) if a else 0.0 for p, a in zip(self.props, self.active)])
            self.active &= b >= INERT * b.max()
        self.N = len(self.R)
        self.mat = np.zeros(self.N, np.int64) if mat is None else np.asarray(mat, np.int64)
        self.iso = constraint == "free"
        self.free = np.array({"free": (1, 1, 1), "film": (0, 0, 1), "fixed": (0, 0, 0)}[constraint], np.int64)
        act = [p for p, a in zip(self.props, self.active) if a]
        self.psi = float(np.mean([float(p.get("sint_psi") or 150.0) for p in act]))
        self.TK, self.TC = table(self.psi)
        self.s2 = math.sin(math.radians(self.psi / 2))
        self.gamma = float(np.mean([float(p["sint_gamma"]) for p in act]))
        self.closing = {}
        self.V = 4 / 3 * np.pi * float((self.R ** 3).sum())
        self.t, self.steps, self.cg = 0.0, 0, 0
        self.size = 1.0                                             # the mean radius / that at the start (growth)
        self._vol = np.array([float((self.R[self.mat == k] ** 3).sum()) for k in range(len(self.props))])
        self._vol /= max(float(self._vol[self.active].sum()), 1e-300)
        self.key, self.x = np.zeros(0, np.int64), np.zeros(0)
        self.v, self.e = np.zeros_like(self.X), np.zeros(3)
        self.images = _self_images(self.R, self.L)
        self.keep = 0.05 * float(self.R.max())
        self.skin, self._near = 0.25 * float(np.median(self.R)), None
        self.contacts()

    def density(self):
        return self.V / float(np.prod(self.L))

    def _nearby(self):
        """The pairs closer than keep: from a list with a margin, made again once the spheres have used the margin up."""
        if self._near is not None:
            I, J, X0, L0 = self._near
            f = self.L / L0
            shrunk = max(0.0, 1 - float(f.min())) * (2 * float(self.R.max()) + self.keep + self.skin)
            if 2 * _moved(self.X, X0, f, self.L) + shrunk > self.skin:
                self._near = None
        if self._near is None:
            I, J = _pairs(self.X, self.R, self.L, self.keep + self.skin)
            self._near = I, J, self.X.copy(), self.L.copy()
        return _closer(self.X, self.R, self.L, I, J, self.keep)

    def contacts(self):
        """The contacts now: pairs that touch and pairs still joined by a neck wider than the gap between them."""
        I, J, d = self._nearby()
        key = (I * self.N + J) * 4
        for i, k in self.images:
            v = np.zeros((1, 3))
            v[0, k] = self.L[k]
            I, J, d, key = np.append(I, i), np.append(J, i), np.vstack([d, v]), np.append(key, (i * self.N + i) * 4 + 1 + k)
        ln = np.sqrt((d * d).sum(1))
        h = self.R[I] + self.R[J] - ln
        o = np.argsort(key)
        I, J, d, ln, h, key = I[o], J[o], d[o], ln[o], h[o], key[o]
        Rh = 2 * self.R[I] * self.R[J] / (self.R[I] + self.R[J])
        old, x = np.zeros(len(key), bool), X_START * Rh
        if len(self.key) and len(key):
            p = np.minimum(np.searchsorted(self.key, key), len(self.key) - 1)
            old = self.key[p] == key
            x = np.where(old, self.x[p], x)
        on = (h >= -1e-3 * Rh) | (old & (h > -0.9 * x * x / Rh))
        x = np.where(old, x, np.maximum(x, np.sqrt(np.maximum(2 * h * Rh, 0))))
        self.I, self.J, self.r, self.h, self.Rh, self.x, self.key = I[on], J[on], d[on], h[on], Rh[on], x[on], key[on]
        self.n = self.r / ln[on][:, None]

    def _mobility(self, T_C):
        b = np.array([mobilities(p, T_C + 273.15, self.rate) if a else (0.0, 0.0, 0.0) for p, a in zip(self.props, self.active)])
        if not self.active.all():
            b[~self.active] = np.exp(np.log(np.maximum(b[self.active], 1e-300)).mean(0))      # the metal beside an inclusion creeps
        if self.size != 1.0:
            b = b * np.array([self.size ** -4, self.size ** -4, self.size ** -3])
        # two materials: the geometric mean of their mobilities
        m1, m2 = self.mat[self.I], self.mat[self.J]

        def g(k):
            return np.sqrt(np.maximum(b[m1, k], 1e-300) * np.maximum(b[m2, k], 1e-300))
        return g(0), g(1), (g(2) if b[:, 2].any() else np.zeros(len(m1)))

    def run(self, profile, t_end=None, rho_max=0.95, on_step=None, should_stop=None, dh=0.004):
        """On to t_end (default: the end of the profile) or to the density rho_max."""
        t_end = profile.end if t_end is None else float(t_end)
        Rm = float(self.R.mean())
        dt = None
        while self.t < t_end * (1 - 1e-12) and self.density() < rho_max and self.steps < 200000:
            if should_stop and should_stop():
                raise InterruptedError
            if not len(self.x):
                self.t = t_end
                break
            Bs, Bb, Bv = self._mobility(profile(self.t))
            Fs, cn, ct = _forces(self.x, self.h, self.Rh, Bs, Bb, Bv, self.s2, LAM, XG, self.TK, SLIDE)
            pull = np.ones(len(Fs))
            if not self.active.all():
                a1, a2 = self.active[self.mat[self.I]], self.active[self.mat[self.J]]
                pull = (a1 & a2).astype(float)
                Fs = Fs * pull
                hard = ~a1 & ~a2
                if hard.any():                 # two inclusions: rigid while they are pressed together, free to part
                    med = float(np.median(cn[~hard])) if (~hard).any() else float(np.median(cn))
                    k = self.key[hard]
                    shut = np.array([self.closing.get(int(q), True) for q in k])
                    cn[hard] = np.where(shut, 1e3, 1e-2) * med
                    ct[hard] = 1e-2 * med
            bs = -self.P / self.gamma * 1e-6 * float(np.prod(self.L)) / Rm * np.ones(3)
            self.v, self.e, it = _solve(self.I, self.J, self.n, self.r, Fs, cn, ct, 1e-9 * float(np.median(cn)), Rm,
                                        self.iso, self.free, bs, self.v, self.e, 1e-5, 3000)
            self.cg += it
            if self.P >= 0.0 and self.free.any() and float((self.e * self.free).sum()) > 0.0:
                # particles that do not hang together through the box: clusters tighten, the body as a whole does not grow
                self.v, self.e, it = _solve(self.I, self.J, self.n, self.r, Fs, cn, ct, 1e-9 * float(np.median(cn)), Rm,
                                            self.iso, np.zeros(3, np.int64), bs, self.v, np.zeros(3), 1e-5, 3000)
                self.cg += it
            w = self.v[self.J] - self.v[self.I] + self.e / Rm * self.r
            hd = -(w * self.n).sum(1)
            if not self.active.all() and hard.any():
                self.closing = dict(zip(k.tolist(), (hd[hard] > -1e-5 * float(np.abs(hd).max())).tolist()))
            lim = dh * float(np.min(self.Rh / np.maximum(np.abs(hd), 1e-300)))
            if dt is None:
                dt = 1e-6 * Rm ** 4 / max(float((Bs + Bb).max()), 1e-300)
            # a ramp: at most 2 deg C a step, and a step ends where the profile turns
            corner = profile.next_corner(self.t)
            left = corner - self.t
            slope = abs(profile(corner) - profile(self.t)) / left if left > 0 else 0.0
            dt = min(1.3 * dt, lim, t_end - self.t, 0.15 * self.t + 1e-6 * t_end, left if left > 0 else 1e300,
                     2.0 / slope if slope > 0 else 1e300)
            # the grains' own growth is not a diffusion the rate factor stands for
            Kg = sum(w * growth(p, profile(self.t) + 273.15) for w, p, a in zip(self._vol, self.props, self.active) if a)
            if Kg > 0:
                dt = min(dt, 0.02 * (self.size * Rm) ** 2 / Kg)
            self.x = _grow(self.x, self.h, hd, self.Rh, dt, Bs, Bb, Bv, XG, self.TC,
                           pull * _cover(self.x, self.I, self.J, self.R, COVER, COVER_M))
            f = 1 + self.e / Rm * dt
            self.X = self.X * f + self.v * dt
            self.L = self.L * f
            self.t += dt
            if Kg > 0:
                self.size = math.sqrt(self.size ** 2 + Kg * dt / Rm ** 2)
            self.steps += 1
            self.contacts()
            if on_step:
                on_step(self)
        return self


# ---- what the structure conducts --------------------------------------------------------------------------------------
# conductance of a contact / (2 sigma x): a simple cubic lattice of necked spheres solved by body-fitted finite elements
# (necks 0.15 / 0.25 / 0.4 / 0.6 of the radius: 0.1249 / 0.1967 / 0.3011 / 0.4541 of the solid); and the spreading inside the
# particles that a network leaves out, from the voxel solution of random sintered packings (necks 0.32 to 0.68)
_XF = np.array([0, .15, .25, .4, .6, .8, 1.])
_FF = np.array([1., .1249 / .15, .1967 / .25, .3011 / .4, .4541 / .6, .80, .85])
_XC = np.array([0, .1, .32, .436, .491, .534, .573, .608, .64, .67, .9])
_FC = np.array([1, 1, .951, .901, .877, .870, .864, .858, .851, .852, .85])


def conductance(s, axes=(0, 1, 2)):
    """The conductivity of the necked packing / that of the solid, per axis: a network of the contacts. Within 6 % of the
    tetrahedral FEM of the same necks (0.12 to 0.50 of the radius)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import spsolve
    if not len(s.x):
        return np.zeros(len(axes))
    xr = s.x / s.Rh
    G = 2 * s.x * np.interp(xr, _XF, _FF)
    if not s.active.all():                          # the current goes through the sintering material alone
        G = G * (s.active[s.mat[s.I]] & s.active[s.mat[s.J]])
    m = s.I != s.J
    I, J, N, Gp, r = s.I[m], s.J[m], s.N, G[m], s.r[m]
    d = np.zeros(N)
    np.add.at(d, I, Gp)
    np.add.at(d, J, Gp)
    reg = 1e-9 * max(float(d.max()), 1e-30)
    A = coo_matrix((np.r_[-Gp, -Gp, d + reg], (np.r_[I, J, np.arange(N)], np.r_[J, I, np.arange(N)])), shape=(N, N)).tocsc()
    out = []
    for a in axes:
        # a sphere joined to its own image carries the full gradient
        q0 = float((G[~m] * s.r[~m][:, a] ** 2).sum())
        if len(Gp):
            b = np.zeros(N)
            np.add.at(b, I, -Gp * r[:, a])
            np.add.at(b, J, Gp * r[:, a])
            u = spsolve(A, b)
            q0 += float((Gp * (u[I] - u[J] + r[:, a]) * r[:, a]).sum())
        out.append(q0 / float(np.prod(s.L)))
    return np.array(out) * float(np.interp(xr.mean(), _XC, _FC))


# ---- the structure for the solvers --------------------------------------------------------------------------------------
def union_fraction(X, R, L, n=400_000):
    """The share of the box inside at least one sphere (points of a low-discrepancy sequence)."""
    from scipy.spatial import cKDTree
    L = np.asarray(L, float)
    g = 1.2207440846057596
    q = np.arange(1, n + 1, dtype=float)
    P = np.stack([np.mod(0.5 + q / g ** (a + 1), 1.0) * L[a] for a in range(3)], axis=1)
    hit = np.zeros(n, bool)
    c = np.mod(X, L)
    c[c >= L] = 0.0
    lo = -1.0
    for hi in np.unique(np.quantile(R, [0.5, 0.9, 1.0])):
        w = np.flatnonzero((R > lo) & (R <= hi * (1 + 1e-12)))
        lo = hi
        if not len(w):
            continue
        d, i = cKDTree(c[w], boxsize=L).query(P, k=min(6, len(w)), distance_upper_bound=float(R[w].max()) * 1.0001, workers=-1)
        d, i = d.reshape(n, -1), i.reshape(n, -1)
        ok = np.isfinite(d)
        hit |= (ok & (d < R[w][np.where(ok, i, 0)])).any(1)
    return float(hit.mean())


def joined(s, R):
    """The bonded contacts for the mesh and the voxels (tetfem.neck_pairs): pointers, partners, opening of every neck
    [um] - a point lies in the neck where its distances to the two surfaces add up to less - and the largest opening.
    R: the radii as drawn."""
    m = s.I != s.J
    I, J = s.I[m], s.J[m]
    Rh = 2 * R[I] * R[J] / (R[I] + R[J])
    h = R[I] + R[J] - np.sqrt((s.r[m] ** 2).sum(1))
    w = np.maximum(s.x[m] ** 2 / Rh - h, 1e-4 * Rh)
    i, j, ww = np.r_[I, J], np.r_[J, I], np.r_[w, w]
    o = np.argsort(i, kind="stable")
    ptr = np.zeros(s.N + 1, np.int64)
    np.add.at(ptr, i + 1, 1)
    if not len(ww):
        return np.cumsum(ptr), np.zeros(1, np.int64), np.zeros(1), 0.0
    s.x_of_pairs = np.r_[s.x[m], s.x[m]][o]                        # the necks' radii in the order of the pairs
    return np.cumsum(ptr), j[o].astype(np.int64), ww[o], float(ww.max())


@njit(cache=True)
def _paint(owner, code, C, R, rec, L, ptr, idx, w, h, off):
    """The voxels of the necks, given to the nearer of the two particles; code: 1..255 of the neck radius / the smaller
    particle's radius."""
    n0, n1, n2 = owner.shape
    done = 0
    for a in range(len(C)):
        for u in range(ptr[a], ptr[a + 1]):
            b = idx[u]
            if b < a:
                continue
            d, ln = np.empty(3), 0.0
            for k in range(3):
                q = C[b, k] - C[a, k]
                q -= L[k] * round(q / L[k])
                d[k] = q
                ln += q * q
            ln = math.sqrt(ln)
            for k in range(3):
                d[k] /= ln
            Rh = 2 * R[a] * R[b] / (R[a] + R[b])
            x = math.sqrt(max((w[u] + R[a] + R[b] - ln) * Rh, 0.0))
            pa = (ln * ln + R[a] ** 2 - R[b] ** 2) / (2 * ln)
            cv = np.uint8(min(255, max(1, int(round(255 * min(1.0, x / min(R[a], R[b])))))))
            e = x + w[u] + rec[a] + rec[b] + h
            lo, hi = np.empty(3, np.int64), np.empty(3, np.int64)
            for k in range(3):
                p = C[a, k] + pa * d[k] - off
                lo[k] = int(math.floor((p - e) / h))
                hi[k] = int(math.ceil((p + e) / h))
            for i in range(lo[0], hi[0] + 1):
                y0 = (i + 0.5) * h + off - C[a, 0]
                for j in range(lo[1], hi[1] + 1):
                    y1 = (j + 0.5) * h + off - C[a, 1]
                    for k in range(lo[2], hi[2] + 1):
                        y2 = (k + 0.5) * h + off - C[a, 2]
                        z = y0 * d[0] + y1 * d[1] + y2 * d[2]
                        if z < 0 or z > ln:
                            continue
                        r2 = max(y0 * y0 + y1 * y1 + y2 * y2 - z * z, 0.0)
                        if r2 > (x * 1.02) ** 2:
                            continue
                        ga = math.sqrt(r2 + z * z) - R[a]
                        gb = math.sqrt(r2 + (z - ln) ** 2) - R[b]
                        if max(ga, 0.0) + max(gb, 0.0) > w[u]:
                            continue
                        ii, jj, kk = i % n0, j % n1, k % n2
                        if owner[ii, jj, kk] == 0:
                            owner[ii, jj, kk] = a + 1 if ga + rec[a] <= gb + rec[b] else b + 1
                            code[ii, jj, kk] = cv
                            done += 1
                        elif ga > -2 * h - rec[a] and gb > -2 * h - rec[b] and code[ii, jj, kk] < cv:
                            code[ii, jj, kk] = cv
    return done


def paint_necks(owner, h, info, offset_um=0.0):
    """Draws info["necks"] into a raster of the (receded) particles; returns the volume of the neck codes."""
    nk = info["necks"]
    code = np.zeros(owner.shape, np.uint8)
    L = np.array([n * h for n in owner.shape], float)
    _paint(owner, code, np.ascontiguousarray(info["particles"]["centers"], float), np.asarray(nk["R"], float),
           np.asarray(nk["rec"], float), L, nk["ptr"], nk["idx"], nk["w"], float(h), float(offset_um))
    return code


# ---- the steps for the 3D view (the player of the compression: view/press_steps) ----------------------------------------
def step_files(folder, k, lab, code):
    """Step k's whole box, labels and neck codes (1..255 of the particle radius), x fastest, gzip."""
    import gzip
    os.makedirs(folder, exist_ok=True)
    nl, nv = f"step_{k:03d}_lab.u8.gz", f"step_{k:03d}_vm.u8.gz"
    with gzip.open(os.path.join(folder, nl), "wb", compresslevel=1) as fh:
        fh.write(np.asarray(lab, np.uint8).ravel(order="F").tobytes())
    with gzip.open(os.path.join(folder, nv), "wb", compresslevel=1) as fh:
        fh.write(np.asarray(code, np.uint8).ravel(order="F").tobytes())
    return {"lab": nl, "vm": nv, "vm_max": 1.0}


def step_faces(lab, code, L):
    """The three visible faces and the three middle sections of a step."""
    nx, ny, nz = lab.shape
    f = {"shape": [nx, ny, nz], "L_um": [float(v) for v in L]}
    for key, sl in (("top", (slice(None), slice(None), nz - 1)), ("front", (slice(None), 0, slice(None))),
                    ("side", (nx - 1, slice(None), slice(None))), ("mxz", (slice(None), ny // 2, slice(None))),
                    ("mxy", (slice(None), slice(None), nz // 2)), ("myz", (nx // 2, slice(None), slice(None)))):
        f[key] = np.ascontiguousarray(lab[sl]).astype(np.uint8)
        c = np.ascontiguousarray(code[sl]).astype(np.float32) / 255.0
        f[key + "_vm"] = np.where(c > 0, c, np.nan).astype(np.float32)
    return f
